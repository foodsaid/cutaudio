import json
import os
import pytest
from cutaudio.new import guess_from_name, run_new
from cutaudio.scan import build_episodes
from cutaudio.common import DEFAULTS, load_config


@pytest.mark.parametrize('folder,info', [
    ('示例书.某作者.演播演播人某甲.2020.AAC.96kbps', ('示例书', '某作者', '演播人某甲', 2020)),
    ('有声小说-示例书-某作者著-某主播演播-M4A', ('示例书', '某作者', '某主播', None)),
    ('示例书 - 某作者 - 演播某某有声 - 完结 - 2019 - m4a - 96kbps', ('示例书', '某作者', '某某有声', 2019)),
    ('示例书.某作者.演播某主播领衔.AAC.32kbps', ('示例书', '某作者', '某主播', None)),
    ('示例书 - 作者某作者 - 演播某主播 - 完结 - M4A[96kbps] - 某组', ('示例书', '某作者', '某主播', None)),
    ('示例书-某作者-某主播-M4A-SomeGroup', ('示例书', '某作者', '某主播', None)),   # 不带“演播”二字
])
def test_guess_from_name(folder, info):
    g = guess_from_name(folder)
    assert (g['title'], g['author'], g['narrator'], g['year']) == info


def test_new_writes_loadable_config(tmp_path, monkeypatch):
    book = tmp_path / 'books' / '某书.某作者.演播某人.2021.AAC.64kbps'
    book.mkdir(parents=True)
    (book / 'metadata.json').write_text(json.dumps({'title': '真书名', 'authors': ['真作者']}), encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    p = run_new(os.fspath(book), parts=1, episodes=True)
    assert p == os.fspath(tmp_path / 'configs' / '真书名.yaml')
    cfg = load_config(p)
    assert cfg['book'] == {'title': '真书名', 'author': '真作者', 'narrator': '某人', 'year': 2021}
    assert cfg['parts'] == 1 and cfg['export_episodes'] is True and cfg['llm']['enabled'] is True
    assert cfg['input'] == os.fspath(book)
    with pytest.raises(SystemExit):
        run_new(os.fspath(book))            # 不覆盖已有配置


def test_loose_files_go_front_or_back():
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['book']['title'] = '示例书'
    names = ['感谢收听我们下本书再见.m4a', '示例书 片花 .m4a'] + [f'示例书 {i:03d} 标题{i}.m4a' for i in range(10, 0, -1)]
    srcs = [dict(path=n, key=n, chapters=[], tags={}) for n in names]
    eps = build_episodes(cfg, srcs)
    assert [(e['num'], e['title']) for e in eps] == \
        [(0, '片花')] + [(i, f'标题{i}') for i in range(1, 11)] + [(11, '感谢收听我们下本书再见')]
    assert eps[0]['untouched'] and eps[0]['num_guessed'] and eps[-1]['num_guessed']
    assert not eps[1].get('num_guessed')


def test_title_shared_by_every_file_is_not_a_title():
    """“001-示例书-某主播.m4a”：每个文件都带的“某主播”不是本集标题，章节名只留集数，演播补上。"""
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['book']['title'] = '示例书'
    srcs = [dict(path=f'{i:03d}-示例书-某主播.m4a', key=str(i), chapters=[], tags={}) for i in range(1, 9)]
    eps = build_episodes(cfg, srcs)
    assert [e['title'] for e in eps] == [''] * 8 and [e['num'] for e in eps] == list(range(1, 9))
    assert cfg['_shared_title'] == '某主播'


def test_number_from_file_name_when_title_tags_repeat():
    """“1313.示例书-2.m4a” 内嵌标题是“2”（上一章的第 2 部分）：文件名的集数不重号，按文件名。"""
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['book']['title'] = '示例书'
    titles = {1: '片花', 2: '入门', 3: '下山', 4: '2', 5: '3', 6: '归来'}
    srcs = [dict(path=f'{i}.示例书-{t}.m4a', key=str(i), chapters=[], tags=dict(title=t)) for i, t in titles.items()]
    eps = build_episodes(cfg, srcs)
    assert [e['num'] for e in eps] == [1, 2, 3, 4, 5, 6]
    assert [e['title'] for e in eps][1:] == ['入门', '下山', '2', '3', '归来']


def test_seq_prefix_keeps_loose_files_in_place():
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['book']['title'] = '示例书'
    names = ['0001-片花.m4a', '0002-第001集甲.m4a', '0003-第002集乙（1）.m4a', '0004-主题曲.m4a', '0005-第003集乙（2）.m4a']
    srcs = [dict(path=n, key=n, chapters=[], tags={}) for n in reversed(names)]
    eps = build_episodes(cfg, srcs)
    assert [(e['num'], e['title']) for e in eps] == [(0, '片花'), (1, '甲'), (2, '乙（1）'), (2, '主题曲'), (3, '乙（2）')]
    assert eps[0]['untouched'] and eps[3]['untouched'] and eps[3]['num_guessed']


def test_new_inherits_same_narrator(tmp_path, monkeypatch):
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs' / '旧书.yaml').write_text(
        'book: {title: 旧书, narrator: 某主播}\nplatform_words: [某平台]\nchat_words: [某团]\n', encoding='utf-8')
    book = tmp_path / 'books' / '新书.某作者.演播某主播领衔.2022.AAC.64kbps'
    book.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    cfg = load_config(run_new(os.fspath(book)))
    assert cfg['book']['narrator'] == '某主播'
    assert cfg['platform_words'] == ['某平台'] and cfg['chat_words'] == ['某团']


def test_metadata_author_with_narrators_merged():
    from cutaudio.new import merge_book_info
    folder = guess_from_name('示例书 - 某作者 - 演播某主播、另一主播 - 2019 - 完结 - AAC 96kbps')
    meta = {'title': '示例书', 'author': '某作者/某主播/另一主播', 'narrator': '某主播', 'year': 2019}
    info = merge_book_info(folder, meta)
    assert info['author'] == '某作者' and info['narrator'] == '某主播、另一主播'
    # 普通情况不受影响
    assert merge_book_info(folder, {'author': '某作者', 'narrator': '某主播'})['author'] == '某作者'


def test_upgrade_rescans_only_when_episode_list_changes(tmp_path):
    from cutaudio.auto import episodes_current
    from cutaudio.common import jdump, jload
    from cutaudio.scan import SCAN_V
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['book']['title'] = '示例书'
    srcs = [dict(path=f'{i}.示例书-{t}.m4a', key=str(i), tags=dict(title=t)) for i, t in [(1, '入门'), (2, '下山'), (3, '2')]]
    good = [dict(src=str(i), num=i, title=t) for i, t in [(1, '入门'), (2, '下山'), (3, '2')]]
    p = tmp_path / 'scan.json'
    jdump(dict(book=cfg['book'], sources=srcs, episodes=good), p)
    assert episodes_current(cfg, str(p)) and jload(str(p))['v'] == SCAN_V
    jdump(dict(book=cfg['book'], sources=srcs, episodes=good[:2] + [dict(src='3', num=2, title='')]), p)
    assert not episodes_current(cfg, str(p))


def test_leading_number_beats_chapter_word_in_title():
    """“1227.示例书-神圣之战第一篇章.m4a”：每个文件都以不重复的数字开头，标题里的“第一篇”不是集数。"""
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['book']['title'] = '示例书'
    names = {1: '主题曲', 2: '下山', 3: '神圣之战第一篇章', 4: '归来'}
    srcs = [dict(path=f'{i}.示例书-{t}.m4a', key=str(i), chapters=[], tags=dict(title=t)) for i, t in names.items()]
    eps = build_episodes(cfg, srcs)
    assert [(e['num'], e['title']) for e in eps] == list(names.items())


def test_naming_pattern_is_described():
    from cutaudio.scan import naming
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['book']['title'] = '示例书'
    srcs = [dict(path=f'{i}.示例书-标题{i}-某站.m4a', key=str(i), chapters=[], tags={}) for i in range(1, 6)]
    r = naming(cfg, srcs)
    assert r['how'] == 'lead' and '{序号}.示例书-标题{标题}-某站' in r['desc'] and '集数 1~5，不缺不重' in r['desc']
    srcs = [dict(path=f'示例书 第{i:03d}集 标题{i}.m4a', key=str(i), chapters=[], tags={}) for i in (1, 2, 4)]
    assert '缺 1 个' in naming(cfg, srcs)['desc']


def test_folder_name_cannot_inject_config(tmp_path, monkeypatch):
    """文件夹名里带引号和换行（Linux 允许）：不能借此往配置里塞 output 之类的设置。"""
    import sys
    if sys.platform == 'win32':
        pytest.skip('Windows 不允许文件夹名里有引号和换行')
    name = 'x"\noutput: "\\x2ftmp\\x2fhijack'
    book = tmp_path / 'books' / name
    book.mkdir(parents=True)
    (book / 'metadata.json').write_text(json.dumps({'title': '注入测试'}), encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    p = run_new(os.fspath(book))
    cfg = load_config(p)
    assert cfg['input'] == os.fspath(book)
    assert cfg['output'] == os.fspath(tmp_path / 'output' / '注入测试')


def test_title_with_path_chars_makes_safe_config_name(tmp_path, monkeypatch):
    book = tmp_path / 'books' / 'abc'
    book.mkdir(parents=True)
    (book / 'metadata.json').write_text(json.dumps({'title': '../../evil'}), encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    p = run_new(os.fspath(book))
    assert os.path.dirname(p) == os.fspath(tmp_path / 'configs')
