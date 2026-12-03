import os
import numpy as np
import pytest
from cutaudio.common import jdump, jload, load_config
from cutaudio.common import SR, FFPS, clean_title, cn2int, parse_episode, safe_name, fine_bits, quiet_point


@pytest.mark.parametrize('s,n', [
    ('7', 7), ('十', 10), ('十二', 12), ('二十', 20), ('一百零五', 105), ('一百一十', 110),
    ('两百三十四', 234), ('一千二百三十四', 1234), ('二千零七', 2007), ('一二三', 123), ('0042', 42),
])
def test_cn2int(s, n):
    assert cn2int(s) == n


@pytest.mark.parametrize('name,num,title', [
    ('第12集 古庙.m4a', 12, '古庙'),
    ('012 古庙.mp3', 12, '古庙'),
    ('示例书 第一千二百三十四集 归来（2）.m4a', 1234, '归来（2）'),
    ('第3章_开端', 3, '开端'),
    ('0005.古庙.m4a', 5, '古庙'),
    ('片花.m4a', None, '片花'),
    ('示例书 012 古庙 .m4a', 12, '古庙'),
    ('示例书 片花 .m4a', None, '片花'),
])
def test_parse_episode(name, num, title):
    assert parse_episode(name, '示例书') == (num, title)


@pytest.mark.parametrize('raw,title', [
    ('破入九重天（搜新书《另一本书》，订阅，好评抽会员）', '破入九重天'),
    ('走向远古（搜新书《新故事》认准某某工作室）', '走向远古'),
    ('反常（搜都市爽文新书《续作》）', '反常'),
    ('怎能忘记（大结局）（搜《下一部》认准某主播演播）', '怎能忘记（大结局）'),
    ('奴隶（抱歉，更新晚了）', '奴隶'),
    ('夺宝【求订阅】', '夺宝'),
    ('灵魂神光 (VIP抢先听)', '灵魂神光'),
    ('突来的婚姻（二', '突来的婚姻（二）'),
    ('归来（2）', '归来（2）'),
    ('风云再起（上）', '风云再起（上）'),
    ('主题曲真好听歌词在置顶评论', '主题曲真好听'),
    ('片尾曲 链接见顶置留言', '片尾曲'),
    ('出关（第一更）', '出关'),
    ('出关（周末两更）', '出关'),
    ('出关（ ）', '出关'),
    ('变更（更上一层）', '变更（更上一层）'),
])
def test_clean_title(raw, title):
    assert clean_title(raw) == title


def test_clean_title_extra_words():
    assert clean_title('古庙（某平台独家）') == '古庙（某平台独家）'
    assert clean_title('古庙（某平台独家）', ['某平台']) == '古庙'


def test_parse_episode_strips_promo():
    assert parse_episode('示例书 第191集 破入九重天（搜新书《另一本书》，订阅，好评抽会员）.m4a', '示例书') == (191, '破入九重天')


def test_safe_name():
    assert safe_name('a/b:c?d ') == 'a_b_c_d'
    assert safe_name('结尾有点.') == '结尾有点'


def test_data_root_is_parent_of_config_folder(make_cfg, tmp_path):
    cfg = make_cfg()
    assert cfg['name'] == '测试书'
    assert cfg['input'] == os.path.join(tmp_path, 'books', '测试书')
    assert cfg['output'] == os.path.join(tmp_path, 'output', '测试书')
    assert cfg['work'] == os.path.join(tmp_path, 'work', '测试书')


def test_config_merges_nested_defaults(make_cfg):
    cfg = make_cfg(llm={'enabled': True}, parts=3)
    assert cfg['llm']['enabled'] is True
    assert cfg['llm']['model']            # 没写的子项保留默认值
    assert cfg['parts'] == 3
    assert cfg['announcement'] == 'keep' and cfg['remove_announcement'] is None


def test_absolute_paths_are_kept(make_cfg, tmp_path):
    cfg = make_cfg(input=os.fspath(tmp_path / 'elsewhere'))
    assert cfg['input'] == os.fspath(tmp_path / 'elsewhere')


def test_fine_bits_shape_and_shift_invariance():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR * 6).astype(np.float32)
    a = fine_bits(x)
    assert a.dtype == bool and a.shape[1] == 16
    assert abs(len(a) - 6 * FFPS) < FFPS
    # 同一段音频往后挪 1 秒，指纹应当对得上（这是找重复片头片尾的基础）
    b = fine_bits(np.concatenate([np.zeros(SR, np.float32), x]))
    n = min(len(a), len(b) - FFPS)
    assert (a[:n] == b[FFPS:FFPS + n]).mean() > 0.95
    assert len(fine_bits(x[:100])) == 0


def test_quiet_point_finds_the_silence():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(SR * 4).astype(np.float32)
    x[int(2.0 * SR):int(2.3 * SR)] = 0
    t, db = quiet_point(x, 0.5, 3.5)
    assert 2.0 <= t <= 2.3 and db < -60


def test_moving_the_data_folder_rewrites_cached_paths(make_cfg, tmp_path, capsys):
    cfg = make_cfg()
    old = os.fspath(tmp_path)
    jdump({'sources': [{'path': os.path.join(old, 'books', '测试书', '001.m4a'), 'orig': '/elsewhere/001.m4a'}],
           'note': old + '-不是路径前缀'}, os.path.join(cfg['work'], 'scan.json'))
    jdump([{'file': os.path.join(old, 'output', '测试书', '测试书.m4b'), 'chapters': 3}], os.path.join(cfg['work'], 'outputs.json'))
    jdump([{'file': os.path.join(old, 'output', '测试书', '001.m4a'), 'src': os.path.join(old, 'books', '测试书', '001.m4a')}],
          os.path.join(cfg['work'], 'trim_outputs.json'))
    new = tmp_path.parent / (tmp_path.name + '-搬家后')
    os.rename(tmp_path, new)
    try:
        capsys.readouterr()
        cfg2 = load_config(os.fspath(new / 'configs' / '测试书.yaml'))
        assert '搬到了' in capsys.readouterr().out
        scan = jload(os.path.join(cfg2['work'], 'scan.json'))
        assert scan['sources'][0]['path'] == os.path.join(new, 'books', '测试书', '001.m4a')
        assert scan['sources'][0]['orig'] == '/elsewhere/001.m4a'          # 数据目录以外的路径不动
        assert scan['note'] == old + '-不是路径前缀'                        # 只是恰好同前缀的字符串不动
        assert jload(os.path.join(cfg2['work'], 'outputs.json'))[0]['file'] == os.path.join(new, 'output', '测试书', '测试书.m4b')
        t = jload(os.path.join(cfg2['work'], 'trim_outputs.json'))[0]           # 逐个修剪的成品清单也跟着改
        assert t['file'] == os.path.join(new, 'output', '测试书', '001.m4a') and t['src'] == os.path.join(new, 'books', '测试书', '001.m4a')
        load_config(os.fspath(new / 'configs' / '测试书.yaml'))             # 再跑一次不应重复提示
        assert '搬到了' not in capsys.readouterr().out
    finally:
        os.rename(new, tmp_path)


def test_run_ff_never_touches_terminal(monkeypatch):
    """ffmpeg 不加 -nostdin 会把终端切成不回显；并行跑时退出后恢复不了，终端里就看不到输入的字。"""
    import subprocess
    from cutaudio.common import run_ff
    seen = {}
    monkeypatch.setattr(subprocess, 'run', lambda args, **kw: seen.update(args=args, **kw))
    run_ff(['-i', 'a.m4a', 'b.m4a'], check=True)
    assert seen['args'][1] == '-nostdin' and seen['args'][2:] == ['-i', 'a.m4a', 'b.m4a']
    assert seen['stdin'] is subprocess.DEVNULL and seen['check'] is True


def test_resolve_target_from_anywhere(tmp_path, monkeypatch):
    from cutaudio.common import resolve_target
    root = tmp_path / 'data'
    book = root / 'books' / '示例书.某作者.演播某主播. M4A.96kbps'
    book.mkdir(parents=True)
    (root / 'books' / '另一本书.某作者').mkdir()
    (root / 'configs').mkdir()
    (root / 'configs' / '示例书.yaml').write_text('{}', encoding='utf-8')
    monkeypatch.setenv('CUTAUDIO_DATA', str(root))
    monkeypatch.chdir(tmp_path)          # 不在数据目录里
    assert resolve_target(f'books/{book.name}') == str(book)
    assert resolve_target(book.name, 'dir') == str(book)
    assert resolve_target('示例书', 'dir') == str(book)              # 只写书名开头
    assert resolve_target('示例书') == str(root / 'configs' / '示例书.yaml')   # 已登记过：直接用配置
    assert resolve_target('示例书', 'config') == str(root / 'configs' / '示例书.yaml')
    assert resolve_target('configs/示例书.yaml', 'config') == str(root / 'configs' / '示例书.yaml')
    with pytest.raises(SystemExit) as e:
        resolve_target('books/不存在的书')
    assert '另一本书.某作者' in str(e.value)                          # 列出现有的书


def test_title_notes_llm(tmp_path, monkeypatch):
    from cutaudio import titles
    cfg = dict(work=str(tmp_path), book=dict(title='示例书'))
    asked = []

    def fake(cfg, items):
        asked.extend(items)
        return {i + 1 for i, t in enumerate(items) if '快乐' in t}
    monkeypatch.setattr(titles, '_ask', fake)
    ts = ['遇险（遇到某人）', '出关（周一快乐哦）', '再战（2）', '终局（大结局）', '出关（周一快乐哦）', '（周日快乐）', '（遇到某人）']
    assert titles.classify_notes(cfg, ts) == 2
    assert sorted(asked) == ['（周一快乐哦）', '（周日快乐）', '（遇到某人）']   # 序号、大结局不问，重复的只问一次
    notes = jload(titles.notes_path(cfg))
    assert [titles.apply_notes(t, notes) for t in ts] == ['遇险（遇到某人）', '出关', '再战（2）', '终局（大结局）', '出关', '', '遇到某人']
    assert titles.classify_notes(cfg, ts) == 0 and len(asked) == 3  # 已判断过的不再问


def test_seq_repeated_number():
    assert parse_episode('0012.示例书012（遇到某人）.m4a', '示例书') == (12, '（遇到某人）')
    assert parse_episode('0007.示例书007.m4a', '示例书') == (7, '')


# ---------- 安全：输出目录隔离、文件名、配置注入、大模型直连 ----------

def test_output_inside_input_is_refused(make_cfg, tmp_path):
    """成品目录写成原书目录（或在它里面）：成品会覆盖原始文件，必须拒绝。"""
    import pytest
    (tmp_path / 'books' / '测试书').mkdir(parents=True)
    with pytest.raises(SystemExit, match='重叠'):
        make_cfg(output='books/测试书')
    with pytest.raises(SystemExit, match='重叠'):
        make_cfg(output='books/测试书/out')
    with pytest.raises(SystemExit, match='重叠'):
        make_cfg(work='books')
    make_cfg(output='output/别处')          # 正常的不受影响


def test_safe_name_blocks_path_traversal():
    from cutaudio.common import safe_name
    assert '/' not in safe_name('../../etc/passwd') and '\\' not in safe_name('..\\x')
    assert safe_name('..') == ''
    assert safe_name('a\nb\x00c') == 'a_b_c'


def test_trim_out_path_stays_in_output(make_cfg, tmp_path):
    from cutaudio.trim import out_path
    cfg = make_cfg()
    s = {'path': os.path.join(cfg['input'], 'a.m4a')}
    assert out_path(cfg, s) == os.path.join(cfg['output'], 'a.m4a')
    s = {'path': os.path.join(tmp_path, 'elsewhere', 'b.m4a')}
    assert out_path(cfg, s) == os.path.join(cfg['output'], 'b.m4a')


def test_llm_local_detection_and_no_proxy(monkeypatch):
    from cutaudio import common
    assert common.llm_is_local('http://localhost:11434') and common.llm_is_local('http://127.0.0.1:11434')
    assert common.llm_is_local('http://[::1]:11434')
    assert not common.llm_is_local('http://192.168.1.5:11434') and not common.llm_is_local('https://api.example.com')
    import urllib.request
    seen = []

    class FakeOpener:
        def open(self, req, timeout):
            return req
    monkeypatch.setattr(urllib.request, 'build_opener', lambda *h: seen.append(h) or FakeOpener())
    monkeypatch.setenv('http_proxy', 'http://proxy.example:3128')
    common.http_open('http://localhost:11434/api/tags', 5)
    assert len(seen[0]) == 1 and isinstance(seen[0][0], urllib.request.ProxyHandler) and seen[0][0].proxies == {}


def test_atomic_json_and_broken_cache(tmp_path, capsys):
    from cutaudio.common import jdump, jload, jload_cache
    p = tmp_path / 'c.json'
    jdump({'a': 1}, os.fspath(p))
    assert jload(os.fspath(p)) == {'a': 1} and [f.name for f in tmp_path.iterdir()] == ['c.json']   # 没有留下临时文件
    p.write_text('{"a": 1, "b": [1, 2', encoding='utf-8')          # 只写了一半
    assert jload_cache(os.fspath(p)) == {}
    assert not p.exists() and any(f.name.endswith('.broken') for f in tmp_path.iterdir())
    assert '缓存文件损坏' in capsys.readouterr().out
