"""cutaudio auto：一条命令走到底，中断后续跑。默认逐个修剪、中途不打断；合并方式（--merge）
--yes 时遇到必须由人决定的情况就停下。"""
import os
import numpy as np
import pytest
from test_pipeline import SR, DeafModel, noise, write_m4a

pytestmark = pytest.mark.slow
N = 6
FOLDER = '测试书.某作者.演播某主播.2021.AAC.48kbps'


@pytest.fixture
def book(tmp_path, monkeypatch):
    """数据目录 tmp/，书放在 books/ 下；文件名带流水号（0001-片花、0002-第001集 标题1 …）。"""
    d = tmp_path / 'books' / FOLDER
    d.mkdir(parents=True)
    intro, outro, gap = noise(1001, 8.0), noise(1002, 6.0), np.zeros(int(0.6 * SR), np.float32)
    write_m4a(d / '0001-片花.m4a', noise(999, 20.0))
    for i in range(1, N + 1):
        write_m4a(d / f'{i + 1:04d}-第{i:03d}集 标题{i}.m4a', np.concatenate([intro, gap, noise(i, 200.0), gap, outro]))
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs' / '旧书.yaml').write_text(
        'input: books/旧书\nbook: {title: 旧书, narrator: 某主播}\nchat_words: [某粉丝团]\nhead_window: 30\n', encoding='utf-8')
    monkeypatch.chdir(tmp_path)
    from cutaudio import auto, refine
    monkeypatch.setattr(auto, 'check_gpu', lambda cfg: (True, '显卡可用'))
    monkeypatch.setattr(auto, 'check_asr', lambda cfg: (True, '模型已在本机'))
    monkeypatch.setattr('cutaudio.asr._asr', DeafModel())
    monkeypatch.setattr(refine, 'screen_model', lambda cfg: '')
    return d


def test_auto_runs_to_the_end_and_resumes(book, tmp_path, monkeypatch, capsys):
    from cutaudio import auto, scan
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (True, 'Ollama 就绪'))
    auto.run_auto(os.fspath(book), parts=1, yes=True)
    cfg_text = (tmp_path / 'configs' / '测试书.yaml').read_text(encoding='utf-8')
    assert 'chat_words: [某粉丝团]' in cfg_text                  # 沿用了同一演播者的设置
    out = tmp_path / 'output' / '测试书' / '合并'
    assert sorted(f.name for f in out.glob('*.m4b')) == ['测试书.m4b']
    chapters = [c['title'] for c in scan.probe(os.fspath(out / '测试书.m4b'))['chapters']]
    assert chapters == ['片花'] + [f'第{i:03d}集 标题{i}' for i in range(1, N + 1)]
    report = (out.parent / '处理报告.txt').read_text(encoding='utf-8')
    assert '集数：7（其中原样保留 1）' in report and '测试书.m4b' in report

    work = tmp_path / 'work' / '测试书'
    assert not (work / 'win').exists()                             # 做完后首尾窗口清掉省空间

    capsys.readouterr()
    auto.run_auto(os.fspath(book), yes=True, merge=True)           # 再跑一次：什么都没变，全部跳过
    log = capsys.readouterr().out
    for s in ('沿用已有配置', '已扫描过', '已分析过', '已精修过', '成品已是最新', '已校验过'):
        assert s in log

    # 以后要重新精修：窗口按 scan.json 重新解出来，不重新转码
    from cutaudio.common import load_config
    cfg = load_config(os.fspath(tmp_path / 'configs' / '测试书.yaml'))
    assert scan.ensure_windows(cfg) == 7 and len(list((work / 'win').glob('*.npy'))) == 14
    assert scan.ensure_windows(cfg) == 0


def test_queue_goes_on_after_a_book_stops(book, tmp_path, monkeypatch, capsys):
    import shutil
    from cutaudio import auto
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (True, 'Ollama 就绪'))
    monkeypatch.setenv('CUTAUDIO_DATA', os.fspath(tmp_path))
    bad = tmp_path / 'books' / '另一本.某作者.演播某主播.2021.AAC.48kbps'
    shutil.copytree(book, bad)
    for f in bad.glob('*.m4a'):
        f.rename(f.with_name(f.name.replace('测试书', '另一本')))
    zero_middle(bad / '0003-第002集 标题2.m4a')
    assert auto.queue_targets(['全部']) == sorted([os.fspath(bad), os.fspath(book)])
    res = auto.run_queue(auto.queue_targets(['全部']), parts=1)
    assert [r[1] for r in res] == [2, 0]                            # 先做的那本停下，接着把后一本做完
    text = (tmp_path / '排队结果.txt').read_text(encoding='utf-8')
    assert '停下  另一本' in text and '原始文件不完整' in text and '完成  测试书' in text
    assert (tmp_path / 'output' / '测试书' / '合并' / '测试书.m4b').exists()


def test_auto_yes_stops_when_ollama_missing(book, monkeypatch, capsys):
    from cutaudio import auto
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (False, '连不上本机 Ollama'))
    with pytest.raises(SystemExit) as e:
        auto.run_auto(os.fspath(book), yes=True)
    assert e.value.code == 2
    assert '已停止：连不上本机 Ollama' in capsys.readouterr().out


def test_seq_prefix_detection():
    from cutaudio.scan import seq_prefixed
    assert seq_prefixed(['0001-片花.m4a', '0002-第001集 甲.m4a', '0003-第002集 乙.m4a', '0004-第003集 丙.m4a'])
    assert not seq_prefixed(['012 古庙.m4a', '013 山门.m4a', '014 夜雨.m4a'])      # 开头就是集数，不是流水号


def zero_middle(path, frac=(0.4, 0.6)):
    """模拟下载不完整：把音频数据中间一段改成 0（文件大小不变）。"""
    b = bytearray(path.read_bytes())
    i = b.find(b'mdat') + 4
    n = len(b) - i
    a, z = i + int(n * frac[0]), i + int(n * frac[1])
    b[a:z] = bytes(z - a)
    path.write_bytes(bytes(b))


def good_episode(f, i):
    from test_pipeline import noise, write_m4a
    intro, outro, gap = noise(1001, 8.0), noise(1002, 6.0), np.zeros(int(0.6 * SR), np.float32)
    write_m4a(f, np.concatenate([intro, gap, noise(i, 200.0), gap, outro]))
    st = f.stat()
    os.utime(f, (st.st_atime, st.st_mtime + 10))     # 重新下载：同名、修改时间变了


def test_auto_stops_early_on_damaged_source(book, tmp_path, monkeypatch, capsys):
    """原始文件不完整：环境检查时就停下、写损坏清单，不进入扫描转码。"""
    from cutaudio import auto, scan
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (True, 'Ollama 就绪'))
    f = book / '0003-第002集 标题2.m4a'
    zero_middle(f)
    with pytest.raises(SystemExit) as e:
        auto.run_auto(os.fspath(book), parts=1, yes=True)
    assert e.value.code == 2
    log = capsys.readouterr().out
    assert '已停止：原始文件不完整（1 个文件）' in log and '--allow-damaged' in log
    assert 'channel element' not in log and '[3/8]' not in log   # 没往后走
    assert not (tmp_path / 'work' / '测试书' / 'scan.json').exists()
    lst = (tmp_path / 'output' / '测试书' / '源文件损坏清单.txt').read_text(encoding='utf-8')
    assert '共 1 个文件不完整' in lst and f.name in lst

    # 再跑一次：没换文件，还是停在同一处（检查结果有缓存，很快）
    with pytest.raises(SystemExit):
        auto.run_auto(os.fspath(book), yes=True, merge=True)

    # 确认不补：--allow-damaged 照样做完，报告里写明
    auto.run_auto(os.fspath(book), yes=True, allow_damaged=True, merge=True)
    log = capsys.readouterr().out
    assert '已加 --allow-damaged' in log
    report = (tmp_path / 'output' / '测试书' / '处理报告.txt').read_text(encoding='utf-8')
    assert '原始文件：1 集不完整' in report

    # 重新下载后同名替换：不加参数也能跑完，换过的集重做
    good_episode(f, 2)
    auto.run_auto(os.fspath(book), yes=True, merge=True)
    log = capsys.readouterr().out
    assert '原始文件完整' in log and '源文件换过' in log
    report = (tmp_path / 'output' / '测试书' / '处理报告.txt').read_text(encoding='utf-8')
    assert '原始文件：完整' in report
    assert scan.damage_scan(os.fspath(f))[1] == 0


def test_auto_stops_after_scan_on_other_damage(book, tmp_path, monkeypatch, capsys):
    """快速检查没发现、扫描解码时才发现的损坏：扫描完同样停下，不进入后面的步骤。"""
    from cutaudio import auto, scan
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (True, 'Ollama 就绪'))
    monkeypatch.setattr(scan, 'check_sources', lambda cfg: [])          # 快速检查放过（在主进程里替换）
    zero_middle(book / '0004-第003集 标题3.m4a')
    with pytest.raises(SystemExit) as e:
        auto.run_auto(os.fspath(book), yes=True, merge=True)
    assert e.value.code == 2
    log = capsys.readouterr().out
    assert '原始文件完整' in log
    assert '已停止：原始文件不完整（1 个文件）' in log and '[4/8]' not in log
    lst = (tmp_path / 'output' / '测试书' / '源文件损坏清单.txt').read_text(encoding='utf-8')
    assert '0004-第003集 标题3.m4a' in lst


def test_zero_hole_only_counts_audio_data(tmp_path):
    """文件末尾的填充块（free）全是 0 不算损坏；音频数据里的才算。"""
    import struct
    from cutaudio.scan import has_zero_hole
    from test_pipeline import noise, write_m4a
    f = tmp_path / 'a.m4a'
    write_m4a(f, noise(5, 30.0))
    assert not has_zero_hole(os.fspath(f))
    with open(f, 'ab') as fh:
        fh.write(struct.pack('>I', 8 + 65536) + b'free' + bytes(65536))
    assert not has_zero_hole(os.fspath(f))
    zero_middle(f)
    assert has_zero_hole(os.fspath(f))


def test_damage_scan_finds_zeroed_span(tmp_path):
    from cutaudio.scan import damage_scan
    from test_pipeline import noise, write_m4a
    f = tmp_path / 'a.m4a'
    write_m4a(f, noise(5, 100.0))
    zero_middle(f)
    _, lost, spans = damage_scan(os.fspath(f))
    assert 10 < lost < 30 and len(spans) == 1 and 30 < spans[0][0] < 50


def test_auto_tail_fallback_and_no_prompt_when_few_flagged(book, tmp_path, monkeypatch, capsys):
    """有固定片尾的书里，个别集片尾换了说法、模板没对上：交给语音识别+大模型找；
    需核对的集不多时，交互模式也不再停下来问。"""
    from cutaudio import auto, refine
    from cutaudio.common import jload
    from test_pipeline import noise, write_m4a
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (True, 'Ollama 就绪'))
    intro, gap = noise(1001, 8.0), np.zeros(int(0.6 * SR), np.float32)
    write_m4a(book / '0002-第001集 标题1.m4a', np.concatenate([intro, gap, noise(1, 200.0), gap, noise(77, 6.0)]))
    called = []

    def fake_tail(cfg, e, y, chat=False, prefilter=True):
        called.append(e['num'])
        if chat:
            return None, ''                               # 书尾告别检查：最后几集片尾前没有告别
        return len(y) / SR - 6.3, '口播广告6s「您刚刚收听的是」'
    monkeypatch.setattr(refine, 'llm_promo_tail', fake_tail)
    monkeypatch.setattr(auto.Asker, '__call__', lambda self, *a, **k: pytest.fail('不该提问'))
    auto.run_auto(os.fspath(book), parts=1, yes=False)
    assert sorted(called) == [1, 4, 5, 6]                 # 模板没对上的那一集 + 全书最后 3 集（书尾告别）
    plan = {p['num']: p for p in jload(tmp_path / 'work' / '测试书' / 'plan.json')}
    p1 = plan['001']
    assert p1['tail_how'].startswith('片尾(语音识别+大模型)') and 5.5 < p1['dur'] - p1['tail_cut'] < 7.5
    assert any('由大模型判定' in f for f in p1['flags'])
    out = capsys.readouterr().out
    assert '照常导出' in out and '核对建议' in out           # 影响不大：不停，照常导出，并写好核对建议


def test_trim_is_default_same_names_and_never_stops(book, tmp_path, monkeypatch, capsys):
    """默认逐个修剪：成品和原始文件同名、不转码；原始文件不完整也不停，写进“需要核对.txt”；
    再跑全部跳过；cut 只重写改到的那个文件。"""
    from cutaudio import auto, scan
    from cutaudio.common import jload, kept_len, load_config
    from cutaudio.review import run_fix
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (True, 'Ollama 就绪'))
    bad = book / '0003-第002集 标题2.m4a'
    zero_middle(bad)
    auto.run_auto(os.fspath(book), yes=True)                   # 不抛 SystemExit：没有停
    log = capsys.readouterr().out
    assert '不打断' in log and '已停止' not in log and '统一编码' not in log
    out = tmp_path / 'output' / '测试书'
    names = sorted(f.name for f in book.glob('*.m4a'))
    assert sorted(f.name for f in out.glob('*.m4a')) == names and not list(out.glob('*.m4b'))
    work = tmp_path / 'work' / '测试书'
    assert not (work / 'normalized').exists() or not list((work / 'normalized').iterdir())   # 没转码
    plan = {p['idx']: p for p in jload(work / 'plan.json')}
    eps = jload(work / 'scan.json')['episodes']
    for e in eps:
        got = scan.probe(os.fspath(out / e['file']))
        assert got['dur'] == pytest.approx(kept_len(plan[e['idx']]), abs=0.3), e['file']
        assert got['codec'] == 'aac'
    first = [e for e in eps if e['num'] == 1][0]
    assert scan.probe(os.fspath(out / first['file']))['dur'] < first['end'] - 10        # 片头片尾确实剪掉了
    notes = (out / '需要核对.txt').read_text(encoding='utf-8')
    assert bad.name in notes and '原始文件缺数据' in notes
    report = (out / '处理报告.txt').read_text(encoding='utf-8')
    assert '需要核对：' in report and '和原始文件同名' in report

    capsys.readouterr()
    auto.run_auto(os.fspath(book), yes=True)
    assert '成品已是最新' in capsys.readouterr().out

    cfg = load_config(os.fspath(tmp_path / 'configs' / '测试书.yaml'))
    mt = {f.name: f.stat().st_mtime for f in out.glob('*.m4a')}
    last = max(eps, key=lambda e: e['num'])
    before = scan.probe(os.fspath(out / last['file']))['dur']
    run_fix(cfg, [str(last['num']), '0:20-0:30'])
    changed = [f.name for f in out.glob('*.m4a') if f.stat().st_mtime != mt[f.name]]
    assert changed == [last['file']]
    assert scan.probe(os.fspath(out / last['file']))['dur'] == pytest.approx(before - 10, abs=0.5)


def test_merge_with_mixed_codecs_transcodes_only_for_merging(book, tmp_path, monkeypatch, capsys):
    """有一个文件采样率不同：逐个修剪的成品保持原样；合并时才把它转成和多数一致，拼出的 m4b 章节齐全。"""
    import subprocess
    import imageio_ffmpeg
    from cutaudio import auto, scan
    from cutaudio.common import jload
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (True, 'Ollama 就绪'))
    odd = book / '0004-第003集 标题3.m4a'
    tmp = odd.with_name('x.m4a')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-i', os.fspath(odd), '-ar', '22050',
                    '-c:a', 'aac', '-b:a', '48k', os.fspath(tmp)], check=True)
    tmp.replace(odd)
    auto.run_auto(os.fspath(book), yes=True, merge=True, parts=1)
    log = capsys.readouterr().out
    assert '编码不一致' in log and '把 1 个文件转成' in log
    out = tmp_path / 'output' / '测试书'
    assert scan.probe(os.fspath(out / odd.name))['sr'] == 22050                 # 逐个修剪的成品没动
    m4b = out / '合并' / '测试书.m4b'
    info = scan.probe(os.fspath(m4b))
    assert [c['title'] for c in info['chapters']] == ['片花'] + [f'第{i:03d}集 标题{i}' for i in range(1, N + 1)]
    trims = {os.path.basename(o['file']): o['got'] for o in jload(tmp_path / 'work' / '测试书' / 'trim_outputs.json')}
    assert info['dur'] == pytest.approx(sum(trims.values()), abs=1.0)
    for c, f in zip(info['chapters'], sorted(trims)):
        assert c['end'] - c['start'] == pytest.approx(trims[f], abs=0.3)


def test_read_span_reads_the_right_seconds(tmp_path):
    """跳读 [60,70) 秒：和原始信号逐样本对齐（不偏），长度正好 10 秒。"""
    from cutaudio.verify import read_span
    from test_pipeline import noise, write_m4a
    f = tmp_path / 'a.m4a'
    src = noise(7, 120.0)
    write_m4a(f, src)
    x = read_span(os.fspath(f), 60.0, 70.0)
    ref = src[60 * SR:70 * SR]
    best = max(range(-800, 801, 4), key=lambda k: abs(float(np.dot(x[4000 + k:4000 + k + 100000], ref[4000:104000]))))
    assert abs(len(x) - 10 * SR) < SR // 20 and abs(best) <= 16                        # 偏差不超过 1 毫秒
    assert np.corrcoef(x[4000:104000], ref[4000:104000])[0, 1] > 0.5                 # 48k 编码后的白噪声，相关 0.7 左右


def test_version_flag(capsys):
    from cutaudio import cli
    import sys
    old = sys.argv
    sys.argv = ['ca', '--version']
    try:
        cli.main()
    finally:
        sys.argv = old
    out = capsys.readouterr().out
    assert out.startswith('cutaudio v') and '未安装' not in out          # 装好的包（包名 cutaudiobook）认得出版本


def test_review_page_lists_plays_and_cuts(book, tmp_path, monkeypatch):
    """核对网页：列出要核对的地方、给出试听片段、点一下就剪（只重写这一个文件）。"""
    import json as _json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from cutaudio import auto, scan
    from cutaudio.common import load_config
    from cutaudio.ui import make_handler
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (True, 'Ollama 就绪'))
    zero_middle(book / '0003-第002集 标题2.m4a')                   # 造一处要核对的：原始文件缺数据
    auto.run_auto(os.fspath(book), yes=True)
    cfg = load_config(os.fspath(tmp_path / 'configs' / '测试书.yaml'))
    srv = ThreadingHTTPServer(('127.0.0.1', 0), None)
    port = srv.server_address[1]
    srv.RequestHandlerClass = make_handler(cfg, 'tok', port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{port}'
    get = lambda u: urllib.request.urlopen(urllib.request.Request(base + u, headers={'X-Token': 'tok'}))
    try:
        assert '要核对的地方' in urllib.request.urlopen(base + '/?t=tok').read().decode('utf-8')
        xs = _json.loads(get('/items').read())
        it = next(x for x in xs if '0003-第002集' in x['file'])
        assert it['level'] == '要看' and it['num'] == 2 and it['playable']
        r = get('/clip?num=2&w=out&part=head')
        assert r.headers['Content-Type'] == 'audio/wav' and len(r.read()) > SR
        out = tmp_path / 'output' / '测试书' / '0003-第002集 标题2.m4a'
        other = tmp_path / 'output' / '测试书' / '0004-第003集 标题3.m4a'
        before, t_other = scan.probe(os.fspath(out))['dur'], other.stat().st_mtime
        req = urllib.request.Request(base + '/cut', data=_json.dumps({'num': 2, 'tokens': ['0:20-0:30']}).encode(), method='POST',
                                     headers={'X-Token': 'tok', 'Content-Type': 'application/json'})
        urllib.request.urlopen(req).read()
        assert scan.probe(os.fspath(out))['dur'] == pytest.approx(before - 10, abs=0.5)
        assert other.stat().st_mtime == t_other                     # 别的文件不动
    finally:
        srv.shutdown()


def test_bad_file_and_failed_cut_do_not_stop_the_book(book, tmp_path, monkeypatch, capsys):
    """一个读不了的文件不能让整本书扫描停下；一个文件剪不了不能让整次导出停下，下次再运行会重试。"""
    from cutaudio import auto, trim
    monkeypatch.setattr(auto, 'check_ollama', lambda cfg: (True, 'Ollama 就绪'))
    (book / '9999-坏文件.mp3').write_bytes(b'not audio at all' * 100)
    real = trim.cut_file
    bad = '0004-第003集 标题3.m4a'

    def flaky(src, dst, *a, **k):
        if os.path.basename(src) == bad:
            raise RuntimeError('模拟剪切失败')
        return real(src, dst, *a, **k)
    monkeypatch.setattr(trim, 'cut_file', flaky)
    auto.run_auto(os.fspath(book), yes=True)
    out = tmp_path / 'output' / '测试书'
    names = {f.name for f in out.glob('*.m4a')}
    assert '0003-第002集 标题2.m4a' in names and len(names) == 7
    assert (out / bad).read_bytes() == (book / bad).read_bytes()          # 剪不了的先放原文件，不能少一集
    notes = (out / '需要核对.txt').read_text(encoding='utf-8')
    assert '9999-坏文件.mp3' in notes and '读不了' in notes
    assert '剪切失败' in notes and bad in notes
    # 修好以后再运行：只重剪失败的那个，扫描不因坏文件每次重做
    monkeypatch.setattr(trim, 'cut_file', real)
    capsys.readouterr()
    auto.run_auto(os.fspath(book), yes=True)
    log = capsys.readouterr().out
    assert '已扫描过' in log and '新剪 1' in log
    assert (out / bad).read_bytes() != (book / bad).read_bytes()


def test_existing_config_follows_renamed_book_folder(tmp_path):
    """书的文件夹改了名：沿用已有配置时，把配置里已经不存在的 input 改成这次的文件夹；旧文件夹还在就不动。"""
    import yaml
    from cutaudio.auto import follow_moved_book
    (tmp_path / 'configs').mkdir()
    new = tmp_path / 'books' / '示例书.某作者.演播某主播'
    new.mkdir(parents=True)
    p = tmp_path / 'configs' / '示例书.yaml'
    p.write_text('input: "books/有声小说-示例书-旧名"\nbook: {title: 示例书}\n# 注释留着\n', encoding='utf-8')
    assert follow_moved_book(os.fspath(p), os.fspath(new))
    text = p.read_text(encoding='utf-8')
    assert yaml.safe_load(text)['input'] == 'books/示例书.某作者.演播某主播' and '# 注释留着' in text
    assert not follow_moved_book(os.fspath(p), os.fspath(new))          # 已经对上了
    other = tmp_path / 'books' / '另一个'
    other.mkdir()
    assert not follow_moved_book(os.fspath(p), os.fspath(other))        # 原来的文件夹还在：不动
