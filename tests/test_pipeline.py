"""用合成音频把整条流程跑一遍：扫描 -> 找片头片尾 -> 定切点 -> 无损导出 -> 校验。

每集 = 固定片头 + 各不相同的“正文” + 固定片尾，全部是程序生成的噪声，不含任何真实录音。
语音识别换成一个什么都听不到的假模型，所以这里验证的是指纹、切点换算、无损剪切和章节，
不验证报幕和主播插话（那部分的规则在 test_rules.py 里）。
"""
import json
import os
import subprocess
import numpy as np
import pytest

pytestmark = pytest.mark.slow

SR = 16000
N, INTRO, BODY, OUTRO = 8, 8.0, 50.0, 6.0


def noise(seed, secs):
    """带起伏的带限噪声：每个种子一段独一无二的声音。"""
    rng = np.random.default_rng(seed)
    n = int(secs * SR)
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    X[(f < 300) | (f > 3400)] = 0
    x = np.fft.irfft(X, n)
    env = np.interp(np.arange(n), np.linspace(0, n, int(secs * 4) + 2), rng.uniform(0.2, 1.0, int(secs * 4) + 2))
    x = x * env
    return (x / np.abs(x).max() * 0.5).astype(np.float32)


def write_m4a(path, x):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-',
                    '-c:a', 'aac', '-b:a', '48k', os.fspath(path)], input=x.tobytes(), check=True)


class DeafModel:
    def transcribe(self, x, **kw):
        return iter(()), None


def test_full_pipeline_on_synthetic_book(make_cfg, tmp_path, monkeypatch, capsys):
    from cutaudio import refine, scan, analyze, export, verify
    book = tmp_path / 'books' / '测试书'
    book.mkdir(parents=True)
    intro, outro, gap = noise(1001, INTRO), noise(1002, OUTRO), np.zeros(int(0.6 * SR), np.float32)
    for i in range(1, N + 1):
        write_m4a(book / f'测试书 第{i}集 标题{i}.m4a', np.concatenate([intro, gap, noise(i, BODY), gap, outro]))
    cfg = make_cfg(book={'title': '测试书', 'author': '作者', 'narrator': '演播'}, parts=2, export_episodes=True,
                   head_window=30, tail_window=30, head_listen=40, tail_listen=40)
    monkeypatch.setattr('cutaudio.asr._asr', DeafModel())
    monkeypatch.setattr(refine, 'screen_model', lambda cfg: '')

    eps = scan.run_scan(cfg)
    assert [e['numstr'] for e in eps] == [f'{i:03d}' for i in range(1, N + 1)]
    assert eps[4]['title'] == '标题5'

    analyze.run_analyze(cfg)
    ana = json.load(open(os.path.join(cfg['work'], 'analysis.json'), encoding='utf-8'))
    assert ana['summary']['head']['hit'] == N and ana['summary']['tail']['hit'] == N
    for r in ana['regions'].values():
        assert r['head_end'] == pytest.approx(INTRO, abs=1.0)

    refine.run_refine(cfg)
    plan = json.load(open(os.path.join(cfg['work'], 'plan.json'), encoding='utf-8'))
    total = INTRO + BODY + OUTRO + 1.2
    for p in plan:
        assert INTRO - 0.5 <= p['head_cut'] <= INTRO + 1.5, p        # 片头剪干净，正文不多剪
        assert total - OUTRO - 1.5 <= p['tail_cut'] <= total - OUTRO + 0.5, p
    assert os.path.exists(os.path.join(cfg['output'], '剪切报告.csv'))

    export.run_merge(cfg)
    mo = export.merge_dir(cfg)                    # 合并成 m4b 的成品单独放在 合并/
    outs = sorted(f for f in os.listdir(mo) if f.endswith('.m4b'))
    assert len(outs) == 2
    chapters, dur = [], 0.0
    for f in outs:
        info = scan.probe(os.path.join(mo, f))
        chapters += [c['title'] for c in info['chapters']]
        dur += info['dur']
        assert info['tags'].get('album') == '测试书'
    assert chapters == [f'第{i:03d}集 标题{i}' for i in range(1, N + 1)]
    assert dur == pytest.approx(sum(p['tail_cut'] - p['head_cut'] for p in plan), abs=1.0)
    assert sorted(os.listdir(os.path.join(mo, '逐集')))[0].startswith('001 标题1')

    capsys.readouterr()
    verify.run_verify(cfg)
    assert f'：0 / {N}' in capsys.readouterr().out                  # 成品里不再有片头片尾

    # 什么都没改再导出：每一卷都跳过，文件不动
    m4b = [os.path.join(mo, f) for f in outs]
    ep_dir = os.path.join(mo, '逐集')
    first_ep = os.path.join(ep_dir, sorted(os.listdir(ep_dir))[0])
    mt = {f: os.path.getmtime(f) for f in m4b + [first_ep]}
    capsys.readouterr()
    export.run_merge(cfg)
    assert capsys.readouterr().out.count('未变，跳过') == 2
    assert all(os.path.getmtime(f) == t for f, t in mt.items())

    # 人工修正最后一集的开头（多剪 2 秒）：只重写它所在的第 2 卷，第 1 卷和第 1 卷的逐集文件不动，分卷不挪
    import csv
    from cutaudio.review import fix_path
    last = plan[-1]
    with open(fix_path(cfg), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['集数', '标题', '开头剪到', '结尾从', '备注'])
        w.writerow([last['num'], '', f"{last['head_cut'] + 2.0:.2f}", '', ''])
    refine.run_refine(cfg)
    capsys.readouterr()
    export.run_merge(cfg)
    log = capsys.readouterr().out
    assert log.count('未变，跳过') == 1 and outs[0] in log.split('未变，跳过')[0]
    assert os.path.getmtime(m4b[0]) == mt[m4b[0]] and os.path.getmtime(first_ep) == mt[first_ep]
    assert os.path.getmtime(m4b[1]) > mt[m4b[1]]
    info2 = scan.probe(m4b[1])
    k2 = len(info2['chapters'])
    assert info2['dur'] == pytest.approx(sum(p['tail_cut'] - p['head_cut'] for p in plan[-k2:]) - 2.0, abs=1.0)
    chapters2 = [c['title'] for f in m4b for c in scan.probe(f)['chapters']]
    assert chapters2 == chapters

    # 命令行微调：最后一集从中间剪掉 10 秒（成品里的 0:20-0:30）。不重新精修，只重写第 2 卷，逐集文件也跟着变
    from cutaudio.review import run_fix
    capsys.readouterr()
    run_fix(cfg, [str(int(last['num'])), '0:20-0:30'])
    log = capsys.readouterr().out
    assert log.count('未变，跳过') == 1 and '===== refine' not in log
    info3 = scan.probe(m4b[1])
    assert info3['dur'] == pytest.approx(info2['dur'] - 10, abs=1.5)
    assert [c['title'] for c in info3['chapters']] == [c['title'] for c in info2['chapters']]
    ch = info3['chapters'][-1]
    last_ep = os.path.join(ep_dir, sorted(os.listdir(ep_dir))[-1])
    assert scan.probe(last_ep)['dur'] == pytest.approx(ch['end'] - ch['start'], abs=0.3)

    # 改成整本一个文件、关掉逐集导出后重新导出：上次的分卷和逐集文件都被清掉，不会重复
    cfg['export_episodes'] = False
    export.run_merge(cfg, parts=1)
    assert sorted(f for f in os.listdir(mo) if f.endswith('.m4b')) == ['测试书.m4b']
    assert not os.path.exists(os.path.join(mo, '逐集'))
    assert len(scan.probe(os.path.join(mo, '测试书.m4b'))['chapters']) == N

    # 原文件只读：流程跑完后原始分集一个不少
    assert len(list(book.glob('*.m4a'))) == N


def test_cut_uses_real_container_not_extension(tmp_path):
    """后缀写成 .mp3、里面其实是 MP4/AAC 的文件：按里面的格式剪，文件名不变；真正的 mp3 照旧。"""
    from cutaudio import scan, trim
    m4a = tmp_path / '第1集.m4a'
    write_m4a(m4a, noise(7, 20.0))
    fake = tmp_path / '第2集.mp3'
    fake.write_bytes(m4a.read_bytes())
    real = tmp_path / '第3集.mp3'
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-i', os.fspath(m4a), '-c:a', 'libmp3lame',
                    os.fspath(real)], check=True)
    assert [trim.out_format(os.fspath(f)) for f in (m4a, fake, real)] == ['ipod', 'ipod', 'mp3']
    for f, codec in ((m4a, 'aac'), (fake, 'aac'), (real, 'mp3')):
        dst = tmp_path / 'out' / f.name
        got = trim.cut_file(os.fspath(f), os.fspath(dst), [(5.0, 15.0)], False, 20.0)
        assert got == pytest.approx(10.0, abs=0.3)
        assert scan.probe(os.fspath(dst))['codec'].startswith(codec)
    (tmp_path / '坏的.mp3').write_bytes(b'not audio')
    assert trim.out_format(os.fspath(tmp_path / '坏的.mp3')) == 'mp3'      # 探测不出来：按后缀


def test_output_gets_the_right_extension(tmp_path, make_cfg):
    """后缀和内容不符的，成品用对的后缀；以前版本留下的错后缀成品只改名；改完会撞名的不改。"""
    import json

    from cutaudio import trim
    from cutaudio.common import wpath
    m4a = tmp_path / 'a.m4a'
    write_m4a(m4a, noise(7, 20.0))
    cfg = make_cfg()
    book = cfg['input']
    os.makedirs(book, exist_ok=True)
    data = m4a.read_bytes()
    for n in ('第1集.mp3', '第2集.m4a', '第3集.mp3', '第3集.m4a'):
        with open(os.path.join(book, n), 'wb') as f:
            f.write(data)
    with open(os.path.join(book, '第4集.mp3'), 'wb') as f:
        f.write(b'ID3' + bytes(200))
    ext = lambda n: trim.right_ext(os.path.join(book, n))
    assert [ext(n) for n in ('第1集.mp3', '第2集.m4a', '第3集.mp3', '第3集.m4a', '第4集.mp3')] == ['.m4a', '.m4a', '.mp3', '.m4a', '.mp3']

    s = dict(path=os.path.join(book, '第1集.mp3'), key='k', sig='1', dur=20.0)
    e = dict(idx=0, num=1, title='', src='k', start=0.0, end=20.0)
    p = dict(idx=0, num='1', head_cut=5.0, tail_cut=15.0, dur=20.0, flags=[], head_how='', tail_how='')
    for n, v in (('scan.json', dict(sources=[s], episodes=[e])), ('plan.json', [p])):
        with open(wpath(cfg, n), 'w', encoding='utf-8') as f:
            json.dump(v, f)
    o = trim.run_trim(cfg)[0]
    assert o['file'].endswith('第1集.m4a') and o['got'] == pytest.approx(10.0, abs=0.3)
    # 装成旧版本的样子：后缀是错的
    old = dict(o, file=o['file'][:-4] + '.mp3')
    os.replace(o['file'], old['file'])
    with open(wpath(cfg, trim.OUT_NAME), 'w', encoding='utf-8') as f:
        json.dump([old], f)
    ino = os.stat(old['file']).st_ino
    assert not trim.names_ok(cfg, [old])
    new = trim.run_trim(cfg)
    assert [x['file'] for x in new] == [o['file']] and trim.names_ok(cfg, new)
    assert os.stat(o['file']).st_ino == ino and not os.path.exists(old['file'])
