"""不报集数、不用剪的书：正文里的数字不当报幕；先抽样听；剪的时候封面有问题、剪不了，也不能少一集。"""
import json
import os
import subprocess

import pytest

from cutaudio import refine as R


def book(n):
    eps = [dict(idx=i, numstr=f'{i + 1:04d}', title='', start=0.0, end=400.0, untouched=False, head_pre=0.0) for i in range(n)]
    cache = {str(i): dict(v=R.RV, hc=0.0, hh='', fl=[], tc=400.0, th='', ht='') for i in range(n)}
    return eps, cache


@pytest.mark.parametrize('mode', ['keep', 'cut'])
def test_numbers_in_story_are_not_announcements(mode):
    eps, cache = book(400)
    cache['9'].update(hc=1.6, hk=0.31, hh='报幕「十几」')
    cache['30'].update(hc=8.2, hk=6.6, hh='片头口播+报幕(按集数找到)', fl=['开头8秒片头口播已剪（和全书片头不同），建议试听'])
    cache['40'].update(hc=12.0, hk=10.5, hh='片头+报幕「四级」', fl=['报幕后无明显停顿'])
    cache['50'].update(hc=30.0, hk=2.0, mc=[[4.0, 30.0]], hh='报幕「第五十一集」+主播插话26s(停顿规则)', fl=['报幕后插话26秒（停顿规则）'])
    p = R.build_plan(eps, cache, mode)
    assert [(p[i]['head_cut'], p[i]['head_how'], p[i]['flags']) for i in (9, 30)] == [(0.0, '', [])] * 2
    assert (p[40]['head_cut'], p[40]['head_how'], p[40]['flags']) == (10.5, '片头', [])      # 有片头的照样剪片头
    assert p[50]['head_cut'] > 0                                          # 听到主播插话的不动
    assert cache['9']['hh'] == '报幕「十几」'                               # 识别结果不改


def test_real_announcements_still_count():
    eps, cache = book(400)
    for i in range(20):                               # 5% 的集报了集数：照常剪
        cache[str(i)].update(hc=12.0, hk=10.0, hh='片头口播+报幕(按集数找到)')
    assert R.build_plan(eps, cache)[3]['head_cut'] == 10.0


def test_sample_first():
    eps, cache = book(1000)
    regs = {str(i): {} for i in range(1000)}
    pick = R.sample_first({}, eps, regs)
    ids = [e['idx'] for e in pick]
    assert R.SAMPLE <= len(ids) <= R.SAMPLE + R.BOOK_END and ids[0] == 0 and ids[-3:] == [997, 998, 999]
    assert R.sample_first({'check_all': True}, eps, regs) is None
    assert R.sample_first({}, eps[:200], regs) is None                      # 小书直接逐集听
    assert R.sample_first({}, eps, dict(regs, **{'5': {'head_end': 8.0}})) is None
    assert R.nothing_to_cut({}, pick, cache)
    cache[str(ids[7])]['fl'] = ['开头疑似主播插话，未能确定正文起点']
    assert not R.nothing_to_cut({}, pick, cache)


def run_book(monkeypatch, make_cfg, n=400, skeleton=None, **user):
    """跑一遍 run_refine，逐集识别换成假的，返回真正听了哪些集。"""
    from cutaudio import skeleton as K
    from cutaudio.common import wpath
    cfg = make_cfg(**user)
    eps, cache = book(n)
    os.makedirs(cfg['work'], exist_ok=True)
    with open(wpath(cfg, 'analysis.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(regions={str(i): {} for i in range(n)}), f)
    heard = []

    def many(cfg, todo, regs, srcs, c, *a, **k):
        heard.extend(e['idx'] for e in todo)
        c.update({str(e['idx']): cache[str(e['idx'])] for e in todo})
    monkeypatch.setattr(R, 'load_scan', lambda *a, **k: dict(episodes=eps, sources=[]))
    monkeypatch.setattr(R, 'refine_many', many)
    monkeypatch.setattr(R, 'screen_model', lambda cfg: '')
    monkeypatch.setattr(R, 'finish_plan', lambda *a, **k: None)
    monkeypatch.setattr(K, 'ensure', lambda cfg: skeleton)
    monkeypatch.setattr(K, 'apply', lambda *a: None)
    R.run_refine(cfg)
    with open(wpath(cfg, 'plan_auto.json'), encoding='utf-8') as f:
        plan = json.load(f)
    assert len(plan) == n and all(p['head_cut'] == 0 and p['tail_cut'] == 400.0 for p in plan)
    return heard


def test_clean_book_is_not_heard_one_by_one(monkeypatch, make_cfg):
    assert len(run_book(monkeypatch, make_cfg)) < 110
    first = run_book(monkeypatch, make_cfg)
    assert first == []                                     # 再运行一次：都有结果了
    rest = run_book(monkeypatch, make_cfg, check_all=True)
    assert len(rest) == 400 - 102                          # 写了 check_all：上次跳过的补听


def test_book_with_fixed_lines_is_heard_in_full(monkeypatch, make_cfg):
    assert sorted(run_book(monkeypatch, make_cfg, skeleton={'tail_grams': ['x']})) == list(range(400))


def ff(*args):
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', *map(os.fspath, args)], check=True)


@pytest.fixture
def webp_cover_m4a(tmp_path):
    """封面标着 JPEG、里面是 WebP 的 m4a：先放一张同样大小的 JPEG，再把字节换掉。"""
    jpg, webp, src = tmp_path / 'c.jpg', tmp_path / 'c.webp', tmp_path / 'src.m4a'
    ff('-f', 'lavfi', '-i', 'testsrc=s=320x320', '-frames:v', '1', '-q:v', '2', jpg)
    ff('-f', 'lavfi', '-i', 'testsrc=s=64x64', '-frames:v', '1', webp)
    ff('-f', 'lavfi', '-i', 'sine=d=20', '-i', jpg, '-map', '0:a', '-map', '1:v', '-c:a', 'aac', '-c:v', 'copy',
       '-disposition:v:0', 'attached_pic', src)
    a, b, d = jpg.read_bytes(), webp.read_bytes(), src.read_bytes()
    assert len(b) < len(a) and d.count(a) == 1
    src.write_bytes(d.replace(a, b + bytes(len(a) - len(b))))
    return src


def test_mislabelled_cover_does_not_lose_the_episode(webp_cover_m4a, tmp_path, monkeypatch):
    from cutaudio import scan, trim
    for name, jpeg in (('a.m4a', True), ('b.m4a', False)):
        if not jpeg:
            monkeypatch.setattr(trim, 'real_jpeg', lambda *a: None)
        dst = tmp_path / 'out' / name
        assert trim.cut_file(os.fspath(webp_cover_m4a), os.fspath(dst), [(5.0, 15.0)], True, 20.0) == pytest.approx(10.0, abs=0.3)
        assert scan.probe(os.fspath(dst))['cover'] is jpeg
    assert sorted(os.listdir(tmp_path / 'out')) == ['a.m4a', 'b.m4a']       # 不留临时文件


def test_failed_cut_keeps_the_original(tmp_path, make_cfg, monkeypatch, capsys):
    from cutaudio import notes, trim
    from cutaudio.common import wpath
    cfg = make_cfg()
    os.makedirs(cfg['input'], exist_ok=True)
    src = os.path.join(cfg['input'], '第1集.m4a')
    ff('-f', 'lavfi', '-i', 'sine=d=20', '-c:a', 'aac', src)
    s = dict(path=src, key='k', sig='1', dur=20.0)
    e = dict(idx=0, num=1, title='', src='k', file='第1集.m4a', start=0.0, end=20.0)
    p = dict(idx=0, num='1', head_cut=5.0, tail_cut=15.0, dur=20.0, flags=[], head_how='', tail_how='')
    for n, v in (('scan.json', dict(sources=[s], episodes=[e])), ('plan.json', [p])):
        with open(wpath(cfg, n), 'w', encoding='utf-8') as f:
            json.dump(v, f)
    good = trim.cut_file

    def boom(*a):
        raise RuntimeError('写不出来')
    monkeypatch.setattr(trim, 'cut_file', boom)
    o = trim.run_trim(cfg)[0]
    with open(src, 'rb') as a, open(o['file'], 'rb') as b:
        assert o['whole'] and a.read() == b.read()
    assert '其中失败 1' in capsys.readouterr().out
    assert any('没剪的原文件' in x['what'] for x in notes.build(cfg)[0])
    monkeypatch.setattr(trim, 'cut_file', good)
    o = trim.run_trim(cfg)[0]                         # 再运行一次会重试
    assert not o.get('err') and o['got'] == pytest.approx(10.0, abs=0.3)
