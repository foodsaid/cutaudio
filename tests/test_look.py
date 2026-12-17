"""先看要不要剪（ca look）、误剪基准对比（scripts/baseline.py）、找模板时只算用得到的指纹。"""
import os
import sys

import numpy as np
import pytest
from test_pipeline import SR, DeafModel, noise, write_m4a

from cutaudio import look

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts'))


def row(num, head=0.0, tail=0.0, flags=(), cuts=None):
    p = dict(num=num, title='', dur=600.0, head_cut=head, tail_cut=600.0 - tail, head_how='', tail_how='', flags=list(flags))
    return dict(p, cuts=cuts) if cuts else p


def test_verdicts():
    clean = [row(str(i), head=0.2) for i in range(60)]                        # 零点几秒的不算要剪
    assert look.judge(clean, 1000)['kind'] == 'none'
    assert '不用剪' in look.lines('示例书', clean, 1000)[0]
    few = clean[:58] + [row('58', tail=40.0), row('59', flags=['开头疑似主播插话，未能确定正文起点'])]
    j = look.judge(few, 1000)
    assert (j['kind'], j['cut'], j['unsure']) == ('few', 1, 1)
    assert any('第 58 集' in x and '最后 40 秒' in x for x in look.lines('示例书', few, 1000))
    most = [row(str(i), head=12.0, tail=6.0, cuts=[[20.0, 32.0]] if i == 3 else None) for i in range(60)]
    j = look.judge(most, 1000)
    assert j['kind'] == 'most' and (j['head'], j['tail']) == (12.0, 6.0)
    assert j['minutes'] == pytest.approx((18 * 60 + 12) / 60 * 1000 / 60)
    out = look.lines('示例书', most, 1000, dict(tail_examples=['感谢收听'], head_examples=[]))
    assert '约 303 分钟' in out[0] and any('感谢收听' in x for x in out) and out[-1].endswith('ca auto 示例书')
    unsure = clean[:59] + [row('59', flags=['开头疑似主播插话，未能确定正文起点'])]       # 只有拿不准的：不能说“不用剪”
    assert look.judge(unsure, 1000)['kind'] == 'few' and any('拿不准' in x for x in look.lines('示例书', unsure, 1000))


@pytest.mark.slow
@pytest.mark.parametrize('ads', [True, False])
def test_look_on_synthetic_book(make_cfg, tmp_path, monkeypatch, ads):
    from cutaudio import refine
    book = tmp_path / 'books' / '测试书'
    book.mkdir(parents=True)
    intro, outro, gap = noise(1001, 8.0), noise(1002, 6.0), np.zeros(int(0.6 * SR), np.float32)
    for i in range(1, 13):
        body = noise(i, 50.0)
        write_m4a(book / f'测试书 第{i}集 标题{i}.m4a', np.concatenate([intro, gap, body, gap, outro]) if ads else body)
    cfg = make_cfg(book={'title': '测试书'}, head_window=30, tail_window=30, head_listen=40, tail_listen=40)
    monkeypatch.setattr('cutaudio.asr._asr', DeafModel())
    monkeypatch.setattr(refine, 'screen_model', lambda cfg: '')
    out = look.run_look(cfg, n=8)
    assert '抽了 8 集' in out[0] and ('结论：要剪' in out[0]) == ads and ('结论：不用剪' in out[0]) != ads
    assert not os.path.exists(os.path.join(cfg['work'], 'look'))              # 临时数据看完就删
    assert not os.path.exists(os.path.join(cfg['work'], 'plan.json')) and not os.path.exists(cfg['output'])


def test_fingerprints_only_when_needed(make_cfg, monkeypatch):
    """没有固定片头片尾的书：只算找模板要看的几十集，其余的不算。"""
    from cutaudio import analyze
    from cutaudio.common import jdump, jload, wpath
    cfg = make_cfg()
    n = 200
    os.makedirs(wpath(cfg, 'win'), exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        for side in ('head', 'tail'):
            np.save(wpath(cfg, 'win', f'{i:05d}_{side}.npy'), rng.integers(-3000, 3000, SR * 6, dtype=np.int16))
    eps = [dict(idx=i, start=0.0, end=6.0, head_pre=0.0, tail_post=0.0, untouched=False) for i in range(n)]
    jdump(dict(episodes=eps, sources=[]), wpath(cfg, 'scan.json'))
    monkeypatch.setattr('cutaudio.scan.ensure_windows', lambda *a: 0)
    seen, real = [], analyze.load_fps
    monkeypatch.setattr(analyze, 'load_fps', lambda cfg, eps, side: seen.extend(e['idx'] for e in eps) or real(cfg, eps, side))
    analyze.run_analyze(cfg)
    assert len(seen) == 80 and not any(jload(wpath(cfg, 'analysis.json'))['regions'].values())


def test_baseline_compare():
    import baseline
    old = [baseline.brief(row(str(i), head=10.0)) for i in range(4)]
    new = [dict(r) for r in old]
    new[1]['head'] = 10.2                       # 听不出来的差别不算
    new[2]['head'] = 11.0
    new[3]['cuts'] = [[20.0, 25.0]]
    diff, only = baseline.compare(old, new[1:])
    assert [a['num'] for a, _ in diff] == ['2', '3'] and only == ['0']
    assert '开头 10.0' in baseline.show(*diff[0]) and '开头 11.0' in baseline.show(*diff[0])
