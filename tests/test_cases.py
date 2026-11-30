"""公开的回归样本（tests/cases/*.yaml）：真实遇到过的文件名样子、剪口难例，改规则时一条都不能退化。
样本怎么写、怎么加，见 docs/回归样本.md。"""
import json
from pathlib import Path

import pytest
import yaml

from cutaudio.common import DEFAULTS
from cutaudio.scan import build_episodes, naming

CASES = Path(__file__).parent / 'cases'


def load(name):
    return yaml.safe_load((CASES / name).read_text(encoding='utf-8'))


def _sources(files):
    out = []
    for i, f in enumerate(files):
        if isinstance(f, dict):
            name, tag, chs = f['file'], f.get('tag') or '', f.get('chapters') or []
        else:
            (name, tag), chs = f, []
        chapters = [dict(start=60.0 * k, end=60.0 * (k + 1), title=t) for k, t in enumerate(chs)]
        out.append(dict(path=name, key=f'k{i}', chapters=chapters, tags=dict(title=tag) if tag else {}))
    return out[::-1]                              # 打乱：倒过来给，看程序自己排不排得对


@pytest.mark.parametrize('c', load('naming.yaml'), ids=lambda c: c['case'])
def test_naming(c):
    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['book']['title'] = c['title']
    src = _sources(c['files'])
    eps = build_episodes(cfg, src)
    exp = c['expect']
    if 'how' in exp:
        assert naming(cfg, src)['how'] == exp['how']
    if 'nums' in exp:
        assert [e['num'] for e in eps] == exp['nums']
    if 'titles' in exp:
        assert [e['title'] for e in eps][:len(exp['titles'])] == exp['titles']
    if 'untouched' in exp:
        assert [e['num'] for e in eps if e['untouched']] == exp['untouched']
    if 'desc' in exp:
        assert exp['desc'] in naming(cfg, src)['desc']


def _common(lines):
    """skeleton 里每一行是一句每集都有的话；同一句话在不同集里的几种说法写成一个列表。"""
    from cutaudio import skeleton as K
    out = set()
    for line in lines:
        variants = [K.norm(v) for v in (line if isinstance(line, list) else [line])]
        out |= K.common_grams(variants * (3 if len(variants) < 3 else 1))
    return out


@pytest.mark.parametrize('c', load('cuts.yaml'), ids=lambda c: c['case'])
def test_cuts(c):
    from collections import Counter
    from cutaudio import skeleton as K
    if c['kind'] == 'anchor':
        sents = [tuple(x) for x in c['sentences']]
        got = K.tail_anchor(sents, _common(c['skeleton']), float(c['window']))
        assert got == c['expect']
    elif c['kind'] == 'credits':
        assert K.credits_end([tuple(x) for x in c['head']], _common(c['skeleton'])) == c['expect']
    else:
        row = dict(idx=0, num='0001', dur=630.0, **c['row'])
        m = dict(off=0.0, **c['m'])
        m['tv'] = [tuple(x) for x in m.get('tv') or []]
        m['hv'] = [tuple(x) for x in m.get('hv') or []]
        e = dict(idx=0, num=1, untouched=False, head_pre=0.0, tail_post=0.0, start=0.0, end=630.0)
        cnt = Counter()
        K.judge(dict(book=dict(title='示例书')), e, row, m, True, cnt)
        exp = c['expect']
        for k in ('head_cut', 'tail_cut', 'flags'):
            if k in exp:
                assert row[k] == exp[k], k
        if 'count' in exp:
            assert cnt[exp['count']] == 1
