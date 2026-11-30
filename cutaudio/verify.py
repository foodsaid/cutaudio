"""校验成品有没有残留片头/片尾。
有全书骨架（每集固定的开场白、结束语）的书：均匀抽几十章（逐个修剪时抽几十个文件），转写开头、结尾几秒，
看还有没有骨架里的话——听的是文字，不会把垫在正文下面的片尾音乐当成残留。
没有骨架的书：照旧用发现阶段的音频模板逐章再匹配一遍。"""
import os, shutil
import numpy as np
from .common import FFPS, SR, fine_bits, jload, pool, wpath
from . import analyze as A
from .scan import probe, _decode


def _check(a):
    path, templates = a
    x = np.load(path).astype(np.float32) / 32768
    return len(A.locate(fine_bits(x).astype(np.int8), templates)) if len(x) > SR * 3 else 0


SPOT = 40
HEAD_S, TAIL_S = 12.0, 15.0


def _spot_items(cfg, trim):
    """要抽查的 (名字, 文件, 起, 止)：逐个修剪是每个成品文件；合并是 m4b 里的每一章。"""
    if trim:
        from .trim import OUT_NAME
        return [(os.path.basename(o['file']), o['file'], 0.0, o.get('got') or o['want']) for o in jload(wpath(cfg, OUT_NAME))]
    items = []
    for o in jload(wpath(cfg, 'outputs.json')):
        for ch in probe(o['file'])['chapters']:
            items.append((f"{os.path.basename(o['file'])} {ch['title']}", o['file'], ch['start'], ch['end']))
    return items


def _left(sents, common, head):
    from . import skeleton as K
    for _, _, t in sents:
        n = K.norm(t)
        if head:
            n = n[n.index('集') + 1:] if n.startswith('第#集') else n      # 保留的报幕不算
        if K.is_skeleton(n, common):
            return t
    return None


def read_span(f, a, b):
    """读 f 的 [a,b) 秒（16k 单声道）：先跳到 a 前一点再解码，几十小时的 m4b 里抽一章也很快。"""
    import av
    with av.open(f) as c:
        st = c.streams.audio[0]
        c.seek(int(max(0.0, a - 2.0) / st.time_base), stream=st, backward=True)
        rs = av.AudioResampler(format='flt', layout='mono', rate=SR)
        out, t0 = [], None
        for fr in c.decode(st):
            t = float(fr.pts * st.time_base) if fr.pts is not None else None
            if t is not None and t >= b:
                break
            for o in rs.resample(fr):
                if t0 is None:
                    t0 = t if t is not None else a
                out.append(o.to_ndarray().reshape(-1))
    if not out:
        return np.zeros(0, np.float32)
    x = np.concatenate(out).astype(np.float32)
    return x[max(0, int((a - t0) * SR)):int((b - t0) * SR)]


def spot_check(cfg, trim, k=SPOT):
    """抽查：返回 dict(checked, bad=[(名字, 头/尾, 听到的话)])；没有骨架返回 None。"""
    from . import refine as R
    from . import skeleton as K
    sk = K.load(cfg)
    if not sk:
        return None
    hc, tc = set(sk.get('head_grams') or []), set(sk.get('tail_grams') or []) | set(sk.get('head_grams') or [])
    items = _spot_items(cfg, trim)
    pick = items[::max(1, len(items) // k)][:k]
    bad = []
    R._S.tier = R.screen_model(cfg) or ''
    for name, f, a, b in pick:
        for side, lo, hi, common in (('开头', a, min(b, a + HEAD_S), hc), ('结尾', max(a, b - TAIL_S), b, tc)):
            if not common:
                continue
            y = read_span(f, lo, hi)
            y = np.concatenate([np.zeros(SR // 2, np.float32), y, np.zeros(SR // 2, np.float32)])
            sents = R.transcribe_long(cfg, y)[0]
            hit = _left(sents, common, side == '开头')
            if hit:
                bad.append((name, side, hit))
    return dict(checked=len(pick), bad=bad)


def run_verify(cfg, trim=False):
    sc = spot_check(cfg, trim)
    if sc is not None:
        print(f"按全书骨架抽查 {sc['checked']} {'个文件' if trim else '章'}的开头、结尾：" +
              ('都没有残留' if not sc['bad'] else f"{len(sc['bad'])} 处还有固定的话"))
        for name, side, t in sc['bad'][:20]:
            print(f'    {name} {side}：{t[:40]}')
        return dict(spot=True, checked=sc['checked'], bad=[[n, s, t[:40]] for n, s, t in sc['bad']])
    if trim:
        return dict(spot=True, checked=0, bad=None)
    outs = jload(wpath(cfg, 'outputs.json'))
    T = []
    for side in ('head', 'tail'):
        p = wpath(cfg, f'templates_{side}.npz')
        if os.path.exists(p):
            T += [t.astype(np.float32) for t in np.load(p).values() if len(t) >= 4 * FFPS]   # 短模板易误报，不用于校验
    vdir = os.path.join(cfg['work'], 'verify')
    shutil.rmtree(vdir, ignore_errors=True); os.makedirs(vdir)
    jobs, names, idx = [], {}, 0
    for o in outs:
        info = probe(o['file'])
        eps = []
        for ch in info['chapters']:
            eps.append(dict(idx=idx, start=ch['start'], end=ch['end'])); names[idx] = (os.path.basename(o['file']), ch['title']); idx += 1
        jobs.append((o['file'], 'v', eps, 25, 20, vdir))
    with pool(min(8, len(jobs))) as ex:
        res = list(ex.map(_decode, jobs))
    hours = sum(r[1] for r in res) / 3600
    print(f'成品共 {len(outs)} 个文件，{idx} 章，{hours:.1f} 小时')
    result = dict(files=len(outs), chapters=idx, hours=hours, bad=None)
    if not T:
        print('本书没有固定片头片尾模板，跳过残留检查'); return result
    paths = [os.path.join(vdir, f'{i:05d}_{s}.npy') for i in range(idx) for s in ('head', 'tail')]
    with pool(16) as ex:
        hits = list(ex.map(_check, [(p, T) for p in paths], chunksize=16))
    bad = sorted({i // 2 for i, h in enumerate(hits) if h})
    print(f'章节交界处仍匹配到片头/片尾的章数：{len(bad)} / {idx}')
    for i in bad[:30]:
        print('   ', names[i][0], names[i][1])
    shutil.rmtree(vdir, ignore_errors=True)
    result['bad'] = [f'{names[i][0]} {names[i][1]}' for i in bad]
    return result
