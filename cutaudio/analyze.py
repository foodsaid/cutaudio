"""第 2 步：自动发现重复的片头/片尾模板，并在每集首尾窗口里定位。

指纹对帧相位敏感，所以窗口用 12.5ms 细分辨率保存，匹配时在 4 个相位里取最好的。
"""
import numpy as np
from scipy.signal import fftconvolve, find_peaks
from .common import FFPS, FPS, PH, SR, fine_bits, jdump, jload, pool, wpath


def _fp(path):
    x = np.load(path).astype(np.float32) / 32768
    return fine_bits(x).astype(np.int8)


def load_fps(cfg, eps, side):
    paths = [wpath(cfg, 'win', f"{e['idx']:05d}_{side}.npy") for e in eps]
    with pool(16) as ex:
        return list(ex.map(_fp, paths, chunksize=8))


class Fps:
    """各集的指纹，用到哪些集才算哪些：指纹占了这一步几乎全部时间，而找模板只看几十集。"""
    def __init__(self, cfg, eps, side):
        self.cfg, self.eps, self.side, self.got = cfg, eps, side, {}

    def need(self, idxs):
        miss = [i for i in idxs if i not in self.got]
        if miss:
            self.got.update(zip(miss, load_fps(self.cfg, [self.eps[i] for i in miss], self.side)))

    def __getitem__(self, i):
        self.need([i])
        return self.got[i]


def picked(idxs):
    """找模板时抽哪些集两两比对。"""
    return sorted({idxs[int(round(k))] for k in np.linspace(0, len(idxs) - 1, min(40, len(idxs)))})


def pm(b):
    return b.astype(np.float32) * 2 - 1


def mf(X, T):
    """模板 T（50ms 帧）在 X（50ms 帧）上的匹配分数曲线。"""
    if len(X) < len(T):
        return np.zeros(0, np.float32)
    return fftconvolve(X, T[::-1], mode='valid', axes=0).sum(1) / T.size


def mf_fine(F, T):
    """F：细分辨率 ±1 指纹；返回细时间轴上的分数曲线（各相位交织）。"""
    n = len(F) // PH
    out = np.full(n * PH, -1.0, np.float32)
    for r in range(PH):
        s = mf(F[r::PH][:n], T)
        out[r:r + len(s) * PH:PH] = s
    return out


def thr_of(T):
    return max(0.20, 9.2 / np.sqrt(T.size))


def common(FA, FB, minlen=2.0, thr=0.4):
    """FA、FB 细分辨率 ±1 指纹；返回 FA 中与 FB 重复的区间（细帧下标）。"""
    A = FA[::PH]
    best = (-1, None)
    for r in range(PH):
        B = FB[r::PH]
        if len(A) < FPS * minlen or len(B) < FPS * minlen:
            return []
        c = fftconvolve(A, B[::-1], mode='full', axes=0).sum(1)
        if c.max() > best[0]:
            best = (c.max(), (B, c))
    B, c = best[1]
    out = []
    for lag in np.argsort(c)[-3:][::-1]:
        sh = lag - (len(B) - 1)
        i0 = max(0, sh); j0 = i0 - sh; n = min(len(A) - i0, len(B) - j0)
        if n < FPS * minlen:
            continue
        s = (A[i0:i0 + n] * B[j0:j0 + n]).mean(1)
        k = np.convolve(s, np.ones(FPS) / FPS, 'same')
        g = k > thr
        idx = np.flatnonzero(np.diff(np.r_[0, g.astype(int), 0]))
        for a, b in zip(idx[::2], idx[1::2]):
            if b - a >= FPS * minlen:
                out.append(((i0 + a) * PH, (i0 + b) * PH))
    out.sort()
    m = []
    for r in out:
        if not m or r[0] >= m[-1][1]:
            m.append(r)
    return m


def discover(fps, idxs, existing, clip, max_new=8):
    """在 idxs 这些集里抽样两两比对，提炼新的模板（细分辨率切片）。"""
    if len(idxs) < 2:
        return []
    S = picked(idxs)
    cands = []
    for k in range(len(S)):
        A = pm(fps[S[k]])
        for d in (1, 2):
            if k + d < len(S):
                lo, hi = clip(S[k])           # 模板只取本集范围内的部分，不含边距
                for a, b in common(A, pm(fps[S[k + d]])):
                    a, b = max(a, lo), min(b, hi)
                    if b - a >= 2 * FFPS:
                        cands.append(A[a:b].copy())
    cands.sort(key=len, reverse=True)
    acc, new = list(existing), []
    for c in cands:
        dup = False
        for T in acc:
            big, small = (T, c) if len(T) >= len(c) else (c, T)
            s = mf_fine(big, small[::PH])
            if len(s) and s.max() >= 0.45:
                dup = True; break
        if not dup:
            acc.append(c); new.append(c)
            if len(new) >= max_new:
                break
    return new


def consensus(fps, idxs, templates, rounds=2):
    """多集对齐后逐位多数表决：抵消各集不同的背景音，得到更干净的模板。"""
    out = []
    for TF in templates:
        cur = TF
        for _ in range(rounds):
            acc, n = np.zeros_like(TF), 0
            for i in idxs:
                F = pm(fps[i]); s = mf_fine(F, cur[::PH])
                if not len(s):
                    continue
                p = int(np.argmax(s))
                if s[p] >= thr_of(cur[::PH]) + 0.08 and p + len(TF) <= len(F):
                    acc += F[p:p + len(TF)]; n += 1
                    if n >= 80:
                        break
            if n < 5:
                break
            cur = np.where(acc >= 0, 1, -1).astype(np.float32)
        out.append(cur)
    return out


def locate(fp, templates):
    F0 = pm(fp)
    hits = []
    for ti, TF in enumerate(templates):
        T = TF[::PH]
        pad = (len(TF) // 3) // PH * PH       # 两端补零：允许模板在窗口边缘只露出一部分
        F = np.concatenate([np.zeros((pad, 16), np.float32), F0, np.zeros((pad, 16), np.float32)])
        s = mf_fine(F, T)
        if not len(s):
            continue
        pk, pr = find_peaks(np.r_[-1, s, -1], height=thr_of(T), distance=max(1, len(TF) // 2))
        for p, h in zip(pk - 1 - pad, pr['peak_heights']):
            hits.append((max(0, p) / FFPS, min(len(F0), p + len(TF)) / FFPS, float(h), ti))
    hits.sort()
    return hits


def chain(hits, gap=3.0):
    m = []
    for a, b, sc, ti in hits:
        if m and a - m[-1][1] <= gap:
            m[-1][1] = max(m[-1][1], b); m[-1][2] = max(m[-1][2], sc)
        else:
            m.append([a, b, sc])
    return m


def region(side, hits, winlen, pre, post):
    """把命中串成片头/片尾区域。返回窗口内秒数 (a, b, score, 备注)。
    pre/post：窗口在集首之前、集尾之后多取的边距秒数。
    固定口播之前（片头）或之后（片尾）若还有主播插话，一律算进要剪的范围。"""
    ch = chain(hits)
    if side == 'head':
        for a, b, sc in ch:
            if a <= pre + 5.0 and b > pre + 1.0:
                return (pre, b, sc, '', None)
        for a, b, sc in ch:                      # 片头出现得晚：前面是主播插话
            if a <= pre + 60.0 and sc >= 0.5:
                return (pre, b, sc, f'片头前有{a - pre:.0f}秒内容', None)
    else:
        end = winlen - post
        good = [c for c in ch if c[0] < end - 1.0 and (c[1] >= end - 15.0 or c[2] >= 0.5)]
        if good:
            a, b, sc = good[0]                   # 默认取最早的一处：其后到集尾都不是正文
            # 其余各处也记下：最早那处可能是正文中间插的平台水印，精修时听一下其后是不是正文再定
            cands = [[round(float(x[0]), 3), round(float(x[1]), 3), round(float(x[2]), 2)] for x in good]
            return (a, end, sc, f'片尾后还有{end - b:.0f}秒内容' if end - b > 15 else '', cands)
    return None


def run_analyze(cfg):
    from .scan import ensure_windows
    ensure_windows(cfg)
    scan = jload(wpath(cfg, 'scan.json'))
    eps = scan['episodes']
    active = [e['idx'] for e in eps if not e['untouched']]
    res = {e['idx']: {} for e in eps}
    summary, fpsd, wld, tpl = {}, {}, {}, {}
    # 第一轮：分别在集首、集尾发现模板
    for side in ('head', 'tail'):
        fps = Fps(cfg, eps, side)
        wl = [len(np.load(wpath(cfg, 'win', f"{e['idx']:05d}_{side}.npy"), mmap_mode='r')) / SR for e in eps]
        if side == 'head':
            clip = lambda i, fps=fps: (int(eps[i]['head_pre'] * FFPS), len(fps[i]))
        else:
            clip = lambda i, fps=fps: (0, len(fps[i]) - int(eps[i]['tail_post'] * FFPS))
        templates, hit, todo = [], set(), list(active)
        for rnd in range(4):
            if len(todo) > 1:
                fps.need(picked(todo))
            new = discover(fps, todo, templates, clip)
            if not new:
                break                             # 第一轮就没有：这一头没有固定的片头片尾，其余的集不用算指纹
            fps.need(active)
            templates += consensus(fps, todo[::max(1, len(todo) // 240)], new)
            for i in active:
                if i not in hit and region(side, locate(fps[i], templates), wl[i], eps[i]['head_pre'], eps[i]['tail_post']):
                    hit.add(i)
            miss = [i for i in active if i not in hit]
            runs, cur = [], []
            for i in miss:                        # 连续 >=3 集未命中：可能是另一种版本，再发现一轮
                if cur and i - cur[-1] > 1:
                    if len(cur) >= 3: runs.append(cur)
                    cur = []
                cur.append(i)
            if len(cur) >= 3: runs.append(cur)
            if not runs:
                break
            todo = max(runs, key=len)
        if len(hit) < max(3, 0.02 * len(active)):   # 支持数太少，不可信
            templates = []
        fpsd[side], wld[side], tpl[side] = fps, wl, templates
        np.savez(wpath(cfg, f'templates_{side}.npz'), *[t.astype(np.int8) for t in templates])
    # 第二轮：片头、片尾模板合在一起匹配（有的集结尾放的是片头口播，反之亦然）
    allt = [t for t in tpl['head'] + tpl['tail'] if len(t) >= 4 * FFPS]
    for side in ('head', 'tail'):
        fps, wl = fpsd[side], wld[side]
        n, lens, scs, notes = 0, [], [], 0
        if allt:
            fps.need(active)
        for i in active:
            e = eps[i]
            r = region(side, locate(fps[i], allt), wl[i], e['head_pre'], e['tail_post']) if allt else None
            if not r:
                continue
            a, b, sc, note, cands = r
            n += 1; lens.append(b - a); scs.append(sc); notes += bool(note)
            if side == 'head':                    # 换算成“相对本集开头”的秒数
                res[i]['head_end'] = round(float(b - e['head_pre']), 3)
            else:
                off = e['end'] - e['start'] - (wl[i] - e['tail_post'])
                res[i]['tail_start'] = round(float(off + a), 3)
                if cands:
                    res[i]['tail_cands'] = [[round(off + x0, 3), round(off + x1, 3), x2] for x0, x1, x2 in cands]
            res[i][side + '_score'] = round(float(sc), 2)
            if note:
                res[i][side + '_note'] = note
        summary[side] = dict(templates=len(tpl[side]), hit=n, total=len(active),
                             median_len=round(float(np.median(lens)), 1) if lens else 0)
        nm = '片头' if side == 'head' else '片尾'
        print(f"{nm}：模板 {len(tpl[side])} 个，命中 {n}/{len(active)} 集，典型长度 {summary[side]['median_len']} 秒"
              + (f"，匹配分 最低 {min(scs):.2f} / 中位 {np.median(scs):.2f}；位置不寻常 {notes} 集" if scs else ''))
    jdump(dict(regions=res, summary=summary), wpath(cfg, 'analysis.json'))
