"""单模型（Qwen3-ASR）的结尾定位，和剪完逐集重听。

定位：每个字都有时间，从全书学来的结束语往前找到它的第一个字，剪在它前面那个停顿里。
重听：对齐模型给的字时间偶尔差零点几秒，“好了”两个字就会留在成品里。所以每一集都把剪口前的几秒再听一遍，
和剪之前听到的正文逐字对：多出结束语的字就往前挪一个停顿，少了正文的字就往后挪，直到对上。"""
import re
from difflib import SequenceMatcher

import numpy as np

from .common import SR, quiet_point
from .skeleton import like_outro

STRIP = re.compile(r'[\W_]+')
GREET = re.compile(r'(好了|好啦|行了|好嘞|好的|好吧|好|嗯|那么|那)$')      # 结束语前面常带的一两个字
LISTEN = 10.0
ROUNDS = 4


def chars(words):
    """[(字, 起, 止)] -> 去掉标点的字串，和每个字的 (起, 止, 这个字前面有没有标点)。"""
    s, pos, brk = '', [], True
    for w, a, b in words:
        t = STRIP.sub('', w)
        for k, c in enumerate(t):
            s += c
            pos.append((a + (b - a) * k / len(t), a + (b - a) * (k + 1) / len(t), brk and k == 0))
        brk = bool(STRIP.search(w)) if t else True
    return s, pos


def outro_index(s, brk, common, bi=(), extra=30, g=4):
    """结束语从 s 的第几个字开始；没有返回 None。common：全书结束语的四字片段，brk：各字前面有没有标点。
    它后面对不上的字超过 extra 个（对上的多于 12 个字时放宽到 60 个，容得下片尾歌词），就当是正文里碰巧说到的。"""
    hit = [False] * len(s)
    for i in range(len(s) - g + 1):
        if s[i:i + g] in common:
            hit[i:i + g] = [True] * g
    i = None
    for k in [k for k, h in enumerate(hit) if h and (k == 0 or not hit[k - 1])]:
        n = sum(hit[k:])
        if len(s) - k - n <= (2 * extra if n >= 12 else extra):
            i = k
            break
    # 个别字听错（“播讲完毕”听成“不讲门壁”）、四字片段对不上时，用两字片段宽松地比，从最早像结束语的短句算起
    for k in range(max(0, len(s) - 45), len(s) if i is None else i):
        if brk[k] and like_outro(s[k:], bi):
            i = k
            break
    if i is None:
        return None
    j = i
    while j > 0 and i - j < 12 and s[j - 1:j + 1] in bi:
        j -= 1
    if not GREET.fullmatch(s[j:j + 2]):
        for k in range(j, max(-1, j - 7), -1):    # 退到这个短句的开头：“咱们今天的节目就……”
            if brk[k]:
                j = k
                break
    m = GREET.search(s[:j])
    if m and brk[m.start()]:
        j = m.start()
    return j


def pauses(vs, lo, hi):
    """lo~hi 之间的停顿 [(起, 止)]，含两端。vs：人声段。"""
    e = [lo] + [t for a, b in vs if b > lo and a < hi for t in (max(a, lo), min(b, hi))] + [hi]
    return [(a, b) for a, b in zip(e[::2], e[1::2]) if b - a >= 0.1]


def voiced(vs, words):
    """人声段，加上识别出来、人声检测却漏掉的短话（“怎么可能？”）：不然会从它前面剪。"""
    out = []
    for a, b in sorted([tuple(v) for v in vs] + [(a, b) for _, a, b in words if b - a < 0.8]):
        if out and a <= out[-1][1] + 0.1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def cut_in(x, p):
    """停顿 p 里剪在哪：正文说完后留约 0.3 秒，取那附近最安静处。"""
    a, b = p
    if b - a < 0.25:
        return (a + b) / 2
    q, _ = quiet_point(x, a + min(0.15, (b - a) / 3), min(a + 0.5, b - 0.05))
    return float(min(max(q, a), b))


def choose(ps, t, t_next):
    """哪个停顿是结束语第一个字（时间 t）前面的：停顿结束处离 t 最近的；不能晚过结束语的第三个字（t_next）。"""
    ok = [k for k, p in enumerate(ps) if p[1] <= t_next - 0.05]
    return min(ok, key=lambda k: abs(ps[k][1] - t)) if ok else None


def locate_tail(x, words, vs, common, bi):
    """x：集尾窗口，words：窗口内的字时间。返回 dict(ta 开口处, tq 剪口, ps 附近各停顿里的剪口, pk 现在用第几个,
    st 正文最后的字, ot 结束语的字)，没有结束语返回 None。"""
    s, pos = chars(words)
    i = outro_index(s, [p[2] for p in pos], common, bi)
    if i is None:
        return None
    t, W = pos[i][0], len(x) / SR
    if i == 0:                                    # 听到的范围一开头就是结束语
        return dict(ta=t, tq=max(0.0, t - 0.3), ps=[], pk=None, st='', ot=s[:20])
    vs = voiced(vs, words)
    ps = pauses(vs, max(0.0, pos[max(0, i - 12)][0]), min(W, pos[min(len(pos) - 1, i + 8)][1]))
    k = choose(ps, t, pos[min(len(pos) - 1, i + 2)][0])
    cuts = [round(cut_in(x, p), 3) for p in ps]
    if k is None or ps[k][1] < pos[max(0, i - 1)][0] - 0.3:
        q, _ = quiet_point(x, max(0.0, pos[i - 1][1] - 0.1), t + 0.02)      # 没有停顿：正文连着结束语说
        cuts = sorted(cuts + [round(float(q), 3)])
        k = cuts.index(round(float(q), 3))
        ta = t
    else:
        ta = ps[k][1]
    return dict(ta=ta, tq=cuts[k], ps=cuts, pk=k, st=s[max(0, i - 30):i], ot=s[i:i + 20])


def extra_chars(heard, story, outro, reach=8):
    """重听剪口前听到 heard，原来正文以 story 结尾、后面接 outro：多听到结束语几个字（正数）、少了正文几个字（负数）。
    同音字、漏一两个字都容得下；对不上返回 None。"""
    story, outro = story.replace('儿', ''), outro.replace('儿', '')          # “一点”“一点儿”两次听写常不一样
    h, full, n = STRIP.sub('', heard).replace('儿', '')[-24:], story + outro, len(story)
    if not story:
        return None
    if not h:
        return 0                                  # 剪口前几秒只有音乐：正文早说完了，也没有结束语
    best = None
    for k in range(-min(reach, n - 1), min(reach, len(outro)) + 1):
        ref = full[:n + k][-len(h):]
        tail = sum(a == b for a, b in zip(h[::-1][:4], ref[::-1][:4])) / min(4, len(h), len(ref))
        sc = SequenceMatcher(None, h, ref, autojunk=False).ratio() + tail
        if best is None or sc > best[0] + 1e-9 or (abs(sc - best[0]) < 1e-9 and abs(k) < abs(best[1])):
            best = (sc, k)
    return best[1] if best[0] >= 0.9 else None


def fix_tail(listen, cuts, k, story, outro):
    """从第 k 个剪口开始重听、挪动，直到剪口前正好是正文结尾。listen(剪口秒) -> 听到的字。
    返回 (最后用的第几个, 多/少几个字, 听了几次)。一个字的出入（儿化、语气词、截掉的尾音）不算。"""
    seen = {}
    while len(seen) < ROUNDS:
        d = extra_chars(listen(cuts[k]), story, outro)
        seen[k] = d
        if d is None or abs(d) < 1 or (d == -1):
            break
        n = k - 1 if d > 0 else k + 1
        if not 0 <= n < len(cuts) or n in seen:
            break
        k = n
    good = {i: d for i, d in seen.items() if d is not None}
    if not good:
        return k, None, len(seen)
    k = min(good, key=lambda i: (abs(good[i]), good[i]))
    return k, good[k], len(seen)


def fix_head(listen, vs, ann, is_ann, back=0.25, reach=12.0, strict=None):
    """报幕开口处 ann 准不准：从那里听几秒，第一句就得是“第几集”。不是（前面的片头歌把时间带偏了），
    就从后面每处人声开始的地方挨个听，取最后一处以“第几集”开头的；还不行就每半秒听一次。返回开口处，找不到返回 None。
    strict：每半秒听的时候用的更严的判断（可能正好从报幕半中间听起，要听到“第”字）。"""
    strict = strict or is_ann
    at = listen(max(0.0, ann - back))
    if strict(at):
        return ann
    for t in (ann - 0.6, ann - 1.2, ann - 1.8, ann - 2.6):      # “第……六百集”：“第”字说得轻、后面还顿了一下，往前找
        if t > -0.6 and strict(listen(max(0.0, t - back))):
            return max(0.0, t)
    if is_ann(at):
        return ann
    for s in [s for s, _ in vs if ann + 0.3 < s <= ann + reach][::-1]:
        if is_ann(listen(s - back)):
            return s
    t = ann + reach                               # 片头是歌、人声不断：每半秒听一次
    while t > ann - 3.0:
        if strict(listen(max(0.0, t - back))):
            return max(0.0, t)
        t -= 0.5
    return None


def clip(x, t, secs=LISTEN):
    """剪口前 secs 秒，后面垫半秒静音（成品就是在这里结束的）。"""
    return np.concatenate([x[int(max(0.0, t - secs) * SR):int(t * SR)], np.zeros(SR // 2, np.float32)]).astype(np.float32)
