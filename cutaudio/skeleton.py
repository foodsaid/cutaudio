"""全书骨架：很多书每集的开头、结尾都是同一套话（“欢迎收听……第 N 集”“……感谢您的收听，请听下集”）。
从全书均匀抽几十集，找出几乎每集都有的那几句，当作这本书自己的剪切标识。"""
import re
from collections import Counter

from .common import SR, cn2int, load_scan, wpath, jdump, jload_cache

PUNC = re.compile(r'[\W_]+')
NUM_TOKEN = re.compile(r'[0-9零〇一二两兩三四五六七八九十百千]+')
G = 4                    # 用 4 个字的片段比较：容得下个别字听错
SAMPLE = 30
SV = 11                  # 骨架核对规则的版本：改了就加 1，已精修的书重跑时按新规则再核对一遍
COMMON = 0.6             # 抽样里至少六成的集都有，才算骨架


def norm(t):
    return NUM_TOKEN.sub('#', PUNC.sub('', t or ''))


def grams(t):
    return {t[i:i + G] for i in range(len(t) - G + 1)}


def sample(eps, k=SAMPLE):
    eps = [e for e in eps if not e['untouched']]
    if len(eps) <= k:
        return eps
    return [eps[round(i * (len(eps) - 1) / (k - 1))] for i in range(k)]


def listen(cfg, e, head_sec=60.0):
    """一集的开头 head_sec 秒、集尾窗口，逐句转写（快模型；结果落盘，重跑不再识别）。"""
    from . import refine as R
    x, y = R.load_windows(cfg, e)
    if R.use_qwen(cfg):
        from .qwen import set_windows
        set_windows(e, x, y)
        return ([list(z) for z in R.transcribe_long(cfg, x)[0]], [list(z) for z in R.transcribe_long(cfg, y)[0]], len(y) / SR)
    x = x[:int(head_sec * SR)]

    def _h():
        return [list(z) for z in R.transcribe_long(cfg, x)[0]]

    def _t():
        s = [z for z in R.transcribe_long(cfg, y)[0] if z[1] <= (blk[0][0] if blk else 1e9) + 0.3]
        return [list(z) for z in s + blk]
    blk = R.asr_cached(cfg, f"sk_b{e['idx']}", lambda: [list(z) for z in final_block(cfg, y)])
    head = R.asr_cached(cfg, f"sk_h{e['idx']}:{head_sec:.0f}", _h)
    tail = R.asr_cached(cfg, f"sk_t2_{e['idx']}", _t)
    return head, tail, len(y) / SR


def final_block(cfg, y, pause=2.0, within=40.0):
    """集尾最后一段人声（前面有 pause 秒以上的停顿、在最后 within 秒里）单独识别。
    垫在片尾音乐上的结束语放在长片段里识别常被整句丢掉，单独听几乎都认得出。返回 [(起, 止, 文本)]，没有就是 []。"""
    from . import refine as R
    import numpy as np
    W = len(y) / SR
    vs = R.vad(y)
    starts = [vs[i][0] for i in range(1, len(vs)) if vs[i][0] - vs[i - 1][1] >= pause and vs[i][0] >= W - within]
    if not starts:
        return []
    a = max(0.0, starts[-1] - 0.3)
    clip = np.concatenate([np.zeros(SR // 2, np.float32), y[int(a * SR):]])
    for vf in (True, False):
        sg, _ = R.asr_model(cfg).transcribe(clip, language='zh', vad_filter=vf, condition_on_previous_text=False,
                                            initial_prompt='以下是普通话有声小说的录音。')
        out = [(a + float(z.start) - 0.5, a + float(z.end) - 0.5, z.text.strip()) for z in sg
               if z.text.strip() and not R.HALLU.search(z.text)]
        if out:
            return out
    return []


def common_grams(docs, ratio=COMMON):
    df = Counter(g for d in docs for g in grams(d))
    need = max(2, int(ratio * len(docs) + 0.999))
    return {g for g, n in df.items() if n >= need}


def phrases(sents, common):
    """每集里被骨架片段盖住的句子，原样留一份当“代表句”。"""
    out = []
    for a, b, t in sents:
        n = norm(t)
        gs = grams(n)
        if gs and len(gs & common) >= max(2, 0.5 * len(gs)):
            out.append(t)
    return out


def learn(cfg, progress=True):
    from . import refine as R
    eps = load_scan(cfg)['episodes']
    pick = sample(eps)
    from .scan import ensure_windows
    ensure_windows(cfg, pick)
    tier = R._S.tier
    R._S.tier = R.screen_model(cfg) or ''
    got = []
    try:
        from concurrent.futures import ThreadPoolExecutor
        scr = R._S.tier

        def one(e):
            R._S.tier = scr
            return (e, *listen(cfg, e))
        with ThreadPoolExecutor(R.asr_threads(cfg)) as ex:
            for k, g in enumerate(ex.map(one, pick)):
                got.append(g)
                if progress and (k + 1) % 10 == 0:
                    print(f'  已听 {k + 1}/{len(pick)} 集', flush=True)
    finally:
        R._S.tier = tier
        R.asr_flush(cfg)
    hc = common_grams([norm(''.join(t for _, _, t in h)) for _, h, _, _ in got])
    tc = common_grams([norm(''.join(t for _, _, t in tl)) for _, _, tl, _ in got])
    # 代表句：抽样里出现最多的那种写法
    hp = Counter(p for _, h, _, _ in got for p in dict.fromkeys(phrases(h, hc)))
    tp = Counter(p for _, _, tl, _ in got for p in dict.fromkeys(phrases(tl, tc)))
    bi = learn_bi([norm(''.join(t for _, _, t in tl)) for _, _, tl, _ in got], tc)
    sk = dict(engine='qwen' if R.use_qwen(cfg) else 'whisper', n=len(got), head_grams=sorted(hc), tail_grams=sorted(tc), tail_bi=sorted(bi),
              head_examples=[p for p, _ in hp.most_common(5)], tail_examples=[p for p, _ in tp.most_common(5)])
    jdump(sk, wpath(cfg, 'skeleton.json'))
    return sk, got


def starts_on(t, common, n=7, need=5):
    """t（已规整）是不是以骨架里的话开头：前 n 个字里至少 need 个被骨架片段盖住。
    结束语中间常夹着每集不同的话（“我是剧中某某的扮演者某某”），整句比不上，开头却总是一样的。"""
    if len(t) < G:
        return False
    hit = [False] * len(t)
    for i in range(len(t) - G + 1):
        if t[i:i + G] in common:
            hit[i:i + G] = [True] * G
    return sum(hit[:n]) >= min(need, len(t))


class Phrases(set):
    """骨架片段（4 个字的），另带一份两个字的片段 bi：结束语里总有几个字每集听错得不一样
    （“播讲完毕”听成“部讲明必”），4 个字的片段学不全，整句比不上时用 bi 宽松地比。"""
    def __init__(self, items=(), bi=()):
        super().__init__(items)
        self.bi = frozenset(bi)


def bigrams(t):
    return {t[i:i + 2] for i in range(len(t) - 1)}


def learn_bi(texts, common, lead=12, share=0.4):
    """抽样各集的结尾（已规整的全文）里，从第一个骨架片段往前 lead 个字到最后，四成以上的集都有的两字片段。"""
    c, n = Counter(), 0
    for t in texts:
        t = t[-80:]
        pos = [i for i in range(len(t) - G + 1) if t[i:i + G] in common]
        if pos:
            n += 1
            c.update(bigrams(t[max(0, pos[0] - lead):]))
    return {g for g, k in c.items() if n >= 5 and k >= share * n}


def like_outro(t, bi):
    """t（已规整，一直到集尾）像不像整段结束语：开头两个字就是结束语的字，全文至少一半的字对得上、对上 4 处以上。"""
    if len(t) < 6 or t[:2] not in bi:
        return False
    hit, k = [False] * len(t), 0
    for i in range(len(t) - 1):
        if t[i:i + 2] in bi:
            hit[i:i + 2] = [True] * 2
            k += 1
    return k >= 4 and sum(hit) >= 0.5 * len(t)


def is_skeleton(t, common):
    n = norm(t)
    gs = grams(n)
    return bool(gs) and (len(gs & common) >= max(2, 0.5 * len(gs)) or starts_on(n, common))


def tail_anchor(sents, common, W, within=40.0):
    """集尾窗口里，第一句落在骨架上（或以骨架的话开头）的句子的开头（窗口内秒数），要求在最后 within 秒内。"""
    bi = getattr(common, 'bi', ())
    for i, (a, b, t) in enumerate(sents):
        if a >= W - within and (is_skeleton(t, common) or like_outro(norm(''.join(z[2] for z in sents[i:])), bi)):
            return a
    return None


def anchor_before_song(sents, common, W, within=60.0, extra=30):
    """整段集尾的转写里找结束语开口处。至少两句对得上骨架，而且它后面不属于结束语的话不超过 extra 个字
    （片尾歌词、花絮）；更多就可能是正文，不认。"""
    ok = [i for i, (a, b, t) in enumerate(sents) if a >= W - within and is_skeleton(t, common)]
    if not ok or len(norm(''.join(sents[i][2] for i in ok))) < 12:
        return None
    rest = ''.join(norm(sents[i][2]) for i in range(ok[0], len(sents)) if i not in ok)
    return sents[ok[0]][0] if len(rest) <= extra else None


# ---------- 按骨架核对、补剪 ----------

def speech(vs, a, b):
    return sum(max(0.0, min(y, b) - max(x, a)) for x, y in vs)


def uncovered(t, common):
    """t（已规整）里没被骨架片段盖住的字数。"""
    hit = [False] * len(t)
    for i in range(len(t) - G + 1):
        if t[i:i + G] in common:
            hit[i:i + G] = [True] * G
    return hit.count(False)


def walk_back(cfg, y, common, back=40.0, max_k=8):
    """从最后一段人声往前，一段一段加进来单独识别，直到听到正文为止。
    结束语紧跟正文、垫在音乐上时，长片段识别常整句漏掉，这样一小段一小段听几乎都认得出。
    返回结束语开口处（y 内秒数），没有就是 None。"""
    from . import refine as R
    import numpy as np
    vs = R.vad(y)
    if not vs:
        return None
    last = vs[-1][1]
    cand = [v for v in vs if v[0] >= last - back]
    b = min(len(y) / SR, last + 1.0)
    best = None
    for k in range(1, min(max_k, len(cand)) + 1):
        a = max(0.0, cand[-k][0] - 0.3)
        clip = np.concatenate([np.zeros(SR // 2, np.float32), y[int(a * SR):int(b * SR)], np.zeros(SR // 2, np.float32)])
        t = ''
        for vf in (True, False):
            sg, _ = R.asr_model(cfg).transcribe(clip, language='zh', vad_filter=vf, condition_on_previous_text=False,
                                                initial_prompt='以下是普通话有声小说的录音。')
            t = norm(''.join(z.text for z in sg if not R.HALLU.search(z.text)))
            if t:
                break
        if not t:
            continue
        if starts_on(t, common) or like_outro(t, getattr(common, 'bi', ())):
            best = cand[-k][0]              # 这一段以结束语开头：结束语至少从这里开始
            continue
        if uncovered(t, common) > max(2, 0.1 * len(t)):
            break                           # 听到正文了（个别字听错不算）
    return best


def onset(vs, t):
    """字时间 t 对应的真正开口处。识别常把停顿算进后一个字：“（说完）……好了”的“好了”从上一句末尾算起。
    t 落在人声段的末尾 0.4 秒内或停顿里时，取下一段人声的开头。"""
    for a, b in vs:
        if t < b - 0.4 or t <= a + 0.15:
            return max(a, t)
    return t


def outro_by_words(cfg, y, bi, secs=20.0):
    """最后 secs 秒人声带字时间地转写一遍，从哪个字起一直到最后像整段结束语；返回那个字的开口处（y 内秒数）或 None。"""
    from . import refine as R
    vs = R.vad(y)
    if not vs:
        return None
    a, b = max(0.0, vs[-1][1] - secs), min(len(y) / SR, vs[-1][1] + 1.0)
    words = [w for w in R.transcribe_words(cfg, y[int(a * SR):int(b * SR)], R.NEUTRAL_PROMPT) if norm(w[0])]
    for i in range(len(words)):
        if like_outro(norm(''.join(w[0] for w in words[i:])), bi):
            return onset(vs, a + float(words[i][1]))
    return None


def credits_end(head, common, within=45.0):
    """开头的固定开场白（出品、改编、制作……）说完的时刻：最后一句几乎全落在骨架上的句子的结尾。"""
    ce = None
    for a, b, t in head:
        if a > within:
            break
        n = norm(t)
        if len(n) >= 2 * G and uncovered(n, common) <= 0.25 * len(n):
            ce = b
    return ce


def tail_by_words(cfg, e, src, y, off, th):
    """单模型：按字时间找结束语。返回 (定位结果或 None, 听的那段, 那段 0 秒对应本集几秒)。"""
    from . import refine as R
    from .relisten import locate_tail
    L, vs = e['end'] - e['start'], R.vad(y)
    words = R.transcribe_long(cfg, y)[1]
    q = locate_tail(y, words, vs, th, th.bi)
    W = len(y) / SR
    def short(q, words, vs):
        """没听够：集尾最后半分钟没人声（后面是很长的音乐），或者听到的范围一开头就是结束语。"""
        return not [v for v in vs if v[0] > W - 30] if q is None else q['ta'] - (words[0][1] if words else 0) < 2.0
    if short(q, words, vs):
        words = R.transcribe_long(cfg, y.copy())[1]          # 整个集尾窗口（90 秒）都听
        q = locate_tail(y, words, vs, th, th.bi)
    if src is not None and short(q, words, vs):
        from .scan import decode_range
        t0 = max(0.0, L - 300.0)
        yy = decode_range(src['path'], src['spp'], e['start'] + t0, e['start'] + L)
        q2 = locate_tail(yy, R.transcribe_long(cfg, yy)[1], R.vad(yy), th, th.bi)
        if q2:
            return q2, yy, t0
    return q, y, off


def head_by_ear(cfg, e, x, vs, ann):
    """报幕开口处重听核对（见 relisten.fix_head）。"""
    from . import refine as R
    from .relisten import fix_head
    hear = lambda t: R.PUNC.sub('', ''.join(z[2] for z in R.transcribe_long(cfg, x[int(t * SR):int((t + 5.0) * SR)].copy())[0]))
    def full(t):
        """以报幕开头：有“第”字，或者没有“第”字但集数完整、对得上（“七百零七集”）。"""
        m = R.NUMBERED.match(t)
        if t[:1] == '第' or not m:
            return t[:1] == '第' and bool(R.ANN_RE.match(t[:12]))
        try:
            return cn2int(m.group(1)) == int(e['num'])
        except (ValueError, KeyError, TypeError):
            return False
    return fix_head(hear, vs, ann, full, strict=lambda t: t[:1] == '第' and full(t))


def ann_in_words(cfg, e, x, vs):
    """开头的字连成一串找“第 N 集”（集数要对得上），再重听定位。返回开口处或 None。"""
    from . import refine as R
    from .relisten import chars
    s, pos = chars(R.transcribe_long(cfg, x[:60 * SR])[1])
    for m in R.NUMBERED.finditer(s):
        try:
            d = cn2int(m.group(1))
        except (ValueError, KeyError, TypeError):
            continue
        if s[m.start()] == '第' and R.num_match(d, int(e['num']), near=R.NEAR_START):
            return head_by_ear(cfg, e, x, vs, pos[m.start()][0])
    return None


def relisten(cfg, yy, q):
    """把剪口前的几秒重听一遍，不对就换前后的停顿（见 relisten.py）。"""
    from . import refine as R
    from .relisten import clip, fix_tail
    k, d, n = fix_tail(lambda t: ''.join(z[2] for z in R.transcribe_long(cfg, clip(yy, t))[0]), q['ps'], q['pk'], q['st'], q['ot'])
    return dict(tq=q['ps'][k], rl=d, rn=n, rm=k - q['pk'], st=q['st'][-12:], ot=q['ot'][:12])


def measure(cfg, e, sk, src=None):
    """一集按骨架量一遍（都是本集内秒数，没有就是 None）：
    ta 集尾结束语开口处、tq 它前面最安静处（剪口）；ann 句首“第 N 集”开口处、aq 它前面最安静处；
    ce 开场白说完处、cq 它后面最安静处；两头的人声段 tv/hv。"""
    from . import refine as R
    from .common import quiet_point
    x, y = R.load_windows(cfg, e)
    if R.use_qwen(cfg):
        from .qwen import set_windows
        set_windows(e, x, y)
    L = e['end'] - e['start']
    W = len(y) / SR
    off = L - (W - e['tail_post'])                       # 尾窗口秒数 + off = 本集秒数
    hc = set(sk.get('head_grams') or [])
    tc = Phrases(sk.get('tail_grams') or [], sk.get('tail_bi') or [])
    th = Phrases(tc | hc, tc.bi)               # 集尾也可能是整段开场白（片花、拼错的集）
    ta = tq = r = None
    loc = None
    if tc and R.use_qwen(cfg):
        loc, yy, o = tail_by_words(cfg, e, src, y, off, th)
        tv = [(round(a + o, 2), round(b + o, 2)) for a, b in R.vad(yy) if a + o > L - 360]
        if loc:
            ta, tq = round(loc['ta'] + o, 3), round(loc['tq'] + o, 3)
    elif tc:
        blk = R.asr_cached(cfg, f"sk_b{e['idx']}", lambda: [list(z) for z in final_block(cfg, y)])
        ta = tail_anchor(blk, th, W)
        yy, o = y, off
        if ta is None:
            # 集尾最后 30 秒没有人声（结束语后面是很长的音乐）：往前多取一段再找
            if src is not None and not [v for v in R.vad(y) if v[0] > W - 30]:
                from .scan import decode_range
                t0 = max(0.0, L - 300.0)
                yy, o = decode_range(src['path'], src['spp'], e['start'] + t0, e['start'] + L), t0
            r = R.asr_cached(cfg, f"sk_w4_{e['idx']}:{o:.1f}", lambda: [walk_back(cfg, yy, th)])[0]
            ta = r
        if ta is None:
            # 结束语后面还有带人声的片尾歌、一两句花絮，往前找会被挡住：整段集尾转写一遍，直接找结束语那几句
            zs = R.asr_cached(cfg, f"sk_f_{e['idx']}:{o:.1f}", lambda: [list(z) for z in R.transcribe_long(cfg, yy)[0]])
            ta = anchor_before_song(zs, th, len(yy) / SR)
        if th.bi and (ta is None or r is not None):
            # 主播念完正文没停顿就接着说结束语，两句连成一段人声：按每个字的时间找开口处。
            # 往前一段段找到的起点是整段人声的开头，前面可能还带着半句正文：以更晚的为准，宁可不多剪
            w = R.asr_cached(cfg, f"sk_g3_{e['idx']}:{o:.1f}", lambda: [outro_by_words(cfg, yy, th.bi)])[0]
            if w is not None and (ta is None or 0.4 < w - ta < 8.0):
                ta = w
        if ta is not None:
            vs = R.vad(yy)
            ta = onset(vs, ta)
            prev = max([b for a, b in vs if b <= ta - 0.05] or [ta - 1.2])
            q, _ = quiet_point(yy, max(prev, ta - 1.2), ta - 0.05)
            ta, tq = round(ta + o, 3), round(float(q + o), 3)
            tv = [(round(a + o, 2), round(b + o, 2)) for a, b in vs if a + o > L - 360]
        else:
            tv = [(round(a + off, 2), round(b + off, 2)) for a, b in R.vad(y) if a > W - 60]
    else:
        tv = [(round(a + off, 2), round(b + off, 2)) for a, b in R.vad(y) if a > W - 60]
    head = R.asr_cached(cfg, f"sk_h{e['idx']}:60", lambda: [list(z) for z in R.transcribe_long(cfg, x[:60 * SR])[0]])
    hvs = R.vad(x[:60 * SR])
    ann = aq = None
    for a, b, t in head:
        m = R.NUMBERED.search(R.PUNC.sub('', t))
        if m:
            try:
                d = cn2int(m.group(1))
            except (ValueError, KeyError, TypeError):
                continue
            # 只认句首就是“第 N 集”的：和片头介绍连成一句时，句子的起点不是报幕的开口
            if m.start() <= 1 and R.num_match(d, int(e['num']), lenient=True, near=R.NEAR_START):
                if R.use_qwen(cfg):
                    a = head_by_ear(cfg, e, x, hvs, a)
                    if a is None:
                        break
                q, _ = quiet_point(x, a - 0.8, a - 0.05)
                ann, aq = round(a - e['head_pre'], 3), round(float(max(0.0, q - e['head_pre'])), 3)
            break
    if ann is None and R.use_qwen(cfg):
        a = ann_in_words(cfg, e, x, hvs)          # “第……十一……集”中间隔着片头歌，断成了几句：连起来找
        if a is not None:
            q, _ = quiet_point(x, a - 0.8, a - 0.05)
            ann, aq = round(a - e['head_pre'], 3), round(float(max(0.0, q - e['head_pre'])), 3)
    ce = cq = None
    c = credits_end(head, hc) if hc else None
    if c is not None:
        nxt = min([a for a, b in hvs if a >= c - 0.1] or [c + 0.8])
        q, _ = quiet_point(x, c, max(c + 0.1, min(c + 0.8, nxt)))
        ce, cq = round(c - e['head_pre'], 3), round(float(q - e['head_pre']), 3)
    if loc and loc['pk'] is not None:
        more = relisten(cfg, yy, loc)
        tq = round(more.pop('tq') + o, 3)
    else:
        more = {}
    return dict(more, qwen=R.use_qwen(cfg), ta=ta, tq=tq, ann=ann, aq=aq, ce=ce, cq=cq, off=off, tv=tv,
                hv=[(round(a - e['head_pre'], 2), round(b - e['head_pre'], 2)) for a, b in hvs])


TAIL_FLAG = re.compile('片尾|书尾')
KEEP_FLAG = ('保留原样', '已人工确认', '剪切异常已放弃')
STILL_ASK = re.compile('疑似|未能确定')        # 报幕之后主播还在说：骨架管不到，照常核对


def _keep_head_flags(fl):
    return [f for f in fl if TAIL_FLAG.search(f) or f in KEEP_FLAG or STILL_ASK.search(f)]


def load(cfg):
    import os
    from .common import jload
    p = wpath(cfg, 'skeleton.json')
    sk = jload(p) if os.path.exists(p) else None
    if not sk:
        return None
    # 一头连一句完整的例句都没学出来（只零星凑上几个字）：这本书这一头没有固定的话，不拿它核对
    for side in ('head', 'tail'):
        if not sk.get(f'{side}_examples'):
            sk[f'{side}_grams'] = []
    return sk if (sk.get('tail_grams') or sk.get('head_grams')) else None


def ensure(cfg):
    """没学过骨架就学一次（抽 30 集，几分钟）。配置 skeleton: false 关掉。返回骨架或 None。"""
    import os
    if cfg.get('skeleton') is False:
        return None
    p = wpath(cfg, 'skeleton.json')
    from .refine import use_qwen
    old = jload_cache(p) if os.path.exists(p) else {}
    # 换了识别引擎也重学：两个引擎常听错的字不一样
    if 'tail_bi' not in old or (old.get('engine') or 'whisper') != ('qwen' if use_qwen(cfg) else 'whisper'):      # 旧版本学的没有两字片段：重学（识别有缓存，很快）
        print('  学这本书的骨架：抽 30 集，找每集都有的开头、结尾那几句…', flush=True)
        learn(cfg, progress=False)
    sk = load(cfg)
    for line in describe(sk):
        print('  ' + line, flush=True)
    return sk


def describe(sk):
    if not sk:
        return ['这本书没有每集都一样的开头、结尾，照常逐集判断']
    out = []
    if sk.get('head_examples'):
        out.append(f"本书骨架 开头：{sk['head_examples'][0]}")
    if sk.get('tail_examples'):
        out.append(f"本书骨架 结尾：{sk['tail_examples'][0]}")
    for side, name in (('head', '开头'), ('tail', '结尾')):
        if not sk.get(f'{side}_examples'):
            out.append(f'本书{name}没有每集都一样的话，{name}照常逐集判断')
    return out


def apply(cfg, plan, eps, progress=True):
    """骨架当裁判：剪口和骨架对得上的集，那一头的“拿不准”标记全部去掉；结束语还留着、或者剪进了正文的，
    按骨架改到结束语开口前最安静处；开头没找到报幕、但句首就是“第 N 集”的，从那里开始。
    返回计数 {尾对上, 尾补剪, 尾恢复正文, 尾对不上, 头对上, 头补剪, 头恢复报幕, 头对不上}；没有骨架返回 None。"""
    from . import refine as R
    sk = load(cfg)
    if not sk:
        return None
    sig = f"{'q' if R.use_qwen(cfg) else ''}{SV}:{len(sk['head_grams'])}:{len(sk['tail_grams'])}:{sk.get('n')}"
    cpath = wpath(cfg, 'skeleton_cache.json')
    cache = jload_cache(cpath)
    if cache.get('sig') != sig:
        cache = dict(sig=sig)
    keep = R.ann_mode(cfg) == 'keep'
    by = {e['idx']: e for e in eps}
    srcs = {x['key']: x for x in load_scan(cfg)['sources']}
    cnt = Counter()
    tier = R._S.tier
    R._S.tier = R.screen_model(cfg) or ''          # 骨架只要认得出那几句固定的话，快模型就够
    try:
        todo = [by[p['idx']] for p in plan if str(p['idx']) not in cache]
        if todo:
            from .scan import ensure_windows
            ensure_windows(cfg, todo)
        from concurrent.futures import ThreadPoolExecutor
        scr = R._S.tier

        def one(e):
            R._S.tier = scr                       # 每个线程各记各的识别模型
            return e, measure(cfg, e, sk, srcs.get(e['src']))
        # 几集同时听：显卡识别一集时，别的线程在解码、做人声检测，显卡不空等（和精修用一样的线程数）
        with ThreadPoolExecutor(R.asr_threads(cfg)) as ex:
            for k, (e, m) in enumerate(ex.map(one, todo)):
                cache[str(e['idx'])] = m
                if progress and (k + 1) % 200 == 0:
                    print(f'  已按骨架听 {k + 1}/{len(todo)} 集', flush=True)
                    R.asr_flush(cfg)
                    jdump(cache, cpath)
    finally:
        R._S.tier = tier
        R.asr_flush(cfg)
    jdump(cache, cpath)
    scr2 = R.screen_model(cfg) or ''
    redo = []
    for row in plan:
        e = by[row['idx']]
        if e['untouched'] and '保留原样' in row['flags']:
            trim_untouched(row, cache[str(e['idx'])], cnt)
            continue
        if any(f in KEEP_FLAG for f in row['flags']):
            continue
        judge(cfg, e, row, dict(cache[str(e['idx'])], has_head=bool(sk['head_grams']), has_tail=bool(sk['tail_grams'])), keep, cnt)
        if cut_before_outro(row, cache[str(e['idx'])]):
            redo.append((e, row))
    if redo:
        restore_many(cfg, redo, srcs, cache, scr2, cnt, progress)
    R.asr_flush(cfg)
    return dict(cnt)


def restore_many(cfg, redo, srcs, cache, tier, cnt, progress=True):
    """剪口比结束语早的集，几集同时重听剪口到结束语之间（和精修一样的线程数）。每集只改自己那一行，计数各记各的再合起来。"""
    from concurrent.futures import ThreadPoolExecutor
    from . import refine as R

    def one(item):
        e, row = item
        R._S.tier = tier                          # 每个线程各记各的识别模型
        c = Counter()
        restore_story(cfg, e, srcs[e['src']], row, cache[str(e['idx'])], c)
        return c
    if progress:
        print(f'  剪口比结束语早的 {len(redo)} 集，重听一遍看有没有剪掉正文…', flush=True)
    step = max(50, len(redo) // 10)
    with ThreadPoolExecutor(R.asr_threads(cfg)) as ex:
        for k, c in enumerate(ex.map(one, redo)):
            cnt.update(c)
            if progress and (k + 1) % step == 0 and k + 1 < len(redo):
                print(f'  已重听 {k + 1}/{len(redo)} 集', flush=True)
                R.asr_flush(cfg)
    if progress:
        print(f'  已重听 {len(redo)}/{len(redo)} 集', flush=True)


def judge(cfg, e, row, m, keep, cnt):
    # 结尾
    if m['ta'] is not None and m.get('ot') is not None:
        # 单模型：剪口定在最后一句正文后面，而且重听过。剪得比它晚的一律改过来；剪得早的（片尾音乐前、插话前）照旧
        if row['tail_cut'] > m['tq'] + 0.05:
            row['tail_cut'], row['tail_how'] = m['tq'], '片尾（按全书结束语）'
        cnt['尾对上'] += 1
        row['flags'] = [f for f in row['flags'] if not TAIL_FLAG.search(f)]
        if m.get('rl') is None or m['rl'] > 0 or m['rl'] < -1:
            row['flags'].append('片尾重听和预期对不上，建议试听')
    elif m['ta'] is not None:
        ta, end = m['ta'], row['tail_cut']
        # 只补剪还留着的结束语。剪口比结束语早的不往回挪：中间可能是每集不同的话、主播插话，
        # 骨架分不清是不是正文；真剪多了交给复核去听
        if speech(m['tv'], ta + 0.3, end) > 1.0:
            row['tail_cut'] = m['tq']
            row['tail_how'] = '片尾（按全书结束语）'
            cnt['尾补剪'] += 1
        else:
            cnt['尾对上'] += 1
        row['flags'] = [f for f in row['flags'] if not TAIL_FLAG.search(f)]
    elif m.get('has_tail', True):
        cnt['尾对不上'] += 1
        if m.get('has_tail') and not m.get('quiet') and not row['tail_how'] and not any(TAIL_FLAG.search(f) for f in row['flags']):
            row['flags'].append('未发现片尾')      # 全书都有结束语、这集没找到也没剪：要复核，不能一声不响放过去
    # 开头（保留报幕：从“第 N 集”开口处开始）。句首量到了报幕开口处就以它为准：
    # 剪口前面还留着人声（片头最后一个词、主播的话）就补剪，剪进了报幕就退回开口处
    st = row['head_cut']
    if keep and m['ann'] is not None:
        ann = m['ann']
        if m.get('qwen') and abs(st - m['aq']) > 0.3 and not row.get('cuts'):
            row['head_cut'], row['head_how'] = m['aq'], row['head_how'] if '报幕' in row['head_how'] else '片头（按全书报幕）'
            st = m['aq']                       # 单模型重听过报幕开口处：一律从那里开始
        if st < ann - 0.2 and speech(m['hv'], st, ann - 0.2) > 0.3:
            row['head_cut'], row['head_how'] = m['aq'], '片头（按全书报幕）'
            cnt['头补剪'] += 1
        elif st > ann + 0.3 and speech(m['hv'], ann, st) > 0.3:
            row['head_cut'], row['head_how'] = m['aq'], '片头（按全书报幕）'
            cnt['头恢复报幕'] += 1
        else:
            cnt['头对上'] += 1
        row['flags'] = _keep_head_flags(row['flags'])
    elif '报幕' in row['head_how'] or m['ann'] is not None:
        cnt['头对上'] += 1                 # 精修时已按集数找到报幕（或者报幕也剪掉）：沿用
        row['flags'] = _keep_head_flags(row['flags'])
    elif m.get('ce') is not None:
        # 没有报幕：开场白说完就是正文
        # 只补剪还留着的开场白；剪得更靠后的多是开场白后主播还说了别的，不动
        if speech(m['hv'], st, m['ce'] - 0.3) > 1.0:
            row['head_cut'] = m['cq']
            row['head_how'] = '片头（按全书开场白）'
            cnt['头补剪'] += 1
        else:
            cnt['头对上'] += 1
        row['flags'] = _keep_head_flags(row['flags'])
    elif m.get('has_head', True):
        cnt['头对不上'] += 1


def cut_before_outro(row, m):
    """剪口比听到的结束语早、中间还有人声：可能剪掉了最后几句正文。片尾声音模板定的，中间有 1.5 秒以上人声才查；
    大模型定的更细（常把最后一句短台词当成结束语的开头），0.6 秒以上就查。插话规则定的不算：那中间本来就是主播的话。"""
    how = row['tail_how']
    if m.get('ta') is None or not how.startswith('片尾') or '按全书' in how or any(f in KEEP_FLAG for f in row['flags']):
        return False
    return speech(m['tv'], row['tail_cut'], m['ta'] - 0.3) > (0.5 if m.get('ot') is not None else 0.6 if '大模型' in how else 1.5)


def story_end(cfg, sents, cut):
    """sents：剪口前 30 秒到结束语之间的转写 [(起, 止, 文本)]，cut：剪口。剪口后面还有正文时返回最后一句正文的下标；
    没有（片尾歌词、过场）返回 None；判断不了（没开大模型、回答不合格）返回 -1。"""
    from . import refine as R
    after = [i for i, (a, b, t) in enumerate(sents) if (a + b) / 2 > cut and norm(t)]
    if not after:
        return None
    if not cfg['llm']['enabled']:
        if not R.use_qwen(cfg):
            return -1
        k = after[0] - 1                  # 听得准：紧跟在正文后面（停顿不到 2 秒）、又没有主播用语的就是正文
        if k < 0:
            return -1
        while k + 1 < len(sents) and sents[k + 1][0] - sents[k][1] < 2.0 and R.chat_score(cfg, sents[k + 1][2]) == 0:
            k += 1
        return k if k >= after[0] else None
    body = '\n'.join(f'{i + 1}. {t}' for i, (_, _, t) in enumerate(sents))
    prompt = (f'下面是有声小说《{cfg["book"].get("title") or ""}》某一集最后一段的逐句语音转写（可能有错别字），'
              '主播的结束语已经去掉。\n'
              '前面是小说正文（叙述、人物对话、内心独白、吐槽都算），后面可能跟着片尾歌曲的歌词'
              '（和上文情节接不上、像诗句，常听错成不通顺的话）或主播的话，也可能一直到最后都是正文。\n'
              '请找出最后一句小说正文的序号。只输出 JSON：{"last": 序号}\n\n' + body)
    try:
        k = int(R.ask_llm(cfg, prompt, '片尾正文')['last']) - 1
    except Exception:
        return -1
    if not 0 <= k < len(sents):
        return -1
    # 紧跟着正文（停顿不到 2 秒）、又没有主播用语的，也算正文：片尾歌、主播的话之前总有更长的停顿，
    # 而听错字的短台词常被大模型当成歌词
    while k + 1 < len(sents) and sents[k + 1][0] - sents[k][1] < 2.0 and R.chat_score(cfg, sents[k + 1][2]) == 0:
        k += 1
    return k if k >= after[0] else None


def restore_story(cfg, e, src, row, m, cnt):
    """见 cut_before_outro：听一遍剪口到结束语之间，是正文就把剪口挪到正文说完处。"""
    from . import refine as R
    from .common import quiet_point
    from .scan import decode_range
    cut, t0 = row['tail_cut'], max(0.0, row['tail_cut'] - 30.0)
    x = decode_range(src['path'], src['spp'], e['start'] + t0, e['start'] + m['tq'])
    sents = R.asr_cached(cfg, f"sk_g_{e['idx']}:{t0:.1f}-{m['tq']:.1f}", lambda: [list(z) for z in R.transcribe_long(cfg, x)[0]])
    hc = set((load(cfg) or {}).get('tail_grams') or [])
    sents = [z for z in sents if not is_skeleton(z[2], hc)]
    k = story_end(cfg, sents, cut - t0)
    if k is None:
        return
    if k < 0:
        row['flags'].append('片尾切点可能偏早，建议试听')
        return
    b = sents[k][1]
    q, _ = quiet_point(x, max(0.0, b - 0.1), min(len(x) / SR, b + 0.8))
    if t0 + q > cut + 0.3:
        row['tail_cut'], row['tail_how'] = round(float(t0 + q), 3), '片尾（恢复剪掉的正文）'
        cnt['尾恢复正文'] += 1
        cnt['尾对上'] -= 1


def trim_untouched(row, m, cnt):
    """片花、预告这类原样保留的集：只去掉和全书一模一样的开场白、结束语（规则和正片相同），别的不动。"""
    done = False
    if m['ta'] is not None and speech(m['tv'], m['ta'] + 0.3, row['tail_cut']) > 1.0:
        row['tail_cut'], row['tail_how'], done = m['tq'], '片尾（按全书结束语）', True
    if m.get('ce') is not None and speech(m['hv'], row['head_cut'], m['ce'] - 0.3) > 1.0 and (m['ann'] is None or m.get('ot') is not None):
        row['head_cut'], row['head_how'], done = m['cq'] if m['ann'] is None else m['aq'], '片头（按全书开场白）', True
    if done:
        row['flags'] = [f for f in row['flags'] if f != '保留原样']
        cnt['原样集去开场白结束语'] += 1


def summary(cnt):
    t = sum(v for k, v in cnt.items() if k.startswith('尾'))
    h = sum(v for k, v in cnt.items() if k.startswith('头'))
    u = cnt.get('原样集去开场白结束语', 0)
    fix_t = cnt.get('尾补剪', 0) + cnt.get('尾恢复正文', 0)
    fix_h = cnt.get('头补剪', 0) + cnt.get('头恢复报幕', 0)
    tail = f"结尾 {t - cnt.get('尾对不上', 0)}/{t} 集对上（其中按结束语补剪 {fix_t} 集）" if t else '结尾没有固定的话，照常逐集判断'
    head = f"开头 {h - cnt.get('头对不上', 0)}/{h} 集对上（其中按报幕、开场白补剪 {fix_h} 集）" if h else '开头没有固定的话，照常逐集判断'
    return f'{tail}，{head}' + (f"；片花、预告等 {u} 集也去掉了开场白、结束语" if u else '')
