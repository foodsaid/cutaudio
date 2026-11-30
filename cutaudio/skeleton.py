"""全书骨架：很多书每集的开头、结尾都是同一套话（“欢迎收听……第 N 集”“……感谢您的收听，请听下集”）。
从全书均匀抽几十集，找出几乎每集都有的那几句，当作这本书自己的剪切标识。"""
import re
from collections import Counter

from .common import SR, load_scan, wpath, jdump

PUNC = re.compile(r'[\W_]+')
NUM_TOKEN = re.compile(r'[0-9零〇一二两兩三四五六七八九十百千]+')
G = 4                    # 用 4 个字的片段比较：容得下个别字听错
SAMPLE = 30
SV = 7                  # 骨架核对规则的版本：改了就加 1，已精修的书重跑时按新规则再核对一遍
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
        for k, e in enumerate(pick):
            got.append((e, *listen(cfg, e)))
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
    sk = dict(n=len(got), head_grams=sorted(hc), tail_grams=sorted(tc),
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


def is_skeleton(t, common):
    n = norm(t)
    gs = grams(n)
    return bool(gs) and (len(gs & common) >= max(2, 0.5 * len(gs)) or starts_on(n, common))


def tail_anchor(sents, common, W, within=40.0):
    """集尾窗口里，第一句落在骨架上（或以骨架的话开头）的句子的开头（窗口内秒数），要求在最后 within 秒内。"""
    for a, b, t in sents:
        if a >= W - within and is_skeleton(t, common):
            return a
    return None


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
        if starts_on(t, common):
            best = cand[-k][0]              # 这一段以结束语开头：结束语至少从这里开始
            continue
        if uncovered(t, common) > max(2, 0.1 * len(t)):
            break                           # 听到正文了（个别字听错不算）
    return best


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


def measure(cfg, e, sk, src=None):
    """一集按骨架量一遍（都是本集内秒数，没有就是 None）：
    ta 集尾结束语开口处、tq 它前面最安静处（剪口）；ann 句首“第 N 集”开口处、aq 它前面最安静处；
    ce 开场白说完处、cq 它后面最安静处；两头的人声段 tv/hv。"""
    from . import refine as R
    from .common import quiet_point
    x, y = R.load_windows(cfg, e)
    L = e['end'] - e['start']
    W = len(y) / SR
    off = L - (W - e['tail_post'])                       # 尾窗口秒数 + off = 本集秒数
    tc = set(sk.get('tail_grams') or [])
    hc = set(sk.get('head_grams') or [])
    ta = tq = None
    if tc:
        blk = R.asr_cached(cfg, f"sk_b{e['idx']}", lambda: [list(z) for z in final_block(cfg, y)])
        ta = tail_anchor(blk, tc | hc, W)          # 集尾也可能是整段开场白（片花、拼错的集）
        yy, o = y, off
        if ta is None:
            # 集尾最后 30 秒没有人声（结束语后面是很长的音乐）：往前多取一段再找
            if src is not None and not [v for v in R.vad(y) if v[0] > W - 30]:
                from .scan import decode_range
                t0 = max(0.0, L - 300.0)
                yy, o = decode_range(src['path'], src['spp'], e['start'] + t0, e['start'] + L), t0
            r = R.asr_cached(cfg, f"sk_w3_{e['idx']}:{o:.1f}", lambda: [walk_back(cfg, yy, tc | hc)])[0]
            ta = r
        if ta is not None:
            vs = R.vad(yy)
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
                d = R.cn2int(m.group(1))
            except Exception:
                continue
            # 只认句首就是“第 N 集”的：和片头介绍连成一句时，句子的起点不是报幕的开口
            if m.start() <= 1 and R.num_match(d, int(e['num']), lenient=True, near=R.NEAR_START):
                q, _ = quiet_point(x, a - 0.8, a - 0.05)
                ann, aq = round(a - e['head_pre'], 3), round(float(max(0.0, q - e['head_pre'])), 3)
            break
    ce = cq = None
    c = credits_end(head, hc) if hc else None
    if c is not None:
        nxt = min([a for a, b in hvs if a >= c - 0.1] or [c + 0.8])
        q, _ = quiet_point(x, c, max(c + 0.1, min(c + 0.8, nxt)))
        ce, cq = round(c - e['head_pre'], 3), round(float(q - e['head_pre']), 3)
    return dict(ta=ta, tq=tq, ann=ann, aq=aq, ce=ce, cq=cq, off=off, tv=tv,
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
    if not os.path.exists(wpath(cfg, 'skeleton.json')):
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
    import os
    from .common import jload
    from . import refine as R
    sk = load(cfg)
    if not sk:
        return None
    sig = f"{SV}:{len(sk['head_grams'])}:{len(sk['tail_grams'])}:{sk.get('n')}"
    cpath = wpath(cfg, 'skeleton_cache.json')
    cache = jload(cpath) if os.path.exists(cpath) else {}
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
        with ThreadPoolExecutor(max(1, int(cfg['asr'].get('threads') or 1))) as ex:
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
    for row in plan:
        e = by[row['idx']]
        if e['untouched'] and '保留原样' in row['flags']:
            trim_untouched(row, cache[str(e['idx'])], cnt)
            continue
        if any(f in KEEP_FLAG for f in row['flags']):
            continue
        judge(cfg, e, row, dict(cache[str(e['idx'])], has_head=bool(sk['head_grams']), has_tail=bool(sk['tail_grams'])), keep, cnt)
    return dict(cnt)


def judge(cfg, e, row, m, keep, cnt):
    # 结尾
    if m['ta'] is not None:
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
    # 开头（保留报幕：从“第 N 集”开口处开始）。句首量到了报幕开口处就以它为准：
    # 剪口前面还留着人声（片头最后一个词、主播的话）就补剪，剪进了报幕就退回开口处
    st = row['head_cut']
    if keep and m['ann'] is not None:
        ann = m['ann']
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


def trim_untouched(row, m, cnt):
    """片花、预告这类原样保留的集：只去掉和全书一模一样的开场白、结束语（规则和正片相同），别的不动。"""
    done = False
    if m['ta'] is not None and speech(m['tv'], m['ta'] + 0.3, row['tail_cut']) > 1.0:
        row['tail_cut'], row['tail_how'], done = m['tq'], '片尾（按全书结束语）', True
    if m['ann'] is None and m.get('ce') is not None and speech(m['hv'], row['head_cut'], m['ce'] - 0.3) > 1.0:
        row['head_cut'], row['head_how'], done = m['cq'], '片头（按全书开场白）', True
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
