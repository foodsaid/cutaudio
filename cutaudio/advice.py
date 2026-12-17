"""核对建议：程序先把自己拿不准的剪口复核一遍，只把真正要人听的列出来，并写清楚听哪里、怎么改。

流程：
1. 由精修时的标记，分出每处要问的问题：开头/结尾“可能剪多了”（剪掉的部分里有正文？），
   或“可能还有广告”（留下的部分里还有主播对听众说的话？）。
2. 转写剪口前后（和 review 用同一份缓存），本机大模型逐条回答这两个问题，规则（主播用语）再佐证一次。
3. 复核没问题的不再列出；剩下的按轻重排好，每条写明：听哪里（成品里的播放时间）、程序的判断和依据、
   两种情况各自的处理命令。写进 output/书名/核对建议.txt；ca listen 只放这些剪口。
4. auto 用 impact() 判断影响大不大：大就停在导出前，不大就照常导出、把建议打印出来。"""
import os, re
from .common import EP_UNIT_HEARD, jdump, jload, kept_len, kept_segs, load_scan, src_to_play, wpath

ADVICE_NAME = '核对建议.txt'
ANN = re.compile(rf'^[第地帝弟的]?[0-9零〇一二两兩三四五六七八九十百千]{{1,14}}[{EP_UNIT_HEARD}]')
HIGH, MID, LOW = '先听', '再听', '有空听'
STOP_HIGH_RATIO = 0.03       # “可能剪掉正文”的集超过 3%（且至少 5 集）……
STOP_LOST_SEC = 600          # ……或者可能被剪掉的正文加起来超过 10 分钟：影响大，auto 停在导出前


def mmss(t):
    t = max(0.0, float(t))
    return f'{int(t // 60)}:{t % 60:04.1f}'


def _num(f, key):
    m = re.search(rf'{key}([0-9.]+)', f)
    return float(m.group(1)) if m else None


def questions(p):
    """这一集要复核的地方：[(位置 head/tail, 问题 over/left, 原因)]。"""
    out = []
    for f in p['flags']:
        if f in ('保留原样', '已人工确认'):
            return []
        if '时长异常' in f:
            x, med = _num(f, r'\('), _num(f, '常见')
            part = 'head' if f.startswith('片头') else 'tail'
            if x is not None and med is not None:
                out.append((part, 'over' if x > med else 'left', f'剪了 {x:.0f} 秒，全书一般 {med:.0f} 秒'))
            continue
        if any(k in f for k in ('切点可能偏早', '重听和预期对不上', '片头口播已剪', '书尾告别')) or ('插话' in f and '大模型判定' in f):
            out.append(('tail' if ('片尾' in f or '书尾' in f) else 'head', 'over', f))
        elif '片尾和全书模板不同' in f:
            out.append(('tail', 'over', f))
        elif any(k in f for k in ('未能确定正文起点', '报幕后疑似还有主播插话', '未发现片头', '片头前有', '剪切异常已放弃')):
            out.append(('head', 'left', f))
        elif any(k in f for k in ('有推广关键词', '大模型与关键词不一致', '超过上限未剪', '未发现片尾', '片尾前疑似',
                                  '片尾后还有', '片尾指纹只在正文中间')):
            out.append(('tail', 'left', f))
        elif any(k in f for k in ('报幕为推断', '未识别到报幕', '报幕后无明显停顿')):
            out.append(('head', 'check', f))
    rank = {'over': 0, 'left': 1, 'check': 2}
    uniq = []
    for part in ('head', 'tail'):      # 同一集同一处只问一次：问题取最要紧的，原因合在一起
        qs = [q for q in out if q[0] == part]
        if qs:
            ask = min((q[1] for q in qs), key=rank.get)
            uniq.append((part, ask, '；'.join(dict.fromkeys(q[2] for q in qs))))
    return uniq


def windows(p):
    """和 review 一样的转写范围（共用缓存）：开头到切点后 45 秒；结尾从切点前 90 秒到集尾。"""
    L = p['dur']
    return {'head': (0.0, min(L, max(90.0, p['head_cut'] + 45))),
            'tail': (max(0.0, min(L - 120, p['tail_cut'] - 90)), L)}


def transcript(cfg, p, e, src, part):
    from .scan import decode_range
    from . import refine as R
    a, b = windows(p)[part]
    if R.use_qwen(cfg):                       # 听得准，剪口两边各半分钟就够
        a, b = (0.0, min(p['dur'], p['head_cut'] + 30.0)) if part == 'head' else (max(0.0, p['tail_cut'] - 30.0), p['dur'])

    def _tr():
        x = decode_range(src['path'], src['spp'], e['start'] + a, e['start'] + b)
        return [list(z) for z in R.transcribe_long(cfg, x)[0]]
    sents = R.asr_cached(cfg, f"r{p['idx']}:{a:.1f}-{b:.1f}", _tr)
    segs = kept_segs(p)
    rows = []
    for s0, s1, t in sents:
        mid = a + (s0 + s1) / 2
        kept = any(x <= mid < y for x, y in segs)
        rows.append(dict(t0=a + s0, t1=a + s1, text=t, kept=kept))
    return rows


def _ask(cfg, part, rows):
    """大模型复核：剪掉的部分里有没有正文、留下的部分里有没有主播对听众说的话。"""
    from .refine import ask_llm
    body = '\n'.join(f"{i + 1}. [{'保留' if r['kept'] else '已剪'}] {r['text']}" for i, r in enumerate(rows))
    where = '开头' if part == 'head' else '结尾'
    prompt = (f'下面是有声小说《{cfg["book"].get("title") or ""}》某一集{where}的逐句语音转写（可能有错别字），'
              '每句标了现在是[已剪]还是[保留]。\n'
              '正文 = 小说的叙述和人物对话；报“第几集/章/回 + 标题”也算正文开头，应该保留。\n'
              '主播的话 = 主播直接对听众说的（问候、求订阅点赞评论、推荐书、请假说明等），'
              '以及平台/出品方的片头片尾（“欢迎收听……出品”“某某剧场”之类的口号、演职员名单）。\n'
              '请回答：\n'
              '1. [已剪]的句子里有没有正文？有的话，正文从第几句开始（开头）/到第几句结束（结尾）？\n'
              '2. [保留]的句子里有没有主播的话？有的话，是第几句？\n'
              '只输出 JSON：{"cut_has_story": true/false, "story_line": 序号或null, '
              '"kept_has_chat": true/false, "chat_line": 序号或null, "reason": "一句话"}\n\n' + body)
    return ask_llm(cfg, prompt, '核对复核')


def near_cut(p, part, r):
    """这句话在要问的那个剪口附近吗：开头只看开头剪口后 90 秒内，结尾只看结尾剪口前 120 秒内、而且在本集后半。"""
    if part == 'head':
        return r['t0'] <= p['head_cut'] + 90 and r['t0'] < (p['head_cut'] + p['tail_cut']) / 2
    return r['t0'] >= p['tail_cut'] - 120 and r['t0'] > (p['head_cut'] + p['tail_cut']) / 2


def repeat_only(cfg, part, rows, which):
    """被说成“剪掉了正文”的那几句，其实只是剪口旁边那句的回声、重复（“如同坠入了深渊”后面又听出一个“深渊”），
    或者是片尾念的书名：都不算剪掉了正文。"""
    from .refine import PUNC
    kept = [PUNC.sub('', r['text']) for r in rows if r['kept']]
    near = ''.join(kept[-2:] if part == 'tail' else kept[:2])
    title = PUNC.sub('', str(cfg['book'].get('title') or ''))
    ts = [PUNC.sub('', r['text']) for r in which if not r['kept']]
    return bool(ts) and all(t and (t in near or (len(t) >= 2 and t in title)) for t in ts)


def book_phrases(cfg, part):
    """这本书自己的开场白/结束语（骨架学到的片段）。没有骨架就是空集。"""
    from . import skeleton
    if not cfg.get('work') or cfg.get('skeleton') is False:
        return set()
    return set((skeleton.load(cfg) or {}).get(f'{part}_grams') or [])


def judge(cfg, p, part, ask, rows):
    """复核一处，返回 dict(verdict=ok/over/left/unsure, why, line=句子下标或 None)。"""
    from .refine import PUNC, chat_score, is_chat
    from .skeleton import is_skeleton
    phrases = book_phrases(cfg, part)
    host = lambda r: chat_score(cfg, r['text']) > 0 or is_skeleton(r['text'], phrases)
    if part == 'tail' and phrases:
        # 剪口前还留着这本书每集都有的结束语：不用问大模型
        k = next((i for i, r in enumerate(rows) if r['kept'] and near_cut(p, part, r) and is_skeleton(r['text'], phrases)), None)
        if k is not None:
            return dict(verdict='left', why='留下的部分里有这本书每集都有的结束语', line=k)
    cut = [r for r in rows if not r['kept']]
    kept = [r for r in rows if r['kept']]
    near = [r for r in (kept[:6] if part == 'head' else kept[-6:]) if near_cut(p, part, r)]
    rule_chat_kept = is_chat(cfg, ''.join(r['text'] for r in near))
    rule_chat_cut = is_chat(cfg, ''.join(r['text'] for r in cut))
    ans = None
    if cfg['llm']['enabled'] and rows:
        try:
            ans = _ask(cfg, part, rows)
        except Exception:
            ans = None
    from .refine import use_qwen
    if ans is None and use_qwen(cfg):
        return by_text(cfg, part, ask, rows, near, host)
    if ans is None:
        if ask == 'left' and rule_chat_kept:
            return dict(verdict='left', why='留下的部分里有主播用语（规则）', line=None)
        return dict(verdict='unsure', why='大模型不可用，未复核', line=None)
    idx = lambda k: (int(ans[k]) - 1) if str(ans.get(k) or '').isdigit() and 0 < int(ans[k]) <= len(rows) else None
    why = str(ans.get('reason') or '').strip()[:60]
    # 没指出是哪一句时：紧挨剪口被剪的那句是主播的话，才当它说错了
    if ans.get('cut_has_story') and cut and not (
            rule_chat_cut and not ans.get('story_line') and host(cut[0] if part == 'tail' else cut[-1])):
        k = idx('story_line')
        edge = cut[0] if part == 'tail' else cut[-1]
        if k is not None and rows[k]['kept']:
            # 指的那句本来就留着：紧挨剪口被剪的那句是主播的话，就是大模型看错了标记；不是，才当真（但起点不可信）
            wrong, k = host(edge), None
        else:
            wrong = False
        if not wrong and not (repeat_only(cfg, part, rows, [rows[k]] if k is not None else cut)):
            return dict(verdict='over', why=why or '剪掉的部分里像有正文', line=k)
    k = idx('chat_line')
    if k is not None and (not rows[k]['kept'] or ANN.match(PUNC.sub('', rows[k]['text']))):
        k = None                                 # 指到的是已剪的句子或报幕本身（报幕该留着），不算
    if k is not None and not near_cut(p, part, rows[k]):
        k = None                                 # 问结尾却指到开头那句（短集里转写范围盖住了整集）：不能据此剪
    if ans.get('kept_has_chat') and ((k is not None and host(rows[k])) or rule_chat_kept):
        return dict(verdict='left', why=why or '留下的部分里像还有主播的话', line=k)
    if k is not None and ans.get('kept_has_chat') and part == 'tail' and rows[k] in kept[-3:]:
        # 紧挨剪口的一句，大模型说是主播的话、词表和骨架都不认得：不能当作没问题放过去
        return dict(verdict='unsure', why=why or '剪口前一句像主播的话', line=k)
    if ask == 'left' and rule_chat_kept and not ans.get('kept_has_chat'):
        return dict(verdict='unsure', why='规则看到主播用语，大模型认为是正文', line=None)
    return dict(verdict='ok', why=why or '复核没发现问题', line=None)


def by_text(cfg, part, ask, rows, near, host):
    """单模型不问大模型：听得准，看文字就够。剪口旁边留下的有主播的话 -> left；
    剪掉的部分里，紧挨着正文（停顿不到 2 秒）的一串话里一句主播的话也没有 -> over；都不是 -> ok。"""
    from .refine import is_chat
    from .skeleton import norm
    k = next((i for i, r in enumerate(rows) if r in near and host(r)), None)
    if is_chat(cfg, ''.join(r['text'] for r in near)):
        return dict(verdict='left', why='留下的部分里有主播用语', line=k)
    side = rows if part == 'tail' else rows[::-1]
    c = next((i for i, r in enumerate(side) if not r['kept']), None)
    if c:
        run, prev = [], side[c - 1]
        for r in side[c:]:
            gap = r['t0'] - prev['t1'] if part == 'tail' else prev['t0'] - r['t1']
            if gap >= 2.0 or host(r):
                break
            run.append(r)
            prev = r
        if sum(len(norm(r['text'])) for r in run) > 6 and not (part == 'head' and c + len(run) < len(side)):
            last = run[-1]
            return dict(verdict='over', why='剪掉的话紧挨着正文，又不像主播的话', line=rows.index(last))
    return dict(verdict='ok', why='剪口两边的文字没发现问题', line=None)


def suggest(cfg, p, part, v, rows):
    """给出：听哪里、两种情况各自的命令。时间都是成品里这一章的播放时间。"""
    name, n = cfg['name'], int(p['num'])
    O = kept_len(p)
    listen = ('从 0:00 听 20 秒' if part == 'head' else f'从 {mmss(max(0.0, O - 30))} 听到这一章结尾')
    line = rows[v['line']] if v.get('line') is not None else None
    fix = None
    if v['verdict'] == 'over' and line:
        if part == 'head':      # 先恢复开头（成品从原音频 0 秒开始），再剪到正文开口
            fix = f'ca cut {name} {n} 恢复开头 -{mmss(max(0.0, line["t0"] - 0.3))}'
        else:
            q = dict(p, tail_cut=p['dur'])
            t = src_to_play(q, line['t1'] + 0.3)
            fix = f'ca cut {name} {n} 恢复结尾 {mmss(t)}-' if t is not None else None
    elif v['verdict'] == 'over':
        fix = f'ca cut {name} {n} 恢复{"开头" if part == "head" else "结尾"}'
    elif v['verdict'] == 'left' and line:
        if part == 'head':
            nxt = next((r for r in rows[v['line'] + 1:] if r['kept']), None)
            t = src_to_play(p, nxt['t0']) if nxt else None
            fix = f'ca cut {name} {n} -{mmss(t)}' if t is not None else None
        else:
            t = src_to_play(p, line['t0'])
            fix = f'ca cut {name} {n} {mmss(t)}-' if t is not None else None
    return listen, fix


def evidence(rows, part, k=3):
    """剪口两边各几句，给人一眼看到程序依据的是什么。"""
    cut = [r for r in rows if not r['kept']]
    kept = [r for r in rows if r['kept']]
    if part == 'head':
        a, b = cut[-k:], kept[:k]
        return [('已剪', r['text']) for r in a] + [('保留', r['text']) for r in b]
    a, b = kept[-k:], cut[:k]
    return [('保留', r['text']) for r in a] + [('已剪', r['text']) for r in b]


def build(cfg, plan=None, progress=True):
    """复核全书要核对的集，写 advice.json 和 核对建议.txt。返回 advice 列表（已按轻重排好）。"""
    from . import refine as R
    plan = plan if plan is not None else jload(wpath(cfg, 'plan.json'))
    scan = load_scan(cfg)
    eps = {e['idx']: e for e in scan['episodes']}
    srcs = {x['key']: x for x in scan['sources']}
    todo = [(p, q) for p in plan for q in questions(p)]
    if not todo:
        jdump([], wpath(cfg, 'advice.json'))      # 上次的建议作废，不然报告里还会叫人去改已经没有的剪口
        write(cfg, [], 0)
        return []
    tier = R._S.tier
    R._S.tier = R.screen_model(cfg) or ''
    items = []
    if R._S.tier:
        from .asr import release_main
        release_main()
    if R.use_qwen(cfg):                       # 单模型：先一起转写好（拼成一批才快），下面逐处看文字
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(R.asr_threads(cfg)) as ex:
            list(ex.map(lambda z: transcript(cfg, z[0], eps[z[0]['idx']], srcs[eps[z[0]['idx']]['src']], z[1][0]), todo))
    try:
        for k, (p, (part, ask, reason)) in enumerate(todo):
            e = eps[p['idx']]
            rows = transcript(cfg, p, e, srcs[e['src']], part)
            v = judge(cfg, p, part, ask, rows) if ask != 'check' else (
                judge(cfg, p, part, 'left', rows))
            listen, fix = suggest(cfg, p, part, v, rows)
            lost = sum(r['t1'] - r['t0'] for r in rows if not r['kept']) if v['verdict'] == 'over' else 0.0
            prio = {'over': HIGH, 'left': MID, 'unsure': MID if ask != 'check' else LOW}.get(v['verdict'])
            items.append(dict(num=p['num'], part=part, ask=ask, reason=reason, verdict=v['verdict'], why=v['why'],
                              prio=prio, listen=listen, fix=fix, lost=round(lost, 1), evidence=evidence(rows, part)))
            if progress and (k + 1) % 10 == 0:
                print(f'  已复核 {k + 1}/{len(todo)}', flush=True)
    finally:
        R._S.tier = tier
        R.asr_flush(cfg)
    order = {HIGH: 0, MID: 1, LOW: 2, None: 3}
    items.sort(key=lambda x: (order[x['prio']], int(x['num']), x['part']))
    jdump(items, wpath(cfg, 'advice.json'))
    from .refine import llm_record
    llm_record(cfg)          # 复核时问大模型的次数也记到这本书上
    write(cfg, items, len(todo))
    return items


def load(cfg):
    p = wpath(cfg, 'advice.json')
    return jload(p) if os.path.exists(p) else None


def impact(cfg, items, n_eps):
    """影响大不大：(要不要停下, 一句话说明)。"""
    high = [x for x in items if x['prio'] == HIGH]
    lost = sum(x['lost'] for x in high)
    big = (len(high) >= max(5, STOP_HIGH_RATIO * n_eps)) or lost > STOP_LOST_SEC
    msg = (f'{len(high)} 处可能剪掉了正文（共约 {lost / 60:.1f} 分钟）'
           + (f'，{sum(1 for x in items if x["prio"] == MID)} 处可能还有广告' if any(x['prio'] == MID for x in items) else ''))
    return big, msg


PART = {'head': '开头', 'tail': '结尾'}
VERDICT = {'over': '可能剪掉了正文', 'left': '可能还有广告/主播的话', 'unsure': '程序拿不准', 'ok': '复核没问题'}


def write(cfg, items, asked):
    show = [x for x in items if x['prio']]
    ok = [x for x in items if not x['prio']]
    lines = [f'《{cfg["book"].get("title") or cfg["name"]}》核对建议',
             f'程序复核了 {asked} 处拿不准的剪口：{len(ok)} 处没问题，不用管；下面 {len(show)} 处请按顺序听。' if asked
             else '没有拿不准的剪口，不用核对。',
             '时间都是播放器里这一章的播放时间。一次听完全部剪口：ca listen ' + cfg['name'], '']
    for i, x in enumerate(show, 1):
        lines.append(f'{i}. [{x["prio"]}] 第 {int(x["num"])} 集 {PART[x["part"]]}：{VERDICT[x["verdict"]]}')
        lines.append(f'   怎么听：{x["listen"]}')
        lines.append(f'   程序判断：{x["why"]}（起因：{x["reason"]}）')
        for tag, t in x['evidence']:
            lines.append(f'     [{tag}] {t}')
        if x['fix']:
            lines.append(f'   听了确实如此：{x["fix"]}')
        lines.append('   听了没问题：不用管')
        lines.append('')
    os.makedirs(cfg['output'], exist_ok=True)
    with open(os.path.join(cfg['output'], ADVICE_NAME), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return lines


def summary_lines(items, name, k=8):
    """终端和处理报告里用的几行。"""
    show = [x for x in items if x['prio']]
    if not show:
        return ['核对建议：程序复核后没有要人听的剪口'] if items else []
    out = [f'核对建议：{len(show)} 处要听（程序已复核排除 {len(items) - len(show)} 处），按顺序：']
    for x in show[:k]:
        out.append(f'  [{x["prio"]}] 第 {int(x["num"])} 集{PART[x["part"]]} {VERDICT[x["verdict"]]}：{x["listen"]}'
                   + (f' → {x["fix"]}' if x['fix'] else ''))
    if len(show) > k:
        out.append(f'  … 其余见 {ADVICE_NAME}')
    out.append(f'  一次听完：ca listen {name}')
    return out

