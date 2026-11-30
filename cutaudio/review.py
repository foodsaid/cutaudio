"""人工核对与修正。

cutaudio review 书名 [集数,集数...]   生成“核对清单.txt”（带时间的转写，当前切点已标出）
cutaudio cut 书名 [集数 时间段 ...]   按“人工修正.csv”（和命令行里写的）改切点，只重写改到的那几卷

时间一律是“成品里这一章的播放位置”——在播放器里听到哪儿就写哪儿。
人工修正.csv 每行一集：
  剪掉：要去掉的时间段，可写多段，用分号隔开。12:34-13:00；从某处剪到集尾写 15:08-；从集首剪到某处写 -0:05。
        挨着集首的段 = 开头多剪，挨着集尾的段 = 结尾多剪，其余的从中间剪掉。
  恢复：开头 / 结尾 / 中间 / 撤销（撤销 = 回到自动结果）。和“剪掉”同时填时先恢复、再按恢复后的时间剪。
cut 把填的内容换算成原音频时间存进 work/书名/manual_cuts.json，然后清空这两格，“已改”一栏写明现在改成了什么。
以后再自动重算（升级程序、改配置）也会套用这些修改，不会丢。
"""
import copy, os, re, csv
from .common import jdump, jload, kept_len, load_scan, play_to_src, quiet_point, src_to_play, wpath

FIX_NAME, LIST_NAME = '人工修正.csv', '核对清单.txt'
HEAD = ['集数', '标题', '剪掉', '恢复', '已改', '备注']
LEGACY = ('开头剪到', '结尾从')          # 0.1.12 以前的表：填的是原音频时间
RESTORE = {'开头': 'head', '结尾': 'tail', '中间': 'cuts', '撤销': 'all', '自动': 'all'}
FLAG_SKIP = ('保留原样', '已人工确认')


def mmss(t):
    return f'{int(t // 60)}:{t % 60:04.1f}'


def parse_time(s, minsec=True):
    s = str(s).strip().replace('：', ':').replace('．', '.').replace('。', '.')
    if not s:
        return None
    if s in ('不剪', '不切', '无'):
        return 'keep'
    if minsec and re.fullmatch(r'\d+(\.\d\d){1,2}', s):   # 0.03 / 12.17 / 1.02.03 是“分.秒”的写法（打冒号不方便），不是小数秒
        s = s.replace('.', ':')
    try:
        p = [float(x) for x in s.split(':')]
    except ValueError:
        raise ValueError(f'“{s}”不是时间（写成 12:17 或 12.17）') from None
    return sum(v * 60 ** i for i, v in enumerate(reversed(p)))


def parse_ranges(s):
    """'15:08-16:04；2:18-' -> [(908, 964), (138, None)]。写的是要剪掉的段，开头/结尾空着表示集首/集尾。
    前面加“保留”（或 keep）写的是要留下的段，换算成剪掉两头：'保留0:04-' -> [(None, 4)]，
    '保留0:04-15:08' -> [(None, 4), (908, None)]。"""
    s = re.sub(r'(保留|留下|keep)[\s;；,，、:：]*', '保留', str(s or '').strip(), flags=re.I)
    s = re.sub(r'\s*[-~～—–到至]+\s*', '-', s)
    out = []
    for tok in re.split(r'[;；,，、\s]+', s):
        if not tok:
            continue
        keep = tok.startswith('保留')
        body = tok.removeprefix('保留')
        if body.count('-') != 1:
            raise ValueError(f'“{tok}”不是时间段（写成 12:34-13:00，要留下的段写成 保留0:04-）')
        a, b = (parse_time(x) if x else None for x in body.split('-'))
        if 'keep' in (a, b):
            raise ValueError(f'“{tok}”不是时间段')
        if a is not None and b is not None and b <= a:
            raise ValueError(f'“{tok}”结束早于开始')
        if not keep:
            out.append((a, b))
            continue
        if not a and b is None:
            raise ValueError(f'“{tok}”是整集都留下，不用剪；要回到自动结果请用 撤销')
        if a:
            out.append((None, a))
        if b is not None:
            out.append((b, None))
    return out


def parse_restore(s):
    out = []
    for tok in re.split(r'[;；,，、\s]+', str(s or '').strip()):
        if not tok:
            continue
        w = tok.removeprefix('恢复')
        if w not in RESTORE:
            raise ValueError(f'恢复一栏只能写 开头/结尾/中间/撤销，收到“{tok}”')
        out.append(RESTORE[w])
    return out


def fix_path(cfg):
    return os.path.join(cfg['output'], FIX_NAME)


def manual_path(cfg):
    return wpath(cfg, 'manual_cuts.json')


def load_manual(cfg):
    p = manual_path(cfg)
    return jload(p) if os.path.exists(p) else {}


def num_key(x):
    d = re.sub(r'\D', '', str(x or ''))
    return str(int(d)) if d else None


def read_table(cfg):
    if not os.path.exists(fix_path(cfg)):
        return []
    with open(fix_path(cfg), encoding='utf-8-sig', newline='') as f:
        return [dict(r) for r in csv.DictReader(f) if num_key(r.get('集数'))]


def has_input(r):
    return any((r.get(k) or '').strip() for k in ('剪掉', '恢复') + LEGACY)


def table_pending(cfg):
    """修正表里有没有填了还没套用的内容。"""
    return any(has_input(r) for r in read_table(cfg))


def _snap(src, e, t):
    """把人工给的时间挪到附近 ±0.7 秒内最安静的一点，避免切在字中间。"""
    from .scan import decode_range
    L = e['end'] - e['start']
    a, b = max(0.0, t - 0.7), min(L, t + 0.7)
    if b - a < 0.2:
        return t
    x = decode_range(src['path'], src['spp'], e['start'] + a, e['start'] + b)
    q, _ = quiet_point(x, 0, b - a)
    return a + q


def _merge(cuts):
    out = []
    for a, b in sorted(cuts):
        if out and a <= out[-1][1] + 0.05:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def apply_one(auto, rec):
    """自动结果 + 人工修改 -> 这一集最终的切法。"""
    p = copy.deepcopy(auto)
    if not rec:
        return p
    notes = []
    if rec.get('head') is not None:
        p['head_cut'], p['head_how'] = round(float(rec['head']), 3), '人工指定'
        notes.append(f"开头剪掉 {p['head_cut']:.1f} 秒（自动是 {auto['head_cut']:.1f}）")
    if rec.get('tail') is not None:
        p['tail_cut'], p['tail_how'] = round(min(float(rec['tail']), p['dur']), 3), '人工指定'
        notes.append(f"结尾剪掉 {p['dur'] - p['tail_cut']:.1f} 秒（自动是 {auto['dur'] - auto['tail_cut']:.1f}）")
    # 自动结果里也可能有中间剪切（保留报幕时，报幕后的主播插话）：人工剪的和它合在一起；写了“恢复中间”才一并恢复
    mine = rec.get('cuts') or []
    base = [] if rec.get('no_auto_cuts') else (auto.get('cuts') or [])
    cuts = [[a, b] for a, b in _merge(base + mine) if b > p['head_cut'] and a < p['tail_cut']]
    if cuts:
        p['cuts'] = cuts
    else:
        p.pop('cuts', None)
    if mine:
        notes.append(f'中间剪掉 {len(mine)} 段共 {sum(b - a for a, b in mine):.1f} 秒（原音频 '
                     + '、'.join(f'{mmss(a)}-{mmss(b)}' for a, b in mine) + '）')
    elif rec.get('no_auto_cuts') and auto.get('cuts'):
        notes.append('中间剪切已恢复')
    p['flags'] = ['已人工确认']
    p['manual_note'] = '；'.join(notes) or '恢复成自动结果'
    return p


def edit_record(auto, rec, cut_txt, restore_txt, snap):
    """把一行填写（播放时间）换算成原音频时间的修改记录 rec。rec 进来时是成品现在的样子，出错抛 ValueError。"""
    rec = copy.deepcopy(rec or {})
    for w in parse_restore(restore_txt):
        if w == 'all':
            rec = {}
        elif w == 'head':
            rec['head'] = 0.0
        elif w == 'tail':
            rec['tail'] = auto['dur']
        else:
            rec['cuts'], rec['no_auto_cuts'] = [], True
    ranges = parse_ranges(cut_txt)
    if not ranges:
        return rec
    cur = apply_one(auto, rec)          # 先恢复，剪掉的时间按恢复后的成品算
    O = kept_len(cur)
    for a, b in ranges:
        a = 0.0 if a is None else a
        b = O if b is None else min(b, O)
        if a >= O - 0.3:
            raise ValueError(f'{mmss(a)} 超出了这一集的长度（成品里本集 {mmss(O)}）')
        if b - a < 0.3:
            raise ValueError(f'{mmss(a)}-{mmss(b)} 太短')
        if a <= 0.5 and b >= O - 0.5:
            raise ValueError('整集都剪掉了？不剪这集请用 恢复')
        if a <= 0.5:
            rec['head'] = round(snap(play_to_src(cur, b, after=True)), 3)
        elif b >= O - 0.5:
            rec['tail'] = round(snap(play_to_src(cur, a)), 3)
        else:
            rec['cuts'] = _merge((rec.get('cuts') or []) +
                                 [[round(snap(play_to_src(cur, a)), 3), round(snap(play_to_src(cur, b, after=True)), 3)]])
    if kept_len(apply_one(auto, rec)) < 5:
        raise ValueError('剪完不到 5 秒，请检查时间')
    return rec


def take_pending(cfg, auto_plan, eps, srcs, extra=None):
    """把修正表里填的（和命令行里的 extra：{集数: (剪掉, 恢复)}）换算后存进 manual_cuts.json，清空已套用的格子。
    返回 (套用的行数, 出错的行数)。"""
    rows = read_table(cfg)
    by_row = {num_key(r['集数']): r for r in rows}
    for k, (c, rs) in (extra or {}).items():
        r = by_row.get(str(k))
        if r is None:
            r = by_row[str(k)] = {'集数': str(k)}
            rows.append(r)
        # 命令行给的就是这一集最新的意思：替换掉表里没套用成的旧内容，免得一次写错、以后次次连坐
        if c or rs:
            r['剪掉'], r['恢复'] = c or '', rs or ''
            for col in LEGACY:
                r.pop(col, None)
            r['备注'] = ''
    todo = [r for r in rows if has_input(r)]
    if not todo:
        return 0, 0
    manual = load_manual(cfg)
    auto_by = {num_key(p['num']): p for p in auto_plan if num_key(p['num'])}
    ep_by = {e['idx']: e for e in eps}
    ok = bad = 0
    for r in todo:
        k = num_key(r['集数'])
        auto = auto_by.get(k)
        if auto is None:
            r['备注'] = '书里没有这一集，请检查集数'
            print(f'  第 {k} 集没有套用：书里没有这一集，请检查集数')
            bad += 1
            continue
        e = ep_by[auto['idx']]
        snap = lambda t, e=e: _snap(srcs[e['src']], e, t)
        try:
            rec = manual.get(k)
            # 旧表：开头剪到 / 结尾从，填的是原音频时间
            h, t = (parse_time(r.get(c) or '', minsec=False) for c in LEGACY)   # 旧栏是秒数，16.43 就是 16.43 秒
            if h is not None or t is not None:
                rec = copy.deepcopy(rec or {})
                if h is not None:
                    rec['head'] = 0.0 if h in ('keep', 0) else round(snap(min(h, auto['dur'] - 30)), 3)
                if t is not None:
                    rec['tail'] = auto['dur'] if t == 'keep' else round(snap(t), 3)
            rec = edit_record(auto, rec, r.get('剪掉'), r.get('恢复'), snap)
        except ValueError as ex:
            r['备注'] = f'看不懂，未套用：{ex}'
            print(f'  第 {k} 集没有套用：{ex}（填的是“{r.get("剪掉") or r.get("恢复") or ""}”）')
            bad += 1
            continue
        if rec:
            manual[k] = rec
        else:
            manual.pop(k, None)
        for c in ('剪掉', '恢复') + LEGACY:
            r[c] = ''
        ok += 1
    jdump(manual, manual_path(cfg))
    _write_table(cfg, rows)
    return ok, bad


def apply_fixes(cfg, plan, eps, srcs, extra=None):
    """自动结果 plan 上套人工修改（先把修正表里新填的换算存好）。原地修改 plan，返回改过的集数。"""
    ok, bad = take_pending(cfg, plan, eps, srcs, extra)
    if ok or bad:
        print(f'  修正表：新套用 {ok} 行' + (f'，{bad} 行没有套用（原因见上，也写在修正表“备注”里）' if bad else ''))
    manual = load_manual(cfg)
    n = 0
    for i, p in enumerate(plan):
        rec = manual.get(num_key(p['num']) or '')
        if rec:
            plan[i] = apply_one(p, rec)
            n += 1
    return n


def _write_table(cfg, rows):
    os.makedirs(cfg['output'], exist_ok=True)
    with open(fix_path(cfg), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, HEAD, extrasaction='ignore')
        w.writeheader()
        for r in sorted(rows, key=lambda r: int(num_key(r['集数']))):
            w.writerow(r)


def state_note(p):
    L, O = p['dur'], kept_len(p)
    s = f"成品里本集 {mmss(O)}：开头剪掉 {p['head_cut']:.1f} 秒，结尾剪掉 {L - p['tail_cut']:.1f} 秒"
    if p.get('cuts'):
        s += f"，中间剪掉 {len(p['cuts'])} 段"
    flags = [f for f in p['flags'] if f != '已人工确认']
    return s + ('；' + '；'.join(flags) if flags else '')


def sync_fix_table(cfg, plan, rows=()):
    """修正表总是在：列出需要核对的集、人工改过的集、填了还没套用的行，以及这次 review 的集。
    “备注”刷新成成品里现在的样子，“已改”写人工改成了什么。"""
    old = {num_key(r['集数']): r for r in read_table(cfg)}
    manual = load_manual(cfg)
    by = {num_key(p['num']): p for p in plan if num_key(p['num'])}
    want = {k for k, p in by.items() if [f for f in p['flags'] if f not in FLAG_SKIP]}
    want |= {num_key(p['num']) for p in rows} | set(manual) | {k for k, r in old.items() if has_input(r)}
    out = []
    for k in want:
        p = by.get(k)
        r = old.get(k) or {'集数': p['num'] if p else k}
        if p:
            r['集数'], r['标题'] = p['num'], p['title']
            r['已改'] = p.get('manual_note', '') if k in manual else ''
            if not (has_input(r) and (r.get('备注') or '').startswith('看不懂')):
                r['备注'] = state_note(p)
        out.append(r)
    _write_table(cfg, out)


def run_review(cfg, only=None):
    from .scan import decode_range
    from . import refine as R
    scan = load_scan(cfg)
    plan = jload(wpath(cfg, 'plan.json'))
    eps = {e['idx']: e for e in scan['episodes']}
    srcs = {x['key']: x for x in scan['sources']}
    for p in plan:
        if p['idx'] in eps:
            p['title'] = eps[p['idx']]['title']   # 标题以当前规则清理过的为准
    if only:
        want = {int(x) for x in re.split(r'[,，\s]+', only) if x.strip()}
        rows = [p for p in plan if num_key(p['num']) and int(num_key(p['num'])) in want]
    else:
        rows = [p for p in plan if [f for f in p['flags'] if f not in FLAG_SKIP]]
    os.makedirs(cfg['output'], exist_ok=True)
    out = [f'《{cfg["book"].get("title") or cfg["name"]}》核对清单：共 {len(rows)} 集',
           '左边的时间是成品里这一章的播放位置（和播放器里一致）；“已剪”的行现在成品里没有。',
           f'要改就在同目录 {FIX_NAME} 的“剪掉”一栏写时间段（如 15:08-），然后运行 cutaudio cut {cfg["name"]}',
           f'也可以不填表，直接：cutaudio cut {cfg["name"]} 集数 时间段 …（如 cutaudio cut {cfg["name"]} 190 15:08-）', '']
    for n, p in enumerate(rows):
        e = eps[p['idx']]; src = srcs[e['src']]; L = p['dur']
        out += ['=' * 70, f"第 {p['num']} 集 {p['title']}（成品里本集 {mmss(kept_len(p))}）",
                f"  现在：{state_note(p)}",
                f"  开头：{p['head_how'] or '不剪'}；结尾：{p['tail_how'] or '不剪'}"]
        if p.get('manual_note'):
            out.append(f"  人工改过：{p['manual_note']}")
        # 只转写切点附近：开头到切点后 45 秒，结尾从切点前 90 秒到集尾（以前结尾要听 15 分钟，很慢）
        for name, a, b in (('开头', 0.0, min(L, max(90.0, p['head_cut'] + 45))),
                           ('结尾', max(0.0, min(L - 120, p['tail_cut'] - 90)), L)):
            def _tr(a=a, b=b):
                x = decode_range(src['path'], src['spp'], e['start'] + a, e['start'] + b)
                return [list(z) for z in R.transcribe_long(cfg, x)[0]]
            sents = R.asr_cached(cfg, f"r{p['idx']}:{a:.1f}-{b:.1f}", _tr)
            out.append(f'  ---- {name} ----')
            for s0, s1, t in sents:
                pt = src_to_play(p, a + (s0 + s1) / 2)
                out.append(f'    {mmss(max(0.0, pt - (s1 - s0) / 2)):>8}  {t}' if pt is not None else f'      已剪  {t}')
        out.append('')
        if (n + 1) % 10 == 0:
            print(f'  已转写 {n + 1}/{len(rows)}', flush=True)
    R.asr_flush(cfg)
    lp = os.path.join(cfg['output'], LIST_NAME)
    with open(lp, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
    sync_fix_table(cfg, plan, rows)
    print(f'核对清单：{lp}\n修正表：{fix_path(cfg)}（填好后运行 cutaudio cut {cfg["name"]}）')


def parse_cmd_edits(tokens):
    """命令行：190 15:08- 228 12:57-14:00 1314 恢复结尾 2:18- -> {190: ('15:08-', ''), ...}"""
    out, cur = {}, None
    for t in tokens:
        if re.fullmatch(r'\d+', t):
            cur = int(t)
            out.setdefault(cur, ['', ''])
            continue
        if cur is None:
            raise SystemExit(f'先写集数再写时间段，例如：190 15:08-（收到的是 {t!r}）')
        col = 1 if t.removeprefix('恢复') in RESTORE else 0
        out[cur][col] = '；'.join(x for x in (out[cur][col], t) if x)
    return {k: tuple(v) for k, v in out.items()}


def keep_tokens(tokens):
    """keep 命令：时间段写的是要留下的部分。'993 0:42-21:41' -> '993 保留0:42-21:41'（集数、恢复/撤销原样）。"""
    out = []
    for t in tokens:
        if re.fullmatch(r'\d+', t) or t.removeprefix('恢复') in RESTORE or t.startswith('保留') or t.lower().startswith('keep'):
            out.append(t)
        else:
            out.append('保留' + t)
    return out


def replan(cfg, extra=None):
    """在自动结果上重新套人工修改，写 plan.json；不重新语音识别。没有自动结果时先跑一遍精修。"""
    from .refine import finish_plan, run_refine
    auto_p = wpath(cfg, 'plan_auto.json')
    if not os.path.exists(auto_p):
        run_refine(cfg, extra=extra)
        return
    scan = load_scan(cfg)
    finish_plan(cfg, jload(auto_p), scan['episodes'], {x['key']: x for x in scan['sources']}, extra=extra)


def run_fix(cfg, tokens=(), parts=None, force=False):
    """套人工修改，只重写改到的卷。"""
    replan(cfg, parse_cmd_edits(tokens))
    from .export import run_output
    run_output(cfg, parts, force=force)


LISTEN_NAME = '试听串烧.m4a'


def listen_clips(p, before=3.0, after=5.0):
    """一集要听的剪口：[(说明, [(起, 止), (起, 止)]), ...]，时间是原音频本集内的秒数，两段之间放一声提示音。
    开头：剪掉的最后几秒 | 成品的头几秒；结尾：成品的最后几秒 | 剪掉的头几秒；中间剪口：剪口前 | 剪口后。"""
    L, out = p['dur'], []
    h, t = p['head_cut'], p['tail_cut']
    out.append(('开头', [(max(0.0, h - before), h), (h, min(t, h + after))] if h > 0.05 else [(0.0, min(t, after))]))
    for a, b in p.get('cuts') or []:
        play = src_to_play(p, a)
        out.append((f'中间剪口（成品 {mmss(play or 0)}）', [(max(h, a - after), a), (b, min(t, b + after))]))
    O = kept_len(p)
    out.append((f'结尾（成品 {mmss(max(0.0, O - after))} 起）',
                [(max(h, t - after), t), (t, min(L, t + before))] if L - t > 0.05 else [(max(h, t - after), t)]))
    return out


def run_listen(cfg, only=None):
    """把要核对的集的剪口拼成一个音频，一口气听完。章节名写着第几集、哪个剪口，滴的一声就是剪口。"""
    import numpy as np
    from .common import SR, run_ff
    from .scan import decode_range
    scan = load_scan(cfg)
    plan = jload(wpath(cfg, 'plan.json'))
    eps = {e['idx']: e for e in scan['episodes']}
    srcs = {x['key']: x for x in scan['sources']}
    from .advice import load as load_advice, PART
    adv = None if only else load_advice(cfg)
    by_num = {num_key(p['num']): p for p in plan}
    if only:
        want = {int(x) for x in re.split(r'[,，\s]+', only) if x.strip()}
        rows = [p for p in plan if num_key(p['num']) and int(num_key(p['num'])) in want]
        picks = [(p, None, '') for p in rows]
    elif adv is not None:
        # 有核对建议：只放程序复核后仍要人听的剪口，按“先听/再听”的顺序
        picks = [(by_num[num_key(x['num'])], PART[x['part']], f"{i}.[{x['prio']}] ")
                 for i, x in enumerate([x for x in adv if x['prio']], 1) if num_key(x['num']) in by_num]
        rows = list({id(p): p for p, _, _ in picks}.values())
    else:
        rows = [p for p in plan if [f for f in p['flags'] if f not in FLAG_SKIP]]
        picks = [(p, None, '') for p in rows]
    if not picks:
        print('没有需要听的剪口；要听指定的集：ca listen 书名 集数,集数')
        return None
    tone = (0.25 * np.sin(2 * np.pi * 1000 * np.arange(int(0.15 * SR)) / SR)).astype(np.float32)
    beep = np.concatenate([np.zeros(int(0.15 * SR), np.float32), tone, np.zeros(int(0.15 * SR), np.float32)])
    gap = np.zeros(int(1.0 * SR), np.float32)
    parts, chapters, pos = [], [], 0
    for p, part, tag in picks:
        e = eps[p['idx']]; src = srcs[e['src']]
        for name, segs in listen_clips(p):
            if part and not name.startswith(part):
                continue
            xs = [decode_range(src['path'], src['spp'], e['start'] + a, e['start'] + b) for a, b in segs if b - a > 0.05]
            if not xs:
                continue
            clip = xs[0] if len(xs) == 1 else np.concatenate([xs[0], beep, xs[1]])
            chapters.append((pos, f"{tag}第{p['num']}集 {name}"))
            parts += [clip, gap]
            pos += len(clip) + len(gap)
    x = np.concatenate(parts)
    raw, meta = wpath(cfg, 'listen.f32'), wpath(cfg, 'listen.meta.txt')
    x.astype(np.float32).tofile(raw)
    from .export import esc
    lines = [';FFMETADATA1', f'title={esc((cfg["book"].get("title") or cfg["name"]) + " 剪口试听")}']
    for k, (t0, title) in enumerate(chapters):
        t1 = chapters[k + 1][0] if k + 1 < len(chapters) else len(x)
        lines += ['[CHAPTER]', 'TIMEBASE=1/1000', f'START={int(t0 * 1000 / SR)}', f'END={int(t1 * 1000 / SR)}', f'title={esc(title)}']
    with open(meta, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    os.makedirs(cfg['output'], exist_ok=True)
    dst = os.path.join(cfg['output'], LISTEN_NAME)
    run_ff(['-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', raw, '-i', meta, '-map', '0:a',
            '-map_metadata', '1', '-map_chapters', '1', '-c:a', 'aac', '-b:a', '64k', '-f', 'ipod', dst], check=True)
    os.remove(raw); os.remove(meta)
    print(f'剪口试听：{dst}\n  {len(rows)} 集、{len(chapters)} 个剪口，共 {mmss(len(x) / SR)}。'
          f'每段“滴”的一声就是剪口：开头段滴之前是剪掉的、之后是成品；结尾段滴之前是成品、之后是剪掉的。')
    print(f'  章节名写着第几集、哪个剪口；听到不对，记下集数，用 cutaudio cut {cfg["name"]} 集数 时间段 修正')
    return dst
