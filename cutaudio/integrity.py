"""集数核对：导出前确认成品完整、顺序对、没混进别的书。

主播每集开头报的“第几集”是唯一能和文件顺序对照的线索。把它串成一条线和文件编号比：
- 整段错开一两个数（主播报错号、平台多拆或少拆了一集）：内容是连着的，只在报告里说明；
- 报的集数倒退（后一个文件报的比前一个小）：两集的顺序多半颠倒了；
- 开头是另一本书的平台片头（“欢迎收听……《另一本书》”）、或报的集数和前后差得离谱：多半混进了别的书；
- 某个文件比全书典型长度短得多：多半是预告、试听片段或别的书。
后三种会影响完整性，auto 会在导出前停下来问；处理办法写进配置的 exclude / swap。"""
import bisect
import re
from collections import Counter
from statistics import median
from .common import EP_UNIT_HEARD, cn2int

NUM_RE = re.compile(rf'^[第地帝弟的]?([0-9零〇一二两兩三四五六七八九十百千]{{1,12}})[{EP_UNIT_HEARD}]')
FOREIGN_RE = re.compile(r'欢迎收听|出品|播讲|为您播|为你播')
TITLE_RE = re.compile(r'《([^》]{2,20})》')
GENERIC = set('书之的传记录与和')        # 书名里常见、不能说明是同一本书的字


ANY_NUM_RE = re.compile(rf'第([0-9零〇一二两兩三四五六七八九十百千]{{1,12}})[{EP_UNIT_HEARD}]')


def spoken_num(txt):
    """开头报的第几集。有的主播先念片头（“《示例书》改编自……制作。第一百二十五集”），所以开头没有时，
    再找开头 80 个字里第一个带“第”的“第N集/章/回…”。"""
    txt = txt or ''
    m = NUM_RE.match(txt) or ANY_NUM_RE.search(txt[:80])
    if not m:
        return None
    try:
        d = cn2int(m.group(1))
    except Exception:
        return None
    return None if d in (1234, 2234) else d       # 识别时示例提示被照抄，不是报幕


def _other_book(txt, title, names=()):
    """开头念的书名和本书一个字都对不上：别的书。语音识别常把书名念错几个字，只要有一个字相同就当本书；
    书名号里也可能是作者、演播的名字（“演播《某主播》”），这些不算书名。"""
    if not title or not FOREIGN_RE.search(txt or ''):
        return None
    marks = [m.group(1) for m in TITLE_RE.finditer(txt)]
    marks = [x for x in marks if not any(n and len(set(x) & set(n)) >= min(2, len(set(n))) for n in names)]
    if not marks or any((set(x) & set(title)) - GENERIC for x in marks):
        return None
    return marks[0]


EXACT = 20          # 报的集数和文件编号相差这么多以内，才拿来推断“这一段错开几”（其余多是百位被吃掉或听错）
WIN = 15            # 推断错开几时，看前后多少个报号可信的集


def fits(d, e):
    """报的 d 和应有的 e 对得上吗：完全相同，或者后两位相同（报幕紧贴片头时百位、千位常被吃掉或听错：
    “第三百零三集”听成“第三集”、“第一千零五十九集”听成“2059集”）。"""
    return e > 0 and (d == e or d % 100 == e % 100)


def _offsets(known):
    """每个报号可信的集所在那一段“文件编号比报的大几”：取前后 WIN 个可信报号里最多的那个差值。
    整本书一个差值（前面多了几个片花、主题曲文件）或分几段（中间多拆、少拆了一集）都能认出来。"""
    exact = [(n, n - d) for n, d in known if abs(n - d) <= EXACT]
    out = {}
    for k, (n, _) in enumerate(exact):
        near = [o for _, o in exact[max(0, k - WIN):k + WIN + 1]]
        out[n] = Counter(near).most_common(1)[0][0]
    return out, exact


def check(cfg, plan, eps=None):
    """集数核对。集数都是文件编号（和 cut / review 用的一样）。返回
    runs=[(错开几, 起, 止)]  每段文件编号比主播报的大几；
    swap=[(a, b)]          两集各自报的正好是对方该报的集数：顺序颠倒；
    repeat / skip          可信报号里的重号、跳号（多是主播报错，只写进报告）；
    noisy=N                报的集数没听清、对不上的集数（只计数）；
    foreign=[(n, 说明)]     开头是别的书；short=[(n, 秒)] 明显过短（可能下载不完整，建议试听）。"""
    title = (cfg['book'].get('title') or cfg.get('name') or '')
    rows = [p for p in plan if '保留原样' not in p['flags']]
    out = dict(runs=[], swap=[], repeat=[], skip=[], noisy=0, foreign=[], short=[])
    if not rows:
        return out
    num = lambda p: int(p['num'])
    names = [str(cfg['book'].get(k) or '') for k in ('author', 'narrator')]
    said = [(num(p), spoken_num(p.get('head_txt')), p) for p in rows]
    for n, _, p in said:
        other = _other_book(p.get('head_txt'), title, names)
        if other:
            out['foreign'].append((n, f'开头是别的书《{other}》'))
    bad = {n for n, _ in out['foreign']}
    known = [(n, d) for n, d, _ in said if d is not None and n not in bad]
    off, exact = _offsets(known)
    # 没有可信报号的集，用最近一个可信报号的错开值
    keys = sorted(off)
    def off_at(n):
        if not keys:
            return 0
        i = bisect.bisect_right(keys, n)
        return off[keys[i - 1]] if i else off[keys[0]]
    out['noisy'] = sum(1 for n, d in known if not fits(d, n - off_at(n)))
    # 分段：连续同一个错开值的一段
    for n in keys:
        if out['runs'] and out['runs'][-1][0] == off[n]:
            out['runs'][-1][2] = n
        else:
            out['runs'].append([off[n], n, n])
    ex = dict(exact)
    for a in keys:
        b = a + 1
        if b not in ex:
            continue
        da, db = a - ex[a], b - ex[b]               # 两集各自报的集数
        o = off_at(a)
        if da == b - o and db == a - o:
            out['swap'].append((a, b))
        elif da == db:
            out['repeat'].append((a, b, da))
        elif db - da > 1:
            out['skip'].append((a, b, list(range(da + 1, db))))
    durs = [p['dur'] for p in rows]
    med = median(durs)
    for p in rows:
        if med > 300 and p['dur'] < 0.35 * med and num(p) not in bad:
            out['short'].append((num(p), p['dur']))
    return out


def blocking(res, cfg):
    """会影响完整性、配置里还没处理的问题：[(集数们, 说明, 建议)]。
    只有证据确凿的才算：开头是别的书、两集各自报的正好是对方的集数。过短的集只提醒试听，不建议删
    （更可能是下载不完整，删了反而丢内容）。"""
    ex = {int(x) for x in cfg.get('exclude') or []}
    sw = {tuple(sorted(int(x) for x in s)) for s in cfg.get('swap') or []}
    ok = {int(x) for x in cfg.get('integrity_ok') or []}
    out = []
    for n, why in res['foreign']:
        if n not in ex and n not in ok:
            out.append(([n], f'第 {n} 集{why}', 'exclude'))
    for a, b in res['swap']:
        if (a, b) not in sw and not {a, b} & (ex | ok):
            out.append(([a, b], f'第 {a}、{b} 集顺序颠倒（两集报的正好是对方的集数）', 'swap'))
    return out


def _span(ns):
    ns = sorted(ns)
    parts, a = [], ns[0]
    for x, y in zip(ns, ns[1:] + [None]):
        if y != x + 1:
            parts.append(f'{a}' if a == x else f'{a}–{x}')
            if y is not None:
                a = y
    return '、'.join(parts[:6]) + ('…' if len(parts) > 6 else '')


def summary(res):
    """给报告用的几行说明。"""
    lines = []
    runs = res.get('runs') or []
    if runs and not (len(runs) == 1 and runs[0][0] == 0):
        def seg(o, a, b):
            how = '一致' if o == 0 else ('文件编号比主播报的' + ('大' if o > 0 else '小') + f' {abs(o)}')
            return f'第 {a}–{b} 集{how}'
        segs = '；'.join(seg(*r) for r in runs[:8]) + ('…' if len(runs) > 8 else '')
        lines.append(f'主播报的集数和文件编号：{segs}（前面多了片花等文件、或平台拆分不同；内容是连着的，报幕照样剪掉）')
    if res.get('repeat'):
        lines.append('同一个集数报了两次：' + '、'.join(f'第 {a}/{b} 集' for a, b, _ in res['repeat'][:6])
                     + (f' 等 {len(res["repeat"])} 处' if len(res['repeat']) > 6 else '') + '（多是主播报错）')
    if res.get('skip'):
        lines.append('报号跳过：' + '、'.join(f'第 {a}→{b} 集' for a, b, _ in res['skip'][:6])
                     + (f' 等 {len(res["skip"])} 处' if len(res['skip']) > 6 else '') + '（多是主播报错）')
    if res.get('noisy'):
        lines.append(f'另有 {res["noisy"]} 集报的集数没听清（多是百位被片头吃掉或听错），不影响')
    for n, why in res['foreign']:
        lines.append(f'第 {n} 集{why}')
    for a, b in res['swap']:
        lines.append(f'第 {a}、{b} 集顺序颠倒')
    for n, d in res['short']:
        lines.append(f'！第 {n} 集只有 {d / 60:.1f} 分钟，比全书典型长度短得多：可能下载不完整，也可能是预告、花絮，建议试听')
    return lines
