"""第 1 步：扫描输入 -> 源文件与分集清单；必要时统一编码；解码并缓存每集首尾窗口。"""
import threading
import os, re, glob, binascii
from collections import defaultdict
import numpy as np
import av
from .common import clean_title, AUDIO_EXT, NUM_RE, SR, jdump, jload, parse_episode, pool, run_ff, src_key, wpath, jload_cache


SCAN_V = 3        # 集数、标题的认法改了就加 1：已扫描的书重跑时按新规则重排，结果变了才重扫


def file_sig(path):
    """文件大小+修改时间：同名文件被换掉（比如重新下载了损坏的集）时能察觉。"""
    st = os.stat(path)
    return f'{st.st_size}:{int(st.st_mtime)}'


ZERO_RUN = 2048   # 音频数据里连续这么多字节全是 0，就是下载不完整留下的空洞（正常压缩音频不会出现）


def mdat_ranges(path):
    """MP4/M4A 里音频数据（mdat）所在的字节范围；不是 MP4 时返回整个文件。"""
    import struct
    size = os.path.getsize(path)
    out, pos = [], 0
    with open(path, 'rb') as f:
        while pos + 8 <= size:
            f.seek(pos)
            h = f.read(16)
            n, typ = struct.unpack('>I', h[:4])[0], h[4:8]
            hdr = 8
            if n == 1:
                n, hdr = struct.unpack('>Q', h[8:16])[0], 16
            elif n == 0:
                n = size - pos
            if n < hdr or not typ.isascii():
                return [(0, size)]
            if typ == b'mdat':
                out.append((pos + hdr, min(size, pos + n)))
            pos += n
    return out or [(0, size)]


def has_zero_hole(path, run=ZERO_RUN):
    """快速检查：只读字节、不解码，看音频数据里有没有大段的 0。"""
    pat, chunk = bytes(run), 8 << 20
    with open(path, 'rb') as f:
        for a, b in mdat_ranges(path):
            pos = a
            while pos < b:
                f.seek(pos)
                buf = f.read(min(chunk + run, b - pos))
                if pat in buf:
                    return True
                pos += chunk
    return False


def _quick(path):
    try:
        return path, has_zero_hole(path)
    except Exception:
        return path, False        # 读不了的文件交给扫描那一步记下来，这里不管


def damage_scan_safe(path):
    try:
        return damage_scan(path)
    except Exception:
        return path, 0.0, []


def check_sources(cfg):
    """开工前检查原始文件是否完整：先快速找空洞，有嫌疑的再解码定位。
    返回 [(文件名, 缺失秒数, [[起, 止], ...]), ...]（按文件名排序），结果按文件签名缓存在 damage.json。"""
    files = sorted(f for f in glob.glob(os.path.join(glob.escape(cfg['input']), '*')) if f.lower().endswith(AUDIO_EXT))
    path = wpath(cfg, 'damage.json')
    cache = jload_cache(path)
    todo = [f for f in files if cache.get(os.path.basename(f), {}).get('sig') != file_sig(f)]
    if todo:
        with pool(min(16, len(todo))) as ex:
            hits = [p for p, bad in ex.map(_quick, todo) if bad]
            for f in todo:
                if f not in hits:
                    cache[os.path.basename(f)] = dict(sig=file_sig(f), lost=0.0, spans=[])
            for p, lost, spans in ex.map(damage_scan_safe, hits):
                cache[os.path.basename(p)] = dict(sig=file_sig(p), lost=lost, spans=spans, decoded=2)
        jdump(cache, path)
    return [(os.path.basename(f), cache[os.path.basename(f)]['lost'], cache[os.path.basename(f)]['spans'])
            for f in files if cache[os.path.basename(f)]['lost'] >= 0.5]


def write_damage_list(cfg, damaged):
    """写 output/书名/源文件损坏清单.txt，供人工复核、重新下载。返回文件路径。"""
    def mm(t):
        t = int(round(t))
        return f'{t // 60}:{t % 60:02d}'
    os.makedirs(cfg['output'], exist_ok=True)
    path = os.path.join(cfg['output'], '源文件损坏清单.txt')
    total = sum(x[1] for x in damaged)
    lines = [f"《{cfg['book'].get('title') or cfg['name']}》源文件损坏清单",
             f"原始文件目录：{cfg['input']}",
             f'共 {len(damaged)} 个文件不完整，合计缺 {mmss(total)}。',
             '这些位置的数据全是 0（多为下载不完整），任何播放器都放不出声音，只能重新下载。',
             '复核：用播放器跳到下面的位置听，会无声、卡顿或直接跳过。',
             '处理：重新下载这些文件，用同样的文件名替换后，再运行同一条命令，只会重做换过的文件；',
             '      确认不补、就按现有文件做成成品：命令后面加 --allow-damaged。',
             '', '缺失  位置（分:秒）  文件']
    for name, lost, spans in sorted(damaged, key=lambda x: -x[1]):
        lines.append(f"{mmss(lost):>7}  {'、'.join(f'{mm(a)}–{mm(b)}' for a, b in spans)}  {name}")
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return path


def damage_scan(path):
    """整文件解码一遍，找出解不出来的包（下载不完整时常见：一段数据全是 0，或者后半截没有了）。
    返回 (path, 缺失秒数, [[起, 止], ...])，时间以秒计。"""
    c = av.open(path)
    st = c.streams.audio[0]
    bad, last = [], 0.0
    for p in c.demux(st):
        if p.dts is None or not p.size:
            continue
        try:
            p.decode()
            if p.pts is not None:
                last = float((p.pts + (p.duration or 0)) * p.time_base)
        except av.FFmpegError:
            t = float(p.pts * p.time_base) if p.pts is not None else 0.0
            d = float(p.duration * p.time_base) if p.duration else 0.0
            if bad and t - bad[-1][1] < 1.0:
                bad[-1][1] = t + d
            else:
                bad.append([t, t + d])
            bad[-1].append(d)
    full = float(st.duration * st.time_base) + float((st.start_time or 0) * st.time_base) if st.duration else 0.0
    if 'mp4' in c.format.name and full - last > 3.0:      # 文件头写着 11 分钟，声音到 9 分钟就没了：后半截没下载下来
        bad = [b for b in bad if b[1] < last] + [[last, full, full - last]]
    c.close()
    spans = [[round(a, 1), round(b, 1)] for a, b, *_ in bad]
    return path, round(sum(sum(x[2:]) for x in bad), 1), spans


def probe(path):
    c = av.open(path)
    a = c.streams.audio[0]
    cc = a.codec_context
    info = dict(path=path, key=src_key(path), codec=cc.name, profile=cc.profile or '', sr=cc.sample_rate,
                channels=cc.channels, bitrate=int((a.bit_rate or c.bit_rate or 0) / 1000),
                extradata=binascii.hexlify(cc.extradata or b'').decode(),
                dur=float(c.duration / 1e6) if c.duration else 0.0,
                cover=any(s.type == 'video' for s in c.streams), tags=dict(c.metadata), sig=file_sig(path))
    try:
        chs = c.chapters()
    except Exception:
        chs = []
    info['chapters'] = [dict(start=float(ch['start'] * ch['time_base']), end=float(ch['end'] * ch['time_base']),
                             title=ch.get('metadata', {}).get('title', '')) for ch in chs]
    c.close()
    return info


def probe_safe(path):
    """probe 出错（其实不是音频、文件坏了、没有音轨）时不抛出，返回 (None, 原因)：一个坏文件不能让整本书停下。"""
    try:
        return probe(path), None
    except Exception as ex:
        return None, f'{type(ex).__name__}: {ex}'[:300]


def list_sources(cfg, unreadable=None):
    """读每个音频文件的基本信息。读不了的文件跳过，记进 unreadable（[{file, sig, err}]），写进“需要核对.txt”。"""
    files = [f for f in glob.glob(os.path.join(glob.escape(cfg['input']), '*')) if f.lower().endswith(AUDIO_EXT)]
    if not files:
        raise SystemExit(f"输入目录没有音频文件：{cfg['input']}")
    with pool(min(16, len(files))) as ex:
        got = list(ex.map(probe_safe, files))
    out = []
    for f, (info, err) in zip(files, got):
        if info is None:
            if unreadable is not None:
                unreadable.append(dict(file=os.path.basename(f), sig=file_sig(f), err=err))
            print(f'   ! 读不了，跳过：{os.path.basename(f)}（{err}）', flush=True)
        else:
            out.append(info)
    if not out:
        raise SystemExit(f"输入目录里的音频文件都读不了：{cfg['input']}")
    return out


def _transcode(a):
    src, dst, br, sr, ch = a
    if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
        tmp = dst + '.tmp.m4a'
        # 源文件有损坏的包时 ffmpeg 会刷大量报错，这里收起来；损坏情况由 damage_scan 统一报告
        r = run_ff(['-v', 'error', '-y', '-i', src, '-vn', '-map_metadata', '0', '-c:a', 'aac', '-b:a', f'{br}k',
                    '-ar', str(sr), '-ac', str(ch), tmp], capture_output=True)
        if r.returncode:
            err = r.stderr.decode('utf-8', 'replace').strip().splitlines()[-3:]
            raise RuntimeError(f'转码失败：{os.path.basename(src)}\n' + '\n'.join(err))
        os.replace(tmp, dst)
    return dst


FRONT_RE = re.compile('片花|预告|序|前言|楔子|引子|简介|导读|开篇')


SEQ_RE = re.compile(r'^(\d{2,6})[\s._\-、]+(?=\S)')
LEAD_RE = re.compile(r'^(\d{1,6})(?:[\s._\-、]+|(?=[《「【]))(?=\S)')     # “12.标题”“12 标题”，或数字后面直接是书名号“12《书名》”


def seq_prefixed(names):
    """文件名开头是否是流水号（“0002-第001集 标题”）：大多数文件都有，且去掉后多数还有“第N集”。"""
    m = [SEQ_RE.match(n) for n in names]
    hit = [n[x.end():] for n, x in zip(names, m) if x]
    return len(names) >= 3 and len(hit) >= 0.8 * len(names) and sum(bool(NUM_RE.search(h)) for h in hit) >= 0.5 * len(hit)


def _gaps(ns):
    return (max(ns) - min(ns) + 1 - len(set(ns))) if ns else 0


def naming(cfg, sources):
    """认出这本书文件名的规律：集数从哪里读。几种读法都按整本书试一遍，哪种重号最少、缺的最少、断号最少用哪种：
    seq   文件名开头是流水号、后面才是“第N集”（“0002-第001集 标题”）：集数按“第N集”，顺序按流水号
    lead  每个文件都以数字开头（“1227.书名-神圣之战第一篇章”）：开头的数字就是集数，标题里的“第一篇”不算
    tag   集数和标题优先读文件内嵌的标题，没有再读文件名
    name  集数优先读文件名，标题读内嵌的（内嵌标题只写“2”表示上一章第 2 部分这类）
    返回 dict(how, nums, desc)；一个文件里装了很多章的书，章节各自按章节名读。"""
    bt = cfg['book'].get('title')
    loose = [s for s in sources if len(s['chapters']) <= 1]
    names = [os.path.basename(s.get('orig', s['path'])) for s in loose]
    multi = [s for s in sources if len(s['chapters']) > 1]
    if multi and not loose:
        return dict(how='tag', nums=[], desc=f"{len(multi)} 个文件里分了章节：集数、标题按章节名读")
    if seq_prefixed(names) and len(loose) == len(sources):
        nums = [parse_episode(n[m.end():] if (m := SEQ_RE.match(n)) else n, bt)[0] for n in names]
        return dict(how='seq', nums=nums, desc=describe_names(names, 'seq', nums))

    def by_tag(s, name_first):
        n1 = parse_episode(s['tags'].get('title'), bt)[0] if s['tags'].get('title') else None
        n2 = parse_episode(os.path.basename(s.get('orig', s['path'])), bt)[0]
        return (n2 if n2 is not None else n1) if name_first else (n1 if n1 is not None else n2)
    cand = {}
    leads = [LEAD_RE.match(n) for n in names]
    if len(loose) == len(sources) >= 3 and all(leads):
        cand['lead'] = [int(m.group(1)) for m in leads]
    cand['tag'] = [by_tag(s, False) for s in loose]
    cand['name'] = [by_tag(s, True) for s in loose]
    order = ['lead', 'tag', 'name']            # 一样好时的先后

    def score(k):
        ns = [n for n in cand[k] if n is not None]
        d = len(ns) - len(set(ns))
        # 开头数字的读法要求一个不重；内嵌标题 / 文件名两种读法只比重号（缺号是原始文件的事，两种读法一样）
        return (d, len(cand[k]) - len(ns), _gaps(ns) if k == 'lead' else 0, order.index(k))
    ok = [k for k in cand if k != 'lead' or score(k)[0] == 0]
    how = min(ok, key=score)
    if how == 'name' and score('name')[0] >= score('tag')[0]:
        how = 'tag'                             # 文件名读法只在重号确实更少时才用
    return dict(how=how, nums=cand[how], desc=describe_names(names, how, cand[how]))


EP_WORD = re.compile(r'第\s*[0-9零〇一二两兩三四五六七八九十百千]+\s*([集章回话节篇期])')


def describe_names(names, how, nums):
    """一句话说清认出的规律，例如：文件名规律 {序号}.书名-{标题}-某站；集数读开头的数字；集数 1~1511，不缺不重。"""
    stem = [os.path.splitext(n)[0] for n in names]
    head = ''
    if how == 'lead':
        rest = [n[LEAD_RE.match(n).end():] if LEAD_RE.match(n) else n for n in stem]
        sep = os.path.commonprefix([n[len(LEAD_RE.match(n).group(1)):LEAD_RE.match(n).end()] for n in stem if LEAD_RE.match(n)])
        head = '{序号}' + sep
    elif how == 'seq':
        rest = [n[SEQ_RE.match(n).end():] if SEQ_RE.match(n) else n for n in stem]
        head = '{流水号}' + (os.path.commonprefix([n[len(SEQ_RE.match(n).group(1)):SEQ_RE.match(n).end()]
                                                  for n in stem if SEQ_RE.match(n)]) or '')
    else:
        rest = stem
    if how != 'lead':
        rest = [EP_WORD.sub(r'第{集数}\1', n, count=1) for n in rest]
    pre = os.path.commonprefix(rest)
    suf = os.path.commonprefix([r[len(pre):][::-1] for r in rest])[::-1]
    tpl = f'{head}{pre}{{标题}}{suf}' if len(names) > 1 else stem[0]
    ns = [n for n in nums if n is not None]
    if not ns:
        return f'文件名规律：{tpl}（没有集数，按文件名顺序）'
    dup, gap = len(ns) - len(set(ns)), _gaps(ns)
    src = {'seq': '集数读“第N集”，顺序按流水号', 'lead': '集数读开头的数字（标题里的“第几篇/章”不算）',
           'tag': '集数读内嵌标题，没有再读文件名', 'name': '集数读文件名，标题读内嵌标题'}[how]
    return (f'文件名规律：{tpl}；{src}；集数 {min(ns)}~{max(ns)}，' +
            ('不缺不重' if not dup and not gap else f"缺 {gap} 个、重号 {dup} 个") +
            (f'，另有 {len(nums) - len(ns)} 个文件没有集数（片花、主题曲之类，按位置放）' if len(ns) < len(nums) else ''))


def build_episodes(cfg, sources):
    bt = cfg['book'].get('title')
    eps = []
    how = naming(cfg, sources)['how']
    seq, lead, name_first = how == 'seq', how == 'lead', how == 'name'
    for s in sources:
        name = os.path.basename(s.get('orig', s['path']))
        if len(s['chapters']) > 1:
            for ch in s['chapters']:
                num, title = parse_episode(ch['title'], bt)
                eps.append(dict(src=s['key'], start=ch['start'], end=ch['end'], num=num, title=title, raw=ch['title'], file=name))
        elif lead:
            m = LEAD_RE.match(name)
            num = int(m.group(1))
            raw = s['tags'].get('title') or name[m.end():]
            n3, t3 = parse_episode(raw, bt)
            if n3 != num:
                t3 = clean_title(re.sub(r'[《「]?' + re.escape(bt) + r'[》」]?', ' ', os.path.splitext(raw)[0]
                                        if raw.lower().endswith(AUDIO_EXT) else raw, count=1) if bt else raw)
            eps.append(dict(src=s['key'], start=0.0, end=None, num=num, title=t3, raw=name, file=name))
        elif seq:
            m = SEQ_RE.match(name)
            num, title = parse_episode(name[m.end():] if m else name, bt)
            eps.append(dict(src=s['key'], start=0.0, end=None, num=num, title=title, raw=name, file=name,
                            seq=int(m.group(1)) if m else 10 ** 9))
        else:
            num, title = parse_episode(s['tags'].get('title') or name, bt)
            n2, t2 = parse_episode(name, bt)
            if num is None:
                # 内嵌标题没写集数：集数按文件名；标题用内嵌的（文件名里常夹着书名、演播、来源站名）
                num, title = n2, (title if s['tags'].get('title') else '') or t2
            elif name_first and n2 is not None:
                num, title = n2, clean_title(s['tags']['title']) or t2       # 集数按文件名，标题仍用内嵌的（干净）
            eps.append(dict(src=s['key'], start=0.0, end=None, num=num, title=title, raw=name, file=name))
    # 排序：按文件名自然序 + 章节顺序；集数缺失的按前一集 +1 补位
    nat = lambda t: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', t)]
    known = [e for e in eps if e['num'] is not None]
    if seq:
        # 按流水号排；没有集数的（片花、主题曲等）留在原位置，集数沿用前一集（第一集之前的记为 0）
        eps.sort(key=lambda e: (e['seq'], nat(e['file'])))
        prev = 0
        for e in eps:
            if e['num'] is None:
                e['num'], e['num_guessed'] = prev, True
            prev = e['num']
    elif len(known) >= 0.8 * len(eps):
        # 文件名里没有集数的单独文件（片花、完结感言等）：序/片花类放最前（集数 0），其余放最后
        loose = [e for e in eps if e['num'] is None and e['end'] is None]
        rest = [e for e in eps if not (e['num'] is None and e['end'] is None)]
        rest.sort(key=lambda e: (nat(e['file']), e['start']))
        if all(e['num'] is not None for e in rest):
            rest.sort(key=lambda e: (e['num'], nat(e['file']), e['start']))
        else:
            for i, e in enumerate(rest):
                if e['num'] is None:
                    e['num'] = rest[i - 1]['num'] + 1 if i else 1
                    e['num_guessed'] = True
        loose.sort(key=lambda e: nat(e['file']))
        front = [e for e in loose if FRONT_RE.search(e['raw'])]
        back = [e for e in loose if not FRONT_RE.search(e['raw'])]
        top = max((e['num'] for e in rest), default=0)
        for e in front:
            e['num'], e['num_guessed'] = 0, True
        for i, e in enumerate(back):
            e['num'], e['num_guessed'] = top + i + 1, True
        eps = front + rest + back
    else:
        eps.sort(key=lambda e: (nat(e['file']), e['start']))
        for i, e in enumerate(eps):
            e['num'] = i + 1
    # 每个文件名里都一样的“标题”（多是演播者名、书名后缀）不是本集标题：章节名只留集数
    titles = [e['title'] for e in eps if e['title']]
    common = max(set(titles), key=titles.count) if titles else ''
    if len(eps) >= 5 and common and titles.count(common) >= 0.8 * len(eps):
        for e in eps:
            if e['title'] == common:
                e['title'] = ''
        cfg.setdefault('_shared_title', common)
    width = max(3, len(str(max(e['num'] for e in eps))))
    for i, e in enumerate(eps):
        e['idx'] = i
        e['numstr'] = str(e['num']).zfill(width)
        e['untouched'] = any(k in e['raw'] for k in cfg['keep_untouched'])
    return eps


MARGIN = 3   # 章节标记可能有几百毫秒误差：窗口向相邻集各多取 3 秒


def _decode(a):
    """整文件解码一次：记录总时长/包数，并保存该源内每集的首尾窗口 PCM（带边距）。"""
    path, key, eps, hw, tw, outdir = a
    c = av.open(path)
    st = c.streams.audio[0]
    rs = av.AudioResampler(format='s16', layout='mono', rate=SR)
    cdur = (c.duration or 0) / 1e6
    multi = len(eps) > 1
    want, meta = [], {}
    for e in eps:
        s0 = int(e['start'] * SR)
        s1 = int((e['end'] if e['end'] else cdur) * SR)
        pre = min(MARGIN * SR, s0) if multi else 0
        post = MARGIN * SR if multi else 0
        want.append((e['idx'], 'head', s0 - pre, min(s1, s0 + hw * SR)))
        want.append((e['idx'], 'tail', max(s0, s1 - tw * SR), s1 + post))
        meta[e['idx']] = [pre / SR, post / SR]
    whole = cdur < 2 * 3600
    if not whole:
        bufs = {(i, t): np.zeros(b_ - a_, np.int16) for i, t, a_, b_ in want}
        want.sort(key=lambda w: w[2])
    chunks, pos, npk, wi, nbad = [], 0, 0, 0, 0
    for p in c.demux(st):
        if p.dts is None:
            continue
        npk += 1
        try:
            xs = [o.to_ndarray().reshape(-1) for fr in p.decode() for o in rs.resample(fr)]
        except av.FFmpegError:     # 损坏的包：补同样长度的静音，后面的时间不错位；之后由 damage_scan 定位
            nbad += 1
            xs = [np.zeros(int(round(float(p.duration * p.time_base) * SR)) if p.duration else 0, np.int16)]
        for x in xs:
            if whole:
                chunks.append(x)
            else:
                a0, a1 = pos, pos + len(x)
                while wi < len(want) and want[wi][3] <= a0:
                    wi += 1
                k = wi
                while k < len(want) and want[k][2] < a1:
                    i, t, b0, b1 = want[k]
                    lo, hi = max(a0, b0), min(a1, b1)
                    if hi > lo:
                        bufs[(i, t)][lo - b0:hi - b0] = x[lo - a0:hi - a0]
                    k += 1
            pos += len(x)
    c.close()
    total = pos / SR
    res = {}
    if whole:
        x = np.concatenate(chunks) if chunks else np.zeros(0, np.int16)
        for e in eps:
            s0 = int(e['start'] * SR)
            s1 = min(int(e['end'] * SR) if e['end'] else len(x), len(x))
            pre, post = int(meta[e['idx']][0] * SR), int(meta[e['idx']][1] * SR)
            post = min(post, len(x) - s1)
            np.save(os.path.join(outdir, f"{e['idx']:05d}_head.npy"), x[s0 - pre:min(s1, s0 + hw * SR)])
            np.save(os.path.join(outdir, f"{e['idx']:05d}_tail.npy"), x[max(s0, s1 - tw * SR):s1 + post])
            res[e['idx']] = (s1 / SR, pre / SR, post / SR)
    else:
        for (i, t, b0, b1) in want:
            buf = bufs[(i, t)]
            if t == 'tail' and b1 > pos:          # 超出文件结尾的部分去掉
                buf = buf[:max(0, len(buf) - (b1 - pos))]
                meta[i][1] = max(0.0, meta[i][1] - (b1 - pos) / SR)
            np.save(os.path.join(outdir, f'{i:05d}_{t}.npy'), buf)
        for e in eps:
            res[e['idx']] = (min(e['end'], total), meta[e['idx']][0], meta[e['idx']][1])
    return key, total, npk, res, nbad


def run_scan(cfg):
    unreadable = []
    sources = list_sources(cfg, unreadable)
    if not cfg['book'].get('title'):
        albums = [s['tags'].get('album') for s in sources if s['tags'].get('album')]
        cfg['book']['title'] = max(set(albums), key=albums.count) if albums else os.path.basename(cfg['input'])
    # 不转码：逐个修剪的成品保持原格式；合并成 m4b 时编码不一致才在合并那一步转
    sources, note = [dict(s, orig=s['path']) for s in sources], '不转码，成品保持原格式'
    print('   ' + naming(cfg, sources)['desc'], flush=True)
    eps = build_episodes(cfg, sources)
    shared = cfg.pop('_shared_title', '')
    if shared:
        print(f'   每集文件名里都有“{shared}”，不当作标题' + ('' if cfg['book'].get('narrator') else '，当作演播'))
        if not cfg['book'].get('narrator') and len(shared) <= 12:
            cfg['book']['narrator'] = shared
    windir = os.path.join(cfg['work'], 'win')
    os.makedirs(windir, exist_ok=True)
    by = defaultdict(list)
    for e in eps:
        by[e['src']].append(e)
    jobs = [(s['path'], s['key'], by[s['key']], cfg['head_window'], cfg['tail_window'], windir) for s in sources if by[s['key']]]
    with pool(min(16, len(jobs))) as ex:
        out = list(ex.map(_decode, jobs))
    smap = {s['key']: s for s in sources}
    suspects = []
    for key, total, npk, ends, nbad in out:
        smap[key].update(dur=total, npk=npk, spp=total / max(npk, 1))
        for e in by[key]:
            e['end'], e['head_pre'], e['tail_post'] = ends[e['idx']]
        s = smap[key]
        # 原文件直接用：解码时就有坏包；转过码：转码后比原来短了，说明原文件有解不出来的部分
        if nbad or ('orig_dur' in s and s['orig_dur'] - total > 0.5):
            suspects.append(s)
    mark_damage(cfg, suspects, by)
    forget_changed(cfg, sources, by)
    nums = [e['num'] for e in eps if not e.get('num_guessed')] or [e['num'] for e in eps]
    miss = sorted(set(range(min(nums), max(nums) + 1)) - set(nums))
    dup = sorted({n for n in nums if nums.count(n) > 1})
    for s in sources:
        s['nch'] = len(s.pop('chapters', None) or [])
    jdump(dict(v=SCAN_V, book=cfg['book'], sources=sources, episodes=eps, note=note, missing=miss, duplicate=dup,
               unreadable=unreadable), wpath(cfg, 'scan.json'))
    tot = sum(e['end'] - e['start'] for e in eps) / 3600
    print(f"书名：{cfg['book']['title']}  源文件 {len(sources)} 个  共 {len(eps)} 集  {tot:.1f} 小时" +
          (f"  （另有 {len(unreadable)} 个读不了，已跳过，写进“需要核对.txt”）" if unreadable else ''))
    print(f'编码：{note}')
    print(f"集数范围 {min(nums)}~{max(nums)}  缺号 {miss[:20] or '无'}  重号 {dup[:20] or '无'}")
    dmg = [e for e in eps if e.get('damage')]
    if dmg:
        worst = max(dmg, key=lambda e: e['damage']['lost'])
        print(f"原始文件有损坏：{len(dmg)} 集有解不出来的部分（多为下载不完整，数据全是 0），共缺 {mmss(sum(e['damage']['lost'] for e in dmg))}；"
              f"最多的是第 {worst['numstr']} 集，缺 {mmss(worst['damage']['lost'])}。明细见 work 目录 damage.txt")
    return eps


def mmss(t):
    t = int(round(t))
    return f'{t // 60}分{t % 60:02d}秒' if t >= 60 else f'{t}秒'


def mark_damage(cfg, suspects, by):
    """定位疑似损坏的源文件里坏在哪，记到对应的集上（e['damage']），并写 damage.txt。结果按文件签名缓存。"""
    path = wpath(cfg, 'damage.json')
    cache = jload_cache(path)
    todo = [s['orig'] for s in suspects
            if cache.get(os.path.basename(s['orig']), {}).get('sig') != s['sig'] or cache[os.path.basename(s['orig'])].get('decoded') != 2]
    if todo:
        with pool(min(16, len(todo))) as ex:
            for p, lost, spans in ex.map(damage_scan, todo):
                cache[os.path.basename(p)] = dict(sig=file_sig(p), lost=lost, spans=spans, decoded=2)
        jdump(cache, path)
    lines = []
    for s in suspects:
        d = cache.get(os.path.basename(s['orig']))
        if not d or d['lost'] < 0.5:
            continue
        for e in by[s['key']]:
            # 文件里最后一集不按 end 截：end 是实际解出来的长度，后半截没下载下来时缺的正好在它后面
            t0, t1 = e['start'], 1e9 if e is by[s['key']][-1] else e['end'] or 1e9
            sp = [[max(a, t0) - t0, min(b, t1) - t0] for a, b in d['spans'] if b > t0 and a < t1]
            if sp:
                lost = d['lost'] * sum(b - a for a, b in sp) / max(1e-6, sum(b - a for a, b in d['spans']))
                e['damage'] = dict(lost=round(lost, 1), spans=[[round(a, 1), round(b, 1)] for a, b in sp])
                lines.append(f"第 {e['numstr']} 集 {e['title']}  缺 {mmss(lost)}  位置 " +
                             '、'.join(f'{mmss(a)}~{mmss(b)}' for a, b in sp) + f"  文件 {os.path.basename(s['orig'])}")
    with open(wpath(cfg, 'damage.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))


def forget_changed(cfg, sources, by):
    """同名源文件被换过（重新下载）时，丢掉这些集的识别/精修缓存，下一步会重新算。"""
    old_p = wpath(cfg, 'scan.json')
    if not os.path.exists(old_p):
        return
    old = {os.path.basename(s.get('orig', s['path'])): s.get('sig') for s in jload(old_p)['sources']}
    idxs = {str(e['idx']) for s in sources for e in by[s['key']]
            if old.get(os.path.basename(s['orig'])) not in (None, s['sig'])}
    if not idxs:
        return
    p = wpath(cfg, 'refine_cache.json')
    if os.path.exists(p):
        c = jload_cache(p)
        jdump({k: v for k, v in c.items() if k.startswith('_') or k not in idxs}, p)
    from .asr import asr_forget
    asr_forget(cfg, lambda k: re.sub(r'^(h12_|h|t|r|s)', '', k).split(':')[0] in idxs)
    print(f'有 {len(idxs)} 集的源文件换过，已清掉这些集的旧识别结果')


_decoding = threading.Lock()


def decode_range(path, spp, t0, t1):
    """按包序号精确解码源文件的 [t0,t1) 秒，返回 16k 单声道 float32。
    一次只解一个：逐包数过去是纯 Python 的活，几十个线程同时解会互相抢全局锁，慢上百倍；排队反而每个只要零点几秒。"""
    with _decoding:
        return _decode_range(path, spp, t0, t1)


def _decode_range(path, spp, t0, t1):
    n0, n1 = max(0, int(t0 / spp) - 4), int(t1 / spp)
    c = av.open(path); st = c.streams.audio[0]
    rs = av.AudioResampler(format='s16', layout='mono', rate=SR)
    out, n = [], 0
    for p in c.demux(st):
        if p.dts is None:
            continue
        if n >= n0:
            try:
                out += [o.to_ndarray().reshape(-1) for fr in p.decode() for o in rs.resample(fr)]
            except av.FFmpegError:     # 损坏的包补静音
                out.append(np.zeros(int(round(spp * SR)), np.int16))
        n += 1
        if n >= n1:
            break
    c.close()
    x = np.concatenate(out).astype(np.float32) / 32768 if out else np.zeros(0, np.float32)
    skip = int((t0 - n0 * spp) * SR)
    return x[skip:]


def _win_files(cfg, e):
    return [os.path.join(cfg['work'], 'win', f"{e['idx']:05d}_{t}.npy") for t in ('head', 'tail')]


def ensure_windows(cfg, eps=None):
    """每集首尾的窗口（work/书名/win，一本书十几 GB）做完成品后会清掉；要重新分析、精修时按 scan.json 重新解出来。
    只解缺的那些源文件，不重新转码。"""
    scan = jload(wpath(cfg, 'scan.json'))
    want = {e['idx'] for e in eps} if eps is not None else None
    miss = [e for e in scan['episodes'] if (want is None or e['idx'] in want)
            and not all(os.path.exists(f) for f in _win_files(cfg, e))]
    if not miss:
        return 0
    windir = os.path.join(cfg['work'], 'win')
    os.makedirs(windir, exist_ok=True)
    keys = {e['src'] for e in miss}
    by = defaultdict(list)
    for e in scan['episodes']:
        if e['src'] in keys:
            by[e['src']].append(e)
    jobs = [(s['path'], s['key'], by[s['key']], cfg['head_window'], cfg['tail_window'], windir)
            for s in scan['sources'] if s['key'] in keys]
    print(f'  首尾窗口已清理过，重新解出 {len(miss)} 集（{len(jobs)} 个源文件）…', flush=True)
    with pool(min(16, len(jobs))) as ex:
        list(ex.map(_decode, jobs))
    return len(miss)


def prune_windows(cfg):
    """成品做完后删掉首尾窗口，返回释放的字节数。需要时 ensure_windows 会重新生成。"""
    import shutil
    windir = os.path.join(cfg['work'], 'win')
    if not os.path.isdir(windir):
        return 0
    n = sum(os.path.getsize(os.path.join(windir, f)) for f in os.listdir(windir))
    shutil.rmtree(windir, ignore_errors=True)
    return n
