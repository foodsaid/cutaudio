"""第 4 步：按剪切方案无损拷贝音频包，合并分卷，写入章节/标签/封面；可选导出逐集文件。"""
import os, re, glob, math, json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import av
from .common import jdump, jload, kept_len, kept_segs, load_scan, md5, run_ff, safe_name, wpath, jload_cache



def esc(s):
    return re.sub(r'([=;#\\\n])', r'\\\1', str(s))


def _img_codec(f):
    try:
        with av.open(f) as c:
            return c.streams.video[0].codec_context.name
    except Exception:
        return None


def usable_cover(cfg, f):
    """m4b 只能装 JPEG/PNG 封面。扩展名常常不可信（.png 其实是 WebP），按实际编码判断，
    其他格式转成 JPEG；转不了就不带封面，不让导出失败。"""
    if not f:
        return None
    if _img_codec(f) in ('mjpeg', 'png'):
        return f
    out = wpath(cfg, 'cover_conv.jpg')
    if not (os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(f)):
        run_ff(['-v', 'error', '-y', '-i', f, '-frames:v', '1', '-q:v', '2', out])
    if os.path.exists(out) and os.path.getsize(out) > 0 and _img_codec(out) == 'mjpeg':
        print(f'   封面实际是 {_img_codec(f) or "无法识别的格式"}，m4b 装不下，已转成 JPEG')
        return out
    print('   封面格式无法使用，导出时不带封面')
    return None


def find_cover(cfg, sources):
    for pat in ('cover.*', 'folder.*', 'front.*', '*.jpg', '*.jpeg', '*.png', '*.webp'):
        for f in sorted(glob.glob(os.path.join(glob.escape(cfg['input']), pat))):
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                return usable_cover(cfg, f)
    for s in sources:
        if s.get('cover'):
            out = wpath(cfg, 'cover.jpg')
            if not os.path.exists(out):
                run_ff(['-v', 'error', '-y', '-i', s.get('orig', s['path']), '-an', '-map', '0:v:0', '-c', 'copy',
                        '-frames:v', '1', out])
            if os.path.exists(out) and os.path.getsize(out) > 0:
                return usable_cover(cfg, out)
    return None


def split_parts(durs, n):
    """按时长把各集均衡分成 n 卷（在集的边界切）。返回每集所属卷号。"""
    total = sum(durs)
    cum, out = 0.0, []
    for d in durs:
        mid = cum + d / 2
        out.append(min(n - 1, int(mid / total * n)))
        cum += d
    return out


def frame_units(container, stream):
    """该源每个音频包的时长（以样本数计）。"""
    c = Counter()
    for k, p in enumerate(container.demux(stream)):
        if p.dts is not None and p.duration:
            c[int(round(p.duration * p.time_base * stream.codec_context.sample_rate))] += 1
        if k > 40:
            break
    container.seek(0)
    return c.most_common(1)[0][0]


def episode_label(cfg, e):
    """章节名。文件名里本来没有集数的（片花、完结感言等）只用标题，不编“第000集”。"""
    if e.get('num_guessed') and e['title']:
        return e['title']
    return cfg['chapter_title'].format(num=e['numstr'], title=e['title']).strip()


def old_exports(cfg):
    """上次导出留下的成品：本书的 m4b（不论分几卷）、逐集文件夹里的 m4a、outputs.json 里记过的文件。"""
    out = glob.escape(cfg['output'])
    found = set(glob.glob(os.path.join(out, '*.m4b')))
    found |= set(glob.glob(os.path.join(out, '逐集', '*.m4a')))
    p = wpath(cfg, 'outputs.json')
    if os.path.exists(p):
        found |= {o['file'] for o in jload(p) if os.path.exists(o['file'])}
    return found


def part_sig(cfg, book, cover, idxs, eps, plan, srcs, n, k):
    """一卷的内容指纹：卷里有哪些集、各集从哪剪到哪、章节名、书目信息、封面等。指纹不变就不必重写这一卷。"""
    def fsig(f):
        return f'{f}:{os.path.getsize(f)}:{int(os.path.getmtime(f))}' if f and os.path.exists(f) else ''
    rows = []
    for i in idxs:
        e = eps[i]; p = plan[e['idx']]; s = srcs[e['src']]
        row = [e['idx'], fsig(s['path']), e['start'], e['end'], p['head_cut'], p['tail_cut'],
               episode_label(cfg, e), e['numstr'], e['title']]
        if p.get('cuts'):
            row.append(p['cuts'])          # 只在有中间剪切时才加，免得没改的卷指纹变了
        rows.append(row)
    key = dict(v=1, n=n, k=k, book=book, cover=fsig(cover), eps=cfg['export_episodes'],
               fmt=[cfg['chapter_title'], cfg['episode_filename']], rows=rows)
    return md5(json.dumps(key, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def order_episodes(cfg, eps):
    """按配置去掉 exclude 里的集、对调 swap 里的两集（都按文件编号）。章节名仍用文件编号，cut / review 照样对得上。"""
    ex = {int(x) for x in cfg.get('exclude') or []}
    out = [e for e in eps if int(e['num']) not in ex]
    for pair in cfg.get('swap') or []:
        a, b = (int(x) for x in pair)
        ia = [i for i, e in enumerate(out) if int(e['num']) == a]
        ib = [i for i, e in enumerate(out) if int(e['num']) == b]
        if len(ia) == 1 and len(ib) == 1:
            out[ia[0]], out[ib[0]] = out[ib[0]], out[ia[0]]
    return out


def run_output(cfg, parts=None, force=False):
    """按成品方式导出：默认逐个修剪；合并方式（--merge / --parts / 配置 output_mode: merge）才合成 m4b。"""
    from .common import merge_mode
    if parts is not None:
        cfg['_merge'] = True
    if merge_mode(cfg):
        return run_merge(cfg, parts, force)
    from .trim import run_trim
    return run_trim(cfg, force)


def _codec_key(p):
    return (p['codec'], p['profile'], p['sr'], p['channels'], p['extradata'])


def _count_packets(path):
    """音频包个数：m4a 文件头里就记着（不用把整个文件读一遍）；读不到才数。"""
    with av.open(path) as c:
        n = c.streams.audio[0].frames
        return n if n else sum(1 for p in c.demux(audio=0) if p.dts is not None)


def merge_sources(cfg, outs):
    """拼 m4b 用的源：逐个修剪好的成品。一个 m4b 里只能是同一种编码，编码一致就直接用；
    不一致时只在这里转码（多数是 AAC-LC 就只转少数派，否则全部转成 AAC-LC），转好的放 work/书名/merge_src/ 下次复用。"""
    from .scan import _transcode, pool, probe
    import numpy as np
    with ThreadPoolExecutor(8) as ex:
        info = list(ex.map(probe, [o['file'] for o in outs]))
    groups = Counter()
    for p in info:
        groups[_codec_key(p)] += p['dur']
    if len(groups) > 1:
        major = max(groups, key=groups.get)
        mbr = int(np.median([p['bitrate'] for p in info if _codec_key(p) == major]))
        if major[0] == 'aac' and major[1] == 'LC':
            todo = [i for i, p in enumerate(info) if _codec_key(p) != major]
            br = mbr if cfg['target_bitrate'] == 'auto' else int(cfg['target_bitrate'])
        else:
            todo = list(range(len(info)))
            # HE-AAC 同样码率下比 AAC-LC 清楚得多：转成 LC 一律用 96k（比 64k 清楚，35 小时一卷约 1.5 GB）；
            # 想要别的码率在配置里写 target_bitrate
            he = str(major[1]).startswith('HE')
            br = (min(96 if he else 128, max(96 if he else 64, mbr)) if cfg['target_bitrate'] == 'auto'
                  else int(cfg['target_bitrate']))
        names = list(dict.fromkeys(f'{k[1] or k[0]} {k[2]}Hz' for k in groups))
        print(f"   编码不一致（{'、'.join(names)}）：合并前把 {len(todo)} 个文件转成 AAC-LC {br}k"
              '（只用于合并，逐个修剪的成品不动）', flush=True)
        os.makedirs(wpath(cfg, 'merge_src'), exist_ok=True)
        # 文件名带码率和参数：改了码率不会误用上次转好的
        tag = f"{br}k_{major[2]}_{major[3]}"
        jobs = [(outs[i]['file'], wpath(cfg, 'merge_src', f"{k:05d}_{tag}.m4a"), br, major[2], major[3]) for k, i in enumerate(todo)]
        want = {j[1] for j in jobs}
        for f in os.listdir(wpath(cfg, 'merge_src')):          # 上次换了码率/参数转的，删掉
            if wpath(cfg, 'merge_src', f) not in want:
                os.remove(wpath(cfg, 'merge_src', f))
        with pool(os.cpu_count() or 16) as ex:          # 转码只吃 CPU：有几个核就同时转几个
            done = list(ex.map(_transcode, jobs))
        for (k, i), f in zip(enumerate(todo), done):
            info[i] = probe(f)
    with ThreadPoolExecutor(8) as ex:
        npk = list(ex.map(_count_packets, [p['path'] for p in info]))
    return info, npk


def run_merge(cfg, parts=None, force=False):
    """合并成 m4b：先逐个修剪（和默认成品的剪口完全一样），再把剪好的文件按顺序拼成分卷，写章节、标签、封面。"""
    from .trim import run_trim, src_path
    outs = run_trim(cfg)
    scan = load_scan(cfg)
    n_eps = Counter(e['src'] for e in scan['episodes'])
    single = {src_path(s) for s in scan['sources'] if n_eps[s['key']] == 1}
    bad = [o for o in outs if o.get('err') and not (o.get('whole') and o['src'] in single)]
    if bad:
        # 合并成一个 m4b 时少了文件就是缺集：停下来，不拼一个不完整的成品。
        # 放了没剪的原文件的照样拼；一个文件里有几集的不行（章节位置是按剪好的算的）
        raise RuntimeError(f'{len(bad)} 个文件剪切失败，没法合并：' + '；'.join(f"{os.path.basename(o['file'])}（{o['err']}）" for o in bad[:3]))
    plan = {p['idx']: p for p in jload(wpath(cfg, 'plan.json'))}
    by_src = {}
    for e in scan['episodes']:
        by_src.setdefault(e['src'], []).append(e)
    src_of = {src_path(s): s for s in scan['sources']}
    outs = [o for o in outs if o['src'] in src_of]
    info, npk = merge_sources(cfg, outs)
    ex = {int(x) for x in cfg.get('exclude') or []}
    sources, at = [], {}
    for o, p, n in zip(outs, info, npk):
        s = src_of[o['src']]
        sources.append(dict(p, key=s['key'], orig=p['path'], spp=p['dur'] / max(n, 1), npk=n, sig=p['sig']))
        # 一个文件里有几集的：按集在原文件里的先后，算出每集在剪好的文件里从哪到哪
        keep = sorted((e for e in by_src.get(s['key'], []) if int(e['num']) not in ex), key=lambda e: e['start'])
        pos = 0.0
        for k, e in enumerate(keep):
            end = p['dur'] if k == len(keep) - 1 else min(p['dur'], pos + kept_len(plan[e['idx']]))
            at[e['idx']] = (round(pos, 3), round(end, 3))
            pos = end
    eps, plan2 = [], {}
    for e in scan['episodes']:                 # 顺序和扫描时认出的集数顺序一样
        if e['idx'] in at:
            a, b = at[e['idx']]
            eps.append(dict(e, start=a, end=b))
            plan2[e['idx']] = dict(plan[e['idx']], head_cut=0.0, tail_cut=round(b - a, 3), cuts=[])
    return run_export(cfg, parts, force, scan=dict(scan, sources=sources, episodes=eps), plan=plan2)


def merge_dir(cfg):
    return os.path.join(cfg['output'], '合并')


def run_export(cfg, parts=None, force=False, scan=None, plan=None):
    """按剪切方案从源文件拷贝音频包，拼成分卷。scan/plan 不给就用扫描和剪切方案的原始结果；
    合并方式（run_merge）给的是逐个修剪好的成品，每个文件整段保留。"""
    cfg = dict(cfg, output=merge_dir(cfg))      # 合并的成品单独放一个文件夹，和逐个修剪的成品分开
    scan = scan or load_scan(cfg)
    plan = plan or {p['idx']: p for p in jload(wpath(cfg, 'plan.json'))}
    eps, srcs = order_episodes(cfg, scan['episodes']), {s['key']: s for s in scan['sources']}
    if cfg.get('exclude') or cfg.get('swap'):
        print('   按配置' + '，'.join(x for x in (
            f"去掉第 {'、'.join(map(str, cfg.get('exclude') or []))} 集" if cfg.get('exclude') else '',
            '对调 ' + '、'.join(f'第 {a}/{b} 集' for a, b in cfg.get('swap') or []) if cfg.get('swap') else '') if x))
    book = scan['book']
    title = book.get('title') or cfg['name']
    fname = safe_name(title) or safe_name(cfg['name']) or 'book'   # 书名来自配置、metadata.json 或音频标签，可能带 / 或 ..
    os.makedirs(cfg['output'], exist_ok=True)
    kept = [kept_len(plan[e['idx']]) for e in eps]
    total_h = sum(kept) / 3600
    before = old_exports(cfg)
    n = parts or cfg['parts']
    n = max(1, min(20, math.ceil(total_h / cfg['hours_per_part']))) if n == 'auto' else max(1, min(20, int(n)))
    prev_p = wpath(cfg, 'outputs.json')
    prev = jload_cache(prev_p, [])
    prev_idx = [o.get('idxs') for o in prev]
    if not force and prev and all(prev_idx) and len(prev) == n and \
            sorted(i for x in prev_idx for i in x) == list(range(len(eps))):
        # 卷数没变、集也没增减：沿用上次的分卷，改几集的切点不会让后面各卷整体挪动
        part_of = [0] * len(eps)
        for k, x in enumerate(prev_idx):
            for i in x:
                part_of[i] = k
    else:
        part_of = split_parts(kept, n)
    prev_by_file = {o['file']: o for o in prev}
    cover = find_cover(cfg, scan['sources'])
    artist = ' / '.join(x for x in (book.get('author'), book.get('narrator')) if x)
    native = [s for s in scan['sources'] if s['path'] == s.get('orig', s['path'])]
    tpl_src = (native or scan['sources'])[0]
    tpl_c = av.open(tpl_src['path']); tpl_s = tpl_c.streams.audio[0]
    sr = tpl_s.codec_context.sample_rate
    tb = Fraction(1, sr)
    epdir = os.path.join(cfg['output'], '逐集') if cfg['export_episodes'] else None
    if epdir:
        os.makedirs(epdir, exist_ok=True)
    ep_files, outputs, new_eps = [], [], []
    for k in range(n):
        idxs = [i for i in range(len(eps)) if part_of[i] == k]
        if not idxs:
            continue
        name = f'{fname}.m4b' if n == 1 else f'{fname}.第{k + 1:02d}卷.m4b'
        dst = os.path.join(cfg['output'], name)
        sig = part_sig(cfg, book, cover, idxs, eps, plan, srcs, n, k)
        old = prev_by_file.get(dst)
        if not force and old and old.get('sig') == sig and os.path.exists(dst) and \
                all(os.path.exists(f) for f in old.get('ep_files', [])):
            outputs.append(old)
            ep_files += old.get('ep_files', [])
            print(f'  {name}  {old["chapters"]} 集  未变，跳过', flush=True)
            continue
        part_eps = []
        tmp = wpath(cfg, f'part{k + 1:02d}.tmp.m4a')
        out = av.open(tmp, 'w', format='ipod'); oa = out.add_stream_from_template(tpl_s)
        pos, chapters = 0, []          # pos：已写入的样本数
        j = 0
        while j < len(idxs):
            e0 = eps[idxs[j]]; s = srcs[e0['src']]
            grp = []
            while j < len(idxs) and eps[idxs[j]]['src'] == e0['src']:
                grp.append(eps[idxs[j]]); j += 1
            spp = s['spp']
            # 每集保留的各段（通常一段；人工从中间剪过的有多段），换成包序号；章节从第一段开始
            rng = []
            for e in grp:
                segs = [(int(round((e['start'] + a) / spp)), int(round((e['start'] + b) / spp)))
                        for a, b in kept_segs(plan[e['idx']])]
                segs = [x for x in segs if x[1] > x[0]] or [(segs[0][0], segs[0][0] + 1)] if segs else []
                rng += [(a, b, e, k == 0, k == len(segs) - 1) for k, (a, b) in enumerate(segs)]
            c = av.open(s['path']); st = c.streams.audio[0]
            fu = frame_units(c, st)
            ri, pk, ew, epos = 0, 0, None, 0
            for p in c.demux(st):
                if p.dts is None:
                    continue
                while ri < len(rng) and pk >= rng[ri][1]:
                    if ew and rng[ri][4]: ew.close(); ew = None
                    ri += 1
                if ri >= len(rng):
                    break
                a, b, e, first, _ = rng[ri]
                if pk >= a:
                    if pk == a and first:
                        chapters.append((pos / sr, e))
                        if epdir:
                            fn = safe_name(cfg['episode_filename'].format(num=e['numstr'], title=e['title']).strip()) + '.m4a'
                            ew = av.open(os.path.join(epdir, fn), 'w', format='ipod')
                            es = ew.add_stream_from_template(tpl_s); epos = 0
                            ew.metadata.update(title=f"{e['numstr']} {e['title']}".strip(), album=title, artist=artist,
                                               album_artist=artist, track=f"{e['num']}/{len(eps)}", genre='Audiobook',
                                               date=str(book.get('year') or ''))
                            part_eps.append(os.path.join(epdir, fn))
                    if ew:
                        q = av.Packet(bytes(p)); q.stream = es; q.time_base = tb
                        q.pts = q.dts = epos; q.duration = fu; ew.mux(q); epos += fu
                    p.stream = oa; p.time_base = tb; p.pts = p.dts = pos; p.duration = fu
                    out.mux(p); pos += fu
                pk += 1
            if ew: ew.close()
            c.close()
        out.close()
        end = pos / sr
        meta = [';FFMETADATA1', f'title={esc(title if n == 1 else f"{title} 第{k + 1}卷")}', f'album={esc(title)}',
                f'artist={esc(artist)}', f'album_artist={esc(artist)}', 'genre=Audiobook',
                f'track={k + 1}/{n}', f'disc={k + 1}/{n}']
        if book.get('year'): meta.append(f"date={book['year']}")
        if book.get('author'): meta.append(f"composer={esc(book['author'])}")
        for ci, (t, e) in enumerate(chapters):
            t1 = chapters[ci + 1][0] if ci + 1 < len(chapters) else end
            ct = episode_label(cfg, e)
            meta += ['[CHAPTER]', 'TIMEBASE=1/1000', f'START={int(t * 1000)}', f'END={int(t1 * 1000)}', f'title={esc(ct)}']
        mp = wpath(cfg, f'part{k + 1:02d}.meta.txt')
        open(mp, 'w', encoding='utf-8').write('\n'.join(meta) + '\n')
        cmd = ['-v', 'error', '-y', '-i', tmp, '-i', mp]
        if cover:
            cmd += ['-i', cover, '-map', '0:a', '-map', '2:v', '-disposition:v:0', 'attached_pic']
        else:
            cmd += ['-map', '0:a']
        cmd += ['-map_metadata', '1', '-map_chapters', '1', '-c', 'copy', '-movflags', '+faststart', '-f', 'ipod', dst]
        run_ff(cmd, check=True)
        os.remove(tmp)
        outputs.append(dict(file=dst, chapters=len(chapters), hours=end / 3600, idxs=idxs, sig=sig, ep_files=part_eps))
        new_eps += part_eps
        print(f'  {name}  {len(chapters)} 集  {end / 3600:.1f} 小时  {os.path.getsize(dst) / 1e6:.0f} MB', flush=True)
    tpl_c.close()
    ep_files += new_eps
    if epdir and cover:           # 逐集文件补封面
        def add_cover(f):
            t = f + '.tmp.m4a'
            r = run_ff(['-v', 'error', '-y', '-i', f, '-i', cover, '-map', '0:a', '-map', '1:v', '-c', 'copy',
                                '-disposition:v:0', 'attached_pic', '-map_metadata', '0', '-f', 'ipod', t])
            if r.returncode == 0: os.replace(t, f)
            elif os.path.exists(t): os.remove(t)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(add_cover, new_eps))
    if epdir:
        print(f'  逐集文件 {len(ep_files)} 个 -> {epdir}')
    orig_h = sum(e['end'] - e['start'] for e in eps) / 3600
    print(f'共 {n} 卷，{total_h:.1f} 小时' + (f'（原 {orig_h:.1f} 小时，去掉 {(orig_h - total_h) * 60:.0f} 分钟）' if orig_h - total_h > 0.01 else '')
          + f'，输出目录：{cfg["output"]}')
    # 新成品都写好以后，再删掉上次导出、这次没有再生成的文件（换了分卷数、改了标题、关掉逐集导出等）
    keep = {o['file'] for o in outputs} | set(ep_files)
    stale = sorted(f for f in before if f not in keep and f.startswith(cfg['output'] + os.sep))   # 只动合并文件夹里的
    for f in stale:
        os.remove(f)
    if stale:
        print(f'  已删除上次导出、这次不再需要的旧文件 {len(stale)} 个')
    if not epdir and os.path.isdir(os.path.join(cfg['output'], '逐集')) and not os.listdir(os.path.join(cfg['output'], '逐集')):
        os.rmdir(os.path.join(cfg['output'], '逐集'))
    jdump(outputs, wpath(cfg, 'outputs.json'))
