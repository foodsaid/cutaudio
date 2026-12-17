"""逐个修剪（默认的成品方式）：成品和原始文件一一对应，文件名、格式、标签、封面都不变（后缀和里面的格式
不符的改正后缀），只剪掉每个文件的开头、结尾（和人工指定的中间段）。直接按剪切点拷贝音频数据，不转码：音质不变，HE-AAC 还是 HE-AAC。"""
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor

from .common import inside, jdump, jload, kept_segs, load_scan, md5, run_ff, wpath, jload_cache

OUT_NAME = 'trim_outputs.json'
FMT = {'.m4a': 'ipod', '.m4b': 'ipod', '.mp4': 'ipod', '.mp3': 'mp3', '.aac': 'adts', '.flac': 'flac',
       '.opus': 'ogg', '.ogg': 'ogg', '.wav': 'wav', '.wma': 'asf'}
# 文件实际的封装格式（探测出来的格式名里含这些词）-> 输出用的封装
REAL = {'mp4': 'ipod', 'mp3': 'mp3', 'aac': 'adts', 'flac': 'flac', 'ogg': 'ogg', 'wav': 'wav', 'asf': 'asf'}
# 封装 -> 该用的后缀
EXT = {'ipod': '.m4a', 'mp3': '.mp3', 'adts': '.aac', 'flac': '.flac', 'ogg': '.ogg', 'wav': '.wav', 'asf': '.wma'}
FULL = 0.05           # 保留段和整个文件相差不到这么多秒：原样复制


def src_path(s):
    return s.get('orig', s['path'])


def right_ext(src):
    """成品用什么后缀：和里面的格式一致就不变；不一致（.mp3 里装着 MP4/AAC）改成对的。
    有的播放器只看后缀，拿 MP3 的办法去解 AAC，个别集时长认错、放出来是杂音或放不了。
    原来的文件夹里已经有改完同名的另一个文件时不改，免得两个成品抢一个名字。"""
    stem, ext = os.path.splitext(src)
    want = FMT.get(ext.lower())
    try:
        with open(src, 'rb') as f:
            head = f.read(12)
    except OSError:
        return ext
    if head[4:8] == b'ftyp':
        real = 'ipod'
    elif want in ('mp3', 'adts') and head[:3] != b'ID3' and head[:1] != b'\xff' or want == 'ipod':
        real = out_format(src)                    # 开头看不出来的才打开探测
    else:
        real = want
    if not real or not want or real == want or os.path.exists(stem + EXT[real]):
        return ext
    return EXT[real]


def out_path(cfg, s):
    """成品路径：和原始文件同名（后缀不对的改正，见 right_ext），原来在子文件夹里的也放进同名子文件夹。"""
    rel = os.path.relpath(src_path(s), cfg['input'])
    if rel.startswith('..') or os.path.isabs(rel):
        rel = os.path.basename(src_path(s))
    dst = os.path.join(cfg['output'], os.path.splitext(rel)[0] + right_ext(src_path(s)))
    if not inside(dst, cfg['output']) or inside(dst, cfg['input']):
        raise SystemExit(f'成品路径不对：{dst}（必须在成品目录里、不能在原书目录里）')
    return dst


def file_segments(cfg, s, eps, plan):
    """一个原始文件要保留的各段（文件内秒数）。一个文件装了好几集的，按集顺序依次保留各集的正文。"""
    ex = {int(x) for x in cfg.get('exclude') or []}
    segs = []
    for e in eps:
        if int(e['num']) in ex:
            continue
        segs += [(e['start'] + a, e['start'] + b) for a, b in kept_segs(plan[e['idx']]) if b - a > 0.05]
    return segs


def _sig(s, segs):
    key = dict(v=2, src=s.get('sig'), segs=[(round(a, 3), round(b, 3)) for a, b in segs])
    return md5(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


def out_format(src):
    """剪切后用什么封装：看文件里面实际是什么格式，不看后缀——网上的书常有后缀写成 .mp3、里面却是 MP4/AAC 的，
    按后缀封装会写不出来。里面的格式不变，后缀由 right_ext 改正。探测不出来才按后缀。"""
    import av
    try:
        with av.open(src) as c:
            names = c.format.name.split(',')
    except Exception:
        names = []
    return next((REAL[n] for n in names if n in REAL), None) or FMT.get(os.path.splitext(src)[1].lower())


def _duration(path):
    import av
    try:
        c = av.open(path)
        d = float(c.duration / 1e6) if c.duration else 0.0
        c.close()
        return d
    except Exception:
        return None


def real_jpeg(src, dst):
    """把 src 里的封面取出来、按实际内容转成 JPEG，放在 dst 旁边。转不了返回 None。"""
    raw, jpg = dst + '.cover.raw', dst + '.cover.jpg'
    run_ff(['-v', 'error', '-y', '-i', src, '-map', '0:v:0', '-c', 'copy', '-f', 'image2pipe', raw], capture_output=True)
    if os.path.exists(raw):
        run_ff(['-v', 'error', '-y', '-i', raw, '-frames:v', '1', '-q:v', '2', jpg], capture_output=True)
        os.remove(raw)
    if os.path.exists(jpg) and os.path.getsize(jpg) > 0:
        return jpg
    if os.path.exists(jpg):
        os.remove(jpg)
    return None


def copy_whole(src, dst):
    """剪不了的文件原样放进成品：多几秒片头，好过少一集。返回放成了没有。"""
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst + '.tmp')
        os.replace(dst + '.tmp', dst)
        return True
    except OSError:
        return False


def cut_file(src, dst, segs, cover, full_dur):
    """把 src 里 segs 这几段拷贝成 dst（不转码）。返回成品时长（秒）。"""
    if os.path.realpath(src) == os.path.realpath(dst):
        raise RuntimeError(f'成品和原始文件是同一个文件，不剪：{src}')
    if re.search(r'[\x00-\x1f]', src):
        # 剪切清单是一行一条，路径里有换行等控制字符就能往清单里塞别的指令
        raise RuntimeError(f'文件名里有换行等控制字符，不剪：{os.path.basename(src)!r}；请改个文件名')
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    ext = os.path.splitext(dst)[1].lower()
    tmp = dst + '.tmp' + ext
    if len(segs) == 1 and segs[0][0] <= FULL and segs[0][1] >= full_dur - FULL:
        shutil.copy2(src, tmp)
    else:
        lst = dst + '.list.txt'
        q = src.replace('\\', '/').replace("'", "'\\''")       # Windows 路径的反斜杠在清单里会被当成转义符
        with open(lst, 'w', encoding='utf-8') as f:
            for a, b in segs:
                f.write(f"file '{q}'\ninpoint {a:.3f}\noutpoint {b:.3f}\n")
        fmt = out_format(src)

        def write(pic):
            """pic：封面来源的参数，None 不带封面。"""
            cmd = ['-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-i', src]
            if pic:
                cmd += ['-i', pic]
            cmd += ['-map', '0:a']
            if pic is not None:
                cmd += ['-map', '2:v:0' if pic else '1:v:0', '-disposition:v:0', 'attached_pic']
            cmd += ['-map_metadata', '1', '-map_chapters', '-1', '-c', 'copy']
            if fmt:
                cmd += ['-f', fmt]
            if fmt in ('ipod', 'mp4', 'mov'):
                # 剪掉开头后时间轴从 0 开始：不归零的话文件里记着“从第 10 秒开始播”，有的播放器会先空等 10 秒
                cmd += ['-bsf:a', 'setts=ts=TS-STARTPTS', '-movflags', '+faststart']
            return run_ff(cmd + [tmp], capture_output=True)
        r = write('' if cover else None)
        if r.returncode and cover:
            # 封面写不进去（标着 JPEG、里面却是 WebP 之类）：转成真正的 JPEG 再写，还不行就不带封面，不能因为封面丢了这一集
            jpg = real_jpeg(src, dst)
            if jpg:
                r = write(jpg)
                os.remove(jpg)
            if r.returncode:
                r = write(None)
        os.remove(lst)
        if r.returncode:
            if os.path.exists(tmp):
                os.remove(tmp)
            err = r.stderr.decode('utf-8', 'replace').strip().splitlines()[-2:]
            raise RuntimeError(f'剪切失败：{os.path.basename(src)}：' + ' '.join(err))
    os.replace(tmp, dst)
    return _duration(dst)


def run_trim(cfg, force=False):
    """逐个修剪导出。返回 [{file, src, want, got, sig}]，也写进 work/书名/trim_outputs.json。"""
    scan = load_scan(cfg)
    plan = {p['idx']: p for p in jload(wpath(cfg, 'plan.json'))}
    by = {}
    for e in scan['episodes']:
        by.setdefault(e['src'], []).append(e)
    pp = wpath(cfg, OUT_NAME)
    prev = {o['file']: o for o in jload_cache(pp, [])}
    jobs, outs = [], []
    for s in scan['sources']:
        eps = by.get(s['key']) or []
        segs = file_segments(cfg, s, eps, plan)
        if not segs:
            continue                              # 整个文件都不要（exclude）
        dst = out_path(cfg, s)
        sig = _sig(s, segs)
        want = sum(b - a for a, b in segs)
        old = prev.get(dst)
        was = os.path.splitext(dst)[0] + os.path.splitext(src_path(s))[1]
        if not force and not old and was != dst and (prev.get(was) or {}).get('sig') == sig and os.path.exists(was):
            os.replace(was, dst)                  # 以前版本留下的成品，只是后缀不对：改名就行，不用重剪
            old = prev[dst] = dict(prev.pop(was), file=dst)
        if not force and old and old.get('sig') == sig and os.path.exists(dst):
            outs.append(old)
            continue
        jobs.append((s, dst, segs, sig, want))
    os.makedirs(cfg['output'], exist_ok=True)
    skipped = len(outs)

    def one(j):
        s, dst, segs, sig, want = j
        full = max(e['end'] for e in by[s['key']]) if by.get(s['key']) else s.get('dur') or 0.0
        try:
            got = cut_file(src_path(s), dst, segs, s.get('cover'), full)
        except Exception as ex:          # 一个文件剪不了不能让整本书停下：先放原文件，记下来写进“需要核对.txt”，下次重试
            return dict(file=dst, src=src_path(s), want=round(want, 3), got=None, sig=None, whole=copy_whole(src_path(s), dst), err=f'{type(ex).__name__}: {ex}'[:300])
        return dict(file=dst, src=src_path(s), want=round(want, 3), got=None if got is None else round(got, 3), sig=sig)
    done, finished = 0, False
    try:
        with ThreadPoolExecutor(8) as ex:
            for o in ex.map(one, jobs):
                outs.append(o)
                done += 1
                if done % 200 == 0:
                    print(f'  已剪 {done}/{len(jobs)} 个文件', flush=True)
        finished = True
    finally:
        if not finished:
            # 中途被打断：已剪好的记下来，没剪到的沿用上次的记录（签名对不上，下次会重剪），不必全部重来
            have = {o['file'] for o in outs}
            outs += [o for f, o in prev.items() if f not in have]
            jdump(outs, pp)
    # 上次导出过、这次不再要的成品（exclude 了）删掉；只删本程序写过、在成品目录里的文件
    keep = {o['file'] for o in outs}
    stale = [f for f in prev if f not in keep and os.path.exists(f) and inside(f, cfg['output']) and not inside(f, cfg['input'])]
    for f in stale:
        os.remove(f)
    jdump(outs, pp)
    failed = [o for o in outs if o.get('err')]
    for o in failed[:5]:
        print(f"  ! 剪切失败：{os.path.basename(o['file'])}：{o['err']}", flush=True)
    if failed:
        lost = sum(not o.get('whole') for o in failed)
        print(f'  ! 共 {len(failed)} 个文件剪切失败，' + (f'{len(failed) - lost} 个先放了没剪的原文件，' if lost < len(failed) else '') +
              (f'{lost} 个没有成品，' if lost else '') + '再运行一次会重试', flush=True)
    kept_h = sum(o['want'] for o in outs) / 3600
    fixed = [o for o in outs if os.path.splitext(o['file'])[1] != os.path.splitext(o['src'])[1]]
    if fixed:
        a, b = os.path.splitext(fixed[0]['src'])[1], os.path.splitext(fixed[0]['file'])[1]
        print(f'  {len(fixed)} 个原始文件的后缀和里面的格式不符（写的是 {a}，实际是 {b}），成品已改成对的后缀，声音不变', flush=True)
    good = sum(not o.get('err') or bool(o.get('whole')) for o in outs)
    print(f"  成品 {good} 个文件（新剪 {len(jobs)}{f'，其中失败 {len(failed)}' if failed else ''}，未变跳过 {skipped}），共 {kept_h:.1f} 小时，"
          f"文件名和原来一样{'（后缀除外）' if fixed else ''}，输出目录：{cfg['output']}" + (f'；删除不再需要的旧成品 {len(stale)} 个' if stale else ''))
    return outs


def names_ok(cfg, outs):
    """已有的成品名字还对不对（以前的版本不改后缀）。不对就要再导出一次。"""
    return all(os.path.splitext(o['file'])[1] == right_ext(o['src']) for o in outs)


def mismatched(outs, tol=1.5):
    """成品时长和应有时长对不上的（剪切时出了问题）。"""
    return [o for o in outs if o.get('got') is None or abs(o['got'] - o['want']) > tol]
