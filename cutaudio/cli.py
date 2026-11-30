"""用法（cutaudio 可以简写成 ca，例如 ca auto 示例书）：
  cutaudio auto   books/书的文件夹 [--yes]
                   一条命令走到底（默认“逐个修剪”）：成品和原始文件一一对应、文件名不变、不转码，
                   只剪掉每个文件的开头、结尾；中途不打断，有问题的文件都写进 output/书名/需要核对.txt
                   （中断后再运行同一条命令会接着做）
  cutaudio auto   books/书的文件夹 --merge [--parts N] [--episodes] [--allow-damaged]
                   另一种成品：合并成 m4b 分卷（带章节），放在 output/书名/合并/；
                   这种方式遇到集数不连续、原始文件不完整等会停下来问（--yes 全按默认）
  cutaudio auto   书A 书B ... | 全部   多本排队，一本接一本做、不提问；停下的书记下原因接着做下一本，
                   最后写“排队结果.txt”（全部 = books/ 下所有文件夹，已做完的几秒就跳过）
  cutaudio new    books/书的文件夹 [--parts N] [--episodes] [--force]   登记新书，生成 configs/书名.yaml
  cutaudio run    configs/书名.yaml [--parts N]   一次跑完 scan analyze refine export
  cutaudio scan | analyze | refine | verify  configs/书名.yaml       分步执行
  cutaudio export configs/书名.yaml [--merge] [--parts N] [--force]   只重新导出：只重写内容有变化的文件/卷
                   （--merge / --parts 导出成 m4b 分卷；--force 全部重写）
  cutaudio ui     书名 [--port=8765] [--no-browser]   在本机开核对网页：列出要核对的地方，试听成品和原文件剪口前后，
                   听准了点一下就剪（等于 ca cut，只重写这一个文件）。只有本机能打开
  cutaudio listen 书名 [集数,集数...]   把剪口拼成一个“试听串烧.m4a”，滴一声就是剪口，几十集几分钟听完
  cutaudio review 书名 [集数,集数...]   生成核对清单（切点附近带时间的转写）
  cutaudio cut    书名 [集数 时间段 ...]   剪掉听到的不对的地方（旧名 fix 也能用），只重写改到的文件
                   集数是文件名里的序号；时间是成品里这个文件（合并方式下是这一章）的播放时间。例：cutaudio cut 示例书 190 15:08- 373 12:17-12:54 5 -0:03
                   （写的是要剪掉的段：15:08- 剪到集尾；-0:03 从集首剪；中间一段就从中间剪掉；
                    写要留下的段就加“保留”：保留0:04- 剪掉开头 4 秒；0.04 和 0:04 一样；
                    恢复开头 / 恢复结尾 / 撤销 也可以写）
  cutaudio keep   书名 [集数 时间段 ...]   和 cut 一样，但写的是要留下的段（掐头去尾）。
                   例：cutaudio keep 示例书 993 0:42-21:41（只留这一段）；993 0:42-（只剪开头）

  cutaudio models   联网时运行一次：下载语音识别模型 large-v3 和快模型 large-v3-turbo（约 4.6 GB），之后可完全离线
  cutaudio clean  书名 | 全部   删掉已做完的书的分析窗口（work/书名/win，一本十几 GB）；以后要重新精修时自动重新生成

  --merge     这次合并成 m4b（也可以在书的配置里写 output_mode: merge，以后都合并）
  --parts N   合并时分几卷：1~20（1 = 整本一个文件）或 auto；写了 --parts 就是合并方式
在任何目录都能运行：路径找不到时会到数据目录（$CUTAUDIO_DATA，默认 ~/cutaudio-data）里找，
只写书名开头也行，例如 cutaudio auto 示例书
每集默认从“第N集（+标题）”开口处开始，前面的片头、主播插话剪掉；想连报幕也剪掉、直接从正文开始，
在书的配置里写一行 announcement: cut（改了以后再运行 auto，不用重新语音识别）
（在代码仓库里不安装也能用：uv run ca …）"""
import sys, time
from .common import load_config, resolve_target


def parse_parts(v):
    if v == 'auto':
        return v
    if v.isdigit() and 1 <= int(v) <= 20:
        return int(v)
    raise SystemExit(f'--parts 只能是 1~20 或 auto，收到的是 {v!r}')


def main():
    # Windows 中文终端默认 GBK，打印“✓”“━”“Ⅰ”会直接报错：按 UTF-8 输出，实在显示不了的字换成问号
    for st in (sys.stdout, sys.stderr):
        if (getattr(st, 'encoding', '') or '').lower().replace('-', '') != 'utf8' and hasattr(st, 'reconfigure'):
            st.reconfigure(encoding='utf-8', errors='replace')
    args = sys.argv[1:]
    if not args or args[0] in ('-h', '--help'):
        print(__doc__); sys.exit(0 if args else 1)
    if args[0] in ('--version', '-V', 'version'):
        from importlib.metadata import PackageNotFoundError, version
        for dist in ('cutaudiobook', 'cutaudio'):      # PyPI 上的包名是 cutaudiobook
            try:
                print(f"cutaudio v{version(dist)}")
                return
            except PackageNotFoundError:
                continue
        print('cutaudio（未安装版本，在代码仓库里运行）')
        return
    parts, flags, pos = None, set(), []
    i = 0
    while i < len(args):
        a = args[i]
        if a == '--parts' and i + 1 < len(args):
            parts = parse_parts(args[i + 1]); i += 2; continue
        if a.startswith('--parts='):
            parts = parse_parts(a.split('=', 1)[1]); i += 1; continue
        if a.startswith('--'):
            flags.add(a); i += 1; continue
        pos.append(a); i += 1
    if pos[:1] == ['models']:
        from faster_whisper.utils import download_model
        for m in ('large-v3', 'large-v3-turbo'):
            print(f'{m} -> {download_model(m)}')
        return
    if len(pos) < 2:
        print(__doc__); sys.exit(1)
    cmd = pos[0]
    if cmd == 'auto':
        from .auto import queue_targets, run_auto, run_queue
        kw = dict(parts=parts, episodes='--episodes' in flags, allow_damaged='--allow-damaged' in flags, merge='--merge' in flags)
        targets = queue_targets(pos[1:])
        if len(targets) > 1:
            run_queue(targets, **kw)
        else:
            run_auto(targets[0], yes='--yes' in flags, **kw)
        return
    if cmd == 'new':
        from .new import run_new
        run_new(resolve_target(pos[1], 'dir'), parts=parts or 'auto', episodes='--episodes' in flags, force='--force' in flags)
        return
    if cmd == 'clean':
        import glob, os
        from .common import data_root
        from .scan import prune_windows
        names = pos[1:]
        if names == ['全部']:
            names = [os.path.splitext(os.path.basename(f))[0] for f in sorted(glob.glob(os.path.join(data_root(), 'configs', '*.yaml')))]
        total = 0
        for n in names:
            c = load_config(resolve_target(n, 'config'))
            freed = prune_windows(c)
            total += freed
            print(f"  {c['name']}：{'释放 %.1f GB' % (freed / 1e9) if freed else '没有可清理的'}")
        print(f'共释放 {total / 1e9:.1f} GB')
        return
    cfg = load_config(resolve_target(pos[1], 'config'))
    if '--merge' in flags:
        cfg['_merge'] = True
    if cmd == 'ui':
        from .ui import serve
        port = int(next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--port=')), 8765))
        serve(cfg, port, open_browser='--no-browser' not in flags)
        return
    if cmd in ('cut', 'fix', 'keep'):    # fix 是旧名字，照样能用；keep 写的是要留下的段
        from .review import keep_tokens, run_fix
        t = time.time()
        run_fix(cfg, keep_tokens(pos[2:]) if cmd == 'keep' else pos[2:], parts, force='--force' in flags)
        print(f'[{cmd} 用时 {time.time() - t:.0f} 秒]')
        return
    steps = {'run': ['scan', 'analyze', 'refine', 'export']}.get(cmd, [cmd])
    for s in steps:
        t = time.time()
        print(f'\n===== {s} =====', flush=True)
        if s == 'scan':
            from .scan import run_scan; run_scan(cfg)
        elif s == 'analyze':
            from .analyze import run_analyze; run_analyze(cfg)
        elif s == 'refine':
            from .refine import run_refine; run_refine(cfg)
        elif s == 'export':
            from .export import run_output; run_output(cfg, parts, force='--force' in flags)
        elif s == 'listen':
            from .review import run_listen; run_listen(cfg, pos[2] if len(pos) > 2 else None)
        elif s == 'review':
            from .review import run_review; run_review(cfg, pos[2] if len(pos) > 2 else None)
        elif s == 'verify':
            from .common import merge_mode
            if merge_mode(cfg):
                from .verify import run_verify; run_verify(cfg)
            else:
                from .trim import OUT_NAME, mismatched
                from .common import jload, wpath
                bad = mismatched(jload(wpath(cfg, OUT_NAME)))
                print(f'成品时长对不上的文件：{len(bad)} 个' + ''.join(f"\n  {o['file']}" for o in bad))
        else:
            print(__doc__); sys.exit(1)
        print(f'[{s} 用时 {time.time() - t:.0f} 秒]', flush=True)


if __name__ == '__main__':
    main()
