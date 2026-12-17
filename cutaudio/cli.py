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
  cutaudio look   books/书的文件夹   先看看要不要剪：抽 60 集做一遍，几分钟告诉你要不要剪、大约剪多少、剪的是什么话。
                   不写成品；看完再决定跑不跑 auto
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
import argparse
import difflib
import sys
import time

from .common import BookBusy, book_lock, book_log, load_config, resolve_target, version


def parse_parts(v):
    if v == 'auto':
        return v
    if v.isdigit() and 1 <= int(v) <= 20:
        return int(v)
    raise argparse.ArgumentTypeError(f'--parts 只能是 1~20 或 auto，收到的是 {v!r}')


def parse_port(v):
    if v.isdigit() and 0 < int(v) < 65536:
        return int(v)
    raise argparse.ArgumentTypeError(f'--port 要写 1~65535 的数字，收到的是 {v!r}')


_ZH = [('unrecognized arguments', '不认识的参数'), ('the following arguments are required', '缺少参数'),
       ('expected one argument', '后面要跟一个值'), ('invalid choice', '没有这个命令'), ('argument ', '参数 ')]


class Parser(argparse.ArgumentParser):
    """出错时用中文说明，写错的开关提示最接近的正确写法（例如 --marge → --merge），并且直接退出，不按默认值跑下去。"""
    def error(self, message):
        for a, b in _ZH:
            message = message.replace(a, b)
        known = [o for a in self._actions for o in a.option_strings if o.startswith('--')]
        bad = [w for w in message.replace(':', ' ').split() if w.startswith('--')]
        hint = ''.join(f'\n  {b} 是不是要写 {m[0]}？' for b in bad if b not in known
                       for m in [difflib.get_close_matches(b, known, 1, 0.6)] if m)
        self.exit(2, f'{self.prog}：{message}{hint}\n（看用法：cutaudio --help）\n')


# 每个命令认哪些开关。写了不认识的开关就报错退出（以前会被悄悄忽略，按默认方式跑完）
COMMANDS = {
    'auto':    dict(pos=[('targets', '+', '书的文件夹/书名，可以写几本，或“全部”')],
                    flags=['yes', 'merge', 'parts', 'episodes', 'allow-damaged']),
    'look':    dict(pos=[('target', None, '书的文件夹/书名')], flags=[]),
    'new':     dict(pos=[('target', None, '书的文件夹')], flags=['parts', 'episodes', 'force']),
    'run':     dict(pos=[('target', None, '书名或配置文件')], flags=['parts', 'merge', 'force']),
    'scan':    dict(pos=[('target', None, '书名或配置文件')], flags=['merge']),
    'analyze': dict(pos=[('target', None, '书名或配置文件')], flags=['merge']),
    'refine':  dict(pos=[('target', None, '书名或配置文件')], flags=['merge']),
    'verify':  dict(pos=[('target', None, '书名或配置文件')], flags=['merge']),
    'export':  dict(pos=[('target', None, '书名或配置文件')], flags=['merge', 'parts', 'force']),
    'ui':      dict(pos=[('target', None, '书名')], flags=['port', 'no-browser']),
    'listen':  dict(pos=[('target', None, '书名'), ('nums', '?', '集数,集数…')], flags=['merge']),
    'review':  dict(pos=[('target', None, '书名'), ('nums', '?', '集数,集数…')], flags=['merge']),
    'cut':     dict(pos=[('target', None, '书名'), ('tokens', '*', '集数 时间段 …')], flags=['parts', 'force', 'merge']),
    'fix':     dict(pos=[('target', None, '书名'), ('tokens', '*', '集数 时间段 …')], flags=['parts', 'force', 'merge']),
    'keep':    dict(pos=[('target', None, '书名'), ('tokens', '*', '集数 时间段 …')], flags=['parts', 'force', 'merge']),
    'models':  dict(pos=[], flags=[]),
    'clean':   dict(pos=[('targets', '+', '书名，或“全部”')], flags=[]),
}
FLAGS = {
    'yes':           dict(action='store_true', help='不提问，全部按默认答案走'),
    'merge':         dict(action='store_true', help='这次合并成 m4b'),
    'parts':         dict(type=parse_parts, metavar='N', help='合并时分几卷：1~20 或 auto（写了就是合并方式）'),
    'episodes':      dict(action='store_true', help='合并时另外导出逐集文件'),
    'allow-damaged': dict(action='store_true', help='原始文件不完整也继续合并'),
    'force':         dict(action='store_true', help='全部重写 / 覆盖已有配置'),
    'port':          dict(type=parse_port, default=8765, help='核对网页的端口（默认 8765）'),
    'no-browser':    dict(action='store_true', help='不自动打开浏览器'),
}
VALUED = {'--parts', '--port'}


def build_parser():
    p = Parser(prog='cutaudio', add_help=False)
    sub = p.add_subparsers(dest='cmd', parser_class=Parser)
    for name, spec in COMMANDS.items():
        sp = sub.add_parser(name, help='', description=f'cutaudio {name}（完整用法：cutaudio --help）')
        for pname, nargs, h in spec['pos']:
            sp.add_argument(pname, nargs=nargs, help=h)
        for f in spec['flags']:
            sp.add_argument('--' + f, **FLAGS[f])
    return p


def split_args(args):
    """时间段可能以“-”开头（cut 示例书 5 -0:03），argparse 会当成开关：开关（--xxx）挑出来放前面，其余一律当普通参数。"""
    opts, pos, i = [], [], 0
    while i < len(args):
        a = args[i]
        if a == '--':                     # 用户自己写了 --：后面的都是普通参数
            pos += args[i + 1:]
            break
        if a.startswith('--') or a in ('-h',):
            opts.append(a)
            if a in VALUED and i + 1 < len(args):
                opts.append(args[i + 1])
                i += 1
        else:
            pos.append(a)
        i += 1
    return opts, pos


def parse(argv):
    if not argv:
        return None
    cmd, rest = argv[0], argv[1:]
    opts, pos = split_args(rest)
    p = build_parser()
    ns, extra = p.parse_known_args([cmd] + opts + (['--'] + pos if pos else []))
    if extra:
        sub = p._subparsers._group_actions[0].choices[cmd]
        sub.error('unrecognized arguments: ' + ' '.join(extra))
    return ns


def main():
    # Windows 中文终端默认 GBK，打印“✓”“━”“Ⅰ”会直接报错：按 UTF-8 输出，实在显示不了的字换成问号
    for st in (sys.stdout, sys.stderr):
        if (getattr(st, 'encoding', '') or '').lower().replace('-', '') != 'utf8' and hasattr(st, 'reconfigure'):
            st.reconfigure(encoding='utf-8', errors='replace')
    args = sys.argv[1:]
    if not args or args[0] in ('-h', '--help', 'help'):
        print(__doc__)
        sys.exit(0 if args else 1)
    if args[0] in ('--version', '-V', 'version'):
        v = version()
        print(f'cutaudio v{v}' if v != '未安装版本' else 'cutaudio（未安装版本，在代码仓库里运行）')
        return
    if args[0] not in COMMANDS:
        near = difflib.get_close_matches(args[0], list(COMMANDS), 1, 0.5)
        print(f'没有这个命令：{args[0]}' + (f'，是不是要写 {near[0]}？' if near else '') + '\n（看用法：cutaudio --help）', file=sys.stderr)
        sys.exit(2)
    a = parse(args)
    try:
        dispatch(a)
    except BookBusy as ex:
        raise SystemExit(f'■ {ex}')


def dispatch(a):
    cmd = a.cmd
    parts = getattr(a, 'parts', None)
    force = getattr(a, 'force', False)
    if cmd == 'models':
        from .asr import download_models
        download_models()
        return
    if cmd == 'auto':
        from .auto import queue_targets, run_auto, run_queue
        kw = dict(parts=parts, episodes=a.episodes, allow_damaged=a.allow_damaged, merge=a.merge)
        targets = queue_targets(a.targets)
        if len(targets) > 1:
            run_queue(targets, **kw)
        else:
            run_auto(targets[0], yes=a.yes, **kw)
        return
    if cmd == 'look':
        from .auto import open_book
        from .look import run_look
        cfg = load_config(open_book(resolve_target(a.target)))
        t = time.time()
        with book_lock(cfg, 'ca look'), book_log(cfg, 'ca look'):
            run_look(cfg)
            print(f'[look 用时 {time.time() - t:.0f} 秒]', flush=True)
        return
    if cmd == 'new':
        from .new import run_new
        run_new(resolve_target(a.target, 'dir'), parts=parts or 'auto', episodes=a.episodes, force=force)
        return
    if cmd == 'clean':
        import glob, os
        from .common import data_root
        from .scan import prune_windows
        names = a.targets
        if names == ['全部']:
            names = [os.path.splitext(os.path.basename(f))[0] for f in sorted(glob.glob(os.path.join(data_root(), 'configs', '*.yaml')))]
        total = 0
        for n in names:
            c = load_config(resolve_target(n, 'config'))
            with book_lock(c, 'ca clean'):
                freed = prune_windows(c)
            total += freed
            print(f"  {c['name']}：{'释放 %.1f GB' % (freed / 1e9) if freed else '没有可清理的'}")
        print(f'共释放 {total / 1e9:.1f} GB')
        return
    cfg = load_config(resolve_target(a.target, 'config'))
    if getattr(a, 'merge', False):
        cfg['_merge'] = True
    if cmd == 'ui':
        from .ui import serve
        with book_log(cfg, 'ca ui'):
            serve(cfg, a.port, open_browser=not a.no_browser)      # 每次剪的时候才锁这本书，网页开着不挡别的命令
        return
    if cmd in ('listen', 'review'):
        from .review import run_listen, run_review
        t = time.time()
        (run_listen if cmd == 'listen' else run_review)(cfg, a.nums)
        print(f'[{cmd} 用时 {time.time() - t:.0f} 秒]', flush=True)
        return
    with book_lock(cfg, f'ca {cmd}'), book_log(cfg, f"ca {cmd} {' '.join(sys.argv[2:])}"):
        if cmd in ('cut', 'fix', 'keep'):    # fix 是旧名字，照样能用；keep 写的是要留下的段
            from .review import keep_tokens, run_fix
            t = time.time()
            run_fix(cfg, keep_tokens(a.tokens) if cmd == 'keep' else a.tokens, parts, force=force)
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
                from .export import run_output; run_output(cfg, parts, force=force)
            elif s == 'verify':
                from .common import merge_mode
                if merge_mode(cfg):
                    from .verify import run_verify; run_verify(cfg)
                else:
                    from .trim import OUT_NAME, mismatched
                    from .common import jload, wpath
                    bad = mismatched(jload(wpath(cfg, OUT_NAME)))
                    print(f'成品时长对不上的文件：{len(bad)} 个' + ''.join(f"\n  {o['file']}" for o in bad))
            print(f'[{s} 用时 {time.time() - t:.0f} 秒]', flush=True)


if __name__ == '__main__':
    main()
