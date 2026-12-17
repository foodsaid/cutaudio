"""一条命令走到底：cutaudio auto books/书的文件夹 [--parts N] [--episodes] [--yes]

登记 → 环境检查 → 扫描 → 找片头片尾 → 精修切点 → （需要时）人工核对 → 导出 → 校验 → 处理报告。
默认设置能处理的就一路自动做完；只在真正需要人拿主意时停下来问（缺集、大模型没启动、
需人工核对的集太多……），每个问题都有默认答案，直接回车即可。
中途退出或出错后，再运行同一条命令会从上次的进度继续，已完成的步骤不会重做。
--yes：不提问，全部按默认答案走（适合挂着过夜）；遇到必须由人决定的情况就停下并说明原因。
"""
import os, sys, time, shutil, traceback
from .common import AUDIO_EXT, data_root, jdump, jload, kept_len, llm_is_local, load_config, merge_mode, resolve_target, wpath, jload_cache

FLAG_OK = ('保留原样', '已人工确认')


class Stop(Exception):
    """按用户选择（或 --yes 时遇到必须由人决定的情况）停下。"""


class Asker:
    def __init__(self, yes):
        self.auto = yes or not sys.stdin.isatty()

    def __call__(self, question, options, default, auto_default=None):
        """options: {键: 说明}。返回选中的键。--yes / 非交互时用 auto_default（没有就用 default）。"""
        print(f'\n?? {question}')
        for k, v in options.items():
            print(f"   [{k}] {v}{'  ← 默认' if k == default else ''}")
        if self.auto:
            pick = auto_default or default
            print(f'   （自动模式，选 [{pick}]）')
            return pick
        while True:
            try:
                a = input('   请选择（直接回车用默认）：').strip().lower()
            except EOFError:
                a = ''
            if not a:
                return default
            if a in options:
                return a
            print(f"   只能输入 {' / '.join(options)}")


def banner(i, n, text):
    print(f"\n{'━' * 60}\n[{i}/{n}] {text}\n{'━' * 60}", flush=True)


def newer(a, b):
    return os.path.exists(a) and os.path.exists(b) and os.path.getmtime(a) >= os.path.getmtime(b)


# ---------- 环境检查 ----------

def check_ollama(cfg):
    """本机大模型（Ollama 或 OpenAI 兼容接口）能不能用。返回 (是否可用, 说明)。"""
    from .llm import backend_name, list_models
    api = backend_name(cfg)
    where = '本机' if llm_is_local(cfg['llm']['url']) else '远程'
    try:
        names = list_models(cfg)
    except Exception:
        return False, f"连不上{where} {api}（{cfg['llm']['url']}）"
    want = cfg['llm']['model']
    if want not in names and f'{want}:latest' not in names:
        return False, f"{api} 里没有模型 {want}（已有：{'、'.join(sorted(n for n in names if n)) or '无'}）"
    if where == '远程':
        return True, f"{api} 就绪，模型 {want}；注意：地址 {cfg['llm']['url']} 不是本机，转写文字会发到那台机器上，不再是全程离线"
    return True, f'本机 {api} 就绪，模型 {want}'


def check_asr(cfg):
    from .asr import use_qwen
    if use_qwen(cfg):
        from . import qwen
        m = cfg['asr']['qwen_model']
        try:
            qwen.model_dir(m), qwen.model_dir(qwen.ALIGNER)
            return True, f'单模型 {m.split("/")[-1]}（已在本机），不用大模型'
        except Exception:
            return False, f'本机没有语音识别模型 {m}，首次运行要联网下载约 6 GB'
    try:
        from .asr import model_path
        model_path(cfg['asr']['model'])
        from .refine import screen_model
        fast = screen_model(cfg)
        return True, f"语音识别模型 {cfg['asr']['model']} 已在本机" + (
            f'，先用快模型 {fast} 过一遍' if fast else
            '（联网时运行一次 cutaudio models 下载快模型 large-v3-turbo，精修能快约 3 倍）'
            if cfg['asr'].get('screen_model', 'auto') == 'auto' and cfg['asr']['device'] != 'cpu' else '')
    except Exception:
        return False, f"本机没有语音识别模型 {cfg['asr']['model']}，首次运行要联网下载约 3 GB"


def check_gpu(cfg):
    if cfg['asr']['device'] == 'cpu':
        return True, '按配置用 CPU 做语音识别'
    try:
        from .refine import preload_gpu_libs
        preload_gpu_libs()
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return True, '显卡可用'
    except Exception:
        pass
    return False, '没有可用的显卡，语音识别会改用 CPU（慢很多，2000 集可能要一整天）'


def book_bytes(path):
    return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.lower().endswith(AUDIO_EXT))


def preflight(cfg, ask):
    rows = []
    ok, msg = check_gpu(cfg); rows.append((ok, msg))
    if not ok and ask('显卡不可用，继续吗？', {'c': '继续（用 CPU，很慢）', 'q': '退出，先检查显卡'}, 'c') == 'q':
        raise Stop('显卡不可用')
    ok, msg = check_asr(cfg); rows.append((ok, msg))
    if not ok and ask('语音识别模型不在本机，现在联网下载吗？', {'c': '下载（约 3 GB，只需一次）', 'q': '退出'}, 'c', 'q') == 'q':
        raise Stop('缺少语音识别模型；联网运行一次即可自动下载')
    if cfg['llm']['enabled']:
        while True:
            ok, msg = check_ollama(cfg)
            if ok:
                rows.append((ok, msg)); break
            pick = ask(f'{msg}。规则定不了的主播插话要靠它判断。',
                       {'r': '我已启动 Ollama / 拉好模型，重新检查', 'n': '这次不用大模型，只用规则（需核对的集会多一些）', 'q': '退出'},
                       'r', 'q')
            if pick == 'q':
                raise Stop(msg)
            if pick == 'n':
                cfg['llm']['enabled'] = False
                rows.append((False, msg + '，本次不用大模型')); break
    free = shutil.disk_usage(cfg['work']).free
    need = 2.5 * book_bytes(cfg['input'])
    rows.append((free > need, f'磁盘剩余 {free / 1e9:.0f} GB（预计需要 {need / 1e9:.0f} GB）'))
    if free < need and ask('磁盘空间可能不够，继续吗？', {'c': '继续', 'q': '退出，先腾出空间'}, 'q') == 'q':
        raise Stop('磁盘空间不足')
    for ok, msg in rows:
        print(f"   {'✓' if ok else '!'} {msg}")
    check_source_files(cfg)


def check_source_files(cfg):
    """原始文件不完整就尽早停下：写损坏清单供人工复核，不再往后跑（转码、识别都很费时间）。"""
    from .scan import check_sources
    n = sum(1 for f in os.listdir(cfg['input']) if f.lower().endswith(AUDIO_EXT))
    print(f'   … 检查 {n} 个原始文件是否完整', flush=True)
    damaged = check_sources(cfg)
    if not damaged:
        print(f'   ✓ 原始文件完整（{n} 个）')
        return
    stop_for_damage(cfg, damaged)


def stop_for_damage(cfg, damaged):
    from .scan import mmss, write_damage_list
    path = write_damage_list(cfg, damaged)
    total = sum(x[1] for x in damaged)
    print(f'   ! 原始文件不完整：{len(damaged)} 个文件，共缺 {mmss(total)}（数据全是 0，多为下载不完整）')
    for name, lost, spans in sorted(damaged, key=lambda x: -x[1])[:8]:
        print(f'       缺 {mmss(lost):>7}  从 {mmss(spans[0][0])} 起  {name}')
    if len(damaged) > 8:
        print(f'       ……共 {len(damaged)} 个')
    print(f'   完整清单：{path}')
    if not merge_mode(cfg):
        print('   不打断：按现有文件继续，这些文件写进“需要核对.txt”')
        return
    if cfg.get('_allow_damaged'):
        print('   已加 --allow-damaged：按现有文件继续，损坏处跳过')
        return
    raise Stop(f'原始文件不完整（{len(damaged)} 个文件），清单见 {path}\n'
               '  重新下载这些文件、同名替换后再运行同一条命令；确认不补就加 --allow-damaged')


# ---------- 各步骤 ----------

def scan_is_current(cfg):
    p = wpath(cfg, 'scan.json')
    if not os.path.exists(p) or not newer(p, cfg['_path']):
        return False
    # 文件名和大小/修改时间都对得上才算没变（同名文件重新下载过也要重扫）
    from .scan import file_sig
    sc = jload(p)
    have = {os.path.basename(s.get('orig', s['path'])): s.get('sig') for s in sc['sources']}
    have.update({u['file']: u.get('sig') for u in sc.get('unreadable') or []})      # 读不了、跳过的文件没变也算没变
    now = {f: file_sig(os.path.join(cfg['input'], f)) for f in os.listdir(cfg['input']) if f.lower().endswith(AUDIO_EXT)}
    return have == now and episodes_current(cfg, p)


def episodes_current(cfg, p):
    """升级后集数、标题的认法可能变了：按新规则重排一遍，和上次扫描的结果一样才算没变（一样就记下版本，下次不再比）。"""
    import copy
    from .scan import SCAN_V, build_episodes
    scan = jload(p)
    if scan.get('v') == SCAN_V:
        return True
    srcs = scan['sources']
    per = [e['src'] for e in scan['episodes']]
    if any(s.get('nch', 0) > 1 for s in srcs) or len(set(per)) < len(per) or any('tags' not in s for s in srcs):
        same = True                     # 带章节的单个大文件：章节信息没留下，沿用
    else:
        c = copy.deepcopy(cfg)
        c['book'] = dict(cfg['book'], title=scan['book'].get('title') or cfg['book'].get('title'))
        eps = build_episodes(c, [dict(s, chapters=[]) for s in srcs])
        same = [(e['src'], e['num'], e['title']) for e in eps] == [(e['src'], e['num'], e['title']) for e in scan['episodes']]
    if same:
        scan['v'] = SCAN_V
        jdump(scan, p)
    return same


def after_scan(cfg, ask):
    scan = jload(wpath(cfg, 'scan.json'))
    eps = scan['episodes']
    loose = [e for e in eps if e.get('num_guessed')]
    if loose:
        print(f"   没有集数的文件 {len(loose)} 个，已按位置放好：" +
              '、'.join(f"{e['title']}（{'原样保留' if e['untouched'] else '照常处理'}）" for e in loose[:6]))
    miss, dup = scan.get('missing') or [], scan.get('duplicate') or []
    if miss or dup:
        msg = '；'.join(x for x in (fmt_nums(miss, pre='缺第 ') if miss else '', fmt_nums(dup, pre='重号 ', unit='') if dup else '') if x)
        if not merge_mode(cfg):
            print(f'   ! 集数不连续：{msg}。不打断，照常逐个修剪（文件名不变），写进“需要核对.txt”')
        elif ask(f'集数不连续：{msg}。可能是原始文件不全，也可能是文件名写法特殊。',
               {'c': '继续（按现有文件处理）', 'q': '退出，先检查原始文件'}, 'c') == 'q':
            raise Stop(msg)
    # 开工前的快速检查只认得“大段 0”；其他解不出来的损坏在这里兜底，同样停下
    srcs = {s['key']: os.path.basename(s.get('orig', s['path'])) for s in scan['sources']}
    dmg = {}
    for e in eps:
        if e.get('damage'):
            name = srcs[e['src']]
            lost, spans = dmg.get(name, (0.0, []))
            dmg[name] = (lost + e['damage']['lost'], spans + [[a + e['start'], b + e['start']] for a, b in e['damage']['spans']])
    if dmg:
        stop_for_damage(cfg, [(n, lost, spans) for n, (lost, spans) in sorted(dmg.items())])


def fmt_nums(ns, k=12, pre='第 ', unit=' 集'):
    """[1,2,3] -> “第 1、2、3 集”；太多时只列前 k 个：“第 1、2 集等 30 处”。"""
    s = pre + '、'.join(map(str, ns[:k])) + unit
    return s + (f'等 {len(ns)} 处' if len(ns) > k else '')


def flagged(cfg):
    plan = jload(wpath(cfg, 'plan.json'))
    return plan, [p for p in plan if [f for f in p['flags'] if f not in FLAG_OK]]


def follow_moved_book(cfg_path, book_dir):
    """配置里记的原书文件夹已经不在了（改了名、搬了家），这次给的文件夹就是这本书：把配置里的 input 改过来。
    原来的文件夹还在、又不是同一个时不动，免得两份不同的书共用一份配置。"""
    import yaml
    with open(cfg_path, encoding='utf-8') as f:
        old = (yaml.safe_load(f) or {}).get('input')
    root = os.path.dirname(os.path.dirname(os.path.abspath(cfg_path)))
    old_abs = os.path.normpath(old if not old or os.path.isabs(old) else os.path.join(root, old)) if old else None
    new_abs = os.path.normpath(os.path.abspath(book_dir))
    if old_abs == new_abs or (old_abs and os.path.isdir(old_abs)):
        return False
    rel = os.path.relpath(new_abs, root).replace(os.sep, '/')
    set_config_key(cfg_path, 'input', rel if not rel.startswith('..') else new_abs.replace(os.sep, '/'))
    print(f'   配置里的原书文件夹 {old} 已经不在了，改成这次的 {rel}')
    return True


def set_config_key(path, key, value):
    """在配置文件里写一项（已有就替换那一行），保留其余内容和注释。"""
    import json as _j
    line = f'{key}: {_j.dumps(value, ensure_ascii=False)}'
    with open(path, encoding='utf-8') as f:
        rows = f.read().splitlines()
    hit = [i for i, r in enumerate(rows) if r.startswith(f'{key}:')]
    if hit:
        rows[hit[0]] = line
    else:
        rows.append(line)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(rows) + '\n')


def integrity_gate(cfg, ask):
    """集数核对：混进别的书、顺序颠倒、明显过短的集，导出前停下来问。"""
    from .integrity import blocking, check, summary
    plan = jload(wpath(cfg, 'plan.json'))
    res = check(cfg, plan)
    jdump(res, wpath(cfg, 'integrity.json'))
    lines = summary(res)
    if not lines:
        print('   集数核对：没发现问题' if any(p.get('head_txt') for p in plan) else '   集数核对：没有可对照的报幕，跳过')
    for x in lines:
        print('   ' + x)
    blk = blocking(res, cfg)
    if not blk:
        return
    print('\n   ！会影响成品完整性：')
    for _, why, act in blk:
        print(f"     - {why} → 建议{'不放进成品' if act == 'exclude' else '对调顺序'}")
    if not merge_mode(cfg):
        print('   不打断、不改：写进“需要核对.txt”，确认后再按里面写的改')
        return
    ex = sorted({n for ns, _, a in blk if a == 'exclude' for n in ns} | {int(x) for x in cfg.get('exclude') or []})
    sw = [list(map(int, s)) for s in cfg.get('swap') or []] + [ns for ns, _, a in blk if a == 'swap']
    pick = ask('上面这些集怎么处理？（之后先试听确认更稳妥：cutaudio listen 书名 集数）',
               {'a': f'按建议处理，写进配置：exclude: {ex}' + (f'，swap: {sw}' if sw else ''),
                'c': '照原样继续（不删不换；报告里会列出来）',
                'q': '先退出，检查原始文件'}, 'a', 'c')
    if pick == 'q':
        raise Stop('集数核对发现问题，已停在导出之前')
    if pick == 'a':
        set_config_key(cfg['_path'], 'exclude', ex)
        cfg['exclude'] = ex
        if sw:
            set_config_key(cfg['_path'], 'swap', sw)
            cfg['swap'] = sw
        print(f"   已写进 {cfg['_path']}；改主意了就删掉这两行再运行 export")


def advice_gate(cfg, ask):
    """程序先复核自己拿不准的剪口，只把要人听的列出来（听哪里、怎么改都写好）。
    影响大（多处可能剪掉正文）就停在导出前；不大就照常导出，建议打印出来、也写进报告。"""
    from . import advice as A
    plan = jload(wpath(cfg, 'plan.json'))
    ap = wpath(cfg, 'advice.json')
    if newer(ap, wpath(cfg, 'plan.json')):
        items = A.load(cfg)
        print('   已复核过，剪切方案没有变化')
    else:
        n = sum(len(A.questions(p)) for p in plan)
        if n:
            print(f'   复核 {n} 处拿不准的剪口（转写剪口前后，看剪得对不对）…', flush=True)
        items = A.build(cfg, plan)
    for x in A.summary_lines(items, cfg['name']):
        print('   ' + x)
    if not [x for x in items if x['prio']]:
        return 0
    print(f"   详细（每处听哪里、程序依据、怎么改）：{os.path.join(cfg['output'], A.ADVICE_NAME)}")
    big, msg = A.impact(cfg, items, len(plan))
    if not merge_mode(cfg):
        print(f'   不打断（{msg}）：照常剪，要听的都写进“需要核对.txt”')
        return 0
    if not big:
        print(f'   影响不大（{msg}），照常导出；之后按核对建议听一下')
        return 0
    pick = ask(f'影响较大：{msg}。导出前先听一下吗？',
               {'r': '现在听：生成剪口试听，按核对建议改好后回车继续',
                'c': '照现在的结果导出（之后再按核对建议改）',
                'q': '先退出（再运行同一条命令会从这里继续）'}, 'r', 'q')
    if pick == 'q':
        raise Stop(f'影响较大（{msg}），已停在导出之前；先按 {A.ADVICE_NAME} 听一下')
    if pick == 'r':
        from .review import run_listen, replan
        run_listen(cfg)
        try:
            input('   按核对建议改好（ca cut …）后回到这里按回车继续：')
        except EOFError:
            pass
        replan(cfg)
    return 0


def damage_line(cfg):
    from .scan import mmss
    eps = jload(wpath(cfg, 'scan.json'))['episodes']
    dmg = sorted((e for e in eps if e.get('damage')), key=lambda e: -e['damage']['lost'])
    if not dmg:
        return '原始文件：完整'
    worst = '、'.join(f"第 {e['numstr']} 集缺 {mmss(e['damage']['lost'])}" for e in dmg[:5])
    return (f"原始文件：{len(dmg)} 集不完整，共缺 {mmss(sum(e['damage']['lost'] for e in dmg))}（{worst}{'等' if len(dmg) > 5 else ''}）；"
            f"重新下载后同名替换，再运行同一条命令即可补上。清单 {wpath(cfg, 'damage.txt')}")


def llm_line(cfg):
    if not cfg['llm']['enabled']:
        from .asr import use_qwen
        return '识别：只用单模型 Qwen3-ASR，不用大模型' if use_qwen(cfg) else '大模型：未使用'
    p = wpath(cfg, 'llm_stats.json')
    st = jload_cache(p)
    n = sum(st.values())
    if not n:
        return f"大模型：本机 {cfg['llm']['model']} 已就绪，这本书规则都能定，没有用到"
    return f"大模型：本机 {cfg['llm']['model']}，共判断 {n} 次（" + '、'.join(f'{k} {v}' for k, v in st.items()) + '）'


def review_line(cfg, bad):
    """“要不要人核对”一行：有核对建议就说程序复核后还剩几处要听，不再把所有拿不准的集都推给人。"""
    from .advice import load as load_advice
    adv = load_advice(cfg)
    if adv is None:
        return f'需人工核对：{len(bad)} 集' + (f"（{fmt_nums([p['num'] for p in bad], 20)}）" if bad else '')
    show = [x for x in adv if x['prio']]
    return (f'程序拿不准的剪口 {len(adv)} 处，复核后要你听 {len(show)} 处' +
            (f"（第 {'、'.join(dict.fromkeys(str(int(x['num'])) for x in show[:20]))} 集，见核对建议.txt）" if show else '，不用核对'))


def skeleton_lines(cfg):
    from . import skeleton as K
    sp = wpath(cfg, 'skeleton_stats.json')
    if not os.path.exists(sp):
        return []
    cnt = jload(sp).get('cnt')
    return K.describe(K.load(cfg)) + (['按骨架核对：' + K.summary(cnt)] if cnt else [])


def residue_line(v):
    if not v:
        return '残留检查：未做'
    if v.get('spot'):
        if v.get('bad') is None:
            return '残留检查：这本书没有固定的开场白、结束语，未抽查'
        return f"残留检查：{'逐个重听了' if v.get('all') else '按全书骨架抽查'} {v['checked']} 处开头、结尾，" + ('没有残留' if not v['bad'] else f"{len(v['bad'])} 处还有固定的话：" + '；'.join(f'{n} {s}“{t}”' for n, s, t in v['bad'][:5]))
    return '残留检查：' + ('无固定片头片尾，未检查' if v.get('bad') is None else f"{len(v['bad'])} / {v.get('chapters')} 章有残留")


def write_report(cfg, info, t0):
    plan, bad = flagged(cfg)
    trim = not merge_mode(cfg)
    from . import notes as N
    npath, must, maybe = N.write(cfg)            # 两种成品方式都写“需要核对.txt”
    if trim:
        from .trim import OUT_NAME
        outs = jload(wpath(cfg, OUT_NAME))
    else:
        outs = jload(wpath(cfg, 'outputs.json'))
    book = cfg['book']
    orig = sum(p['dur'] for p in plan) / 3600
    kept = sum(kept_len(p) for p in plan) / 3600
    v = info.get('verify') or {}
    lines = [f"《{book.get('title') or cfg['name']}》处理报告  {time.strftime('%Y-%m-%d %H:%M')}",
             f"作者 {book.get('author') or '?'}  演播 {book.get('narrator') or '?'}  年份 {book.get('year') or '?'}",
             '',
             f'集数：{len(plan)}（其中原样保留 {sum(1 for p in plan if "保留原样" in p["flags"])}）',
             f'时长：原 {orig:.1f} 小时 → 成品 {kept:.1f} 小时（去掉 {(orig - kept) * 60:.0f} 分钟片头片尾和口播）',
             llm_line(cfg),
             *skeleton_lines(cfg),
             review_line(cfg, bad),
             *(['成品时长核对：' + ('都对得上' if not v.get('bad') else f"{len(v['bad'])} 个文件对不上")] if trim else []),
             residue_line(v.get('spot') if trim else v),
             damage_line(cfg)]
    lines.insert(3, f'需要核对：{len(must)} 处要看' + (f'，{len(maybe)} 处可以不听' if maybe else '') + f'（{npath}）')
    ip = wpath(cfg, 'integrity.json')
    if os.path.exists(ip):
        from .integrity import summary
        ilines = summary(jload(ip))
        lines += ['集数核对：' + ('没发现问题' if not ilines else '')] + [f'  {x}' for x in ilines]
    from .advice import load as load_advice, summary_lines
    adv = load_advice(cfg)
    if adv is not None:
        lines += summary_lines(adv, cfg['name'], k=30)
    if cfg.get('exclude') or cfg.get('swap'):
        lines.append('按配置：' + '，'.join(x for x in (
            f"没放进成品 第 {'、'.join(map(str, cfg.get('exclude') or []))} 集" if cfg.get('exclude') else '',
            '对调 ' + '、'.join(f'第 {a}/{b} 集' for a, b in cfg.get('swap') or []) if cfg.get('swap') else '') if x))
    lines += ['', '成品：']
    if trim:
        have = [o for o in outs if os.path.exists(o['file']) and (not o.get('err') or o.get('whole'))]
        lines.append(f"  {len(have)} 个文件，和原始文件同名、同格式（不转码），共 {sum(o['want'] for o in have) / 3600:.1f} 小时、"
                     f"{sum(os.path.getsize(o['file']) for o in have) / 1e9:.2f} GB，在 {cfg['output']}")
        failed = [o for o in outs if o.get('err')]
        if failed:
            lines.append(f"  剪切失败 {len(failed)} 个，其中 {sum(bool(o.get('whole')) for o in failed)} 个先放了没剪的原文件（见“需要核对.txt”，再运行一次会重试）：" +
                         '、'.join(os.path.basename(o['file']) for o in failed[:10]) + ('…' if len(failed) > 10 else ''))
        unread = (jload(wpath(cfg, 'scan.json')).get('unreadable') or [])
        if unread:
            lines.append(f"  读不了、没放进成品的原始文件 {len(unread)} 个：" + '、'.join(u['file'] for u in unread[:10]) +
                         ('…' if len(unread) > 10 else ''))
    else:
        lines += [f"  {os.path.basename(o['file'])}  {o['chapters']} 集  {o['hours']:.1f} 小时  "
                  f"{os.path.getsize(o['file']) / 1e9:.2f} GB" for o in outs if os.path.exists(o['file'])]
    if cfg['export_episodes'] and not trim:
        lines.append(f"  逐集文件：{os.path.join(cfg['output'], '合并', '逐集')}")
    lines += ['', '各步用时：'] + [f'  {k} {v_ / 60:.1f} 分钟' for k, v_ in info['times'].items()]
    from .common import LOG_NAME
    lines += [f'  合计 {(time.time() - t0) / 60:.1f} 分钟', f"  完整日志：{os.path.join(cfg['work'], LOG_NAME)}", '', '之后想调整：',
              (f"  想合并成 m4b 分卷：cutaudio auto {cfg['name']} --merge（放在 合并/ 文件夹，不动现在的成品）" if trim else
               f"  换分卷数：ca export {cfg['name']} --merge --parts N（1~20）"),
              f"  先听剪口：cutaudio listen {cfg['name']}（把待核对的集的剪口拼成一个试听文件，滴一声就是剪口）",
              f"  听到哪里不对：cutaudio cut {cfg['name']} 集数 时间段（成品里的播放时间，如 190 15:08-），只重写改到的" + ('文件' if trim else '卷'),
              f"  或者在 {os.path.join(cfg['output'], '人工修正.csv')} 的“剪掉”栏填时间段，再 cutaudio cut {cfg['name']}",
              f"  要看转写再定：cutaudio review {cfg['name']} 集数,集数"]
    path = os.path.join(cfg['output'], '处理报告.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n' + '\n'.join(lines))
    print(f'\n报告已保存：{path}')


# ---------- 主流程 ----------

def open_book(target, parts=None, episodes=False):
    """书的文件夹 -> 配置文件路径（没登记过的先登记）；本来就是配置文件的原样返回。"""
    if not os.path.isdir(target):
        return target
    from .new import locate, run_new
    _, _, cfg_path, _ = locate(target)
    if os.path.exists(cfg_path):
        print(f'   沿用已有配置 {cfg_path}')
        follow_moved_book(cfg_path, target)
    else:
        run_new(target, parts=parts or 'auto', episodes=episodes, hint=False)
    return cfg_path


def run_auto(target, parts=None, episodes=False, yes=False, allow_damaged=False, merge=False):
    ask = Asker(yes)
    t0 = time.time()
    info = dict(times={})
    N = 8

    banner(1, N, '登记')
    target = resolve_target(target)
    cfg_path = open_book(target, parts, episodes)
    cfg = load_config(cfg_path)
    cfg['_path'] = os.path.relpath(cfg_path)
    cfg['_allow_damaged'] = allow_damaged
    if episodes:
        cfg['export_episodes'] = True
    if merge or parts is not None:
        cfg['_merge'] = True
    b = cfg['book']
    how = (f"合并成 m4b（分卷 {parts or cfg['parts']}，逐集导出 {'是' if cfg['export_episodes'] else '否'}）"
           if merge_mode(cfg) else '逐个修剪（文件名不变、不转码，中途不打断）')
    print(f"   《{b.get('title') or cfg['name']}》 作者 {b.get('author') or '?'}  演播 {b.get('narrator') or '?'}  成品：{how}")

    from .common import BookBusy, LOG_NAME, book_lock, book_log
    try:
        lock = book_lock(cfg, 'ca auto')
        lock.__enter__()
    except BookBusy as ex:
        print(f'\n■ 已停止：{ex}')
        sys.exit(2)
    try:
        with book_log(cfg, f'ca auto {cfg["name"]}'):
            print(f"   完整日志：{os.path.join(cfg['work'], LOG_NAME)}")
            _steps(cfg, info, ask, t0, target, parts, N)
    finally:
        lock.__exit__(None, None, None)


def _steps(cfg, info, ask, t0, target, parts, N):
    def step(i, name, title, fn):
        banner(i, N, title)
        t = time.time()
        try:
            r = fn()
        except (Stop, KeyboardInterrupt):
            raise
        except Exception as ex:
            log = wpath(cfg, 'auto_error.log')
            with open(log, 'w', encoding='utf-8') as f:
                traceback.print_exc(file=f)
            from .common import log_detail
            log_detail(f'{title}出错，完整信息：\n' + traceback.format_exc())
            raise Stop(f'{title}出错：{type(ex).__name__}: {ex}\n   详细信息在 {log}')
        info['times'][name] = time.time() - t
        return r

    try:
        step(2, '环境检查', '环境检查（全部在本机，不联网）', lambda: preflight(cfg, ask))

        def scan():
            if scan_is_current(cfg):
                print('   已扫描过且原始文件没有变化，跳过')
            else:
                from .scan import run_scan
                run_scan(cfg)
            after_scan(cfg, ask)
        step(3, '扫描', '扫描、排序', scan)

        def analyze():
            if newer(wpath(cfg, 'analysis.json'), wpath(cfg, 'scan.json')):
                print('   已分析过，跳过')
                return
            from .analyze import run_analyze
            run_analyze(cfg)
        step(4, '找片头片尾', '自动找片头片尾', analyze)

        def refine():
            from .review import replan, table_pending
            plan = wpath(cfg, 'plan_auto.json')
            from .refine import refine_stale
            if all(newer(plan, x) for x in (wpath(cfg, 'analysis.json'), cfg['_path'])) and not refine_stale(cfg):
                if table_pending(cfg):
                    print('   已精修过；修正表里有新填的内容，套用一下')
                    replan(cfg)
                else:
                    print('   已精修过，配置没有变化，跳过')
                return
            from .refine import run_refine
            run_refine(cfg)
        step(5, '精修切点', '精修切点（语音识别；中断后重跑会接着做）', refine)
        step(6, '核对', '集数核对、复核拿不准的剪口', lambda: (integrity_gate(cfg, ask), advice_gate(cfg, ask))[1])

        def export():
            if not merge_mode(cfg):
                from .trim import OUT_NAME, names_ok, run_trim
                tp = wpath(cfg, OUT_NAME)
                if newer(tp, wpath(cfg, 'plan.json')) and newer(tp, cfg['_path']) and \
                        all(os.path.exists(o['file']) and not o.get('err') for o in jload(tp)) and names_ok(cfg, jload(tp)):
                    print('   成品已是最新，跳过')
                    return
                run_trim(cfg)
                return
            outs = wpath(cfg, 'outputs.json')
            if parts is None and newer(outs, wpath(cfg, 'plan.json')) and newer(outs, cfg['_path']) and \
                    all(os.path.exists(o['file']) for o in jload(outs)):
                print('   成品已是最新，跳过')
                return
            from .export import run_merge
            run_merge(cfg, parts)
        step(7, '导出', '导出' if not merge_mode(cfg) else '导出：逐个修剪，再拼成 m4b', export)

        def verify():
            if not merge_mode(cfg):
                from .trim import OUT_NAME, mismatched
                outs = jload(wpath(cfg, OUT_NAME))
                bad = mismatched(outs)
                print(f'   成品 {len(outs)} 个文件，时长' + ('都和剪切方案对得上' if not bad else f'对不上的 {len(bad)} 个（写进“需要核对.txt”）'))
                vp = wpath(cfg, 'verify_trim.json')
                if newer(vp, wpath(cfg, OUT_NAME)):
                    sc = jload(vp)
                    print('   已抽查过，成品没变')
                else:
                    from .verify import run_verify
                    sc = run_verify(cfg, trim=True)
                    jdump(sc, vp)
                info['verify'] = dict(trim=True, files=len(outs), bad=[o['file'] for o in bad], spot=sc)
                if not cfg.get('keep_windows'):
                    from .scan import prune_windows
                    freed = prune_windows(cfg)
                    if freed:
                        print(f'   已清理每集首尾的分析窗口 {freed / 1e9:.1f} GB（以后要重新精修时自动重新生成）')
                return
            vp = wpath(cfg, 'verify.json')
            if newer(vp, wpath(cfg, 'outputs.json')):
                info['verify'] = jload(vp)
                print('   已校验过，成品没变，跳过')
                return
            from .verify import run_verify
            info['verify'] = run_verify(cfg)
            jdump(info['verify'], vp)
            if not cfg.get('keep_windows'):
                from .scan import prune_windows
                freed = prune_windows(cfg)
                if freed:
                    print(f'   已清理每集首尾的分析窗口 {freed / 1e9:.1f} GB（以后要重新精修时自动重新生成）')
        step(8, '校验', '校验成品', verify)
        write_report(cfg, info, t0)
    except Stop as s:
        print(f'\n■ 已停止：{s}')
        print(f'  处理好以后再运行同一条命令，会从这一步继续：cutaudio auto {target}')
        sys.exit(2)
    except KeyboardInterrupt:
        print(f'\n■ 已中断。再运行同一条命令会从中断的步骤继续：cutaudio auto {target}')
        sys.exit(130)


def queue_targets(args):
    """多本书排队：参数可以是几本书，也可以写“全部”（books/ 下所有文件夹）。"""
    out = []
    for a in args:
        if a in ('全部', 'all'):
            d = os.path.join(data_root(), 'books')
            out += sorted(os.path.join(d, f) for f in os.listdir(d) if os.path.isdir(os.path.join(d, f)))
        else:
            out.append(a)
    return out


def run_queue(targets, **kw):
    """一本接一本做，不提问（相当于 --yes）；某本停下或出错就记下原因，接着做下一本。最后列出每本的结果。"""
    import io, contextlib
    results = []
    print(f'排队处理 {len(targets)} 本书，全程不提问；需要人拿主意的书会停下，接着做下一本。')
    for k, t in enumerate(targets):
        name = os.path.basename(t.rstrip('/\\'))
        print(f"\n{'#' * 70}\n# 第 {k + 1}/{len(targets)} 本：{name}\n{'#' * 70}", flush=True)
        t0 = time.time()
        buf = io.StringIO()
        tee = _Tee(sys.stdout, buf)
        code = 0
        try:
            with contextlib.redirect_stdout(tee):
                run_auto(t, **dict(kw, yes=True))
        except SystemExit as ex:
            code = ex.code or 0
        except Exception as ex:          # 某本书意外出错，不影响后面的书
            code = 1
            print(f'\n■ 出错：{type(ex).__name__}: {ex}')
        log = buf.getvalue()
        why = next((ln.split('：', 1)[1].strip() for ln in log.splitlines() if ln.startswith(('■ 已停止：', '■ 出错：'))), '')
        results.append((t, code, why, time.time() - t0))
        if code == 130:
            print('已中断，后面的书没有做。再运行同一条命令会接着做。')
            break
    lines = ['排队处理结果：']
    for t, code, why, dt in results:
        name = os.path.basename(t.rstrip('/\\'))
        lines.append(f"  {'完成' if code == 0 else '停下'}  {name}  {dt / 60:.0f} 分钟" + (f'  —— {why}' if why else ''))
    rest = targets[len(results):]
    lines += [f'  未做  {os.path.basename(t.rstrip("/"))}' for t in rest]
    text = '\n'.join(lines)
    print('\n' + text)
    path = os.path.join(data_root(), '排队结果.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M') + '\n' + text + '\n')
    print(f'已保存：{path}（每本书的完整日志在 work/书名/run.log）')
    return results


class _Tee:
    def __init__(self, *outs):
        self.outs = outs

    def write(self, s):
        for o in self.outs:
            o.write(s)
        return len(s)

    def flush(self):
        for o in self.outs:
            o.flush()
