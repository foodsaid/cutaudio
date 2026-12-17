"""先看看这本书要不要剪（ca look）：均匀抽几十集，用和正式处理一模一样的步骤做一遍，几分钟告诉你
要不要剪、每集大约剪多少、剪的是什么话，再决定跑不跑整本。不写成品，抽样用的临时数据看完就删。"""
import os
import shutil
from collections import defaultdict

from .common import jload, wpath

N = 60                # 抽多少集
MIN_CUT = 2.5         # 剪掉不到这么多秒的不算“要剪”：只是开口前的空白，听不听都一样


def mini(cfg):
    """抽样用的配置：临时数据放在 work/书名/look/，不碰正式的进度和成品。"""
    d = os.path.join(cfg['work'], 'look')
    return dict(cfg, work=d, output=os.path.join(d, 'output'), check_all=True, _look=True)


def cut_secs(p):
    """(开头剪掉几秒, 结尾剪掉几秒, 中间剪掉几秒)"""
    return p['head_cut'], p['dur'] - p['tail_cut'], sum(b - a for a, b in p.get('cuts') or [])


def doubtful(p):
    """值得人听一下的（“报幕后无明显停顿”这类只是记录情况，不算）。"""
    from .advice import questions
    return any(ask != 'check' for _, ask, _ in questions(p))


def judge(plan, total):
    """plan：抽到的集的剪切方案，total：全书几集。返回 dict(kind, n, cut, unsure, minutes, head, tail)。
    kind：none 不用剪 / few 只有少数几集要剪 / most 大多数集要剪。"""
    rows = [cut_secs(p) for p in plan]
    cut = [r for r in rows if max(r) > MIN_CUT]
    unsure = [p for p in plan if doubtful(p)]

    def mid(xs):
        xs = sorted(x for x in xs if x > MIN_CUT)
        return xs[len(xs) // 2] if xs else 0.0
    n = len(plan)
    return dict(kind='none' if not cut and not unsure else 'most' if len(cut) >= 0.5 * n else 'few',
                n=n, cut=len(cut), unsure=len(unsure), minutes=sum(map(sum, rows)) / max(n, 1) * total / 60,
                head=mid(r[0] for r in rows), head_n=sum(r[0] > MIN_CUT for r in rows),
                tail=mid(r[1] for r in rows), tail_n=sum(r[1] > MIN_CUT for r in rows))


def lines(name, plan, total, sk=None):
    """给人看的结论。"""
    j = judge(plan, total)
    whole = j['n'] >= total
    scope = f"全书 {total} 集都听了" if whole else f"全书 {total} 集，抽了 {j['n']} 集"
    if j['kind'] == 'none':
        out = [f'结论：不用剪。{scope}，没有片头、片尾或广告，直接听原文件就行。']
        if not whole:
            out.append('抽样看不到的：如果只有极个别集夹着广告，可能没抽到。')
        out.append(f'还是想要一份成品：ca auto {name}')
        return out
    if j['kind'] == 'most':
        out = [f"结论：要剪。{scope}，{j['cut']} 集要剪；{'一共' if whole else '估计全书一共'}剪掉约 {j['minutes']:.0f} 分钟。"]
    else:
        out = [f"结论：大部分不用剪。{scope}，{j['cut']} 集要剪" + (f"、{j['unsure']} 集程序拿不准" if j['unsure'] else '') + '，先听听下面几处再决定。']
    for nm, k in (('开头', 'head'), ('结尾', 'tail')):
        out.append(f"  {nm}：" + (f"{j[k + '_n']} 集要剪，一般剪 {j[k]:.0f} 秒" if j[k + '_n'] else '不用剪') +
                   (f"，固定的话：“{sk[k + '_examples'][0]}”" if sk and sk.get(k + '_examples') else ''))
    top = [p for p in sorted(plan, key=lambda p: -max(cut_secs(p))) if max(cut_secs(p)) > MIN_CUT or doubtful(p)][:3]
    out.append('  可以打开原文件听这几处（都是准备剪掉的）：' if j['cut'] else '  程序拿不准的：')
    for p in top:
        a, b, c = cut_secs(p)
        what = ([f'开头 {a:.0f} 秒'] if a > MIN_CUT else []) + ([f'最后 {b:.0f} 秒'] if b > MIN_CUT else []) + ([f'中间 {c:.0f} 秒'] if c > MIN_CUT else [])
        out.append(f"    第 {p['num']} 集 {p['title']}：" + ('、'.join(what) or '；'.join(p['flags'])))
    out.append(f'要剪就运行：ca auto {name}')
    return out


def take(sources, eps, n=N):
    """从全书抽 n 集，重新编上连续的序号（后面的步骤按序号取）。返回 (用到的源文件, 抽到的集)。"""
    from .skeleton import sample
    pick = [dict(e, idx=i) for i, e in enumerate(sample(eps, n))]
    keys = {e['src'] for e in pick}
    return [s for s in sources if s['key'] in keys], pick


def decode(cfg, sources, eps):
    """只解抽到的这些集，写一份和 scan.json 同样格式的小清单。"""
    from .common import jdump, pool
    from .scan import SCAN_V, _decode
    win = os.path.join(cfg['work'], 'win')
    os.makedirs(win, exist_ok=True)
    by = defaultdict(list)
    for e in eps:
        by[e['src']].append(e)
    jobs = [(s['path'], s['key'], by[s['key']], cfg['head_window'], cfg['tail_window'], win) for s in sources]
    smap = {s['key']: s for s in sources}
    with pool(min(16, len(jobs))) as ex:
        for key, total, npk, ends, _ in ex.map(_decode, jobs):
            smap[key].update(dur=total, npk=npk, spp=total / max(npk, 1))
            for e in by[key]:
                e['end'], e['head_pre'], e['tail_post'] = ends[e['idx']]
    for s in sources:
        s['nch'] = len(s.pop('chapters', None) or [])
    jdump(dict(v=SCAN_V, book=cfg['book'], sources=sources, episodes=eps, note='', missing=[], duplicate=[], unreadable=[]),
          wpath(cfg, 'scan.json'))


def run_look(cfg, n=N):
    """抽样看一遍，打印并返回结论。"""
    from . import store
    from .analyze import run_analyze
    from .refine import run_refine
    from .scan import build_episodes, list_sources, naming
    from .skeleton import load as load_skeleton
    c = mini(cfg)
    shutil.rmtree(c['work'], ignore_errors=True)           # 上次中断留下的
    os.makedirs(c['work'])
    try:
        bad = []
        sources = [dict(s, orig=s['path']) for s in list_sources(c, bad)]
        if not c['book'].get('title'):
            c['book'] = dict(c['book'], title=c['name'])
        print('   ' + naming(c, sources)['desc'], flush=True)
        eps = build_episodes(c, sources)
        total = sum(not e['untouched'] for e in eps)
        if not total:
            raise SystemExit('这本书没有要处理的正片')
        src, pick = take(sources, eps, n)
        print(f'   全书 {total} 集，均匀抽 {len(pick)} 集听…', flush=True)
        decode(c, src, pick)
        run_analyze(c)
        run_refine(c)
        out = lines(cfg['name'], jload(wpath(c, 'plan.json')), total, load_skeleton(c))
        if bad:
            out.append(f'另外有 {len(bad)} 个文件读不了：' + '、'.join(u['file'] for u in bad[:5]))
    finally:
        store.close_book(c)
        shutil.rmtree(c['work'], ignore_errors=True)
    print('\n' + '\n'.join(out), flush=True)
    return out
