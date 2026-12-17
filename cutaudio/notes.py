"""需要核对.txt：默认不打断，所有可能有问题的文件都记在这里——哪个文件、什么问题、听哪里、怎么改。
每次都从已保存的结果重新生成（扫描、集数核对、核对建议、骨架、剪切结果），所以重跑时跳过的步骤也照样列全。"""
import os
from statistics import median

from .common import jload, wpath

NAME = '需要核对.txt'


def mmss(t):
    t = max(0.0, float(t))
    return f'{int(t // 60)}:{t % 60:04.1f}'


def _j(cfg, fn):
    p = wpath(cfg, fn)
    return jload(p) if os.path.exists(p) else None


def build(cfg):
    """返回 (要看的, 可以不听的)，每项 dict(file, what, where, how)，能对上某一集的还有 num（集数）、part（head/tail）；
    file 为空表示整本书的事。"""
    scan = _j(cfg, 'scan.json') or {}
    eps = scan.get('episodes') or []
    plan = {p['idx']: p for p in (_j(cfg, 'plan.json') or [])}
    fname = {e['num']: e['file'] for e in eps}
    by_idx = {e['idx']: e for e in eps}
    must, maybe = [], []
    # 1. 集数不连续
    miss, dup = scan.get('missing') or [], scan.get('duplicate') or []
    if miss:
        must.append(dict(file='', what=f"缺第 {'、'.join(map(str, miss[:20]))} 集" + ('…' if len(miss) > 20 else ''),
                         where='原始文件夹', how='确认是不是原始文件不全；不缺就不用管'))
    for n in dup:
        fs = [e['file'] for e in eps if e['num'] == n and not e.get('num_guessed')]
        must.append(dict(file='、'.join(fs), what=f'这几个文件认成了同一集（第 {n} 集）', where='看文件名',
                         how='成品文件名不变、不影响剪切；顺序有疑问再告诉程序'))
    # 1b. 读不了、跳过的文件
    for u in scan.get('unreadable') or []:
        must.append(dict(file=u['file'], what=f"读不了，没有放进成品（{u.get('err') or '格式不对或文件损坏'}）",
                         where='整个文件', how='重新下载这个文件、同名替换后再运行同一条命令；不是这本书的就删掉'))
    # 2. 原始文件缺数据
    for e in eps:
        d = e.get('damage')
        if d:
            sp = d['spans'][0] if d.get('spans') else (0, 0)
            must.append(dict(num=e['num'], file=e['file'], what=f"原始文件缺数据 {mmss(d['lost'])}（多为下载不完整）",
                             where=f'原始文件 {mmss(sp[0])} 起', how='重新下载这个文件、同名替换后再运行同一条命令'))
    # 3. 长度明显不对
    act = [p for p in plan.values() if '保留原样' not in p['flags']]
    if len(act) >= 10:
        med = median(p['dur'] for p in act)
        for p in act:
            e = by_idx.get(p['idx'])
            if e and med > 300 and p['dur'] < 0.35 * med:
                must.append(dict(num=e['num'], file=e['file'], what=f"只有 {p['dur'] / 60:.1f} 分钟，全书一般 {med / 60:.0f} 分钟",
                                 where='整个文件', how='可能下载不完整，也可能是预告、花絮；听一下'))
            elif e and med > 300 and p['dur'] > 2.5 * med:
                maybe.append(dict(num=e['num'], file=e['file'], what=f"有 {p['dur'] / 60:.0f} 分钟，全书一般 {med / 60:.0f} 分钟",
                                  where='整个文件', how='可能是几集合在一个文件里；内容连着就不用管'))
    # 4. 集数核对（混进别的书、顺序颠倒）
    integ = _j(cfg, 'integrity.json') or {}
    for n, why in integ.get('foreign') or []:
        must.append(dict(file=fname.get(n, ''), what=why, where='从 0:00 听 30 秒',
                         how=f"确认不是这本书就在配置里加 exclude: [{n}]，再运行 ca cut {cfg['name']}"))
    for a, b in integ.get('swap') or []:
        must.append(dict(file=f"{fname.get(a, a)}、{fname.get(b, b)}", what='两集报的集数正好是对方的，可能顺序颠倒',
                         where='各听开头 30 秒', how='文件名不变；需要改顺序时告诉程序'))
    # 5. 程序复核后还拿不准的剪口
    from . import advice as A
    for x in (_j(cfg, 'advice.json') or []):
        if x.get('prio'):
            e = next((e for e in eps if int(e['num']) == int(x['num'])), None)
            (must if x['prio'] != A.LOW else maybe).append(dict(
                num=int(x['num']), part=x['part'],
                file=e['file'] if e else f"第 {int(x['num'])} 集", what=f"{A.PART[x['part']]}{A.VERDICT[x['verdict']]}（{x.get('reason') or ''}）",
                where=x['listen'], how=x['fix'] or '听了没问题就不用管'))
    # 6. 剪切结果时长不对
    from .trim import OUT_NAME, mismatched
    for o in mismatched(_j(cfg, OUT_NAME) or []):
        if o.get('err'):
            must.append(dict(file=os.path.basename(o['file']), what=('剪切失败，成品里先放了没剪的原文件：' if o.get('whole') else '剪切失败，没有成品：') + o['err'], where='整个文件',
                             how='再运行一次同一条命令会重试；还不行就检查原始文件能不能播放'))
            continue
        must.append(dict(file=os.path.basename(o['file']), what=f"成品时长 {o.get('got')} 秒，应为 {o['want']} 秒",
                         where='整个文件', how='剪切出错；再运行一次，还不对请反馈'))
    # 7. 抽查成品还听得到固定的开场白、结束语
    for name, side, said in ((_j(cfg, 'verify_trim.json') or {}).get('bad') or []):
        must.append(dict(file=name, what=f'抽查时{side}还听得到固定的话：“{said}”', where=f'听{side} 15 秒',
                         how=f"ca cut {cfg['name']} 集数 时间段（剪掉残留的那几秒）"))
    # 8. 和全书骨架对不上的头尾（已按逐集判断剪，一般没问题）；这本书结尾没有固定的话就不列
    from .skeleton import load as load_skeleton
    has_tail = bool((load_skeleton(cfg) or {}).get('tail_grams'))
    sk = (_j(cfg, 'skeleton_cache.json') or {}) if has_tail else {}
    for idx, m in sk.items():
        if not isinstance(m, dict) or not idx.isdigit():
            continue
        e, p = by_idx.get(int(idx)), plan.get(int(idx))
        if not e or not p or '保留原样' in p['flags']:
            continue
        if m.get('ta') is None:
            maybe.append(dict(num=e['num'], part='tail', file=e['file'], what='结尾没认出全书固定的结束语（可能本来就没有）', where='听最后 30 秒',
                              how=f"还有广告：ca cut {cfg['name']} {int(e['num'])} 分:秒-"))
    return must, maybe


def write(cfg):
    must, maybe = build(cfg)
    os.makedirs(cfg['output'], exist_ok=True)
    path = os.path.join(cfg['output'], NAME)

    def rows(xs):
        return [f"{i}. {x['file'] or '（整本书）'}\n   问题：{x['what']}\n   听哪里：{x['where']}\n   怎么改：{x['how']}"
                for i, x in enumerate(xs, 1)]
    lines = [f'《{cfg["book"].get("title") or cfg["name"]}》需要核对', '',
             f'要看的：{len(must)} 处' + ('（没有，成品可以直接用）' if not must else '')] + rows(must)
    if maybe:
        lines += ['', f'可以不听（程序已按常规处理，一般没问题）：{len(maybe)} 处'] + rows(maybe)
    lines += ['', '“听哪里”的时间是成品里的播放时间；改完运行 ca cut 书名 … 只重写改到的文件。']
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    return path, must, maybe
