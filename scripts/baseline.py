"""改规则前后对比剪口，防止误剪（开发用，不随安装包发布）。

  python scripts/baseline.py save  [书名 ...]          把现在的剪切方案存成基准（只存时间和说明，放在数据目录 baseline/）
  python scripts/baseline.py check [书名 ...] [--n 60] 用当前代码重算，和基准比，列出剪口变了的集；有变化时退出码 1

check 在临时目录里做，不动 work/ 和成品。每本书：均匀抽 n 集，从头重做精修和骨架核对（识别结果用缓存里的）；
其余集用已有的精修结果重拼方案。所以拼方案的规则全书都验得到，精修规则验的是抽到的集。
要用平时跑书的那套环境运行（识别引擎一致，缓存才对得上）。基准是真书的数据，只留在本机。"""
import argparse
import glob
import os
import shutil
import sqlite3
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cutaudio.common import data_root, jdump, jload, load_config, wpath  # noqa: E402

TOL = 0.3            # 差这么多秒以内算没变（听不出来）
NEED = ('scan.json', 'analysis.json', 'refine_cache.json', 'plan_auto.json')


def books(names):
    """有完整精修结果的书 -> 配置。"""
    out = []
    for p in sorted(glob.glob(os.path.join(data_root(), 'configs', '*.yaml'))):
        n = os.path.splitext(os.path.basename(p))[0]
        if names and n not in names:
            continue
        if not os.path.isdir(os.path.join(data_root(), 'work', n)):      # 没做过的书：load_config 会给它建文件夹，先跳过
            continue
        cfg = load_config(p)
        if all(os.path.exists(os.path.join(cfg['work'], f)) for f in NEED):
            out.append(cfg)
        elif names:
            print(f'{n}：没有完整的精修结果，跳过')
    miss = set(names) - {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(data_root(), 'configs', '*.yaml'))}
    if miss:
        raise SystemExit('没有这些书的配置：' + '、'.join(sorted(miss)))
    return out


def base_path(cfg):
    return os.path.join(data_root(), 'baseline', cfg['name'] + '.json')


def brief(p):
    return dict(num=p['num'], dur=p['dur'], head=p['head_cut'], tail=p['tail_cut'], cuts=p.get('cuts') or [],
                how=[p['head_how'], p['tail_how']], flags=p['flags'])


def changed(a, b):
    """同一集的两份剪口差得多不多。"""
    if len(a['cuts']) != len(b['cuts']):
        return True
    xs = [(a['head'], b['head']), (a['tail'], b['tail'])] + [(p, q) for u, v in zip(a['cuts'], b['cuts']) for p, q in zip(u, v)]
    return any(abs(p - q) > TOL for p, q in xs)


def compare(old, new):
    """-> (变了的集 [(旧, 新)], 只在一边有的集数)。"""
    o, n = {r['num']: r for r in old}, {r['num']: r for r in new}
    return [(o[k], n[k]) for k in o if k in n and changed(o[k], n[k])], sorted(set(o) ^ set(n))


def replan(cfg, n):
    """当前代码在临时目录里重算一遍方案，返回各集剪口。"""
    from cutaudio import refine as R
    from cutaudio import skeleton as K
    from cutaudio import store
    cfg0, tmp = cfg, tempfile.mkdtemp(prefix='.tmp-', dir=os.path.dirname(base_path(cfg)))      # 全书重做时要几十 GB，/tmp 常放不下
    try:
        for f in ('scan.json', 'analysis.json', 'refine_cache.json', 'skeleton.json', 'skeleton_cache.json'):
            if os.path.exists(wpath(cfg, f)):
                shutil.copy2(wpath(cfg, f), tmp)
        if os.path.exists(wpath(cfg, store.DB_NAME)):
            a, b = sqlite3.connect(wpath(cfg, store.DB_NAME)), sqlite3.connect(os.path.join(tmp, store.DB_NAME))
            with b:
                a.backup(b)
            a.close()
            b.close()
        cfg = dict(cfg, work=tmp, output=os.path.join(tmp, 'output'), check_all=True)     # 不靠抽样跳过：抽到的集都真的重做
        eps = jload(wpath(cfg, 'scan.json'))['episodes']
        pick = {str(e['idx']) for e in K.sample(eps, n)}
        # 识别时像是要剪、方案里却没剪的集（正文里的数字像报幕之类）最容易误剪：每次都重做
        kept = {str(p['idx']) for p in jload(wpath(cfg0, 'plan_auto.json')) if p['head_cut'] == 0 and p['tail_cut'] >= p['dur'] - 0.01}
        pick |= {k for k, v in jload(wpath(cfg, 'refine_cache.json')).items() if k in kept and (v.get('hh') or v.get('th'))}
        for f in ('refine_cache.json', 'skeleton_cache.json'):
            if os.path.exists(wpath(cfg, f)):
                c = jload(wpath(cfg, f))
                jdump({k: v for k, v in c.items() if k not in pick}, wpath(cfg, f))
        old = {v.get('v') for k, v in jload(wpath(cfg, 'refine_cache.json')).items()}
        if old - {R.rules_version(cfg)}:
            print(f'   精修规则版本变了（{old} → {R.rules_version(cfg)}）：全书都要重做，会久一些')
        R.run_refine(cfg)
        return [brief(p) for p in jload(wpath(cfg, 'plan_auto.json'))]
    finally:
        store.close_all()
        shutil.rmtree(tmp, ignore_errors=True)


def show(a, b):
    def one(r):
        mid = f"，中间 {sum(y - x for x, y in r['cuts']):.1f}" if r['cuts'] else ''
        return f"开头 {r['head']:.1f}，结尾 {r['dur'] - r['tail']:.1f}{mid}"
    return f"   第 {a['num']} 集 剪掉的秒数：{one(a)} → {one(b)}（{'；'.join(x for x in b['how'] if x) or '不剪'}）"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['save', 'check'])
    ap.add_argument('names', nargs='*')
    ap.add_argument('--n', type=int, default=60)
    a = ap.parse_args(argv)
    if a.cmd == 'save':
        for cfg in books(a.names):
            os.makedirs(os.path.dirname(base_path(cfg)), exist_ok=True)
            rows = [brief(p) for p in jload(wpath(cfg, 'plan_auto.json'))]
            jdump(rows, base_path(cfg))
            print(f"{cfg['name']}：存了 {len(rows)} 集")
        return 0
    todo = [c for c in books(a.names) if os.path.exists(base_path(c))]
    if not todo:
        raise SystemExit('还没有基准，先运行：python scripts/baseline.py save')
    total, lines = 0, []
    for cfg in todo:
        t = time.time()
        diff, only = compare(jload(base_path(cfg)), replan(cfg, a.n))
        total += len(diff) + len(only)
        lines.append(f"{cfg['name']}：" + (f'{len(diff)} 集剪口变了' if diff else '没有变化') +
                     (f'，{len(only)} 集只在一边有' if only else '') + f'（{time.time() - t:.0f} 秒）')
        lines += [show(x, y) for x, y in diff[:20]] + ([f'   …… 另有 {len(diff) - 20} 集'] if len(diff) > 20 else [])
    print('\n===== 和基准比 =====\n' + '\n'.join(lines))
    return 1 if total else 0


if __name__ == '__main__':
    sys.exit(main())
