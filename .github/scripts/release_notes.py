"""生成 GitHub Release 的说明：CHANGELOG.md 里这个版本那一节 + 依赖变化（和上一个版本标签比）+ 全部提交。
用法：python .github/scripts/release_notes.py v0.4.1 [上一个标签] > notes.md
CHANGELOG.md 里没有这个版本那一节就失败（不让发布没有说明的版本）。"""
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def changelog_section(version):
    text = (ROOT / 'CHANGELOG.md').read_text(encoding='utf-8')
    m = re.search(rf'^## {re.escape(version)}\b.*?$(.*?)(?=^## |\Z)', text, re.M | re.S)
    if not m or not m.group(1).strip():
        sys.exit(f'CHANGELOG.md 里没有 {version} 这一节：先写清楚这一版的新功能、改进、修复和依赖变化，再打标签发布。')
    return m.group(1).strip()


def previous_tag(tag):
    tags = [t for t in git('tag', '--list', 'v*', '--sort=-v:refname').split() if t != tag]
    ver = lambda t: tuple(int(x) for x in re.findall(r'\d+', t))
    older = [t for t in tags if ver(t) < ver(tag)]
    return older[0] if older else None


def deps_at(ref, name):
    """某个版本的依赖：pyproject 里声明的范围，uv.lock 里锁定的版本（不含本项目自己）。"""
    try:
        proj = tomllib.loads(git('show', f'{ref}:pyproject.toml'))['project']
    except subprocess.CalledProcessError:
        return {}, {}
    declared = {}
    for group, items in [('', proj.get('dependencies', []))] + list(proj.get('optional-dependencies', {}).items()):
        for d in items:
            key = re.split(r'[<>=!~\[; ]', d, maxsplit=1)[0].lower()
            declared[(group, key)] = d
    locked = {}
    try:
        lock = tomllib.loads(git('show', f'{ref}:uv.lock'))
        own = {name, proj.get('name', '').lower(), 'cutaudio', 'cutaudiobook'}
        locked = {p['name']: p.get('version', '') for p in lock.get('package', []) if p['name'] not in own}
    except (subprocess.CalledProcessError, tomllib.TOMLDecodeError):
        pass
    return declared, locked


def deps_section(prev, tag):
    if not prev:
        return '（没有上一个版本可比）'
    d0, l0 = deps_at(prev, '')
    d1, l1 = deps_at(tag, '')
    lines = []
    for k in sorted(set(d0) | set(d1)):
        g = f'（{k[0]}）' if k[0] else ''
        if k not in d0:
            lines.append(f'- 新增依赖{g}：`{d1[k]}`')
        elif k not in d1:
            lines.append(f'- 去掉依赖{g}：`{d0[k]}`')
        elif d0[k] != d1[k]:
            lines.append(f'- 依赖范围{g}：`{d0[k]}` → `{d1[k]}`')
    for n in sorted(set(l0) | set(l1)):
        a, b = l0.get(n), l1.get(n)
        if a != b:
            lines.append(f'- 锁定版本 `{n}`：{a or "（无）"} → {b or "（去掉）"}')
    return '\n'.join(lines) if lines else f'和 {prev} 相比，第三方依赖、锁定版本都没有变化。'


def main():
    tag = sys.argv[1]
    version = tag.lstrip('v')
    prev = sys.argv[2] if len(sys.argv) > 2 else previous_tag(tag)
    body = [changelog_section(version), '', f'### 依赖变化（自动对比{f" {prev}" if prev else ""}）', '', deps_section(prev, tag)]
    if prev:
        log = git('log', '--format=- %s', f'{prev}..{tag}').strip()
        body += ['', f'### 全部提交（{prev}..{tag}）', '', log or '（无）']
        body += ['', f'完整对比：https://github.com/foodsaid/cutaudio/compare/{prev}...{tag}']
    if tuple(int(x) for x in re.findall(r'\d+', version)[:3]) >= (0, 4, 0):        # 0.4.0 起发到 PyPI
        body += ['', f'安装：`uv tool install --python 3.13 "cutaudiobook[gpu]=={version}"` 或 `pip install "cutaudiobook[gpu]=={version}"`'
                 '（没有 NVIDIA 显卡就去掉 `[gpu]`），命令是 `cutaudio` / `ca`。']
    else:
        body += ['', '这个版本只在 GitHub 发布：安装包在下面的附件里；从 0.4.0 起可以 `pip install cutaudiobook`。']
    print('\n'.join(body))


if __name__ == '__main__':
    main()
