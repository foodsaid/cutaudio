"""改了版本号就要写更新日志：CHANGELOG.md 里必须有当前版本那一节（发布流程用它当 Release 说明，没写不让发布）。"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_current_version_has_changelog_entry():
    version = re.search(r'^version = "([^"]+)"', (ROOT / 'pyproject.toml').read_text(encoding='utf-8'), re.M).group(1)   # 3.10 没有 tomllib
    text = (ROOT / 'CHANGELOG.md').read_text(encoding='utf-8')
    m = re.search(rf'^## {re.escape(version)}\b.*?$(.*?)(?=^## |\Z)', text, re.M | re.S)
    assert m and m.group(1).strip(), f'CHANGELOG.md 里还没写 {version} 这一节'
    assert re.search(r'依赖', m.group(1)), f'{version} 这一节要写依赖有没有变化（没变也写“无变化”）'
