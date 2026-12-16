"""代码和数据隔离：仓库里不能混进音频、个人数据、本机路径、真实作品名。开源前这是底线。"""
import re
import subprocess
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent


def tracked():
    try:
        out = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, capture_output=True, check=True).stdout
    except Exception:
        pytest.skip('不在 git 仓库里')
    return [f for f in out.decode('utf-8').split('\0') if f]      # -z：中文文件名不会被转义成 \344\275…


def test_no_data_or_media_tracked():
    bad = [f for f in tracked() if f.startswith('data/') or
           re.search(r'\.(m4a|m4b|mp3|aac|flac|opus|ogg|wav|wma|npy|npz|jpg|jpeg|png)$', f, re.I) or
           (f != 'uv.lock' and (ROOT / f).stat().st_size > 300_000)]
    assert not bad, f'这些文件不应进仓库：{bad}'


def test_no_personal_paths_or_secrets():
    pat = re.compile(r'/home/[a-z0-9_]+/|/Users/[A-Za-z0-9_]+/|[A-Za-z]:\\\\Users\\\\|[\w.+-]+@(gmail|qq|163|outlook|hotmail)\.com'
                     r'|gh[pous]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}')
    hits = []
    for f in tracked():
        if f == 'tests/test_repo_hygiene.py':
            continue
        try:
            text = (ROOT / f).read_text(encoding='utf-8')
        except UnicodeDecodeError:
            hits.append(f'{f}: 不是文本文件')
            continue
        hits += [f'{f}: {m.group(0)}' for m in pat.finditer(text)]
    assert not hits, f'疑似个人信息或密钥：{hits}'


def test_gitignore_keeps_data_out():
    lines = (ROOT / '.gitignore').read_text(encoding='utf-8').split()
    assert 'data/' in lines


# 书名号里只许出现虚构的示例书名：真实作品的书名、作者、演播者不进仓库（测试、文档、注释都一样）。
# 需要新的示例时用明显虚构的名字（示例书、某作者、某主播……），并加到这里。
PLACEHOLDER_TITLES = {'示例书', '某某', '另一本书', '新故事', '续作', '下一部', '书名',
                      '示列书',      # 示例书被语音识别念错的样子
                      '某主播',      # 平台片头里“演播《某主播》”的写法
                      '示例书Ⅰ初卷', '示例书Ⅱ续卷'}   # 分卷的书：书名号里书名后面还跟着卷名


def test_only_placeholder_book_titles():
    hits = []
    for f in tracked():
        try:
            text = (ROOT / f).read_text(encoding='utf-8')
        except UnicodeDecodeError:
            continue
        for m in re.finditer(r'《([^》\n]{1,40})》', text):
            t = m.group(1)
            if re.fullmatch(r'[\w·：: ]+', t) and t not in PLACEHOLDER_TITLES:
                hits.append(f'{f}: 《{t}》')
    assert not hits, f'疑似真实作品名，请换成虚构的示例：{hits}'


def test_ffmpeg_only_via_run_ff():
    """所有外部命令都经 common.run_ff 调用（它保证 -nostdin），别处不得直接用 subprocess / os.system。"""
    hits = []
    for f in tracked():
        if f.startswith('cutaudio/') and f.endswith('.py') and f != 'cutaudio/common.py':
            text = (ROOT / f).read_text(encoding='utf-8')
            hits += [f'{f}: {m.group(0)}' for m in re.finditer(r'subprocess\.\w+|os\.system|os\.popen', text)]
    assert not hits, f'请改用 common.run_ff：{hits}'
