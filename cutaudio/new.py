"""新书登记：cutaudio new books/书的文件夹 —— 按文件夹名和 Audiobookshelf 元数据生成 configs/书名.yaml。"""
import os, re, json

FMT = re.compile(r'^(aac|m4a|m4b|mp3|flac|opus|ogg|wav|\d+\s*kbps|完结|全集|有声小说|有声书|精品|广播剧)$', re.I)


def guess_from_name(folder):
    """从文件夹名猜书名、作者、演播、年份。

    认得的写法：书名.作者.演播XX.2020.AAC.96kbps、书名 - 作者 - 演播XX - 2019、有声小说-书名-作者著-XX演播-M4A"""
    parts = [p.strip() for p in re.split(r'\s*[.\-_]\s*|\s+-\s+', folder) if p.strip()]
    parts = [p for p in parts if not FMT.match(p)]
    info = dict(title=None, author=None, narrator=None, year=None)
    rest = []
    for p in parts:
        if re.fullmatch(r'(19|20)\d\d', p) and not info['year']:
            info['year'] = int(p)
        elif '演播' in p and not info['narrator']:
            n = re.sub(r'^演播', '', p, count=1)
            n = re.sub(r'演播$', '', n)
            info['narrator'] = re.sub(r'领衔$', '', n) or p
        elif p.endswith('著') and not info['author']:
            info['author'] = p[:-1]
        elif re.match(r'(作者|著者)[:：]?\S', p) and not info['author']:
            info['author'] = re.sub(r'^(作者|著者)[:：]?', '', p)
        elif p in ('完结', '全集', '完本', '精品', '已完结'):
            continue
        else:
            rest.append(p)
    if rest:
        info['title'] = rest.pop(0)
    if rest and not info['author']:
        info['author'] = rest.pop(0)
    # “书名-作者-演播-格式”：作者后面紧跟的中文短名多半是演播（不带“演播”二字的写法）
    if rest and not info['narrator'] and re.fullmatch(r'[\u4e00-\u9fff·&＆、]{2,12}', rest[0]):
        info['narrator'] = rest.pop(0)
    return info


def read_abs_metadata(folder):
    """Audiobookshelf 的 metadata.json / metadata.abs（有就用，比文件夹名可靠）。"""
    info = {}
    p = os.path.join(folder, 'metadata.json')
    if os.path.exists(p):
        try:
            with open(p, encoding='utf-8') as f:
                m = json.load(f)
            info = dict(title=m.get('title'), author=(m.get('authors') or [None])[0],
                        narrator=(m.get('narrators') or [None])[0], year=m.get('publishedYear'))
        except (ValueError, OSError):
            pass
    p = os.path.join(folder, 'metadata.abs')
    if os.path.exists(p):
        with open(p, encoding='utf-8', errors='replace') as f:
            kv = dict(line.rstrip('\n').split('=', 1) for line in f if '=' in line and not line.startswith(('[', ';')))
        info['title'] = info.get('title') or kv.get('title')
        info['author'] = info.get('author') or kv.get('authors', '').split(',')[0] or None
        info['narrator'] = info.get('narrator') or kv.get('narrators', '').split(',')[0] or None
        info['year'] = info.get('year') or kv.get('publishedYear')
    if info.get('narrator'):
        info['narrator'] = re.sub(r'(领衔|演播|等)$', '', str(info['narrator'])) or info['narrator']
    if info.get('year'):
        try:
            info['year'] = int(str(info['year'])[:4])
        except ValueError:
            info['year'] = None
    return {k: v for k, v in info.items() if v}


TEMPLATE = '''# 由 cutaudio new 生成，请核对 book 一行；其余选项按需打开（行首去掉 #）。
input: {input}
book: {{title: {title}, author: {author}, narrator: {narrator}, year: {year}}}
# 成品默认“逐个修剪”：和原始文件一一对应、文件名不变、不转码，只剪掉每个文件的开头、结尾
# output_mode: merge            # 去掉行首 # ：改成合并成 m4b 分卷（放在 output/书名/合并/）
parts: {parts}                  # 合并时的分卷数：1~20（1 = 整本合成一个文件），或 auto（约 35 小时一卷）
export_episodes: {episodes}       # 合并时另外导出剪好的逐集文件到 output/书名/合并/逐集/
llm: {{enabled: true}}           # 规则定不了的主播插话交给本机 Ollama 里的 Qwen 判断（离线）；用单模型 Qwen3-ASR 时不需要
# announcement: cut            # 去掉行首 # ：连“第N集/章/回/话/节/篇/段（+标题）”报幕也剪掉，直接从正文开始（默认保留报幕）
# exclude: [736, 998]          # 不放进成品的集（文件编号），如混进来的别的书
# swap: [[957, 958]]           # 顺序颠倒、要对调的两集
# tail_window: 400              # 集尾口播广告很长时加大（秒）
# platform_words: [某听书平台]    # 主播口播里会提到的平台/App 名
# chat_words: [粉丝团名]          # 这位主播专用的口头语
# keep_untouched: [片花, 预告, 主题曲, 片尾曲, BGM]   # 标题含这些词的集原样保留
'''


INHERIT = ('platform_words', 'chat_words', 'tail_window', 'head_listen', 'tail_listen', 'trim_tail_sfx')


def same_narrator_settings(cfg_dir, narrator):
    """同一位演播者以前的书配过的口播相关设置（平台名、口头语、窗口长度），新书直接沿用。"""
    import yaml
    if not narrator or not os.path.isdir(cfg_dir):
        return None, {}
    key = re.sub(r'\s', '', narrator)
    for fn in sorted(os.listdir(cfg_dir)):
        if not fn.endswith('.yaml'):
            continue
        try:
            with open(os.path.join(cfg_dir, fn), encoding='utf-8') as f:
                c = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError):
            continue
        other = re.sub(r'\s', '', str((c.get('book') or {}).get('narrator') or ''))
        if other and (other in key or key in other):
            got = {k: c[k] for k in INHERIT if k in c}
            if got:
                return fn, got
    return None, {}


def yq(v):
    return 'null' if v in (None, '') else json.dumps(str(v), ensure_ascii=False) if not isinstance(v, int) else str(v)


NAME_SEP = re.compile(r'\s*[/、,，&＆]\s*')


def merge_book_info(folder, meta):
    """文件夹名和 metadata 合起来。metadata 常把演播也塞进作者（“某作者/某主播/另一主播”），
    演播又只写了第一位；这时作者去掉演播的名字，演播以列得更全的那一方为准。"""
    info = dict(folder)
    info.update(meta)
    narr = [n for n in NAME_SEP.split(str(info.get('narrator') or '')) if n]
    fnarr = [n for n in NAME_SEP.split(str(folder.get('narrator') or '')) if n]
    if len(fnarr) > len(narr) and set(narr) <= set(fnarr):
        info['narrator'], narr = folder['narrator'], fnarr
    names = [n for n in NAME_SEP.split(str(info.get('author') or '')) if n]
    if len(names) > 1:
        keep = [n for n in names if n not in set(narr) | set(fnarr)]
        info['author'] = '、'.join(keep) if keep else names[0]
    return info


def locate(book_dir):
    """书的文件夹 -> (绝对路径, 数据目录, 配置文件路径, 认出的书目信息)。"""
    book_dir = os.path.abspath(book_dir.rstrip('/\\'))
    if not os.path.isdir(book_dir):
        raise SystemExit(f'找不到文件夹：{book_dir}')
    parent = os.path.dirname(book_dir)
    root = os.path.dirname(parent) if os.path.basename(parent) == 'books' else os.getcwd()
    info = merge_book_info(guess_from_name(os.path.basename(book_dir)), read_abs_metadata(book_dir))
    info['title'] = info.get('title') or os.path.basename(book_dir)
    from .common import safe_name
    name = safe_name(info['title']) or safe_name(os.path.basename(book_dir)) or 'book'
    return book_dir, root, os.path.join(root, 'configs', f'{name}.yaml'), info


def run_new(book_dir, parts='auto', episodes=False, force=False, hint=True):
    book_dir, root, cfg_path, info = locate(book_dir)
    title = info['title']
    if os.path.exists(cfg_path) and not force:
        raise SystemExit(f'配置已存在：{cfg_path}\n（确认要重新生成就加 --force）')
    rel = os.path.relpath(book_dir, root).replace(os.sep, '/')     # 配置里一律写正斜杠：Windows 的反斜杠在 YAML 双引号里是转义符
    os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
    src, inherited = same_narrator_settings(os.path.dirname(cfg_path), info.get('narrator'))
    text = TEMPLATE.format(input=yq(rel), title=yq(title), author=yq(info.get('author')),
                           narrator=yq(info.get('narrator')), year=yq(info.get('year')),
                           parts=parts, episodes='true' if episodes else 'false')
    if inherited:
        import yaml
        text += f'# 以下沿用同一演播者的配置 {src}\n' + yaml.safe_dump(inherited, allow_unicode=True, default_flow_style=None, sort_keys=False)
    import yaml
    got = yaml.safe_load(text) or {}
    if got.get('input') != rel or not isinstance(got.get('book'), dict) or str(got['book'].get('title')) != str(title):
        # 文件夹名、metadata.json 都是下载来的，不可信：生成的配置必须原样读回来，多出别的设置就是被注入了
        raise SystemExit(f'书名或文件夹名里有无法写进配置的字符，请改个简单的文件夹名再登记：{book_dir}')
    with open(cfg_path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'已生成 {cfg_path}')
    if inherited:
        print(f"  沿用同一演播者的设置（{src}）：{'、'.join(inherited)}")
    print(f"  书名 {title} / 作者 {info.get('author') or '?'} / 演播 {info.get('narrator') or '?'} / 年份 {info.get('year') or '?'}")
    if hint:
        print(f'  下一步：cutaudio run {os.path.relpath(cfg_path, os.getcwd())}')
    return cfg_path
