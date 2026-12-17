"""公共工具：配置、路径、集数解析、指纹与安静点。"""
import contextlib, io, os, re, json, hashlib, sys, threading
import numpy as np
import yaml

SR = 16000          # 分析用采样率
FPS = 20            # 指纹帧率（每帧 50ms）
HOP, WIN = SR // FPS, 2048
AUDIO_EXT = ('.m4a', '.m4b', '.mp3', '.aac', '.mp4', '.flac', '.opus', '.ogg', '.wav', '.wma')

DEFAULTS = dict(
    input=None, output=None, work=None,
    book=dict(title=None, author=None, narrator=None, year=None),
    output_mode='trim',           # trim：逐个修剪（默认，成品和原始文件同名、不转码）；merge：合并成 m4b 分卷
    parts='auto',                 # merge 时的分卷数：auto 或 1~20
    hours_per_part=35,            # auto 时每卷目标小时数
    announcement='keep',          # keep：每集从“第N集(+标题)”开口处开始，前面的片头、插话剪掉；cut：报幕也剪掉，直接从正文开始
    remove_announcement=None,     # 旧写法：true 等同 announcement: cut；false = 只剪片头、不找报幕
    trim_tail_sfx=True,           # 片尾前的过场音效一并剪掉
    keep_untouched=['片花', '预告', '主题曲', '片尾曲', 'BGM'],  # 标题含这些词的集不做任何剪切
    head_window=75, tail_window=90,   # 每集首/尾参与分析的秒数
    head_listen=420, tail_listen=900,  # 没听到报幕 / 片尾前插话很长时，最多往后/往前听多少秒
    platform_words=[],            # 听书平台/App 的名字，主播口播里常出现，出现即视为主播插话
    chat_words=[],                # 本书主播专用的口头语（如粉丝团名），出现即视为主播插话
    export_episodes=False,        # 另外导出逐集文件（重命名+剪切后）
    exclude=[],                   # 不放进成品的集（文件编号），如混进来的别的书、预告：[736, 998]
    swap=[],                      # 顺序颠倒、要对调的两集（文件编号）：[[957, 958]]
    check_all=False,              # 没有固定片头片尾的大书默认先抽约 100 集听，都不用剪就不再逐集听；true = 每集都听
    integrity_ok=[],              # 集数核对报了、但确认没问题的集（不再提醒）
    keep_windows=False,           # auto 做完后保留 work/书名/win（每集首尾窗口，十几 GB）；默认清掉，需要时自动重新生成
    chapter_title='第{num}集 {title}',
    episode_filename='{num} {title}',
    target_bitrate='auto',        # 混合编码需要统一时的码率（kbps）
    # screen_model：先用快模型过一遍、有疑问的集再用 model 复查（auto = 本机有 large-v3-turbo 就用；'' 关闭）
    # threads：同时精修几集（显卡识别时别的线程做解码、规则判断、等大模型）
    # batched：实验性的批量识别（约快 1.4 倍，但断句不同，“开场白说完处”常认不出来），默认关闭
    # engine：auto = 装了 Qwen3-ASR（pip install cutaudiobook[qwen]）又有显卡就只用它一个模型，否则用 Whisper；也可写死 qwen / whisper
    # qwen_model / batch：单模型用哪个、一批送几段（显存不够调小）
    asr=dict(engine='auto', qwen_model='Qwen/Qwen3-ASR-1.7B', batch=24, model='large-v3', device='cuda', compute_type='float16', screen_model='auto', threads=2, batched=False),
    # api：ollama（默认，/api/chat）或 openai（OpenAI 兼容接口：llama.cpp server、LM Studio、vLLM 等）；
    # api_key_env：需要密钥时写环境变量的名字（密钥本身不写进配置）
    llm=dict(enabled=False, api='ollama', model='qwen3.5:9b', url='http://localhost:11434', max_cut=900, api_key_env=None),
)


def merge_mode(cfg):
    """成品是不是合并成 m4b：配置写了 output_mode: merge、这次加了 --merge / --parts，或要导出逐集文件。"""
    return bool(cfg.get('_merge')) or cfg.get('output_mode') == 'merge' or bool(cfg.get('export_episodes'))


def data_root():
    """数据目录：环境变量 CUTAUDIO_DATA，没设就是 ~/cutaudio-data。"""
    return os.path.abspath(os.path.expanduser(os.environ.get('CUTAUDIO_DATA') or '~/cutaudio-data'))


def resolve_target(arg, want='any'):
    """命令行给的书文件夹/配置文件 -> 实际存在的路径。不必先 cd 到数据目录：
    原样找不到时，再到数据目录、其下 books/、configs/ 里找；只写书名开头也行（只能唯一对上一本）。
    want: 'dir' 只要书文件夹，'config' 只要配置文件，'any' 都行。"""
    arg = os.path.expanduser(arg.strip().rstrip('/\\'))
    ok = {'dir': os.path.isdir, 'config': os.path.isfile}.get(want, os.path.exists)
    if ok(arg):
        return os.path.normpath(arg)
    root = data_root()
    tries = [arg] if os.path.isabs(arg) else [os.path.join(root, arg), os.path.join(root, 'books', arg),
                                              os.path.join(root, 'configs', arg), os.path.join(root, 'configs', arg + '.yaml')]
    for p in tries:
        if ok(p):
            return os.path.normpath(p)          # Windows 上 books/书名 拼出来是正反斜杠混着的
    base = os.path.basename(arg)
    pools = {'dir': ['books'], 'config': ['configs']}.get(want, ['books', 'configs'])
    found = []
    for sub in pools:
        d = os.path.join(root, sub)
        if os.path.isdir(d):
            found += [os.path.join(d, n) for n in sorted(os.listdir(d))
                      if n.startswith(base) and ok(os.path.join(d, n)) and (sub == 'books' or n.endswith('.yaml'))]
    # 书名开头同时对上书文件夹和配置时，取书文件夹
    books = [p for p in found if os.path.isdir(p)]
    found = books if want != 'config' and books else found
    if len(found) == 1:
        return os.path.normpath(found[0])
    msg = [f'找不到：{arg}']
    if len(found) > 1:
        msg += ['对上了好几个，请写得更完整：'] + [f'  {os.path.relpath(p, root)}' for p in found]
    else:
        msg.append(f'（已在当前目录和数据目录 {root} 里找过）')
        bd = os.path.join(root, 'books')
        if os.path.isdir(bd):
            names = sorted(n for n in os.listdir(bd) if os.path.isdir(os.path.join(bd, n)))
            if names:
                msg += ['数据目录 books/ 里现有：'] + [f'  {n}' for n in names]
    raise SystemExit('\n'.join(msg))


def load_config(path):
    cfg = json.loads(json.dumps(DEFAULTS))
    with open(path, encoding='utf-8') as f:
        user = yaml.safe_load(f) or {}
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    base = os.path.dirname(os.path.abspath(path))
    root = os.path.dirname(base)
    for k in ('input', 'output', 'work'):
        if cfg[k] and not os.path.isabs(cfg[k]):
            cfg[k] = os.path.normpath(os.path.join(root, cfg[k]))
    name = os.path.splitext(os.path.basename(path))[0]
    cfg['name'] = name
    cfg['output'] = cfg['output'] or os.path.join(root, 'output', name)
    cfg['work'] = cfg['work'] or os.path.join(root, 'work', name)
    check_dirs(cfg)
    os.makedirs(cfg['work'], exist_ok=True)
    relocate(cfg, root)
    if cfg['llm']['enabled'] and cfg['llm']['enabled'] != 'always':
        from .asr import use_qwen
        if use_qwen(cfg):                # 单模型：听得准，规则就能定，不再问大模型（llm.enabled: always 照旧问）
            cfg['llm']['enabled'] = False
    return cfg


def inside(path, root):
    """path 是不是 root 本身或在 root 里面（按真实路径比，链接、.. 都展开）。"""
    p, r = os.path.normcase(os.path.realpath(path)), os.path.normcase(os.path.realpath(root))
    return p == r or p.startswith(r.rstrip(os.sep) + os.sep)


def check_dirs(cfg):
    """原始文件只读：成品目录、工作目录不能和原书目录重叠（写错了，或者配置被改过），否则成品可能覆盖原始文件、
    清理旧成品时可能删到原始文件。"""
    src = cfg.get('input')
    if not src:
        return
    for k, name in (('output', '成品目录 output'), ('work', '工作目录 work')):
        d = cfg.get(k)
        if d and (inside(d, src) or inside(src, d)):
            raise SystemExit(f'配置有误：{name}（{d}）和原书目录 input（{src}）重叠了。\n'
                             f'成品会覆盖或删掉原始文件，已停下。请把 {k} 改到原书目录以外（或删掉这一行用默认位置）。')


def _swap_root(o, old, new):
    if isinstance(o, str):
        return new + o[len(old):] if o == old or o.startswith(old + os.sep) else o
    if isinstance(o, list):
        return [_swap_root(v, old, new) for v in o]
    if isinstance(o, dict):
        return {k: _swap_root(v, old, new) for k, v in o.items()}
    return o


def relocate(cfg, root):
    """数据目录整个搬了家（或改了名）时，把缓存里记的旧路径改成新路径，不必重新扫描。

    每本书的工作目录里有个 .root 文件，记着上次运行时数据目录在哪；和现在不一样就说明搬过。"""
    mark = os.path.join(cfg['work'], '.root')
    old = None
    if os.path.exists(mark):
        with open(mark, encoding='utf-8') as f:
            old = f.read().strip()
    if old == root:
        return False
    if old:
        for fn in ('scan.json', 'outputs.json', 'trim_outputs.json'):
            p = os.path.join(cfg['work'], fn)
            if os.path.exists(p):
                jdump(_swap_root(jload(p), old, root), p)
        print(f'数据目录从 {old} 搬到了 {root}，已更新缓存里的路径')
    with open(mark, 'w', encoding='utf-8') as f:
        f.write(root)
    return bool(old)


def wpath(cfg, *p):
    d = os.path.join(cfg['work'], *p[:-1])
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, p[-1])


def md5(b):
    """只当缓存键、内容指纹用，不做安全用途。"""
    return hashlib.md5(b, usedforsecurity=False)


def src_key(path):
    return md5(os.path.basename(path).encode()).hexdigest()[:10]


CN = {c: i for i, c in enumerate('零一二三四五六七八九')}
CN.update({'两': 2, '兩': 2, '〇': 0})


def cn2int(s):
    if s.isdigit():
        return int(s)
    total, cur, seen = 0, 0, False
    for ch in s:
        if ch in CN:
            cur = cur * 10 + CN[ch] if not seen and cur and all(u not in s for u in '十百千') else CN[ch]
        elif ch in '十百千':
            unit = {'十': 10, '百': 100, '千': 1000}[ch]
            total += (cur or 1) * unit
            cur = 0
            seen = True
    return total + cur


# 分段的叫法：第N集 / 章 / 回 / 话 / 节 / 篇 / 段（繁体也认）
EP_UNIT = '集章回话話节節篇段'
# 念出来的报幕里“集”常被语音识别听成这些字
EP_UNIT_HEARD = EP_UNIT + '斤页期级級季即籍辑輯急及吉极極几幾题題'
NUM_RE = re.compile(rf'第\s*(?:([0-9]+|[零〇一二两兩三四五六七八九十百千]+)\s*[{EP_UNIT}期]|([0-9]{{2,5}})(?=\s|$))')


# 标题括号里的推广语：“（搜新书《某某》，订阅，好评抽会员）”“（更新晚了，抱歉）”之类，出现任一词就整段去掉。
# “（一）”“（大结局）”“（2）”这类属于标题本身，保留。
TITLE_AD_KW = ('搜|新书|订阅|好评|会员|认准|工作室|演播|主播|更新|抱歉|请假|断更|加更|月票|推荐票|打赏|点赞|五星|'
               '关注|收藏|抽奖|福利|粉丝|上架|主页|VIP|vip|三部曲|完整版|免费听|收听|'
               # 主播和听众说的话：致谢、请假、闲聊
               '感谢|谢谢|看官|鞠躬|大家|小伙伴|爱你们|么么哒|亲亲|抱抱|催更|补更|播放量|麦克风|发布时间|'
               '[0-9一二三四五六七八九十两]+更|^[（(【\\[〔]\\s*[）)】\\]〕]$')   # “第三更”“两更”；空括号
# 不带括号的引导语：“…歌词在置顶评论”“链接见顶置留言”，从这里起到结尾都去掉
TITLE_AD_TAIL = re.compile(r'(?:歌词|链接|地址|下载)?[在见看]?(?:置顶|顶置)(?:评论|留言).*$')
_BRACKETS = (('（', '）'), ('(', ')'), ('【', '】'), ('[', ']'), ('〔', '〕'))


def clean_title(title, extra_words=()):
    """去掉标题里带推广语的括号段；末尾没闭合的普通括号（文件名被截断）补上右括号。"""
    kw = re.compile(TITLE_AD_KW + ''.join('|' + re.escape(str(w).strip()) for w in extra_words if str(w).strip()))
    s = TITLE_AD_TAIL.sub('', title)
    for a, b in _BRACKETS:
        s = re.sub(re.escape(a) + '[^' + re.escape(a + b) + ']*(?:' + re.escape(b) + '|$)',
                   lambda m: ' ' if kw.search(m.group()) else m.group(), s)
        if a in s and b not in s[s.rfind(a):]:
            s = s.rstrip() + b
    s = re.sub(r'^[\s\-_.·:：,，]+|[\s\-_.·:：,，]+$', '', s)
    return re.sub(r'\s+', ' ', s)


def unwrap(s):
    """整个标题就是一段括号（“（遇到某人）”）时去掉括号。"""
    m = re.fullmatch(r'[（(【\[〔]([^（）()【】\[\]〔〕]+)[）)】\]〕]', s.strip())
    return m.group(1).strip() if m else s


def parse_episode(name, book_title=None):
    """从文件名/章节名解析 (集数, 干净标题)。"""
    s = os.path.splitext(name)[0] if name.lower().endswith(AUDIO_EXT) else name
    s = s.strip()
    num = None
    m = NUM_RE.search(s)
    if m:
        num = cn2int(m.group(1) or m.group(2))
        s = (s[:m.start()] + ' ' + s[m.end():])
    if book_title:
        bt = re.escape(book_title)
        m = re.search(r'[《「]' + bt + r'([^》」]+)[》」]', s)
        if m:
            # 分卷的书：“《示例书Ⅰ初卷》”只去掉书名和书名号，卷名留在标题里
            s = s[:m.start()] + ' ' + m.group(1).strip() + ' ' + s[m.end():]
        else:
            s = re.sub(r'[《「]?' + bt + r'[》」]?', ' ', s, count=1)
    if num is None:
        # 没有“第N集”：开头的数字（“012 古庙”“书名 012 古庙”），或前后都是空格/分隔符的 2~5 位数字
        m = re.match(r'^\s*(\d{1,5})(?!\d)[\s._\-、]*', s)
        if m:
            num = int(m.group(1))
            s = s[m.end():]
            # “0012.书名012”：流水号后又重复了一遍集数
            s = re.sub(r'^\s*0*' + str(num) + r'(?!\d)', ' ', s)
        else:
            m = re.search(r'(?:^|[\s._\-])(\d{2,5})(?=[\s._\-]|$)', s)
            if m:
                num = int(m.group(1))
                s = s[:m.start()] + ' ' + s[m.end():]
    return num, clean_title(s)


def safe_name(s):
    """能当文件名用：去掉路径分隔符、Windows 不允许的字符和控制字符（书名、标题都来自下载来的文件，不可信）。"""
    return re.sub(r'[\\/:*?"<>|\x00-\x1f\x7f]', '_', str(s)).strip().rstrip('.')


# ---------- 指纹 ----------
_fr = np.fft.rfftfreq(WIN, 1 / SR)
_edges = np.geomspace(300, 3400, 18)
_M = np.array([((_fr >= a) & (_fr < b)).astype(np.float32) for a, b in zip(_edges[:-1], _edges[1:])])
_w = np.hanning(WIN).astype(np.float32)


PH = 4                 # 每个 50ms 帧内的相位数（细分辨率 12.5ms）
FHOP = HOP // PH
FFPS = FPS * PH


def fine_bits(x):
    """x: float32 16k 单声道 -> (细帧数,16) 布尔指纹；取 [r::PH] 即相位 r 的 50ms 指纹。"""
    if len(x) < WIN + FHOP * PH:
        return np.zeros((0, 16), bool)
    fr = np.lib.stride_tricks.sliding_window_view(x, WIN)[::FHOP]
    out = []
    for i in range(0, len(fr), 8000):
        P = np.abs(np.fft.rfft(fr[i:i + 8000] * _w, axis=1)) ** 2
        out.append(np.log(P @ _M.T + 1e-10).astype(np.float32))
    L = np.concatenate(out)
    d = L[:, 1:] - L[:, :-1]
    return (d[PH:] - d[:-PH]) > 0


def quiet_point(x, lo, hi, sr=SR):
    """x 内 [lo,hi] 秒范围最安静的 20ms 的中心时间与电平(dB)。"""
    lo = max(0.0, lo)
    hi = min(len(x) / sr, hi)
    s = x[int(lo * sr):int(hi * sr)]
    w = sr // 50
    if len(s) < w:
        return lo, 0.0
    e = (s[:len(s) // w * w].reshape(-1, w).astype(np.float32) ** 2).mean(1)
    k = int(np.argmin(e))
    return lo + (k + .5) * w / sr, float(10 * np.log10(e[k] + 1e-10))


# ---------- 本机大模型（Ollama） ----------

def http_open(req, timeout):
    """直连，不走系统代理：urllib 默认读 http_proxy，没设 no_proxy 时（WSL2、公司网络常见）发给 localhost 的请求
    也会经过代理——转写文字就被发到了代理服务器上，代理不转内网地址时还会被误报成“连不上本机 Ollama”。
    地址是本机的一律直连；明确写了远程地址的才按系统设置走（可能就需要代理才能到）。"""
    import urllib.request
    url = req if isinstance(req, str) else req.full_url
    handlers = [urllib.request.ProxyHandler({})] if llm_is_local(url) else []
    return urllib.request.build_opener(*handlers).open(req, timeout=timeout)


def llm_is_local(url):
    """大模型地址是不是本机（回环地址）。不是的话，转写文字会发到那台机器上。"""
    import ipaddress
    from urllib.parse import urlparse
    host = (urlparse(url).hostname or '').lower()
    if host == 'localhost' or host.endswith('.localhost'):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def run_ff(args, **kw):
    """运行 ffmpeg。一律加 -nostdin、不接终端输入：否则 ffmpeg 会把终端切成“不回显”来监听按键，
    多个 ffmpeg 并行时互相记错原状态，退出后终端就再也看不到输入的字。"""
    import subprocess
    import imageio_ffmpeg
    return subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', *args], stdin=subprocess.DEVNULL, **kw)


def pool(n):
    """进程池。用 forkserver 起子进程，不直接 fork 当前进程：当前进程里已有语音检测、numpy 等的线程，
    直接 fork 时子进程可能继承一把永远不会释放的锁而卡死（Python 3.12 起会警告，3.14 起默认就是 forkserver）。"""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    # Windows 没有 forkserver，用 spawn（同样是新起的干净进程）
    how = 'forkserver' if 'forkserver' in mp.get_all_start_methods() else 'spawn'
    return ProcessPoolExecutor(max(1, int(n)), mp_context=mp.get_context(how))


def write_atomic(path, text):
    """先写临时文件、落盘，再整个换上去：中途断电或被杀，原文件要么是旧的完整版本，要么是新的完整版本，不会只写一半。"""
    d = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(d, f'.{os.path.basename(path)}.{os.getpid()}.{threading.get_ident()}.tmp')
    try:
        with open(tmp, 'w', encoding='utf-8', newline='') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def jdump(obj, path):
    write_atomic(path, json.dumps(obj, ensure_ascii=False, indent=1))


def jload(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def jload_cache(path, default=None):
    """读缓存类的 JSON（识别结果、精修结果……）：文件坏了（以前的版本断电时可能只写了一半）不让整本书停下，
    把坏文件改名留底（.broken），当作没有缓存重新做。"""
    if not os.path.exists(path):
        return {} if default is None else default
    try:
        return jload(path)
    except (ValueError, UnicodeDecodeError) as ex:
        bad = path + time_tag() + '.broken'
        os.replace(path, bad)
        print(f'   ! 缓存文件损坏（{type(ex).__name__}），已改名为 {os.path.basename(bad)}，这部分重新做', flush=True)
        return {} if default is None else default


def time_tag():
    import time
    return time.strftime('.%Y%m%d-%H%M%S')


# ---------- 只截当前线程打印的内容 ----------

class _ThreadOut:
    """sys.stdout 的代理：登记了缓冲区的线程，打印的内容进缓冲区；其他线程照常输出到原来的地方。"""
    def __init__(self, base):
        self.base = base
        self.local = threading.local()

    def write(self, s):
        return (getattr(self.local, 'buf', None) or self.base).write(s)

    def flush(self):
        buf = getattr(self.local, 'buf', None)
        (buf or self.base).flush()

    def __getattr__(self, k):
        return getattr(self.base, k)


_out_lock = threading.Lock()


@contextlib.contextmanager
def capture_output():
    """把当前线程打印的内容截下来（返回 StringIO）。和 contextlib.redirect_stdout 不同，不会把别的线程的输出也截走。"""
    with _out_lock:
        if not isinstance(sys.stdout, _ThreadOut):
            sys.stdout = _ThreadOut(sys.stdout)
        proxy = sys.stdout
    buf = io.StringIO()
    old = getattr(proxy.local, 'buf', None)
    proxy.local.buf = buf
    try:
        yield buf
    finally:
        proxy.local.buf = old


def load_scan(cfg, notes=True):
    """读 scan.json，并按当前规则重新清理各集标题（旧缓存里的推广语也能去掉，不必重新扫描）。
    notes=True 时再套用大模型对括号备注的判断（title_notes.json），最后去掉包住整个标题的括号。"""
    scan = jload(wpath(cfg, 'scan.json'))
    extra = list(cfg.get('platform_words') or []) + list(cfg.get('chat_words') or [])
    npath = wpath(cfg, 'title_notes.json')
    nt = (jload(npath) if os.path.exists(npath) else {}) if notes else None
    from .titles import apply_notes
    for e in scan['episodes']:
        e['title'] = clean_title(e['title'], extra)
        if nt is not None:
            e['title'] = apply_notes(e['title'], nt)
    return scan


# ---------- 一集里保留哪些部分 ----------
# plan 里每集：head_cut（正文起点）、tail_cut（正文终点）、cuts（中间剪掉的段，[[起, 止], ...]），都是原音频本集内的秒数。
# “播放时间”是成品里这一章的播放位置，等于把保留的各段首尾相接后的时间。

def kept_segs(p):
    """这一集保留的各段（原音频时间）。"""
    segs, a = [], p['head_cut']
    for c0, c1 in sorted(p.get('cuts') or []):
        if c1 <= a or c0 >= p['tail_cut']:
            continue
        if c0 > a:
            segs.append((a, c0))
        a = max(a, c1)
    if p['tail_cut'] > a:
        segs.append((a, p['tail_cut']))
    return segs


def kept_len(p):
    return sum(b - a for a, b in kept_segs(p))


def play_to_src(p, t, after=False):
    """播放时间 -> 原音频时间。正好落在剪口上时，after=False 取剪口前那段的末尾，True 取剪口后那段的开头。"""
    segs = kept_segs(p)
    if not segs:
        return p['head_cut']
    acc = 0.0
    for k, (a, b) in enumerate(segs):
        n = b - a
        if t < acc + n or (t == acc + n and (not after or k == len(segs) - 1)):
            return a + max(0.0, t - acc)
        acc += n
    return segs[-1][1]


def src_to_play(p, s):
    """原音频时间 -> 播放时间；这一刻已被剪掉时返回 None。"""
    acc = 0.0
    for a, b in kept_segs(p):
        if a <= s <= b:
            return acc + s - a
        acc += b - a
    return None


# ---------- 同一本书同时只能有一个命令在改 ----------

class BookBusy(Exception):
    """这本书正被另一个命令处理（比如 ca ui 开着时又运行了 ca auto）。"""


_held = {}                      # 本进程已持有的锁：路径 -> [文件, 次数]（同一进程里嵌套调用不算冲突）
_held_lock = threading.Lock()


def _try_lock(f):
    if sys.platform == 'win32':
        import msvcrt
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(f):
    try:
        if sys.platform == 'win32':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


@contextlib.contextmanager
def book_lock(cfg, what):
    """work/书名/.lock：同一本书同时只让一个命令写 plan.json、人工修正.csv、成品。拿不到就抛 BookBusy，不等。
    用的是操作系统的文件锁：进程退出（包括被杀）时自动释放，不会留下“死锁”。"""
    path = os.path.join(cfg['work'], '.lock')
    with _held_lock:
        if path in _held:
            _held[path][1] += 1
            mine = True
        else:
            mine = False
    if mine:
        try:
            yield
        finally:
            with _held_lock:
                _held[path][1] -= 1
        return
    os.makedirs(cfg['work'], exist_ok=True)
    f = open(path, 'a+', encoding='utf-8')
    try:
        _try_lock(f)
    except OSError:
        who = ''
        try:
            with open(path, encoding='utf-8') as r:
                who = r.read().strip()
        except OSError:
            pass
        f.close()
        raise BookBusy(f"《{cfg['name']}》正在被另一个命令处理" + (f'（{who}）' if who else '') + '，等它做完再运行')
    try:
        if sys.platform != 'win32':          # Windows 锁住的字节别的进程读不了，就不写说明了
            f.seek(0)
            f.truncate()
            f.write(f'进程 {os.getpid()}，{what}，{time_tag()[1:]} 开始')
            f.flush()
        with _held_lock:
            _held[path] = [f, 1]
        yield
    finally:
        with _held_lock:
            _held.pop(path, None)
        _unlock(f)
        f.close()


# ---------- 日志文件：终端看到的同时写进 work/书名/run.log ----------

class _LogTee:
    """把写到终端的内容一行一行同时记进日志（带时间）。"""
    def __init__(self, base, log, level):
        self.base, self.log, self.level, self.part = base, log, level, ''

    def write(self, s):
        n = self.base.write(s)
        self.part += s
        while '\n' in self.part:
            line, self.part = self.part.split('\n', 1)
            if line.strip():
                self.log.log(self.level, line)
        return n

    def flush(self):
        self.base.flush()

    def __getattr__(self, k):
        return getattr(self.base, k)


LOG_NAME = 'run.log'
_active_logs = []


def log_detail(text):
    """只写进日志文件、不打到终端的详细信息（比如出错时的完整 traceback）。"""
    for lg in list(_active_logs):
        lg.warning(text.rstrip())


@contextlib.contextmanager
def book_log(cfg, what):
    """这一段时间里打印到终端的内容（和报错的完整信息）同时写进 work/书名/run.log；超过 5 MB 换新文件，留 3 份旧的。
    跑了几个小时出错时，原因不会滚出屏幕就找不到了。"""
    import logging
    from logging.handlers import RotatingFileHandler
    path = os.path.join(cfg['work'], LOG_NAME)
    log = logging.getLogger(f'cutaudio.book.{id(cfg)}')
    log.propagate = False
    log.setLevel(logging.INFO)
    h = RotatingFileHandler(path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding='utf-8')
    h.setFormatter(logging.Formatter('%(asctime)s %(levelname).1s %(message)s', '%Y-%m-%d %H:%M:%S'))
    log.addHandler(h)
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _LogTee(old_out, log, logging.INFO), _LogTee(old_err, log, logging.WARNING)
    log.info(f'===== {what}（cutaudio {version()}）=====')
    _active_logs.append(log)
    try:
        yield log
    except BaseException as ex:
        if not isinstance(ex, (SystemExit, KeyboardInterrupt)):
            log.exception(f'出错：{type(ex).__name__}: {ex}')
        elif isinstance(ex, KeyboardInterrupt):
            log.warning('被中断（Ctrl+C）')
        raise
    finally:
        _active_logs.remove(log)
        sys.stdout, sys.stderr = old_out, old_err
        log.removeHandler(h)
        h.close()


def version():
    from importlib.metadata import PackageNotFoundError, version as v
    for dist in ('cutaudiobook', 'cutaudio'):      # PyPI 上的包名是 cutaudiobook
        try:
            return v(dist)
        except PackageNotFoundError:
            continue
    return '未安装版本'
