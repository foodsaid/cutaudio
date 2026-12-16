"""语音识别：载入模型（显卡/CPU、快模型）、人声检测、逐字/逐句转写、识别结果落盘缓存。
各步骤共用；按线程区分的临时状态 _S 也在这里。"""
import os, re, threading
from .common import SR


_asr = None


_asr_by = {}                 # 粗筛用的快模型等：名字 -> 模型


_lock = threading.RLock()


class _State(threading.local):
    """每个线程各自的临时状态：几集同时精修时互不干扰。"""
    fb = None          # 插话起点的后备值
    ls = None          # 最近一次集尾转写的句子
    tier = ''          # 当前用哪个识别模型：'' = 配置里的主模型；否则是粗筛模型名
    ht = ''            # 本集开头识别出的头几十个字（集数核对用：报的第几集、是不是别的书）
    ann_pre = None     # 报幕开口落在片头模板里时，开口处（本集内秒数）
    ann = None         # 本集报幕“第几集(+标题)”在本集里的起止秒（保留报幕时从这里开始）


_S = _State()


def preload_gpu_libs():
    """把 pip 装的 NVIDIA 运行库（nvidia-cublas-cu12、nvidia-cudnn-cu12）提前载入本进程。

    这些库装在 site-packages/nvidia/*/lib 下，系统默认找不到；提前载入后就不必再设置 LD_LIBRARY_PATH。
    没装或载入失败都不报错，返回成功载入的个数。"""
    import ctypes, glob, importlib.util
    spec = importlib.util.find_spec('nvidia')
    n = 0
    for root in (spec.submodule_search_locations if spec else []):
        for name in ('cublas/lib/libcublasLt.so.*', 'cublas/lib/libcublas.so.*', 'cudnn/lib/libcudnn.so.*', 'cudnn/lib/libcudnn_*.so.*'):
            for f in sorted(glob.glob(os.path.join(root, name))):
                try:
                    ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                    n += 1
                except OSError:
                    pass
    return n


# 语音识别模型固定到 HuggingFace 上的某个版本（commit），并记下模型文件的 SHA-256：
# 上游更新了模型也不会悄悄换掉，结果可复现；下载时校验，文件被换过就不用
MODELS = {
    'large-v3': dict(repo='Systran/faster-whisper-large-v3', revision='edaa852ec7e145841d8ffdb056a99866b5f0a478',
                     sha256='69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1'),
    'large-v3-turbo': dict(repo='mobiuslabsgmbh/faster-whisper-large-v3-turbo', revision='0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf',
                           sha256='e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da'),
    'small': dict(repo='Systran/faster-whisper-small', revision='536b0662742c02347bc0e980a01041f333bce120',
                  sha256='3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671'),
}


def model_path(name, download=False):
    """模型在本机的目录。先找固定的那个版本；没有的话，本机已有的别的版本也行（离线能用最要紧，
    以前下载的可能是另一个版本）；都没有、并且允许下载时才联网下载固定的版本。找不到抛 FileNotFoundError。"""
    from faster_whisper.utils import download_model
    if os.path.isdir(name):
        return name
    rev = (MODELS.get(name) or {}).get('revision')
    for kw in ([dict(revision=rev)] if rev else []) + [{}]:
        try:
            return download_model(name, local_files_only=True, **kw)
        except Exception:
            continue
    if not download:
        raise FileNotFoundError(f'本机没有语音识别模型 {name}')
    return download_model(name, revision=rev)


def file_sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def verify_model(name, path):
    """模型文件和记下的 SHA-256 一样才算对。返回 (是否一致, 说明)；没有记录的模型不校验。"""
    want = (MODELS.get(name) or {}).get('sha256')
    f = os.path.join(path, 'model.bin')
    if not want or not os.path.exists(f):
        return True, '没有记录校验值，不校验'
    got = file_sha256(f)
    return got == want, ('校验通过' if got == want else f'校验值不对：应为 {want[:12]}…，实际 {got[:12]}…')


def _load_model(cfg, name, workers):
    from faster_whisper import WhisperModel
    a = cfg['asr']
    if a['device'] != 'cpu':
        preload_gpu_libs()
    kw = dict(device=a['device'], compute_type=a['compute_type'], num_workers=workers)
    return WhisperModel(model_path(name, download=True), **kw)     # 先用本机已下载的（离线可用、不联网检查更新），没有才下载


def use_qwen(cfg):
    """这本书用不用单模型 Qwen3-ASR：配置 asr.engine = qwen / whisper / auto（默认：装了、有显卡、模型在本机就用）。"""
    a = cfg.get('asr') or {}
    e = a.get('engine', 'whisper')
    if e != 'auto':
        return e == 'qwen'
    if a.get('device') == 'cpu':
        return False
    if '_qwen' not in cfg:
        from . import qwen
        cfg['_qwen'] = qwen.ready(a.get('qwen_model') or 'Qwen/Qwen3-ASR-1.7B')
    return cfg['_qwen']


def asr_workers(cfg):
    return max(1, int(cfg['asr'].get('workers') or 1))


def asr_model(cfg):
    global _asr
    if use_qwen(cfg):
        from . import qwen
        a = cfg['asr']
        return qwen.Bound(cfg, qwen.engine(a.get('qwen_model') or 'Qwen/Qwen3-ASR-1.7B', a.get('batch') or qwen.BATCH))
    with _lock:
        if _S.tier:
            if _S.tier not in _asr_by:
                _asr_by[_S.tier] = _load_model(cfg, _S.tier, asr_workers(cfg))
            return _asr_by[_S.tier]
        if _asr is None:
            try:
                _asr = _load_model(cfg, cfg['asr']['model'], asr_workers(cfg))
            except Exception as ex:
                print(f'显卡语音识别不可用（{ex}），改用 CPU small 模型')
                from faster_whisper import WhisperModel
                _asr = WhisperModel(model_path('small', download=True), device='cpu', compute_type='int8', cpu_threads=16)
        return _asr


def release_main():
    """后面只用快模型时，把主模型（large-v3，约 4 GB）从显存里放掉：它一直占着，大模型就放不下，
    两边来回倒数据，复核一处要慢好几倍。以后再用到会自动重新载入（几秒）。"""
    global _asr
    import gc
    with _lock:
        m, _asr = _asr, None
    if m is None:
        return
    _batched.pop(id(m), None)
    try:
        m.model.unload_model()
    except Exception:
        pass
    del m
    gc.collect()


def vad(x, min_sil=120):
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    ts = get_speech_timestamps(x, VadOptions(threshold=0.5, min_silence_duration_ms=min_sil, speech_pad_ms=0,
                                             min_speech_duration_ms=120))
    return [(t['start'] / SR, t['end'] / SR) for t in ts]


_batched = {}


def _engine(cfg, kw):
    """识别用哪个：配置 asr.batched: true 且要做人声过滤时，用批量识别（先按人声切块、几块一起送显卡，约快 2 倍；
    识别出的文字和逐段识别略有不同，默认关闭）；否则逐段识别。"""
    m = asr_model(cfg)
    if not (cfg.get('asr') or {}).get('batched') or not kw.get('vad_filter'):
        return m.transcribe, kw
    from faster_whisper import BatchedInferencePipeline
    with _lock:
        if id(m) not in _batched:
            _batched[id(m)] = BatchedInferencePipeline(model=m)
    kw = {k: v for k, v in kw.items() if k != 'vad_filter'}
    return (lambda x, **k: _batched[id(m)].transcribe(x, batch_size=16, **k)), kw


def asr_segments(cfg, x, words=True, **kw):
    """语音识别，返回段列表。faster-whisper 在个别音频上对齐逐字时间会内部出错（IndexError 等），
    这时改为不要逐字时间再识别一次，用整段的时间代替，不让一集的问题中断整本书。"""
    run, kw = _engine(cfg, kw)
    if words:
        try:
            segs, _ = run(x, language='zh', word_timestamps=True, **kw)
            return list(segs)
        except (IndexError, ValueError, RuntimeError):
            pass
    segs, _ = run(x, language='zh', word_timestamps=False, **kw)
    return list(segs)


def seg_words(z):
    """段里的逐字时间；没有（降级识别）时整段当一个词。"""
    if getattr(z, 'words', None):
        return [(w.word, float(w.start), float(w.end)) for w in z.words]
    return [(z.text.strip(), float(z.start), float(z.end))] if z.text.strip() else []


def transcribe_words(cfg, x, prompt=None):
    segs = asr_segments(cfg, x, initial_prompt=prompt, condition_on_previous_text=False, vad_filter=False)
    return [w for z in segs for w in seg_words(z)]


# 识别报幕时给的示例提示：让模型把“第几集”写成汉字。模型偶尔会把提示原样吐出来（快模型尤其常见），
# 这时的“第一千二百三十四集”不是报幕，要不带提示重新识别


ANN_PROMPT = '第一千二百三十四集。'


NEUTRAL_PROMPT = '以下是普通话有声小说的录音。'


def parroted(words):
    t = ''.join(w[0] for w in words)
    return '一千二百三十四' in t or '二千二百三十四' in t or '1234' in t


HALLU = re.compile('明镜|点点栏目|请不吝|字幕|第一千二百三十四集|优优独播|独播剧场|YoYo|Television')      # 语音识别在音乐/静音上的常见幻听


_migrated = set()


def _store(cfg):
    """这本书的识别结果库（work/书名/state.db）。旧版的 asr_cache.json 第一次用到时搬进去。
    按书分开：以前模块里只有一份缓存，排队处理时第二本书会用到第一本书的识别结果。"""
    from .store import migrate_json, store
    st = store(cfg)
    with _lock:
        if st.path not in _migrated:
            migrate_json(cfg, st, 'asr', 'asr_cache.json')
            _migrated.add(st.path)
    return st


def asr_cached(cfg, key, fn):
    """语音识别结果落盘：以后只改规则时不必重新识别。粗筛模型的结果单独记（键前加模型名）。每条识别完立刻写入。"""
    if use_qwen(cfg):
        from .qwen import QV
        key = f'qwen{QV}|{key}'
    elif _S.tier:
        key = f'{_S.tier}|{key}'
    st = _store(cfg)
    miss = object()
    v = st.get('asr', key, miss)
    if v is not miss:
        return v
    v = fn()
    st.put('asr', key, v)
    return v


def asr_forget(cfg, hit):
    """删掉键满足 hit(键) 的识别结果（源文件换过的集）。返回删掉的条数。"""
    st = _store(cfg)
    return st.delete('asr', [k for k in st.keys('asr') if hit(k.split('|', 1)[-1])])


def asr_flush(cfg):
    """以前要把内存里的识别结果整份写回 JSON；现在每条识别完就写进数据库了，这里不用做什么。"""


def _tl(cfg, x, off=0.0, vf=True, prompt=NEUTRAL_PROMPT):
    segs = asr_segments(cfg, x, vad_filter=vf, condition_on_previous_text=False, initial_prompt=prompt)
    out = []
    for z in segs:
        t = z.text.strip()
        if t and not HALLU.search(t) and not (z.end - z.start > 20 and len(t) < 15):
            out.append((off + float(z.start), off + float(z.end), t,
                        [(w, off + a, off + b) for w, a, b in seg_words(z)]))
    return out


def transcribe_long(cfg, x):
    """长片段转写。Whisper 偶尔会整段丢掉几十秒或在开头幻听，所以转写里出现 8 秒以上的空档就单独补识别一次。"""
    segs = _tl(cfg, x)
    if use_qwen(cfg):                        # 不会整段丢掉，听一遍就够
        return [(a, b, t) for a, b, t, _ in segs], [w for z in segs for w in z[3]]
    W = len(x) / SR
    edges = [0.0] + [v for a, b, _, _ in segs for v in (a, b)] + [W]
    for g0, g1 in list(zip(edges[::2], edges[1::2])):
        if g1 - g0 >= 8.0:
            clip, off = x[int(max(0, g0 - 0.5) * SR):int(min(W, g1 + 0.5) * SR)], max(0, g0 - 0.5)
            got = [z for z in _tl(cfg, clip, off, vf=False) if z[0] >= g0 - 0.3 and z[1] <= g1 + 0.3]
            span = lambda zs: sum(z[1] - z[0] for z in zs)
            if sum(b - a for a, b in vad(clip)) - span(got) > 5.0:
                # 明明有人声却大段没认出来：带着“有声小说”的提示时，主播的大段闲聊常被整段认成“请不吝点赞……”而滤掉。
                # 不带提示再认一次（实测能逐句认出来），取认出来更多的一次
                alt = [z for z in _tl(cfg, clip, off, vf=False, prompt=None) if z[0] >= g0 - 0.3 and z[1] <= g1 + 0.3]
                if span(alt) > span(got):
                    got = alt
            segs += got
    segs.sort(key=lambda z: z[0])
    return [(a, b, t) for a, b, t, _ in segs], [w for z in segs for w in z[3]]


def download_models():
    """cutaudio models：联网下载语音识别模型 large-v3 和快模型 large-v3-turbo，之后可完全离线。"""
    from . import qwen
    if qwen.installed():                       # 装了单模型就下载它；Whisper 用不着
        for m in ('Qwen/Qwen3-ASR-1.7B', qwen.ALIGNER):
            print(f'{m} -> {qwen.model_dir(m, download=True)}', flush=True)
        return
    bad = []
    for m in ('large-v3', 'large-v3-turbo'):
        p = model_path(m, download=True)
        ok, msg = verify_model(m, p)
        print(f"{m} -> {p}（{msg}）", flush=True)
        if not ok:
            bad.append(m)
    if bad:
        raise SystemExit(f"模型文件和记录的不一样：{'、'.join(bad)}。删掉上面的目录后重新运行 cutaudio models")
