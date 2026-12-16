"""单模型语音识别：Qwen3-ASR（听写）+ 它配套的对齐模型（给出每个字的时间）。

对外和 faster-whisper 的 WhisperModel 一样用 transcribe(x)，所以各步的规则不用分两套。三处不同：
- 几集同时要识别时自动拼成一批送显卡（一条一条送，显卡大半时间闲着）；
- 同一段声音只听一次：结果按声音内容记在这本书的 state.db 里；
- 每集开头、结尾各有一段“主听范围”，各条规则要听其中一小段时直接从里面取，不再反复识别。"""
import hashlib
import queue
import re
import threading
import time
from types import SimpleNamespace

import numpy as np

from .common import SR

# 固定到某个版本，上游更新了也不会悄悄换掉
MODELS = {
    'Qwen/Qwen3-ASR-1.7B': '7278e1e70fe206f11671096ffdd38061171dd6e5',
    'Qwen/Qwen3-ASR-0.6B': '5eb144179a02acc5e5ba31e748d22b0cf3e303b0',
    'Qwen/Qwen3-ForcedAligner-0.6B': 'c7cbfc2048c462b0d63a45797104fc9db3ad62b7',
}
ALIGNER = 'Qwen/Qwen3-ForcedAligner-0.6B'
QV = 2                     # 断句、取字时间的规则版本：改了就加 1，旧的识别缓存不再用
BATCH, BATCH_SEC = 24, 1000.0
HEAD_SPAN, TAIL_SPAN = 32.0, 32.0        # 每集开头、结尾主听多少秒；不够时（插话很长）规则会自己往前往后多听
END = set('。！？!?；;…')
PAUSE = set('，,、：:')


def installed():
    import importlib.util
    return all(importlib.util.find_spec(m) for m in ('torch', 'qwen_asr'))


def model_dir(name, download=False):
    """模型在本机的目录；没有时抛错（download=True 才联网下载）。"""
    from huggingface_hub import snapshot_download
    rev = MODELS.get(name)
    try:
        return snapshot_download(name, revision=rev, local_files_only=True)
    except Exception:
        if not download:
            raise FileNotFoundError(f'本机没有语音识别模型 {name}')
    return snapshot_download(name, revision=rev)


def ready(name='Qwen/Qwen3-ASR-1.7B'):
    """能不能用：装了 qwen-asr、有显卡、模型已在本机。"""
    if not installed():
        return False
    try:
        model_dir(name), model_dir(ALIGNER)
        import ctranslate2                     # 只是看有没有显卡：载入 PyTorch 要好几秒，不值得
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def sentences(text, words, gap=1.0, long=24):
    """听写的全文（带标点）+ 每个字的时间 -> 句子列表。句末标点、一秒以上的停顿处断开；一句太长时逗号处也断开。"""
    out, cur, p = [], [], 0

    def close():
        if cur:
            out.append(SimpleNamespace(start=cur[0].start, end=cur[-1].end, text=''.join(w.word for w in cur), words=list(cur)))
            cur.clear()
    for w, a, b in words:
        if not w:
            continue
        k = text.find(w, p)
        if k < 0 or k - p > 12:            # 对不上原文（极少）：不断句，照样留着这个字
            k = p
        between, p = text[p:k], k + len(w) if text.startswith(w, k) else p
        if cur:
            cur[-1].word += ''.join(between.split())
            if set(between) & END or a - cur[-1].end >= gap or \
                    (set(between) & PAUSE and sum(len(z.word) for z in cur) >= long):
                close()
        cur.append(SimpleNamespace(word=w, start=float(a), end=float(b)))
    if cur:
        cur[-1].word += ''.join(text[p:].split())
    close()
    for z in out:                          # “第一百零一集”的“第”常听成“一”
        if re.match('一一[百千]', z.text):
            z.text, z.words[0].word = '第' + z.text[1:], '第'
    return out


def snap(words, vs, tol=0.15):
    """用人声检测校正字时间。对齐模型碰到“正文 —— 一段音乐 —— 今天的节目……”时，常把“今”字放到音乐刚开始的地方，
    能差好几秒；人声停下以后还拖着的字尾也一样。开口处没有人声的字，挪到它和下一个字之间人声开始的地方。"""
    out = []
    for i, (w, a, b) in enumerate(words):
        nxt = words[i + 1][1] if i + 1 < len(words) else b
        seg = next(((s, e) for s, e in vs if s - tol <= a < e - 0.05), None)
        if seg is None:
            on = [s for s, _ in vs if a < s <= max(nxt, b) + tol]
            if on:
                a = on[-1]
                seg = next((s, e) for s, e in vs if s == a)
        if seg is not None and b > seg[1] + tol:
            b = seg[1] + tol
        out.append((w, round(a, 3), round(max(b, a + 0.02), 3)))
    for i in range(1, len(out) - 1):           # 一个字孤零零落在音乐里（前后都空一大截）：它是后面那句的头一个字
        w, a, b = out[i]
        if out[i + 1][1] - b > 1.5 and a - out[i - 1][2] > 1.5 and words[i + 1][1] - words[i][2] < 1.5:
            t = max(b, out[i + 1][1] - 0.2)
            out[i] = (w, round(t, 3), round(t + 0.15, 3))
    return out


class Model:
    """真正的模型，跑在单独的进程里（见 _serve）。"""
    def __init__(self, name, batch):
        import torch
        from transformers.utils import logging
        logging.set_verbosity_error()
        logging.disable_progress_bar()
        # 给缓存设上限：占满显存后系统会把数据倒进内存，慢好几倍；到上限时先清掉用不着的缓存，还不够就拆小批
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(0.8, max(0.3, (free - 0.8e9) / total)))
        from qwen_asr import Qwen3ASRModel
        kw = dict(dtype=torch.bfloat16, device_map='cuda:0')
        self.m = Qwen3ASRModel.from_pretrained(
            model_dir(name, download=True), max_inference_batch_size=batch, max_new_tokens=1024,
            forced_aligner=model_dir(ALIGNER, download=True), forced_aligner_kwargs=dict(kw), **kw)
        try:                                   # 不设的话每一批都打印一行提示
            g = self.m.model.thinker.generation_config
            g.pad_token_id, g.temperature = g.pad_token_id or 151645, None
        except AttributeError:
            pass

    def __call__(self, xs):
        """一批声音 -> [(全文, [(字, 起, 止)])，出错的是字符串]。"""
        try:
            res = self.m.transcribe(audio=[(x, SR) for x in xs], language='Chinese', return_time_stamps=True)
            return [(r.text, [(w.text, round(float(w.start_time), 3), round(float(w.end_time), 3)) for w in (r.time_stamps or [])])
                    for r in res]
        except Exception as ex:
            if len(xs) == 1:
                return [f'{type(ex).__name__}: {ex}']
        # 一批里有一条出错或显存不够：拆小了重来，不连累别的集
        import torch
        torch.cuda.empty_cache()
        h = len(xs) // 2
        return self(xs[:h]) + self(xs[h:])


def _serve(conn, name, batch):
    import signal
    import warnings
    warnings.filterwarnings('ignore')
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl+C 由主进程处理；主进程没了，下面的 recv 会断开，跟着退出
    model = None
    while True:
        try:
            xs = conn.recv()
        except (EOFError, OSError):
            return
        if xs is None:
            return
        try:
            model = model or Model(name, batch)
            out = model(xs)
        except Exception as ex:
            out = [f'{type(ex).__name__}: {ex}'] * len(xs)
        try:
            conn.send(out)
        except (BrokenPipeError, OSError):
            return


class Engine:
    """一个进程一份。recognize 可以从很多线程同时调用，后台线程把它们拼成一批，送给单独的识别进程
    （放在同一个进程里，规则计算会和识别抢 Python 的全局锁，显卡有一半时间在等）。"""
    def __init__(self, name, batch=BATCH):
        self.name, self.batch = name, max(1, int(batch))
        self.q = queue.Queue()
        self.proc = self.conn = None
        threading.Thread(target=self._loop, daemon=True, name='qwen-asr').start()

    def _run(self, xs):
        import multiprocessing as mp
        if self.proc is None or not self.proc.is_alive():
            ctx = mp.get_context('spawn')
            self.conn, child = ctx.Pipe()
            self.proc = ctx.Process(target=_serve, args=(child, self.name, self.batch), daemon=True)
            self.proc.start()
            child.close()                      # 识别进程意外退出时，下面的 recv 才会立刻报错，而不是一直等
        self.conn.send(xs)
        return self.conn.recv()

    def close(self):
        if self.proc is not None and self.proc.is_alive():
            try:
                self.conn.send(None)
            except (BrokenPipeError, OSError):
                pass
            self.proc.join(10)
            if self.proc.is_alive():
                self.proc.terminate()

    def recognize(self, x):
        """返回 (全文, [(字, 起, 止)])。"""
        if len(x) < SR // 2:
            x = np.concatenate([x, np.zeros(SR // 2 - len(x) + 1, np.float32)])
        job = SimpleNamespace(x=np.array(x, np.float32), done=threading.Event(), out=None)
        self.q.put(job)
        job.done.wait()
        if isinstance(job.out, str):
            raise RuntimeError(f'Qwen3-ASR 识别出错：{job.out}')
        return job.out

    def _take(self, wait):
        """从等着的里面取一批：最早来的那条，加上和它长短差不多的（一批按最长的补齐，长短混在一起白算）。"""
        if not wait:
            wait.append(self.q.get())
        end = time.time() + 0.1
        while len(wait) < 3 * self.batch:
            try:
                wait.append(self.q.get(timeout=max(0.001, end - time.time())))
            except queue.Empty:
                break
        first = len(wait[0].x)
        like = [j for j in wait if 0.6 * first <= len(j.x) <= 1.4 * first]
        longest = max(len(j.x) for j in like)
        return like[:max(1, min(self.batch, int(BATCH_SEC * SR / longest)))]

    def _loop(self):
        wait, retry = [], True
        while True:
            jobs = self._take(wait)
            took = {id(j) for j in jobs}
            try:
                out = self._run([j.x for j in jobs])
                retry = True
            except Exception as ex:
                if retry:                      # 识别进程意外退出：重开一次，这一批重来
                    retry, self.proc = False, None
                    continue
                out, self.proc = [f'识别进程意外退出（{type(ex).__name__}）'] * len(jobs), None
            wait = [j for j in wait if id(j) not in took]
            for j, o in zip(jobs, out):
                j.out = o
                j.done.set()


_engines, _lock, _win = {}, threading.Lock(), threading.local()


def engine(name, batch=BATCH):
    with _lock:
        if name not in _engines:
            _engines[name] = Engine(name, batch)
            import atexit
            atexit.register(_engines[name].close)
        return _engines[name]


def _addr(x):
    return x.__array_interface__['data'][0]


def set_windows(e, x, y):
    """登记这个线程正在处理的一集：x 开头窗口、y 结尾窗口（窗口里有几秒不属于这一集）。
    开头听到片头结束后 24 秒：片头长的书，报幕在半分钟以后。"""
    W, pre, post = len(y) / SR, e['head_pre'], e['tail_post']
    pre = max(pre, e.get('head_base', 0.0) - 8.0)
    _win.v = [dict(x=x, lo=0.0, hi=min(len(x) / SR, pre + HEAD_SPAN), got=None),
              dict(x=y, lo=max(0.0, W - post - TAIL_SPAN), hi=W, got=None)]


def clear_windows():
    _win.v = []


class Bound:
    """绑定到一本书的识别器（识别结果记在那本书里）。"""
    def __init__(self, cfg, eng):
        self.cfg, self.eng = cfg, eng

    def listen(self, x):
        from .asr import _store, vad
        key = f'qwen{QV}|{self.eng.name.split("-")[-1]}:' + hashlib.sha1(
            (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()).hexdigest()
        st = _store(self.cfg)
        miss = object()
        v = st.get('asr', key, miss)
        if v is miss:
            text, words = self.eng.recognize(x)
            v = text, snap(words, vad(x)) if words else words
            st.put('asr', key, v)
        return v[0], [tuple(w) for w in v[1]]

    def _from_window(self, x):
        """x 是登记过的窗口里的一段、又大半落在主听范围里：从主听结果里取。返回句子列表或 None。"""
        if not len(x):
            return []
        p = _addr(x)
        for w in getattr(_win, 'v', None) or []:
            d = (p - _addr(w['x'])) // 4
            if not (w['x'].dtype == np.float32 and x.strides == (4,) and 0 <= d and d + len(x) <= len(w['x'])):
                continue
            a, b = d / SR, (d + len(x)) / SR
            cover = min(b, w['hi']) - max(a, w['lo'])
            if cover < min(15.0, 0.9 * (b - a)):
                return None
            if w['got'] is None:
                w['got'] = self.listen(w['x'][int(w['lo'] * SR):int(w['hi'] * SR)])
            text, ws = w['got']
            out = []
            for s in sentences(text, ws):
                keep = [z for z in s.words if a <= w['lo'] + (z.start + z.end) / 2 <= b]
                if keep:
                    off = w['lo'] - a
                    keep = [SimpleNamespace(word=z.word, start=max(0.0, z.start + off), end=min(b - a, z.end + off)) for z in keep]
                    out.append(SimpleNamespace(start=keep[0].start, end=keep[-1].end, text=''.join(z.word for z in keep), words=keep))
            return out
        return None

    def transcribe(self, x, **_):
        """和 WhisperModel.transcribe 一样返回 (句子, 信息)；Whisper 专用的参数（提示词、人声过滤……）都用不着。"""
        got = self._from_window(x)
        if got is None:
            got = sentences(*self.listen(x))
        return got, None
