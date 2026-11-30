"""核对网页：ca ui 书名。在本机开一个只有自己能访问的网页（127.0.0.1），列出要核对的地方，
每处能直接试听成品和原文件剪口前后，听准了点一下就剪（等于运行 ca cut，只重写这一个文件）。
只用 Python 自带的网页服务，不用另装东西。"""
import contextlib
import io
import json
import os
import threading
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from .common import SR, jload, wpath

_lock = threading.Lock()


def wav_bytes(x):
    """16k 单声道浮点 → WAV 文件内容。"""
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())
    return buf.getvalue()


def _book(cfg):
    scan = jload(wpath(cfg, 'scan.json'))
    plan = {int(p['num']): p for p in jload(wpath(cfg, 'plan.json'))}
    eps = {int(e['num']): e for e in scan['episodes']}
    srcs = {s['key']: s for s in scan['sources']}
    return eps, plan, srcs


def items(cfg):
    """要核对的地方：需要核对.txt 里的每一项（要看的在前），带上能试听的信息。"""
    from . import notes as N
    must, maybe = N.build(cfg)
    eps, plan, srcs = _book(cfg)
    by_src = {}
    for e in eps.values():
        by_src.setdefault(e['src'], []).append(e)
    out = []
    for level, xs in (('要看', must), ('可以不听', maybe)):
        for x in xs:
            n = x.get('num')
            e = eps.get(int(n)) if n is not None else None
            single = bool(e) and len(by_src.get(e['src'], [])) == 1
            p = plan.get(int(n)) if e else None
            out.append(dict(level=level, num=None if n is None else int(n), part=x.get('part'), file=x['file'],
                            what=x['what'], where=x['where'], how=x['how'].replace('pa cut', 'ca cut'),
                            playable=bool(e) and single, dur=None if not p else round(p['tail_cut'] - p['head_cut'], 1)))
    return out


def clip(cfg, num, which, part):
    """试听：which=out 成品这一头；which=src 原文件剪口前后。返回 (WAV 内容, 片段在成品里从第几秒开始)。"""
    from .trim import out_path
    from .verify import read_span
    eps, plan, srcs = _book(cfg)
    e, p = eps[num], plan[num]
    s = srcs[e['src']]
    kept = p['tail_cut'] - p['head_cut']
    if which == 'out':
        f = out_path(cfg, s)
        a, b = (0.0, min(kept, 25.0)) if part != 'tail' else (max(0.0, kept - 30.0), kept)
        return wav_bytes(read_span(f, a, b)), a
    src = s.get('orig', s['path'])
    if part == 'tail':
        a, b = p['tail_cut'] - 10.0, min(e['end'] - e['start'], p['tail_cut'] + 40.0)
    else:
        a, b = max(0.0, p['head_cut'] - 20.0), p['head_cut'] + 10.0
    return wav_bytes(read_span(src, e['start'] + a, e['start'] + b)), a - p['head_cut']


def apply_cut(cfg, num, tokens):
    """等于运行 ca cut 书名 集数 tokens…，返回打印出来的内容。"""
    from .review import run_fix
    buf = io.StringIO()
    with _lock, contextlib.redirect_stdout(buf):
        try:
            run_fix(cfg, [str(num)] + tokens)
        except SystemExit as ex:
            print(f'没有改：{ex}')
        except Exception as ex:
            print(f'出错：{type(ex).__name__}: {ex}')
    return buf.getvalue()


PAGE = r'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>核对 · __BOOK__</title>
<style>
:root{--bg:#fafaf8;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e4e3de;--acc:#1f6feb;--warn:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--ink:#ecebe6;--mute:#a19f98;--line:#33322f;--acc:#6ea8fe;--warn:#ff8a80}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--mute);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}
.card.done{opacity:.45}.lv{font-size:12px;padding:1px 8px;border-radius:9px;border:1px solid var(--line);color:var(--mute)}
.lv.要看{color:var(--warn);border-color:var(--warn)}.f{font-weight:600;word-break:break-all}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:8px}.k{color:var(--mute);min-width:4em}
audio{width:100%;max-width:520px;height:36px}.pos{font-variant-numeric:tabular-nums;color:var(--mute)}
button,input{font:inherit;border:1px solid var(--line);border-radius:7px;padding:4px 10px;background:var(--card);color:var(--ink)}
button{cursor:pointer}button.p{background:var(--acc);border-color:var(--acc);color:#fff}input{width:12em}
pre{white-space:pre-wrap;background:var(--bg);border:1px solid var(--line);border-radius:7px;padding:8px;margin:8px 0 0;font-size:13px;max-height:12em;overflow:auto}
</style>
<main><h1>__BOOK__：要核对的地方</h1>
<p class="sub">点“成品”听现在的样子，点“原文件”听剪口前后（含被剪掉的部分）。播放到要剪的位置暂停，再点按钮；也可以直接在框里写时间段（和 ca cut 一样，时间是成品里的播放时间）。</p>
<div id="list">载入中…</div></main>
<script>
const mmss=t=>{t=Math.max(0,t);const m=Math.floor(t/60),s=(t-m*60).toFixed(1);return m+':'+(s<10?'0':'')+s};
const hidden=new Set(JSON.parse(localStorage.getItem('ok:__BOOK__')||'[]'));
function card(it,i){
 const d=document.createElement('div');d.className='card'+(hidden.has(it.file+it.what)?' done':'');
 d.innerHTML=`<div class="row"><span class="lv ${it.level}">${it.level}</span><span class="f">${it.file}</span></div>
 <div class="row"><span class="k">问题</span><span>${it.what}</span></div>
 <div class="row"><span class="k">听哪里</span><span>${it.where}</span></div>
 <div class="row"><span class="k">建议</span><code>${it.how}</code></div>`;
 if(it.playable){
  const part=it.part||'head', box=document.createElement('div');
  box.innerHTML=`<div class="row"><button data-w="out">▶ 成品${part=='tail'?'结尾':'开头'}</button><button data-w="src">▶ 原文件剪口前后</button><span class="pos"></span></div>
  <div class="row"><audio controls preload="none"></audio></div>
  <div class="row"><button class="p" data-a="${part=='tail'?'tail':'head'}">${part=='tail'?'从播放位置剪到结尾':'从开头剪到播放位置'}</button>
  <input placeholder="或写时间段，如 9:49-"><button data-a="free">剪</button>
  <button data-r="${part=='tail'?'恢复结尾':'恢复开头'}">${part=='tail'?'恢复结尾':'恢复开头'}</button><button data-ok>没问题</button></div><pre hidden></pre>`;
  const au=box.querySelector('audio'),pos=box.querySelector('.pos'),out=box.querySelector('pre');let off=0,which='out';
  const t=()=>which=='out'?off+au.currentTime:null;
  au.ontimeupdate=()=>{const v=t();pos.textContent=v==null?'原文件（剪口前后）':'成品里 '+mmss(v)};
  box.querySelectorAll('[data-w]').forEach(b=>b.onclick=async()=>{which=b.dataset.w;
    const r=await fetch(`/clip?num=${it.num}&w=${which}&part=${part}`);off=+r.headers.get('X-Offset');
    au.src=URL.createObjectURL(await r.blob());au.play()});
  const send=async tokens=>{out.hidden=false;out.textContent='正在剪…';
    const r=await fetch('/cut',{method:'POST',body:JSON.stringify({num:it.num,tokens})});out.textContent=await r.text()};
  box.querySelector('[data-a=tail]')?.addEventListener('click',()=>{const v=t();if(v==null){alert('先播放“成品”再暂停到要剪的位置');return}send([mmss(v)+'-'])});
  box.querySelector('[data-a=head]')?.addEventListener('click',()=>{const v=t();if(v==null){alert('先播放“成品”再暂停到要剪的位置');return}send(['-'+mmss(v)])});
  box.querySelector('[data-a=free]').onclick=()=>{const v=box.querySelector('input').value.trim();if(v)send(v.split(/\s+/))};
  box.querySelector('[data-r]').onclick=e=>send([e.target.dataset.r]);
  box.querySelector('[data-ok]').onclick=()=>{hidden.add(it.file+it.what);localStorage.setItem('ok:__BOOK__',JSON.stringify([...hidden]));d.classList.add('done')};
  d.appendChild(box)}
 return d}
fetch('/items').then(r=>r.json()).then(xs=>{const l=document.getElementById('list');l.textContent=xs.length?'':'没有要核对的地方，成品可以直接用。';xs.forEach((x,i)=>l.appendChild(card(x,i)))});
</script></html>'''


def make_handler(cfg):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype, extra=None):
            if isinstance(body, str):
                body = body.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == '/':
                    return self._send(PAGE.replace('__BOOK__', cfg['name']), 'text/html; charset=utf-8')
                if u.path == '/items':
                    return self._send(json.dumps(items(cfg), ensure_ascii=False), 'application/json; charset=utf-8')
                if u.path == '/clip':
                    data, off = clip(cfg, int(q['num']), q.get('w', 'out'), q.get('part', 'head'))
                    return self._send(data, 'audio/wav', {'X-Offset': f'{off:.3f}'})
            except (KeyError, ValueError, FileNotFoundError) as ex:
                self.send_error(404, str(ex))
                return
            self.send_error(404)

        def do_POST(self):
            if urlparse(self.path).path != '/cut':
                return self.send_error(404)
            n = int(self.headers.get('Content-Length') or 0)
            try:
                req = json.loads(self.rfile.read(n) or b'{}')
                num, tokens = int(req['num']), [str(t) for t in req.get('tokens') or []]
            except (ValueError, KeyError):
                return self.send_error(400)
            self._send(apply_cut(cfg, num, tokens) or '已改好', 'text/plain; charset=utf-8')
    return H


def serve(cfg, port=8765, open_browser=True):
    """在 127.0.0.1 上开核对网页（只有本机能访问），Ctrl+C 结束。端口被占用就换一个空的。"""
    for p in (port, 0):
        try:
            srv = ThreadingHTTPServer(('127.0.0.1', p), make_handler(cfg))
            break
        except OSError:
            continue
    url = f'http://127.0.0.1:{srv.server_address[1]}/'
    print(f'核对网页：{url}（只有本机能打开；Ctrl+C 结束）', flush=True)
    if open_browser and not os.environ.get('CUTAUDIO_NO_BROWSER'):
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
