"""核对网页：ca ui 书名。在本机开一个只有自己能访问的网页（127.0.0.1），列出要核对的地方，
每处能直接试听成品和原文件剪口前后，听准了点一下就剪（等于运行 ca cut，只重写这一个文件）。
只用 Python 自带的网页服务，不用另装东西。"""
import hmac
import html
import io
import json
import os
import secrets
import threading
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.cookies import SimpleCookie
from urllib.parse import parse_qs, urlparse

import numpy as np

from .common import SR, capture_output, jload, wpath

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
        if not os.path.exists(f):                 # 以前版本剪的成品还带着原来的错后缀
            f = os.path.splitext(f)[0] + os.path.splitext(s.get('orig', s['path']))[1]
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
    from .common import BookBusy, book_lock
    from .review import run_fix
    with _lock, capture_output() as buf:      # 只截这个线程打印的内容，不影响别的线程和终端
        try:
            with book_lock(cfg, 'ca ui 剪切'):       # 只在剪的这一下锁住这本书：这时有 ca auto / ca cut 在跑就先不剪
                run_fix(cfg, [str(num)] + tokens)
        except BookBusy as ex:
            print(f'没有改：{ex}')
        except SystemExit as ex:
            print(f'没有改：{ex}')
        except Exception as ex:
            print(f'出错：{type(ex).__name__}: {ex}')
    return buf.getvalue()


PAGE = r'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>核对 · __BOOK__</title>
<style nonce="__NONCE__">
:root{--bg:#fafaf8;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#e4e3de;--acc:#1f6feb;--warn:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--ink:#ecebe6;--mute:#a19f98;--line:#33322f;--acc:#6ea8fe;--warn:#ff8a80}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:22px;margin:0 0 4px}.sub{color:var(--mute);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin:12px 0}
.card.done{opacity:.45}.lv{font-size:12px;padding:1px 8px;border-radius:9px;border:1px solid var(--line);color:var(--mute)}
.lv.must{color:var(--warn);border-color:var(--warn)}.f{font-weight:600;word-break:break-all}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:8px}.k{color:var(--mute);min-width:4em}
audio{width:100%;max-width:520px;height:36px}.pos{font-variant-numeric:tabular-nums;color:var(--mute)}
button,input{font:inherit;border:1px solid var(--line);border-radius:7px;padding:4px 10px;background:var(--card);color:var(--ink)}
button{cursor:pointer}button.p{background:var(--acc);border-color:var(--acc);color:#fff}input{width:12em}
pre{white-space:pre-wrap;background:var(--bg);border:1px solid var(--line);border-radius:7px;padding:8px;margin:8px 0 0;font-size:13px;max-height:12em;overflow:auto}
</style>
<body data-book="__BOOK__"><main><h1>__BOOK__：要核对的地方</h1>
<p class="sub">点“成品”听现在的样子，点“原文件”听剪口前后（含被剪掉的部分）。播放到要剪的位置暂停，再点按钮；也可以直接在框里写时间段（和 ca cut 一样，时间是成品里的播放时间）。</p>
<div id="list">载入中…</div></main>
<script nonce="__NONCE__">
// 书名、文件名都来自下载来的文件，一律当纯文本放进页面（textContent），不拼进 HTML
const BOOK=document.body.dataset.book, KEY='ok:'+BOOK;
const mmss=t=>{t=Math.max(0,t);const m=Math.floor(t/60),s=(t-m*60).toFixed(1);return m+':'+(s<10?'0':'')+s};
const hidden=new Set(JSON.parse(localStorage.getItem(KEY)||'[]'));
function el(tag,attrs,...kids){const e=document.createElement(tag);
 for(const [k,v] of Object.entries(attrs||{})){if(k==='cls')e.className=v;else if(k==='data')Object.assign(e.dataset,v);else e.setAttribute(k,v)}
 for(const k of kids)e.append(k);return e}
const row=(...kids)=>el('div',{cls:'row'},...kids);
function card(it){
 const d=el('div',{cls:'card'+(hidden.has(it.file+it.what)?' done':'')});
 const lv=el('span',{cls:'lv'},it.level);if(it.level==='要看')lv.classList.add('must');
 d.append(row(lv,el('span',{cls:'f'},it.file)),
  row(el('span',{cls:'k'},'问题'),el('span',{},it.what)),
  row(el('span',{cls:'k'},'听哪里'),el('span',{},it.where)),
  row(el('span',{cls:'k'},'建议'),el('code',{},it.how)));
 if(it.playable){
  const tail=it.part==='tail', part=tail?'tail':'head';
  const pos=el('span',{cls:'pos'}), au=el('audio',{controls:'',preload:'none'}), out=el('pre',{hidden:''});
  const bOut=el('button',{data:{w:'out'}},'▶ 成品'+(tail?'结尾':'开头')), bSrc=el('button',{data:{w:'src'}},'▶ 原文件剪口前后');
  const bCut=el('button',{cls:'p'},tail?'从播放位置剪到结尾':'从开头剪到播放位置');
  const inp=el('input',{placeholder:'或写时间段，如 9:49-'}), bFree=el('button',{},'剪');
  const rest=tail?'恢复结尾':'恢复开头', bRest=el('button',{},rest), bOk=el('button',{},'没问题');
  d.append(row(bOut,bSrc,pos),row(au),row(bCut,inp,bFree,bRest,bOk),out);
  let off=0,which='out';
  const t=()=>which==='out'?off+au.currentTime:null;
  au.ontimeupdate=()=>{const v=t();pos.textContent=v==null?'原文件（剪口前后）':'成品里 '+mmss(v)};
  for(const b of [bOut,bSrc])b.onclick=async()=>{which=b.dataset.w;
    const r=await fetch(`/clip?num=${encodeURIComponent(it.num)}&w=${which}&part=${part}`);
    if(!r.ok){out.hidden=false;out.textContent='试听失败：'+r.status;return}
    off=+r.headers.get('X-Offset');au.src=URL.createObjectURL(await r.blob());au.play()};
  const send=async tokens=>{out.hidden=false;out.textContent='正在剪…';
    const r=await fetch('/cut',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({num:it.num,tokens})});
    out.textContent=await r.text()};
  const need=()=>{const v=t();if(v==null)alert('先播放“成品”再暂停到要剪的位置');return v};
  bCut.onclick=()=>{const v=need();if(v!=null)send(tail?[mmss(v)+'-']:['-'+mmss(v)])};
  bFree.onclick=()=>{const v=inp.value.trim();if(v)send(v.split(/\s+/))};
  bRest.onclick=()=>send([rest]);
  bOk.onclick=()=>{hidden.add(it.file+it.what);localStorage.setItem(KEY,JSON.stringify([...hidden]));d.classList.add('done')};
 }
 return d}
fetch('/items').then(r=>r.json()).then(xs=>{const l=document.getElementById('list');l.textContent=xs.length?'':'没有要核对的地方，成品可以直接用。';xs.forEach(x=>l.append(card(x)))});
</script></body></html>'''


MAX_BODY = 64 * 1024


def page(cfg, nonce):
    """书名来自文件夹名、metadata.json 或音频标签，不可信：转义后再放进页面。"""
    return PAGE.replace('__BOOK__', html.escape(cfg['name'], quote=True)).replace('__NONCE__', nonce)


def make_handler(cfg, token, port):
    """token：启动时随机生成，打开的网址带着它（?t=…），之后放在 cookie 里；没有它的请求一律拒绝。
    别的网页能让浏览器往 127.0.0.1 发请求（CSRF），也能把自己的域名解析到 127.0.0.1（DNS rebinding），
    所以还要核对 Host、Origin，剪文件的请求只收 JSON。"""
    hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
    origins = {f'http://{h}' for h in hosts}
    cookie = f'ca_ui_{port}'

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _headers(self, ctype, n, nonce=None, extra=None):
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(n))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Frame-Options', 'DENY')
            csp = "default-src 'none'; connect-src 'self'; media-src 'self' blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
            if nonce:
                csp += f"; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'"
            self.send_header('Content-Security-Policy', csp)
            for k, v in (extra or {}).items():
                self.send_header(k, v)

        def _send(self, body, ctype, extra=None, nonce=None, code=200):
            if isinstance(body, str):
                body = body.encode('utf-8')
            self.send_response(code)
            self._headers(ctype, len(body), nonce, extra)
            self.end_headers()
            self.wfile.write(body)

        def _deny(self, code, why):
            # 没读完请求内容就关连接，对方可能收不到这句话、只看到“连接被重置”：先读掉（最多 1 MB）
            try:
                n = min(int(self.headers.get('Content-Length') or 0), 1 << 20) if self.command == 'POST' else 0
                if n > 0:
                    self.connection.settimeout(2.0)
                    self.rfile.read(n)
            except (ValueError, OSError):
                pass
            self._send(why, 'text/plain; charset=utf-8', code=code)

        def _host_ok(self):
            return (self.headers.get('Host') or '').lower() in hosts

        def _token_ok(self, q=None):
            got = (q or {}).get('t') or self.headers.get('X-Token') or ''
            if not got:
                c = SimpleCookie()
                try:
                    c.load(self.headers.get('Cookie') or '')
                except Exception:
                    pass
                got = c[cookie].value if cookie in c else ''
            return hmac.compare_digest(got.encode(), token.encode())

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if not self._host_ok():
                return self._deny(403, '只能用 127.0.0.1 或 localhost 打开')
            if not self._token_ok(q if u.path == '/' else None):
                return self._deny(403, '请用终端里打印的网址打开（带 ?t=…）')
            try:
                if u.path == '/':
                    nonce = secrets.token_urlsafe(12)
                    return self._send(page(cfg, nonce), 'text/html; charset=utf-8', nonce=nonce,
                                      extra={'Set-Cookie': f'{cookie}={token}; Path=/; HttpOnly; SameSite=Strict'})
                if u.path == '/items':
                    return self._send(json.dumps(items(cfg), ensure_ascii=False), 'application/json; charset=utf-8')
                if u.path == '/clip':
                    w, part = q.get('w', 'out'), q.get('part', 'head')
                    if w not in ('out', 'src') or part not in ('head', 'tail'):
                        return self._deny(400, '参数不对')
                    data, off = clip(cfg, int(q['num']), w, part)
                    return self._send(data, 'audio/wav', {'X-Offset': f'{off:.3f}'})
            except (KeyError, ValueError, FileNotFoundError):
                return self._deny(404, '找不到')
            self._deny(404, '找不到')

        def do_POST(self):
            if urlparse(self.path).path != '/cut':
                return self._deny(404, '找不到')
            if not self._host_ok():
                return self._deny(403, '只能用 127.0.0.1 或 localhost 打开')
            origin = self.headers.get('Origin')
            if origin is not None and origin.lower() not in origins:
                return self._deny(403, '不接受别的网页发来的请求')
            if not self._token_ok():
                return self._deny(403, '缺少令牌，请用终端里打印的网址重新打开')
            if (self.headers.get('Content-Type') or '').split(';')[0].strip().lower() != 'application/json':
                return self._deny(415, '只收 JSON')
            try:
                n = int(self.headers.get('Content-Length') or 0)
            except ValueError:
                return self._deny(400, '请求不对')
            if n < 0 or n > MAX_BODY:
                return self._deny(413, '请求太大')
            try:
                req = json.loads(self.rfile.read(n) or b'{}')
                num, tokens = int(req['num']), [str(t) for t in req.get('tokens') or []]
            except (ValueError, KeyError, TypeError):
                return self._send('请求不对', 'text/plain; charset=utf-8', code=400)
            if len(tokens) > 20 or any(len(t) > 40 for t in tokens):
                return self._send('时间段写得太多或太长', 'text/plain; charset=utf-8', code=400)
            self._send(apply_cut(cfg, num, tokens) or '已改好', 'text/plain; charset=utf-8')
    return H


def serve(cfg, port=8765, open_browser=True):
    """在 127.0.0.1 上开核对网页（只有本机能访问），Ctrl+C 结束。端口被占用就换一个空的。"""
    token = secrets.token_urlsafe(24)
    srv = None
    for p in (port, 0):
        try:
            srv = ThreadingHTTPServer(('127.0.0.1', p), None)
            break
        except OSError:
            continue
    if srv is None:
        raise SystemExit(f'开不了核对网页：端口 {port} 和随机端口都用不了')
    real = srv.server_address[1]
    srv.RequestHandlerClass = make_handler(cfg, token, real)
    url = f'http://127.0.0.1:{real}/?t={token}'
    print(f'核对网页：{url}\n（只有本机能打开；网址里带着这次的令牌，别发给别人；Ctrl+C 结束）', flush=True)
    if open_browser and not os.environ.get('CUTAUDIO_NO_BROWSER'):
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
