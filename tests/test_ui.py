"""核对网页（ca ui）的安全检查：别的网页发来的请求（CSRF）、DNS rebinding、书名/文件名里的脚本（XSS）。"""
import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from cutaudio import ui

BAD_NAME = '示例书</title><script>alert(1)</script>'


@pytest.fixture
def server(monkeypatch):
    calls = []
    monkeypatch.setattr(ui, 'items', lambda cfg: [dict(level='要看', num=1, part='head', file='<img src=x onerror=alert(1)>.m4a',
                                                       what='<b>x</b>', where='0:00', how='ca cut', playable=True, dur=1.0)])
    monkeypatch.setattr(ui, 'apply_cut', lambda cfg, num, tokens: calls.append((num, tokens)) or '已改好')
    srv = ThreadingHTTPServer(('127.0.0.1', 0), None)
    port = srv.server_address[1]
    srv.RequestHandlerClass = ui.make_handler({'name': BAD_NAME}, 'TOKEN123', port)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield port, calls
    srv.shutdown()
    srv.server_close()


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
    h = {'Host': f'127.0.0.1:{port}'}
    h.update(headers or {})
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r, data


def cut_body():
    return json.dumps({'num': 1, 'tokens': ['-9:59']})


def test_page_needs_token_and_escapes_book_name(server):
    port, _ = server
    r, _ = req(port, 'GET', '/')
    assert r.status == 403
    r, body = req(port, 'GET', '/?t=TOKEN123')
    assert r.status == 200
    text = body.decode('utf-8')
    assert '<script>alert(1)' not in text and '&lt;script&gt;' in text
    csp = r.getheader('Content-Security-Policy')
    assert "script-src 'nonce-" in csp and 'unsafe-inline' not in csp
    assert r.getheader('X-Content-Type-Options') == 'nosniff'
    cookie = r.getheader('Set-Cookie')
    assert 'TOKEN123' in cookie and 'HttpOnly' in cookie and 'SameSite=Strict' in cookie
    # 页面脚本不用 innerHTML 拼接
    assert 'innerHTML' not in text


def test_items_need_token(server):
    port, _ = server
    assert req(port, 'GET', '/items')[0].status == 403
    r, body = req(port, 'GET', '/items', headers={'Cookie': f'ca_ui_{port}=TOKEN123'})
    assert r.status == 200 and json.loads(body)[0]['num'] == 1


def test_dns_rebinding_host_rejected(server):
    port, _ = server
    r, _ = req(port, 'GET', '/items', headers={'Host': f'evil.example:{port}', 'Cookie': f'ca_ui_{port}=TOKEN123'})
    assert r.status == 403
    r, _ = req(port, 'GET', '/?t=TOKEN123', headers={'Host': 'evil.example'})
    assert r.status == 403


def test_cross_site_post_rejected(server):
    port, calls = server
    ok = {'Cookie': f'ca_ui_{port}=TOKEN123', 'Content-Type': 'application/json', 'Origin': f'http://127.0.0.1:{port}'}
    # 外站发来的“简单请求”（text/plain、没有令牌）
    r, _ = req(port, 'POST', '/cut', cut_body(), {'Content-Type': 'text/plain', 'Origin': 'https://evil.example'})
    assert r.status == 403
    # 带了令牌但 Origin 是外站
    r, _ = req(port, 'POST', '/cut', cut_body(), dict(ok, Origin='https://evil.example'))
    assert r.status == 403
    # 没有令牌
    r, _ = req(port, 'POST', '/cut', cut_body(), {'Content-Type': 'application/json', 'Origin': f'http://127.0.0.1:{port}'})
    assert r.status == 403
    # 不是 JSON
    r, _ = req(port, 'POST', '/cut', cut_body(), dict(ok, **{'Content-Type': 'text/plain'}))
    assert r.status == 415
    # 伪造的 Host
    r, _ = req(port, 'POST', '/cut', cut_body(), dict(ok, Host='evil.example'))
    assert r.status == 403
    # 太大
    r, _ = req(port, 'POST', '/cut', 'x' * 70000, ok)
    assert r.status == 413
    assert calls == []
    # 本机页面发来的正常请求
    r, body = req(port, 'POST', '/cut', cut_body(), ok)
    assert r.status == 200 and calls == [(1, ['-9:59'])]


def test_clip_rejects_bad_params(server):
    port, _ = server
    r, _ = req(port, 'GET', '/clip?num=1&w=../../etc&part=head', headers={'Cookie': f'ca_ui_{port}=TOKEN123'})
    assert r.status == 400


def test_capture_output_only_this_thread(capsys):
    """apply_cut 截打印内容时，别的线程打印的不能被截走。"""
    from cutaudio.common import capture_output
    seen = threading.Event()
    go = threading.Event()

    def other():
        go.wait(5)
        print('别的线程')
        seen.set()
    t = threading.Thread(target=other)
    t.start()
    with capture_output() as buf:
        print('这个线程')
        go.set()
        seen.wait(5)
    t.join()
    assert buf.getvalue() == '这个线程\n'
    assert '别的线程' in capsys.readouterr().out
