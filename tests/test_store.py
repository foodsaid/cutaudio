"""识别结果存进每本书自己的 SQLite（work/书名/state.db）。"""
import json
import os

from cutaudio import asr
from cutaudio.store import DB_NAME, store


def test_cache_is_per_book(tmp_path):
    """以前识别结果只有一份放在模块里：排队处理时，第二本书会拿到第一本书同一集的识别结果。"""
    a, b = {'work': os.fspath(tmp_path / 'a')}, {'work': os.fspath(tmp_path / 'b')}
    assert asr.asr_cached(a, 'sk_b5', lambda: 'A 书的转写') == 'A 书的转写'
    assert asr.asr_cached(b, 'sk_b5', lambda: 'B 书的转写') == 'B 书的转写'
    assert asr.asr_cached(a, 'sk_b5', lambda: '不该再识别') == 'A 书的转写'


def test_old_json_cache_is_migrated_once(tmp_path, capsys):
    w = tmp_path / 'w'
    w.mkdir()
    (w / 'asr_cache.json').write_text(json.dumps({'t1:2.00': [[0.0, 1.0, '你好']], '_n': 50}, ensure_ascii=False), encoding='utf-8')
    cfg = {'work': os.fspath(w)}
    assert asr.asr_cached(cfg, 't1:2.00', lambda: '不该再识别') == [[0.0, 1.0, '你好']]
    assert not (w / 'asr_cache.json').exists() and (w / 'asr_cache.json.migrated').exists()
    assert (w / DB_NAME).exists() and store(cfg).count('asr') == 1        # _n 这类内部计数不搬
    assert '搬进' in capsys.readouterr().out


def test_forget_changed_episodes(tmp_path):
    cfg = {'work': os.fspath(tmp_path)}
    for k in ('t3:1.00', 't30:1.00', 'h3', 'large-v3-turbo|s3:2.0:v2', 'r4:1.0-2.0'):
        asr.asr_cached(cfg, k, lambda: 1)
    asr.asr_forget(cfg, lambda k: k.lstrip('thrs').split(':')[0] == '3')
    assert sorted(store(cfg).keys('asr')) == ['r4:1.0-2.0', 't30:1.00']


def test_concurrent_writes(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    cfg = {'work': os.fspath(tmp_path)}
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: asr.asr_cached(cfg, f'k{i}', lambda: [i, '字']), range(200)))
    assert store(cfg).count('asr') == 200 and store(cfg).get('asr', 'k7') == [7, '字']
