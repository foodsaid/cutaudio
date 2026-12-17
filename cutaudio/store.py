"""每本书一个 SQLite 文件（work/书名/state.db）存缓存类数据，现在放的是语音识别结果。

以前识别结果存在 asr_cache.json 里，整份读、每 50 条整份重写一次：文件越大越慢（几千集的书要重写几百次上百 MB），
断电时还可能只写了一半。换成 SQLite 后每条单独写入、有事务，ca ui 和 ca auto 同时读写也没问题；只用 Python 自带的 sqlite3。
plan.json、scan.json 这些人可能会看、会改的，继续用 JSON。"""
import json
import os
import sqlite3
import threading

DB_NAME = 'state.db'
_open = {}                     # 数据库路径 -> Store（最近用过的几个）
_open_lock = threading.Lock()
KEEP_OPEN = 4


class Store:
    def __init__(self, path):
        self.path = path
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, timeout=30, check_same_thread=False, isolation_level=None)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS kv (ns TEXT NOT NULL, k TEXT NOT NULL, v TEXT NOT NULL, PRIMARY KEY (ns, k))')

    def get(self, ns, key, default=None):
        with self.lock:
            row = self.db.execute('SELECT v FROM kv WHERE ns=? AND k=?', (ns, key)).fetchone()
        return default if row is None else json.loads(row[0])

    def has(self, ns, key):
        with self.lock:
            return self.db.execute('SELECT 1 FROM kv WHERE ns=? AND k=?', (ns, key)).fetchone() is not None

    def put(self, ns, key, value):
        v = json.dumps(value, ensure_ascii=False)
        with self.lock:
            self.db.execute('INSERT OR REPLACE INTO kv (ns, k, v) VALUES (?, ?, ?)', (ns, key, v))

    def put_many(self, ns, items):
        rows = [(ns, k, json.dumps(v, ensure_ascii=False)) for k, v in items]
        with self.lock:
            self.db.execute('BEGIN')
            try:
                self.db.executemany('INSERT OR REPLACE INTO kv (ns, k, v) VALUES (?, ?, ?)', rows)
                self.db.execute('COMMIT')
            except BaseException:
                self.db.execute('ROLLBACK')
                raise

    def keys(self, ns):
        with self.lock:
            return [r[0] for r in self.db.execute('SELECT k FROM kv WHERE ns=?', (ns,))]

    def count(self, ns):
        with self.lock:
            return self.db.execute('SELECT COUNT(*) FROM kv WHERE ns=?', (ns,)).fetchone()[0]

    def delete(self, ns, keys):
        keys = list(keys)
        with self.lock:
            self.db.execute('BEGIN')
            self.db.executemany('DELETE FROM kv WHERE ns=? AND k=?', [(ns, k) for k in keys])
            self.db.execute('COMMIT')
        return len(keys)

    def close(self):
        with self.lock:
            try:
                self.db.close()
            except sqlite3.Error:
                pass


def store(cfg):
    """这本书的数据库（同一进程里同一本书共用一个连接）。"""
    path = os.path.join(cfg['work'], DB_NAME)
    with _open_lock:
        st = _open.pop(path, None)
        if st is None:
            os.makedirs(cfg['work'], exist_ok=True)
            st = Store(path)
        _open[path] = st                         # 放到最后：最近用过
        while len(_open) > KEEP_OPEN:            # 排队处理很多本书时，不一直开着前面那些书的数据库
            _open.pop(next(iter(_open))).close()
    return st


def close_book(cfg):
    """关掉这本书的数据库（要删它所在的文件夹之前；Windows 上开着就删不掉）。"""
    with _open_lock:
        st = _open.pop(os.path.join(cfg['work'], DB_NAME), None)
    if st:
        st.close()


def close_all():
    with _open_lock:
        for st in _open.values():
            st.close()
        _open.clear()


def migrate_json(cfg, st, ns, fn):
    """旧版留下的 JSON 缓存（如 asr_cache.json）导进数据库，原文件改名为 .migrated 留底（不再使用）。只做一次。"""
    from .common import jload_cache
    p = os.path.join(cfg['work'], fn)
    if not os.path.exists(p):
        return 0
    data = jload_cache(p)
    items = [(k, v) for k, v in data.items() if not k.startswith('_')] if isinstance(data, dict) else []
    if items:
        st.put_many(ns, items)
    if os.path.exists(p):
        os.replace(p, p + '.migrated')
    if items:
        print(f'   已把 {fn} 里的 {len(items)} 条识别结果搬进 {DB_NAME}（以后每条单独写入，不再整份重写）', flush=True)
    return len(items)
