"""标题括号里的备注：规则去不干净的主播闲聊，交给本机大模型判断。

“（遇到某人）”“（突破境界）”是剧情提示，要留；“（周一也要活力满满）”“（发烧中，睡醒就发布呢）”
是主播对听众说的话，要去掉。这类话五花八门，关键词列不全，所以让大模型逐条判断，
结果存在 work/书名/title_notes.json，之后读标题时直接套用（改了也能手工编辑这个文件）。"""
import os, re
from .common import jdump, jload, unwrap, wpath

NOTE_RE = re.compile(r'[（(【\[〔][^（）()【】\[\]〔〕]*[）)】\]〕]')
# 序号、上下篇、大结局之类属于标题本身，不问大模型
KEEP_RE = re.compile(r'^[（(【\[〔]\s*(?:[0-9一二三四五六七八九十百上中下终完]+|大结局|结局|完结|番外|终章|序章|尾声)[篇章集]?\s*[）)】\]〕]$')
BATCH = 40


def notes_path(cfg):
    return wpath(cfg, 'title_notes.json')


def apply_notes(title, notes):
    s = NOTE_RE.sub(lambda m: ' ' if (notes or {}).get(m.group()) == 'drop' else m.group(), title)
    return unwrap(re.sub(r'\s+', ' ', s).strip())


def _ask(cfg, items):
    from .refine import ask_llm
    body = '\n'.join(f'{i + 1}. {t}' for i, t in enumerate(items))
    prompt = (f'下面是有声小说《{cfg["book"].get("title") or ""}》各集标题里括号中的备注。\n'
              '有的是剧情提示（本集发生了什么、出现了哪个人物/地点/事件），属于标题，要保留；\n'
              '有的是主播对听众说的话（问候、节日祝福、致谢、道歉、请假、更新说明、身体状况、日常闲聊、求打赏等），要去掉。\n'
              '拿不准时保留。只输出 JSON：{"drop": [要去掉的序号]}\n\n' + body)
    r = ask_llm(cfg, prompt, '标题备注')
    return {int(k) for k in r.get('drop', []) if str(k).lstrip('-').isdigit()}


def classify_notes(cfg, titles):
    """找出标题里还没判断过的括号备注，交给大模型。返回本次判为闲聊的条数；大模型不可用时返回 None。"""
    path = notes_path(cfg)
    notes = jload(path) if os.path.exists(path) else {}
    todo = sorted({m.group() for t in titles for m in NOTE_RE.finditer(t)} - set(notes))
    todo = [x for x in todo if not KEEP_RE.match(x)]
    if not todo:
        return 0
    dropped = 0
    for i in range(0, len(todo), BATCH):
        part = todo[i:i + BATCH]
        try:
            drop = _ask(cfg, part)
        except Exception:
            jdump(notes, path)
            return None
        for k, x in enumerate(part):
            notes[x] = 'drop' if k + 1 in drop else 'keep'
            dropped += k + 1 in drop
    jdump(notes, path)
    return dropped
