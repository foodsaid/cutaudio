"""文字规则：主播用语、推广关键词、开场白用语，报幕“第 N 集”和集数的匹配。只看文字，不碰音频。"""
import re
from .common import EP_UNIT_HEARD, cn2int


_NUM = '0-9零〇一二两兩三四五六七八九十百千'


ANN_RE = re.compile(rf'^[第地帝弟的]?[{_NUM},，、 ]{{1,14}}[{EP_UNIT_HEARD}]')


PUNC = re.compile(r'[\s,，。.!！?？、:：;；“”"\'《》〈〉（）()\[\]【】\-—…·]')


UNIT = EP_UNIT_HEARD


NUMBERED = re.compile(rf'第?([{_NUM}]{{1,12}})[{UNIT}]')


# 主播对听众说话时才会出现的词，分两档：
# SURE 在小说正文里几乎不会出现，出现一个就算；WEAK 正文里也可能有（“各位”“红包”“会员”…），要凑够 3 种才算。
SURE_KW = ('订阅|月票|推荐票|加更|断更|减更|催更|抽奖|专辑|评论区|五星好评|满分好评|兄弟姐妹们|'
           '推荐收听|已经听完|新书等你|新书见|新书上架|年会员|现金红包|我的主页|'
           '一直以来的支持|我播讲的|合播|下本书见|下一本书见|新书里见|千辛万苦才找到')


WEAK_KW = ('小伙伴|兄弟们|转发|朋友圈|点赞|好评|打赏|书友|收听|宝子|关注我|新书|更新|主播|听众|各位|大家好|会员|红包|留言|投票|免费|本集|下集|上集|'
           '番外|讲完|最后一集|支持|关注|谢谢你们|谢谢大家|跟大家|说明一下|录音|音质|这集|播讲的是')


# 主播插话的开场白：长广告几乎都这样起头
OPEN_KW = re.compile('(哈喽|嗨嗨|哈啰|hello).{0,8}(各位|大家|兄弟|小伙伴)|各位(兄弟|小伙伴)|大家好啊|插个话|我插一下')


# 正文中间插的平台水印：“您正在收听的是由某平台出品的某书”。一句话，前后都是正文，不是集尾广告的开始。
# 语音识别常丢字（“听的是由某平台出品的”）、或和后面的正文并成一句，所以看的是“其后是不是正文”，不只看字面
INSERT_RE = re.compile('出品|正在收听')


def _plat(cfg):
    """配置里 platform_words 给的平台名（听书平台、App 的名字），写成可拼进正则的 '|甲|乙'。"""
    return ''.join('|' + re.escape(str(w).strip()) for w in cfg.get('platform_words') or [] if str(w).strip())


def _sure(cfg):
    """确定用语 = 通用词 + 平台名 + 演播者名字 + 配置里 chat_words 给的本书专用词（如粉丝团名）。"""
    nar = PUNC.sub('', str(cfg['book'].get('narrator') or ''))
    extra = [nar] if len(nar) >= 2 else []
    extra += [str(w) for w in cfg.get('chat_words') or [] if str(w).strip()]
    return SURE_KW + _plat(cfg) + ''.join('|' + re.escape(w) for w in extra)


def chat_score(cfg, text):
    """文本里主播用语的强度：>=3 视为有主播插话。"""
    sure = _sure(cfg)
    return 3 * len(set(re.findall(sure, text))) + len(set(re.findall(WEAK_KW, text)))


def sure_idx(cfg, sents):
    """含“确定是主播用语”的句子下标。"""
    r = re.compile(_sure(cfg))
    return [i for i, (_, _, t) in enumerate(sents) if r.search(t)]


def gap_before(sents, j):
    return sents[j][0] - sents[j - 1][1] if j > 0 else 0.0


def is_chat(cfg, text):
    return chat_score(cfg, text) >= 3


# 念出来的片头介绍：“玄幻小说《示例书》多人有声剧，由某平台独家出品”“作者某某，演播某某”
CREDIT_RE = re.compile('出品|独家|有声剧|有声书|有声小说|多人剧|广播剧|演播|播讲|主播|作者|原著|制作|改编|同名小说|联合|FM|fm')


def intro_before(cfg, text):
    """报幕（集数对得上）之前的这段话可以整段剪掉吗：主播插话，或者念出来的片头介绍。"""
    return is_chat(cfg, text) or len(set(CREDIT_RE.findall(text))) >= 2


NEAR = 3      # 主播报的集数和文件编号差几集以内，仍认作本集报幕（主播报错号、平台多拆/少拆一集，常整段错开一两个数）


NEAR_START = 10  # 开口第一句就是“第几集”时放宽：整本书前面多了几个片花、主题曲文件，会整体错开好几个数


def _near(a, b, mod=None, near=NEAR):
    d = (a - b) % mod if mod else a - b
    if mod and d > mod // 2:
        d -= mod
    return abs(d) <= near


def num_match(d, num, lenient=False, near=NEAR):
    if d is None or d == PROMPT_NUM:
        return False
    if _near(d, num, near=near) or (num >= 100 and d >= 10 and _near(d % 100, num % 100, 100, near)):
        return True
    return lenient and d < 10 and _near(d, num % 10, 10, min(near, 4))    # 紧贴片头的报幕常被截掉前半，只能对上个位


def parse_num(t):
    m = re.search(rf'[{_NUM}]+', PUNC.sub('', t))
    try:
        return cn2int(m.group(0)) if m else None
    except Exception:
        return None


def find_numbered(words, num, span=False):
    """在带时间戳的词序列里找“第 num 集”（数字必须与集数相符）。返回结束秒或 None；span=True 时返回 (起, 止)。"""
    cum, owner = '', []
    for k, (w, a, b) in enumerate(words):
        t = PUNC.sub('', w)
        cum += t; owner += [k] * len(t)
    for m in NUMBERED.finditer(cum):
        try:
            d = cn2int(m.group(1))
        except Exception:
            continue
        if num_match(d, num):
            end = words[owner[m.end() - 1]][2]
            return (words[owner[m.start()]][1], end) if span else end
    return None


ANN_ANY = re.compile(rf'^[第地帝弟的]?[{_NUM}]{{1,14}}[{EP_UNIT_HEARD}]')


def _promo(cfg, t):
    return bool(re.search(PROMO_KW.pattern + _plat(cfg), t)) or chat_score(cfg, t) > 0


def drop_inserts(cfg, texts):
    """去掉正文中间的平台水印：含“出品/正在收听”的那句，如果同一句里水印后面、或紧接着的几句是正文（没有任何推广用语），
    就把水印部分删掉（整句都是水印则变成空串）。真正的片尾口播其后是作者/演播/订阅之类，不受影响。"""
    out = list(texts)
    for i in range(len(out) - 1, -1, -1):        # 从后往前：被拆成几句的水印，后半句先删，前半句再看就只剩正文
        t = out[i]
        ms = [m for m in INSERT_RE.finditer(t) if m.start() <= 40]
        if not ms:
            continue
        m = ms[-1]
        rest = re.sub(r'^的?\s*(《[^》]{0,20}》)?', '', t[m.end():])
        nxt = [y for y in (PUNC.sub('', x) for x in out[i + 1:]) if y][:5]
        if (len(PUNC.sub('', rest)) >= 10 and not _promo(cfg, rest)) or \
                (nxt and sum(map(len, nxt)) >= 10 and not any(_promo(cfg, x) for x in nxt)):
            out[i] = rest
    return out


# 没有固定片尾的书：集尾口播广告的关键词（比主播用语宽，只用来决定要不要问大模型）
PROMO_KW = re.compile('本集|播讲完毕|播放完毕|感谢.{0,4}收听|谢谢.{0,4}收听|订阅|月票|转发|朋友圈|评论|抽奖|红包|关注|专辑|主播|下集|下一集|'
                      '点赞|五星|好评|会员|片头|片尾|工作室|出品|演播|后期制作|后期老师|编剧')


GREET_RE = re.compile('大家好|哈喽|你们好|各位(听众|朋友|兄弟|小伙伴|书友)')


def greet_back(sents, k):
    """插话常以“大家好，我是某某，在此呢…”起头，这几句短、挨得紧，规则和大模型常把起点定在后面。
    往前看至多 3 句短句，其中有问候语就从问候语剪。"""
    best, j = k, k
    for _ in range(3):
        i = j - 1
        if i < 0 or gap_before(sents, j) > 1.5 or len(PUNC.sub('', sents[i][2])) > 10:
            break
        j = i
        if GREET_RE.search(sents[i][2]):
            best = i
    return best


PROMPT_NUM = 1234
