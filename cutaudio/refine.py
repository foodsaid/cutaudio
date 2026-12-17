"""第 3 步：精修切点。
片头：模板区域之后用语音识别找“第N集(+标题)”报幕，剪到其后的静音处。
片尾：从“片尾前最后一句人声结束”处开始剪（连同过场音效）。
可选：没有固定片尾的书，用语音识别 + 本地大模型判断集尾的口播广告。
"""
import os, re, csv, difflib, time
import numpy as np
from .common import SR, jdump, jload, load_scan, quiet_point, wpath, jload_cache
# 语音识别和文字规则分别在 asr.py、words.py；这里照旧能用原来的名字（R.vad、R.is_chat ……）
from .words import ANN_ANY, ANN_RE, NEAR_START, NUMBERED, OPEN_KW, PROMO_KW, PUNC, SURE_KW, WEAK_KW, _NUM, _plat, chat_score, drop_inserts, find_numbered, gap_before, greet_back, intro_before, is_chat, num_match, parse_num, sure_idx  # noqa: F401
from .asr import ANN_PROMPT, HALLU, NEUTRAL_PROMPT, _S, _lock, _tl, asr_cached, asr_flush, asr_model, asr_segments, parroted, preload_gpu_libs, seg_words, transcribe_long, transcribe_words, use_qwen, vad  # noqa: F401


def ann_words(cfg, key, x):
    """报幕窗口逐字识别（带缓存）。两种毛病要补救：
    模型照抄了示例提示——不带示例提示重新识别；
    带着示例提示时，大模型常常念完“第几集”就不往下写了——后面明明还有人声，就把后面单独识别补上
    （报幕后面是不是主播插话，全靠这一段）。"""
    words = asr_cached(cfg, key, lambda: transcribe_words(cfg, x, ANN_PROMPT))
    if use_qwen(cfg):
        return words                             # 下面几种补救都是针对 Whisper 的毛病
    if parroted(words):
        words = asr_cached(cfg, key + ':np', lambda: transcribe_words(cfg, x, NEUTRAL_PROMPT))
    if HALLU.search(''.join(w[0] for w in words)):
        # 整段被认成幻听句（主播闲聊上常见）：加人声过滤再认一次（实测换提示没用，加过滤就能逐句认出来）
        alt = asr_cached(cfg, key + ':vf', lambda: [
            w for z in asr_segments(cfg, x, initial_prompt=ANN_PROMPT, condition_on_previous_text=False, vad_filter=True)
            if not HALLU.search(z.text) for w in seg_words(z)])
        if not HALLU.search(''.join(w[0] for w in alt)) and len(alt) >= len(words) // 2:
            words = alt
    if x is None:
        return words
    W = len(x) / SR
    last = max((b for _, _, b in words), default=0.0)
    if W - last > 3.0:
        vs = [v for v in vad(x[int(last * SR):]) if v[1] - v[0] > 0.3]
        if vs and sum(b - a for a, b in vs) > 1.0:
            t0 = last + max(0.0, vs[0][0] - 0.2)
            # 补的这段用人声过滤；整句是幻听（“请不吝点赞订阅……”）的扔掉。带着“有声小说”的提示时，
            # 主播的闲聊常被整段认成幻听句，认出来的太少就不带提示再认一次，取认出来更多的一次
            y = x[int(t0 * SR):]

            def rest(prompt):
                segs = asr_segments(cfg, y, initial_prompt=prompt, condition_on_previous_text=False, vad_filter=True)
                return [w for z in segs if not HALLU.search(z.text) for w in seg_words(z)]
            span = lambda ws: sum(b - a for _, a, b in ws)
            more = asr_cached(cfg, key + f':rest{t0:.2f}h', lambda: rest(NEUTRAL_PROMPT))
            voiced = sum(b - a for a, b in vs)
            if voiced - span(more) > min(5.0, 0.5 * voiced):
                alt = asr_cached(cfg, key + f':rest{t0:.2f}n', lambda: rest(None))
                if span(alt) > span(more):
                    more = alt
            words = list(words) + [(w, a + t0, b + t0) for w, a, b in more]
    return words


def find_announcement(words, title):
    """返回 (报幕结束秒, 文本, 是否含标题)；找不到返回 None。
    报幕通常在 3 秒内开口；前面垫着几秒音乐时可以晚到 10 秒，但必须是开口第一句。"""
    if not words or words[0][1] > 10.0:
        return None
    t_first = words[0][1]
    cum, end, k_end = '', None, None
    for k, (w, a, b) in enumerate(words):
        if a > t_first + 6.0:
            break
        cum += PUNC.sub('', w)
        if ANN_RE.match(cum) and re.search(rf'[{_NUM}]', cum):
            end, k_end = b, k
            # “集”字可能被拆到下一个词里，继续吞掉紧跟的单位字
            break
        if len(cum) > 16:
            break
    if end is None:
        return None
    text, has_title = cum, False
    t = PUNC.sub('', re.sub(r'[（(][^）)]*[）)]', '', title or ''))
    if len(t) >= 2:
        best, cum2 = (0, None, ''), ''
        for k in range(k_end + 1, min(len(words), k_end + 1 + len(t) + 4)):
            w, a, b = words[k]
            if a - end > 1.5 and not cum2:
                break
            cum2 += PUNC.sub('', w)
            r = difflib.SequenceMatcher(None, cum2, t).ratio()
            if r > best[0]:
                best = (r, b, cum2)
            if len(cum2) > len(t) + 3:
                break
        if best[0] >= 0.5:
            end, text, has_title = best[1], cum + ' ' + best[2], True
    elif not t:
        # 文件名里没有标题，报幕却念了标题（“第一回 某某某某”）：紧跟集数、连着念的一小段，
        # 而且念完有一个明显的长停顿（常垫着过场音乐），才认作标题；正文句子之间不会停这么久
        phrase, last = '', end
        for k in range(k_end + 1, len(words)):
            w, a, b = words[k]
            if a - last > (1.5 if not phrase else 0.8) or b - end > 5.0:   # 集数和标题之间常停顿一下
                break
            phrase += PUNC.sub('', w)
            last = b
        nxt = next((a for w, a, b in words if a > last + 0.05), None)
        if phrase and len(phrase) <= 14 and nxt is not None and nxt - last >= 2.0:
            end, text, has_title = last, cum + ' ' + phrase, True
    return end, text, has_title


def skip_sting(seg, words, b):
    """报幕念完到正文开口之间如果隔了 1.5 秒以上（多是过场音乐），返回正文开口前的位置，否则 None。
    用人声检测确认这段里确实没人说话，免得语音识别的时间戳出错时剪掉正文。"""
    nxt = next((a for w, a, _ in words if a > b + 0.3), None)
    if nxt is None or not (1.5 <= nxt - b <= 10.0):
        return None
    vs = vad(seg[int(b * SR):int((nxt + 0.2) * SR)])
    first = b + vs[0][0] if vs else nxt
    if first < nxt - 0.5:
        return None
    return first


BOOK_END = 3  # 全书最后几集按“书尾”处理
RV = 10      # 精修结果缓存的版本：规则改了就加 1，已做过的集按新规则重算（语音识别结果有缓存，很快）


def rules_version(cfg):
    """精修缓存的版本：规则改了、或者换了识别引擎（Whisper <-> Qwen3-ASR），旧结果都要重算。"""
    return f'qwen{RV}' if use_qwen(cfg) else RV


# 快模型的结果里，哪些标记值得换主模型重做：剪口靠语音识别、程序自己也拿不准的。
# 片头剪得比全书一般长短差很多，也常是快模型听错了。“开头插话20秒已剪”“片头前有6秒内容”“片尾剪切时长异常”
# 这类只是记录情况（靠集数、片头片尾模板定的），换模型也不会变
RECHECK = re.compile('建议试听|未发现片尾|疑似|未能确定|^ALT|片头剪切时长异常')


LLM_CALLS = {}          # 书的工作目录 -> {用途: 次数}：按书分开记，排队处理时不会记到下一本书头上


def llm_record(cfg):
    """把这本书这段时间问大模型的次数加进 work/书名/llm_stats.json（处理报告用；只看配置会误以为“用了”）。"""
    with _lock:
        calls = LLM_CALLS.pop(cfg.get('work', ''), {})
    if not calls:
        return
    spath = wpath(cfg, 'llm_stats.json')
    stats = jload_cache(spath)
    for k, v in calls.items():
        stats[k] = stats.get(k, 0) + v
    jdump(stats, spath)


def ask_llm(cfg, prompt, purpose='其他'):
    """问本机大模型（Ollama 或 OpenAI 兼容接口，见 llm.py），返回按用途检查过的 JSON；回答不合格会抛异常，调用处当作拿不准。"""
    from .llm import chat_json
    with _lock:
        d = LLM_CALLS.setdefault(cfg.get('work', ''), {})
        d[purpose] = d.get(purpose, 0) + 1
    return chat_json(cfg, prompt, purpose)


def _ask_start(cfg, part):
    body = '\n'.join(f'{i + 1}. {t}' for i, (_, _, t) in enumerate(part))
    prompt = (f'下面是有声小说《{cfg["book"].get("title") or ""}》某一集开头部分的逐句语音转写（可能有错别字）。\n'
              '开头可能有一段主播直接对听众说的话（问候、解释更新、道歉、求订阅/月票/评论、活动、报集数等），之后才进入小说正文。\n'
              '小说正文包括叙述和人物对话。请找出正文开始的那一句的序号；如果第 1 句就是正文，回答 1；如果全部都不是正文，回答 0。\n'
              '只输出 JSON：{"first": 序号}\n\n' + body)
    try:
        k = int(ask_llm(cfg, prompt, '片头插话').get('first', 1))
    except Exception:
        return None
    return k - 1 if 1 <= k <= len(part) else None


def llm_story_start(cfg, sents):
    """开头有主播插话时：让大模型指出正文从第几句开始。返回句子下标或 None。
    问两次（全文一次、只给起点附近一次），两次答案一致才采信。"""
    part = sents[:220]
    k = _ask_start(cfg, part)
    if not k:
        return None
    lo = max(0, k - 8)
    k2 = _ask_start(cfg, part[lo:k + 8])
    return k if k2 is not None and lo + k2 == k else None


def story_onset(lx, t_prev, t_next):
    """插话最后一句(t_prev)到正文第一句(t_next)之间定切点。
    语音识别可能漏掉其中一段，所以用人声检测：第一个 2 秒以上的停顿之后的人声起点才是正文。"""
    if t_next - t_prev >= 6.0:
        vs = vad(lx[int(t_prev * SR):int(t_next * SR)], min_sil=300)
        prev = 0.0
        for a, b in vs + [(t_next - t_prev, t_next - t_prev)]:
            if a - prev >= 2.0:
                t_next = t_prev + a
                break
            prev = b
    q, _ = quiet_point(lx, max(t_prev + 0.05, t_next - 0.6), t_next + 0.1)
    return q


def story_after_chat(cfg, lx, sents, last):
    """一段以主播插话开头的转写：正文从哪句开始。规则（最后一句主播用语之后的长停顿）和大模型各给一个起点，
    互相校验。返回 (切点秒, 依据, 两者是否一致) 或 None。last：已经听到最长，不再往后听。"""
    su = sure_idx(cfg, sents)
    jr = next((j for j in range(su[-1] + 1, len(sents)) if gap_before(sents, j) >= 2.5), None) if su else None
    k = llm_story_start(cfg, sents) if cfg['llm']['enabled'] else None
    # 保险：被剪掉的部分必须确有主播用语，正文起点之后的 8 句里不能再有
    if k and not (is_chat(cfg, ''.join(t for _, _, t in sents[:k])) and
                  not is_chat(cfg, ''.join(t for _, _, t in sents[k:k + 8]))):
        k = None
    if jr is not None and k is None and not (gap_before(sents, jr) >= 4.0 and jr - su[-1] <= 8):
        jr = None                              # 没有大模型佐证时，只认紧跟推广用语的很长停顿
    c = [j for j in (jr, k) if j]
    # 只听了 2 分钟时要求更严：规则与大模型一致、且其后再没有主播用语；否则继续往后听
    sure = jr and jr == k and not is_chat(cfg, ''.join(t for _, _, t in sents[jr:]))
    if not (c and sents[min(c)][0] < len(lx) / SR - 20 and (last or sure)):
        return None
    j = min(c)                                 # 两者不一致时取剪得少的
    by = '停顿规则+大模型一致' if jr == k else ('停顿规则' if j == jr else '大模型判定')
    return story_onset(lx, sents[j - 1][1], sents[j][0]), by, jr == k


def chat_after(cfg, e, src, t_from):
    """从本集第 t_from 秒（报幕念完处）往后听，主播插话之后正文从哪开始。返回 (相对 t_from 的秒数, 依据, 是否一致) 或 None。"""
    if src is None:
        return None
    from .scan import decode_range
    L = e['end'] - e['start']
    t0 = e['start'] + t_from
    for long_len in (120.0, float(cfg.get('head_listen', 420))):
        long_len = min(long_len, max(30.0, L - t_from - 60))
        lx = decode_range(src['path'], src['spp'], t0, t0 + long_len)
        sents, _ = transcribe_long(cfg, lx)
        if not sents or not is_chat(cfg, ''.join(t for a, _, t in sents if a < 90)):
            return None
        last = long_len >= float(cfg.get('head_listen', 420)) - 1 or long_len < 119
        r = story_after_chat(cfg, lx, sents, last)
        if r or last:
            return r
    return None


def ann_before(cfg, e, x, base):
    """片头模板的最后几秒里有没有“第N集/章/回…”开口：每集都在片头音乐末尾的同一位置报集数时，
    指纹模板会把报幕的前半截也算进片头。返回报幕开口处（窗口内秒数）或 None。只在保留报幕时用。"""
    c0 = max(0.0, base - 8.0)
    clip = x[int(c0 * SR):int((base + 3.0) * SR)]
    if len(clip) < SR:
        return None
    words = ann_words(cfg, f"hp{e['idx']}:{base:.2f}", clip)
    words = [tuple(w) for w in words if not HALLU.search(w[0])]
    hit, k = None, 0
    while k < len(words):
        w, a, b = words[k]
        if c0 + a > base + 0.5:
            break
        cum = PUNC.sub('', ''.join(v for v, _, _ in words[k:k + 8]))[:16]
        m = ANN_ANY.match(cum)
        if m and re.search(rf'[{_NUM}]', cum[:6]):
            hit = c0 + a                      # 取最后一处：片头里念的书名、作者之后才是报集数
            n, k2 = 0, k                      # 跳过这次报幕用掉的词，免得“第四集”里的“四集”再算一次
            while k2 < len(words) and n < m.end():
                n += len(PUNC.sub('', words[k2][0])); k2 += 1
            k = max(k + 1, k2)
            continue
        k += 1
    return hit


def ann_then_sting(cfg, e, x, base):
    """这一集是不是开口就报“第N集（+标题）”，后面才是每集一样的音乐：那段音乐是报幕后的过场，不是片头。
    指纹分不出两者，当片头剪会连报幕、甚至音乐后的头几个字一起剪掉。
    开口第一段话要短、后面隔着 1.5 秒以上没人说话，这段话又是和集数对得上的报幕才算。"""
    pre = e['head_pre']
    vs = vad(x[int(pre * SR):int((base + 3.0) * SR)])
    if not vs:
        return False
    a, b = vs[0]
    for s, t in vs[1:]:
        if s - b >= 1.5:
            break
        b = t
    if b - a > 8.0 or pre + b > base - 1.5:
        return False
    clip = np.concatenate([x[int(max(0.0, pre + a - 0.3) * SR):int((pre + b + 0.3) * SR)], np.zeros(SR // 2, np.float32)])
    t = PUNC.sub('', ''.join(w[0] for w in ann_words(cfg, f"hs{e['idx']}:{base:.2f}", clip)))
    m = ANN_RE.match(t)
    if not m:
        return False
    if num_match(parse_num(t), int(e['num']), near=NEAR_START):
        return True
    title = PUNC.sub('', e.get('title') or '')                # 集数报错了、标题对得上：也是本集的报幕
    return len(title) >= 3 and difflib.SequenceMatcher(None, t[m.end():], title).ratio() >= 0.7


def story_over_intro(e, x, base):
    """纯音乐片头的尾巴压着正文开口：片头里从没有人说话，直到结束前 1.5 秒内才开口，那就是正文。返回开口处或 None。"""
    pre = e['head_pre']
    vs = vad(x[int(pre * SR):int((base + 1.0) * SR)])
    if not vs or vs[-1][1] <= base - pre + 0.1:       # 没人说话，或者片头结束前就说完了
        return None
    s = pre + vs[0][0]
    return s if base - 1.5 <= s < base - 0.1 else None


def refine_head(cfg, e, reg, x, src=None):
    """x：头部窗口 PCM(float)。返回 (剪到本集第几秒, 说明, 标记列表)。
    规则：片头之后一直“听”到与集数相符的报幕为止；中间主播的插话一并剪掉。"""
    pre = e['head_pre']
    has_intro = 'head_end' in reg
    base = pre + reg['head_end'] if has_intro else pre
    if has_intro and ann_mode(cfg) != 'off' and ann_then_sting(cfg, e, x, base):
        has_intro, base, reg = False, pre, {}     # 当作没有片头，按“报幕 + 过场音乐”处理
    elif has_intro:
        s = story_over_intro(e, x, base)
        if s is not None:
            base = max(pre, s - 0.3)
    flags = []
    if reg.get('head_note'):
        flags.append(reg['head_note'])
    tag = '片头+' if has_intro else ''
    if ann_mode(cfg) == 'off':
        if not has_intro:
            return 0.0, '', flags
        q, db = quiet_point(x, base - 0.3, base + 0.5)
        return max(0.0, q - pre), '片头', flags
    seg = x[int(base * SR):int((base + 30) * SR)]
    if len(seg) < SR:
        return (max(0.0, base - pre), '片头', flags) if has_intro else (0.0, '', flags)
    words = ann_words(cfg, f"h{e['idx']}:{base:.2f}", seg)
    words = [tuple(w) for w in words if not HALLU.search(w[0])]
    _S.ht = re.sub(r'\s+', '', ''.join(w for w, _, _ in words))[:80]     # 留着书名号：认别的书要用
    _S.ann = None
    ep = base - pre                               # 窗口内秒数 + ep = 本集内秒数
    _S.ann_pre = None
    if has_intro and ann_mode(cfg) == 'keep':
        t = ann_before(cfg, e, x, base)
        if t is not None:
            _S.ann_pre = t - pre
    ann = find_announcement(words, e['title'])
    a_start = words[0][1] if ann else None
    if not ann:
        # 30 秒整段识别时，开头的时间戳偶尔会错乱；只拿前 12 秒再识别一次
        w12 = ann_words(cfg, f"h12_{e['idx']}:{base:.2f}", seg[:12 * SR])
        ann = find_announcement([tuple(w) for w in w12], e['title'])
        a_start = w12[0][1] if ann else None
    text30 = PUNC.sub('', ''.join(w for w, _, _ in words))
    if ann and (num_match(parse_num(ann[1]), e['num'], lenient=True, near=NEAR_START) or ann[2]):
        b, text, has_title = ann
        _S.ann = (ep + a_start, ep + b)
        rest = PUNC.sub('', ''.join(w for w, a, _ in words if a >= b))
        vs = vad(seg[:int(min(len(seg) / SR, b + 2) * SR)])
        ve = [v1 for v0, v1 in vs if v0 < b + 0.1 and b - 0.35 <= v1 <= b + 0.6]
        tgt = ve[0] if ve else b
        st = skip_sting(seg, words, b)
        if st is not None:
            q, db = quiet_point(x, base + st - 0.5, base + st - 0.05)
            if is_chat(cfg, rest):
                flags.append('报幕后疑似还有主播插话')
            return max(0.0, q - pre), tag + f'报幕「{text[:16]}」+过场{st - b:.1f}s', flags
        q, db = quiet_point(x, base + tgt - 0.05, base + tgt + 0.45)
        if is_chat(cfg, rest):
            # 报幕之后主播还在说（“这是番外的最后一集，我千辛万苦才找到……”）：接着往后听，找正文起点
            r = chat_after(cfg, e, src, base - pre + tgt)
            if r:
                q2, by, agree = r
                flags.append(f'报幕后插话{q2:.0f}秒（{by}）' + ('' if agree else '，切点可能偏早，建议试听'))
                return max(0.0, base - pre + tgt + q2), tag + f'报幕「{text[:16]}」+主播插话{q2:.0f}s({by})', flags
            flags.append('报幕后疑似还有主播插话')
        if db > -38:
            flags.append('报幕后无明显停顿')
        return max(0.0, q - pre), tag + f'报幕「{text[:16]}」', flags
    chat30 = is_chat(cfg, text30)
    alt = None
    # 补救 1（便宜）：报幕紧贴片头、整段识别被吞掉时，把第一段人声单独拿出来识别
    vs = vad(seg[:9 * SR])
    if not chat30 and vs and vs[0][0] < 1.5 and 0.3 <= vs[0][1] - vs[0][0] <= 3.5:
        a, b = vs[0]
        clip = np.concatenate([np.zeros(SR // 3, np.float32), seg[int(max(0, a - 0.1) * SR):int((b + 0.15) * SR)],
                               np.zeros(SR // 3, np.float32)])
        sg, _ = asr_model(cfg).transcribe(clip, language='zh', initial_prompt=ANN_PROMPT,
                                          condition_on_previous_text=False)
        t = PUNC.sub('', ''.join(z.text for z in sg))
        if parroted([(t,)]):
            sg, _ = asr_model(cfg).transcribe(clip, language='zh', initial_prompt=NEUTRAL_PROMPT,
                                              condition_on_previous_text=False)
            t = PUNC.sub('', ''.join(z.text for z in sg))
        gap = vs[1][0] - b if len(vs) > 1 else 9.0
        if ANN_RE.match(t) and num_match(parse_num(t), e['num'], lenient=True, near=NEAR_START):
            _S.ann = (ep + a, ep + b)
            q, db = quiet_point(x, base + b - 0.05, base + b + min(0.45, max(0.1, gap)))
            return max(0.0, q - pre), tag + f'报幕「{t[:16]}」', flags
        if 0.4 <= b - a <= 3.2 and gap >= 0.3 and not use_qwen(cfg):      # 补救 3 的候选：短句 + 其后有明显停顿
            st = skip_sting(seg, words, b)           # 短句后垫着过场音乐：剪到正文开口
            if st is not None:
                q, db = quiet_point(x, base + st - 0.5, base + st - 0.05)
            else:
                q, db = quiet_point(x, base + b - 0.05, base + b + min(0.45, gap))
            alt = f'ALT:{max(0.0, q - pre):.3f}:{ep + a:.3f}'      # 推断的报幕：剪到其后 / 它开口处
    # 补救 2（贵）：常规位置没有对得上集数的报幕，放长时间继续听，直到听到本集集数
    sp = find_numbered(words, e['num'], span=True)
    t_end = sp[1] if sp else None
    if t_end is not None and t_end > 8 and not intro_before(cfg, ''.join(w for w, _, b in words if b <= t_end)):
        t_end = None
    if t_end is not None:
        _S.ann = (ep + sp[0], ep + sp[1])
    lx, sents = seg, []
    # 单模型听得准：开头这段里没有主播的话、也没有片头介绍，就是没报集数，不用再往后听两分钟
    if t_end is None and src is not None and (not use_qwen(cfg) or chat30 or intro_before(cfg, text30)):
        from .scan import decode_range
        L = e['end'] - e['start']
        t0 = e['start'] + (base - pre)
        # 先听 2 分钟；有主播用语却还没听到集数，再听到 head_listen 为止
        chat = False
        for long_len in ((60.0, 120.0) if use_qwen(cfg) else (120.0,)) + (float(cfg.get('head_listen', 420)),):
            long_len = min(long_len, max(30.0, L - (base - pre) - 60))
            if len(lx) / SR >= long_len - 1:
                break
            lx = decode_range(src['path'], src['spp'], t0, t0 + long_len)
            sents, lwords = transcribe_long(cfg, lx)
            sp = find_numbered(lwords, e['num'], span=True)
            t_end = sp[1] if sp else None
            if t_end is not None and t_end > 8 and not intro_before(cfg, ''.join(t for a, _, t in sents if a < t_end)):
                t_end = None
            if t_end is not None:
                _S.ann = (ep + sp[0], ep + sp[1])
                q, db = quiet_point(lx, t_end - 0.05, t_end + 0.45)
                how = tag + (f'主播插话{q:.0f}s+' if q > 8 else '') + '报幕(按集数找到)'
                if q > 8:
                    flags.append(f'开头插话{q:.0f}秒已剪')
                return max(0.0, base - pre + q), how, flags
            chat = is_chat(cfg, ''.join(t for a, _, t in sents if a < 90))
            if not chat:
                break
            # 有主播用语、却没有报幕收尾。规律：插话是后期拼进去的，结束后有一个长停顿才进正文。
            # 规则给一个起点（最后一句推广用语之后的第一个长停顿），大模型再给一个，互相校验。
            last = long_len >= float(cfg.get('head_listen', 420)) - 1 or long_len < (59 if use_qwen(cfg) else 119)
            r = story_after_chat(cfg, lx, sents, last)
            if r:
                q, by, agree = r
                flags.append(f'开头插话{q:.0f}秒（{by}）' + ('' if agree else '，切点可能偏早，建议试听'))
                return max(0.0, base - pre + q), tag + f'主播插话{q:.0f}s({by})', flags
        if chat:
            flags.append('开头疑似主播插话，未能确定正文起点')
    elif t_end is not None:
        q, db = quiet_point(seg, t_end - 0.05, t_end + 0.45)
        if is_chat(cfg, ''.join(w for w, a, _ in words if a >= t_end)):
            # 报幕之后主播还在说（“讲这集之前，我先跟大家说明一下情况……”）：接着往后听，找正文起点
            r = chat_after(cfg, e, src, base - pre + q)
            if r:
                q2, by, agree = r
                flags.append(f'报幕后插话{q2:.0f}秒（{by}）' + ('' if agree else '，切点可能偏早，建议试听'))
                return max(0.0, base - pre + q + q2), tag + f'报幕(按集数找到)+主播插话{q2:.0f}s({by})', flags
            flags.append('报幕后疑似还有主播插话')
        if not has_intro and t_end > 3:
            flags.append(f'开头{q:.0f}秒片头口播已剪（和全书片头不同），建议试听')
            return max(0.0, base - pre + q), '片头口播+报幕(按集数找到)', flags
        return max(0.0, base - pre + q), tag + '报幕(按集数找到)', flags
    if flags and '未能确定' in flags[-1]:
        pass
    elif alt:
        flags.append(alt)
    if has_intro:
        q, db = quiet_point(x, base - 0.3, base + 0.5)
        return max(0.0, q - pre), '片头', flags
    return 0.0, '', flags


def story_after(cfg, e, y, t):
    """y 窗口内 t 秒之后的 30 秒是不是小说正文（不是主播插话/推广）。跳过开头 1.5 秒（插播本身的尾巴）。"""
    seg = y[int((t + 1.5) * SR):int(min(len(y) / SR, t + 32) * SR)]      # 跳过插播本身的尾巴
    if len(seg) < 8 * SR:
        return False

    def _t():
        zs = asr_segments(cfg, seg, words=False, vad_filter=True, condition_on_previous_text=False,
                          initial_prompt='以下是普通话有声小说的录音。')
        return [[float(z.start), z.text.strip()] for z in zs]
    zs = asr_cached(cfg, f"s{e['idx']}:{t:.1f}:v2", _t)
    txt = PUNC.sub('', ''.join(drop_inserts(cfg, [x for a, x in zs if not HALLU.search(x)])))
    kw = re.compile(PROMO_KW.pattern + _plat(cfg))
    # 宁可少剪：其后只要有话、又没有任何推广/插话用语，就当正文（识别常只出几个字，不能因为字少就当成不是正文）。
    # 几乎没有人声（音乐、静音）时才照常从这里剪，剪掉的也不是正文
    # 关键词要两种以上才算：单个词正文里也会有（修炼境界“筑基后期”、人物说“好评”）
    return len(txt) >= 4 and not is_chat(cfg, txt) and len(set(kw.findall(txt))) < 2


def over_music(y, raw):
    """片尾音乐垫在最后一句正文下面就响起来了：指纹定的剪口会落在这句话中间。
    剪口处正有人说话、1.5 秒内说完、其后到结尾再没有人声时，返回这句话说完的时间，否则 None
    （其后还有人声的，是念出来的片尾，照旧剪）。"""
    vs = vad(y[int(max(0.0, raw - 6) * SR):])
    if not vs:
        return None
    a, b = vs[-1][0] + max(0.0, raw - 6), vs[-1][1] + max(0.0, raw - 6)
    return b if a < raw - 0.1 and raw + 0.1 < b <= raw + 1.5 else None


def refine_tail(cfg, e, reg, y, src=None):
    """y：尾部窗口 PCM(float)。返回 (从本集第几秒开始剪, 说明, 标记列表)。"""
    L = e['end'] - e['start']
    flags = []
    if 'tail_start' not in reg:
        return L, '', flags
    W, post = len(y) / SR, e['tail_post']
    shift = L - (W - post)                           # 窗口内时间 + shift = 本集内时间
    # 片尾指纹可能有好几处命中：最早一处其后还有大段内容时，先听一下其后是不是正文。
    # 是正文，说明那是正文中间插的平台水印（“您正在收听的是由某平台出品的……”），不能从那里剪，换下一处。
    cands = reg.get('tail_cands') or [[reg['tail_start'], None, reg.get('tail_score', 0)]]
    chosen, skipped = None, 0
    for c0, c1, _ in cands:
        if c1 is not None and L - c1 > 30 and story_after(cfg, e, y, c1 - shift):
            skipped += 1
            continue
        chosen = (c0, c1)
        break
    if chosen is None:
        flags.append('片尾指纹只在正文中间对上（插播水印），未剪片尾')
        return L, '', flags
    if chosen[1] is not None and L - chosen[1] > 15:
        flags.append(f'片尾后还有{L - chosen[1]:.0f}秒内容')
    elif chosen[1] is None and reg.get('tail_note'):
        flags.append(reg['tail_note'])
    raw = chosen[0] - shift
    cut, how = raw, '片尾' + (f'(跳过正文中的插播{skipped}处)' if skipped else '')
    if cfg['trim_tail_sfx'] and raw > 1:
        lo = max(0.0, raw - 6)
        vs = vad(y[int(lo * SR):int(raw * SR)])
        last = lo + vs[-1][1] if vs else None
        if last is not None and last + 0.25 < raw - 0.3:
            cut, _ = quiet_point(y, last + 0.2, min(last + 0.55, raw))
            how = f'片尾+过场音效{raw - cut:.1f}s'
        else:
            cut, _ = quiet_point(y, raw - 0.25, raw + 0.1)
            end = over_music(y, raw)
            if end is not None:
                cut, _ = quiet_point(y, end + 0.1, min(end + 0.5, len(y) / SR))
    # 固定片尾之前的 30 秒里如果确有主播用语，才让大模型找出插话从哪一句开始
    if cfg['llm']['enabled'] and raw > 8:
        lo = max(0.0, raw - 30)
        def _t():
            qs, _ = asr_model(cfg).transcribe(y[int(lo * SR):int(raw * SR)], language='zh', vad_filter=True,
                                              condition_on_previous_text=False, initial_prompt='以下是普通话有声小说的录音。')
            return [z.text for z in qs]
        ts = asr_cached(cfg, f"t{e['idx']}:{raw:.2f}", _t)
        txt = ''.join(drop_inserts(cfg, [t for t in ts if not HALLU.search(t)]))
        if is_chat(cfg, txt) or any(HALLU.search(t) for t in ts):
            yy, off = y[:int(raw * SR)], 0.0
            _S.fb = None
            q, note = llm_promo_tail(cfg, e, yy, chat=True, prefilter=False)
            fb0 = _S.fb
            if (q is not None or '整段' in note or '未能确定' in note) and src is not None:
                # 插话常比分析窗口长得多：往前多听，用更完整的上下文重新定起点
                from .scan import decode_range
                t1 = e['start'] + raw + shift
                t0 = max(e['start'] + 30, t1 - float(cfg.get('tail_listen', 900)))
                y2 = decode_range(src['path'], src['spp'], t0, t1)
                q2, note2 = llm_promo_tail(cfg, e, y2, chat=True, prefilter=False)
                off2 = raw - (t1 - t0)
                fb0 = fb0 if q2 is not None or _S.fb is None else min(x for x in (fb0, _S.fb + off2) if x is not None)
                if q2 is not None and (q is None or q2 + off2 < q):
                    q, note, off = q2, note2, off2
            if q is None and fb0 is not None and fb0 < cut:
                q, off, note = fb0, 0.0, '插话可能更长，只剪了确认的部分，建议试听'
            if q is not None and q + off < cut:
                flags.append(f'片尾前插话{cut - q - off:.0f}秒（{note}）')
                how = f'主播插话{cut - q - off:.0f}s+' + how
                cut = q + off
            elif note:
                flags.append('片尾前疑似主播插话：' + note)
    return max(0.0, cut + shift), how, flags


def tail_sentences(cfg, y):
    """转写集尾。叠在音乐上的结束语容易被人声过滤漏掉，所以最后 45 秒不加过滤再识别一遍补漏。"""
    m = asr_model(cfg)
    sents = transcribe_long(cfg, y)[0]
    if use_qwen(cfg):
        return sents
    W = len(y) / SR
    off = max(0.0, W - 45)
    last = sents[-1][1] if sents else 0.0
    for vf in (False, True):      # 不加过滤偶尔整段识别成幻听，这时再加过滤听一遍
        segs, _ = m.transcribe(y[int(off * SR):], language='zh', vad_filter=vf, condition_on_previous_text=False,
                               initial_prompt='以下是普通话有声小说的录音。')
        more = [(off + float(s2.start), off + float(s2.end), s2.text.strip()) for s2 in segs
                if s2.text.strip() and off + float(s2.start) >= last + 0.5 and not HALLU.search(s2.text)]
        if more:
            sents = sents + more
            break
    return sents + end_more(cfg, y, sents[-1][1] if sents else 0.0)


def end_more(cfg, y, last):
    """集尾最后一句之后还剩几秒：单独识别这一小段。叠在片尾音乐上的“感谢您的收听，请听下集”
    放在长片段里识别常被整句丢掉，单独听就认得出来。返回 [(起, 止, 文本)]（窗口内秒数）。"""
    W = len(y) / SR
    if W - last < 2.5 or use_qwen(cfg):
        return []
    off = max(0.0, last - 0.3)
    for vf in (True, False):
        segs, _ = asr_model(cfg).transcribe(y[int(off * SR):], language='zh', vad_filter=vf,
                                            condition_on_previous_text=False, initial_prompt='以下是普通话有声小说的录音。')
        more = [(off + float(z.start), off + float(z.end), z.text.strip()) for z in segs
                if z.text.strip() and off + float(z.end) > last + 0.3 and not HALLU.search(z.text)]
        if more:
            return more
    return []


def llm_promo_tail(cfg, e, y, chat=False, prefilter=True):
    """见 _promo_inner。chat 模式下另有一条纯规则：长插话以“哈喽各位／各位兄弟”之类的开场白起头，
    且其后一直是主播在说；它和大模型的结果谁更早用谁。"""
    _S.ls = None
    q, note = _promo_inner(cfg, e, y, chat, prefilter)
    sents = _S.ls
    if chat and sents:
        op = [i for i, (_, _, t) in enumerate(sents) if OPEN_KW.search(t)]
        if op and is_chat(cfg, ''.join(t for _, _, t in sents[op[0]:])):
            j = op[0]
            if j > 0 and re.search('哈喽|嗨|哈啰', sents[j - 1][2]) and sents[j][0] - sents[j - 1][0] < 3:
                j -= 1
            qo, _ = quiet_point(y, max(sents[j - 1][1] + 0.1 if j else 0.0, sents[j][0] - 0.6), sents[j][0] + 0.1)
            if j == 0:
                _S.fb = qo if _S.fb is None else min(_S.fb, qo)
            elif (q is None or qo < q) and len(y) / SR - qo <= cfg['llm'].get('max_cut', 900):
                return qo, '开场白规则'
    return q, note


def _promo_inner(cfg, e, y, chat=False, prefilter=True):
    """转写集尾，让本地大模型指出“从第几句开始不是正文”。
    大模型只负责定起点；必须有明确的推广关键词佐证、且起点离关键词不远才剪。
    返回 (窗口内剪切起点或 None, 说明)。"""
    kw_re = re.compile(SURE_KW + _plat(cfg) + '|' + WEAK_KW) if chat else re.compile(PROMO_KW.pattern + _plat(cfg))
    if prefilter:
        # 快速预筛：口播广告如果有，一定持续到集尾；最后 45 秒里没有推广关键词就直接跳过
        # 垫着音乐的结束语，不加人声过滤时偶尔整段被识别成幻听；没找到关键词就加过滤再听一遍
        off = max(0.0, len(y) / SR - 45)
        for vf in (False, True):
            qs, _ = asr_model(cfg).transcribe(y[int(off * SR):], language='zh', vad_filter=vf, condition_on_previous_text=False,
                                              initial_prompt='以下是普通话有声小说的录音。')
            qs = [(off + float(z.start), off + float(z.end), z.text) for z in qs if not HALLU.search(z.text)]
            if any(kw_re.search(t) for _, _, t in qs):
                break
        else:
            # 结束语垫在片尾音乐上，整段识别时常被丢掉：把最后一句之后的那几秒单独再听一遍
            if not any(kw_re.search(t) for _, _, t in end_more(cfg, y, max([b for _, b, _ in qs] or [off]))):
                return None, ''
    raw = tail_sentences(cfg, y)
    sents = [(a, b, t) for (a, b, _), t in zip(raw, drop_inserts(cfg, [z[2] for z in raw])) if PUNC.sub('', t)]
    _S.ls = sents
    kw = [i for i, (_, _, t) in enumerate(sents) if kw_re.search(t)]
    if len(sents) < 2 or not kw:
        return None, ''                       # 没有任何推广迹象：不必问大模型
    lo = max(0, min(len(sents) - 30, kw[0] - 12))      # 只把相关的一段交给大模型
    part = sents[lo:]
    if chat and not is_chat(cfg, ''.join(t for _, _, t in part)):
        return None, ''
    body = '\n'.join(f'{i + 1}. {t}' for i, (_, _, t) in enumerate(part))
    prompt = (f'下面是有声小说《{cfg["book"].get("title") or ""}》某一集结尾部分的逐句语音转写（可能有错别字）。\n'
              '小说正文包括叙述和人物对话（对话里可能有威胁、感谢、提问等，仍是正文）。\n'
              '非正文是指主播或平台直接对听众说的话：本集结束语、点评本书、求订阅/月票/转发/评论、抽奖活动、宣传其他专辑、制作人员名单等。\n'
              '非正文如果出现，一定是从某一句开始一直持续到最后。请找出非正文开始的那一句的序号；如果全部都是正文，回答 0。\n'
              '只输出 JSON：{"first": 序号}\n\n' + body)
    try:
        first = int(ask_llm(cfg, prompt, '片尾口播').get('first', 0))
    except Exception as ex:
        return None, f'大模型调用失败:{str(ex)[:40]}'
    by = ''
    if chat:
        # 规律：插话开始前有一个长停顿。规则起点 = 第一句推广用语之前最近的长停顿；与大模型互相校验
        su = sure_idx(cfg, sents)
        jr = next((j for j in range(su[0], 0, -1) if gap_before(sents, j) >= 2.5 and sents[su[0]][0] - sents[j][0] <= 90),
                  None) if su else None
        k = lo + first - 1 if 0 < first <= len(part) else None
        if k is not None and not is_chat(cfg, ''.join(t for _, _, t in sents[k:])):
            k = None
        if is_chat(cfg, ''.join(t for _, _, t in sents[:8])):       # 这段一开头就是主播在说话：插话比这段更长
            _S.fb = quiet_point(y, max(0.0, sents[0][0] - 0.6), sents[0][0] + 0.1)[0]
            return None, '集尾整段都是推广，需加大 tail_listen 或人工处理'
        if k == 0 or (k is None and su and su[0] <= 1):
            return None, '集尾整段都是推广，需加大 tail_listen 或人工处理'
        if k is not None and is_chat(cfg, ''.join(t for _, _, t in sents[:k])):
            j0 = su[0] if su else k
            _S.fb = quiet_point(y, max(0.0, sents[j0][0] - 0.6), sents[j0][0] + 0.1)[0]
            return None, '集尾整段都是推广，需加大 tail_listen 或人工处理'   # 起点之前还有主播用语：插话比这段更长
        if k is None and jr is None:
            return None, '有主播用语但未能确定起点' if su else ''
        if k is not None and jr is not None:
            by = '停顿规则+大模型一致' if k == jr else '规则与大模型不一致，取剪得少的，建议试听'
            k = max(k, jr)
        elif k is None:
            if su[0] - jr > 8:
                return None, '有主播用语但未能确定起点'
            k, by = jr, '停顿规则'
        else:
            by = '大模型判定'
    else:
        if first <= 0 or first > len(part):
            return None, '有推广关键词但大模型判为正文'
        k = lo + first - 1
        after = [i for i in kw if i >= k]
        if not after:
            return None, '大模型与关键词不一致，未剪'
        if after[0] - k > 8:
            return None, '大模型给的起点离推广关键词太远，未剪'
        if k == 0:
            return None, '集尾整段都是推广，需加大 tail_window 或人工处理'
    k = greet_back(sents, k)
    q, _ = quiet_point(y, max(sents[k - 1][1] + 0.1, sents[k][0] - 0.6), sents[k][0] + 0.1) if k else \
        quiet_point(y, max(0.0, sents[0][0] - 0.6), sents[0][0] + 0.1)
    n = len(y) / SR - q
    if n < 3:
        return None, ''                       # 太短：多半是静音上的识别幻听
    if n > cfg['llm'].get('max_cut', 120):
        return None, f'疑似口播广告长达{n:.0f}秒，超过上限未剪'
    return q, by or (f'口播广告{n:.0f}s「' + sents[k][2][:10] + '…」')


def load_windows(cfg, e):
    x = np.load(wpath(cfg, 'win', f"{e['idx']:05d}_head.npy")).astype(np.float32) / 32768
    y = np.load(wpath(cfg, 'win', f"{e['idx']:05d}_tail.npy")).astype(np.float32) / 32768
    return x, y


def refine_one(cfg, e, r, src, use_llm, has_tail_tpl, old=None):
    """精修一集，返回缓存条目 {hc, hh, fl, tc, th}。"""
    x, y = load_windows(cfg, e)
    if use_qwen(cfg):
        from .qwen import set_windows
        set_windows(e, x, y)
    L = e['end'] - e['start']
    _S.ht = ''
    _S.ann = None
    _S.ann_pre = None
    # 旧版缓存里“正常报幕”的开头可以沿用，其余按新规则重算
    if old and old.get('v') == 2 and old['hh'].startswith('片头+报幕「') and not any('插话' in f for f in old['fl']):
        hc, hh, fl = old['hc'], old['hh'], [f for f in old['fl'] if f == '报幕后无明显停顿']
    else:
        hc, hh, fl = refine_head(cfg, e, r, x, src)
    tc, th, tfl = refine_tail(cfg, e, r, y, src)
    fl += tfl
    if e.get('book_end') and th and cfg['llm']['enabled']:
        # 全书最后几集：主播常在片尾之前告别、推荐新书。片尾模板对上了也要听一下片尾之前那段
        q, note = llm_promo_tail(cfg, e, y, chat=True)
        if q is not None:
            t2 = max(0.0, q + (L - (len(y) / SR - e['tail_post'])))
            if t2 < tc - 1.0:
                fl.append(f'书尾告别{tc - t2:.0f}秒已剪，建议试听')
                tc, th = t2, th + '+书尾告别'
    if (use_llm or (cfg['llm']['enabled'] and has_tail_tpl)) and not th:
        # 没有固定片尾的书逐集问；有固定片尾的书，只问模板没对上的那几集（片尾换了说法、换了录音）
        q, note = llm_promo_tail(cfg, e, y)
        if q is not None:
            tc, th = max(0.0, q + (L - (len(y) / SR - e['tail_post']))), note
            if has_tail_tpl:
                th = '片尾(语音识别+大模型)' + note
                fl.append('片尾和全书模板不同，由大模型判定，建议试听')
        elif note:
            fl.append(note)
    out = dict(v=rules_version(cfg), hc=float(hc), hh=hh, fl=list(fl), tc=float(tc), th=th, ht=_S.ht)
    ann = _S.ann
    if _S.ann_pre is not None:
        # 报幕的开口在片头模板里：从那里开始（报幕念完处沿用找到的报幕，没找到就用片头结尾）
        ann = (min(_S.ann_pre, ann[0]) if ann else _S.ann_pre, ann[1] if ann else max(_S.ann_pre, hc))
    out.update(keep_variant(e, x, hc, hh, ann))
    return out


def keep_variant(e, x, hc, hh, ann):
    """“保留报幕”时的切法：从报幕开口处开始（前面的片头、主播插话照剪），报幕和念的标题都留着；
    报幕之后若还有主播插话，从报幕念完到正文开口这段当作中间剪掉。返回 {hk: 开头剪到, mc: [[起, 止]]}，没有报幕时为空。"""
    if not ann:
        return {}
    pre = e['head_pre']
    a0, a1 = ann
    W = len(x) / SR if x is not None else 0.0
    if 0.6 < a0 + pre < W:
        q, _ = quiet_point(x, max(0.0, a0 + pre - 0.8), a0 + pre - 0.05)
        hk = max(0.0, q - pre)
    else:
        hk = max(0.0, a0 - 0.25)
    hk = min(hk, hc)
    out = dict(hk=round(float(hk), 3))
    if '插话' in hh and hc - a1 > 4.0:
        if a1 + pre + 0.5 < W:
            q, _ = quiet_point(x, a1 + pre - 0.05, a1 + pre + 0.45)
            m0 = q - pre
        else:
            m0 = a1 + 0.2
        out['mc'] = [[round(float(m0), 3), round(float(hc), 3)]]
    return out


def refine_many(cfg, todo, regs, srcs, cache, cpath, use_llm, has_tail_tpl, tier=''):
    """几集同时精修：显卡识别一集时，别的线程在做解码、人声检测、规则判断和等大模型，显卡不再空等。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .scan import ensure_windows
    ensure_windows(cfg, todo)
    n_thr = asr_threads(cfg)
    t0, done = time.time(), 0

    def one(e):
        _S.tier = tier
        c = refine_one(cfg, e, regs[str(e['idx'])], srcs[e['src']], use_llm, has_tail_tpl, cache.get(str(e['idx'])))
        if tier:
            c['m'] = tier
        return e, c

    with ThreadPoolExecutor(n_thr) as ex:
        futs = [ex.submit(one, e) for e in todo]
        for f in as_completed(futs):
            e, c = f.result()
            with _lock:
                cache[str(e['idx'])] = c
                done += 1
                if done % 20 == 0:
                    jdump(cache, cpath)
            if done % 100 == 0 or done == len(todo):
                sp = (time.time() - t0) / done
                print(f'  已精修 {done}/{len(todo)}，每集 {sp:.1f} 秒' +
                      (f'，还要约 {sp * (len(todo) - done) / 60:.0f} 分钟' if done < len(todo) else ''), flush=True)
    with _lock:
        jdump(cache, cpath)


def asr_threads(cfg):
    """同时处理几集。Qwen3-ASR 靠很多集一起送显卡拼成一批才快，线程数就是一批的条数。"""
    if use_qwen(cfg):
        from .qwen import BATCH
        return int(cfg['asr'].get('batch') or BATCH) * 2
    return max(1, int(cfg['asr'].get('threads') or 1))


def screen_model(cfg):
    """粗筛用的快模型（large-v3-turbo，约快 3 倍）：配置 asr.screen_model，auto = 本机有就用。"""
    a = cfg['asr']
    if use_qwen(cfg):
        return ''
    m = a.get('screen_model', 'auto')
    if m == 'auto':
        if a['device'] == 'cpu' or a['model'] != 'large-v3':
            return ''
        try:
            from .asr import model_path
            model_path('large-v3-turbo')
        except Exception:
            return ''
        return 'large-v3-turbo'
    return m or ''


def refine_stale(cfg):
    """精修结果是旧版规则做的（升级了程序）：要按新规则重算。语音识别有缓存，重算很快。"""
    p = wpath(cfg, 'refine_cache.json')
    if not os.path.exists(p):
        return False
    if any(isinstance(v, dict) and v.get('v') != rules_version(cfg) for v in jload(p).values()):
        return True
    from .skeleton import SV
    sp = wpath(cfg, 'skeleton_stats.json')
    from .skeleton import load as load_skeleton
    if load_skeleton(cfg) and not os.path.exists(wpath(cfg, 'skeleton_cache.json')):
        return True                                                  # 有骨架、核对的结果却丢了：重做
    st = jload(sp) if os.path.exists(sp) else {}
    return st.get('v') != SV or st.get('pv') != PV                # 骨架核对没做过，或者规则改了


PV = 1                # 拼剪切方案的规则版本：改了就用已有的识别结果重拼一次方案，不用重新识别
ANN_MODES = ('keep', 'cut')


def ann_mode(cfg):
    """报幕怎么处理：keep（默认）= 每集从“第几集”开口处开始，报幕和标题留着、前面的片头和插话剪掉；
    cut = 报幕也剪掉，直接从正文开始。旧配置 remove_announcement: true 等同 cut。"""
    m = str(cfg.get('announcement') or '').strip().lower()
    if m in ANN_MODES:
        return m
    old = cfg.get('remove_announcement')
    return 'cut' if old is True else ('off' if old is False else 'keep')


RARE_ANN = 0.02       # 全书像报幕的集不到这个比例：这本书不报集数，那几处是正文里碰巧说到数字


def no_announcement(eps, cache):
    """这本书是不是根本不报集数。报幕要么几乎每集都有，要么没有；几千集里零星几集“像报幕”的，
    是正文被听成了报幕（“十几个孩子”“三十几米高”：“集”常听成“几”，所以“十几”也像“第十集”）。"""
    cs = [cache[str(e['idx'])] for e in eps if not e['untouched']]
    return sum('报幕' in c['hh'] for c in cs) < RARE_ANN * len(cs)


def drop_announcement(c):
    """不报集数的书里“像报幕”的一集：不按它剪。有片头的剪到片头结束；没有片头的开头不剪。
    听到了主播插话的不动（那是另有依据的）。"""
    if '报幕' not in c['hh'] or '插话' in c['hh']:
        return c
    c = dict(c, fl=[f for f in c['fl'] if '插话' in f or ('报幕' not in f and '片头口播已剪' not in f)])
    hk = c.pop('hk', None)
    c.pop('mc', None)
    if c['hh'].startswith('片头+'):
        return dict(c, hc=c['hc'] if hk is None else hk, hh='片头')
    return dict(c, hc=0.0, hh='')


def build_plan(eps, cache, mode='keep'):
    """由每集的精修结果拼出剪切方案，并把与全书多数情况不一致的集标出来。"""
    plan = []
    no_ann = no_announcement(eps, cache)
    for e in eps:
        L = e['end'] - e['start']
        row = dict(idx=e['idx'], num=e['numstr'], title=e['title'], dur=round(L, 3), head_cut=0.0, tail_cut=round(L, 3),
                   head_how='', tail_how='', flags=[])
        if e['untouched']:
            row['flags'].append('保留原样')
        else:
            c = cache[str(e['idx'])]
            if no_ann:
                c = drop_announcement(c)
            hc, hh, fl, tc, th = c['hc'], c['hh'], list(c['fl']), c['tc'], c['th']
            mc = None
            if mode == 'keep' and c.get('hk') is not None:
                hc, mc = c['hk'], c.get('mc')
                hh = hh + '（保留报幕）'
            # 推断的报幕记作 ALT:念完处:开口处 —— 保留报幕时用开口处，剪报幕时用念完处
            pick = 2 if mode == 'keep' else 1
            fl = [f'ALT:{f.split(":")[pick]}' if f.startswith('ALT:') and f.count(':') == 2 else f for f in fl]
            if mode == 'keep' and c.get('hk') is not None:
                fl = [f for f in fl if not f.startswith('ALT:')]   # 已经从报幕开口处开始了，不用再推断
            if tc - hc < 30:          # 保护：剪完不足 30 秒说明判断有误，放弃剪切
                fl.append('剪切异常已放弃')
                hc, tc, hh, th = 0.0, L, '', ''
            row.update(head_cut=round(float(hc), 3), tail_cut=round(float(min(tc, L)), 3), head_how=hh, tail_how=th, flags=fl)
            if mc:
                row['cuts'] = mc
            if c.get('ht'):
                row['head_txt'] = c['ht']
        plan.append(row)
    # 与全书多数情况不一致的集做标记
    act = [p for p in plan if '保留原样' not in p['flags']]
    def frac(f): return sum(1 for p in act if f(p)) / max(1, len(act))
    if frac(lambda p: p['head_how'].startswith('片头')) > 0.7:
        for p in act:
            if not p['head_how'].startswith('片头'): p['flags'].append('未发现片头')
    common_ann = frac(lambda p: '报幕「' in p['head_how']) > 0.7
    for p in act:
        alt = [f for f in p['flags'] if f.startswith('ALT:')]
        p['flags'] = [f for f in p['flags'] if not f.startswith('ALT:')]
        if alt and common_ann and '报幕「' not in p['head_how']:
            p['head_cut'] = round(float(alt[0][4:]), 3)
            p['head_how'] = (p['head_how'] + '+' if p['head_how'] else '') + '按停顿推断的报幕'
            p['flags'].append('报幕为推断')
    if common_ann:
        for p in act:
            if '报幕' not in p['head_how']: p['flags'].append('未识别到报幕')
    if frac(lambda p: '片尾' in p['tail_how']) > 0.7:
        for p in act:
            if '片尾' not in p['tail_how']: p['flags'].append('未发现片尾')
    for key, nm in (('head_cut', '片头剪切'), ('tail', '片尾剪切')):
        # 按“有没有片头/片尾”分开比：有的书每隔十几集才放一次片头，其余只有报幕，两种剪切长度本来就差很多
        kind = (lambda p: p['head_how'].startswith('片头')) if key == 'head_cut' else (lambda p: '片尾' in p['tail_how'])
        for grp in ([p for p in act if kind(p)], [p for p in act if not kind(p)]):
            v = np.array([p['head_cut'] if key == 'head_cut' else p['dur'] - p['tail_cut'] for p in grp])
            if len(v) < 5 or np.median(v) <= 0:
                continue
            med = np.median(v)
            for p, x_ in zip(grp, v):
                    if key == 'head_cut' and '过场' in p['head_how']:
                        m_ = re.search(r'过场([0-9.]+)s', p['head_how'])
                        x_ -= float(m_.group(1)) if m_ else 0.0     # 多剪的是报幕后的过场音乐，不算异常
                    if x_ > 0 and abs(x_ - med) > max(4.0, 0.5 * med) and '插话' not in p['head_how'] + p['tail_how']:
                        p['flags'].append(f'{nm}时长异常({x_:.1f}s,常见{med:.1f}s)')
    return plan


SAMPLE = 100          # 没有固定片头片尾的书，先抽这么多集听


def sample_first(cfg, eps, regs):
    """要不要先抽样听：指纹没找到固定片头片尾的大书才抽。返回抽到的集（全书均匀，加上最后几集），不抽返回 None。"""
    act = [e for e in eps if not e['untouched']]
    if cfg.get('check_all') or len(act) < 3 * SAMPLE or \
            any(k in regs[str(e['idx'])] for e in act for k in ('head_end', 'tail_start')):
        return None
    pick = {round(i * (len(act) - 1) / (SAMPLE - 1)) for i in range(SAMPLE)} | set(range(len(act) - BOOK_END, len(act)))
    return [act[i] for i in sorted(pick)]


def nothing_to_cut(cfg, pick, cache):
    """抽到的集是不是全都不用剪、也没有拿不准的。"""
    return not any(p['flags'] or p['head_cut'] > 0 or p['tail_cut'] < p['dur'] - 0.01 or p.get('cuts')
                   for p in build_plan(pick, cache, ann_mode(cfg)))


def run_refine(cfg, extra=None):
    if cfg['llm']['enabled']:
        from .titles import classify_notes
        k = classify_notes(cfg, [e['title'] for e in load_scan(cfg, notes=False)['episodes']])
        if k:
            print(f'标题括号里的主播闲聊：大模型判出 {k} 条，已从章节名去掉（明细 title_notes.json）')
    scan = load_scan(cfg)
    regs = jload(wpath(cfg, 'analysis.json'))['regions']
    eps = scan['episodes']
    srcs = {x['key']: x for x in scan['sources']}
    has_tail_tpl = sum('tail_start' in regs[str(e['idx'])] for e in eps) > 0.3 * len(eps)
    use_llm = cfg['llm']['enabled'] and not has_tail_tpl
    cpath = wpath(cfg, 'refine_cache.json')
    cache = jload_cache(cpath)
    for e in [e for e in eps if not e['untouched']][-BOOK_END:]:
        e['book_end'] = True                  # 全书最后几集：片尾之前常有主播告别、推荐新书
    for e in eps:
        if 'head_end' in regs[str(e['idx'])]:
            e['head_base'] = e['head_pre'] + regs[str(e['idx'])]['head_end']      # 片头结束处：单模型据此定开头听多长
    if cfg.get('check_all'):
        cache = {k: c for k, c in cache.items() if not c.get('sm')}      # 以前靠抽样跳过的，这次逐集听

    def left(xs):
        return [e for e in xs if not e['untouched'] and (cache.get(str(e['idx'])) or {}).get('v') != rules_version(cfg)]
    todo = left(eps)
    screen = screen_model(cfg)
    args = (regs, srcs, cache, cpath, use_llm, has_tail_tpl)
    from . import skeleton as K
    sk = None
    pick = sample_first(cfg, eps, regs) if todo else None
    if pick:
        print(f'  没有固定的片头片尾：先抽 {len(pick)} 集听，都不用剪就不再逐集听', flush=True)
        if left(pick):
            refine_many(cfg, left(pick), *args, tier='')
        sk = K.ensure(cfg)
        todo = left(eps)
        if todo and not sk and nothing_to_cut(cfg, pick, cache):
            print(f'  抽到的集都不用剪：其余 {len(todo)} 集原样保留（想逐集都听：配置里写 check_all: true）', flush=True)
            for e in todo:
                cache[str(e['idx'])] = dict(v=rules_version(cfg), hc=0.0, hh='', fl=[], tc=float(e['end'] - e['start']),
                                            th='', ht='', sm=1)
            jdump(cache, cpath)
            todo = []
    if todo:
        if screen:
            print(f"  先用快模型 {screen} 过一遍 {len(todo)} 集，有疑问的集再用 {cfg['asr']['model']} 复查", flush=True)
        refine_many(cfg, todo, *args, tier=screen)
    sk = sk or K.ensure(cfg)

    def planned():
        # 有骨架的书：骨架对得上的那一头直接确认，只把对不上的留给复查、核对
        p = build_plan(eps, cache, ann_mode(cfg))
        return p, (K.apply(cfg, p, eps) if sk else None)
    if screen:
        # 快模型的结果里，还拿不准的集用主模型重做一遍（中断后重跑也会补上）
        p0, _ = planned()
        again = [e for e, p in zip(eps, p0)
                 if (cache.get(str(e['idx'])) or {}).get('m') == screen and any(RECHECK.search(f) for f in p['flags'])]
        if again:
            print(f"  有疑问的 {len(again)} 集用 {cfg['asr']['model']} 复查", flush=True)
            refine_many(cfg, again, *args, tier='')
    plan, cnt = planned()
    if cnt:
        print('  按骨架核对：' + K.summary(cnt), flush=True)
    jdump(dict(v=K.SV, pv=PV, cnt=cnt or {}), wpath(cfg, 'skeleton_stats.json'))
    asr_flush(cfg)
    llm_record(cfg)          # 记下这次实际问了大模型几次
    jdump(plan, wpath(cfg, 'plan_auto.json'))      # 自动结果单独存一份：fix 只在它上面套人工修改，不必重算
    finish_plan(cfg, plan, eps, srcs, extra=extra)


def finish_plan(cfg, plan, eps, srcs, extra=None):
    """自动结果 + 人工修改 -> plan.json、修正表、剪切报告。"""
    from .review import apply_fixes
    nfix = apply_fixes(cfg, plan, eps, srcs, extra)
    if nfix:
        print(f'人工改过的集：{nfix} 集（明细在修正表“已改”一栏）')
    jdump(plan, wpath(cfg, 'plan.json'))
    os.makedirs(cfg['output'], exist_ok=True)
    from .review import sync_fix_table
    sync_fix_table(cfg, plan)
    rp = os.path.join(cfg['output'], '剪切报告.csv')
    with open(rp, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['集数', '标题', '原时长(秒)', '开头剪掉(秒)', '开头说明', '结尾剪掉(秒)', '结尾说明', '中间剪掉(秒)', '需人工核对'])
        for p in plan:
            w.writerow([p['num'], p['title'], p['dur'], p['head_cut'], p['head_how'], round(p['dur'] - p['tail_cut'], 2),
                        p['tail_how'], round(sum(b - a for a, b in p.get('cuts') or []), 2), '；'.join(p['flags'])])
    cut_h = sum(p['head_cut'] for p in plan); cut_t = sum(p['dur'] - p['tail_cut'] for p in plan)
    if cfg.get('_look'):
        return                  # 抽样看一遍（ca look）：结论由它自己说，这里的文件看完就删
    flagged = [p for p in plan if [f for f in p['flags'] if f not in ('保留原样', '已人工确认')]]
    print(f"开头共剪 {cut_h / 60:.1f} 分钟（{sum(1 for p in plan if p['head_cut'] > 0)} 集），"
          f"结尾共剪 {cut_t / 60:.1f} 分钟（{sum(1 for p in plan if p['dur'] - p['tail_cut'] > 0.01)} 集）")
    print(f"识别到报幕 {sum(1 for p in plan if '报幕「' in p['head_how'])} 集；程序拿不准的 {len(flagged)} 集下一步复核，"
          f"只把要你听的列出来；剪切明细：{rp}")
