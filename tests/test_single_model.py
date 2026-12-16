"""单模型（Qwen3-ASR）：断句、校正字时间、拼批、结尾定位、重听。不载入真模型。"""
import threading

import numpy as np

from cutaudio import qwen, relisten
from cutaudio import skeleton as K
from cutaudio.common import SR

OUTRO = '好了本集播讲完毕感谢您的收听'
COMMON = K.Phrases(K.grams('本集播讲完毕感谢您的收听'), K.bigrams(OUTRO))


def spoken(text, t0, step=0.2):
    """一个字 step 秒，标点不占时间。"""
    out, t = [], t0
    for c in text:
        if K.PUNC.fullmatch(c):
            out[-1] = (out[-1][0] + c, *out[-1][1:])
        else:
            out.append((c, round(t, 3), round(t + step, 3)))
            t += step
    return out


def tone(W, segs):
    """segs 里是人声（噪声代替），其余静音。"""
    x = np.zeros(int(W * SR), np.float32)
    rng = np.random.default_rng(0)
    for a, b in segs:
        x[int(a * SR):int(b * SR)] = rng.normal(0, 0.1, int(b * SR) - int(a * SR))
    return x


def test_sentences_split_on_marks_and_pauses():
    ws = [('他', 0, .2), ('走', .2, .4), ('了', .4, .6), ('好', 1.5, 1.7), ('了', 1.7, 1.9), ('本', 2.0, 2.2), ('集', 2.2, 2.4)]
    z = qwen.sentences('他走了。好了，本集', ws)
    assert [s.text for s in z] == ['他走了。', '好了，本集']
    assert (z[1].start, z[1].end) == (1.5, 2.4)


def test_sentences_fix_misheard_ordinal():
    ws = [(c, i * .2, i * .2 + .2) for i, c in enumerate('一一百零二集')]
    assert qwen.sentences('一一百零二集，', ws)[0].text == '第一百零二集，'


def test_snap_moves_word_out_of_music():
    # “今”被放到音乐刚开始的 11 秒，真正开口在 20 秒
    ws = [('球', 9.5, 10.0), ('今', 11.0, 11.2), ('天', 20.3, 20.5)]
    out = qwen.snap(ws, [(5.0, 10.0), (20.0, 22.0)])
    assert out[0][1:] == (9.5, 10.0) and out[1][1] == 20.0


def test_outro_index_takes_the_greeting_too():
    s, pos = relisten.chars(spoken('他冷笑一声。好了，本集播讲完毕，感谢您的收听。', 0))
    i = relisten.outro_index(s, [p[2] for p in pos], COMMON, COMMON.bi)
    assert s[i:] == OUTRO


def test_outro_index_tolerates_misheard_words():
    s, pos = relisten.chars(spoken('他冷笑一声。好了，本集不讲门壁，感谢您收听。', 0))
    i = relisten.outro_index(s, [p[2] for p in pos], COMMON, COMMON.bi)
    assert s[:i] == '他冷笑一声'


def test_outro_index_ignores_story():
    s, pos = relisten.chars(spoken('他说感谢您的收留，' + '然后大家一起往山下走去，' * 6, 0))
    assert relisten.outro_index(s, [p[2] for p in pos], COMMON, COMMON.bi) is None


def test_locate_tail_cuts_in_the_pause_before_greeting():
    story = spoken('他冷笑一声。', 1.0)                       # 1.0~2.0
    words = story + spoken('好了，', 3.0) + spoken('本集播讲完毕，感谢您的收听。', 4.0)
    vs = [(1.0, 2.0), (3.0, 3.4), (4.0, 6.4)]
    q = relisten.locate_tail(tone(8, vs), words, vs, COMMON, COMMON.bi)
    assert 2.0 < q['tq'] < 3.0 and abs(q['ta'] - 3.0) < 0.05
    assert q['st'] == '他冷笑一声' and q['ot'].startswith('好了本集')


def test_locate_tail_counts_words_vad_missed():
    # 人声检测漏掉了“怎么可能”（2.6~3.2）：不能从它前面剪
    words = spoken('他冷笑一声。', 1.0) + spoken('怎么可能？', 2.6, 0.15) + spoken('好了，本集播讲完毕，感谢您的收听。', 4.5)
    vs = [(1.0, 2.0), (4.5, 7.3)]
    q = relisten.locate_tail(tone(9, vs), words, vs, COMMON, COMMON.bi)
    assert 3.2 <= q['tq'] < 4.5


def test_extra_chars():
    f = lambda h: relisten.extra_chars(h, '众人都看向了他', '好了本集播讲')
    assert f('众人都看向了他。') == 0
    assert f('众人都看向了她。') == 0                      # 同音字
    assert f('众人都看向了他，好了。') == 2
    assert f('众人都看向') == -2
    assert f('') == 0                                       # 只有音乐
    assert f('完全是另外一段毫不相干的话') is None
    assert relisten.extra_chars('只能退后一点儿', '只能退后一点', '好了本集') == 0


def test_fix_tail_moves_to_previous_pause():
    heard = {1.0: '众人都看向了他', 2.0: '众人都看向了他，好了。'}
    assert relisten.fix_tail(heard.get, [1.0, 2.0], 1, '众人都看向了他', '好了本集播讲') == (0, 0, 2)


def test_fix_head_scans_through_a_song():
    hear = lambda t: '第十一集这还叫' if 29.0 <= t <= 31.6 else '花香染过花间'
    got = relisten.fix_head(hear, [(18.0, 36.0)], 22.0, lambda t: t.startswith('第十一集'))
    assert 29.0 <= got <= 32.0


def test_engine_batches_and_reports_errors(monkeypatch):
    e = qwen.Engine('x', batch=4)
    sizes = []

    def run(xs):
        sizes.append(len(xs))
        return ['坏了' if len(x) > 3 * SR else (str(len(x)), []) for x in xs]
    monkeypatch.setattr(e, '_run', run)
    out = {}
    ts = [threading.Thread(target=lambda n=n: out.__setitem__(n, e.recognize(np.zeros(n, np.float32)))) for n in range(2 * SR, 2 * SR + 4)]
    [t.start() for t in ts]
    [t.join(5) for t in ts]
    assert len(out) == 4 and all(v[0] == str(n) for n, v in out.items()) and sum(sizes) == 4
    try:
        e.recognize(np.zeros(4 * SR, np.float32))
        raise AssertionError('应当报错')
    except RuntimeError as ex:
        assert '坏了' in str(ex)


def test_engine_survives_dead_process(monkeypatch):
    e = qwen.Engine('x')
    calls = []

    def run(xs):
        calls.append(1)
        if len(calls) == 1:
            raise EOFError
        return [('好', [])] * len(xs)
    monkeypatch.setattr(e, '_run', run)
    assert e.recognize(np.zeros(SR, np.float32)) == ('好', [])


def test_window_is_listened_to_once(make_cfg, monkeypatch):
    cfg = make_cfg()
    heard = []

    class Eng:
        name = 'Qwen/Qwen3-ASR-1.7B'

        def recognize(self, x):
            heard.append(len(x) / SR)
            return '第一集，他来了。', [('第', 1, 1.2), ('一', 1.2, 1.4), ('集', 1.4, 1.6), ('他', 11, 11.2), ('来', 11.2, 11.4), ('了', 11.4, 11.6)]
    monkeypatch.setattr('cutaudio.asr.vad', lambda x, **k: [(0.9, 1.7), (10.9, 11.7)])
    x, y = np.ones(75 * SR, np.float32), np.ones(90 * SR, np.float32)
    qwen.set_windows(dict(head_pre=0.0, tail_post=0.0), x, y)
    b = qwen.Bound(cfg, Eng())
    assert [z.text for z in b.transcribe(x)[0]] == ['第一集，', '他来了。']
    part = b.transcribe(x[10 * SR:40 * SR])[0]               # 主听范围里的一小段：直接取，时间换算好
    assert [z.text for z in part] == ['他来了。'] and abs(part[0].start - 1.0) < 1e-6
    assert len(heard) == 1
    qwen.clear_windows()


def test_read_span_stops_at_bad_data(monkeypatch):
    import av
    from cutaudio import verify

    class C:
        def decode(self, st):
            yield 1
            yield 2
            raise av.error.InvalidDataError(1, '坏数据')
    assert list(verify._frames(C(), None)) == [1, 2]


def test_fix_head_keeps_a_soft_ordinal_mark():
    """“第……六百集”：从“六百”听起集数也对，但“第”字在 1.2 秒前，不能切掉。"""
    strict = lambda t: t.startswith('第')
    loose = lambda t: t.startswith(('第', '六百集'))
    hear = lambda t: '第六百集' if t <= 1.3 else '六百集'
    assert relisten.fix_head(hear, [], 2.5, loose, strict=strict) <= 1.35
    assert relisten.fix_head(lambda t: '六百集', [], 2.5, loose, strict=strict) == 2.5      # 本来就没说“第”
