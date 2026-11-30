from collections import Counter

import numpy as np

from cutaudio import refine as R
from cutaudio import skeleton as K

OUTRO = '多人有声剧，示例书，感谢您的收听，更多精彩内容，请听下集。'


def test_common_lines_found_story_ignored():
    docs = [K.norm(f'他说了第{i}句不一样的话{"甲乙丙丁戊己庚辛"[i % 8] * 3}{OUTRO}') for i in range(10)]
    common = K.common_grams(docs)
    assert K.tail_anchor([(70.0, 75.0, '他转身离去，再也没有回头'), (78.0, 84.0, OUTRO)], common, 90.0) == 78.0
    assert K.tail_anchor([(70.0, 75.0, '他转身离去，再也没有回头')], common, 90.0) is None


def test_sample_spread_over_book():
    eps = [dict(idx=i, untouched=False) for i in range(1000)]
    s = K.sample(eps, 30)
    assert len(s) == 30 and s[0]['idx'] == 0 and s[-1]['idx'] == 999


def _row(**kw):
    r = dict(idx=0, num='0071', dur=625.0, head_cut=16.7, tail_cut=625.0, head_how='片头+报幕(按集数找到)',
             tail_how='', flags=['未发现片尾', '开头插话20秒已剪', '片头剪切时长异常(7.0s,常见25.3s)'])
    r.update(kw)
    return r


def _e():
    return dict(idx=0, num=71, untouched=False, head_pre=0.0, tail_post=0.0, start=0.0, end=625.0)


def test_outro_left_in_gets_cut_and_flags_cleared():
    cfg = dict(book=dict(title='示例书'))
    row, cnt = _row(), Counter()
    m = dict(ta=613.0, tq=612.4, ann=None, off=535.0, tv=[(600.0, 611.5), (613.2, 622.0)], hv=[])
    K.judge(cfg, _e(), row, m, True, cnt)
    assert 611.5 < row['tail_cut'] < 613.0 and cnt['尾补剪'] == 1
    assert row['flags'] == []                  # 两头都和骨架对上：不再要人核对


def test_matching_cut_kept_and_early_cut_not_moved_back():
    cfg = dict(book=dict(title='示例书'))
    row, cnt = _row(tail_cut=612.5, tail_how='片尾'), Counter()
    m = dict(ta=613.0, tq=612.4, ann=None, off=535.0, tv=[(600.0, 611.5), (613.2, 622.0)], hv=[])
    K.judge(cfg, _e(), row, m, True, cnt)
    assert row['tail_cut'] == 612.5 and cnt['尾对上'] == 1
    row, cnt = _row(tail_cut=605.0, tail_how='片尾(语音识别+大模型)'), Counter()   # 剪口比结束语早：不往回挪
    K.judge(cfg, _e(), row, m, True, cnt)
    assert row['tail_cut'] == 605.0 and cnt['尾对上'] == 1


def test_outro_with_varying_actor_name_anchors_at_its_start():
    """“感谢收听本集示例书，我是剧中某甲的扮演者某乙，更多精彩……”：人名每集不同，整句比不上，按开头认。"""
    docs = [K.norm(f'感谢收听本集示例书我是剧中{x}的扮演者{y}更多精彩尽在某平台某主播主页')
            for x, y in [('甲乙', '丙丁'), ('戊己', '庚辛'), ('壬癸', '子丑'), ('寅卯', '辰巳')]]
    common = K.common_grams(docs)
    s = [(60.0, 66.0, '他终于走出了那片森林'), (70.0, 78.0, '感谢收听本集《示例书》，我是剧中午未的扮演者申酉，更多精彩尽在某平台某主播主页。')]
    assert K.tail_anchor(s, common, 90.0) == 70.0


def test_head_credits_left_start_at_announcement():
    cfg = dict(book=dict(title='示例书'))
    row, cnt = _row(head_cut=6.9, head_how='片头', flags=['ALT:7.1', '报幕后疑似还有主播插话']), Counter()
    m = dict(ta=None, ann=17.0, aq=16.5, off=535.0, tv=[], hv=[(0.5, 16.0), (17.0, 18.0), (18.5, 40.0)])
    K.judge(cfg, _e(), row, m, True, cnt)
    assert 16.0 < row['head_cut'] < 17.0 and cnt['头补剪'] == 1
    assert row['flags'] == ['报幕后疑似还有主播插话']       # 报幕之后的插话骨架管不到，照常核对


def test_no_skeleton_does_nothing(make_cfg):
    cfg = make_cfg()
    assert K.apply(cfg, [_row()], [_e()]) is None
    assert '照常' in K.describe(None)[0]


def test_host_talk_before_outro_not_restored():
    cfg = dict(book=dict(title='示例书'))
    row, cnt = _row(tail_cut=605.0, tail_how='主播插话8s+片尾'), Counter()
    m = dict(ta=613.0, tq=612.4, ann=None, off=535.0, tv=[(600.0, 611.5), (613.2, 622.0)], hv=[])
    K.judge(cfg, _e(), row, m, True, cnt)
    assert row['tail_cut'] == 605.0 and cnt['尾对上'] == 1


def test_credits_without_announcement_cut_at_their_end():
    hc = K.common_grams([K.norm('欢迎收听多人有声剧示例书某作者原著某主播制作')] * 3)
    head = [(1.7, 15.6, '欢迎收听多人有声剧《示例书》，某作者原著，某主播制作。'), (16.0, 20.0, '他推开门走了进去')]
    assert K.credits_end(head, hc) == 15.6
    cfg = dict(book=dict(title='示例书'))
    row, cnt = _row(head_cut=6.9, head_how='片头', flags=['片头剪切时长异常(6.9s,常见25.6s)']), Counter()
    m = dict(ta=None, ann=None, ce=15.6, cq=15.8, off=535.0, tv=[], hv=[(1.7, 7.0), (7.5, 15.6), (16.0, 20.0)])
    K.judge(cfg, _e(), row, m, True, cnt)
    assert row['head_cut'] == 15.8 and cnt['头补剪'] == 1 and row['flags'] == []


def test_walk_back_stops_at_story(monkeypatch):
    """结尾三段人声（结束语）前面是正文：一段一段往前听，停在结束语开口处。"""
    common = K.common_grams([K.norm(OUTRO)] * 3)
    vs = [(10.0, 14.0), (14.5, 18.0), (20.0, 21.2), (21.6, 23.0), (23.4, 24.6)]
    said = {24.6: '更多精彩内容，请听下集。', 23.0: '感谢您的收听，更多精彩内容，请听下集。',
            21.2: '多人有声剧，示例书，感谢您的收听，更多精彩内容，请听下集。',
            18.0: '他转身离去。多人有声剧，示例书，感谢您的收听，更多精彩内容，请听下集。'}
    starts = {round(a - 0.3, 1): t for (a, _), t in zip(vs[::-1], [said[24.6], said[23.0], said[21.2], said[18.0], said[18.0]])}

    class Seg:
        def __init__(self, t):
            self.text = t

    class Model:
        def transcribe(self, clip, **kw):
            a = round(len(clip) / R.SR - 1.0, 1)          # 两头各垫了 0.5 秒
            return [Seg(starts[round(25.6 - a, 1)])], None
    monkeypatch.setattr(R, 'vad', lambda y: vs)
    monkeypatch.setattr(R, 'asr_model', lambda cfg: Model())
    assert K.walk_back({}, np.zeros(30 * R.SR, np.float32), common) == 20.0


def test_trailer_loses_only_book_credits_and_outro():
    row = dict(idx=0, num='0000', dur=453.3, head_cut=0.0, tail_cut=453.3, head_how='', tail_how='', flags=['保留原样'])
    m = dict(ta=440.0, tq=439.6, ann=None, ce=12.0, cq=12.3, tv=[(420.0, 438.0), (440.2, 450.0)], hv=[(1.0, 12.0), (13.0, 30.0)])
    cnt = Counter()
    K.trim_untouched(row, m, cnt)
    assert (row['head_cut'], row['tail_cut'], row['flags']) == (12.3, 439.6, []) and cnt['原样集去开场白结束语'] == 1
    row = dict(idx=0, num='0000', dur=200.0, head_cut=0.0, tail_cut=200.0, head_how='', tail_how='', flags=['保留原样'])
    K.trim_untouched(row, dict(ta=None, ann=None, ce=None, tv=[], hv=[]), cnt)
    assert row['flags'] == ['保留原样'] and row['tail_cut'] == 200.0      # 认不出骨架：原样不动


def test_measured_announcement_wins_over_plan():
    """精修说“保留报幕”，但剪口剪进了“第 N 集”（或者前面还留着片头最后一个词）：按句首量到的开口处改。"""
    cfg = dict(book=dict(title='示例书'))
    m = dict(ta=None, ann=21.05, aq=20.98, ce=17.32, cq=17.5, off=535.0, tv=[], hv=[(15.7, 17.4), (21.4, 23.0), (23.5, 30.0)])
    row, cnt = _row(head_cut=22.75, head_how='片头（保留报幕）', flags=[]), Counter()
    K.judge(cfg, _e(), row, m, True, cnt)
    assert row['head_cut'] == 20.98 and cnt['头恢复报幕'] == 1
    row, cnt = _row(head_cut=16.95, head_how='片头（保留报幕）', flags=[]), Counter()
    K.judge(cfg, _e(), row, m, True, cnt)
    assert row['head_cut'] == 20.98 and cnt['头补剪'] == 1
    row, cnt = _row(head_cut=21.0, head_how='片头（保留报幕）', flags=[]), Counter()
    K.judge(cfg, _e(), row, m, True, cnt)
    assert row['head_cut'] == 21.0 and cnt['头对上'] == 1


def test_spot_check_ignores_kept_announcement():
    from cutaudio.verify import _left
    hc = K.common_grams([K.norm('欢迎收听多人有声剧示例书某平台联合出品某主播团队制作第#集')] * 3)
    assert _left([(0.5, 4.0, '第十二集，老师愣住了，不知道这少年想说些什么')], hc, True) is None
    assert _left([(0.5, 4.0, '欢迎收听多人有声剧《示例书》，某平台联合出品')], hc, True)


def test_side_without_fixed_words_is_not_checked(make_cfg):
    """结尾一句例句都没学出来（只零星凑上几个字）：这本书结尾没有固定的话，不核对、不计数、报告里直说。"""
    from cutaudio.common import jdump, wpath
    cfg = make_cfg()
    jdump(dict(n=30, head_grams=['欢迎收听', '迎收听示'], tail_grams=['谢谢大家'], head_examples=['欢迎收听示例书'], tail_examples=[]),
          wpath(cfg, 'skeleton.json'))
    sk = K.load(cfg)
    assert sk['tail_grams'] == [] and sk['head_grams']
    assert any('结尾没有每集都一样的话' in x for x in K.describe(sk))
    row, cnt = _row(head_cut=21.0, head_how='片头（保留报幕）', flags=[]), Counter()
    K.judge(cfg, _e(), row, dict(ta=None, ann=21.05, aq=20.98, tv=[], hv=[(21.4, 23.0)], has_tail=False), True, cnt)
    assert '尾对不上' not in cnt and '结尾没有固定的话' in K.summary(cnt)
