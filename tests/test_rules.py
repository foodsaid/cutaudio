"""主播用语、报幕识别这些纯规则。例句都是编的，不来自任何一本书。"""
import pytest
from cutaudio import refine as R

CFG = {'book': {'narrator': '某某'}, 'chat_words': ['听友团'], 'platform_words': ['某听书']}


@pytest.mark.parametrize('text', [
    '记得订阅',                       # 一个确定用语就够
    '把你们手里的月票送送呗',
    '我是某某',                       # 演播者的名字
    '听友团的朋友们',                 # 配置里给的本书专用词
    '直接在某听书搜索',               # 配置里给的平台名
    '各位小伙伴 新书了解一下',        # 三种弱用语
])
def test_host_chatter(text):
    assert R.is_chat(CFG, text)


@pytest.mark.parametrize('text', [
    '各位请坐 他把红包递了过去',      # 正文里也会出现的词，凑不够三种
    '五星盟的会员都到齐了',
    '他推开门走了进去',
    '各位 各位 各位',                 # 同一个词重复不算多种
])
def test_story_text_is_not_chatter(text):
    assert not R.is_chat(CFG, text)


def test_platform_words_come_only_from_config():
    bare = {'book': {}}
    assert not R.is_chat(bare, '直接在某听书搜索')
    assert R.chat_score(bare, '直接在某听书搜索') == 0
    assert R._plat(bare) == '' and R._plat({'platform_words': ['A.B', ' ']}) == '|A\\.B'


def test_sure_idx_and_gap():
    sents = [(0.0, 2.0, '他走了'), (2.5, 4.0, '记得订阅'), (8.0, 9.0, '第二天')]
    assert R.sure_idx(CFG, sents) == [1]
    assert R.gap_before(sents, 2) == pytest.approx(4.0)
    assert R.gap_before(sents, 0) == 0.0


def test_opening_greeting_and_hallucination_patterns():
    assert R.OPEN_KW.search('哈喽各位')
    assert R.OPEN_KW.search('哈喽呀 大家')
    assert not R.OPEN_KW.search('他向各位长老行礼')
    assert R.HALLU.search('请不吝点赞 订阅 转发')
    assert not R.HALLU.search('他点了点头')
    assert R.HALLU.search('优优独播剧场——YoYo Television Series Exclusive')   # 垫着音乐的结束语常被识别成这句


@pytest.mark.parametrize('d,num,lenient,ok', [
    (61, 61, False, True),
    (62, 61, False, True),       # 主播报错号、平台拆分不同：差三集以内仍认作本集报幕
    (58, 61, False, True),
    (65, 61, False, False),
    (1234, 1233, False, False),  # 示例提示被照抄出来的“第一千二百三十四集”不算
    (86, 686, False, True),      # 百位以上常被听丢，后两位对上即可
    (286, 686, False, True),
    (6, 686, False, False),
    (6, 686, True, True),        # 宽松模式只对个位
    (5, 686, True, True),
    (1, 686, True, False),
    (None, 5, True, False),
])
def test_num_match(d, num, lenient, ok):
    assert R.num_match(d, num, lenient) is ok


def test_num_match_at_start_allows_whole_book_offset():
    assert R.num_match(41, 45, near=R.NEAR_START)           # 前面多了 4 个片花文件：开口第一句的报幕照样认
    assert not R.num_match(41, 45)                          # 往后深找时仍只放宽 3
    assert R.num_match(3, 307, lenient=True, near=R.NEAR_START)   # 百位被片头吃掉
    assert not R.num_match(30, 45, near=R.NEAR_START)


def test_parse_num():
    assert R.parse_num('第一千二百三十四集') == 1234
    assert R.parse_num('第 61 集，') == 61
    assert R.parse_num('没有数字') is None


def words(*ws):
    return [(w, a, b) for w, a, b in ws]


def test_find_announcement_with_title():
    w = words(('第', 0.2, 0.4), ('六十一', 0.4, 1.0), ('集', 1.0, 1.2), ('变故', 1.5, 2.0), ('和旧疾', 2.0, 2.6),
              ('他', 3.5, 3.7), ('走了', 3.7, 4.2))
    end, text, has_title = R.find_announcement(w, '变故和旧疾（1）')
    assert end == pytest.approx(2.6) and has_title and text.startswith('第六十一集')


def test_find_announcement_without_title_and_misheard_unit():
    w = words(('第六十一', 0.1, 0.9), ('级', 0.9, 1.1), ('他', 3.0, 3.2), ('走了', 3.2, 3.8))
    end, _, has_title = R.find_announcement(w, '完全不同的标题')
    assert end == pytest.approx(1.1) and not has_title


def test_find_announcement_rejects_story_and_late_start():
    assert R.find_announcement(words(('他', 0.1, 0.3), ('推开门', 0.3, 1.0)), '标题') is None
    # 前面垫着几秒音乐、开口第一句就是报幕：认（实测有书报幕在第 4~5 秒才开口）
    assert R.find_announcement(words(('第', 4.0, 4.2), ('三', 4.2, 4.5), ('集', 4.5, 4.8)), '标题')[0] == pytest.approx(4.8)
    assert R.find_announcement(words(('第', 11.0, 11.2), ('三', 11.2, 11.5), ('集', 11.5, 11.8)), '标题') is None
    assert R.find_announcement(words(('他说', 4.0, 4.5), ('第', 5.0, 5.2), ('三', 5.2, 5.5), ('集', 5.5, 5.8)), '标题') is None
    assert R.find_announcement([], '标题') is None


def test_find_numbered_requires_matching_number():
    w = words(('大家好', 0.0, 1.0), ('今天', 1.0, 1.5), ('第', 30.0, 30.2), ('八百七十四', 30.2, 31.0), ('集', 31.0, 31.3),
              ('正文', 32.0, 33.0))
    assert R.find_numbered(w, 874) == pytest.approx(31.3)
    assert R.find_numbered(w, 875) == pytest.approx(31.3)     # 报错一号也认
    assert R.find_numbered(w, 880) is None


def test_parroted_prompt_is_retranscribed(monkeypatch):
    calls = []
    def fake(cfg, x, prompt=None):
        calls.append(prompt)
        return [('第一千二百三十四集', 0.0, 1.5)] if prompt == R.ANN_PROMPT else [('第五百八十三集', 0.0, 1.5)]
    monkeypatch.setattr(R, 'transcribe_words', fake)
    monkeypatch.setattr(R, 'asr_cached', lambda cfg, key, fn: fn())
    assert R.ann_words({}, 'h1:0.00', None) == [('第五百八十三集', 0.0, 1.5)]
    assert calls == [R.ANN_PROMPT, R.NEUTRAL_PROMPT]


def test_preload_gpu_libs_never_raises():
    # 没装显卡库（比如 CI）时返回 0，装了就返回载入的个数；无论哪种都不能抛异常
    assert R.preload_gpu_libs() >= 0


def test_find_announcement_chapter_units_and_spoken_title():
    # 文件名没有标题，报幕念了“第一回 某某某某”，之后隔着过场音乐才进正文：标题一并算进报幕
    w = words(('第一', 0.0, 0.1), ('回', 0.1, 0.46), ('某个', 0.66, 1.58), ('标题', 1.58, 2.78),
              ('他', 6.88, 7.36), ('走了', 7.36, 8.4))
    end, text, has_title = R.find_announcement(w, '')
    assert end == pytest.approx(2.78) and has_title and text.startswith('第一回')
    # ASR 常丢掉“第”：“二章 某某”
    w = words(('二', 0.1, 0.3), ('章', 0.3, 0.48), ('某某', 1.44, 1.94), ('他', 7.9, 8.3), ('走了', 8.3, 8.6))
    end, _, has_title = R.find_announcement(w, '')
    assert end == pytest.approx(1.94) and has_title


def test_find_announcement_does_not_eat_story_without_long_pause():
    # 报幕后紧接正文（中间没有长停顿）：后面的话是正文，不能当成标题剪掉
    w = words(('第一', 0.0, 0.1), ('回', 0.1, 0.46), ('他', 0.9, 1.1), ('推开门', 1.1, 1.8), ('走了出去', 2.2, 3.0),
              ('天色', 3.4, 3.9))
    end, _, has_title = R.find_announcement(w, '')
    assert end == pytest.approx(0.46) and not has_title


def test_skip_sting_only_when_no_speech_in_gap(monkeypatch):
    seg = R.np.zeros(12 * R.SR, R.np.float32)
    w = words(('第一回', 0.0, 0.5), ('标题', 0.6, 2.8), ('正文', 6.9, 7.4))
    monkeypatch.setattr(R, 'vad', lambda x, min_sil=120: [(6.9 - 2.8, 7.4 - 2.8)])      # 中间只有音乐
    assert R.skip_sting(seg, w, 2.8) == pytest.approx(6.9)
    monkeypatch.setattr(R, 'vad', lambda x, min_sil=120: [(1.0, 2.0), (4.1, 4.6)])       # 中间其实有人说话
    assert R.skip_sting(seg, w, 2.8) is None
    assert R.skip_sting(seg, words(('第一回', 0.0, 0.5), ('正文', 1.2, 2.0)), 0.5) is None   # 停顿不长


def test_spoken_intro_before_announcement_is_cut(monkeypatch):
    """个别集没有全书那段片头音乐，而是念一段介绍再报集数：剪到报幕之后。"""
    seq = ('玄幻小说', '《示例书》', '多人有声剧，', '由某平台', 'FM独家', '出品。', '第', '195', '集', '两道', '人影', '飞掠', '而过')
    t = [0.0, 0.9, 2.6, 4.0, 5.4, 7.0, 8.5, 9.1, 9.6, 12.1, 12.7, 13.4, 14.0]
    w = [[s, a, a + 0.5] for s, a in zip(seq, t)]
    monkeypatch.setattr(R, 'asr_cached', lambda cfg, key, fn: w)
    monkeypatch.setattr(R, 'vad', lambda x, min_sil=120: [])
    cfg = dict(remove_announcement=True, platform_words=[], chat_words=[], llm=dict(enabled=False), book=dict(title='示例书'))
    e = dict(idx=0, num=195, title='', head_pre=0.0, start=0.0, end=600.0)
    x = R.np.zeros(40 * R.SR, R.np.float32)
    cut, how, flags = R.refine_head(cfg, e, {}, x)
    assert 10.0 <= cut <= 10.7 and how == '片头口播+报幕(按集数找到)'
    assert any('片头口播已剪' in f for f in flags)


def test_numbered_announcement_after_story_is_not_cut(monkeypatch):
    """报幕前面是正文（不是片头介绍、也不是主播插话）：不能剪。"""
    seq = ('他', '推开门', '走了出去', '天色', '已晚', '远处', '有人', '喊道', '第', '195', '集', '开始')
    t = [0.0, 0.9, 2.6, 4.0, 5.4, 7.0, 7.6, 8.0, 8.5, 9.1, 9.6, 12.1]
    w = [[s, a, a + 0.5] for s, a in zip(seq, t)]
    monkeypatch.setattr(R, 'asr_cached', lambda cfg, key, fn: w)
    monkeypatch.setattr(R, 'vad', lambda x, min_sil=120: [])
    cfg = dict(remove_announcement=True, platform_words=[], chat_words=[], llm=dict(enabled=False), book=dict(title='示例书'))
    e = dict(idx=0, num=195, title='', head_pre=0.0, start=0.0, end=600.0)
    cut, how, flags = R.refine_head(cfg, e, {}, R.np.zeros(40 * R.SR, R.np.float32))
    assert cut == 0.0


def _tail_case(monkeypatch, story):
    monkeypatch.setattr(R, 'story_after', lambda cfg, e, y, t: story)
    cfg = dict(trim_tail_sfx=False, llm=dict(enabled=False), platform_words=[], chat_words=[], book=dict(title='示例书'))
    e = dict(idx=0, start=0.0, end=915.0, tail_post=0.0)
    reg = dict(tail_start=600.0, tail_score=0.8, tail_cands=[[600.0, 605.0, 0.8], [900.0, 915.0, 0.8]])
    return R.refine_tail(cfg, e, reg, R.np.zeros(400 * R.SR, R.np.float32))


def test_tail_skips_watermark_in_the_middle_of_story(monkeypatch):
    # 最早一处片尾指纹其实是正文中间的平台水印，其后还是正文：换用集尾那一处
    cut, how, flags = _tail_case(monkeypatch, story=True)
    assert 899.5 <= cut <= 900.5 and '跳过正文中的插播1处' in how
    assert not any('片尾后还有' in f for f in flags)


def test_tail_keeps_cut_when_chatter_follows_outro(monkeypatch):
    # 片尾之后是主播插话/推广：照旧从最早一处剪
    cut, how, flags = _tail_case(monkeypatch, story=False)
    assert 599.5 <= cut <= 600.5 and how == '片尾'
    assert any('片尾后还有310秒内容' in f for f in flags)


def test_asr_falls_back_when_word_alignment_crashes(monkeypatch):
    class Seg:
        def __init__(self, t, a, b): self.text, self.start, self.end, self.words = t, a, b, None

    class Model:
        def transcribe(self, x, word_timestamps=False, **kw):
            def gen():
                if word_timestamps:
                    raise IndexError('boolean index did not match indexed array')
                yield Seg('第一集', 0.5, 1.5)
            return gen(), None
    monkeypatch.setattr('cutaudio.asr.asr_model', lambda cfg: Model())     # 逐字识别在 asr.py 里
    assert R.transcribe_words({}, R.np.zeros(R.SR, R.np.float32)) == [('第一集', 0.5, 1.5)]
    assert R._tl({}, R.np.zeros(R.SR, R.np.float32))[0][:3] == (0.5, 1.5, '第一集')


def test_story_after_reads_merged_segment_and_ignores_watermark(monkeypatch):
    cfg = dict(platform_words=['某平台'], chat_words=[], book=dict(title='示例书', narrator='某主播'))
    e = dict(idx=0)
    y = R.np.zeros(60 * R.SR, R.np.float32)
    story = '他推开门走了出去，天色已晚，远处有人喊道快来看啊，山顶上那道光又出现了，众人纷纷抬头'
    # 人声检测把其后的正文并成一整段、从 0 秒开始：也要认出是正文
    monkeypatch.setattr(R, 'asr_cached', lambda cfg, k, fn: [[0.0, story]])
    assert R.story_after(cfg, e, y, 10.0)
    # 插播水印那一句不算主播插话
    monkeypatch.setattr(R, 'asr_cached', lambda cfg, k, fn: [[0.0, '您正在收听的是由某平台出品的示例书'], [3.0, story]])
    assert R.story_after(cfg, e, y, 10.0)
    # 其后真是推广：不是正文
    monkeypatch.setattr(R, 'asr_cached', lambda cfg, k, fn: [[0.0, '本集已经播讲完毕，感谢您的收听，喜欢请订阅此专辑，转发到朋友圈']])
    assert not R.story_after(cfg, e, y, 10.0)


def test_drop_inserts_only_when_story_follows():
    cfg = dict(platform_words=['某平台'], chat_words=[], book=dict(title='示例书', narrator='某主播'))
    story = '他推开门走了出去，天色已晚，远处有人喊道快来看啊'
    # 丢字的水印单独一句，后面是正文：删掉
    assert R.drop_inserts(cfg, ['听的是由某平台出品的示例书', story]) == ['示例书', story]
    # 水印和正文并成一句：只删水印部分
    assert R.drop_inserts(cfg, ['您正在收听的是由某平台出品的《示例书》' + story]) == [story]
    # 真正的片尾口播：后面是作者、演播、订阅，不动
    outro = ['您刚刚收听到的是由某平台出品的长篇小说《示例书》', '作者某作者 演播某主播', '喜欢请订阅此专辑']
    assert R.drop_inserts(cfg, outro) == outro


def test_drop_inserts_split_watermark():
    cfg = dict(platform_words=['某平台'], chat_words=[], book=dict(title='示例书', narrator='某主播'))
    t = ['一连去了三天', '您正在收听的', '是由某平台出品的', '示例书', '这四个护山兽', '一个个的']
    out = R.drop_inserts(cfg, t)
    assert not any('收听' in x or '出品' in x for x in out) and out[-2:] == t[-2:]


def test_screen_then_recheck_flagged_with_main_model(make_cfg, monkeypatch):
    """先用快模型过一遍；被标记要核对的集用主模型重做，其余沿用快模型的结果。"""
    import json, os
    cfg = make_cfg()
    eps = [dict(idx=i, numstr=f'{i + 1:03d}', title='t', start=0.0, end=600.0, untouched=False, src='s', tail_post=0.0)
           for i in range(10)]
    os.makedirs(cfg['work'], exist_ok=True)
    json.dump(dict(book={}, sources=[dict(key='s', path='x')], episodes=eps), open(os.path.join(cfg['work'], 'scan.json'), 'w'))
    json.dump(dict(regions={str(i): {'tail_start': 1} for i in range(10)}), open(os.path.join(cfg['work'], 'analysis.json'), 'w'))
    calls = []

    def fake_many(cfg, todo, regs, srcs, cache, cpath, use_llm, has_tail_tpl, tier=''):
        calls.append((tier, [e['idx'] for e in todo]))
        for e in todo:      # 快模型把第 3 集的开头判得很怪；主模型判对了
            hc = 40.0 if (tier and e['idx'] == 3) else 15.0
            cache[str(e['idx'])] = dict(v=R.RV, hc=hc, hh='片头', fl=[], tc=590.0, th='片尾', **({'m': tier} if tier else {}))
        json.dump(cache, open(cpath, 'w'))
    monkeypatch.setattr(R, 'refine_many', fake_many)
    monkeypatch.setattr(R, 'screen_model', lambda cfg: 'fast')
    from cutaudio import skeleton as K
    monkeypatch.setattr(K, 'ensure', lambda cfg: None)      # 这里只测复查，不学骨架
    R.run_refine(cfg)
    assert calls == [('fast', list(range(10))), ('', [3])]
    plan = json.load(open(os.path.join(cfg['work'], 'plan.json')))
    assert plan[3]['head_cut'] == 15.0 and not plan[3]['flags']
    calls.clear()
    R.run_refine(cfg)                        # 再跑：都有结果了，什么都不重做
    assert calls == []


def test_story_after_ignores_cultivation_terms(make_cfg, monkeypatch):
    """水印之后是正文：“筑基后期”里的“后期”不是制作人员名单。"""
    import numpy as np
    cfg = make_cfg(book={'title': '示例书', 'narrator': '某主播'})
    e = dict(idx=1)
    y = np.zeros(60 * R.SR, np.float32)
    texts = [[0.0, '他尽管修为不俗，能撞死一个筑基后期，但同时面对三人，不由得心肝一颤']]
    monkeypatch.setattr(R, 'asr_cached', lambda cfg, key, fn: texts)
    assert R.story_after(cfg, e, y, 5.0)
    texts[:] = [[0.0, '本集到这里，感谢收听，后期制作某某，我们下集再见']]
    assert not R.story_after(cfg, e, y, 5.0)


def test_keep_announcement_mode():
    """默认每集从“第几集”开口处开始：报幕和标题留着，前面的片头剪掉；报幕后的主播插话当中间剪掉。"""
    e = dict(idx=0, numstr='001', title='', start=0.0, end=600.0, untouched=False, head_pre=0.0)
    kv = R.keep_variant(e, None, 40.0, '片头+报幕「第一集」+主播插话12s(停顿规则+大模型一致)', (26.0, 28.0))
    assert kv == dict(hk=25.75, mc=[[28.2, 40.0]])
    assert R.keep_variant(e, None, 28.5, '片头+报幕「第一集」', (26.0, 28.0)) == dict(hk=25.75)   # 没插话：不剪中间
    assert R.keep_variant(e, None, 25.0, '片头', None) == {}
    cache = {'0': dict(v=R.RV, hc=40.0, hh='片头+报幕「第一集」+主播插话', fl=[], tc=590.0, th='片尾', **kv),
             '1': dict(v=R.RV, hc=12.0, hh='片头', fl=['ALT:14.0:12.5'], tc=590.0, th='片尾')}
    eps = [e, dict(e, idx=1, numstr='002')]
    keep = R.build_plan(eps, cache, 'keep')
    assert keep[0]['head_cut'] == 25.75 and keep[0]['cuts'] == [[28.2, 40.0]] and '保留报幕' in keep[0]['head_how']
    cut = R.build_plan(eps, cache, 'cut')
    assert cut[0]['head_cut'] == 40.0 and 'cuts' not in cut[0]
    # 推断的报幕（ALT:念完处:开口处）两种模式都能用，不会报错
    cache['0']['fl'] = ['ALT:41.456:38.046']
    for m in ('keep', 'cut'):
        R.build_plan(eps, cache, m)


@pytest.mark.parametrize('cfg,mode', [
    ({}, 'keep'), ({'announcement': 'cut'}, 'cut'), ({'announcement': 'KEEP'}, 'keep'),
    ({'remove_announcement': True}, 'cut'), ({'remove_announcement': False}, 'off'),
    ({'announcement': 'keep', 'remove_announcement': True}, 'keep'),
])
def test_ann_mode(cfg, mode):
    assert R.ann_mode(cfg) == mode


@pytest.mark.parametrize('unit', list('集章回话話节節篇段'))
def test_all_episode_units(unit):
    from cutaudio.common import NUM_RE
    from cutaudio.integrity import spoken_num
    w = words(('第', 0.2, 0.4), ('十二', 0.4, 0.9), (unit, 0.9, 1.1), ('他', 3.0, 3.2), ('走了', 3.2, 3.8))
    assert R.find_announcement(w, '标题')[0] == pytest.approx(1.1)
    assert spoken_num(f'第十二{unit}。正文') == 12
    assert NUM_RE.search(f'示例书 第012{unit} 标题')


def test_ann_before_finds_number_inside_intro(monkeypatch):
    """片头模板末尾正好盖住“第四集”：保留报幕时要从“第四集”开口处开始，不能只剩标题。"""
    import numpy as np
    w = [('欢迎', 0.5, 1.0), ('订阅', 1.0, 1.6), ('第', 5.0, 5.3), ('四', 5.3, 5.6), ('集', 5.6, 6.0), ('标题', 8.5, 9.5)]
    monkeypatch.setattr(R, 'ann_words', lambda cfg, key, clip: w)
    x = np.zeros(int(60 * R.SR), np.float32)
    assert R.ann_before({}, dict(idx=7), x, 37.0) == pytest.approx(29.0 + 5.0)   # 窗口从片头结尾前 8 秒开始
    monkeypatch.setattr(R, 'ann_words', lambda cfg, key, clip: w[:2])
    assert R.ann_before({}, dict(idx=7), x, 37.0) is None


def test_spoken_credits_before_number_are_intro():
    from cutaudio.refine import intro_before
    c = dict(book=dict(title='示例书', narrator='某主播'), platform_words=[], chat_words=[])
    # “原著”常被听错成别的字，只剩“制作”一个；“改编自…同名小说”也是念出来的片头
    assert intro_before(c, '示例书，改编自某网同名小说《示列书》制作。')
    assert not intro_before(c, '他一边听着一边点头，说道。')


def test_recheck_only_uncertain_flags():
    from cutaudio.refine import RECHECK
    for f in ('片尾和全书模板不同，由大模型判定，建议试听', '未发现片尾', 'ALT:7.1:6.4', '报幕后疑似还有主播插话'):
        assert RECHECK.search(f)
    for f in ('开头插话20秒已剪', '片头前有6秒内容', '片尾剪切时长异常(6.6s,常见14.9s)', '保留原样'):
        assert not RECHECK.search(f)


def test_end_more_listens_to_last_seconds(monkeypatch):
    import numpy as np
    from types import SimpleNamespace as NS
    from cutaudio import refine as R
    calls = []

    class M:
        def transcribe(self, x, **kw):
            calls.append(len(x) / R.SR)
            return [NS(start=0.5, end=4.0, text='感谢您的收听，请听下集。')], None
    monkeypatch.setattr(R, 'asr_model', lambda cfg: M())
    y = np.zeros(45 * R.SR, np.float32)
    got = R.end_more({}, y, 30.0)
    assert got and '请听下集' in got[0][2] and abs(calls[0] - 15.3) < 0.01
    assert R.end_more({}, y, 43.0) == []                     # 只剩 2 秒：不必再听


def test_batched_asr_is_opt_in(monkeypatch):
    """批量识别默认关闭：不开时走原来的逐段识别；开了且做人声过滤时才换成批量。"""
    from cutaudio import asr as A

    class Model:
        def transcribe(self, x, **kw):
            return iter(()), None
    m = Model()
    monkeypatch.setattr(A, 'asr_model', lambda cfg: m)
    run, kw = A._engine({'asr': {}}, dict(vad_filter=True))
    assert run == m.transcribe and kw == dict(vad_filter=True)
    run, kw = A._engine({'asr': {'batched': True}}, dict(vad_filter=False))
    assert run == m.transcribe                                   # 不做人声过滤：批量识别不适用，照旧


def _ann_then_music(monkeypatch, said, gap_to=9.1):
    """开口 1~5 秒说 said，然后是每集一样的过场音乐（被指纹当成片头，到 10.3 秒），正文 gap_to 秒开口。"""
    x = R.np.zeros(75 * R.SR, R.np.float32)
    story = [['场', gap_to, gap_to + 0.2], ['中', gap_to + 0.2, gap_to + 0.4], ['安静', gap_to + 0.4, gap_to + 0.8]]
    ann = [[c, 1.0 + 0.3 * i, 1.3 + 0.3 * i] for i, c in enumerate(said)]
    monkeypatch.setattr(R, 'asr_cached', lambda cfg, key, fn: ann if key.startswith('hs') else
                        [w for w in ann + story] if key.endswith(':0.00') else [['安静', 0.0, 0.4]])
    spoken = [(1.0, 2.8), (3.3, 1.0 + 0.3 * len(said)), (gap_to, gap_to + 8.0)]

    def vad(y, min_sil=120):
        off = 0.0 if len(y) > 12 * R.SR else None
        return [(a, min(b, len(y) / R.SR)) for a, b in spoken if a < len(y) / R.SR] if off is not None else []
    monkeypatch.setattr(R, 'vad', vad)
    cfg = dict(platform_words=[], chat_words=[], llm=dict(enabled=False), book=dict(title='示例书'), asr=dict(engine='whisper', model='large-v3'))
    e = dict(idx=801, num=802, numstr='0802', title='一败涂地', head_pre=0.0, start=0.0, end=600.0)
    return cfg, e, x


def test_music_after_announcement_is_not_an_intro(monkeypatch):
    """先报幕、后放过场音乐的书：音乐每集一样，指纹当成片头，把报幕和音乐后的头几个字都剪了。"""
    cfg, e, x = _ann_then_music(monkeypatch, '第八百零一集一败涂地')
    R._S.ann = None
    cut, how, flags = R.refine_head(cfg, e, dict(head_end=10.3), x)
    assert not how.startswith('片头') and '第八百零一集' in how
    assert R.keep_variant(e, x, cut, how, R._S.ann)['hk'] < 1.0               # 从报幕开口处留起
    assert cut <= 9.2                                                         # 报幕也剪的话，不碰正文
    # 开口说的不是报幕（片头介绍），或者集数对不上：照旧当片头
    for said in ('欢迎收听有声小说示例书', '第五百五十集别的标题'):
        cfg, e, x = _ann_then_music(monkeypatch, said)
        assert not R.ann_then_sting(cfg, e, x, 10.3)
    # 音乐后头一句太短、人声检测没听到：一样算
    cfg, e, x = _ann_then_music(monkeypatch, '第八百零一集一败涂地')
    monkeypatch.setattr(R, 'vad', lambda y, min_sil=120: [(1.0, 2.8), (3.3, 4.0)])
    assert R.ann_then_sting(cfg, e, x, 10.3)
    # 报幕后紧接正文、没有音乐：不归这条管
    cfg, e, x = _ann_then_music(monkeypatch, '第八百零一集一败涂地', gap_to=4.6)
    assert not R.ann_then_sting(cfg, e, x, 10.3)


def test_announcement_with_wrong_number_but_right_title(monkeypatch):
    """集数报错了，标题对得上：也是报幕。"""
    cfg, e, x = _ann_then_music(monkeypatch, '第五百五十集一败涂地')
    assert R.ann_then_sting(cfg, dict(e, title='一败涂地'), x, 10.3)
    assert not R.ann_then_sting(cfg, dict(e, title='再败第九'), x, 10.3)


def test_cut_never_lands_inside_story_over_music(monkeypatch):
    """音乐和正文叠在一起：片头的尾巴压着正文开口、片尾音乐垫着最后一句，剪口都要让开人声。"""
    x, e = R.np.zeros(75 * R.SR, R.np.float32), dict(head_pre=0.0)
    for spoken, want in (([(4.06, 4.22), (4.38, 5.2)], 4.06), ([(0.5, 2.0), (4.1, 5.5)], None), ([(4.8, 5.6)], None), ([], None)):
        monkeypatch.setattr(R, 'vad', lambda y, min_sil=120, v=spoken: v)
        assert R.story_over_intro(e, x, 4.65) == want, spoken
    y = R.np.zeros(60 * R.SR, R.np.float32)
    for spoken, want in (([(2.0, 6.9)], 50.9), ([(2.0, 5.9)], None), ([(2.0, 6.9), (8.0, 9.0)], None), ([(2.0, 9.0)], None)):
        monkeypatch.setattr(R, 'vad', lambda y, min_sil=120, v=spoken: v)      # 时间从剪口前 6 秒算起
        got = R.over_music(y, 50.0)
        assert got == (pytest.approx(want) if want else None), spoken
