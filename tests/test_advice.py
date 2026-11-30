from cutaudio import advice as A


def plan_row(num='0005', **kw):
    p = dict(idx=4, num=num, title='', dur=600.0, head_cut=30.0, tail_cut=580.0, head_how='片头', tail_how='片尾', flags=[])
    p.update(kw)
    return p


def test_questions_from_flags():
    q = A.questions(plan_row(flags=['开头插话44秒（大模型判定），切点可能偏早，建议试听', '未发现片尾']))
    assert ('head', 'over') in [x[:2] for x in q] and ('tail', 'left') in [x[:2] for x in q]
    q = A.questions(plan_row(flags=['片头剪切时长异常(7.0s,常见25.7s)']))
    assert [x[:2] for x in q] == [('head', 'left')]                    # 剪得比一般少：可能还有片头/插话
    q = A.questions(plan_row(flags=['片尾剪切时长异常(90.0s,常见20.0s)']))
    assert [x[:2] for x in q] == [('tail', 'over')]                    # 剪得比一般多：可能剪掉了正文
    assert A.questions(plan_row(flags=['已人工确认', '未发现片尾'])) == []


def rows():
    return [dict(t0=0.0, t1=20.0, text='片头音乐', kept=False), dict(t0=22.0, t1=27.0, text='听故事前点赞', kept=False),
            dict(t0=28.0, t1=33.0, text='他推开门走了进来', kept=False), dict(t0=30.5, t1=40.0, text='屋里没有人', kept=True)]


def test_suggest_commands_use_player_time():
    cfg = dict(name='示例书')
    p = plan_row(head_cut=30.0)
    listen, fix = A.suggest(cfg, p, 'head', dict(verdict='over', line=2), rows())
    assert listen == '从 0:00 听 20 秒' and fix == 'ca cut 示例书 5 恢复开头 -0:27.7'
    p = plan_row(head_cut=20.0)
    r = [dict(t0=20.5, t1=26.0, text='欢迎订阅点赞', kept=True), dict(t0=27.0, t1=33.0, text='他推开门', kept=True)]
    _, fix = A.suggest(cfg, p, 'head', dict(verdict='left', line=0), r)
    assert fix == 'ca cut 示例书 5 -0:07.0'                             # 正文在成品 0:07 开口：剪到这里
    p = plan_row(tail_cut=590.0)
    r = [dict(t0=560.0, t1=566.0, text='欲知后事如何', kept=True), dict(t0=570.0, t1=580.0, text='喜欢的话点个订阅', kept=True)]
    _, fix = A.suggest(cfg, p, 'tail', dict(verdict='left', line=1), r)
    assert fix == 'ca cut 示例书 5 9:00.0-'


def test_impact_and_text():
    items = [dict(num='0005', part='head', prio=A.HIGH, lost=50.0, verdict='over', why='剪掉的部分里有正文',
                  reason='开头插话', listen='从 0:00 听 20 秒', fix='ca cut 示例书 5 恢复开头', evidence=[('已剪', '他推开门')]),
             dict(num='0006', part='tail', prio=None, lost=0.0, verdict='ok', why='', reason='', listen='', fix=None, evidence=[])]
    big, msg = A.impact({}, items, 1000)
    assert not big and '1 处可能剪掉了正文' in msg
    assert A.impact({}, items * 6, 100)[0]                              # 100 集里 6 处可能剪掉正文：影响大
    assert not A.impact({}, items * 6, 1000)[0]                         # 1000 集里 6 处：不到 3%，照常导出
    assert A.impact({}, [dict(items[0], lost=700.0)], 1000)[0]          # 可能丢的正文超过 10 分钟
    lines = A.summary_lines(items, '示例书')
    assert '1 处要听（程序已复核排除 1 处）' in lines[0] and '第 5 集开头' in lines[1]


def test_one_question_per_spot():
    q = A.questions(plan_row(flags=['片头前有6秒内容', '报幕为推断', '开头插话44秒（大模型判定），切点可能偏早']))
    assert [x[:2] for x in q] == [('head', 'over')]


def test_announcement_line_is_not_chat(monkeypatch):
    """大模型把保留下来的“第二集”指成主播的话：报幕本该留着，不算还有广告。"""
    import cutaudio.advice as M
    monkeypatch.setattr('cutaudio.refine.ask_llm', lambda cfg, prompt, purpose='': dict(
        cut_has_story=False, kept_has_chat=True, chat_line=3, reason='第 3 句是标题'))
    cfg = dict(llm=dict(enabled=True), book=dict(title='示例书'), platform_words=[], chat_words=[])
    rows = [dict(t0=0, t1=2, text='某某剧场', kept=False), dict(t0=2, t1=8, text='欢迎收听由某平台出品', kept=False),
            dict(t0=36, t1=37, text='第二集', kept=True), dict(t0=37, t1=39, text='这世界从来不相信眼泪', kept=True),
            dict(t0=39, t1=45, text='他掀开窝棚的帘子', kept=True)]
    v = M.judge(cfg, plan_row(), 'head', 'left', rows)
    assert v['verdict'] == 'ok'


def test_tail_question_never_points_at_the_opening(monkeypatch):
    """47 秒的短集：问结尾时大模型指到开头那句平台介绍，不能建议从 0:02 剪到结尾。"""
    import cutaudio.advice as M
    monkeypatch.setattr('cutaudio.refine.ask_llm', lambda cfg, prompt, purpose='': dict(
        cut_has_story=False, kept_has_chat=True, chat_line=1, reason='第 1 句为片头出品信息'))
    cfg = dict(llm=dict(enabled=True), book=dict(title='示例书'), platform_words=[], chat_words=[])
    p = plan_row(dur=47.0, head_cut=0.0, tail_cut=47.0)
    rows = [dict(t0=0.5, t1=28.0, text='欢迎收听由某平台出品的有声剧，欢迎订阅', kept=True),
            dict(t0=30.0, t1=33.0, text='第四十四集', kept=True), dict(t0=33.0, t1=46.0, text='车队开得很快', kept=True)]
    assert M.judge(cfg, p, 'tail', 'left', rows)['verdict'] != 'left'


def test_echo_or_title_is_not_lost_story():
    from cutaudio.advice import repeat_only
    c = dict(book=dict(title='示例书'))
    rows = [dict(text='心里更是咯噔一下', kept=True), dict(text='如同坠入了深渊', kept=True), dict(text='深渊', kept=False)]
    assert repeat_only(c, 'tail', rows, rows[2:])
    rows2 = rows[:2] + [dict(text='示例书', kept=False), dict(text='感谢您的收听', kept=False)]
    assert repeat_only(c, 'tail', rows2, rows2[2:3])          # 大模型指的“正文”是片尾念的书名
    assert not repeat_only(c, 'tail', rows2, rows2[2:])        # 结束语不是回声：照常判断
    rows3 = rows[:2] + [dict(text='他转身就走', kept=False)]
    assert not repeat_only(c, 'tail', rows3, rows3[2:])
