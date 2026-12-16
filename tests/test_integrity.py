from cutaudio import integrity as I
from cutaudio.export import order_episodes


def row(n, said=None, dur=1100.0, txt=None):
    return dict(num=f'{n:03d}', dur=dur, flags=[], head_txt=txt if txt is not None else (f'第{said}集。正文' if said else '正文'))


def cfg(**kw):
    return dict(book=dict(title='示例书'), name='示例书', **kw)


def test_whole_book_offset_and_lost_hundreds_are_not_problems():
    """前面多了 4 个片花、主题曲文件：全书错开 4；报幕紧贴片头，百位常被吃掉（第三百零三集 → 第三集）、听错。"""
    plan = [row(n, n - 4) for n in range(5, 400)]
    for i in range(0, len(plan), 7):
        n = int(plan[i]['num'])
        plan[i] = row(n, (n - 4) % 100)                       # 百位被吃掉
    plan[50] = row(55, 1251)                                  # 听错一位
    r = I.check(cfg(), plan)
    assert [tuple(x) for x in r['runs']] == [(4, 5, 399)]
    assert r['swap'] == [] and I.blocking(r, cfg()) == []
    assert r['noisy'] <= 2
    assert any('大 4' in x for x in I.summary(r)) and len(I.summary(r)) <= 3


def test_segments_swap_foreign_short():
    plan = [row(n, n) for n in range(540, 560)] + [row(n, n - 1) for n in range(560, 580)]
    by = {int(p['num']): i for i, p in enumerate(plan)}
    plan[by[553]] = row(553, txt='欢迎收听由某平台出品《另一本书》，某主播为您播讲。第一百七十七集')
    plan[by[566]], plan[by[567]] = row(566, 566), row(567, 565)   # 两集报的正好是对方该报的：顺序颠倒
    plan[by[570]] = row(570, 569, dur=240.0)                      # 只有 4 分钟
    r = I.check(cfg(), plan)
    assert [tuple(x) for x in r['runs']][0][0] == 0 and [tuple(x) for x in r['runs']][-1][0] == 1
    assert (553, '开头是别的书《另一本书》') in r['foreign']
    assert r['swap'] == [(566, 567)]
    assert r['short'] == [(570, 240.0)]
    assert {tuple(ns) for ns, _, _ in I.blocking(r, cfg())} == {(553,), (566, 567)}   # 过短只提醒，不建议删
    assert I.blocking(r, cfg(exclude=[553], swap=[[567, 566]])) == []


def test_one_backward_number_is_not_a_swap():
    """“第七集”之后是“第二集”：一个听错的数，不是两集对调。"""
    plan = [row(n, n - 4) for n in range(5, 40)]
    plan[0] = row(5, 7)
    assert I.check(cfg(), plan)['swap'] == []


def test_own_title_misheard_is_not_foreign():
    plan = [row(1, txt='欢迎收听由某平台出品《示列书》第一集')] + [row(n, n) for n in range(2, 8)]
    assert I.check(cfg(), plan)['foreign'] == []


def test_parroted_prompt_number_ignored():
    assert I.spoken_num('第一千二百三十四集。正文') is None
    assert I.spoken_num('第五百八十三集。正文') == 583


def test_order_episodes():
    eps = [dict(num=n, idx=i) for i, n in enumerate([955, 956, 957, 958, 959, 998])]
    out = order_episodes(dict(exclude=[998], swap=[[957, 958]]), eps)
    assert [e['num'] for e in out] == [955, 956, 958, 957, 959]


def test_narrator_in_brackets_is_not_another_book():
    plan = [row(1, txt='您现在收听的是长篇小说《示列书》，作者某作者，演播《某主播》，由某平台出品。第一集')] + \
        [row(n, n) for n in range(2, 8)]
    c = cfg()
    c['book'].update(author='某作者', narrator='某主播')
    assert I.check(c, plan)['foreign'] == []
    plan[0] = row(1, txt='您现在收听的是《续作》，演播《某主播》，由某平台出品。')
    assert I.check(c, plan)['foreign'] == [(1, '开头是别的书《续作》')]


def test_shared_generic_char_is_not_same_book():
    plan = [row(1, txt='欢迎收听由某平台出品《另一本书》第一集')] + [row(n, n) for n in range(2, 8)]
    assert I.check(cfg(), plan)['foreign'] == [(1, '开头是别的书《另一本书》')]     # 只共一个“书”字不算本书


def test_number_after_spoken_credits():
    assert I.spoken_num('《示例书》改编自某网同名小说，某作者原著，某工作室制作。第一百二十五集。此时') == 125
    assert I.spoken_num('他说第三句话的时候') is None


def test_truncated_m4a_is_reported(tmp_path):
    """后半截没下载下来：文件头还写着全长，声音提前没了，要报缺了多少。"""
    import subprocess

    import imageio_ffmpeg

    from cutaudio.scan import damage_scan
    ok, cut = tmp_path / 'ok.m4a', tmp_path / 'cut.m4a'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-f', 'lavfi', '-i', 'anoisesrc=d=40:a=0.1', '-c:a', 'aac', '-movflags', '+faststart', str(ok)],
                   check=True)
    data = ok.read_bytes()
    cut.write_bytes(data[:len(data) // 2])
    assert damage_scan(str(ok))[1] == 0
    _, lost, spans = damage_scan(str(cut))
    assert 15 < lost < 25 and spans[-1][1] > 39


def test_missing_second_half_is_counted_in_full(make_cfg, monkeypatch):
    """声音到 125 秒就没了、文件头写着 736 秒：要报缺 10 分钟，不能按解出来的长度截成 0 秒。"""
    from cutaudio import scan
    from cutaudio.common import wpath
    cfg = make_cfg()
    src = dict(orig='/x/第66集.m4a', key='k', sig='1')
    with open(wpath(cfg, 'damage.json'), 'w', encoding='utf-8') as f:
        f.write('{"第66集.m4a": {"sig": "1", "lost": 610.6, "spans": [[125.6, 736.1]], "decoded": 2}}')
    e = dict(start=0.0, end=125.6, numstr='66', title='')
    scan.mark_damage(cfg, [src], {'k': [e]})
    assert e['damage'] == dict(lost=610.6, spans=[[125.6, 736.1]])
