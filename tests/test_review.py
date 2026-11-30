import csv
import os
import pytest
from cutaudio import review as V


def test_mmss_and_parse_time():
    assert V.mmss(569.51) == '9:29.5'
    assert V.mmss(14.0) == '0:14.0'
    assert V.parse_time('9:30') == 570
    assert V.parse_time('9：30') == 570          # 全角冒号
    assert V.parse_time('1:02:03') == 3723
    assert V.parse_time('45.5') == 45.5
    assert V.parse_time('0.03') == 3              # 分.秒（两位秒）
    assert V.parse_time('12.17') == 737
    assert V.parse_time('1.02.03') == 3723
    assert V.parse_time('15:33.5') == 933.5
    assert V.parse_ranges('-0.03') == [(None, 3)]
    assert V.parse_ranges('0.04-') == [(4, None)]
    assert V.parse_ranges('保留0.04-') == [(None, 4)]                  # 写要留下的段：剪掉两头
    assert V.parse_ranges('keep 0:04-15:08') == [(None, 4), (908, None)]
    assert V.parse_ranges('保留-15.08；3:10-3:25') == [(908, None), (190, 205)]
    with pytest.raises(ValueError):
        V.parse_ranges('保留-')
    assert V.parse_time('不剪') == 'keep'
    assert V.parse_time('  ') is None


def write_table(cfg, rows):
    os.makedirs(cfg['output'], exist_ok=True)
    with open(V.fix_path(cfg), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, V.HEAD, restval='')
        w.writeheader()
        w.writerows(rows)


def read_table(cfg):
    with open(V.fix_path(cfg), encoding='utf-8-sig', newline='') as f:
        return {r['集数']: r for r in csv.DictReader(f)}


def plan_row(idx, num, **kw):
    r = dict(idx=idx, num=num, title='标题', dur=600.0, head_cut=14.0, tail_cut=590.0, head_how='片头', tail_how='片尾', flags=[])
    r.update(kw)
    return r


def test_parse_ranges():
    assert V.parse_ranges('15:08-16:04；2:18- , -0:05') == [(908, 964), (138, None), (None, 5)]
    assert V.parse_ranges('12:17 到 12:54') == [(737, 774)]
    assert V.parse_ranges('') == []
    for bad in ('15:08', '16:04-15:08', '九分-十分'):
        with pytest.raises(ValueError):
            V.parse_ranges(bad)
    assert V.parse_restore('恢复开头；结尾') == ['head', 'tail']
    with pytest.raises(ValueError):
        V.parse_restore('全部')


def test_time_mapping_with_middle_cut():
    from cutaudio.common import kept_len, play_to_src, src_to_play
    p = plan_row(0, '1', head_cut=20.0, tail_cut=500.0, cuts=[[100.0, 130.0]])
    assert kept_len(p) == 450.0
    assert play_to_src(p, 0) == 20.0
    assert play_to_src(p, 80) == 100.0 and play_to_src(p, 80, after=True) == 130.0
    assert play_to_src(p, 90) == 140.0
    assert src_to_play(p, 140.0) == 90.0 and src_to_play(p, 110.0) is None and src_to_play(p, 10.0) is None


def test_fix_from_table_and_command_line(make_cfg, monkeypatch):
    """播放时间换算成原音频时间：开头剪掉 14 秒，所以成品里的 15:08 是原音频的 15:22。"""
    cfg = make_cfg()
    monkeypatch.setattr(V, '_snap', lambda src, e, t: t)
    write_table(cfg, [dict(集数='0002', 剪掉='9:00-'), dict(集数='3', 剪掉='1:00-1:30；-0:05'),
                      dict(集数='4', 剪掉='九分'), dict(集数='99', 剪掉='1:00-')])
    plan = [plan_row(i, f'{i + 1:04d}') for i in range(5)]
    eps = [dict(idx=i, src='s') for i in range(5)]
    n = V.apply_fixes(cfg, plan, eps, {'s': {}}, extra={5: ('', '恢复开头')})
    assert n == 3
    assert plan[1]['tail_cut'] == 554.0 and plan[1]['head_cut'] == 14.0 and plan[1]['flags'] == ['已人工确认']
    assert plan[2]['head_cut'] == 19.0 and plan[2]['cuts'] == [[74.0, 104.0]]   # 先换算再剪：都按填写时的成品算
    assert plan[4]['head_cut'] == 0.0 and plan[4]['tail_cut'] == 590.0
    assert plan[0].get('cuts') is None and plan[0]['flags'] == []
    t = read_table(cfg)
    assert t['0002']['剪掉'] == '' and t['4']['剪掉'] == '九分' and '看不懂' in t['4']['备注']
    assert '书里没有' in t['99']['备注']
    manual = V.load_manual(cfg)
    assert manual['2'] == {'tail': 554.0} and manual['5'] == {'head': 0.0}

    # 再改一次：第 2 集成品现在长 9:00，中间再剪一段；第 3 集撤销
    auto = [plan_row(i, f'{i + 1:04d}') for i in range(5)]
    plan = [dict(p) for p in auto]
    V.apply_fixes(cfg, plan, eps, {'s': {}}, extra={2: ('1:00-1:10', ''), 3: ('', '撤销')})
    assert plan[1]['tail_cut'] == 554.0 and plan[1]['cuts'] == [[74.0, 84.0]]
    assert plan[2] == auto[2]
    V.sync_fix_table(cfg, plan)
    t = read_table(cfg)
    assert '中间剪掉 1 段' in t['0002']['已改'] and '成品里本集 8:50.0' in t['0002']['备注']
    assert '3' not in t and '0003' not in t                # 撤销了、也不需要核对：不再列出


def test_legacy_table_columns_are_original_audio_time(make_cfg, monkeypatch):
    cfg = make_cfg()
    monkeypatch.setattr(V, '_snap', lambda src, e, t: t)
    os.makedirs(cfg['output'], exist_ok=True)
    with open(V.fix_path(cfg), 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, ['集数', '标题', '开头剪到', '结尾从', '备注'])
        w.writeheader()
        w.writerow(dict(集数='168', 标题='a', 开头剪到='', 结尾从='9:30', 备注=''))
        w.writerow(dict(集数='7', 标题='b', 开头剪到='0', 结尾从='不剪', 备注=''))
    plan = [plan_row(0, '168'), plan_row(1, '7')]
    assert V.apply_fixes(cfg, plan, [dict(idx=0, src='s'), dict(idx=1, src='s')], {'s': {}}) == 2
    assert plan[0]['tail_cut'] == 570.0
    assert plan[1]['head_cut'] == 0.0 and plan[1]['tail_cut'] == 600.0
    V.sync_fix_table(cfg, plan)
    with open(V.fix_path(cfg), encoding='utf-8-sig') as f:
        assert f.readline().strip() == ','.join(V.HEAD)       # 换成新表头，旧的两栏已换算进 manual_cuts.json


def test_cmd_edits():
    assert V.parse_cmd_edits(['190', '15:08-', '373', '12:17-12:54', '-0:03', '1314', '恢复结尾']) == \
        {190: ('15:08-', ''), 373: ('12:17-12:54；-0:03', ''), 1314: ('', '恢复结尾')}
    assert V.keep_tokens(['993', '0:42-21:41', '5', '0.04-', '恢复结尾', '保留-9:00']) == \
        ['993', '保留0:42-21:41', '5', '保留0.04-', '恢复结尾', '保留-9:00']
    e = V.parse_cmd_edits(V.keep_tokens(['993', '0:42-21:41']))
    assert V.parse_ranges(e[993][0]) == [(None, 42), (1301, None)]
    # cut 里同一集写两次：两段都按改之前的成品时间算，等于保留中间
    e = V.parse_cmd_edits(['993', '-0:41', '993', '21:42-'])
    assert V.parse_ranges(e[993][0]) == [(None, 41), (1302, None)]
    e = V.parse_cmd_edits(['164', '保留', '0.04-'])                 # “保留”和时间段分开写也行
    assert V.parse_ranges(e[164][0]) == [(None, 4)]
    with pytest.raises(SystemExit):
        V.parse_cmd_edits(['15:08-'])


def test_sync_fix_table_always_exists(make_cfg):
    cfg = make_cfg()
    plan = [plan_row(0, '0001', flags=['建议试听']), plan_row(1, '0002'), plan_row(2, '0003', flags=['片尾异常'])]
    V.sync_fix_table(cfg, [plan[1]])
    assert os.path.exists(V.fix_path(cfg)) and read_table(cfg) == {}     # 没什么要核对的也有表，只有表头
    write_table(cfg, [dict(集数='0002', 剪掉='9:30-', 备注='')])
    V.sync_fix_table(cfg, plan)
    t = read_table(cfg)
    assert list(t) == ['0001', '0002', '0003']
    assert '结尾剪掉 10.0 秒' in t['0001']['备注'] and '建议试听' in t['0001']['备注']
    assert t['0002']['剪掉'] == '9:30-'                                   # 填了还没套用的保留
    assert '片尾异常' in t['0003']['备注']


def test_greet_back():
    from cutaudio.refine import greet_back
    s = [(0, 3, '都全部的身体一颤'), (5.0, 5.5, '大家好'), (5.6, 6.8, '我是某主播'), (7.0, 7.6, '在此呢'),
         (7.8, 9.0, '给大家推荐一本我的新书')]
    assert greet_back(s, 4) == 1
    assert greet_back(s, 1) == 1
    s2 = [(0, 3, '他说'), (3.2, 4, '我很好'), (4.2, 6, '给大家推荐一本我的新书')]
    assert greet_back(s2, 2) == 2


def test_listen_clips():
    p = plan_row(0, '1', head_cut=14.0, tail_cut=590.0, cuts=[[100.0, 130.0]])
    c = V.listen_clips(p)
    assert c[0] == ('开头', [(11.0, 14.0), (14.0, 19.0)])               # 剪掉的最后 3 秒 | 成品头 5 秒
    assert c[1][0].startswith('中间剪口（成品 1:26') and c[1][1] == [(95.0, 100.0), (130.0, 135.0)]
    assert c[2][1] == [(585.0, 590.0), (590.0, 593.0)]                    # 成品最后 5 秒 | 剪掉的头 3 秒
    q = plan_row(0, '1', head_cut=0.0, tail_cut=600.0)
    assert V.listen_clips(q)[0] == ('开头', [(0.0, 5.0)]) and V.listen_clips(q)[-1][1] == [(595.0, 600.0)]


def test_cmd_edit_replaces_stale_bad_cell(make_cfg, monkeypatch, capsys):
    """表里留着上次没套用成的内容，命令行再改这一集时要整格替换，不能拼在一起连坐失败。"""
    cfg = make_cfg()
    monkeypatch.setattr(V, '_snap', lambda src, e, t: t)
    write_table(cfg, [dict(集数='0001', 剪掉='-0.00.0；坏', 备注='看不懂，未套用：太短')])
    plan = [plan_row(0, '0001')]
    assert V.apply_fixes(cfg, plan, [dict(idx=0, src='s')], {'s': {}}, extra={1: ('-0.03', '')}) == 1
    assert plan[0]['head_cut'] == 17.0                    # 成品开头再剪 3 秒（原来开头剪 14 秒）
    t = read_table(cfg)
    assert t['0001']['剪掉'] == '' and '看不懂' not in t['0001']['备注']
    V.apply_fixes(cfg, [plan_row(0, '0001')], [dict(idx=0, src='s')], {'s': {}}, extra={1: ('九分-', '')})
    assert '第 1 集没有套用：“九分”不是时间' in capsys.readouterr().out    # 出错原因直接打在终端上


def test_manual_edit_keeps_auto_mid_cuts():
    auto = plan_row(0, '0001', cuts=[[30.0, 50.0]])
    p = V.apply_one(auto, {'tail': 580.0})
    assert p['cuts'] == [[30.0, 50.0]] and p['tail_cut'] == 580.0      # 改结尾不会丢掉自动剪的中间那段
    p = V.apply_one(auto, {'cuts': [[100.0, 110.0]]})
    assert p['cuts'] == [[30.0, 50.0], [100.0, 110.0]]
    p = V.apply_one(auto, {'cuts': [], 'no_auto_cuts': True})              # 恢复中间
    assert 'cuts' not in p
