"""命令行解析、每本书的文件锁、日志文件。"""
import os
import subprocess
import sys

import pytest

from cutaudio.cli import parse
from cutaudio.common import BookBusy, book_lock, book_log


def test_cut_tokens_may_start_with_minus():
    a = parse(['cut', '示例书', '190', '15:08-', '5', '-0:03', '--force'])
    assert a.tokens == ['190', '15:08-', '5', '-0:03'] and a.force
    a = parse(['cut', '示例书', '--parts', '2', '5', '-0:03'])
    assert a.parts == 2 and a.tokens == ['5', '-0:03']
    assert parse(['keep', '示例书', '993', '0:42-21:41']).tokens == ['993', '0:42-21:41']


def test_flags_and_values():
    a = parse(['auto', '示例书', '另一本', '--merge', '--parts=3', '--yes'])
    assert a.targets == ['示例书', '另一本'] and a.merge and a.parts == 3 and a.yes
    a = parse(['ui', '示例书', '--port=9000', '--no-browser'])
    assert a.port == 9000 and a.no_browser
    assert parse(['ui', '示例书']).port == 8765
    assert parse(['review', '示例书', '3,4']).nums == '3,4'


@pytest.mark.parametrize('argv,hint', [
    (['auto', '示例书', '--marge'], '--merge'),          # 写错的开关：以前会被悄悄忽略、按默认方式跑完
    (['ui', '示例书', '--port=abc'], '1~65535'),
    (['export', '示例书', '--parts', '99'], '1~20'),
    (['cut', '示例书', '5', '1:00-', '--forse'], '--force'),
    (['scan', '示例书', '--yes'], '不认识'),              # 这个命令不认 --yes
])
def test_bad_flags_stop_with_a_hint(argv, hint, capsys):
    with pytest.raises(SystemExit) as e:
        parse(argv)
    assert e.value.code == 2
    assert hint in capsys.readouterr().err


def test_unknown_command(capsys, monkeypatch):
    from cutaudio import cli
    monkeypatch.setattr(sys, 'argv', ['ca', 'atuo', '示例书'])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code == 2 and 'auto' in capsys.readouterr().err


def test_book_lock_blocks_another_process(tmp_path):
    cfg = {'work': os.fspath(tmp_path), 'name': '示例书'}
    code = ('import sys; from cutaudio.common import book_lock, BookBusy\n'
            'try:\n'
            '    with book_lock({"work": sys.argv[1], "name": "示例书"}, "测试"): print("got")\n'
            'except BookBusy as ex: print("busy", ex)\n')
    run = lambda: subprocess.run([sys.executable, '-c', code, os.fspath(tmp_path)], capture_output=True, text=True,
                                 encoding='utf-8', cwd=os.path.dirname(os.path.dirname(__file__))).stdout
    with book_lock(cfg, 'ca auto'):
        with book_lock(cfg, 'ca cut'):          # 同一进程里嵌套：不算冲突
            pass
        out = run()
        assert out.startswith('busy') and '示例书' in out
    assert run().startswith('got')                # 用完就放开


def test_book_lock_error_type(tmp_path):
    assert issubclass(BookBusy, Exception) and not issubclass(BookBusy, SystemExit)


def test_book_log_keeps_output_and_traceback(tmp_path, capsys):
    cfg = {'work': os.fspath(tmp_path), 'name': '示例书'}
    with pytest.raises(ZeroDivisionError):
        with book_log(cfg, 'ca 测试'):
            print('第一步做完')
            1 / 0
    text = (tmp_path / 'run.log').read_text(encoding='utf-8')
    assert '===== ca 测试' in text and '第一步做完' in text and 'ZeroDivisionError' in text and 'Traceback' in text
    assert '第一步做完' in capsys.readouterr().out          # 终端照样看得到
