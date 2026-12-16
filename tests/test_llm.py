"""大模型接口：Ollama / OpenAI 兼容接口都能用；回答按格式严格检查，不合格当作拿不准。"""
import io
import json

import pytest

from cutaudio import llm


def cfg(api='ollama', url='http://localhost:11434'):
    return {'llm': {'api': api, 'url': url, 'model': 'm', 'api_key_env': None}}


@pytest.mark.parametrize('purpose,ans,want', [
    ('片头插话', {'first': 3}, {'first': 3}),
    ('片头插话', {'first': '3'}, {'first': 3}),
    ('片尾口播', {'first': 0, 'extra': 1}, {'first': 0}),
    ('核对复核', {'cut_has_story': False, 'kept_has_chat': 'true', 'chat_line': 'null', 'reason': 'x' * 500},
     {'cut_has_story': False, 'kept_has_chat': True, 'chat_line': None, 'reason': 'x' * 200}),
    ('标题备注', {'drop': [1, '2', 'x', True]}, {'drop': [1, 2]}),
])
def test_validate_accepts(purpose, ans, want):
    assert llm.validate(purpose, ans) == want


@pytest.mark.parametrize('purpose,ans', [
    ('片头插话', {}),                                  # 缺字段
    ('片头插话', {'first': -1}),                       # 超出范围
    ('片头插话', {'first': 'abc'}),
    ('片头插话', {'first': True}),
    ('片头插话', [1, 2]),                              # 不是对象
    ('核对复核', {'cut_has_story': 'maybe', 'kept_has_chat': False}),
    ('标题备注', {'drop': 'all'}),
])
def test_validate_rejects(purpose, ans):
    with pytest.raises(llm.LLMBadAnswer):
        llm.validate(purpose, ans)


def fake_open(monkeypatch, reply):
    seen = []

    def _open(req, timeout):
        seen.append(req)
        return io.BytesIO(json.dumps(reply).encode())
    monkeypatch.setattr(llm, 'http_open', _open)
    return seen


def test_ollama_backend(monkeypatch):
    seen = fake_open(monkeypatch, {'message': {'content': '{"first": 2}'}})
    assert llm.chat_json(cfg(), 'hi', '片头插话') == {'first': 2}
    assert seen[0].full_url == 'http://localhost:11434/api/chat'
    assert json.loads(seen[0].data)['format'] == 'json'


def test_openai_backend(monkeypatch):
    monkeypatch.setenv('MY_KEY', 'secret')
    c = cfg('openai', 'http://localhost:8080')
    c['llm']['api_key_env'] = 'MY_KEY'
    seen = fake_open(monkeypatch, {'choices': [{'message': {'content': '{"first": 5}'}}]})
    assert llm.chat_json(c, 'hi', '片尾口播') == {'first': 5}
    assert seen[0].full_url == 'http://localhost:8080/v1/chat/completions'
    assert json.loads(seen[0].data)['response_format'] == {'type': 'json_object'}
    assert seen[0].get_header('Authorization') == 'Bearer secret'


def test_bad_answer_is_treated_as_unsure(monkeypatch):
    """模型胡乱回答：片头判断不采信（返回 None，交给规则）。"""
    from cutaudio import refine as R
    fake_open(monkeypatch, {'message': {'content': 'not json'}})
    c = cfg()
    c['book'] = {'title': '示例书'}
    assert R._ask_start(c, [(0, 1, '第一句'), (1, 2, '第二句')]) is None


def test_llm_calls_counted_per_book(tmp_path, monkeypatch):
    """排队处理时，一本书问大模型的次数不能记到下一本书头上。"""
    import os
    from cutaudio import refine as R
    monkeypatch.setattr(llm, 'http_open', lambda req, timeout: io.BytesIO(json.dumps({'message': {'content': '{"first": 1}'}}).encode()))
    a, b = cfg(), cfg()
    a['work'], b['work'] = os.fspath(tmp_path / 'a'), os.fspath(tmp_path / 'b')
    R.ask_llm(a, 'x', '片头插话')
    R.ask_llm(a, 'x', '片头插话')
    R.ask_llm(b, 'x', '片尾口播')
    R.llm_record(a)
    R.llm_record(b)
    assert json.loads((tmp_path / 'a' / 'llm_stats.json').read_text()) == {'片头插话': 2}
    assert json.loads((tmp_path / 'b' / 'llm_stats.json').read_text()) == {'片尾口播': 1}


def test_line_number_given_as_list_takes_first():
    from cutaudio.llm import validate
    a = dict(cut_has_story=False, kept_has_chat=True)
    assert validate('核对复核', dict(a, chat_line=[4, 5]))['chat_line'] == 4
    assert validate('核对复核', dict(a, chat_line=[]))['chat_line'] is None
