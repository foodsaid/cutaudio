import os
import pytest
import yaml


@pytest.fixture
def make_cfg(tmp_path):
    """在临时数据目录里造一份配置：tmp/configs/测试书.yaml，数据目录就是 tmp。"""
    def _make(**user):
        d = tmp_path / 'configs'
        d.mkdir(exist_ok=True)
        user.setdefault('input', 'books/测试书')
        p = d / '测试书.yaml'
        p.write_text(yaml.safe_dump(user, allow_unicode=True), encoding='utf-8')
        from cutaudio.common import load_config
        return load_config(os.fspath(p))
    return _make


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def no_single_model(monkeypatch):
    """测试默认按 Whisper 的流程走，不看这台机器装没装 Qwen3-ASR；测单模型的用例自己在配置里写 engine: qwen。"""
    from cutaudio import qwen
    monkeypatch.setattr(qwen, 'ready', lambda *a, **k: False)
