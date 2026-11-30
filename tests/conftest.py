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
