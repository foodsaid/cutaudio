"""语音识别模型固定版本：先找固定的版本，没有就用本机已有的任何版本（离线优先），都没有才下载固定的版本。"""
import pytest

from cutaudio import asr


def fake_download(monkeypatch, have):
    calls = []

    def dl(name, local_files_only=False, revision=None, **kw):
        calls.append((name, local_files_only, revision))
        if local_files_only:
            if (name, revision) in have:
                return f'/models/{name}@{revision}'
            raise FileNotFoundError
        return f'/downloaded/{name}@{revision}'
    import faster_whisper.utils
    monkeypatch.setattr(faster_whisper.utils, 'download_model', dl)
    return calls


def test_pinned_revision_first(monkeypatch):
    rev = asr.MODELS['large-v3']['revision']
    fake_download(monkeypatch, {('large-v3', rev), ('large-v3', None)})
    assert asr.model_path('large-v3') == f'/models/large-v3@{rev}'


def test_any_local_version_when_offline(monkeypatch):
    fake_download(monkeypatch, {('large-v3', None)})
    assert asr.model_path('large-v3') == '/models/large-v3@None'


def test_download_pinned_only_when_allowed(monkeypatch):
    calls = fake_download(monkeypatch, set())
    with pytest.raises(FileNotFoundError):
        asr.model_path('large-v3')
    assert all(c[1] for c in calls)                       # 不允许下载时不联网
    assert asr.model_path('large-v3', download=True) == f"/downloaded/large-v3@{asr.MODELS['large-v3']['revision']}"


def test_verify_model(tmp_path):
    (tmp_path / 'model.bin').write_bytes(b'abc')
    ok, msg = asr.verify_model('large-v3', str(tmp_path))
    assert not ok and '校验值不对' in msg
    assert asr.verify_model('自己的模型', str(tmp_path))[0]
