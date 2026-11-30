"""读音频的位置要准：剪口、核对建议、试听都按秒数定位。
真书多是 44.1 kHz 的 AAC：扫描解出的窗口和按时间跳读都和真实时间对齐，按包序号读（decode_range）偏差在十几毫秒以内，
比剪口挪到“附近最安静处”的范围小得多。这里守住这一点：以后改读法，偏了就会失败。"""
import os
import subprocess

import numpy as np
import pytest

SR = 16000


@pytest.fixture(scope='module')
def book_like_file(tmp_path_factory):
    import imageio_ffmpeg
    f = tmp_path_factory.mktemp('t') / 'a.m4a'
    x = np.random.default_rng(3).standard_normal(120 * SR).astype(np.float32) * 0.1
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', '-',
                    '-ar', '44100', '-ac', '2', '-c:a', 'aac', '-b:a', '96k', os.fspath(f)], input=x.tobytes(), check=True)
    return os.fspath(f), x


def _offset_ms(z, ref):
    best = max(range(-1600, 1601, 2), key=lambda k: abs(float(np.dot(z[4000 + k:4000 + k + 100000], ref[4000:104000]))))
    return best / 16


def test_both_readers_land_on_the_right_second(book_like_file):
    import av
    from cutaudio.scan import decode_range
    from cutaudio.verify import read_span
    f, x = book_like_file
    with av.open(f) as c:
        spp = c.duration / 1e6 / c.streams.audio[0].frames
    ref = x[60 * SR:70 * SR]
    assert abs(_offset_ms(read_span(f, 60, 70), ref)) <= 3
    assert abs(_offset_ms(decode_range(f, spp, 60, 70), ref)) <= 15
