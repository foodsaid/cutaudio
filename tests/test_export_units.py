from cutaudio.export import split_parts


def test_split_parts_balanced_and_monotonic():
    durs = [600.0] * 100
    p = split_parts(durs, 4)
    assert p == sorted(p) and set(p) == {0, 1, 2, 3}
    assert [p.count(k) for k in range(4)] == [25, 25, 25, 25]


def test_split_parts_single_and_uneven():
    assert split_parts([10, 20, 30], 1) == [0, 0, 0]
    p = split_parts([3600, 60, 60, 60, 3600], 2)
    assert p[0] == 0 and p[-1] == 1 and p == sorted(p)


def test_webp_cover_named_png_is_converted(tmp_path):
    """扩展名是 .png、实际是 WebP 的封面，m4b 装不下，要先转成 JPEG。"""
    import pytest
    from cutaudio.common import run_ff
    from cutaudio.export import _img_codec, find_cover
    book = tmp_path / 'book'
    book.mkdir()
    cover = book / 'cover.png'
    r = run_ff(['-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=red:s=64x64', '-frames:v', '1',
                '-c:v', 'libwebp', '-f', 'webp', str(cover)])
    if r.returncode or not cover.exists():
        pytest.skip('ffmpeg 不能写 WebP')
    assert _img_codec(str(cover)) == 'webp'
    cfg = dict(input=str(book), work=str(tmp_path / 'work'))
    out = find_cover(cfg, [])
    assert out and out.endswith('.jpg') and _img_codec(out) == 'mjpeg'


def test_jpeg_cover_used_as_is(tmp_path):
    from cutaudio.common import run_ff
    from cutaudio.export import find_cover
    book = tmp_path / 'book'
    book.mkdir()
    run_ff(['-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=red:s=64x64', '-frames:v', '1',
            str(book / 'folder.jpg')], check=True)
    cfg = dict(input=str(book), work=str(tmp_path / 'work'))
    assert find_cover(cfg, []) == str(book / 'folder.jpg')
