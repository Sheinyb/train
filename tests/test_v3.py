"""Tests for formats, curve, masks, straightening, HDR, panorama, series."""
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from raw_ki import autostraighten, color, export_formats, masks, merge, series
from raw_ki.geometry import Geometry
from raw_ki.pipeline import Processor
from raw_ki.raw_io import load_image
from raw_ki.settings import Settings


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("RAW_KI_DATA", str(tmp_path / "appdata"))


def gradient(h=120, w=180):
    yy, xx = np.mgrid[0:h, 0:w]
    return np.stack([xx / w, yy / h, (xx + yy) / (w + h)], -1).astype(np.float32)


@pytest.mark.parametrize("key", list(export_formats.FORMATS))
def test_every_format_roundtrip(tmp_path, key):
    fmt = export_formats.FORMATS[key]
    if not fmt.available():
        pytest.skip(f"{fmt.label} nicht verfügbar")
    img = gradient()
    p = export_formats.write(key, img, tmp_path / f"x.{fmt.ext}", 90)
    assert p.exists() and p.stat().st_size > 0
    back = load_image(p)
    assert back.shape == img.shape
    assert np.abs(back - img).mean() < 0.03, key
    assert fmt.info and len(fmt.info) > 40


def test_quality_hint():
    assert "verlustfrei" in export_formats.quality_hint(100)
    assert export_formats.quality_hint(50) != export_formats.quality_hint(95)


def test_watermark_changes_only_corner():
    img = np.full((200, 300, 3), 0.2, np.float32)
    out = export_formats.watermark(img, "© Test", "unten rechts", 8, 1.0)
    diff = np.abs(out - img).max(axis=2)
    assert diff[150:, 150:].max() > 0.3 and diff[:100, :150].max() == 0
    assert export_formats.watermark(img, "   ") is img


def test_curve_monotone_and_identity():
    assert color.curve_table(None) is None
    t = color.curve_table([(0, 0), (0.25, 0.15), (0.75, 0.85), (1, 1)])
    assert np.all(np.diff(t) >= -1e-6) and t[0] == pytest.approx(0) and t[-1] == pytest.approx(1)
    img = gradient()
    assert np.abs(color.apply_curve(img, [(0, 0), (1, 1)]) - img).max() < 1e-3
    inv = color.apply_curve(img, [(0, 1), (1, 0)])
    assert np.abs(inv - (1 - img)).max() < 1e-3


def test_auto_straighten():
    img = np.full((600, 900, 3), 0.6, np.float32)
    img[330:] = 0.2
    m = cv2.getRotationMatrix2D((450, 300), 3.0, 1.0)
    tilted = cv2.warpAffine(img, m, (900, 600), borderMode=cv2.BORDER_REFLECT)
    a = autostraighten.detect_angle(tilted)
    assert a == pytest.approx(3.0, abs=0.2)
    assert abs(autostraighten.detect_angle(Geometry(900, 600, angle=a).apply(tilted)) or 0) < 0.2
    assert autostraighten.detect_angle(np.random.default_rng(0).random((300, 400, 3)).astype(np.float32)) is None


def test_sky_mask_on_synthetic_landscape():
    img = np.zeros((300, 450, 3), np.float32)
    img[:120] = [0.35, 0.55, 0.9]                       # blue sky
    rng = np.random.default_rng(0)
    img[120:] = np.clip([0.2, 0.4, 0.15] + rng.normal(0, 0.08, (180, 450, 3)), 0, 1)  # textured meadow
    m = masks.sky_mask(img)
    assert m[:100].mean() > 0.9 and m[140:].mean() < 0.05


def test_masked_adjustments():
    img = np.full((50, 60, 3), 0.4, np.float32)
    sky = np.zeros((50, 60), np.float32)
    sky[:20] = 1
    out = masks.apply_masked(img, Settings(sky_exposure=-1.0), sky, None)
    assert out[:20].mean() < 0.35 and np.allclose(out[30:], img[30:], atol=1e-4)
    assert not masks.uses_masks(Settings()) and masks.uses_masks(Settings(subject_clarity=0.3))


def test_pipeline_with_masks_and_curve():
    img = np.zeros((120, 180, 3), np.float32)
    img[:50] = [0.35, 0.55, 0.9]
    img[50:] = [0.25, 0.4, 0.2]
    s = Settings(denoise=False, enhance=False, sky_exposure=-1.0, curve=((0, 0), (0.5, 0.6), (1, 1)))
    out = Processor().process_image(img, s)
    ref = Processor().process_image(img, Settings(denoise=False, enhance=False,
                                                  curve=((0, 0), (0.5, 0.6), (1, 1))))
    assert out[:40].mean() < ref[:40].mean() - 0.05
    assert abs(out[80:].mean() - ref[80:].mean()) < 0.02


def _textured(h=300, w=400, seed=0):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 2)
    yy, xx = np.mgrid[0:h, 0:w]
    return np.clip(base * 0.5 + (0.3 + 0.2 * np.sin(xx / 9) * np.cos(yy / 13))[..., None], 0, 1).astype(np.float32)


def _save(img, path):
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(path)
    return path


def test_hdr_merge(tmp_path):
    from raw_ki.color import linear_to_srgb, srgb_to_linear

    scene = srgb_to_linear(_textured()) * 3.0                      # high dynamic range
    paths = []
    for i, ev in enumerate((-2, 0, 2)):
        shot = linear_to_srgb(np.clip(scene * 2.0 ** ev * 0.3, 0, 1))
        shot = merge._shift(shot, (i * 3, -i * 2))                 # hand-held shift
        paths.append(_save(shot, tmp_path / f"b{i}.png"))
    out = merge.hdr_merge(Processor(), [(p, Settings(lens_enabled=False)) for p in paths], out_dir=tmp_path)
    res = load_image(out)
    assert out.suffix == ".tif" and res.shape == (300, 400, 3)
    assert 0.2 < res.mean() < 0.8 and (res > 0.99).mean() < 0.05


def test_panorama(tmp_path):
    big = _textured(320, 900, seed=3)
    paths = [_save(big[:, x:x + 420], tmp_path / f"p{i}.png") for i, x in enumerate((0, 240, 480))]
    try:
        out = merge.panorama(Processor(), [(p, Settings(lens_enabled=False)) for p in paths], out_dir=tmp_path)
    except merge.MergeError as e:  # stitcher may reject purely synthetic textures
        pytest.skip(str(e))
    res = load_image(out)
    assert res.shape[1] > 600 and res.min() >= 0


def test_crop_black_borders():
    img = np.zeros((100, 200, 3), np.uint8)
    img[10:90, 5:195] = 120
    img[0:15, 50:60] = 120
    out = merge.crop_black_borders(img)
    assert out.min() > 0 and out.shape[0] >= 75 and out.shape[1] >= 180


def test_series_grouping():
    t0 = datetime(2024, 5, 1, 12, 0, 0)
    a = [series.PhotoAnalysis(Path(f"{i}.ARW"), t0 + timedelta(seconds=s), 0b1010, sh)
         for i, (s, sh) in enumerate([(0, 5), (0.5, 9), (1, 7), (60, 3), (61, 4)])]
    a.append(series.PhotoAnalysis(Path("x.ARW"), t0 + timedelta(seconds=120), 0, 1))
    groups = series.group(a)
    assert [len(g) for g in groups] == [3, 2, 1]
    img = _textured()
    blurred = cv2.GaussianBlur(img, (0, 0), 3)
    assert series.sharpness((img * 255).astype(np.uint8)) > series.sharpness((blurred * 255).astype(np.uint8))
    assert series.hamming(series.dhash((img * 255).astype(np.uint8)),
                          series.dhash((blurred * 255).astype(np.uint8))) <= 10


def test_find_series_on_files(tmp_path):
    img = _textured()
    paths = [_save(img, tmp_path / "a.png"), _save(cv2.GaussianBlur(img, (0, 0), 2.5), tmp_path / "b.png"),
             _save(1 - img, tmp_path / "c.png")]
    res = series.find_series(paths)
    assert res[paths[0]].best and not res[paths[1]].best and paths[2] not in res


ARW = __import__("os").environ.get("RAW_KI_TEST_ARW", "")


@pytest.mark.skipif(not Path(ARW).is_file(), reason="RAW_KI_TEST_ARW nicht gesetzt")
def test_panorama_real_photo(tmp_path):
    from raw_ki.pipeline import resize_max

    img = resize_max(load_image(ARW, half_size=True), 1500)
    w = img.shape[1]
    paths = [_save(img[:, x:x + int(w * 0.42)], tmp_path / f"p{i}.png")
             for i, x in enumerate((0, int(w * 0.29), int(w * 0.58)))]
    notes = []
    out = merge.panorama(Processor(), [(p, Settings(lens_enabled=False)) for p in paths], out_dir=tmp_path,
                         notes=notes)
    res = load_image(out)
    assert not notes and res.shape[1] > 0.9 * w
