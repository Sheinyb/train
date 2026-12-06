"""Tests for version 3.4: denoise details, RAW pre-denoise, auto strength,
history/snapshots and the XMP exchange with Lightroom."""
import json

import numpy as np
import pytest

from raw_ki import denoise, rawdenoise
from raw_ki.autoopt import Analysis, Recommendation, scaled_change
from raw_ki.history import History, describe_change
from raw_ki.pipeline import Processor, denoise_finish
from raw_ki.settings import PhotoState, Settings, SidecarStore


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("RAW_KI_DATA", str(tmp_path / "appdata"))


def _noisy(seed=0, shape=(96, 128)):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    clean = np.stack([0.3 + 0.4 * xx / shape[1], 0.5 + 0 * xx, 0.6 - 0.3 * yy / shape[0]], -1).astype(np.float32)
    clean[:, shape[1] // 2:] *= 0.6                    # one hard edge
    noisy = np.clip(clean + rng.normal(0, 0.05, clean.shape), 0, 1).astype(np.float32)
    return clean, noisy


# --------------------------------------------------------------- denoise finishing
def test_combine_separates_luminance_and_colour():
    clean, noisy = _noisy()
    y = denoise.luma
    only_color = denoise.combine(noisy, clean, luma_strength=0.0, color_strength=1.0)
    np.testing.assert_allclose(y(only_color), y(noisy), atol=2e-3)          # brightness noise kept
    chroma = lambda im: im - y(im)[..., None]                                 # noqa: E731
    assert np.abs(chroma(only_color) - chroma(clean)).mean() < 0.01           # colour noise removed
    only_luma = denoise.combine(noisy, clean, luma_strength=1.0, color_strength=0.0)
    assert np.abs(y(only_luma) - y(clean)).mean() < 0.005
    assert denoise.combine(noisy, clean, 0.0, 0.0) is noisy


def test_detail_recovery_only_on_structure():
    clean, noisy = _noisy(1)
    a = denoise.combine(noisy, clean, 1, 1, detail=0.0)
    b = denoise.combine(noisy, clean, 1, 1, detail=1.0)
    diff = np.abs(a - b).mean(-1)
    w = clean.shape[1] // 2
    assert diff[:, w - 3:w + 3].mean() > 3 * diff[:, 5:w - 10].mean()       # edge gets texture back, flat stays


def test_mask_weight_prefers_sky_over_subject():
    sky = np.zeros((10, 10), np.float32)
    sky[:3] = 1
    subject = np.zeros((10, 10), np.float32)
    subject[6:] = 1
    w = denoise.mask_weight(sky, subject, 1.0, 0.5)
    assert w[0, 0] * 0.5 >= 0.99            # sky: full strength
    assert w[8, 5] < 1.0                    # subject: gentler than the slider
    assert w[4, 5] > 1.0                    # other background: stronger than the slider
    assert denoise.mask_weight(sky, subject, 0.0, 0.5) is None


def test_sharpen_and_grain():
    clean, _ = _noisy(2)
    s = denoise.sharpen(clean, 0.8)
    assert np.abs(s - clean).max() > 0.01 and denoise.sharpen(clean, 0.0) is clean
    flat = np.full((64, 64, 3), 0.5, np.float32)
    g1, g2 = denoise.add_grain(flat, 0.5), denoise.add_grain(flat, 0.5)
    np.testing.assert_array_equal(g1, g2)                     # stable between renders
    assert 0.005 < g1.std() < 0.05
    assert denoise.add_grain(flat, 0.5, scale=0.25).std() < g1.std()   # finer in a downscaled preview
    assert denoise.add_grain(flat, 0.0) is flat


def test_preview_approx_is_fast_and_denoises():
    import time

    clean, noisy = _noisy(3, (400, 600))
    t = time.time()
    out = denoise.preview_approx(noisy)
    assert time.time() - t < 5
    assert np.abs(out - clean).mean() < np.abs(noisy - clean).mean()


def test_denoise_finish_with_masks():
    clean, noisy = _noisy(4)
    sky = np.zeros(clean.shape[:2], np.float32)
    sky[:20] = 1
    s = Settings(denoise=True, denoise_strength=0.5, denoise_masked=1.0, denoise_detail=0.0)
    out = denoise_finish(noisy, clean, s, sky, None)
    assert np.abs(out[:20] - clean[:20]).mean() < np.abs(out[40:] - clean[40:]).mean()


def test_process_image_with_new_sliders():
    _, noisy = _noisy(5, (120, 160))
    s = Settings(denoise=False, enhance=False, sharpen=0.5, grain=0.3)
    out = Processor().process_image(noisy, s)
    assert out.shape == noisy.shape and np.isfinite(out).all()


# --------------------------------------------------------------- RAW pre-denoise
def test_raw_cfa_denoise_reduces_poisson_noise():
    rng = np.random.default_rng(0)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w]
    signal = (2000 + 6000 * xx / w).astype(np.float32)
    a, b = 8.0, 100.0
    raw = np.clip(signal + 512 + rng.normal(0, 1, (h, w)) * np.sqrt(a * signal + b), 0, 16383).astype(np.uint16)
    pat = np.array([[0, 1], [3, 2]])
    fit = rawdenoise.fit_noise(raw[0::2, 0::2].astype(np.float32) - 512)
    assert fit is not None and 4 < fit[0] < 14                     # noise model found
    out = rawdenoise.denoise_cfa(raw, [512] * 4, pat, 16383, 1.0)
    err_before = np.abs(raw.astype(np.float32) - 512 - signal).mean()
    err_after = np.abs(out.astype(np.float32) - 512 - signal).mean()
    assert out.dtype == raw.dtype and err_after < 0.6 * err_before


def test_raw_denoise_skips_non_bayer():
    class XTrans:
        raw_pattern = np.zeros((6, 6), int)
        num_colors = 3

    assert rawdenoise.apply(XTrans(), 1.0) is False
    assert rawdenoise.apply(XTrans(), 0.0) is False


def test_raw_denoise_used_automatically_only_without_ai():
    p = Processor()
    assert p.raw_denoise_for(Settings(raw_denoise=0.4)) == 0.4
    if p.is_classic():
        assert p.raw_denoise_for(Settings(denoise=True, denoise_strength=1.0)) > 0
    else:
        assert p.raw_denoise_for(Settings(denoise=True, denoise_strength=1.0)) == 0.0


# --------------------------------------------------------------- auto strength
def test_auto_strength_scales_changes():
    base = Settings(exposure=0.0, vibrance=0.1, curve=None)
    a = Analysis(recommendations=[
        Recommendation("exposure", "Belichtung", "", {"exposure": 1.0}),
        Recommendation("look", "Look", "", {"vibrance": 0.3, "lens_enabled": False}),
        Recommendation("curve", "Kurve", "", {"curve": ((0.0, 0.0), (0.5, 0.7), (1.0, 1.0))}),
    ])
    full = a.apply(base)
    half = a.apply(base, 0.5)
    none = a.apply(base, 0.0)
    assert full.exposure == 1.0 and half.exposure == pytest.approx(0.5) and none.exposure == 0.0
    assert half.vibrance == pytest.approx(0.2)
    assert half.curve[1] == pytest.approx((0.5, 0.6))
    assert none.curve is None and none.to_dict() == base.to_dict()
    assert scaled_change("lens_enabled", True, False, 0.3) is True
    assert scaled_change("lens_enabled", True, False, 0.7) is False


# --------------------------------------------------------------- history / snapshots
def test_history_undo_redo_goto_and_truncate():
    h = History()
    s0 = Settings()
    h.reset(s0)
    s1 = Settings(exposure=0.5)
    s2 = Settings(exposure=0.5, vibrance=0.4)
    assert h.push(s1) and h.push(s2) and not h.push(s2)
    assert [lbl for lbl, _ in h.steps] == ["Geöffnet", "Belichtung: +0.50 EV", "Dynamik: +40"]
    assert h.undo().exposure == 0.5 and h.undo().exposure == 0.0 and h.undo() is None
    assert h.redo().exposure == 0.5
    assert h.goto(0).exposure == 0.0
    h.push(Settings(saturation=-1.0), "Schwarzweiß")
    assert len(h.steps) == 2 and not h.can_redo()            # later steps discarded
    h2 = History.from_list(json.loads(json.dumps(h.to_list())))
    assert h2.steps == h.steps and h2.pos == h.pos


def test_describe_change_texts():
    a = Settings()
    assert describe_change(a, Settings(crop=(0, 0, 0.5, 0.5))) == "Zuschneiden: geändert"
    assert describe_change(a, Settings(denoise=True)) == "KI-Entrauschen: ein"
    many = Settings(exposure=1, vibrance=0.5, saturation=0.2, sharpen=0.3)
    assert "weitere" in describe_change(a, many)


def test_history_and_snapshots_in_sidecar(tmp_path):
    photo = tmp_path / "a.ARW"
    photo.write_bytes(b"x")
    h = History()
    h.reset(Settings())
    h.push(Settings(exposure=1.0))
    st = PhotoState(Settings(exposure=1.0), history=h.to_list(),
                    snapshots=[["Vorher", Settings().to_dict()]])
    store = SidecarStore()
    store.save(photo, st)
    back = store.load(photo)
    assert History.from_list(back.history).steps == h.steps
    assert back.snapshots[0][0] == "Vorher"


# --------------------------------------------------------------- XMP
LR_XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/"
   xmp:Rating="4" crs:Exposure2012="+0.85" crs:Contrast2012="+20" crs:Highlights2012="-60"
   crs:Shadows2012="+45" crs:Clarity2012="+15" crs:Vibrance="+25" crs:Saturation="-5"
   crs:LuminanceSmoothing="30" crs:ColorNoiseReduction="25" crs:Sharpness="70" crs:GrainAmount="20"
   crs:HasCrop="True" crs:CropLeft="0.05" crs:CropTop="0.02" crs:CropRight="0.95" crs:CropBottom="0.9"
   crs:CropAngle="-1.2" crs:LensProfileEnable="1" crs:Temperature="5600">
   <crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 0</rdf:li><rdf:li>128, 140</rdf:li><rdf:li>255, 255</rdf:li>
   </rdf:Seq></crs:ToneCurvePV2012>
   <dc:creator><rdf:Seq><rdf:li>Fotograf</rdf:li></rdf:Seq></dc:creator>
  </rdf:Description></rdf:RDF></x:xmpmeta>"""


def test_xmp_roundtrip_is_exact(tmp_path):
    from raw_ki.xmp import read_xmp, write_xmp, xmp_path

    photo = tmp_path / "DSC0001.ARW"
    photo.write_bytes(b"x")
    s = Settings(exposure=0.5, vibrance=0.3, curve=((0, 0), (0.5, 0.6), (1, 1)), crop=(0.1, 0.1, 0.8, 0.7),
                 angle=1.5, denoise=True, denoise_strength=0.7, grain=0.2, sky_exposure=-0.5)
    p = write_xmp(photo, s, 3)
    assert p == xmp_path(photo) == tmp_path / "DSC0001.xmp"
    text = p.read_text("utf-8")
    assert 'crs:Exposure2012="+0.50"' in text and 'crs:Vibrance="+30"' in text and "<rdf:li>128, 153</rdf:li>" in text
    back, rating, source = read_xmp(photo)
    assert source == "rawki" and rating == 3 and back.to_dict() == s.to_dict()


def test_xmp_import_from_lightroom_and_merge(tmp_path):
    from raw_ki.xmp import read_xmp, write_xmp

    photo = tmp_path / "DSC0002.ARW"
    photo.write_bytes(b"x")
    (tmp_path / "DSC0002.xmp").write_text(LR_XMP, "utf-8")
    s, rating, source = read_xmp(photo)
    assert source == "lightroom" and rating == 4
    assert s.exposure == pytest.approx(0.85) and s.vibrance == pytest.approx(0.25)
    assert s.local_contrast == pytest.approx(0.15) and s.saturation == pytest.approx(-0.05)
    assert s.denoise and s.denoise_strength == pytest.approx(0.6) and s.sharpen == pytest.approx(0.5)
    assert s.grain == pytest.approx(0.2) and s.angle == pytest.approx(-1.2)
    assert s.crop == pytest.approx((0.05, 0.02, 0.9, 0.88))
    import numpy as np
    xs, ys = zip(*s.curve)
    assert np.interp(0.15, xs, ys) > 0.15                # shadows up
    assert np.interp(0.85, xs, ys) < 0.85 + 0.02         # highlights held back (point curve lifts a bit)
    assert not s.enhance                                 # Lightroom look: no AI look on top
    # writing back keeps Lightroom's other metadata and a backup of the original
    write_xmp(photo, s, rating)
    text = (tmp_path / "DSC0002.xmp").read_text("utf-8")
    assert "Fotograf" in text and 'crs:Temperature="5600"' in text
    assert (tmp_path / "DSC0002.xmp.bak").read_text("utf-8") == LR_XMP
    assert read_xmp(photo)[2] == "rawki"


def test_xmp_lightroom_ai_denoise_and_nested_values(tmp_path):
    """Real Lightroom 15.x XMP: Denoise is a nested filter, profiles carry
    their own values that must not overwrite the photo's sliders."""
    from raw_ki.xmp import read_xmp

    xmp = """<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    crs:Exposure2012="+0.46" crs:Highlights2012="-74" crs:Shadows2012="+57" crs:LuminanceSmoothing="0">
   <crs:Look><rdf:Description crs:Name="Adobe Color"><crs:Parameters>
     <rdf:Description crs:Exposure2012="+2.00" crs:Highlights2012="+100"/></crs:Parameters></rdf:Description></crs:Look>
   <crs:FilterList rdf:parseType="Resource"><crs:Filters><rdf:Seq><rdf:li>
     <rdf:Description crs:Name="Enhance" crs:Title="$$$/CRaw/Filter/Title/Denoise=Denoise" crs:FilterID="1"/>
   </rdf:li></rdf:Seq></crs:Filters></crs:FilterList>
  </rdf:Description></rdf:RDF></x:xmpmeta>"""
    (tmp_path / "a.xmp").write_text(xmp, "utf-8")
    s, _, src = read_xmp(tmp_path / "a.ARW")
    assert src == "lightroom" and s.exposure == pytest.approx(0.46)
    assert s.denoise and s.denoise_strength == 1.0


def test_lightroom_tone_model_directions():
    import numpy as np

    from raw_ki.xmp import lightroom_tone_offset

    x = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    assert lightroom_tone_offset({"crs:Shadows2012": "+60"}, x)[1] > 0.04
    assert lightroom_tone_offset({"crs:Highlights2012": "-60"}, x)[4] < -0.05
    assert lightroom_tone_offset({"crs:Blacks2012": "-30"}, x)[0] < 0
    assert lightroom_tone_offset({"crs:Whites2012": "+30"}, x)[3] > 0
    c = lightroom_tone_offset({"crs:Contrast2012": "+50"}, x)
    assert c[1] < 0 < c[3] and abs(c[2]) < 1e-9


def test_cli_slider_options_and_xmp(tmp_path):
    from PIL import Image

    from raw_ki import cli

    src = tmp_path / "foto.png"
    Image.fromarray((np.random.default_rng(0).random((60, 80, 3)) * 255).astype(np.uint8)).save(src)
    rc = cli.main([str(src), "-o", str(tmp_path / "out"), "--schaerfen", "40", "--korn", "20", "--xmp"])
    assert rc == 0
    from raw_ki.xmp import read_xmp

    s = read_xmp(src)[0]
    assert s.sharpen == pytest.approx(0.4) and s.grain == pytest.approx(0.2)


# --------------------------------------------------------------- sky detection
def _scene(top_color):
    img = np.zeros((300, 450, 3), np.float32)
    img[:120] = top_color
    rng = np.random.default_rng(0)
    img[120:] = np.clip([0.2, 0.4, 0.15] + rng.normal(0, 0.08, (180, 450, 3)), 0, 1)
    return img


def test_sky_needs_daylight():
    from raw_ki import masks
    from raw_ki.metadata import PhotoInfo

    img = _scene([0.35, 0.55, 0.9])
    assert masks.sky_mask(img, ev=13.0)[:100].mean() > 0.9
    assert masks.sky_mask(img, ev=5.0).max() == 0.0                    # indoors: a wall, not the sky
    white = _scene([0.85, 0.85, 0.83])
    assert masks.sky_mask(white, ev=12.0)[:100].mean() > 0.5           # overcast outdoors
    assert masks.sky_mask(white, ev=8.5).max() == 0.0                  # dim room: only blue can be a window
    ev = masks.scene_ev(PhotoInfo(iso=100, exposure=1 / 125, fnumber=8))
    assert ev == pytest.approx(12.97, abs=0.01) and masks.scene_ev(PhotoInfo()) is None


def test_dull_blue_grey_door_is_no_sky():
    from raw_ki import masks

    img = np.full((300, 450, 3), 0.25, np.float32)
    img[20:300, 60:390] = [0.24, 0.3, 0.36]          # painted blue-grey door, not touching the top
    img[:20] = 0.15
    assert masks.sky_mask(img, ev=12.0).mean() < 0.02


def test_sunset_clouds_belong_to_the_sky():
    from raw_ki import masks

    img = _scene([0.3, 0.45, 0.8])
    img[120:] *= 0.25                                # dark landscape silhouette
    img[50:90, 40:200] = [1.0, 0.6, 0.25]            # lit orange cloud inside the sky
    m = masks.sky_mask(img, ev=11.0)
    assert m[60:80, 60:180].mean() > 0.8


# --------------------------------------------------------------- 3.5: calibrated on the user's Lightroom edits
def test_detail_fades_out_with_strong_noise():
    assert denoise.detail_weight(0.002) == 1.0
    assert denoise.detail_weight(0.008) == pytest.approx(0.5)
    assert denoise.detail_weight(0.02) == pytest.approx(0.15)


def test_denoise_suggestion_is_strong_when_needed():
    from raw_ki import autoopt

    need, strength, _ = autoopt.denoise_advice({"noise": 0.004, "iso": 1600})
    assert need and strength >= 0.85
    need, strength, _ = autoopt.denoise_advice({"noise": 0.006, "iso": 6400})
    assert need and strength == 1.0
    need, _, _ = autoopt.denoise_advice({"noise": 0.0012, "iso": 100})
    assert not need


def test_canon_look_is_scaled():
    from raw_ki import autoopt
    from raw_ki.metadata import PhotoInfo

    assert autoopt.camera_profile(PhotoInfo(make="Canon", model="Canon EOS R8"))["look_scale"] > 1
    assert autoopt.DEFAULT_PROFILE["look_scale"] == 1.0
