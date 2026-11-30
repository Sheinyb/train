"""Scene analysis and one-click recommendations."""
import numpy as np
import pytest

from raw_ki import autoopt, masks
from raw_ki.metadata import PhotoInfo
from raw_ki.settings import Settings


def landscape(h=400, w=600, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    yy = np.linspace(0, 1, int(h * 0.45))[:, None]
    img[:int(h * 0.45)] = np.stack([0.45 + 0.1 * yy, 0.62 + 0.1 * yy, 0.95 + 0 * yy], -1) * np.ones((1, w, 1))
    ground = np.clip(np.array([0.15, 0.32, 0.1]) + rng.normal(0, 0.06, (h - int(h * 0.45), w, 3)), 0, 1)
    img[int(h * 0.45):] = ground
    return img


def test_landscape_recommendations():
    img = landscape()
    sky = masks.sky_mask(img)
    a = autoopt.analyze(img, PhotoInfo(iso=100, exposure=1 / 500, fnumber=8), sky, None, [], has_lens=True)
    names = [n for n, _ in a.scenes]
    assert "Landschaft / Stadtansicht" in names
    keys = {r.key for r in a.recommendations}
    assert {"look", "sky", "lens"} <= keys and "denoise" not in keys   # clean photo: no suggestion
    s = a.apply(Settings())
    assert s.local_contrast > 0 and s.lens_enabled   # landscape: a little clarity


def test_night_and_noise():
    rng = np.random.default_rng(1)
    img = np.clip(0.02 + rng.normal(0, 0.02, (300, 450, 3)), 0, 1).astype(np.float32)
    a = autoopt.analyze(img, PhotoInfo(iso=12800, exposure=1 / 30), None, None, [])
    assert a.main_scene == "Nacht / wenig Licht"
    s = a.apply(Settings())
    assert not s.denoise and s.exposure > 0             # one click never starts the slow denoising
    den = next(r for r in a.recommendations if r.key == "denoise")
    assert not den.enabled and den.changes["denoise_strength"] >= 0.9   # … but suggests it


def test_colour_cast_and_exposure():
    img = np.full((200, 300, 3), [0.35, 0.30, 0.25], np.float32)     # grey things under warm light
    img += np.random.default_rng(2).normal(0, 0.005, img.shape).astype(np.float32)
    a = autoopt.analyze(img, PhotoInfo(iso=800, exposure=1 / 30), None, None, [])
    s = a.apply(Settings())
    assert s.wb_temp < 0                                   # cooler to fix the warm cast
    keys = {r.key for r in a.recommendations}
    assert "wb" in keys
    scene = np.full((200, 300, 3), 0.45, np.float32)                  # neutral grey surroundings ...
    scene[40:160, 60:240] = [0.85, 0.45, 0.1]                         # ... with a big orange object
    keys = {r.key for r in autoopt.analyze(scene, PhotoInfo(iso=800, exposure=1 / 30), None, None,
                                           []).recommendations}
    assert "wb" not in keys                                           # an orange object is no colour cast


def test_portrait_backlight():
    img = np.full((300, 400, 3), 0.85, np.float32)
    img[100:260, 140:260] = 0.08                           # dark person in front of a bright background
    subject = np.zeros((300, 400), np.float32)
    subject[100:260, 140:260] = 1.0
    faces = [(0.38, 0.35, 0.2, 0.2, 0.9)]
    a = autoopt.analyze(img, PhotoInfo(iso=200), None, subject, faces)
    names = [n for n, _ in a.scenes]
    assert "Porträt" in names and "Gegenlicht" in names
    s = a.apply(Settings())
    assert s.subject_exposure > 0 and s.local_contrast <= 0.1


def test_unticking_reverts():
    img = landscape()
    a = autoopt.analyze(img, PhotoInfo(iso=100), masks.sky_mask(img), None, [])
    base = Settings(exposure=0.0, crop=(0.1, 0.1, 0.5, 0.5))
    for r in a.recommendations:
        r.enabled = False
    assert a.apply(base) == base
    assert a.summary()


def test_sky_mask_rejects_walls_and_tables():
    rng = np.random.default_rng(3)
    table = np.clip(np.array([0.75, 0.25, 0.2]) + rng.normal(0, 0.01, (300, 450, 3)), 0, 1).astype(np.float32)
    assert masks.sky_mask(table).mean() < 0.05
    wall = np.full((300, 450, 3), 0.55, np.float32)
    wall[150:] = np.clip(0.6 + rng.normal(0, 0.15, (150, 450, 3)), 0, 1)      # bright clutter below
    assert masks.sky_mask(wall).mean() < 0.1


def test_clean_subject():
    m = np.zeros((200, 300), np.float32)
    m[50:150, 100:200] = 0.95                  # confident compact subject
    m[10, :] = 0.9                             # thin line (false positive)
    out = masks.clean_subject(m)
    assert out[100, 150] > 0.9 and out[10, 20] == 0
    weak = np.zeros((200, 300), np.float32)
    weak[50:150, 100:200] = 0.55
    assert masks.clean_subject(weak) is None


@pytest.mark.skipif(not (__import__("raw_ki.models", fromlist=["model_path"]).model_path("face_yunet.onnx")),
                    reason="Gesichtsmodell fehlt")
def test_face_detector_runs():
    fd = autoopt.FaceDetector(__import__("raw_ki.models", fromlist=["model_path"]).model_path("face_yunet.onnx"))
    assert fd(np.zeros((300, 400, 3), np.float32)) == []


def test_autotone_shapes_like_lightroom():
    """Auto tone (calibrated on Lightroom-Auto, toned down): lift shadows a
    little, keep the black point and the mid-tone contrast – always a valid,
    monotone curve."""
    ramp = np.tile(np.linspace(0, 1, 512, dtype=np.float32)[None, :, None], (60, 1, 3))
    for img in (ramp, ramp * 0.6):
        pts, pin, pout = autoopt.autotone(img)
        assert Settings.from_dict({"curve": pts}).curve is not None
        xs, ys = zip(*pts)
        assert list(xs) == sorted(xs) and list(ys) == sorted(ys)
        assert abs(pout[4] - pin[4]) < 0.5                    # median (L*) unchanged
        assert pout[2] > pin[2]                               # shadows lifted (gently) …
        assert pout[0] <= pin[0] + 1e-6 and pout[1] <= pin[1] + 1e-6   # … but the black point stays
        assert pout[2] - pin[2] < 4                           # gentle: no veil over the shadows


def test_tone_curve_recommendation_uses_render():
    img = np.tile(np.linspace(0.02, 0.9, 400, dtype=np.float32)[None, :, None], (300, 1, 3))
    seen = []

    def render(s):
        seen.append(s.curve)
        return img
    a = autoopt.analyze(img, PhotoInfo(iso=100, exposure=1 / 250, fnumber=8), None, None, [], render=render)
    rec = next(r for r in a.recommendations if r.key == "curve")
    assert seen == [None]                                 # fitted on the look *without* a curve
    assert "Lightroom" in rec.reason
    assert a.apply(Settings()).curve == Settings.from_dict({"curve": rec.changes["curve"]}).curve


def test_exposure_follows_camera_jpeg():
    """The tone curve expects Lightroom's neutral brightness, which the camera
    JPEG matches – so the camera brightness is followed fully."""
    img = np.full((200, 300, 3), 0.25, np.float32)
    img += np.random.default_rng(3).normal(0, 0.01, img.shape).astype(np.float32)
    from raw_ki.color import linear_to_srgb, srgb_to_linear
    cam = linear_to_srgb(np.clip(srgb_to_linear(img) * 2.0, 0, 1))      # camera: one stop brighter
    a = autoopt.analyze(img, PhotoInfo(iso=200, exposure=1 / 100, fnumber=4), None, None, [],
                        camera_preview=(cam * 255).astype(np.uint8))
    assert a.apply(Settings()).exposure == pytest.approx(1.0, abs=0.13)
    # no camera reference and an ordinary photo: the curve handles brightness
    a = autoopt.analyze(img, PhotoInfo(iso=200, exposure=1 / 100, fnumber=4), None, None, [])
    assert a.apply(Settings()).exposure == 0.0


def test_evening_room_is_not_night():
    """α6700 living-room/party photos (EV 3-7) were labelled 'night'."""
    room = np.full((300, 450, 3), 0.35, np.float32)
    room[200:] = 0.2                                                  # floor
    room += np.random.default_rng(4).normal(0, 0.01, room.shape).astype(np.float32)
    info = PhotoInfo(iso=6400, exposure=1 / 60, fnumber=4)            # EV100 ≈ 3.9
    names = [n for n, _ in autoopt.analyze(room, info, None, None, []).scenes]
    assert "Nacht / wenig Licht" not in names
    street = room.copy()
    street[:90] = 0.01                                                # black night sky on top
    names = [n for n, _ in autoopt.analyze(street, info, None, None, []).scenes]
    assert "Nacht / wenig Licht" in names


def test_indoor_wall_is_no_sky():
    img = np.full((300, 450, 3), 0.3, np.float32)
    img[:120] = [0.25, 0.35, 0.55]                                    # blue tiles at the top
    sky = np.zeros(img.shape[:2], np.float32)
    sky[:120] = 1.0
    info = PhotoInfo(iso=800, exposure=1 / 30, fnumber=4)             # EV100 ≈ 5.9: a room
    a = autoopt.analyze(img, info, sky, None, [])
    assert a.features["sky"] == 0.0
    assert "Landschaft / Stadtansicht" not in [n for n, _ in a.scenes]
    window = img.copy()
    window[:120] = 0.98                                               # a bright window stays "sky"
    assert autoopt.analyze(window, info, sky, None, []).features["sky"] > 0.3


def test_dark_object_is_no_backlight():
    """A black motorbike in a sunny street is dark, not backlit (dpreview sample)."""
    img = np.full((300, 450, 3), 0.75, np.float32)
    img[150:260, 150:330] = 0.04
    subject = np.zeros(img.shape[:2], np.float32)
    subject[150:260, 150:330] = 1.0
    info = PhotoInfo(iso=100, exposure=1 / 500, fnumber=5)
    a = autoopt.analyze(img, info, None, subject, [])
    assert "Gegenlicht" not in [n for n, _ in a.scenes]
    assert a.apply(Settings()).subject_exposure == 0


def test_camera_exposure_accepts_small_clipped_lights():
    """A sun or lamps in the frame must not stop the camera-matched exposure."""
    img = np.full((300, 450, 3), 0.18, np.float32)
    img += np.random.default_rng(5).normal(0, 0.01, img.shape).astype(np.float32)
    img[:20, :120] = 1.0                                              # ~2 % clipped sun / lamp
    from raw_ki.color import linear_to_srgb, srgb_to_linear
    cam = linear_to_srgb(np.clip(srgb_to_linear(img) * 4.0, 0, 1))      # camera: two stops brighter
    a = autoopt.analyze(img, PhotoInfo(iso=100, exposure=1 / 125, fnumber=8), None, None, [],
                        camera_preview=(cam * 255).astype(np.uint8))
    assert a.apply(Settings()).exposure >= 1.25
