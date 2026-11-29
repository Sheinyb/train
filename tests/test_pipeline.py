import numpy as np
import pytest

from raw_ki import enhance
from raw_ki.denoise import ClassicDenoiser, estimate_noise
from raw_ki.models import DENOISE_MODEL, ENHANCE_MODEL, model_path
from raw_ki.pipeline import Processor, Settings, resize_max
from raw_ki.raw_io import load_image, save_jpeg


def scene(h=200, w=300, sigma=0.05, seed=0):
    yy, xx = np.mgrid[0:h, 0:w] / h
    clean = np.stack([0.5 + 0.3 * np.sin(xx * 6), 0.4 + 0.2 * np.cos(yy * 5), 0.3 + 0.1 * xx], -1)
    noisy = clean + np.random.default_rng(seed).normal(0, sigma, clean.shape)
    return clean.astype(np.float32), np.clip(noisy, 0, 1).astype(np.float32)


def rmse(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def test_identity_lut_is_identity():
    g = np.linspace(0, 1, enhance.LUT_SIZE, dtype=np.float32)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    lut = np.stack([r, gg, b])  # [c, b, g, r]
    img = np.random.default_rng(1).random((37, 53, 3), dtype=np.float32)
    assert np.abs(enhance.apply_lut(img, lut) - img).max() < 1e-5


def test_lut_channel_layout():
    lut = np.zeros((3, 33, 33, 33), np.float32)
    lut[0] = 0.25  # red output constant
    lut[2, :, :, :] = np.linspace(0, 1, 33)[:, None, None]  # blue output follows blue input
    img = np.full((4, 4, 3), [0.9, 0.1, 0.5], np.float32)
    out = enhance.apply_lut(img, lut)
    assert np.allclose(out[..., 0], 0.25) and np.allclose(out[..., 2], 0.5, atol=1e-5)


def test_noise_estimate():
    clean, noisy = scene(sigma=0.04)
    assert 0.02 < estimate_noise(noisy) < 0.07
    assert estimate_noise(clean) < 0.01


def test_classic_denoiser_reduces_noise():
    clean, noisy = scene()
    out = ClassicDenoiser()(noisy)
    assert out.shape == noisy.shape and rmse(out, clean) < rmse(noisy, clean) * 0.6


@pytest.mark.skipif(model_path(DENOISE_MODEL) is None, reason="KI-Modell nicht exportiert")
def test_ai_denoiser_odd_size():
    clean, noisy = scene(h=150, w=230)
    p = Processor(use_gpu=False)
    out = p.denoise(noisy)
    assert out.shape == noisy.shape
    assert rmse(out, clean) < rmse(noisy, clean) * 0.3


@pytest.mark.skipif(model_path(ENHANCE_MODEL) is None, reason="KI-Modell nicht exportiert")
def test_ai_lut():
    _, noisy = scene()
    lut = Processor().predict_lut(noisy)
    assert lut.shape == (3, 33, 33, 33) and np.isfinite(lut).all()


def test_full_pipeline_and_jpeg(tmp_path):
    img, _ = scene(h=120, w=160)  # smooth image: small JPEG error
    s = Settings(denoise=False, exposure=0.3, local_contrast=0.5, vibrance=0.3)
    out = Processor().process_image(img, s)
    assert out.shape == img.shape and out.min() >= 0 and out.max() <= 1
    p = save_jpeg(out, tmp_path / "x.jpg", 90)
    back = load_image(p)
    assert back.shape == out.shape and rmse(back, out) < 0.03


def test_resize_max():
    img = np.zeros((1000, 1500, 3), np.float32)
    assert resize_max(img, 600).shape == (400, 600, 3)
    assert resize_max(img, 0) is img


def test_settings_roundtrip():
    s = Settings(denoise_strength=0.4, max_size=2048, use_gpu=False)
    assert Settings.from_dict({k: str(v) for k, v in s.to_dict().items() if not isinstance(v, bool)}).max_size == 2048
