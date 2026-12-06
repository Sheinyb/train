"""Canon support: CR3 metadata and lens profiles for Canon/Sigma lenses."""
import struct

import pytest

from raw_ki import lens
from raw_ki.metadata import PhotoInfo, read_info


def _tiff(entries):
    """Little-endian TIFF with one IFD; entries: (tag, type, value)."""
    head = b"II*\x00" + struct.pack("<I", 8)
    n = len(entries)
    data_off = 8 + 2 + 12 * n + 4
    ifd, blob = struct.pack("<H", n), b""
    for tag, typ, val in sorted(entries):
        if typ == 2:
            raw = val.encode() + b"\x00"
            cnt = len(raw)
        elif typ == 3:
            raw, cnt = struct.pack("<H", val), 1
        elif typ == 5:
            raw, cnt = struct.pack("<II", *val), 1
        if len(raw) <= 4:
            ifd += struct.pack("<HHI", tag, typ, cnt) + raw.ljust(4, b"\x00")
        else:
            ifd += struct.pack("<HHII", tag, typ, cnt, data_off + len(blob))
            blob += raw + (b"\x00" if len(raw) % 2 else b"")
    return head + ifd + b"\x00\x00\x00\x00" + blob


def _box(name, payload):
    return struct.pack(">I", 8 + len(payload)) + name + payload


def test_cr3_metadata(tmp_path):
    cmt1 = _tiff([(0x010F, 2, "Canon"), (0x0110, 2, "Canon EOS R8"), (0x0112, 3, 6)])
    cmt2 = _tiff([(0x829A, 5, (1, 250)), (0x829D, 5, (40, 10)), (0x8827, 3, 1600), (0x920A, 5, (50, 1)),
                  (0xA434, 2, "RF24-105mm F4-7.1 IS STM")])
    uuid = _box(b"uuid", bytes(16) + _box(b"CMT1", cmt1) + _box(b"CMT2", cmt2))
    data = _box(b"ftyp", b"crx \x00\x00\x00\x01crx isom") + _box(b"moov", uuid) + bytes(1000)
    p = tmp_path / "IMG_0001.CR3"
    p.write_bytes(data)
    info = read_info(p)
    assert (info.make, info.model, info.orientation) == ("Canon", "Canon EOS R8", 6)
    assert info.lens == "RF24-105mm F4-7.1 IS STM"
    assert (info.iso, info.fnumber, info.focal) == (1600, 4.0, 50.0)
    assert info.exposure == pytest.approx(1 / 250)


def test_broken_cr3_does_not_raise(tmp_path):
    p = tmp_path / "kaputt.CR3"
    p.write_bytes(_box(b"ftyp", b"crx ") + b"CMT1\xff\xff\xff\xff" + bytes(100))
    assert read_info(p).model == ""


@pytest.mark.parametrize("model, name, expected", [
    ("Canon EOS R8", "RF24-50mm F4.5-6.3 IS STM", "Canon RF 24-50mm F4.5-6.3 IS STM"),
    ("Canon EOS R8", "RF24-105mm F4-7.1 IS STM", "Canon RF 24-105mm F4-7.1 IS STM"),
    ("Canon EOS R8", "RF50mm F1.8 STM", "Canon RF 50mm F1.8 STM"),
    ("Canon EOS R8", "EF24-70mm f/2.8L II USM", "Canon EF 24-70mm f/2.8L II USM"),      # EF on adapter
    ("Canon EOS R8", "EF50mm f/1.8 II", "Canon EF 50mm f/1.8 MkII"),
    ("Canon EOS R8", "35mm F1.4 DG HSM | Art 012", "Sigma 35mm f/1.4 DG HSM | A"),
    ("Canon EOS R8", "24-70mm F2.8 DG DN | Art 019", "Sigma 24-70mm F2.8 DG DN | Art 019"),  # L/E-mount profile
    ("Canon EOS R7", "RF-S18-150mm F3.5-6.3 IS STM", "Canon RF-S 18-150mm F3.5-6.3 IS STM"),
    ("Canon EOS 90D", "EF-S18-135mm f/3.5-5.6 IS USM", "Canon EF-S 18-135mm f/3.5-5.6 IS USM"),
    ("Canon EOS M50", "EF-M15-45mm f/3.5-6.3 IS STM", "Canon EF-M 15-45mm f/3.5-6.3 IS STM"),
])
def test_canon_and_sigma_lenses(model, name, expected):
    info = PhotoInfo(make="Canon", model=model, lens=name, focal=35, fnumber=4)
    found = lens.find_lensfun(name, lens.camera_mount(info))
    assert found is not None and found.full_name == expected


def test_lens_rules_keep_optics_apart():
    rf = lens.camera_mount(PhotoInfo(make="Canon", model="Canon EOS R8"))
    assert rf == "Canon RF"
    # mirrorless Sigma DN is another lens than the DSLR version of the same focal length
    found = lens.find_lensfun("24-70mm F2.8 DG DN | Art 019", rf)
    assert found is None or "DN" in found.model
    # an RF lens never fits an EF DSLR
    assert lens.find_lensfun("RF50mm F1.8 STM", "Canon EF") is None


def test_canon_crop_factors():
    assert lens.camera_crop(PhotoInfo(make="Canon", model="Canon EOS R8")) == 1.0
    assert lens.camera_crop(PhotoInfo(make="Canon", model="Canon EOS R7")) == pytest.approx(1.6, abs=0.02)
    assert lens.camera_crop(PhotoInfo(make="Canon", model="Canon EOS R10 X")) == 1.6   # unknown -> rule
    assert lens.camera_crop(PhotoInfo(make="Canon", model="Canon EOS R6 Mark III X")) == 1.0


def test_r8_correction_has_all_parts():
    info = PhotoInfo(make="Canon", model="Canon EOS R8", lens="RF24-105mm F4-7.1 IS STM", focal=24, fnumber=4)
    c = lens.find_correction(info)
    assert c is not None and c.has_geometry and c.has_vignetting


def test_sony_keeps_default_profile():
    from raw_ki import autoopt
    for info in (None, PhotoInfo(make="SONY", model="ILCE-6700"), PhotoInfo(make="", model="")):
        assert autoopt.camera_profile(info) is autoopt.DEFAULT_PROFILE
    assert autoopt.DEFAULT_PROFILE == {"name": "Sony/Standard", "ev_min": -1.5, "iso_scale": 1.0,
                                       "camera_ref": "neutral", "look_scale": 1.0}


def test_canon_profile():
    from raw_ki import autoopt
    r8 = autoopt.camera_profile(PhotoInfo(make="Canon", model="Canon EOS R8"))
    r7 = autoopt.camera_profile(PhotoInfo(make="Canon", model="Canon EOS R7"))
    assert r8["iso_scale"] == 0.5 and r7["iso_scale"] == 1.0
    assert r8["camera_ref"] == r7["camera_ref"] == "lens_corrected" and r8["ev_min"] == -2.5


def test_canon_camera_reference_uses_lens_corrected_image():
    """RF lenses: black raw corners must not make the photo too bright."""
    import numpy as np
    from raw_ki import autoopt
    img = np.full((200, 300, 3), 0.3, np.float32)
    corners = img.copy()
    yy, xx = np.mgrid[:200, :300]
    corners[((yy - 100) / 100) ** 2 + ((xx - 150) / 150) ** 2 > 0.3] = 0.02     # strong RF vignetting (raw)
    canon = PhotoInfo(make="Canon", model="Canon EOS R8", iso=100, exposure=1 / 250, fnumber=8)
    cam = (img * 255).astype(np.uint8)                                          # camera JPEG: corrected
    a = autoopt.analyze(corners, canon, None, None, [], camera_preview=cam, lens_corrected=img)
    assert abs(a.features["camera_ev"]) < 0.05
    sony = PhotoInfo(make="SONY", model="ILCE-6700", iso=100, exposure=1 / 250, fnumber=8)
    a = autoopt.analyze(corners, sony, None, None, [], camera_preview=cam, lens_corrected=img)
    assert a.features["camera_ev"] > 0.1                                        # Sony path unchanged


def test_canon_full_frame_iso_hint():
    import numpy as np
    from raw_ki import autoopt
    img = np.full((200, 300, 3), 0.3, np.float32)
    img += np.random.default_rng(7).normal(0, 0.001, img.shape).astype(np.float32)
    keys = lambda info: {r.key: r.changes for r in autoopt.analyze(img, info, None, None, []).recommendations}  # noqa: E731
    r8 = keys(PhotoInfo(make="Canon", model="Canon EOS R8", iso=1000, exposure=1 / 125, fnumber=4))
    a67 = keys(PhotoInfo(make="SONY", model="ILCE-6700", iso=1000, exposure=1 / 125, fnumber=4))
    assert "denoise" not in r8                          # clean full-frame sensor at ISO 1000
    assert a67["denoise"]["denoise"] is True            # Sony rule unchanged (as a suggestion)


@pytest.mark.skipif(not __import__("os").environ.get("RAW_KI_TEST_CR3"), reason="RAW_KI_TEST_CR3 nicht gesetzt")
def test_real_cr3():
    import os
    from raw_ki.pipeline import Processor
    p = os.environ["RAW_KI_TEST_CR3"]
    info = read_info(p)
    assert info.make.lower().startswith("canon") and info.iso > 0 and info.lens
    s, a = Processor(use_gpu=False).auto_settings(p)
    assert a.features.get("camera_ev") is not None
