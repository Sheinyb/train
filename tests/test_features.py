"""Tests for settings, metadata, lens correction, geometry, import and CLI."""
import json
import os
import struct
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from raw_ki import color, geometry, importer, lens, metadata
from raw_ki.pipeline import Processor, output_name, resize_for_output, tone_stage
from raw_ki.settings import (BUILTIN_PRESETS, ExportOptions, PhotoState, PresetStore, Settings, SidecarStore,
                             preset_settings)

ARW_SAMPLE = os.environ.get("RAW_KI_TEST_ARW", "")


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("RAW_KI_DATA", str(tmp_path / "appdata"))


# --------------------------------------------------------------- settings
def test_settings_tolerant_loading():
    s = Settings.from_dict({"exposure": "9", "vibrance": "abc", "denoise": "false", "rotate90": 7,
                            "crop": [0.1, 0.2, 5, 0.5], "unknown": 1, "angle": float("nan")})
    assert s.exposure == 3.0                      # clamped
    assert s.vibrance == Settings().vibrance      # bad value ignored
    assert s.denoise is False
    assert s.rotate90 == 3
    assert s.crop == (0.1, 0.2, 0.9, 0.5)
    assert s.angle == 0.0
    assert Settings.from_dict(None) == Settings()
    assert Settings.from_dict({"crop": [0, 0, 0.001, 0.5]}).crop is None


def test_settings_merge_groups():
    a = Settings(exposure=1.0, wb_temp=20, crop=(0, 0, 0.5, 0.5))
    b = Settings().merged(a, ["look", "wb"])
    assert b.exposure == 1.0 and b.wb_temp == 20 and b.crop is None


def test_presets(tmp_path):
    st = PresetStore(tmp_path / "p.json")
    assert "Schwarzweiß" in st.names()
    s = preset_settings(BUILTIN_PRESETS["Schwarzweiß"], Settings(crop=(0, 0, 0.5, 0.5), rotate90=1))
    assert s.saturation == -1.0 and s.crop == (0, 0, 0.5, 0.5) and s.rotate90 == 1
    st.save("Mein Look", Settings(exposure=0.5))
    assert PresetStore(tmp_path / "p.json").get("Mein Look")["exposure"] == 0.5
    (tmp_path / "broken.json").write_text("{kaputt")
    assert "Natürlich" in PresetStore(tmp_path / "broken.json").names()


def test_sidecar_roundtrip_and_fallback(tmp_path):
    photo = tmp_path / "DSC1.ARW"
    photo.write_bytes(b"x")
    store = SidecarStore(tmp_path / "fallback")
    st = PhotoState(Settings(exposure=0.7), rating=4)
    assert store.save(photo, st)
    assert (tmp_path / "DSC1.ARW.rawki.json").exists()
    back = store.load(photo)
    assert back.rating == 4 and back.settings.exposure == pytest.approx(0.7)
    # corrupted sidecar -> defaults
    (tmp_path / "DSC1.ARW.rawki.json").write_text("{nope")
    assert store.load(photo).rating == 0


def test_export_options_validation():
    o = ExportOptions.from_dict({"jpeg_quality": "500", "format": "GIF", "max_size": "-3", "web_copy": "true"})
    assert o.quality == 100 and o.formats == ["JPG"] and o.max_size == 0 and o.web_copy is True
    o = ExportOptions.from_dict({"format": "JPG+TIFF", "formats": None})
    assert o.formats == ["JPG"]   # explicit (broken) formats win, then fallback
    assert ExportOptions.from_dict({"format": "JPG+TIFF"}).formats == ["JPG", "TIFF16"]
    assert ExportOptions.from_dict({"formats": "HEIC,XYZ,JPG"}).formats == ["HEIC", "JPG"]


# --------------------------------------------------------------- metadata
def _tiff_with_sony_tags(path: Path):
    """Little TIFF: IFD0 (Make, Model, ExifIFD, SubIFDs) + Exif + SubIFD."""
    entries0, entries_exif, entries_sub = [], [], []
    data = bytearray()
    base = 8

    def add_data(b: bytes):
        off = base + 1000 + len(data)
        data.extend(b + (b"\0" if len(b) % 2 else b""))
        return off

    def ascii_entry(tag, s):
        b = s.encode() + b"\0"
        return (tag, 2, len(b), add_data(b) if len(b) > 4 else int.from_bytes(b.ljust(4, b"\0"), "little"))

    def short_array(tag, vals):
        b = struct.pack("<" + "h" * len(vals), *vals)
        return (tag, 8, len(vals), add_data(b) if len(b) > 4 else int.from_bytes(b.ljust(4, b"\0"), "little"))

    nc = 11
    dist = [0, -29, -109, -245, -424, -640, -881, -1135, -1390, -1631, -1829]
    entries_sub += [short_array(0x7037, [nc] + dist), short_array(0x7035, [2 * nc] + [500] * nc + [-100] * nc),
                    short_array(0x7032, [nc] + [i * 300 for i in range(nc)])]
    entries_exif += [ascii_entry(0xA434, "E 16-55mm F2.8 G"), ascii_entry(0x9003, "2024:05:17 10:11:12"),
                     (0x8827, 3, 1, 3200)]
    r = struct.pack("<II", 16, 1)
    entries_exif.append((0x920A, 5, 1, add_data(r)))
    entries0 += [ascii_entry(0x010F, "SONY"), ascii_entry(0x0110, "ILCE-6700")]

    def ifd_bytes(entries, off):
        b = struct.pack("<H", len(entries))
        for tag, typ, cnt, val in sorted(entries):
            b += struct.pack("<HHII", tag, typ, cnt, val)
        return b + struct.pack("<I", 0)

    off0, off_exif, off_sub = 8, 300, 600
    entries0 += [(0x8769, 4, 1, off_exif), (0x014A, 4, 1, off_sub)]
    buf = bytearray(b"II*\0" + struct.pack("<I", off0))
    buf += b"\0" * (1000 + base - len(buf))
    for off, ents in ((off0, entries0), (off_exif, entries_exif), (off_sub, entries_sub)):
        b = ifd_bytes(ents, off)
        buf[off:off + len(b)] = b
    buf += data
    path.write_bytes(bytes(buf))


def test_metadata_reader(tmp_path):
    p = tmp_path / "x.ARW"
    _tiff_with_sony_tags(p)
    info = metadata.read_info(p)
    assert info.model == "ILCE-6700" and info.lens == "E 16-55mm F2.8 G" and info.iso == 3200
    assert info.focal == 16 and info.date == datetime(2024, 5, 17, 10, 11, 12)
    c = info.sony_correction
    assert c is not None and len(c.distortion) == 11 and c.ca_r[0] == 500 and c.ca_b[0] == -100


def test_metadata_never_crashes(tmp_path):
    for content in (b"", b"II*\0\xff\xff\xff\xff", os.urandom(5000), b"MM\0*" + os.urandom(200)):
        p = tmp_path / "bad.ARW"
        p.write_bytes(content)
        info = metadata.read_info(p)
        assert info.sony_correction is None
    assert metadata.read_info(tmp_path / "missing.ARW").model == ""


# --------------------------------------------------------------- lens
def _sony():
    c = metadata.SonyCorrection(distortion=[0, -29, -109, -245, -424, -640, -881, -1135, -1390, -1631, -1829],
                                ca_r=[1152] * 11, ca_b=[0] * 11, vignetting=[0, 32, 64, 160, 288, 480, 736, 960,
                                                                              1600, 2912, 5152])
    return lens.SonyEmbeddedCorrection(c, "E 16-55mm F2.8 G")


def test_sony_correction_shape():
    s = _sony()
    s.setup(6000, 4000)
    r = np.linspace(0, s.half_diag, 5)
    fr, fg, fb = s.geometry(r, 1.0, True)
    assert fg[0] == pytest.approx(1.0, abs=1e-3) and fg[-1] < 0.92        # barrel correction
    assert np.all(fr > fg)                                                   # red CA scaling
    v = s.vignetting(r, 1.0)
    assert v[0] == pytest.approx(1.0, abs=1e-3) and v[-1] > 1.2
    assert np.allclose(s.geometry(r, 0.0, False)[1], 1.0)                    # strength 0 = off


@pytest.mark.parametrize("name,expected", [
    ("E 16-55mm F2.8 G", "E 16-55mm f/2.8 G"),
    ("FE 24-70mm F2.8 GM II", "FE 24-70mm f/2.8 GM II"),
    ("18-50mm F2.8 DC DN | Contemporary 021", "Sigma 18-50mm F2.8 DC DN | Contemporary 021"),
    ("E PZ 16-50mm F3.5-5.6 OSS", "E PZ 16-50mm f/3.5-5.6 OSS I/II"),
    ("FE 85mm F1.8", "FE 85mm f/1.8"),
])
def test_lensfun_matching(name, expected):
    found = lens.find_lensfun(name)
    assert found is not None and found.model == expected


def test_lensfun_no_false_match():
    assert lens.find_lensfun("E 10-20mm F4 PZ G") is None
    assert lens.find_lensfun("") is None
    assert lens.find_lensfun("Manual Lens") is None


def test_find_correction_prefers_embedded():
    info = metadata.PhotoInfo(model="ILCE-6700", lens="E 16-55mm F2.8 G", focal=16, focal35=24, fnumber=4)
    corr = lens.find_correction(info)
    assert isinstance(corr, lens.LensfunCorrection) and corr.has_geometry
    info.sony_correction = _sony().c
    assert isinstance(lens.find_correction(info), lens.SonyEmbeddedCorrection)


# --------------------------------------------------------------- geometry
def test_geometry_identity_and_crop():
    img = np.random.default_rng(0).random((60, 90, 3), dtype=np.float32)
    g = geometry.Geometry(90, 60)
    assert g.is_identity and g.apply(img) is img
    g = geometry.Geometry(90, 60, crop=(0.5, 0.5, 0.5, 0.5))
    out = g.apply(img)
    assert out.shape == (30, 45, 3)
    assert np.abs(out[2:-2, 2:-2] - img[32:-2, 47:-2]).max() < 1e-4


def test_geometry_rotation_has_no_borders():
    img = np.full((100, 150, 3), 0.5, np.float32)
    g = geometry.Geometry(150, 100, angle=7.0)
    assert g.zoom < 1
    out = g.apply(img)
    assert out.min() > 0.49  # no black corners


def test_geometry_lens_autoscale_and_window():
    s = _sony()
    img = np.random.default_rng(1).random((200, 300, 3), dtype=np.float32)
    g = geometry.Geometry(300, 200, s, ca=True)
    full = g.apply(img)
    assert full.shape == (200, 300, 3)
    win = g.apply(img, (100, 50, 64, 40))
    assert np.abs(win - full[50:90, 100:164]).max() < 1e-4
    bx, by, bw, bh = g.source_bbox(100, 50, 64, 40)
    part = np.ascontiguousarray(img[by:by + bh, bx:bx + bw])
    win2 = g.apply(part, (100, 50, 64, 40), src_origin=(bx, by))
    assert np.abs(win2 - win).max() < 1e-4


def test_aspect_crop():
    x, y, w, h = geometry.aspect_crop("1:1", 300, 200)
    assert w * 300 == pytest.approx(h * 200) and h == 1.0
    assert geometry.aspect_crop("Frei", 300, 200) == (0.0, 0.0, 1.0, 1.0)


# --------------------------------------------------------------- colour
def test_white_balance_pipette_roundtrip():
    rgb = np.array([0.4, 0.3, 0.2])
    t, ti = color.wb_from_neutral(rgb, 0, 0)
    g = color.wb_gains(t, ti) * rgb
    assert g[0] / g[1] == pytest.approx(1, abs=0.02) and g[2] / g[1] == pytest.approx(1, abs=0.02)


def test_saturation_bw():
    img = np.random.default_rng(0).random((10, 10, 3), dtype=np.float32)
    bw = color.saturation(img, -1)
    assert np.allclose(bw[..., 0], bw[..., 1], atol=1e-5) and np.allclose(bw[..., 1], bw[..., 2], atol=1e-5)


def test_tone_stage_exposure_and_vignetting():
    img = np.full((40, 60, 3), 0.4, np.float32)
    out = tone_stage(img, Settings(exposure=1.0), None, (60, 40))
    assert out.mean() > img.mean()
    s = _sony()
    out = tone_stage(img, Settings(), s, (60, 40))
    assert out[0, 0, 0] > out[20, 30, 0]  # corners brightened


# --------------------------------------------------------------- pipeline helpers
def test_output_name_and_resize(tmp_path):
    info = metadata.PhotoInfo(model="ILCE-6700", iso=800, date=datetime(2024, 1, 2, 3, 4, 5))
    src = tmp_path / "DSC0001.ARW"
    assert output_name("{date}_{name}_{iso}_{n}", src, info, 7) == "2024-01-02_DSC0001_800_007"
    assert output_name("{nope}/{name}", src, info, 1) == "{nope}_DSC0001"
    img = np.zeros((400, 600, 3), np.float32)
    s = Settings(crop=(0, 0, 0.5, 0.5))
    assert max(resize_for_output(img, s, 150).shape[:2]) == 300  # crop will be 150 px


def test_processor_full_chain_without_ai(tmp_path):
    img = np.random.default_rng(3).random((120, 180, 3), dtype=np.float32) * 0.5 + 0.25
    s = Settings(denoise=False, enhance=False, rotate90=1, angle=3, crop=(0.1, 0.1, 0.8, 0.8),
                 wb_temp=20, saturation=-1)
    out = Processor().process_image(img, s)
    assert out.shape[0] > out.shape[1]  # rotated to portrait
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1


# --------------------------------------------------------------- import
def test_card_import(tmp_path):
    card = tmp_path / "card"
    (card / "DCIM" / "100MSDCF").mkdir(parents=True)
    for i in range(3):
        (card / "DCIM" / "100MSDCF" / f"DSC0000{i}.ARW").write_bytes(b"raw" * (i + 1))
    (card / "DCIM" / "100MSDCF" / "DSC00000.JPG").write_bytes(b"jpg")
    hist = importer.ImportHistory(tmp_path / "h.json")
    files = importer.scan_card(card)
    assert len(files) == 3
    dest = tmp_path / "Bilder"
    copied, errors = importer.import_files(files, dest, hist, pattern="")
    assert len(copied) == 3 and not errors and all(p.exists() for p in copied)
    assert importer.new_files(importer.scan_card(card), importer.ImportHistory(tmp_path / "h.json")) == []
    assert len(importer.scan_card(card, include_jpeg=True)) == 4


# --------------------------------------------------------------- CLI
def test_cli_exports_with_sidecar(tmp_path):
    from PIL import Image

    from raw_ki import cli

    src = tmp_path / "foto.png"
    Image.fromarray((np.random.default_rng(0).random((80, 120, 3)) * 255).astype(np.uint8)).save(src)
    SidecarStore().save(src, PhotoState(Settings(denoise=False, enhance=False, rotate90=1), rating=2))
    rc = cli.main([str(src), "-o", str(tmp_path / "out"), "--name", "{name}_{rating}", "-f", "JPG+TIFF"])
    assert rc == 0
    jpg = tmp_path / "out" / "foto_2.jpg"
    assert jpg.exists() and (tmp_path / "out" / "foto_2.tif").exists()
    assert Image.open(jpg).size == (80, 120)  # rotated
    state = json.loads((tmp_path / "foto.png.rawki.json").read_text())
    assert state["exported"].endswith("foto_2.jpg")


@pytest.mark.skipif(not os.path.isfile(ARW_SAMPLE), reason="RAW_KI_TEST_ARW nicht gesetzt")
def test_real_arw(tmp_path):
    info = metadata.read_info(ARW_SAMPLE)
    assert info.model and info.sony_correction is not None
    p = Processor()
    out = p.export_file(ARW_SAMPLE, Settings(denoise=False), ExportOptions(out_dir=str(tmp_path), max_size=800))
    assert out[0].exists()


def test_denoise_is_off_until_requested():
    from raw_ki.settings import Settings, preset_settings
    assert Settings().denoise is False
    on = Settings()
    on.denoise = True
    assert preset_settings({"vibrance": 0.3}, on).denoise is True          # presets keep the switch
    assert preset_settings({"denoise": True}, Settings()).denoise is True   # unless they set it


def test_jpeg_export_of_noisy_photo(tmp_path):
    """Pillow 13: optimised/progressive JPEG of a noisy 4:4:4 image overflowed its buffer."""
    import numpy as np
    from PIL import Image
    from raw_ki import export_formats
    img = np.random.default_rng(0).random((600, 800, 3)).astype(np.float32)
    out = export_formats.write("JPG", img, tmp_path / "rauschen.jpg", quality=92)
    with Image.open(out) as im:
        assert im.size == (800, 600)
