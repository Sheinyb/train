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
