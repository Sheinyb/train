"""Download the pretrained AI models and convert them to ONNX.

Run once before building the Windows app (the GitHub workflow does this
automatically). Needs: torch, einops, onnx (see requirements-build.txt).

    python tools/export_models.py            # writes into ./models
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arch.lut3d import AdaptiveLUT  # noqa: E402
from arch.scunet import SCUNet  # noqa: E402

SCUNET_URL = "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth"
LUT_BASE = "https://raw.githubusercontent.com/HuiZeng/Image-Adaptive-3DLUT/master/pretrained_models/sRGB/"
# IS-Net (DIS, Apache 2.0) as ONNX, published by the rembg project (MIT)
SUBJECT_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
SUBJECT_SHA256 = "60920e99c45464f2"
# YuNet face detector (OpenCV Zoo, MIT licence)
FACE_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
            "face_detection_yunet_2023mar.onnx")
FACE_SHA256 = "8f2383e4dd3cfbb4"

CACHE = Path("build/weights")
DENOISE_TILE = 256  # must be a multiple of 64


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"Lade {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    print(f"  {dest.name}: sha256 {hashlib.sha256(dest.read_bytes()).hexdigest()[:16]}…")
    return dest


def load_weights(path: Path):
    # weights_only=True: never unpickle arbitrary objects from the internet.
    return torch.load(path, map_location="cpu", weights_only=True)


def export_scunet(cache: Path, out: Path):
    net = SCUNet()
    net.load_state_dict(load_weights(download(SCUNET_URL, cache / "scunet_color_real_psnr.pth")), strict=True)
    net.eval()
    x = torch.rand(1, 3, DENOISE_TILE, DENOISE_TILE)
    torch.onnx.export(net, x, out, opset_version=17, input_names=["input"],
                      output_names=["output"], dynamo=False)
    print(f"-> {out}")


def export_lut(cache: Path, out: Path):
    luts_sd = load_weights(download(LUT_BASE + "LUTs.pth", cache / "LUTs.pth"))
    luts = torch.stack([luts_sd[k]["LUT"] for k in ("0", "1", "2")])  # 3x3x33x33x33
    model = AdaptiveLUT(luts)
    model.classifier.load_state_dict(load_weights(download(LUT_BASE + "classifier.pth", cache / "classifier.pth")))
    model.eval()
    x = torch.rand(1, 3, 256, 256)
    torch.onnx.export(model, x, out, opset_version=17, input_names=["input"],
                      output_names=["lut"], dynamo=False)
    print(f"-> {out}")


def fetch_onnx(url: str, sha: str, cache_name: str, out: Path):
    import shutil

    src = download(url, CACHE / cache_name)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    if not digest.startswith(sha):
        src.unlink()
        raise SystemExit(f"Prüfsumme von {cache_name} stimmt nicht: {digest}")
    shutil.copyfile(src, out)
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "models")
    ap.add_argument("--cache", type=Path, default=Path(__file__).resolve().parent.parent / "build" / "weights")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        export_scunet(args.cache, args.out / "denoise_scunet.onnx")
        export_lut(args.cache, args.out / "enhance_lut.onnx")
    global CACHE
    CACHE = args.cache
    fetch_onnx(SUBJECT_URL, SUBJECT_SHA256, "isnet-general-use.onnx", args.out / "subject_isnet.onnx")
    fetch_onnx(FACE_URL, FACE_SHA256, "face_yunet.onnx", args.out / "face_yunet.onnx")


if __name__ == "__main__":
    main()
