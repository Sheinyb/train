"""Locating the ONNX models and creating ONNX Runtime sessions."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import onnxruntime as ort

DENOISE_MODEL = "denoise_scunet.onnx"
ENHANCE_MODEL = "enhance_lut.onnx"


def models_dir() -> Path:
    candidates = []
    if os.environ.get("RAW_KI_MODELS"):
        candidates.append(Path(os.environ["RAW_KI_MODELS"]))
    if getattr(sys, "frozen", False):  # PyInstaller build
        candidates.append(Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "models")
        candidates.append(Path(sys.executable).parent / "models")
    candidates.append(Path(__file__).resolve().parent.parent / "models")
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[-1]


def model_path(name: str) -> Path | None:
    p = models_dir() / name
    return p if p.is_file() else None


def available_providers(use_gpu: bool) -> list[str]:
    available = ort.get_available_providers()
    wanted = ["DmlExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider"] if use_gpu else []
    return [p for p in wanted if p in available] + ["CPUExecutionProvider"]


def create_session(path: Path, use_gpu: bool = True) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = available_providers(use_gpu)
    if "DmlExecutionProvider" in providers:
        # Required by the DirectML provider.
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    attempts = []
    if "CoreMLExecutionProvider" in providers:
        # MLProgram supports far more operators than the old NeuralNetwork
        # format -> fewer CPU<->GPU partitions (ONNX Runtime >= 1.20).
        attempts.append([("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
                         "CPUExecutionProvider"])
    attempts += [providers, ["CPUExecutionProvider"]]
    last = None
    for prov in attempts:
        try:
            return ort.InferenceSession(str(path), sess_options=opts, providers=prov)
        except Exception as e:  # unsupported provider options / GPU problems
            last = e
    raise last


def describe_device(session: ort.InferenceSession) -> str:
    p = session.get_providers()[0]
    return {
        "DmlExecutionProvider": "GPU (DirectML)",
        "CUDAExecutionProvider": "GPU (CUDA)",
        "CoreMLExecutionProvider": "GPU (CoreML)",
    }.get(p, "CPU")
