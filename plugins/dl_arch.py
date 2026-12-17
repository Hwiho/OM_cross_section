import importlib.util
import json
import subprocess
import sys
from typing import Dict, Optional

import cv2
import numpy as np
from scipy.ndimage import uniform_filter

from app_config import load_machine_config

NET_H = 384
NET_W = 256
FEAT_H = 96
FEAT_W = 64

_GPU_STATUS_CACHE: Optional[Dict] = None


def get_gpu_status_info(force_refresh: bool = False) -> Dict:
    """Inspect PyTorch / ONNX Runtime / Scikit-Learn availability via isolated probe (avoids libomp clash)."""
    global _GPU_STATUS_CACHE
    if _GPU_STATUS_CACHE is not None and not force_refresh:
        return _GPU_STATUS_CACHE

    torch_ok = importlib.util.find_spec("torch") is not None
    ort_ok = importlib.util.find_spec("onnxruntime") is not None
    sklearn_ok = importlib.util.find_spec("sklearn") is not None

    cuda_ok = False
    cuda_names = []
    mps_ok = False
    best_device = "cpu"
    best_label = "CPU (PyTorch 미설치)"

    if torch_ok:
        probe_code = (
            "import json, torch; "
            "cuda=bool(torch.cuda.is_available()); "
            "cnt=int(torch.cuda.device_count()) if cuda else 0; "
            "names=[torch.cuda.get_device_name(i) for i in range(cnt)]; "
            "mps=bool(hasattr(torch.backends,'mps') and torch.backends.mps.is_available()); "
            "print(json.dumps({'cuda':cuda,'names':names,'mps':mps}))"
        )
        try:
            out = subprocess.check_output([sys.executable, "-c", probe_code], text=True, timeout=15)
            info = json.loads(out.strip().splitlines()[-1])
            cuda_ok = bool(info.get("cuda", False))
            cuda_names = list(info.get("names", []))
            mps_ok = bool(info.get("mps", False))
        except Exception:
            cuda_ok = False
            mps_ok = False

        if cuda_ok:
            best_device = "cuda"
            best_label = f"NVIDIA CUDA GPU ({cuda_names[0] if cuda_names else 'CUDA'})"
        elif mps_ok:
            best_device = "mps"
            best_label = "Apple Silicon GPU (MPS)"
        else:
            best_device = "cpu"
            best_label = "CPU (PyTorch 설치됨)"

    device_options = [
        {"id": "auto", "label": f"자동 선택 ({best_label})", "available": True},
        {
            "id": "cuda",
            "label": f"NVIDIA GPU (CUDA: {cuda_names[0]})" if cuda_ok and cuda_names else "NVIDIA GPU (CUDA — 미지원)",
            "available": cuda_ok,
        },
    ]
    if len(cuda_names) > 1:
        for gi, gname in enumerate(cuda_names):
            device_options.append({
                "id": f"cuda:{gi}",
                "label": f"NVIDIA GPU #{gi} ({gname})",
                "available": True,
            })
    device_options.extend([
        {
            "id": "mps",
            "label": "Apple Silicon GPU (MPS)" if mps_ok else "Apple Silicon GPU (MPS — 미지원)",
            "available": mps_ok,
        },
        {"id": "cpu", "label": "CPU 전용 (모든 PC 호환)", "available": True},
    ])

    train_engine_options = [
        {"id": "auto", "label": "자동 (PyTorch 가능 시 2D FPN, 미설치 시 경량 GBDT)", "available": True},
        {
            "id": "dl_2dfpn",
            "label": "딥러닝 2D FPN (PyTorch 학습 → ONNX)" if torch_ok else "딥러닝 2D FPN (PyTorch 미설치)",
            "available": torch_ok,
        },
        {
            "id": "sklearn_cpu",
            "label": "경량 CPU 머신러닝 (Scikit-Learn GBDT)" if sklearn_ok else "경량 CPU GBDT (미설치)",
            "available": sklearn_ok,
        },
    ]

    inference_backend_options = [
        {"id": "auto", "label": "자동 우선순위 (ONNX → PyTorch → Sklearn)", "available": True},
        {"id": "onnx", "label": "ONNX Runtime (사내 배포용 경량 CPU)" if ort_ok else "ONNX Runtime (미설치)", "available": ort_ok},
        {"id": "torch", "label": "PyTorch 직접 추론 (선택 장치)" if torch_ok else "PyTorch (미설치)", "available": torch_ok},
        {"id": "sklearn", "label": "Scikit-Learn CPU (.pkl)" if sklearn_ok else "Scikit-Learn (미설치)", "available": sklearn_ok},
    ]

    _GPU_STATUS_CACHE = {
        "torch_installed": torch_ok,
        "ort_installed": ort_ok,
        "sklearn_installed": sklearn_ok,
        "cuda_available": cuda_ok,
        "mps_available": mps_ok,
        "device": best_device,
        "device_label": best_label,
        "device_options": device_options,
        "train_engine_options": train_engine_options,
        "inference_backend_options": inference_backend_options,
    }
    return _GPU_STATUS_CACHE


def resolve_device_name(requested: str = "auto") -> str:
    """Resolve requested or per-computer saved device safely without importing torch in parent process."""
    req = (requested or "auto").strip().lower()
    if req == "auto":
        req = load_machine_config().get("compute_device", "auto").strip().lower()
    if req == "cpu":
        return "cpu"

    gs = get_gpu_status_info()
    if req.startswith("cuda") and gs["cuda_available"]:
        return req
    if req == "mps" and gs["mps_available"]:
        return "mps"
    return gs["device"]


def select_torch_device(requested: str = "auto"):
    import torch

    return torch.device(resolve_device_name(requested))


def preprocess_image_for_dl(img_bgr: np.ndarray, um_per_px: float) -> np.ndarray:
    """Convert BGR image to 4-channel (L*, a*, b*, physical-scale local_std) float32 tensor (4, NET_H, NET_W)."""
    h, w = img_bgr.shape[:2]
    # Compute texture energy at standardized ~0.5 um/px physical resolution (M11)
    scale_to_ref = max(0.25, min(2.0, um_per_px / 0.5))
    ref_h = max(64, int(round(h * scale_to_ref)))
    ref_w = max(64, int(round(w * scale_to_ref)))
    img_ref = cv2.resize(img_bgr, (ref_w, ref_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img_ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_g = uniform_filter(gray, size=9)
    mean_g2 = uniform_filter(gray * gray, size=9)
    local_std = np.sqrt(np.maximum(0.0, mean_g2 - mean_g * mean_g))

    img_net = cv2.resize(img_bgr, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img_net, cv2.COLOR_BGR2LAB).astype(np.float32)
    std_net = cv2.resize(local_std, (NET_W, NET_H), interpolation=cv2.INTER_AREA)

    ch0 = lab[:, :, 0] / 255.0
    ch1 = (lab[:, :, 1] - 128.0) / 128.0
    ch2 = (lab[:, :, 2] - 128.0) / 128.0
    ch3 = np.clip(std_net / 64.0, 0.0, 2.0)
    return np.stack([ch0, ch1, ch2, ch3], axis=0).astype(np.float32)


def build_monotone_boundary_fpn(n_boundaries: int = 8):
    """Build lightweight 2D FPN + differentiable Soft-Argmax boundary regression model (~350K params)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ConvBNAct(nn.Module):
        def __init__(self, c_in: int, c_out: int, k=(3, 3), s=(1, 1), p=(1, 1), d=(1, 1)):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=k, stride=s, padding=p, dilation=d, bias=False),
                nn.BatchNorm2d(c_out),
                nn.SiLU(inplace=True),
            )

        def forward(self, x):
            return self.block(x)

    class MonotoneBoundaryFPN(nn.Module):
        def __init__(self, k_bounds: int = 8):
            super().__init__()
            self.n_boundaries = k_bounds
            self.stem = ConvBNAct(4, 32)
            self.enc1 = nn.Sequential(ConvBNAct(32, 48, s=(2, 2)), ConvBNAct(48, 48))
            self.enc2 = nn.Sequential(ConvBNAct(48, 64, s=(2, 2)), ConvBNAct(64, 64))
            self.enc3 = nn.Sequential(ConvBNAct(64, 96, s=(2, 2)), ConvBNAct(96, 96))
            self.enc4 = nn.Sequential(
                ConvBNAct(96, 128, s=(2, 1)),
                ConvBNAct(128, 128, k=(3, 5), p=(1, 4), d=(1, 2)),
            )

            self.lat4 = nn.Conv2d(128, 64, kernel_size=1)
            self.lat3 = nn.Conv2d(96, 64, kernel_size=1)
            self.lat2 = nn.Conv2d(64, 64, kernel_size=1)
            self.fuse3 = ConvBNAct(64, 64)
            self.fuse2 = ConvBNAct(64, 64)

            self.head = nn.Sequential(
                nn.Conv2d(64, k_bounds, kernel_size=1),
                nn.Conv2d(k_bounds, k_bounds, kernel_size=(1, 5), padding=(0, 2)),
            )
            y_grid = torch.linspace(0.0, 1.0, FEAT_H).view(1, 1, FEAT_H, 1)
            self.register_buffer("y_grid", y_grid)

        def forward(self, x):
            s0 = self.stem(x)      # (B, 32, 384, 256)
            s1 = self.enc1(s0)     # (B, 48, 192, 128)
            s2 = self.enc2(s1)     # (B, 64,  96,  64)
            s3 = self.enc3(s2)     # (B, 96,  48,  32)
            s4 = self.enc4(s3)     # (B, 128, 24,  32)

            p4 = self.lat4(s4)
            p3 = self.fuse3(self.lat3(s3) + F.interpolate(p4, size=(48, 32), mode="bilinear", align_corners=False))
            p2 = self.fuse2(self.lat2(s2) + F.interpolate(p3, size=(FEAT_H, FEAT_W), mode="bilinear", align_corners=False))

            logits = self.head(p2)              # (B, K, 96, 64)
            probs = F.softmax(logits, dim=2)    # vertical distribution per column
            y_norm = (probs * self.y_grid).sum(dim=2)  # (B, K, 64) in [0, 1]
            return y_norm

    return MonotoneBoundaryFPN(k_bounds=n_boundaries)
