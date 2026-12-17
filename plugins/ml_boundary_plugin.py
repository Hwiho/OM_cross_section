import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter

from app_config import APP_DIR, STACK_PRESETS, load_machine_config
from core.boundary_finder import find_initial_boundaries
from core.models import BoundarySpline
from plugins.dl_arch import (
    FEAT_W,
    build_monotone_boundary_fpn,
    preprocess_image_for_dl,
    select_torch_device,
)

DEFAULT_ONNX_MODEL_PATH = APP_DIR / "models" / "bicell_dl_boundary.onnx"
DEFAULT_PT_MODEL_PATH = APP_DIR / "models" / "bicell_dl_boundary.pt"
DEFAULT_SKLEARN_MODEL_PATH = APP_DIR / "models" / "bicell_ml_plugin.pkl"

PHYSICAL_OFFSETS_UM = np.array(
    [-30.0, -20.0, -12.0, -6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0, 12.0, 20.0, 30.0],
    dtype=np.float64,
)


def extract_column_boundary_features(
    img_bgr: np.ndarray,
    um_per_px: float,
    dp_ys_px: np.ndarray,
    col_xs: np.ndarray,
) -> np.ndarray:
    """Extract resolution-invariant physical-offset multi-channel features around DP proposals."""
    h, w = img_bgr.shape[:2]
    K, C = dp_ys_px.shape

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    b_ch = lab[:, :, 2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    mean_g = uniform_filter(gray, size=9)
    mean_g2 = uniform_filter(gray * gray, size=9)
    local_std = np.sqrt(np.maximum(0.0, mean_g2 - mean_g * mean_g))

    half_bin = max(4, int(round(w / max(C * 2.0, 1.0))))
    L_col = np.zeros((h, C), dtype=np.float32)
    b_col = np.zeros((h, C), dtype=np.float32)
    std_col = np.zeros((h, C), dtype=np.float32)
    for c_idx, cx in enumerate(col_xs):
        x0 = max(0, int(round(cx)) - half_bin)
        x1 = min(w, int(round(cx)) + half_bin + 1)
        L_col[:, c_idx] = np.median(L[:, x0:x1], axis=1)
        b_col[:, c_idx] = np.median(b_ch[:, x0:x1], axis=1)
        std_col[:, c_idx] = np.median(local_std[:, x0:x1], axis=1)

    dL_col = np.gradient(gaussian_filter1d(L_col, sigma=2.0, axis=0), axis=0)

    offsets_px = PHYSICAL_OFFSETS_UM / max(um_per_px, 0.05)
    n_off = len(offsets_px)
    n_feat = n_off * 4 + 2
    feats = np.zeros((K, C, n_feat), dtype=np.float32)

    for k in range(K):
        for c_idx in range(C):
            y0 = dp_ys_px[k, c_idx]
            ys = np.clip(np.round(y0 + offsets_px).astype(int), 0, h - 1)
            feats[k, c_idx, :n_off] = L_col[ys, c_idx] / 255.0
            feats[k, c_idx, n_off : 2 * n_off] = (b_col[ys, c_idx] - 128.0) / 128.0
            feats[k, c_idx, 2 * n_off : 3 * n_off] = std_col[ys, c_idx] / 64.0
            feats[k, c_idx, 3 * n_off : 4 * n_off] = dL_col[ys, c_idx] / 32.0
            feats[k, c_idx, -2] = float(y0 / max(h, 1))
            feats[k, c_idx, -1] = float(k / max(K - 1, 1))
    return feats


def _norm_y_to_splines(y_norm: np.ndarray, h: int, w: int, preset_id: str) -> List[BoundarySpline]:
    """Convert normalized (K, FEAT_W) predictions in [0, 1] into 17-point monotonic BoundarySplines."""
    K = y_norm.shape[0]
    ys_px = np.clip(y_norm * float(h - 1), 0.0, float(h - 1))
    src_xs = np.linspace(0.0, float(w - 1), y_norm.shape[1])
    ctrl_xs = np.linspace(0.0, float(w - 1), 17)

    sampled = np.vstack([np.interp(ctrl_xs, src_xs, ys_px[k]) for k in range(K)])
    for k in range(1, K):
        sampled[k] = np.maximum(sampled[k], sampled[k - 1] + 2.0)

    preset = STACK_PRESETS.get(preset_id, STACK_PRESETS["bicell_7layer"])
    return [
        BoundarySpline(
            name=preset.boundary_names[k] if k < len(preset.boundary_names) else f"B{k + 1}",
            control_points=[(round(float(x), 1), round(float(y), 1)) for x, y in zip(ctrl_xs, sampled[k])],
        )
        for k in range(K)
    ]


class MLBoundaryPlugin(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def predict_boundaries(
        self,
        img_bgr: np.ndarray,
        um_per_px: float,
        preset_id: str = "bicell_7layer",
    ) -> List[BoundarySpline]:
        raise NotImplementedError


class ONNXBoundaryPlugin(MLBoundaryPlugin):
    """Primary Phase 3 deployment plugin: GPU-trained 2D FPN running on lightweight ONNX Runtime CPU."""

    def __init__(self, model_path: Path = DEFAULT_ONNX_MODEL_PATH):
        self.model_path = Path(model_path)

    @property
    def name(self) -> str:
        return "ONNX-2DFPN-BoundaryNet"

    def is_available(self) -> bool:
        return self.model_path.exists() and importlib.util.find_spec("onnxruntime") is not None

    def predict_boundaries(
        self,
        img_bgr: np.ndarray,
        um_per_px: float,
        preset_id: str = "bicell_7layer",
    ) -> List[BoundarySpline]:
        import onnxruntime as ort

        h, w = img_bgr.shape[:2]
        x_in = preprocess_image_for_dl(img_bgr, um_per_px)[None, ...]
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        y_norm = sess.run(None, {inp_name: x_in})[0][0]  # (K, FEAT_W)
        return _norm_y_to_splines(y_norm, h, w, preset_id)


class TorchGPUBoundaryPlugin(MLBoundaryPlugin):
    """Direct PyTorch GPU (CUDA/MPS/CPU) inference in an isolated subprocess."""

    def __init__(self, model_path: Path = DEFAULT_PT_MODEL_PATH):
        self.model_path = Path(model_path)

    @property
    def name(self) -> str:
        return "PyTorch-GPU-BoundaryNet"

    def is_available(self) -> bool:
        return self.model_path.exists() and importlib.util.find_spec("torch") is not None

    def predict_boundaries(
        self,
        img_bgr: np.ndarray,
        um_per_px: float,
        preset_id: str = "bicell_7layer",
        device: str = "auto",
    ) -> List[BoundarySpline]:
        h, w = img_bgr.shape[:2]
        with tempfile.TemporaryDirectory() as tmpd:
            img_p = Path(tmpd) / "input.png"
            res_p = Path(tmpd) / "infer_out.json"
            cv2.imwrite(str(img_p), img_bgr)
            cmd = [
                sys.executable,
                "-m",
                "plugins.train_dl_gpu",
                "--infer-pt",
                str(self.model_path),
                "--image",
                str(img_p),
                "--um-per-px",
                str(um_per_px),
                "--device",
                str(device),
                "--result-json",
                str(res_p),
            ]
            env = dict(os.environ)
            env["PYTHONPATH"] = str(APP_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            subprocess.run(cmd, cwd=str(APP_DIR), env=env, check=True)
            data = json.loads(res_p.read_text(encoding="utf-8"))
            y_norm = np.asarray(data["y_norm"], dtype=np.float32)
        return _norm_y_to_splines(y_norm, h, w, preset_id)


class SklearnBoundaryPlugin(MLBoundaryPlugin):
    """Lightweight CPU residual boundary regressor using scikit-learn HistGradientBoostingRegressor."""

    def __init__(self, model_path: Path = DEFAULT_SKLEARN_MODEL_PATH):
        self.model_path = Path(model_path)
        self._bundle: Optional[Dict] = None

    @property
    def name(self) -> str:
        return "Sklearn-CPU-BoundaryRegressor"

    def is_available(self) -> bool:
        return self.model_path.exists() and importlib.util.find_spec("sklearn") is not None

    def _load(self) -> Dict:
        if self._bundle is None:
            with open(self.model_path, "rb") as f:
                self._bundle = pickle.load(f)
        return self._bundle

    def predict_boundaries(
        self,
        img_bgr: np.ndarray,
        um_per_px: float,
        preset_id: str = "bicell_7layer",
    ) -> List[BoundarySpline]:
        bundle = self._load()
        models = bundle["models"]
        h, w = img_bgr.shape[:2]

        dp_splines = find_initial_boundaries(img_bgr, um_per_px, preset_id=preset_id)
        K = len(dp_splines)
        if K != len(models):
            return dp_splines

        col_xs = np.linspace(0.0, float(w - 1), 17)
        dp_ys = np.vstack([sp.evaluate(col_xs) for sp in dp_splines])
        feats = extract_column_boundary_features(img_bgr, um_per_px, dp_ys, col_xs)

        pred_ys = np.zeros_like(dp_ys)
        for k in range(K):
            delta_um = models[k].predict(feats[k])
            delta_px = delta_um / max(um_per_px, 0.05)
            pred_ys[k] = np.clip(dp_ys[k] + delta_px, 0.0, float(h - 1))
            pred_ys[k] = gaussian_filter1d(pred_ys[k], sigma=0.8)

        for k in range(1, K):
            pred_ys[k] = np.maximum(pred_ys[k], pred_ys[k - 1] + 2.0)

        preset = STACK_PRESETS.get(preset_id, STACK_PRESETS["bicell_7layer"])
        return [
            BoundarySpline(
                name=preset.boundary_names[k] if k < len(preset.boundary_names) else f"B{k + 1}",
                control_points=[(round(float(x), 1), round(float(y), 1)) for x, y in zip(col_xs, pred_ys[k])],
            )
            for k in range(K)
        ]


class PluginRegistry:
    def __init__(self) -> None:
        self._plugins: List[MLBoundaryPlugin] = []

    def register(self, plugin: MLBoundaryPlugin) -> None:
        self._plugins.append(plugin)

    def available_plugins(self) -> List[MLBoundaryPlugin]:
        return [p for p in self._plugins if p.is_available()]

    def get_by_name(self, name: str) -> Optional[MLBoundaryPlugin]:
        for p in self._plugins:
            if p.name == name and p.is_available():
                return p
        return None

    def select_plugin(self, preferred_backend: str = "auto") -> Optional[MLBoundaryPlugin]:
        """Select ML plugin honoring per-computer inference_backend preference ('auto'|'onnx'|'torch'|'sklearn')."""
        pref = (preferred_backend or "auto").strip().lower()
        if pref == "auto":
            pref = load_machine_config().get("inference_backend", "auto").strip().lower()
        name_map = {
            "onnx": "ONNX-2DFPN-BoundaryNet",
            "torch": "PyTorch-GPU-BoundaryNet",
            "sklearn": "Sklearn-CPU-BoundaryRegressor",
        }
        if pref in name_map:
            chosen = self.get_by_name(name_map[pref])
            if chosen is not None:
                return chosen
        avail = self.available_plugins()
        return avail[0] if avail else None


PLUGIN_REGISTRY = PluginRegistry()
PLUGIN_REGISTRY.register(ONNXBoundaryPlugin())
PLUGIN_REGISTRY.register(TorchGPUBoundaryPlugin())
PLUGIN_REGISTRY.register(SklearnBoundaryPlugin())
