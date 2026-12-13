import importlib.util
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter

from app_config import APP_DIR, STACK_PRESETS
from core.boundary_finder import find_initial_boundaries
from core.models import BoundarySpline

DEFAULT_SKLEARN_MODEL_PATH = APP_DIR / "models" / "bicell_ml_plugin.pkl"
DEFAULT_ONNX_MODEL_PATH = APP_DIR / "models" / "bicell_ml_plugin.onnx"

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
    """Extract resolution-invariant physical-offset multi-channel features around DP proposals.

    Returns array of shape (K, C, F) where K = n_boundaries, C = len(col_xs).
    """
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
    n_feat = n_off * 4 + 2  # L, b, std, dL at each offset + rel_y + boundary_idx
    feats = np.zeros((K, C, n_feat), dtype=np.float32)

    for k in range(K):
        for c_idx in range(C):
            y0 = dp_ys_px[k, c_idx]
            ys = np.clip(np.round(y0 + offsets_px).astype(int), 0, h - 1)
            f_L = L_col[ys, c_idx] / 255.0
            f_b = (b_col[ys, c_idx] - 128.0) / 128.0
            f_std = std_col[ys, c_idx] / 64.0
            f_dL = dL_col[ys, c_idx] / 32.0
            feats[k, c_idx, :n_off] = f_L
            feats[k, c_idx, n_off : 2 * n_off] = f_b
            feats[k, c_idx, 2 * n_off : 3 * n_off] = f_std
            feats[k, c_idx, 3 * n_off : 4 * n_off] = f_dL
            feats[k, c_idx, -2] = float(y0 / max(h, 1))
            feats[k, c_idx, -1] = float(k / max(K - 1, 1))
    return feats


class MLBoundaryPlugin(ABC):
    """Phase 3 optional ML boundary regression / FPN plugin interface."""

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

        # Enforce strict monotonic ordering
        for k in range(1, K):
            pred_ys[k] = np.maximum(pred_ys[k], pred_ys[k - 1] + 2.0)

        preset = STACK_PRESETS.get(preset_id, STACK_PRESETS["bicell_7layer"])
        out: List[BoundarySpline] = []
        for k in range(K):
            pts = [(round(float(x), 1), round(float(y), 1)) for x, y in zip(col_xs, pred_ys[k])]
            b_name = preset.boundary_names[k] if k < len(preset.boundary_names) else f"B{k + 1}"
            out.append(BoundarySpline(name=b_name, control_points=pts))
        return out


class ONNXBoundaryPlugin(MLBoundaryPlugin):
    """Optional ONNX Runtime CPU boundary plugin hook (activates when onnxruntime + .onnx exist)."""

    def __init__(self, model_path: Path = DEFAULT_ONNX_MODEL_PATH):
        self.model_path = Path(model_path)

    @property
    def name(self) -> str:
        return "ONNX-CPU-BoundaryRegressor"

    def is_available(self) -> bool:
        return self.model_path.exists() and importlib.util.find_spec("onnxruntime") is not None

    def predict_boundaries(
        self,
        img_bgr: np.ndarray,
        um_per_px: float,
        preset_id: str = "bicell_7layer",
    ) -> List[BoundarySpline]:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        h, w = img_bgr.shape[:2]
        dp_splines = find_initial_boundaries(img_bgr, um_per_px, preset_id=preset_id)
        col_xs = np.linspace(0.0, float(w - 1), 17)
        dp_ys = np.vstack([sp.evaluate(col_xs) for sp in dp_splines])
        feats = extract_column_boundary_features(img_bgr, um_per_px, dp_ys, col_xs)
        inp_name = sess.get_inputs()[0].name
        delta_um = sess.run(None, {inp_name: feats})[0]
        pred_ys = np.clip(dp_ys + delta_um / max(um_per_px, 0.05), 0.0, float(h - 1))
        for k in range(1, len(dp_splines)):
            pred_ys[k] = np.maximum(pred_ys[k], pred_ys[k - 1] + 2.0)
        return [
            BoundarySpline(
                name=dp_splines[k].name,
                control_points=[(round(float(x), 1), round(float(y), 1)) for x, y in zip(col_xs, pred_ys[k])],
            )
            for k in range(len(dp_splines))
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


PLUGIN_REGISTRY = PluginRegistry()
PLUGIN_REGISTRY.register(SklearnBoundaryPlugin())
PLUGIN_REGISTRY.register(ONNXBoundaryPlugin())
