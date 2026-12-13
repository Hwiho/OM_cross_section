from typing import List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter

from app_config import DEFAULT_MARGIN_PCT, STACK_PRESETS
from core.models import BoundarySpline


def estimate_active_x_range(img_bgr: np.ndarray, default_margin_pct: float = DEFAULT_MARGIN_PCT) -> Tuple[float, float]:
    """Compute default active horizontal span [x_start, x_end] using left/right margin %."""
    _, w = img_bgr.shape[:2]
    x_min = w * (default_margin_pct / 100.0)
    x_max = w * (1.0 - default_margin_pct / 100.0)
    return float(round(x_min, 1)), float(round(x_max, 1))


def dp_track_1d(cost_matrix: np.ndarray, max_step: int = 4, step_penalty: float = 0.10) -> np.ndarray:
    """Viterbi dynamic programming to track a smooth horizontal boundary y(col)."""
    H, C = cost_matrix.shape
    if H <= 1 or C == 0:
        return np.zeros(C, dtype=np.int32)
    dp = np.full((H, C), np.inf, dtype=np.float64)
    back = np.zeros((H, C), dtype=np.int32)
    dp[:, 0] = cost_matrix[:, 0]
    for c in range(1, C):
        prev = dp[:, c - 1]
        for dy in range(-max_step, max_step + 1):
            pen = step_penalty * abs(dy)
            if dy == 0:
                cand = prev + pen
                mask = cand < dp[:, c]
                dp[mask, c] = cand[mask]
                back[mask, c] = np.arange(H)[mask]
            elif dy > 0:
                if dy >= H:
                    continue
                cand = prev[:-dy] + pen
                target = dp[dy:, c]
                mask = cand < target
                idxs = np.where(mask)[0]
                dp[idxs + dy, c] = cand[idxs]
                back[idxs + dy, c] = idxs
            else:
                s = -dy
                if s >= H:
                    continue
                cand = prev[s:] + pen
                target = dp[:-s, c]
                mask = cand < target
                idxs = np.where(mask)[0]
                dp[idxs, c] = cand[idxs]
                back[idxs, c] = idxs + s
        dp[:, c] += cost_matrix[:, c]
    path = np.zeros(C, dtype=np.int32)
    path[C - 1] = int(np.argmin(dp[:, C - 1]))
    for c in range(C - 1, 0, -1):
        path[c - 1] = back[path[c], c]
    return path


def _paths_to_splines(
    col_xs: np.ndarray,
    paths: np.ndarray,
    boundary_names: List[str],
    img_w: int,
    n_ctrl: int = 17,
) -> List[BoundarySpline]:
    """Convert dense column paths (K, C) into editable BoundarySpline objects with monotone clamping."""
    K, C = paths.shape
    # Enforce strict monotonic ordering
    ordered = paths.astype(np.float64).copy()
    for k in range(1, K):
        ordered[k] = np.maximum(ordered[k], ordered[k - 1] + 2.0)

    # Sample evenly spaced control points spanning [0, img_w - 1]
    ctrl_xs = np.linspace(0.0, float(img_w - 1), n_ctrl)
    splines: List[BoundarySpline] = []
    for k in range(K):
        ctrl_ys = np.interp(ctrl_xs, col_xs, ordered[k])
        pts = [(round(float(x), 1), round(float(y), 1)) for x, y in zip(ctrl_xs, ctrl_ys)]
        name = boundary_names[k] if k < len(boundary_names) else f"B{k + 1}"
        splines.append(BoundarySpline(name=name, control_points=pts))
    return splines


def find_initial_boundaries(
    img_bgr: np.ndarray,
    um_per_px: float,
    preset_id: str = "bicell_7layer",
    n_boundaries_override: Optional[int] = None,
) -> List[BoundarySpline]:
    """Classical 0-label multi-channel (CIELAB + local_std) + Viterbi DP boundary finder (M5, C5)."""
    preset = STACK_PRESETS.get(preset_id, STACK_PRESETS["bicell_7layer"])
    h, w = img_bgr.shape[:2]

    # Common physical resolution normalization (M11): keep column binning proportional to image width
    bin_w = max(8, w // 96)
    x0, x1 = int(w * 0.04), int(w * 0.96)
    n_cols = max(8, (x1 - x0) // bin_w)
    col_xs = np.array([x0 + i * bin_w + bin_w // 2 for i in range(n_cols)], dtype=np.float64)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    mean_g = uniform_filter(gray, size=9)
    mean_g2 = uniform_filter(gray * gray, size=9)
    local_std = np.sqrt(np.maximum(0.0, mean_g2 - mean_g * mean_g))

    L_col = np.zeros((h, n_cols), dtype=np.float32)
    std_col = np.zeros((h, n_cols), dtype=np.float32)
    for i in range(n_cols):
        cx0 = x0 + i * bin_w
        cx1 = min(w, cx0 + bin_w)
        L_col[:, i] = np.median(L[:, cx0:cx1], axis=1)
        std_col[:, i] = np.median(local_std[:, cx0:cx1], axis=1)

    L_s = gaussian_filter1d(L_col, sigma=max(1.5, 1.0 / max(um_per_px, 0.1)), axis=0)
    std_s = gaussian_filter1d(std_col, sigma=max(1.5, 1.0 / max(um_per_px, 0.1)), axis=0)
    dL = np.gradient(L_s, axis=0)
    dstd = np.gradient(std_s, axis=0)

    if preset_id == "bicell_7layer" and n_boundaries_override is None:
        paths = _track_bicell_7layer(L_s, std_s, dL, dstd, h, n_cols, um_per_px)
        return _paths_to_splines(col_xs, paths, preset.boundary_names, w)

    if preset_id.startswith("partial_") and n_boundaries_override is None:
        paths = _track_generic_n_boundaries(L_s, std_s, dL, h, n_cols, n_bounds=len(preset.boundary_names))
        return _paths_to_splines(col_xs, paths, preset.boundary_names, w)

    # Multi-cell stacked or custom N boundaries
    n_bounds = n_boundaries_override if n_boundaries_override is not None else len(preset.boundary_names)
    paths = _track_generic_n_boundaries(L_s, std_s, dL, h, n_cols, n_bounds=n_bounds)
    names = preset.boundary_names if len(preset.boundary_names) == n_bounds else [f"M{i + 1}" for i in range(n_bounds)]
    return _paths_to_splines(col_xs, paths, names, w)


def _track_bicell_7layer(
    L_s: np.ndarray,
    std_s: np.ndarray,
    dL: np.ndarray,
    dstd: np.ndarray,
    h: int,
    n_cols: int,
    um_per_px: float,
) -> np.ndarray:
    # 1. Locate overall bicell band via texture energy
    mean_std_profile = np.median(std_s, axis=1)
    thresh = max(5.0, float(np.percentile(mean_std_profile, 35) + 3.0))
    cell_rows = np.where(mean_std_profile > thresh)[0]
    if len(cell_rows) < 40:
        # Fallback to middle 60%
        y_top_approx, y_bot_approx = int(h * 0.2), int(h * 0.8)
    else:
        y_top_approx, y_bot_approx = int(cell_rows[0]), int(cell_rows[-1])
    y_mid_approx = (y_top_approx + y_bot_approx) // 2
    cell_h = max(40, y_bot_approx - y_top_approx)

    # 2. Center current collector (auto-detect dark thin seam vs bright metallic foil)
    c_min = max(0, int(y_mid_approx - 0.16 * cell_h))
    c_max = min(h - 1, int(y_mid_approx + 0.16 * cell_h))
    center_band_L = L_s[c_min:c_max, :]
    cell_median_L = float(np.median(L_s[y_top_approx:y_bot_approx, :]))
    # Check only the central 20% of the center band (avoiding adjacent bright SE layers)
    cb_h = center_band_L.shape[0]
    core_L = center_band_L[int(cb_h * 0.40) : max(int(cb_h * 0.60), int(cb_h * 0.40) + 1), :]
    if float(np.median(core_L)) > cell_median_L + 45.0:
        # Bright metallic foil center collector
        cost_center = -center_band_L / 255.0
    else:
        # Thin dark/copper seam center collector (OM_data_2 standard)
        cost_center = center_band_L / 255.0

    y_center = dp_track_1d(cost_center, max_step=3, step_penalty=0.04) + c_min
    half_cc_px = max(2, int(round(2.5 / max(um_per_px, 0.05))))
    B4 = np.clip(y_center - half_cc_px, 0, h - 1)
    B5 = np.clip(y_center + half_cc_px, 0, h - 1)

    def px(um: float) -> int:
        return max(2, int(round(um / max(um_per_px, 0.05))))

    def track_relative(ref_y: np.ndarray, offset_min: int, offset_max: int, score_2d: np.ndarray, step_pen: float = 0.10) -> np.ndarray:
        if offset_max <= offset_min:
            offset_max = offset_min + 2
        span = offset_max - offset_min + 1
        cost = np.zeros((span, n_cols), dtype=np.float64)
        for c in range(n_cols):
            ys = np.clip(ref_y[c] + np.arange(offset_min, offset_max + 1), 0, h - 1)
            cost[:, c] = -score_2d[ys, c]
        cost = (cost - np.median(cost)) / (np.std(cost) + 1e-6)
        rel = dp_track_1d(cost, max_step=3, step_penalty=step_pen)
        return np.clip(ref_y + offset_min + rel, 0, h - 1)

    B3 = track_relative(B4, -px(55), -px(12), -dL, step_pen=0.10)
    B6 = track_relative(B5, px(12), px(55), dL, step_pen=0.10)
    B2 = track_relative(B3, -px(50), -px(12), dL, step_pen=0.10)
    B7 = track_relative(B6, px(12), px(50), -dL, step_pen=0.10)
    B1 = track_relative(B2, -px(85), -px(5), dstd, step_pen=0.12)
    B8 = track_relative(B7, px(15), px(85), -dstd, step_pen=0.12)

    return np.vstack([B1, B2, B3, B4, B5, B6, B7, B8]).astype(np.float64)


def _track_generic_n_boundaries(
    L_s: np.ndarray,
    std_s: np.ndarray,
    dL: np.ndarray,
    h: int,
    n_cols: int,
    n_bounds: int,
) -> np.ndarray:
    """Initialize N smooth horizontal boundaries across active vertical band using gradient peaks + DP."""
    # Detect active vertical extent (excluding top/bottom uniform background)
    mean_std = np.median(std_s, axis=1)
    active = np.where(mean_std > max(4.0, float(np.percentile(mean_std, 25) + 2.0)))[0]
    if len(active) < 40:
        y_top, y_bot = int(h * 0.12), int(h * 0.88)
    else:
        y_top, y_bot = int(active[0]), int(active[-1])

    abs_dL = np.abs(dL)
    anchors = np.linspace(y_top, y_bot, n_bounds)
    band_half = max(6, int((y_bot - y_top) / max(n_bounds * 2.2, 4.0)))

    paths = []
    for k in range(n_bounds):
        yc = int(round(anchors[k]))
        lo = max(0, yc - band_half)
        hi = min(h - 1, yc + band_half)
        if hi <= lo:
            paths.append(np.full(n_cols, yc, dtype=np.float64))
            continue
        sub = -abs_dL[lo:hi, :]
        sub = (sub - np.median(sub)) / (np.std(sub) + 1e-6)
        p = dp_track_1d(sub, max_step=3, step_penalty=0.12) + lo
        paths.append(p.astype(np.float64))
    return np.vstack(paths)
