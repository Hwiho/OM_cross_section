import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from app_config import STACK_PRESETS
from core.etching_analyzer import analyze_cathode_etching
from core.models import (
    BoundarySpline,
    ImageAnalysisRecord,
    LayerProfileStats,
    PolygonROI,
    RectROI,
)


def _intersect_normal_with_spline_vec(
    cx: np.ndarray,
    cy: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    spline: BoundarySpline,
    u_init: np.ndarray,
) -> np.ndarray:
    """Vectorized 4-iteration Newton solver for c_y + u * n_y = spline(c_x + u * n_x)."""
    interp = spline.build_interpolator()
    if interp is None:
        return u_init.copy()
    dinterp = interp.derivative()
    u = u_init.copy()
    for _ in range(4):
        x = cx + u * nx
        y_s = interp(x)
        dy_dx = dinterp(x)
        f = (cy + u * ny) - y_s
        df = ny - dy_dx * nx
        valid = np.abs(df) >= 1e-6
        step = np.zeros_like(u)
        step[valid] = f[valid] / df[valid]
        u -= step
        if np.max(np.abs(step)) < 1e-4:
            break
    return u


def _rasterize_polygons(polys: List[PolygonROI], kind: str, h: int, w: int) -> Optional[np.ndarray]:
    selected = [p for p in polys if p.kind == kind and len(p.points) >= 3]
    if not selected:
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    for p in selected:
        pts = np.array(p.points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 1)
    return mask


def _count_mask_along_segment(
    mask: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    n_samples: int = 32,
) -> float:
    """Estimate fraction of segment [p0, p1] covered by binary mask."""
    h, w = mask.shape
    ts = np.linspace(0.0, 1.0, n_samples)
    xs = np.clip(np.round(x0 + ts * (x1 - x0)).astype(int), 0, w - 1)
    ys = np.clip(np.round(y0 + ts * (y1 - y0)).astype(int), 0, h - 1)
    return float(mask[ys, xs].mean())


def analyze_profiles(record: ImageAnalysisRecord, t0_spec_um: Optional[float] = None) -> ImageAnalysisRecord:
    """Compute normal continuous thickness profiles, Mode A/B correction, and cathode etching (4.3~4.5)."""
    if not record.boundaries or len(record.boundaries) < 2 or record.scale is None:
        return record

    um_per_px = record.scale.um_per_px
    h, w = record.height, record.width
    preset = STACK_PRESETS.get(record.preset_id, STACK_PRESETS["bicell_7layer"])

    x_start = max(0.0, float(record.active_x_start))
    x_end = min(float(w - 1), float(record.active_x_end if record.active_x_end > x_start else w - 1))
    if x_end - x_start < 10:
        x_start, x_end = 0.0, float(w - 1)

    n_layers = len(record.boundaries) - 1
    # Determine reference centerline layer index
    ref_idx = n_layers // 2
    if len(preset.layers) == n_layers:
        for i, lspec in enumerate(preset.layers):
            if lspec.is_centerline_ref:
                ref_idx = i
                break

    # Build reference centerline c(x) = 0.5 * (y_ref + y_{ref+1})
    xs_dense = np.arange(x_start, x_end + 0.5, 1.0, dtype=np.float64)
    y_ref_top = record.boundaries[ref_idx].evaluate(xs_dense)
    y_ref_bot = record.boundaries[ref_idx + 1].evaluate(xs_dense)
    cy_dense = 0.5 * (y_ref_top + y_ref_bot)

    # Arc-length resampling at 1 px step
    dx = np.diff(xs_dense)
    dy = np.diff(cy_dense)
    ds = np.hypot(dx, dy)
    s_cum = np.concatenate(([0.0], np.cumsum(ds)))
    total_arc = float(s_cum[-1])
    if total_arc < 5.0:
        return record

    s_px = np.arange(0.0, total_arc, 1.0, dtype=np.float64)
    cx_s = np.interp(s_px, s_cum, xs_dense)
    cy_s = np.interp(s_px, s_cum, cy_dense)

    # Tangent & unit normal (pointing top -> bottom, ny > 0)
    tx = np.gradient(cx_s, s_px)
    ty = np.gradient(cy_s, s_px)
    t_norm = np.hypot(tx, ty) + 1e-12
    tx /= t_norm
    ty /= t_norm
    nx = -ty
    ny = tx
    # Ensure ny > 0
    flip = ny < 0
    nx[flip] *= -1.0
    ny[flip] *= -1.0

    # Global centerline tilt angle (deg)
    slope_c, _ = np.polyfit(cx_s, cy_s, 1)
    record.tilt_deg = round(float(math.degrees(math.atan(slope_c))), 3)

    # Exclusion mask along s_px (manual/auto exclusion rects, excluding scale bar/badge only if overlapping)
    valid_s = np.ones(len(s_px), dtype=bool)
    for roi in record.exclusion_rois:
        if roi.kind == "exclusion":
            in_x = (cx_s >= roi.x) & (cx_s <= roi.x + roi.w)
            valid_s &= ~in_x

    # Rasterize Void and Altered polygons
    void_mask = _rasterize_polygons(record.polygon_rois, "void", h, w) if (h > 0 and w > 0) else None
    altered_mask = _rasterize_polygons(record.polygon_rois, "altered", h, w) if (h > 0 and w > 0) else None

    # Intersect normal rays with all K boundaries
    K = len(record.boundaries)
    u_mat = np.zeros((K, len(s_px)), dtype=np.float64)
    bnd_slopes = np.zeros((K, len(s_px)), dtype=np.float64)
    for k, sp in enumerate(record.boundaries):
        y_init = sp.evaluate(cx_s)
        u_init = (y_init - cy_s) / np.maximum(ny, 0.2)
        u_mat[k] = _intersect_normal_with_spline_vec(cx_s, cy_s, nx, ny, sp, u_init)
        x_hit = cx_s + u_mat[k] * nx
        bnd_slopes[k] = sp.derivative(x_hit)

    # Mounting Mode A/B factor (C2, C3)
    cos_factor = math.cos(math.radians(record.theta_deg)) if record.mounting_mode == "A" else 1.0
    s_um = s_px * um_per_px

    layer_stats: List[LayerProfileStats] = []
    etching_results = {}

    for i in range(n_layers):
        if i < len(preset.layers) and len(preset.layers) == n_layers:
            l_key = preset.layers[i].key
            l_label = preset.layers[i].label
            is_etch_target = preset.layers[i].etch_target
        else:
            l_key = f"layer_{i + 1}"
            l_label = (
                record.custom_layer_labels[i]
                if i < len(record.custom_layer_labels)
                else f"층 #{i + 1}"
            )
            is_etch_target = False

        d_px = np.maximum(0.0, u_mat[i + 1] - u_mat[i])
        t_raw = d_px * um_per_px
        t_corr = t_raw * cos_factor

        # Void subtraction along normal ray segment
        t_void = np.zeros_like(t_corr)
        if void_mask is not None:
            for j in range(len(s_px)):
                if not valid_s[j] or d_px[j] <= 0.5:
                    continue
                x0_r = cx_s[j] + u_mat[i, j] * nx[j]
                y0_r = cy_s[j] + u_mat[i, j] * ny[j]
                x1_r = cx_s[j] + u_mat[i + 1, j] * nx[j]
                y1_r = cy_s[j] + u_mat[i + 1, j] * ny[j]
                frac = _count_mask_along_segment(void_mask, x0_r, y0_r, x1_r, y1_r)
                t_void[j] = t_corr[j] * frac
        t_solid = np.maximum(0.0, t_corr - t_void)

        # Non-parallelism angle vs centerline (N12)
        c_ang = np.degrees(np.arctan2(ty, tx))
        b_ang = 0.5 * (np.degrees(np.arctan(bnd_slopes[i])) + np.degrees(np.arctan(bnd_slopes[i + 1])))
        ang_diff = np.abs(b_ang - c_ang)

        v_raw = t_raw[valid_s]
        v_corr = t_corr[valid_s]
        v_solid = t_solid[valid_s]
        v_void = t_void[valid_s]
        valid_width_um = float(valid_s.sum() * um_per_px)

        if len(v_corr) == 0:
            stats = LayerProfileStats(
                layer_key=l_key,
                layer_label=l_label,
                valid_width_um=0.0,
                raw_mean_um=0.0,
                raw_std_um=0.0,
                corr_mean_um=0.0,
                corr_std_um=0.0,
                solid_mean_um=0.0,
                solid_std_um=0.0,
                void_gap_mean_um=0.0,
                void_gap_max_um=0.0,
                non_parallel_deg=0.0,
            )
        else:
            stats = LayerProfileStats(
                layer_key=l_key,
                layer_label=l_label,
                valid_width_um=round(valid_width_um, 2),
                raw_mean_um=round(float(np.mean(v_raw)), 2),
                raw_std_um=round(float(np.std(v_raw)), 2),
                corr_mean_um=round(float(np.mean(v_corr)), 2),
                corr_std_um=round(float(np.std(v_corr)), 2),
                solid_mean_um=round(float(np.mean(v_solid)), 2),
                solid_std_um=round(float(np.std(v_solid)), 2),
                void_gap_mean_um=round(float(np.mean(v_void)), 2),
                void_gap_max_um=round(float(np.max(v_void)), 2),
                non_parallel_deg=round(float(np.mean(ang_diff[valid_s])), 2),
                s_um=[round(float(v), 2) for v in s_um],
                t_corr_um=[round(float(v), 2) for v in t_corr],
                t_solid_um=[round(float(v), 2) for v in t_solid],
            )
        layer_stats.append(stats)

        if is_etch_target and len(v_corr) > 10:
            altered_t = None
            if altered_mask is not None:
                altered_t = np.zeros_like(t_corr)
                for j in range(len(s_px)):
                    if not valid_s[j] or d_px[j] <= 0.5:
                        continue
                    x0_r = cx_s[j] + u_mat[i, j] * nx[j]
                    y0_r = cy_s[j] + u_mat[i, j] * ny[j]
                    x1_r = cx_s[j] + u_mat[i + 1, j] * nx[j]
                    y1_r = cy_s[j] + u_mat[i + 1, j] * ny[j]
                    altered_t[j] = t_corr[j] * _count_mask_along_segment(altered_mask, x0_r, y0_r, x1_r, y1_r)

            etch_res = analyze_cathode_etching(
                layer_key=l_key,
                layer_label=l_label,
                s_um=s_um,
                t_cathode_um=t_corr,
                valid_mask=valid_s,
                altered_t_um=altered_t,
                t0_spec_um=t0_spec_um,
            )
            etching_results[l_key] = etch_res

    record.layer_stats = layer_stats
    record.etching_results = etching_results
    total_d_raw = np.maximum(0.0, u_mat[-1] - u_mat[0]) * um_per_px
    if valid_s.any():
        record.total_thickness_raw_um = round(float(np.mean(total_d_raw[valid_s])), 2)
        record.total_thickness_corr_um = round(float(np.mean(total_d_raw[valid_s]) * cos_factor), 2)
    return record


def estimate_cutting_angle_reference(
    t_gauge_um: float,
    t_raw_mean_um: float,
    rel_err: float = 0.01,
) -> Dict:
    """Reference-only cutting-angle inverse calculator with error propagation (C4)."""
    if t_gauge_um <= 0 or t_raw_mean_um <= 0:
        return {
            "computable": False,
            "theta_deg": None,
            "error_deg": None,
            "message": "산출 불가 — 유효한 두께 값을 입력하세요.",
        }
    ratio = t_gauge_um / t_raw_mean_um
    if ratio > 1.0:
        return {
            "computable": False,
            "theta_deg": None,
            "error_deg": None,
            "message": "산출 불가 — 절단 압축 또는 측정 오차 범위 (실측 총두께 > 영상 겉보기 두께)",
        }
    theta_rad = math.acos(min(1.0, max(0.0, ratio)))
    theta_deg = math.degrees(theta_rad)
    sin_t = max(math.sin(theta_rad), 1e-3)
    err_rad = rel_err / sin_t
    err_deg = min(45.0, math.degrees(err_rad))
    return {
        "computable": True,
        "theta_deg": round(theta_deg, 2),
        "error_deg": round(err_deg, 2),
        "message": f"참고용 추정각: {theta_deg:.1f}° ± {err_deg:.1f}° (θ 입력란에 자동 적용되지 않음)",
    }
