import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app_config import CALIBRATION_PRESETS_PATH
from core.models import RectROI, ScaleInfo


def load_calibration_presets(path: Path = CALIBRATION_PRESETS_PATH) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def detect_scale_bar_and_badges(img_bgr: np.ndarray) -> Tuple[Optional[Dict], List[RectROI]]:
    """Detect Blue or White horizontal scale bar in bottom-right and top-left magnification badge."""
    h, w = img_bgr.shape[:2]
    auto_rois: List[RectROI] = []

    # 1. Top-left white magnification badge (OM_data_2 style: "배율:X300.0")
    badge_roi = img_bgr[0 : int(h * 0.06), 0 : int(w * 0.14)]
    white_badge = (badge_roi[:, :, 0] > 230) & (badge_roi[:, :, 1] > 230) & (badge_roi[:, :, 2] > 230)
    if white_badge.mean() > 0.15:
        ys, xs = np.where(white_badge)
        auto_rois.append(
            RectROI(
                x=float(xs.min()),
                y=float(ys.min()),
                w=float(xs.max() - xs.min() + 1),
                h=float(ys.max() - ys.min() + 1),
                kind="badge",
                label="배율 배지",
            )
        )

    # 2. Try Blue scale bar first (OM_data_1 style)
    bar_info = _detect_blue_bar(img_bgr)
    if bar_info is None:
        bar_info = _detect_white_bar(img_bgr)

    if bar_info is not None:
        # Register scale bar + text label box below it as exclusion ROI
        x0 = max(0.0, float(bar_info["x_start"] - 8))
        y0 = max(0.0, float(bar_info["y"] - 12))
        x1 = min(float(w), float(bar_info["x_end"] + 12))
        y1 = min(float(h), float(bar_info["y"] + int(h * 0.065)))
        auto_rois.append(
            RectROI(
                x=x0,
                y=y0,
                w=x1 - x0,
                h=y1 - y0,
                kind="scale_bar",
                label=f"스케일바 ({bar_info['theme']})",
            )
        )

    return bar_info, auto_rois


def _detect_blue_bar(img_bgr: np.ndarray) -> Optional[Dict]:
    h, w = img_bgr.shape[:2]
    y0, y1 = int(h * 0.89), int(h * 0.99)
    x0, x1 = int(w * 0.20), w
    roi = img_bgr[y0:y1, x0:x1]
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    mask = (b > 160) & (r < 75) & (g < 75)
    row_counts = mask.sum(axis=1)
    best_row = int(np.argmax(row_counts))
    if row_counts[best_row] < 30:
        return None
    xs = np.where(mask[best_row])[0]
    return {
        "theme": "blue",
        "y": y0 + best_row,
        "x_start": x0 + int(xs[0]),
        "x_end": x0 + int(xs[-1]),
        "length_px": int(xs[-1] - xs[0] + 1),
    }


def _detect_white_bar(img_bgr: np.ndarray) -> Optional[Dict]:
    h, w = img_bgr.shape[:2]
    y0, y1 = int(h * 0.86), int(h * 0.93)
    x0, x1 = int(w * 0.72), int(w * 0.995)
    roi = img_bgr[y0:y1, x0:x1]
    mask = (roi[:, :, 0] > 230) & (roi[:, :, 1] > 230) & (roi[:, :, 2] > 230)
    best_len = 0
    best_info = None
    for r_idx in range(mask.shape[0]):
        row = mask[r_idx]
        if row.sum() < 50:
            continue
        padded = np.concatenate(([False], row, [False]))
        diff = np.diff(padded.astype(int))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        if len(starts) == 0:
            continue
        lengths = ends - starts
        idx = int(np.argmax(lengths))
        run_len = int(lengths[idx])
        if run_len > best_len:
            # Verify it is a thin bar (not a tall white text box)
            mid_x = int((starts[idx] + ends[idx]) // 2)
            v_lo = max(0, r_idx - 8)
            v_hi = min(mask.shape[0], r_idx + 9)
            thickness = int(mask[v_lo:v_hi, mid_x].sum())
            if thickness <= 12:
                best_len = run_len
                best_info = (r_idx, int(starts[idx]), int(ends[idx] - 1))
    if best_info is None or best_len < 50:
        return None
    r_idx, sx, ex = best_info
    return {
        "theme": "white",
        "y": y0 + r_idx,
        "x_start": x0 + sx,
        "x_end": x0 + ex,
        "length_px": int(ex - sx + 1),
    }


def resolve_scale(
    img_bgr: np.ndarray,
    filename_mag: Optional[int],
    presets_cfg: Optional[Dict] = None,
) -> Tuple[ScaleInfo, List[RectROI]]:
    """Resolve µm/px from calibration presets + scale-bar cross-verification (N13)."""
    cfg = presets_cfg or load_calibration_presets()
    presets = cfg.get("presets", {})
    std_bars = cfg.get("standard_bar_lengths_um", [50.0, 100.0, 200.0, 250.0, 500.0, 1000.0, 2000.0])
    base_w = int(cfg.get("base_width_px", 2880))
    opt_const = float(cfg.get("optical_constant_mag_um_per_px", 102.85))

    h, w = img_bgr.shape[:2]
    bar_info, auto_rois = detect_scale_bar_and_badges(img_bgr)
    bar_px = bar_info["length_px"] if bar_info else None
    bar_theme = bar_info["theme"] if bar_info else None

    warnings: List[str] = []
    if abs(w - base_w) > 16:
        warnings.append(f"이미지 폭({w}px)이 기준 해상도({base_w}px)와 다름 — 크롭/리사이즈 여부 확인 및 수동 2점 보정 권장")

    # Lookup preset for filename magnification
    preset_key = f"x{filename_mag}" if filename_mag else None
    preset_entry = presets.get(preset_key) if preset_key else None

    if preset_entry is not None:
        preset_upx = float(preset_entry["um_per_px"])
        nom_bar_um = float(preset_entry["nominal_bar_um"])
        if bar_px is not None:
            # Check if bar_px matches preset_upx with ANY standard bar length (e.g. 100um or 200um at x200)
            best_bar_um = None
            best_rel_err = 999.0
            for cand_um in std_bars:
                implied_upx = cand_um / bar_px
                rel_err = abs(implied_upx - preset_upx) / preset_upx
                if rel_err < best_rel_err:
                    best_rel_err = rel_err
                    best_bar_um = cand_um
            if best_rel_err <= 0.04:
                return (
                    ScaleInfo(
                        um_per_px=preset_upx,
                        source="preset",
                        filename_mag=filename_mag,
                        detected_mag=filename_mag,
                        bar_theme=bar_theme,
                        bar_px=bar_px,
                        bar_um=best_bar_um,
                        scale_verified=len(warnings) == 0,
                        mismatch_warning="; ".join(warnings) if warnings else None,
                    ),
                    auto_rois,
                )
            # Otherwise check if bar_px matches a DIFFERENT preset's expected_bar_px
            matched_other = _match_preset_by_bar_px(bar_px, bar_theme, presets)
            if matched_other is not None:
                o_mag = int(matched_other["magnification"])
                warnings.append(
                    f"파일명 배율(x{filename_mag})과 스케일바 길이({bar_px}px) 불일치 — "
                    f"스케일바 기준 x{o_mag}({matched_other['um_per_px']:.4f} µm/px) 추정"
                )
                return (
                    ScaleInfo(
                        um_per_px=float(matched_other["um_per_px"]),
                        source="scale_bar",
                        filename_mag=filename_mag,
                        detected_mag=o_mag,
                        bar_theme=bar_theme,
                        bar_px=bar_px,
                        bar_um=float(matched_other["nominal_bar_um"]),
                        scale_verified=False,
                        mismatch_warning="; ".join(warnings),
                    ),
                    auto_rois,
                )
            warnings.append(f"스케일바 길이({bar_px}px)가 x{filename_mag} 보정표와 불일치 — 수동 2점 보정 권장")
        return (
            ScaleInfo(
                um_per_px=preset_upx,
                source="preset",
                filename_mag=filename_mag,
                detected_mag=filename_mag,
                bar_theme=bar_theme,
                bar_px=bar_px,
                bar_um=nom_bar_um,
                scale_verified=len(warnings) == 0,
                mismatch_warning="; ".join(warnings) if warnings else None,
            ),
            auto_rois,
        )

    # No matching filename_mag -> try matching by scale bar length
    if bar_px is not None:
        matched = _match_preset_by_bar_px(bar_px, bar_theme, presets)
        if matched is not None:
            return (
                ScaleInfo(
                    um_per_px=float(matched["um_per_px"]),
                    source="scale_bar",
                    filename_mag=filename_mag,
                    detected_mag=int(matched["magnification"]),
                    bar_theme=bar_theme,
                    bar_px=bar_px,
                    bar_um=float(matched["nominal_bar_um"]),
                    scale_verified=len(warnings) == 0,
                    mismatch_warning="; ".join(warnings) if warnings else None,
                ),
                auto_rois,
            )

    # Fallback using optical constant if filename_mag exists, else default 0.3425 (x300)
    fallback_upx = (opt_const / filename_mag) if filename_mag else 0.3425
    warnings.append("보정표 자동 매칭 실패 — 기본 스케일 적용됨(수동 2점 보정 필요)")
    return (
        ScaleInfo(
            um_per_px=round(fallback_upx, 6),
            source="fallback",
            filename_mag=filename_mag,
            detected_mag=filename_mag,
            bar_theme=bar_theme,
            bar_px=bar_px,
            scale_verified=False,
            mismatch_warning="; ".join(warnings),
        ),
        auto_rois,
    )


def _match_preset_by_bar_px(bar_px: int, bar_theme: Optional[str], presets: Dict) -> Optional[Dict]:
    best_entry = None
    best_err = 0.045
    for entry in presets.values():
        exp_px = float(entry.get("expected_bar_px", 0))
        if exp_px <= 0:
            continue
        rel_err = abs(bar_px - exp_px) / exp_px
        # Slight preference for matching theme
        if bar_theme and entry.get("theme") == bar_theme:
            rel_err -= 0.005
        if rel_err < best_err:
            best_err = rel_err
            best_entry = entry
    return best_entry


def calibrate_two_points(p1: Tuple[float, float], p2: Tuple[float, float], length_um: float) -> ScaleInfo:
    dist_px = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if dist_px <= 1e-3 or length_um <= 0:
        raise ValueError("두 점 사이의 거리와 실제 길이는 0보다 커야 합니다.")
    return ScaleInfo(
        um_per_px=round(length_um / dist_px, 6),
        source="manual_2pt",
        bar_px=int(round(dist_px)),
        bar_um=float(length_um),
        scale_verified=True,
        mismatch_warning=None,
    )
