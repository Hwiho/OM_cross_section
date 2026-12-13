from typing import Dict, List

import cv2
import numpy as np

from app_config import (
    FOCUS_LOW_MAG_MAX,
    FOCUS_MODE_B_RATIO_THRESHOLD,
    NON_PARALLEL_WARN_DEG,
    SE_SYMMETRY_WARN_PCT,
    SYMMETRY_WARN_PCT,
)
from core.models import ImageAnalysisRecord, QCReport


def evaluate_qc(
    img_bgr: np.ndarray,
    record: ImageAnalysisRecord,
    symmetry_warn_pct: float = SYMMETRY_WARN_PCT,
    se_symmetry_warn_pct: float = SE_SYMMETRY_WARN_PCT,
) -> QCReport:
    """Evaluate focus gradient (C2), upper/lower symmetry (N18), non-parallelism (N12), scale & annotations."""
    warnings: List[str] = []

    if record.scale and record.scale.mismatch_warning:
        warnings.append(f"스케일 경고: {record.scale.mismatch_warning}")

    # 1. Focus sharpness gradient -> Mode A vs B recommendation (C2)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    crop = gray[int(h * 0.06) : int(h * 0.87), int(w * 0.15) : int(w * 0.85)]
    lap = cv2.Laplacian(crop, cv2.CV_64F, ksize=3)
    bh = max(1, crop.shape[0] // 5)
    bvars = [float(lap[i * bh : (i + 1) * bh, :].var()) for i in range(5)]
    center_var = bvars[2]
    outer_var = 0.5 * (bvars[0] + bvars[4])
    focus_ratio = round(center_var / (outer_var + 1e-6), 3)

    mag = (record.scale.detected_mag or record.scale.filename_mag) if record.scale else None
    if mag is not None and mag > FOCUS_LOW_MAG_MAX:
        rec_mode = "A"
        focus_note = f"고배율(x{mag}) 얕은 피사계 심도(DOF) 구간 — 초점 구배({focus_ratio:.2f})에 의한 모드 B 자동 전환 억제"
    elif focus_ratio > FOCUS_MODE_B_RATIO_THRESHOLD:
        rec_mode = "B"
        focus_note = f"위·아래 초점 흐림 감지(중앙/외곽={focus_ratio:.2f}) — 거치 모드 B(무보정) 추천"
    else:
        rec_mode = "A"
        focus_note = f"전면 초점 균일(중앙/외곽={focus_ratio:.2f}) — 거치 모드 A(×cos θ) 추천"

    # 2. Non-parallelism & delamination checks (N12)
    stats_by_key = {s.layer_key: s for s in record.layer_stats}
    for s in record.layer_stats:
        if s.non_parallel_deg > NON_PARALLEL_WARN_DEG:
            warnings.append(f"비평행 경고({s.layer_label}): 중심선 대비 {s.non_parallel_deg:.1f}° 편차")
        if s.void_gap_max_um > 0:
            warnings.append(f"박리/공극 감지({s.layer_label}): 최대 {s.void_gap_max_um:.1f} µm")

    # 3. Upper/Lower symmetry QC (N18)
    sym_pct: Dict[str, float] = {}
    pairs = [
        ("se", "upper_se", "lower_se", se_symmetry_warn_pct, "고체전해질(SE)"),
        ("anode", "upper_anode", "lower_anode", symmetry_warn_pct, "음극"),
        ("cathode", "upper_cathode", "lower_cathode", symmetry_warn_pct, "비식각 양극"),
    ]
    for p_key, u_key, l_key, thresh, label in pairs:
        if u_key in stats_by_key and l_key in stats_by_key:
            # For cathode, compare intact non-etched means if available
            if p_key == "cathode" and u_key in record.etching_results and l_key in record.etching_results:
                u_val = record.etching_results[u_key].intact_mean_um
                l_val = record.etching_results[l_key].intact_mean_um
            else:
                u_val = stats_by_key[u_key].corr_mean_um
                l_val = stats_by_key[l_key].corr_mean_um
            if u_val > 0 and l_val > 0:
                asym = abs(u_val - l_val) / (0.5 * (u_val + l_val)) * 100.0
                sym_pct[p_key] = round(asym, 2)
                if asym > thresh:
                    warnings.append(f"상·하부 비대칭 경고({label}): {asym:.1f}% > {thresh:.0f}%")

    qc = QCReport(
        recommended_mode=rec_mode,
        focus_ratio=focus_ratio,
        focus_note=focus_note,
        warnings=warnings,
        symmetry_pct=sym_pct,
    )
    record.qc = qc
    return qc
