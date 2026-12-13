from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from app_config import STANDARD_BICELL_REPORT_SLOTS
from core.models import ImageAnalysisRecord


def _extract_slot_metrics(rec: ImageAnalysisRecord) -> Dict[str, Tuple[float, float, float, float]]:
    """Map a bicell / partial-U / partial-L record to standard 9 report slots:
    slot_key -> (valid_width_um, corr_mean_um, corr_std_um, solid_mean_um).
    """
    out: Dict[str, Tuple[float, float, float, float]] = {}
    if rec.preset_id in {"multicell_stacked", "partial_unknown"} or rec.position_tag == "unknown":
        return out

    for st in rec.layer_stats:
        if st.valid_width_um <= 0:
            continue
        if st.layer_key in {"upper_cathode", "lower_cathode"} and st.layer_key in rec.etching_results:
            er = rec.etching_results[st.layer_key]
            if er.intact_width_um > 0:
                out[f"{st.layer_key}_intact"] = (
                    er.intact_width_um,
                    er.intact_mean_um,
                    er.intact_std_um,
                    st.solid_mean_um,
                )
            if er.etched_width_um > 0 and er.etched_mean_um is not None:
                out[f"{st.layer_key}_etched"] = (
                    er.etched_width_um,
                    er.etched_mean_um,
                    er.etched_std_um or 0.0,
                    st.solid_mean_um,
                )
        else:
            out[st.layer_key] = (st.valid_width_um, st.corr_mean_um, st.corr_std_um, st.solid_mean_um)
    return out


def aggregate_batches(records: List[ImageAnalysisRecord]) -> List[Dict]:
    """2-stage width-weighted batch statistics (M9) with U/L/unknown & multi-cell isolation (M10, C5)."""
    by_batch: Dict[str, List[ImageAnalysisRecord]] = defaultdict(list)
    for r in records:
        if r.include_in_batch and r.is_cross_section:
            by_batch[r.batch_id].append(r)

    summaries: List[Dict] = []
    for batch_id, recs in sorted(by_batch.items()):
        cell_ids = sorted(set(r.cell_id for r in recs))
        n_cells = len(cell_ids)
        n_images = len(recs)
        n_multicell = sum(1 for r in recs if r.preset_id == "multicell_stacked")
        n_unknown = sum(1 for r in recs if r.preset_id == "partial_unknown" or r.position_tag == "unknown")

        modes = sorted(set(r.mounting_mode for r in recs))
        thetas = sorted(set(r.theta_deg for r in recs))

        slot_data: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
        all_lods: List[float] = []
        all_max_etch_depth: List[float] = []
        all_max_etch_rate: List[float] = []
        total_valid_width = 0.0

        for r in recs:
            if r.layer_stats:
                total_valid_width += max((s.valid_width_um for s in r.layer_stats), default=0.0)
            slots = _extract_slot_metrics(r)
            for sk, vals in slots.items():
                slot_data[sk].append(vals)
            for er in r.etching_results.values():
                if er.lod_um > 0:
                    all_lods.append(er.lod_um)
                for g in er.grooves:
                    all_max_etch_depth.append(g.max_depth_um)
                    all_max_etch_rate.append(g.max_rate_pct)

        slot_summary: Dict[str, Dict] = {}
        for sk, slabel in STANDARD_BICELL_REPORT_SLOTS:
            items = slot_data.get(sk, [])
            if not items:
                slot_summary[sk] = {
                    "label": slabel,
                    "n_images": 0,
                    "total_width_um": 0.0,
                    "weighted_mean_um": None,
                    "location_std_um": None,
                    "within_std_mean_um": None,
                    "solid_weighted_mean_um": None,
                }
                continue
            ws = np.array([x[0] for x in items], dtype=np.float64)
            means = np.array([x[1] for x in items], dtype=np.float64)
            w_stds = np.array([x[2] for x in items], dtype=np.float64)
            solids = np.array([x[3] for x in items], dtype=np.float64)

            w_sum = float(ws.sum())
            w_mean = float(np.sum(ws * means) / (w_sum + 1e-12))
            solid_w_mean = float(np.sum(ws * solids) / (w_sum + 1e-12))
            within_mean = float(np.sum(ws * w_stds) / (w_sum + 1e-12))
            loc_std = float(np.std(means, ddof=1)) if len(means) > 1 else 0.0

            slot_summary[sk] = {
                "label": slabel,
                "n_images": len(items),
                "total_width_um": round(w_sum, 2),
                "weighted_mean_um": round(w_mean, 2),
                "location_std_um": round(loc_std, 2),
                "within_std_mean_um": round(within_mean, 2),
                "solid_weighted_mean_um": round(solid_w_mean, 2),
            }

        note = (
            f"배치당 셀 수 N_cell={n_cells} (이미지 {n_images}장): 표준편차는 시편(셀) 간 편차가 아닌 "
            "'동일 셀 단면 내 위치(이미지) 간 표준편차'입니다."
            if n_cells == 1
            else f"배치당 셀 수 N_cell={n_cells}, 총 이미지 {n_images}장 (측정 폭 가중 평균 적용)."
        )
        if n_unknown > 0:
            note += f" [상·하부 미상 고배율 {n_unknown}장 별도 분리]"
        if n_multicell > 0:
            note += f" [다층 적층 셀 {n_multicell}장은 Sheet 4에 별도 집계]"

        summaries.append(
            {
                "batch_id": batch_id,
                "n_cells": n_cells,
                "n_images": n_images,
                "n_unknown": n_unknown,
                "n_multicell": n_multicell,
                "total_valid_width_um": round(total_valid_width, 2),
                "mounting_modes": "/".join(modes),
                "theta_deg": "/".join(f"{t:.1f}°" for t in thetas),
                "slots": slot_summary,
                "mean_lod_um": round(float(np.mean(all_lods)), 2) if all_lods else None,
                "max_etch_depth_um": round(float(np.max(all_max_etch_depth)), 2) if all_max_etch_depth else 0.0,
                "max_etch_rate_pct": round(float(np.max(all_max_etch_rate)), 2) if all_max_etch_rate else 0.0,
                "stat_note": note,
            }
        )
    return summaries


def evaluate_manual_agreement(auto_values: List[float], manual_values: List[float]) -> Dict:
    """Compute Bias, SD of differences, 95% Bland-Altman LoA, MAE, and MAPE (N19)."""
    if len(auto_values) != len(manual_values) or len(auto_values) == 0:
        return {"valid": False, "message": "비교할 자동/수작업 측정값 쌍이 필요합니다."}
    a = np.asarray(auto_values, dtype=np.float64)
    m = np.asarray(manual_values, dtype=np.float64)
    diff = a - m
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    loa_lo = bias - 1.96 * sd
    loa_hi = bias + 1.96 * sd
    mae = float(np.mean(np.abs(diff)))
    mape = float(np.mean(np.abs(diff) / np.maximum(np.abs(m), 1e-6)) * 100.0)
    return {
        "valid": True,
        "n": len(diff),
        "bias_um": round(bias, 3),
        "sd_diff_um": round(sd, 3),
        "loa_lower_um": round(loa_lo, 3),
        "loa_upper_um": round(loa_hi, 3),
        "mae_um": round(mae, 3),
        "mape_pct": round(mape, 2),
        "means": ((a + m) * 0.5).tolist(),
        "diffs": diff.tolist(),
    }
