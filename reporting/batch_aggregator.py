from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from app_config import STANDARD_BICELL_REPORT_SLOTS
from core.models import ImageAnalysisRecord


def _extract_slot_metrics(rec: ImageAnalysisRecord) -> Dict[str, List[Tuple[float, float, float, float]]]:
    """Map a symmetric bicell / partial section record to 5 unified report slots:
    slot_key -> list of (valid_width_um, corr_mean_um, corr_std_um, solid_mean_um).
    """
    out: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
    if rec.preset_id == "multicell_stacked":
        return out

    for st in rec.layer_stats:
        if st.valid_width_um <= 0:
            continue
        if st.layer_key in {"upper_cathode", "lower_cathode", "unknown_outer"}:
            if st.layer_key in rec.etching_results:
                er = rec.etching_results[st.layer_key]
                if er.intact_width_um > 0:
                    out["cathode_intact"].append((
                        er.intact_width_um,
                        er.intact_mean_um,
                        er.intact_std_um,
                        st.solid_mean_um,
                    ))
                if er.etched_width_um > 0 and er.etched_mean_um is not None:
                    out["cathode_etched"].append((
                        er.etched_width_um,
                        er.etched_mean_um,
                        er.etched_std_um or 0.0,
                        st.solid_mean_um,
                    ))
            else:
                out["cathode_intact"].append((st.valid_width_um, st.corr_mean_um, st.corr_std_um, st.solid_mean_um))
        elif st.layer_key in {"upper_se", "lower_se", "unknown_se"}:
            out["se"].append((st.valid_width_um, st.corr_mean_um, st.corr_std_um, st.solid_mean_um))
        elif st.layer_key in {"upper_anode", "lower_anode", "unknown_inner"}:
            out["anode"].append((st.valid_width_um, st.corr_mean_um, st.corr_std_um, st.solid_mean_um))
        elif st.layer_key == "center_cc":
            out["center_cc"].append((st.valid_width_um, st.corr_mean_um, st.corr_std_um, st.solid_mean_um))
    return out


def aggregate_batches(records: List[ImageAnalysisRecord]) -> List[Dict]:
    """2-stage width-weighted batch statistics with symmetric bicell upper/lower pooling."""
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
        n_partial = sum(1 for r in recs if r.preset_id.startswith("partial_"))
        n_unknown = 0

        modes = sorted(set(r.mounting_mode for r in recs))
        thetas = sorted(set(r.theta_deg for r in recs))

        slot_data: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
        slot_img_counts: Dict[str, int] = defaultdict(int)
        all_lods: List[float] = []
        all_max_etch_depth: List[float] = []
        all_max_etch_rate: List[float] = []
        total_valid_width = 0.0

        for r in recs:
            if r.layer_stats:
                total_valid_width += max((s.valid_width_um for s in r.layer_stats), default=0.0)
            slots = _extract_slot_metrics(r)
            for sk, band_list in slots.items():
                if band_list:
                    slot_data[sk].extend(band_list)
                    slot_img_counts[sk] += 1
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
                    "n_bands": 0,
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
                "n_images": slot_img_counts[sk],
                "n_bands": len(items),
                "total_width_um": round(w_sum, 2),
                "weighted_mean_um": round(w_mean, 2),
                "location_std_um": round(loc_std, 2),
                "within_std_mean_um": round(within_mean, 2),
                "solid_weighted_mean_um": round(solid_w_mean, 2),
            }

        note = (
            f"배치당 셀 수 N_cell={n_cells} (이미지 {n_images}장): 대칭 바이셀 상·하부 통합 집계 적용 "
            "(표준편차는 시편 간 편차가 아닌 '동일 셀 단면 내 위치·층 간 표준편차'입니다)."
            if n_cells == 1
            else f"배치당 셀 수 N_cell={n_cells}, 총 이미지 {n_images}장: 대칭 바이셀 상·하부 통합 및 측정 폭 가중 평균 적용."
        )
        if n_partial > 0:
            note += f" [고배율 부분 단면 {n_partial}장 대칭 통합 반영]"
        if n_multicell > 0:
            note += f" [다층 적층 셀 {n_multicell}장은 Sheet 4에 별도 집계]"

        summaries.append(
            {
                "batch_id": batch_id,
                "n_cells": n_cells,
                "n_images": n_images,
                "n_partial": n_partial,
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
