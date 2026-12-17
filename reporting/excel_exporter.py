import csv
from pathlib import Path
from typing import Dict, List

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

from app_config import STANDARD_BICELL_REPORT_SLOTS
from core.models import ImageAnalysisRecord
from reporting.batch_aggregator import aggregate_batches

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
SUB_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")


def _style_header(ws, row_idx: int = 1) -> None:
    for cell in ws[row_idx]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row_idx].height = 26


def _autofit_columns(ws) -> None:
    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter
        for cell in col:
            val = str(cell.value or "")
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 42)


def export_excel_report(records: List[ImageAnalysisRecord], out_xlsx: str | Path) -> Path:
    """Export 3-sheet (+ Sheet 4 for multi-cell if present) integrated Excel report."""
    out_path = Path(out_xlsx)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wb = openpyxl.Workbook()

    # ------------------------------------------------------------------
    # [Sheet 1] 배치별_요약비교
    # ------------------------------------------------------------------
    ws1 = wb.active
    ws1.title = "배치별_요약비교"
    s1_headers = [
        "배치명",
        "셀 수(N_cell)",
        "유효 이미지 수",
        "총 유효 측정폭(µm)",
        "거치 모드",
        "절단각 θ",
    ]
    for _, slabel in STANDARD_BICELL_REPORT_SLOTS:
        s1_headers.extend([
            f"{slabel} 가중평균±위치SD(µm)",
            f"{slabel} 단면내균일도(µm)",
        ])
    s1_headers.extend(["평균 LOD(µm)", "최대 식각깊이(µm)", "최대 식각률(%)", "통계 해석 주석"])
    ws1.append(s1_headers)
    _style_header(ws1)

    batch_summaries = aggregate_batches(records)
    for b in batch_summaries:
        row = [
            b["batch_id"],
            b["n_cells"],
            b["n_images"],
            b["total_valid_width_um"],
            b["mounting_modes"],
            b["theta_deg"],
        ]
        for sk, _ in STANDARD_BICELL_REPORT_SLOTS:
            sd = b["slots"][sk]
            if sd["weighted_mean_um"] is None:
                row.extend(["-", "-"])
            else:
                row.extend([
                    f"{sd['weighted_mean_um']:.2f} ± {sd['location_std_um']:.2f}",
                    sd["within_std_mean_um"],
                ])
        row.extend([
            b["mean_lod_um"] if b["mean_lod_um"] is not None else "-",
            b["max_etch_depth_um"],
            b["max_etch_rate_pct"],
            b["stat_note"],
        ])
        ws1.append(row)
    _autofit_columns(ws1)

    # ------------------------------------------------------------------
    # [Sheet 2] 개별이미지_상세측정
    # ------------------------------------------------------------------
    ws2 = wb.create_sheet(title="개별이미지_상세측정")
    s2_headers = [
        "배치명",
        "Cell_ID",
        "파일명",
        "집계포함",
        "구조프리셋",
        "상/하부구분",
        "배율",
        "스케일(µm/px)",
        "거치모드",
        "절단각(°)",
        "기울기(°)",
        "총두께_미보정(µm)",
        "총두께_보정(µm)",
        "상부양극(µm)",
        "상부SE(µm)",
        "상부음극(µm)",
        "중심집전체(µm)",
        "하부음극(µm)",
        "하부SE(µm)",
        "하부양극(µm)",
        "최대박리간격(µm)",
        "평균LOD(µm)",
        "QC 경고 사유",
    ]
    ws2.append(s2_headers)
    _style_header(ws2)

    for r in records:
        st_map = {s.layer_key: s for s in r.layer_stats}
        def fmt_layer(k: str, fallback_k: str | None = None) -> str:
            s = st_map.get(k) or (st_map.get(fallback_k) if fallback_k else None)
            if s is None:
                return "-"
            return f"{s.corr_mean_um:.2f} ± {s.corr_std_um:.2f}"

        max_void = max((s.void_gap_max_um for s in r.layer_stats), default=0.0)
        lods = [er.lod_um for er in r.etching_results.values() if er.lod_um > 0]
        mean_lod = round(sum(lods) / len(lods), 2) if lods else "-"
        mag = (r.scale.detected_mag or r.scale.filename_mag) if r.scale else "-"
        upx = round(r.scale.um_per_px, 5) if r.scale else "-"
        ws2.append([
            r.batch_id,
            r.cell_id,
            r.filename,
            "포함" if (r.include_in_batch and r.is_cross_section) else "제외",
            r.preset_id,
            r.position_tag,
            f"x{mag}" if isinstance(mag, int) else mag,
            upx,
            r.mounting_mode,
            r.theta_deg,
            r.tilt_deg,
            r.total_thickness_raw_um,
            r.total_thickness_corr_um,
            fmt_layer("upper_cathode", "unknown_outer"),
            fmt_layer("upper_se", "unknown_se"),
            fmt_layer("upper_anode", "unknown_inner"),
            fmt_layer("center_cc"),
            fmt_layer("lower_anode"),
            fmt_layer("lower_se"),
            fmt_layer("lower_cathode"),
            round(max_void, 2),
            mean_lod,
            " | ".join(r.qc.warnings) if r.qc.warnings else "정상",
        ])
    _autofit_columns(ws2)

    # ------------------------------------------------------------------
    # [Sheet 3] 개별_식각홈_상세
    # ------------------------------------------------------------------
    ws3 = wb.create_sheet(title="개별_식각홈_상세")
    s3_headers = [
        "배치명",
        "파일명",
        "대상층",
        "홈번호",
        "시작위치(µm)",
        "종료위치(µm)",
        "식각폭(µm)",
        "폭비율(%)",
        "어깨기준T0(µm)",
        "최대깊이(µm)",
        "최대식각률(%)",
        "바닥평균깊이(µm)",
        "바닥평균식각률(%)",
        "최소잔여두께(µm)",
        "LOD(µm)",
        "LOD초과판정",
        "변질부두께(µm)",
        "변질포함식각률(%)",
    ]
    ws3.append(s3_headers)
    _style_header(ws3)

    for r in records:
        if not (r.include_in_batch and r.is_cross_section):
            continue
        for er in r.etching_results.values():
            for g in er.grooves:
                ws3.append([
                    r.batch_id,
                    r.filename,
                    g.layer_label,
                    f"Groove #{g.groove_index}",
                    g.start_um,
                    g.end_um,
                    g.width_um,
                    g.width_ratio_pct,
                    g.t0_baseline_um,
                    g.max_depth_um,
                    g.max_rate_pct,
                    g.bottom_mean_depth_um,
                    g.bottom_mean_rate_pct,
                    g.min_remaining_um,
                    g.lod_um,
                    "유효" if g.above_lod else "LOD 이하",
                    g.altered_mean_um if g.altered_mean_um is not None else "-",
                    g.eff_rate_pct if g.eff_rate_pct is not None else "-",
                ])
    _autofit_columns(ws3)

    # ------------------------------------------------------------------
    # [Sheet 4] 다층셀_층별상세 (only when multi-cell records exist, C5)
    # ------------------------------------------------------------------
    multicell_recs = [r for r in records if r.preset_id == "multicell_stacked" and r.is_cross_section]
    if multicell_recs:
        ws4 = wb.create_sheet(title="다층셀_층별상세")
        ws4.append([
            "배치명", "파일명", "층순번", "층명", "유효폭(µm)",
            "보정평균(µm)", "단면내SD(µm)", "미보정평균(µm)", "공극제외평균(µm)", "비평행각도(°)",
        ])
        _style_header(ws4)
        for r in multicell_recs:
            for idx, st in enumerate(r.layer_stats, start=1):
                ws4.append([
                    r.batch_id, r.filename, idx, st.layer_label, st.valid_width_um,
                    st.corr_mean_um, st.corr_std_um, st.raw_mean_um, st.solid_mean_um, st.non_parallel_deg,
                ])
        _autofit_columns(ws4)

    wb.save(str(out_path))
    return out_path


def export_profile_csv(record: ImageAnalysisRecord, out_csv: str | Path) -> Path:
    """Export continuous arc-length profile CSV for a single image."""
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not record.layer_stats:
        out_path.write_text("s_um\n", encoding="utf-8-sig")
        return out_path

    ref_s = record.layer_stats[0].s_um
    headers = ["s_um"]
    for st in record.layer_stats:
        headers.append(f"{st.layer_label}_경계간_um")
        headers.append(f"{st.layer_label}_공극제외_um")

    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for idx, s_val in enumerate(ref_s):
            row = [s_val]
            for st in record.layer_stats:
                row.append(st.t_corr_um[idx] if idx < len(st.t_corr_um) else "")
                row.append(st.t_solid_um[idx] if idx < len(st.t_solid_um) else "")
            writer.writerow(row)
    return out_path
