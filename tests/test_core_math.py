import math
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from core.etching_analyzer import analyze_cathode_etching
from core.models import BoundarySpline, ImageAnalysisRecord, ScaleInfo
from core.profile_analyzer import analyze_profiles, estimate_cutting_angle_reference
from reporting.batch_aggregator import aggregate_batches, evaluate_manual_agreement
from reporting.excel_exporter import export_excel_report


@pytest.mark.parametrize("tilt_deg", [0.0, 10.0, 20.0])
def test_synthetic_tilted_normal_thickness_subpixel(tilt_deg: float):
    """Phase 1 Gate: normal ray-casting error must be < 0.5 px on 0~20 deg tilted 7-layer stack."""
    w, h = 1000, 800
    true_normal_px = [60.0, 40.0, 35.0, 10.0, 35.0, 40.0, 60.0]
    rad = math.radians(tilt_deg)
    slope = math.tan(rad)
    # Vertical spacing dy = d_normal / cos(tilt)
    dy_list = [d / math.cos(rad) for d in true_normal_px]

    ctrl_xs = np.linspace(0.0, w - 1.0, 17)
    y0_center = 200.0
    cum_dy = np.concatenate(([0.0], np.cumsum(dy_list)))

    splines = []
    for k in range(8):
        ys = y0_center + cum_dy[k] + slope * (ctrl_xs - w / 2.0)
        splines.append(BoundarySpline(name=f"B{k + 1}", control_points=list(zip(ctrl_xs.tolist(), ys.tolist()))))

    rec = ImageAnalysisRecord(
        file_path="synth.jpg",
        filename="synth.jpg",
        batch_id="SynthBatch",
        width=w,
        height=h,
        preset_id="bicell_7layer",
        mounting_mode="B",  # no cos theta scaling so we check pure geometry in px (um_per_px=1.0)
        active_x_start=100.0,
        active_x_end=900.0,
        scale=ScaleInfo(um_per_px=1.0),
        boundaries=splines,
    )
    analyze_profiles(rec)
    assert len(rec.layer_stats) == 7
    for st, expected_px in zip(rec.layer_stats, true_normal_px):
        assert abs(st.corr_mean_um - expected_px) < 0.5, f"tilt={tilt_deg}: got {st.corr_mean_um}, expected {expected_px}"


def test_mounting_mode_a_vs_b_and_c4_inverse_angle():
    """Verify Mode A (x cos theta) vs Mode B and C4 reference inverse angle calculator."""
    w, h = 600, 400
    ctrl_xs = np.linspace(0.0, w - 1.0, 9)
    splines = [
        BoundarySpline(name="B1", control_points=[(float(x), 100.0) for x in ctrl_xs]),
        BoundarySpline(name="B2", control_points=[(float(x), 200.0) for x in ctrl_xs]),
    ]
    rec_a = ImageAnalysisRecord(
        file_path="a.jpg", filename="a.jpg", batch_id="B1", width=w, height=h,
        preset_id="multicell_stacked", mounting_mode="A", theta_deg=10.0,
        active_x_start=50.0, active_x_end=550.0, scale=ScaleInfo(um_per_px=1.0), boundaries=splines,
    )
    analyze_profiles(rec_a)
    assert abs(rec_a.layer_stats[0].raw_mean_um - 100.0) < 0.1
    assert abs(rec_a.layer_stats[0].corr_mean_um - 100.0 * math.cos(math.radians(10.0))) < 0.1

    rec_b = ImageAnalysisRecord(
        file_path="b.jpg", filename="b.jpg", batch_id="B1", width=w, height=h,
        preset_id="multicell_stacked", mounting_mode="B", theta_deg=10.0,
        active_x_start=50.0, active_x_end=550.0, scale=ScaleInfo(um_per_px=1.0), boundaries=splines,
    )
    analyze_profiles(rec_b)
    assert abs(rec_b.layer_stats[0].corr_mean_um - 100.0) < 0.1

    # C4 inverse angle calculator
    t_raw = 300.0
    t_gauge = t_raw * math.cos(math.radians(10.0))
    inv = estimate_cutting_angle_reference(t_gauge, t_raw, rel_err=0.01)
    assert inv["computable"] is True
    assert abs(inv["theta_deg"] - 10.0) < 0.05
    assert 3.0 <= inv["error_deg"] <= 3.6  # ~3.3 deg at 10 deg, 1% error

    inv_bad = estimate_cutting_angle_reference(305.0, 300.0)
    assert inv_bad["computable"] is False
    assert "산출 불가" in inv_bad["message"]


def test_etching_shoulder_interpolation_and_lod():
    """M8: sloped coating with 20 um groove + 1.5 um noise ripple -> detects groove, rejects noise."""
    rng = np.random.default_rng(42)
    s_um = np.linspace(0.0, 500.0, 500)
    # Sloped intact coating from 70 um to 80 um + 0.8 um noise (LOD ~ 1.6 um)
    t_true = 70.0 + 0.02 * s_um + rng.normal(0.0, 0.8, size=len(s_um))
    # Add 20 um etched groove between 200 and 280 um
    groove_mask = (s_um >= 200.0) & (s_um <= 280.0)
    t_true[groove_mask] -= 20.0

    valid = np.ones(len(s_um), dtype=bool)
    res = analyze_cathode_etching("upper_cathode", "상부 양극", s_um, t_true, valid)
    assert len(res.grooves) == 1
    g = res.grooves[0]
    assert 17.0 <= g.bottom_mean_depth_um <= 23.0
    assert 70.0 <= g.width_um <= 90.0
    assert g.above_lod is True
    assert res.lod_um < 3.5


def test_width_weighted_batch_and_multicell_excel(tmp_path: Path):
    """Symmetric bicell pooling (upper/lower & partial), orientation-free etching, and 4-sheet Excel export (C5)."""
    from core.models import EtchingLayerResult, LayerProfileStats

    def make_bicell(fn: str, w_um: float, u_se: float, l_se: float, etch_side: str):
        r = ImageAnalysisRecord(
            file_path=fn, filename=fn, batch_id="LotA", preset_id="bicell_7layer", position_tag="full",
            scale=ScaleInfo(um_per_px=0.3425), is_cross_section=True, include_in_batch=True,
        )
        r.layer_stats = [
            LayerProfileStats("upper_cathode", "상부 양극", w_um, 70.0, 1.0, 70.0, 1.0, 70.0, 1.0, 0.0, 0.0, 0.2),
            LayerProfileStats("upper_se", "상부 SE", w_um, u_se, 1.0, u_se, 1.0, u_se, 1.0, 0.0, 0.0, 0.2),
            LayerProfileStats("lower_se", "하부 SE", w_um, l_se, 1.0, l_se, 1.0, l_se, 1.0, 0.0, 0.0, 0.2),
            LayerProfileStats("lower_cathode", "하부 양극", w_um, 70.0, 1.0, 70.0, 1.0, 70.0, 1.0, 0.0, 0.0, 0.2),
        ]
        if etch_side == "upper":
            r.etching_results["upper_cathode"] = EtchingLayerResult(
                "upper_cathode", "상부 양극", 74.0, 1.0, 2.0, 2.7, 74.0, 1.0, 600.0,
                etched_mean_um=45.0, etched_std_um=1.5, etched_width_um=200.0,
            )
            r.etching_results["lower_cathode"] = EtchingLayerResult(
                "lower_cathode", "하부 양극", 74.0, 1.0, 2.0, 2.7, 74.0, 1.0, w_um,
            )
        else:
            r.etching_results["upper_cathode"] = EtchingLayerResult(
                "upper_cathode", "상부 양극", 72.0, 1.0, 2.0, 2.8, 72.0, 1.0, w_um,
            )
            r.etching_results["lower_cathode"] = EtchingLayerResult(
                "lower_cathode", "하부 양극", 72.0, 1.0, 2.0, 2.8, 72.0, 1.0, 150.0,
                etched_mean_um=40.0, etched_std_um=1.2, etched_width_um=50.0,
            )
        return r

    r1 = make_bicell("img1.jpg", 800.0, u_se=40.0, l_se=42.0, etch_side="upper")
    r2 = make_bicell("img2.jpg", 200.0, u_se=30.0, l_se=32.0, etch_side="lower")

    r_partial = ImageAnalysisRecord(
        file_path="img3.jpg", filename="img3.jpg", batch_id="LotA", preset_id="partial_unknown", position_tag="unknown",
        scale=ScaleInfo(um_per_px=0.3425), is_cross_section=True, include_in_batch=True,
        layer_stats=[LayerProfileStats("unknown_se", "고체전해질 SE", 400.0, 36.0, 1.0, 36.0, 1.0, 36.0, 1.0, 0.0, 0.0, 0.2)],
    )
    r_mc = ImageAnalysisRecord(
        file_path="img4.jpg", filename="img4.jpg", batch_id="LotA", preset_id="multicell_stacked", position_tag="full",
        scale=ScaleInfo(um_per_px=0.3425), is_cross_section=True, include_in_batch=True,
        layer_stats=[LayerProfileStats("mc_se_1", "SE #1", 1000.0, 42.0, 1.2, 42.0, 1.2, 42.0, 1.2, 0.0, 0.0, 0.5)],
    )

    summaries = aggregate_batches([r1, r2, r_partial, r_mc])
    assert len(summaries) == 1
    b = summaries[0]
    # Pooled SE weighted mean: (800*40 + 800*42 + 200*30 + 200*32 + 400*36) / 2400 = 38.50
    assert abs(b["slots"]["se"]["weighted_mean_um"] - 38.50) < 0.01
    # Pooled etched cathode (orientation-free): (200*45 + 50*40) / 250 = 44.00
    assert abs(b["slots"]["cathode_etched"]["weighted_mean_um"] - 44.00) < 0.01
    # Pooled intact cathode: (600*74 + 800*74 + 200*72 + 150*72) / 1750 = 73.60
    assert abs(b["slots"]["cathode_intact"]["weighted_mean_um"] - 73.60) < 0.02
    assert b["n_partial"] == 1
    assert b["n_multicell"] == 1

    xlsx = export_excel_report([r1, r2, r_partial, r_mc], tmp_path / "test_report.xlsx")
    wb = openpyxl.load_workbook(xlsx)
    assert set(wb.sheetnames) == {"배치별_요약비교", "개별이미지_상세측정", "개별_식각홈_상세", "다층셀_층별상세"}

    ba = evaluate_manual_agreement([40.2, 39.8, 41.0], [40.0, 40.0, 40.5])
    assert ba["valid"] is True
    assert abs(ba["bias_um"] - 0.167) < 0.01
