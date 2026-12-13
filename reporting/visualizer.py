from pathlib import Path
from typing import Dict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app_config import BOUNDARY_COLORS, configure_matplotlib_korean
from core.models import ImageAnalysisRecord


def save_overlay_png(img_bgr: np.ndarray, record: ImageAnalysisRecord, out_path: str | Path) -> Path:
    """Render annotated cross-section overlay PNG (splines, active x-range, ROIs, grooves)."""
    configure_matplotlib_korean()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    vis = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = vis.shape[:2]
    fig, ax = plt.subplots(figsize=(11, 8), dpi=130)
    ax.imshow(vis)

    xs = np.linspace(0, w - 1, min(w, 600))
    for k, sp in enumerate(record.boundaries):
        ys = sp.evaluate(xs)
        col = BOUNDARY_COLORS[k % len(BOUNDARY_COLORS)]
        ax.plot(xs, ys, color=col, linewidth=1.6, label=sp.name)

    # Active X-range guides
    if record.active_x_end > record.active_x_start:
        ax.axvline(record.active_x_start, color="#00E5FF", linestyle="--", linewidth=1.2)
        ax.axvline(record.active_x_end, color="#00E5FF", linestyle="--", linewidth=1.2)

    # Exclusion ROIs
    for roi in record.exclusion_rois:
        ec = "#FF3B30" if roi.kind == "exclusion" else "#FFD60A"
        rect = plt.Rectangle((roi.x, roi.y), roi.w, roi.h, fill=False, edgecolor=ec, linewidth=1.2, linestyle=":")
        ax.add_patch(rect)

    # Polygon ROIs (void / altered)
    for poly in record.polygon_rois:
        if len(poly.points) >= 3:
            fc = (0.0, 0.8, 1.0, 0.25) if poly.kind == "void" else (1.0, 0.5, 0.0, 0.25)
            p_patch = plt.Polygon(poly.points, closed=True, facecolor=fc, edgecolor="#FFFFFF", linewidth=1.0)
            ax.add_patch(p_patch)

    upx = record.scale.um_per_px if record.scale else 0.0
    ax.set_title(
        f"{record.filename} | {record.preset_id} | 모드 {record.mounting_mode} | {upx:.4f} μm/px | 총두께 {record.total_thickness_corr_um:.1f} μm",
        fontsize=10,
    )
    if record.boundaries:
        ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def save_profile_png(record: ImageAnalysisRecord, out_path: str | Path) -> Path:
    """Render continuous thickness & cathode etching/LOD profile PNG."""
    configure_matplotlib_korean()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    has_etch = bool(record.etching_results)
    n_rows = 2 if has_etch else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(10, 4.2 * n_rows), dpi=130, sharex=False)
    if n_rows == 1:
        axes = [axes]

    ax0 = axes[0]
    for i, st in enumerate(record.layer_stats):
        if st.s_um and st.t_corr_um:
            ax0.plot(
                st.s_um,
                st.t_corr_um,
                label=f"{st.layer_label} ({st.corr_mean_um:.1f}±{st.corr_std_um:.1f} μm)",
                color=BOUNDARY_COLORS[i % len(BOUNDARY_COLORS)],
                linewidth=1.3,
            )
    ax0.set_title(f"{record.filename} — 층별 연속 두께 프로파일 (거치 모드 {record.mounting_mode})")
    ax0.set_xlabel("가로 위치 s (μm)")
    ax0.set_ylabel("두께 (μm)")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="best", fontsize=8, ncol=2)

    if has_etch:
        ax1 = axes[1]
        for er in record.etching_results.values():
            if er.s_um and er.t_profile_um:
                ax1.plot(er.s_um, er.t_profile_um, label=f"{er.layer_label} 잔여두께", linewidth=1.3)
                ax1.plot(er.s_um, er.t0_profile_um, linestyle="--", label=f"{er.layer_label} 기준선 T0(s) (LOD={er.lod_um:.1f}μm)", linewidth=1.1)
                for g in er.grooves:
                    ax1.axvspan(g.start_um, g.end_um, color="#FF3B30", alpha=0.15)
        ax1.set_title("양극 식각 기준선 T0(s) 및 검출 홈 (LOD 초과 구간 음영)")
        ax1.set_xlabel("가로 위치 s (μm)")
        ax1.set_ylabel("양극 두께 (μm)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def save_bland_altman_png(agreement: Dict, out_path: str | Path) -> Path:
    """Render Bland-Altman agreement plot between automated and manual SW measurements (N19)."""
    configure_matplotlib_korean()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=130)
    means = agreement["means"]
    diffs = agreement["diffs"]
    bias = agreement["bias_um"]
    lo = agreement["loa_lower_um"]
    hi = agreement["loa_upper_um"]

    ax.scatter(means, diffs, color="#007AFF", alpha=0.85, s=42)
    ax.axhline(bias, color="#34C759", linestyle="-", linewidth=1.5, label=f"Bias = {bias:+.2f} μm")
    ax.axhline(hi, color="#FF3B30", linestyle="--", linewidth=1.2, label=f"+1.96 SD = {hi:+.2f} μm")
    ax.axhline(lo, color="#FF3B30", linestyle="--", linewidth=1.2, label=f"-1.96 SD = {lo:+.2f} μm")
    ax.set_title(f"Bland-Altman 일치도 검증 (n={agreement['n']}, MAE={agreement['mae_um']:.2f} μm, MAPE={agreement['mape_pct']:.1f}%)")
    ax.set_xlabel("평균 두께 (자동 + 수작업)/2 (μm)")
    ax.set_ylabel("차이 (자동 - 수작업) (μm)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p
