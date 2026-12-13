import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app_config import BOUNDARY_COLORS, configure_matplotlib_korean
from core.image_io import load_microscope_image
from core.models import ImageAnalysisRecord
from core.profile_analyzer import analyze_profiles
from core.qc_validator import evaluate_qc


def load_project_records(
    project_json_path: str | Path,
    recompute: bool = True,
) -> Tuple[List[ImageAnalysisRecord], Dict[str, np.ndarray]]:
    """Load saved .json project records and reload images if present on disk."""
    p = Path(project_json_path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    records: List[ImageAnalysisRecord] = []
    images: Dict[str, np.ndarray] = {}
    for rdict in payload.get("records", []):
        rec = ImageAnalysisRecord.from_project_dict(rdict)
        if Path(rec.file_path).exists():
            img, _ = load_microscope_image(rec.file_path)
            images[rec.file_path] = img
            if recompute:
                analyze_profiles(rec)
                evaluate_qc(img, rec)
        elif recompute and rec.boundaries and rec.scale:
            analyze_profiles(rec)
        records.append(rec)
    return records, images


def merge_project_files(
    project_paths: List[str | Path],
    recompute: bool = True,
) -> Tuple[List[ImageAnalysisRecord], Dict[str, np.ndarray]]:
    """Merge multiple saved .json project files across dates/conditions, deduplicating by (batch_id, filename)."""
    merged_records: List[ImageAnalysisRecord] = []
    merged_images: Dict[str, np.ndarray] = {}
    seen = set()
    for p in project_paths:
        recs, imgs = load_project_records(p, recompute=recompute)
        for r in recs:
            key = (r.batch_id, r.filename)
            if key in seen:
                continue
            seen.add(key)
            merged_records.append(r)
            if r.file_path in imgs:
                merged_images[r.file_path] = imgs[r.file_path]
    return merged_records, merged_images


def save_batch_comparison_png(batch_summaries: List[Dict], out_path: str | Path) -> Path:
    """Render 2-panel multi-batch thickness & etching/LOD comparison chart (Phase 4)."""
    configure_matplotlib_korean()
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.6), dpi=130)
    if not batch_summaries:
        ax1.text(0.5, 0.5, "비교할 배치 데이터가 없습니다.", ha="center", va="center")
        ax2.axis("off")
        fig.savefig(out_p, bbox_inches="tight")
        plt.close(fig)
        return out_p

    slot_keys = [
        ("upper_cathode_intact", "상부양극(비식각)"),
        ("upper_se", "상부SE"),
        ("upper_anode", "상부음극"),
        ("center_cc", "중심집전체"),
        ("lower_anode", "하부음극"),
        ("lower_se", "하부SE"),
        ("lower_cathode_intact", "하부양극(비식각)"),
    ]

    n_batches = len(batch_summaries)
    x = np.arange(len(slot_keys))
    bar_w = min(0.75 / max(n_batches, 1), 0.32)

    for b_idx, b in enumerate(batch_summaries):
        means = []
        errs = []
        for sk, _ in slot_keys:
            sd = b["slots"].get(sk, {})
            m = sd.get("weighted_mean_um")
            e = sd.get("location_std_um")
            means.append(m if m is not None else 0.0)
            errs.append(e if e is not None else 0.0)
        offset = (b_idx - (n_batches - 1) / 2.0) * bar_w
        ax1.bar(
            x + offset,
            means,
            width=bar_w * 0.92,
            yerr=errs,
            capsize=3,
            label=f"{b['batch_id']} (n={b['n_images']})",
            color=BOUNDARY_COLORS[b_idx % len(BOUNDARY_COLORS)],
            alpha=0.88,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in slot_keys], fontsize=9)
    ax1.set_ylabel("가중 평균 두께 ± 위치 SD (μm)")
    ax1.set_title("배치별 층 두께 비교 (유효 측정 폭 가중 평균 ± 셀 내 위치 간 표준편차)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    # Bottom panel: Max etching depth & mean LOD per batch
    bx = np.arange(n_batches)
    b_labels = [b["batch_id"] for b in batch_summaries]
    max_etch = [b.get("max_etch_depth_um") or 0.0 for b in batch_summaries]
    mean_lod = [b.get("mean_lod_um") or 0.0 for b in batch_summaries]
    w2 = 0.32
    ax2.bar(bx - w2 / 2, max_etch, width=w2, label="최대 식각 깊이 (μm)", color="#FF3B30", alpha=0.85)
    ax2.bar(bx + w2 / 2, mean_lod, width=w2, label="평균 검출 한계 LOD (μm)", color="#007AFF", alpha=0.85)
    ax2.set_xticks(bx)
    ax2.set_xticklabels(b_labels, fontsize=9)
    ax2.set_ylabel("깊이 / LOD (μm)")
    ax2.set_title("배치별 양극 최대 식각 깊이 및 평균 LOD 비교")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="best", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p
