from pathlib import Path
from typing import Optional

import numpy as np

from app_config import DEFAULT_MARGIN_PCT, DEFAULT_THETA_DEG
from core.boundary_finder import estimate_active_x_range, find_initial_boundaries
from core.image_io import load_microscope_image, parse_filename_metadata
from core.models import ImageAnalysisRecord
from core.profile_analyzer import analyze_profiles
from core.qc_validator import evaluate_qc
from core.scale_manager import resolve_scale


def analyze_image_file(
    file_path: str | Path,
    batch_id: Optional[str] = None,
    preset_id: Optional[str] = None,
    mounting_mode: Optional[str] = None,
    theta_deg: float = DEFAULT_THETA_DEG,
) -> tuple[ImageAnalysisRecord, np.ndarray]:
    """Run full Phase 1/2 automatic analysis pipeline on a single microscope image."""
    p = Path(file_path)
    img_bgr, meta = load_microscope_image(p)
    fn_meta = parse_filename_metadata(p.name)

    scale_info, auto_rois = resolve_scale(img_bgr, fn_meta["magnification"])

    # Determine preset_id & position_tag
    pos_tag = fn_meta["position_tag"] or "full"
    chosen_preset = preset_id
    if chosen_preset is None:
        mag = scale_info.detected_mag or scale_info.filename_mag
        if pos_tag == "U":
            chosen_preset = "partial_upper"
        elif pos_tag == "L":
            chosen_preset = "partial_lower"
        elif mag is not None and mag >= 600:
            chosen_preset = "partial_unknown"
            pos_tag = "unknown"
        else:
            chosen_preset = "bicell_7layer"

    x_start, x_end = estimate_active_x_range(img_bgr, DEFAULT_MARGIN_PCT)
    b_id = batch_id if batch_id is not None else p.parent.name

    rec = ImageAnalysisRecord(
        file_path=str(p),
        filename=p.name,
        batch_id=b_id,
        width=meta["width"],
        height=meta["height"],
        orig_dtype=meta["orig_dtype"],
        preset_id=chosen_preset,
        position_tag=pos_tag,
        mounting_mode=mounting_mode or "A",
        theta_deg=theta_deg,
        include_in_batch=True,
        active_x_start=x_start,
        active_x_end=x_end,
        scale=scale_info,
        exclusion_rois=auto_rois,
    )

    rec.boundaries = find_initial_boundaries(img_bgr, scale_info.um_per_px, preset_id=chosen_preset)
    qc_init = evaluate_qc(img_bgr, rec)
    if mounting_mode is None:
        rec.mounting_mode = qc_init.recommended_mode
    analyze_profiles(rec)
    evaluate_qc(img_bgr, rec)
    return rec, img_bgr
