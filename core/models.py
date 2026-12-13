from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator


@dataclass
class RectROI:
    x: float
    y: float
    w: float
    h: float
    kind: str = "exclusion"  # "exclusion" | "scale_bar" | "badge" | "red_overlay"
    label: str = ""

    def contains_x(self, x_val: float) -> bool:
        return self.x <= x_val <= (self.x + self.w)

    def contains_point(self, x_val: float, y_val: float) -> bool:
        return (self.x <= x_val <= self.x + self.w) and (self.y <= y_val <= self.y + self.h)


@dataclass
class PolygonROI:
    points: List[Tuple[float, float]] = field(default_factory=list)
    kind: str = "void"  # "void" | "altered"
    label: str = ""


@dataclass
class BoundarySpline:
    name: str
    control_points: List[Tuple[float, float]] = field(default_factory=list)

    def evaluate(self, xs: np.ndarray) -> np.ndarray:
        if not self.control_points:
            return np.zeros_like(xs, dtype=np.float64)
        pts = sorted(self.control_points, key=lambda p: p[0])
        # Deduplicate x values
        uniq_x, uniq_y = [], []
        for px, py in pts:
            if not uniq_x or px > uniq_x[-1] + 1e-4:
                uniq_x.append(float(px))
                uniq_y.append(float(py))
        if len(uniq_x) == 1:
            return np.full_like(xs, uniq_y[0], dtype=np.float64)
        interp = PchipInterpolator(np.array(uniq_x), np.array(uniq_y), extrapolate=True)
        return np.asarray(interp(xs), dtype=np.float64)

    def derivative(self, xs: np.ndarray) -> np.ndarray:
        if len(self.control_points) < 2:
            return np.zeros_like(xs, dtype=np.float64)
        pts = sorted(self.control_points, key=lambda p: p[0])
        uniq_x, uniq_y = [], []
        for px, py in pts:
            if not uniq_x or px > uniq_x[-1] + 1e-4:
                uniq_x.append(float(px))
                uniq_y.append(float(py))
        if len(uniq_x) < 2:
            return np.zeros_like(xs, dtype=np.float64)
        interp = PchipInterpolator(np.array(uniq_x), np.array(uniq_y), extrapolate=True).derivative()
        return np.asarray(interp(xs), dtype=np.float64)


@dataclass
class ScaleInfo:
    um_per_px: float
    source: str = "preset"  # "preset" | "scale_bar" | "manual_2pt" | "fallback"
    filename_mag: Optional[int] = None
    detected_mag: Optional[int] = None
    bar_theme: Optional[str] = None
    bar_px: Optional[int] = None
    bar_um: Optional[float] = None
    scale_verified: bool = True
    mismatch_warning: Optional[str] = None


@dataclass
class EtchGroove:
    layer_key: str
    layer_label: str
    groove_index: int
    start_um: float
    end_um: float
    width_um: float
    width_ratio_pct: float
    t0_baseline_um: float
    max_depth_um: float
    max_rate_pct: float
    bottom_mean_depth_um: float
    bottom_mean_rate_pct: float
    min_remaining_um: float
    lod_um: float
    above_lod: bool
    altered_mean_um: Optional[float] = None
    eff_depth_um: Optional[float] = None
    eff_rate_pct: Optional[float] = None


@dataclass
class EtchingLayerResult:
    layer_key: str
    layer_label: str
    t0_mean_um: float
    sigma_intact_um: float
    lod_um: float
    lod_pct: float
    intact_mean_um: float
    intact_std_um: float
    intact_width_um: float
    etched_mean_um: Optional[float] = None
    etched_std_um: Optional[float] = None
    etched_width_um: float = 0.0
    grooves: List[EtchGroove] = field(default_factory=list)
    s_um: List[float] = field(default_factory=list)
    t_profile_um: List[float] = field(default_factory=list)
    t0_profile_um: List[float] = field(default_factory=list)
    depth_profile_um: List[float] = field(default_factory=list)


@dataclass
class LayerProfileStats:
    layer_key: str
    layer_label: str
    valid_width_um: float
    raw_mean_um: float
    raw_std_um: float
    corr_mean_um: float          # Primary: boundary-to-boundary (void included)
    corr_std_um: float
    solid_mean_um: float         # Secondary: void-excluded solid thickness
    solid_std_um: float
    void_gap_mean_um: float
    void_gap_max_um: float
    non_parallel_deg: float
    s_um: List[float] = field(default_factory=list)
    t_corr_um: List[float] = field(default_factory=list)
    t_solid_um: List[float] = field(default_factory=list)


@dataclass
class QCReport:
    recommended_mode: str = "A"  # "A" | "B"
    focus_ratio: float = 1.0
    focus_note: str = ""
    warnings: List[str] = field(default_factory=list)
    symmetry_pct: Dict[str, float] = field(default_factory=dict)


@dataclass
class ImageAnalysisRecord:
    file_path: str
    filename: str
    batch_id: str
    cell_id: str = "Cell_1"
    section_id: str = "Sec_1"
    width: int = 0
    height: int = 0
    orig_dtype: str = "uint8"
    preset_id: str = "bicell_7layer"
    position_tag: str = "full"  # "full" | "U" | "L" | "unknown"
    mounting_mode: str = "A"    # "A" (x cos theta) | "B" (uncorrected)
    theta_deg: float = 10.0
    is_cross_section: bool = True
    non_cross_section_reason: str = ""
    include_in_batch: bool = True
    has_red_overlay: bool = False
    active_x_start: float = 0.0
    active_x_end: float = 0.0
    scale: Optional[ScaleInfo] = None
    boundaries: List[BoundarySpline] = field(default_factory=list)
    custom_layer_labels: List[str] = field(default_factory=list)
    exclusion_rois: List[RectROI] = field(default_factory=list)
    polygon_rois: List[PolygonROI] = field(default_factory=list)
    layer_stats: List[LayerProfileStats] = field(default_factory=list)
    etching_results: Dict[str, EtchingLayerResult] = field(default_factory=dict)
    qc: QCReport = field(default_factory=QCReport)
    tilt_deg: float = 0.0
    total_thickness_raw_um: float = 0.0
    total_thickness_corr_um: float = 0.0

    def to_project_dict(self) -> Dict[str, Any]:
        """Serialize editable project state (excluding bulky per-px profile arrays)."""
        return {
            "file_path": self.file_path,
            "filename": self.filename,
            "batch_id": self.batch_id,
            "cell_id": self.cell_id,
            "section_id": self.section_id,
            "width": self.width,
            "height": self.height,
            "preset_id": self.preset_id,
            "position_tag": self.position_tag,
            "mounting_mode": self.mounting_mode,
            "theta_deg": self.theta_deg,
            "is_cross_section": self.is_cross_section,
            "include_in_batch": self.include_in_batch,
            "active_x_start": self.active_x_start,
            "active_x_end": self.active_x_end,
            "scale": asdict(self.scale) if self.scale else None,
            "boundaries": [asdict(b) for b in self.boundaries],
            "custom_layer_labels": list(self.custom_layer_labels),
            "exclusion_rois": [asdict(r) for r in self.exclusion_rois],
            "polygon_rois": [asdict(p) for p in self.polygon_rois],
        }

    @classmethod
    def from_project_dict(cls, data: Dict[str, Any]) -> "ImageAnalysisRecord":
        rec = cls(
            file_path=data["file_path"],
            filename=data["filename"],
            batch_id=data.get("batch_id", "Default"),
            cell_id=data.get("cell_id", "Cell_1"),
            section_id=data.get("section_id", "Sec_1"),
            width=data.get("width", 0),
            height=data.get("height", 0),
            preset_id=data.get("preset_id", "bicell_7layer"),
            position_tag=data.get("position_tag", "full"),
            mounting_mode=data.get("mounting_mode", "A"),
            theta_deg=float(data.get("theta_deg", 10.0)),
            is_cross_section=bool(data.get("is_cross_section", True)),
            include_in_batch=bool(data.get("include_in_batch", True)),
            active_x_start=float(data.get("active_x_start", 0.0)),
            active_x_end=float(data.get("active_x_end", 0.0)),
        )
        if data.get("scale"):
            rec.scale = ScaleInfo(**data["scale"])
        rec.boundaries = [
            BoundarySpline(name=b["name"], control_points=[tuple(pt) for pt in b["control_points"]])
            for b in data.get("boundaries", [])
        ]
        rec.custom_layer_labels = list(data.get("custom_layer_labels", []))
        rec.exclusion_rois = [RectROI(**r) for r in data.get("exclusion_rois", [])]
        rec.polygon_rois = [
            PolygonROI(points=[tuple(pt) for pt in p["points"]], kind=p.get("kind", "void"), label=p.get("label", ""))
            for p in data.get("polygon_rois", [])
        ]
        return rec
