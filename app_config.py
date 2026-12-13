from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
import matplotlib.pyplot as plt

APP_DIR = Path(__file__).resolve().parent
CALIBRATION_PRESETS_PATH = APP_DIR / "calibration_presets.json"


def get_default_save_dir() -> Path:
    """Return default save/export directory (~/LGES if available, else parent LGES folder)."""
    home_lges = Path.home() / "LGES"
    if home_lges.exists():
        return home_lges
    if APP_DIR.parent.name == "LGES":
        return APP_DIR.parent
    return home_lges

DEFAULT_MARGIN_PCT = 4.0
DEFAULT_THETA_DEG = 10.0
SYMMETRY_WARN_PCT = 20.0
SE_SYMMETRY_WARN_PCT = 15.0
NON_PARALLEL_WARN_DEG = 3.0
FOCUS_MODE_B_RATIO_THRESHOLD = 1.8
FOCUS_LOW_MAG_MAX = 350

BOUNDARY_COLORS = [
    "#FF3B30", "#FF9500", "#FFCC00", "#34C759",
    "#00C7BE", "#007AFF", "#AF52DE", "#FF2D55",
    "#5AC8FA", "#A2845E", "#FF6B6B", "#4ECDC4",
    "#FFD93D", "#6BCB77", "#9B5DE5", "#F15BB5",
]

KOREAN_FONTS = [
    "Apple SD Gothic Neo",
    "Malgun Gothic",
    "NanumGothic",
    "AppleGothic",
    "DejaVu Sans",
]


def configure_matplotlib_korean() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = KOREAN_FONTS
    plt.rcParams["axes.unicode_minus"] = False


@dataclass(frozen=True)
class LayerSpec:
    key: str
    label: str
    etch_target: bool = False
    is_centerline_ref: bool = False
    pair_with: Optional[str] = None


@dataclass(frozen=True)
class StackPreset:
    preset_id: str
    display_name: str
    boundary_names: List[str]
    layers: List[LayerSpec]
    allow_dynamic_boundaries: bool = False


STACK_PRESETS: Dict[str, StackPreset] = {
    "bicell_7layer": StackPreset(
        preset_id="bicell_7layer",
        display_name="7층 단독 바이셀 (기본)",
        boundary_names=["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"],
        layers=[
            LayerSpec("upper_cathode", "상부 양극", etch_target=True, pair_with="lower_cathode"),
            LayerSpec("upper_se", "상부 SE", pair_with="lower_se"),
            LayerSpec("upper_anode", "상부 음극", pair_with="lower_anode"),
            LayerSpec("center_cc", "중심 음극집전체", is_centerline_ref=True),
            LayerSpec("lower_anode", "하부 음극", pair_with="upper_anode"),
            LayerSpec("lower_se", "하부 SE", pair_with="upper_se"),
            LayerSpec("lower_cathode", "하부 양극", etch_target=True, pair_with="upper_cathode"),
        ],
        allow_dynamic_boundaries=False,
    ),
    "partial_upper": StackPreset(
        preset_id="partial_upper",
        display_name="고배율 부분 단면 (상부 U)",
        boundary_names=["B1", "B2", "B3", "B4"],
        layers=[
            LayerSpec("upper_cathode", "상부 양극", etch_target=True),
            LayerSpec("upper_se", "상부 SE", is_centerline_ref=True),
            LayerSpec("upper_anode", "상부 음극"),
        ],
        allow_dynamic_boundaries=True,
    ),
    "partial_lower": StackPreset(
        preset_id="partial_lower",
        display_name="고배율 부분 단면 (하부 L)",
        boundary_names=["B5", "B6", "B7", "B8"],
        layers=[
            LayerSpec("lower_anode", "하부 음극"),
            LayerSpec("lower_se", "하부 SE", is_centerline_ref=True),
            LayerSpec("lower_cathode", "하부 양극", etch_target=True),
        ],
        allow_dynamic_boundaries=True,
    ),
    "partial_unknown": StackPreset(
        preset_id="partial_unknown",
        display_name="고배율 부분 단면 (상·하부 미상)",
        boundary_names=["P1", "P2", "P3", "P4"],
        layers=[
            LayerSpec("unknown_outer", "미상 외곽층(양극)", etch_target=True),
            LayerSpec("unknown_se", "미상 SE", is_centerline_ref=True),
            LayerSpec("unknown_inner", "미상 내측층(음극)"),
        ],
        allow_dynamic_boundaries=True,
    ),
    "multicell_stacked": StackPreset(
        preset_id="multicell_stacked",
        display_name="다층 적층 셀 (2-바이셀/가변 N층)",
        boundary_names=[f"M{i}" for i in range(1, 15)],
        layers=[
            LayerSpec("mc_outer_an_top", "상부 외곽음극"),
            LayerSpec("mc_se_1", "SE #1"),
            LayerSpec("mc_cat_1u", "양극 #1-상"),
            LayerSpec("mc_al_1", "양극 Al집전체 #1"),
            LayerSpec("mc_cat_1l", "양극 #1-하"),
            LayerSpec("mc_se_2", "SE #2"),
            LayerSpec("mc_center_an", "중심 음극·집전체", is_centerline_ref=True),
            LayerSpec("mc_se_3", "SE #3"),
            LayerSpec("mc_cat_2u", "양극 #2-상"),
            LayerSpec("mc_al_2", "양극 Al집전체 #2(계면)"),
            LayerSpec("mc_cat_2l", "양극 #2-하"),
            LayerSpec("mc_se_4", "SE #4"),
            LayerSpec("mc_outer_an_bot", "하부 외곽음극"),
        ],
        allow_dynamic_boundaries=True,
    ),
}

STANDARD_BICELL_REPORT_SLOTS = [
    ("upper_cathode_intact", "상부 양극(비식각)"),
    ("upper_cathode_etched", "상부 양극(식각잔여)"),
    ("upper_se", "상부 SE"),
    ("upper_anode", "상부 음극"),
    ("center_cc", "중심 음극집전체"),
    ("lower_anode", "하부 음극"),
    ("lower_se", "하부 SE"),
    ("lower_cathode_intact", "하부 양극(비식각)"),
    ("lower_cathode_etched", "하부 양극(식각잔여)"),
]
