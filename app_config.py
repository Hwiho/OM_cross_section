import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
import matplotlib.pyplot as plt

APP_DIR = Path(__file__).resolve().parent
CALIBRATION_PRESETS_PATH = APP_DIR / "calibration_presets.json"
LOCAL_MACHINE_CONFIG_PATH = APP_DIR / "local_machine_config.json"

DEFAULT_MACHINE_CONFIG = {
    "compute_device": "auto",       # "auto" | "cuda" | "mps" | "cpu"
    "train_engine": "auto",         # "auto" | "dl_2dfpn" | "sklearn_cpu"
    "inference_backend": "auto",    # "auto" | "onnx" | "torch" | "sklearn"
    "custom_save_dir": "",
}


def load_machine_config(config_path: Path = LOCAL_MACHINE_CONFIG_PATH) -> Dict[str, str]:
    """Load per-computer local settings (gitignored so each computer keeps its own hardware choice)."""
    cfg = dict(DEFAULT_MACHINE_CONFIG)
    if config_path.exists():
        try:
            saved = json.loads(config_path.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k in DEFAULT_MACHINE_CONFIG:
                    if k in saved and saved[k] is not None:
                        cfg[k] = str(saved[k])
        except Exception:
            pass
    return cfg


def save_machine_config(updates: Dict[str, str], config_path: Path = LOCAL_MACHINE_CONFIG_PATH) -> Dict[str, str]:
    cfg = load_machine_config(config_path)
    for k, v in updates.items():
        if k in DEFAULT_MACHINE_CONFIG and v is not None:
            cfg[k] = str(v)
    config_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg


def get_default_save_dir() -> Path:
    """Return default save/export directory (custom per-computer dir, else ~/LGES)."""
    custom = load_machine_config().get("custom_save_dir", "").strip()
    if custom:
        return Path(custom)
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
        display_name="고배율 부분 단면 (대칭 통합·상하 무관)",
        boundary_names=["P1", "P2", "P3", "P4"],
        layers=[
            LayerSpec("unknown_outer", "외곽 양극", etch_target=True),
            LayerSpec("unknown_se", "고체전해질 SE", is_centerline_ref=True),
            LayerSpec("unknown_inner", "내측 음극"),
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
    ("cathode_intact", "양극(비식각·통합)"),
    ("cathode_etched", "양극(식각잔여·통합)"),
    ("se", "고체전해질 SE(통합)"),
    ("anode", "음극(통합)"),
    ("center_cc", "중심 음극집전체"),
]
