import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow


def _create_synthetic_bicell_image(path: Path) -> None:
    """Create a synthetic 7-layer bicell cross-section (1440x1080) with white scale bar."""
    h, w = 1080, 1440
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    rng = np.random.default_rng(7)
    # 7 horizontal layers centered around y=540
    bands = [
        (360, 430, 95, 22),   # upper cathode (dark granular)
        (430, 480, 185, 8),   # upper SE (bright milky)
        (480, 535, 110, 18),  # upper anode
        (535, 545, 55, 5),    # thin dark center collector
        (545, 600, 110, 18),  # lower anode
        (600, 650, 185, 8),   # lower SE
        (650, 720, 95, 22),   # lower cathode
    ]
    for y0, y1, mean_v, std_v in bands:
        noise = rng.normal(mean_v, std_v, size=(y1 - y0, w, 3))
        img[y0:y1, :] = np.clip(noise, 0, 255).astype(np.uint8)
    # Draw white scale bar at bottom-right
    cv2.line(img, (1220, 975), (1365, 975), (255, 255, 255), 3)
    cv2.imwrite(str(path), img)


def _create_synthetic_planview_image(path: Path) -> None:
    """Create a homogeneous top-down surface image (M20 non-cross-section)."""
    h, w = 1080, 1440
    rng = np.random.default_rng(13)
    img = np.clip(rng.normal(130, 18, size=(h, w, 3)), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), img)


def test_headless_gui_workflow(tmp_path: Path):
    app = QApplication.instance() or QApplication([])
    p_cs = tmp_path / "Lot1_x300_01.jpg"
    p_pv = tmp_path / "Lot1_x100_02.jpg"
    _create_synthetic_bicell_image(p_cs)
    _create_synthetic_planview_image(p_pv)

    win = MainWindow()
    win.load_image_paths([p_cs, p_pv])
    assert len(win.records) == 2

    # No M20 heuristic rejection: all loaded images default to include_in_batch == True
    rec_cs = next(r for r in win.records if r.filename == p_cs.name)
    rec_pv = next(r for r in win.records if r.filename == p_pv.name)
    assert rec_cs.include_in_batch is True
    assert rec_pv.include_in_batch is True

    # Manual exclusion via checkbox/flag works cleanly
    rec_pv.include_in_batch = False

    # Test active X-range adjustment & add/remove boundary line on canvas (C5)
    win.inspector_tab.select_record(0)
    w_before = rec_cs.layer_stats[0].valid_width_um
    win.inspector_tab.x_start_spin.setValue(20.0)
    assert rec_cs.layer_stats[0].valid_width_um < w_before

    n_before = len(rec_cs.boundaries)
    win.inspector_tab.canvas_add_boundary()
    assert len(rec_cs.boundaries) == n_before + 1
    win.inspector_tab.canvas_del_boundary()
    assert len(rec_cs.boundaries) == n_before

    # Export Excel + CSV + PNG from Tab 2
    out_dir = tmp_path / "export_out"
    xlsx = win.batch_tab.export_all_to_directory(out_dir)
    assert xlsx.exists()
    assert (out_dir / "profiles_csv" / "Lot1_x300_01_profile.csv").exists()
    assert (out_dir / "visuals_png" / "Lot1_x300_01_overlay.png").exists()
    assert (out_dir / "visuals_png" / "Lot1_x300_01_profile.png").exists()
    win.close()
    app.processEvents()
