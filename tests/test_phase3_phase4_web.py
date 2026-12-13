import json
from pathlib import Path

import cv2
import numpy as np

from core.models import BoundarySpline
from core.pipeline import analyze_image_file
from plugins.ml_boundary_plugin import SklearnBoundaryPlugin
from plugins.train_ml_plugin import train_ml_plugin_from_projects
from reporting.batch_aggregator import aggregate_batches
from reporting.multi_batch_comparator import merge_project_files, save_batch_comparison_png
from web.server import create_web_app


def _make_synth_bicell(path: Path, shift_y: int = 0) -> None:
    h, w = 720, 960
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    rng = np.random.default_rng(100 + shift_y)
    bands = [
        (200 + shift_y, 250 + shift_y, 95, 20),
        (250 + shift_y, 290 + shift_y, 185, 8),
        (290 + shift_y, 330 + shift_y, 110, 16),
        (330 + shift_y, 338 + shift_y, 55, 5),
        (338 + shift_y, 378 + shift_y, 110, 16),
        (378 + shift_y, 418 + shift_y, 185, 8),
        (418 + shift_y, 468 + shift_y, 95, 20),
    ]
    for y0, y1, m, s in bands:
        img[y0:y1, :] = np.clip(rng.normal(m, s, size=(y1 - y0, w, 3)), 0, 255).astype(np.uint8)
    cv2.line(img, (800, 650), (900, 650), (255, 255, 255), 3)
    cv2.imwrite(str(path), img)


def test_phase3_ml_plugin_and_phase4_merge_and_web_ui(tmp_path: Path):
    img1 = tmp_path / "Lot1_x300_01.jpg"
    img2 = tmp_path / "Lot2_x300_02.jpg"
    _make_synth_bicell(img1, shift_y=0)
    _make_synth_bicell(img2, shift_y=12)

    rec1, _ = analyze_image_file(img1, batch_id="Lot1")
    rec2, _ = analyze_image_file(img2, batch_id="Lot2")

    # Simulate human spline refinement (+4 px shift on B1)
    for rec in (rec1, rec2):
        rec.boundaries[0] = BoundarySpline(
            name="B1",
            control_points=[(x, y + 4.0) for x, y in rec.boundaries[0].control_points],
        )

    p1 = tmp_path / "proj1.json"
    p2 = tmp_path / "proj2.json"
    p1.write_text(json.dumps({"version": "2.1", "records": [rec1.to_project_dict()]}), encoding="utf-8")
    p2.write_text(json.dumps({"version": "2.1", "records": [rec2.to_project_dict()]}), encoding="utf-8")

    # Phase 4: merge projects & comparison chart
    merged_recs, _ = merge_project_files([p1, p2], recompute=True)
    assert len(merged_recs) == 2
    summaries = aggregate_batches(merged_recs)
    assert len(summaries) == 2
    cmp_png = save_batch_comparison_png(summaries, tmp_path / "batch_cmp.png")
    assert cmp_png.exists()

    # Phase 3: train lightweight CPU ML plugin & verify reduced MAE
    model_path = tmp_path / "test_ml.pkl"
    train_res = train_ml_plugin_from_projects([p1, p2], model_path)
    assert train_res["n_images"] == 2
    assert train_res["mae_after_um"] < train_res["mae_before_um"]
    plugin = SklearnBoundaryPlugin(model_path=model_path)
    assert plugin.is_available() is True
    pred_splines = plugin.predict_boundaries(cv2.imread(str(img1)), rec1.scale.um_per_px)
    assert len(pred_splines) == 8

    # Item 4: Flask Web UI API test_client
    app = create_web_app(preload_project=p1)
    client = app.test_client()
    assert client.get("/").status_code == 200
    st = client.get("/api/state").get_json()
    assert len(st["records"]) == 1
    assert client.get("/api/record/0").status_code == 200
    assert client.get("/api/record/0/image").status_code == 200

    # Test add/delete boundary & batch summary & export
    upd = client.post("/api/record/0/update", json={"action": "add_boundary"}).get_json()
    assert len(upd["boundaries"]) == 9
    upd2 = client.post("/api/record/0/update", json={"action": "del_boundary"}).get_json()
    assert len(upd2["boundaries"]) == 8

    inv = client.post("/api/tools/inverse_angle", json={"t_gauge": 290.0, "t_raw": 296.0}).get_json()
    assert inv["computable"] is True
    ba = client.post("/api/tools/bland_altman", json={"auto": [40.1, 39.9], "manual": [40.0, 40.0]}).get_json()
    assert ba["valid"] is True and "plot_b64" in ba

    exp = client.post("/api/export", json={"output_dir": str(tmp_path / "web_exp")}).get_json()
    assert Path(exp["xlsx_path"]).exists()
    assert client.get("/api/export/download_xlsx").status_code == 200
