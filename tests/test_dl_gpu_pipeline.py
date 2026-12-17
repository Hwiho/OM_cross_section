import json
from pathlib import Path

import cv2
import numpy as np

from app_config import load_machine_config, save_machine_config
from core.pipeline import analyze_image_file
from plugins.dl_arch import get_gpu_status_info, resolve_device_name
from plugins.ml_boundary_plugin import ONNXBoundaryPlugin, TorchGPUBoundaryPlugin
from plugins.train_dl_gpu import train_dl_gpu_from_projects


def _make_synth_bicell(path: Path, shift_y: int = 0) -> None:
    h, w = 720, 960
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    rng = np.random.default_rng(200 + shift_y)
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


def test_per_computer_device_config_and_fallback(tmp_path: Path):
    cfg_path = tmp_path / "local_machine_config.json"
    saved = save_machine_config(
        {"compute_device": "cpu", "train_engine": "sklearn_cpu", "inference_backend": "onnx"},
        config_path=cfg_path,
    )
    loaded = load_machine_config(config_path=cfg_path)
    assert loaded == saved
    assert loaded["compute_device"] == "cpu"
    assert loaded["train_engine"] == "sklearn_cpu"

    # Explicit CPU override works even on GPU Mac
    assert resolve_device_name("cpu") == "cpu"
    # Requesting unavailable device (e.g. cuda on Mac) falls back safely without crashing
    fb = resolve_device_name("cuda")
    assert fb in {"cuda", "mps", "cpu"}


def test_gpu_2dfpn_training_and_onnx_and_torch_inference(tmp_path: Path):
    info = get_gpu_status_info()
    assert info["torch_installed"] is True
    assert info["ort_installed"] is True
    assert len(info["device_options"]) >= 4
    assert len(info["train_engine_options"]) == 3
    assert len(info["inference_backend_options"]) == 4

    img1 = tmp_path / "LotG_x300_01.jpg"
    img2 = tmp_path / "LotG_x300_02.jpg"
    _make_synth_bicell(img1, shift_y=0)
    _make_synth_bicell(img2, shift_y=10)

    rec1, _ = analyze_image_file(img1, batch_id="LotG")
    rec2, _ = analyze_image_file(img2, batch_id="LotG")
    proj = tmp_path / "gpu_proj.json"
    proj.write_text(
        json.dumps({"version": "2.1", "records": [rec1.to_project_dict(), rec2.to_project_dict()]}),
        encoding="utf-8",
    )

    out_onnx = tmp_path / "bicell_dl_boundary.onnx"
    out_pt = tmp_path / "bicell_dl_boundary.pt"
    res = train_dl_gpu_from_projects(
        [proj],
        output_onnx_path=out_onnx,
        output_pt_path=out_pt,
        epochs=12,
        batch_size=2,
        device="auto",
    )
    assert out_onnx.exists()
    assert out_pt.exists()
    assert res["n_images"] == 2
    assert res["device"] in {"cuda", "mps", "cpu"}

    img_arr = cv2.imread(str(img1))
    onnx_plugin = ONNXBoundaryPlugin(model_path=out_onnx)
    assert onnx_plugin.is_available() is True
    splines_onnx = onnx_plugin.predict_boundaries(img_arr, rec1.scale.um_per_px, preset_id="bicell_7layer")
    assert len(splines_onnx) == 8

    torch_plugin = TorchGPUBoundaryPlugin(model_path=out_pt)
    assert torch_plugin.is_available() is True
    splines_torch = torch_plugin.predict_boundaries(img_arr, rec1.scale.um_per_px, preset_id="bicell_7layer", device="cpu")
    assert len(splines_torch) == 8

    xs = np.linspace(0, 959, 20)
    for k in range(1, 8):
        assert np.all(splines_onnx[k].evaluate(xs) >= splines_onnx[k - 1].evaluate(xs) + 1.5)
        assert np.all(splines_torch[k].evaluate(xs) >= splines_torch[k - 1].evaluate(xs) + 1.5)
