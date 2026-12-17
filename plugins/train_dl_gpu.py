import argparse
import inspect
import json
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from app_config import APP_DIR
from plugins.dl_arch import (
    FEAT_W,
    NET_H,
    NET_W,
    build_monotone_boundary_fpn,
    get_gpu_status_info,
    preprocess_image_for_dl,
    select_torch_device,
)
from plugins.ml_boundary_plugin import DEFAULT_ONNX_MODEL_PATH, DEFAULT_PT_MODEL_PATH
from reporting.multi_batch_comparator import merge_project_files


def _augment_sample(x_np: np.ndarray, y_np: np.ndarray, rng: np.random.Generator):
    """Domain-specific augmentations: h-flip, brightness/WB jitter, slight vertical shift."""
    x = x_np.copy()
    y = y_np.copy()

    if rng.random() < 0.5:
        x = x[:, :, ::-1].copy()
        y = y[:, ::-1].copy()

    gain = float(rng.uniform(0.88, 1.12))
    bias = float(rng.uniform(-0.06, 0.06))
    x[0] = np.clip(x[0] * gain + bias, 0.0, 1.0)
    x[1] = np.clip(x[1] + float(rng.uniform(-0.04, 0.04)), -1.0, 1.0)
    x[2] = np.clip(x[2] + float(rng.uniform(-0.04, 0.04)), -1.0, 1.0)

    shift_px = int(rng.integers(-int(NET_H * 0.05), int(NET_H * 0.05) + 1))
    if shift_px != 0:
        x_shifted = np.zeros_like(x)
        if shift_px > 0:
            x_shifted[:, shift_px:, :] = x[:, :-shift_px, :]
            x_shifted[:, :shift_px, :] = x[:, :1, :]
        else:
            s = -shift_px
            x_shifted[:, :-s, :] = x[:, s:, :]
            x_shifted[:, -s:, :] = x[:, -1:, :]
        x = x_shifted
        y = np.clip(y + shift_px / float(NET_H - 1), 0.0, 1.0)

    return x, y


def _train_dl_gpu_in_process(
    project_paths: List[str | Path],
    output_onnx_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
    output_pt_path: str | Path = DEFAULT_PT_MODEL_PATH,
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1.5e-3,
    device: str = "auto",
    preset_id: str = "bicell_7layer",
) -> Dict:
    """In-process PyTorch GPU/CPU training worker (invoked in a clean child process)."""
    import torch
    import torch.nn.functional as F

    records, images = merge_project_files(project_paths, recompute=False)
    usable = [
        r for r in records
        if r.preset_id == preset_id and r.file_path in images and r.scale is not None and len(r.boundaries) == 8
    ]
    if not usable:
        raise ValueError(f"학습 가능한 '{preset_id}' 검수 이미지가 없습니다.")

    xs_data = []
    ys_data = []
    meta_list = []
    for rec in usable:
        img = images[rec.file_path]
        h, w = img.shape[:2]
        upx = rec.scale.um_per_px
        x_in = preprocess_image_for_dl(img, upx)
        col_xs = np.linspace(0.0, float(w - 1), FEAT_W)
        y_gt = np.vstack([sp.evaluate(col_xs) for sp in rec.boundaries]) / max(float(h - 1), 1.0)
        xs_data.append(x_in)
        ys_data.append(np.clip(y_gt, 0.0, 1.0).astype(np.float32))
        meta_list.append((h, upx))

    dev = select_torch_device(device)
    gpu_info = get_gpu_status_info()
    model = build_monotone_boundary_fpn(n_boundaries=8).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    rng = np.random.default_rng(42)
    n_samples = len(xs_data)
    best_loss = float("inf")
    best_state = None

    model.train()
    for _ in range(epochs):
        order = rng.permutation(n_samples)
        epoch_loss = 0.0
        for start in range(0, n_samples, batch_size):
            batch_idx = order[start : start + batch_size]
            bx, by = [], []
            for idx in batch_idx:
                ax, ay = _augment_sample(xs_data[idx], ys_data[idx], rng)
                bx.append(ax)
                by.append(ay)
            t_x = torch.from_numpy(np.stack(bx, axis=0)).to(dev)
            t_y = torch.from_numpy(np.stack(by, axis=0)).to(dev)

            optimizer.zero_grad()
            pred = model(t_x)

            loss_coord = F.smooth_l1_loss(pred, t_y, beta=0.02)
            loss_thick = F.l1_loss(pred[:, 1:, :] - pred[:, :-1, :], t_y[:, 1:, :] - t_y[:, :-1, :])
            loss_mono = F.relu(pred[:, :-1, :] - pred[:, 1:, :] + 0.005).mean()
            loss_smooth = torch.abs(pred[:, :, 1:] - pred[:, :, :-1]).mean()
            loss = loss_coord + 0.5 * loss_thick + 2.0 * loss_mono + 0.05 * loss_smooth

            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(batch_idx)

        scheduler.step()
        avg_loss = epoch_loss / max(n_samples, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss
            if dev.type == "mps":
                torch.mps.synchronize()
            best_state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    model.eval()
    mae_ums = []
    with torch.no_grad():
        for x_in, y_gt, (h, upx) in zip(xs_data, ys_data, meta_list):
            t_x = torch.from_numpy(x_in[None, ...]).to(dev)
            pred = model(t_x).cpu().numpy()[0]
            mae_px = float(np.mean(np.abs(pred - y_gt) * (h - 1)))
            mae_ums.append(mae_px * upx)

    if dev.type == "mps":
        torch.mps.synchronize()

    pt_path = Path(output_pt_path)
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    torch.save({"preset_id": preset_id, "n_boundaries": 8, "state_dict": model_cpu.state_dict()}, str(pt_path))

    onnx_path = Path(output_onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, 4, NET_H, NET_W), dtype=torch.float32)

    export_kwargs = {
        "input_names": ["input"],
        "output_names": ["boundaries_norm"],
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)

    dev_label = gpu_info["device_label"] if str(dev) != "cpu" else "CPU (PyTorch)"
    return {
        "device": str(dev),
        "device_label": dev_label,
        "n_images": n_samples,
        "epochs": epochs,
        "final_loss": round(best_loss, 5),
        "mae_um": round(float(np.mean(mae_ums)), 3),
        "pt_path": str(pt_path),
        "onnx_path": str(onnx_path),
    }


def _infer_pt_in_process(pt_path: str, image_path: str, um_per_px: float, device: str = "auto") -> Dict:
    import torch

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(image_path)
    dev = select_torch_device(device)
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    model = build_monotone_boundary_fpn(n_boundaries=int(ckpt.get("n_boundaries", 8))).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    x_in = preprocess_image_for_dl(img_bgr, um_per_px)[None, ...]
    with torch.no_grad():
        y_norm = model(torch.from_numpy(x_in).to(dev)).cpu().numpy()[0]
    return {"y_norm": y_norm.tolist(), "device": str(dev)}


def train_dl_gpu_from_projects(
    project_paths: List[str | Path],
    output_onnx_path: str | Path = DEFAULT_ONNX_MODEL_PATH,
    output_pt_path: str | Path = DEFAULT_PT_MODEL_PATH,
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1.5e-3,
    device: str = "auto",
    preset_id: str = "bicell_7layer",
) -> Dict:
    """Run PyTorch GPU/CPU training in an isolated subprocess (prevents dual-libomp clash & frees VRAM)."""
    with tempfile.TemporaryDirectory() as tmpd:
        res_json = Path(tmpd) / "train_result.json"
        cmd = [
            sys.executable,
            "-m",
            "plugins.train_dl_gpu",
            "--in-process",
            "--projects",
            *[str(p) for p in project_paths],
            "--epochs",
            str(epochs),
            "--batch-size",
            str(batch_size),
            "--lr",
            str(lr),
            "--device",
            str(device),
            "--preset-id",
            str(preset_id),
            "--output-onnx",
            str(output_onnx_path),
            "--output-pt",
            str(output_pt_path),
            "--result-json",
            str(res_json),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(APP_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        subprocess.run(cmd, cwd=str(APP_DIR), env=env, check=True)
        return json.loads(res_json.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/Infer Phase 3 GPU (CUDA/MPS/CPU) 2D FPN Boundary Regressor")
    parser.add_argument("--in-process", action="store_true", help="Run PyTorch loop directly in this process")
    parser.add_argument("--projects", nargs="+", default=None, help="Reviewed .json project file(s)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--preset-id", type=str, default="bicell_7layer")
    parser.add_argument("--output-onnx", type=str, default=str(DEFAULT_ONNX_MODEL_PATH))
    parser.add_argument("--output-pt", type=str, default=str(DEFAULT_PT_MODEL_PATH))
    parser.add_argument("--infer-pt", type=str, default=None, help="Run isolated PyTorch inference on a checkpoint")
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--um-per-px", type=float, default=0.3425)
    parser.add_argument("--result-json", type=str, default=None)
    args = parser.parse_args()

    if args.infer_pt and args.image:
        res = _infer_pt_in_process(args.infer_pt, args.image, args.um_per_px, device=args.device)
        if args.result_json:
            Path(args.result_json).write_text(json.dumps(res), encoding="utf-8")
        return 0

    if not args.projects:
        parser.error("--projects is required for training")

    if args.in_process:
        res = _train_dl_gpu_in_process(
            args.projects,
            output_onnx_path=args.output_onnx,
            output_pt_path=args.output_pt,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            preset_id=args.preset_id,
        )
    else:
        res = train_dl_gpu_from_projects(
            args.projects,
            output_onnx_path=args.output_onnx,
            output_pt_path=args.output_pt,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=args.device,
            preset_id=args.preset_id,
        )

    if args.result_json:
        Path(args.result_json).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    else:
        print(
            f"GPU Training complete on {res['device_label']} ({res['n_images']} images, {res['epochs']} epochs)\n"
            f"MAE: {res['mae_um']} um | ONNX: {res['onnx_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
