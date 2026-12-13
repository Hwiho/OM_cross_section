import argparse
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from core.boundary_finder import find_initial_boundaries
from plugins.ml_boundary_plugin import DEFAULT_SKLEARN_MODEL_PATH, extract_column_boundary_features
from reporting.multi_batch_comparator import merge_project_files


def train_ml_plugin_from_projects(
    project_paths: List[str | Path],
    output_model_path: str | Path = DEFAULT_SKLEARN_MODEL_PATH,
    preset_id: str = "bicell_7layer",
) -> Dict:
    """Train lightweight CPU residual boundary regressors from reviewed .json project files."""
    records, images = merge_project_files(project_paths, recompute=False)
    usable = [
        r for r in records
        if r.preset_id == preset_id and r.file_path in images and r.scale is not None and len(r.boundaries) == 8
    ]
    if not usable:
        raise ValueError(f"학습 가능한 '{preset_id}' 검수 이미지가 없습니다.")

    K = 8
    X_by_k: List[List[np.ndarray]] = [[] for _ in range(K)]
    y_by_k: List[List[np.ndarray]] = [[] for _ in range(K)]
    mae_before_all = []

    for rec in usable:
        img = images[rec.file_path]
        upx = rec.scale.um_per_px
        w = img.shape[1]
        col_xs = np.linspace(0.0, float(w - 1), 17)

        dp_splines = find_initial_boundaries(img, upx, preset_id=preset_id)
        dp_ys = np.vstack([sp.evaluate(col_xs) for sp in dp_splines])
        gt_ys = np.vstack([sp.evaluate(col_xs) for sp in rec.boundaries])
        delta_um = (gt_ys - dp_ys) * upx
        mae_before_all.append(float(np.mean(np.abs(delta_um))))

        feats = extract_column_boundary_features(img, upx, dp_ys, col_xs)
        for k in range(K):
            X_by_k[k].append(feats[k])
            y_by_k[k].append(delta_um[k])

    models = []
    mae_after_list = []
    for k in range(K):
        Xk = np.vstack(X_by_k[k])
        yk = np.concatenate(y_by_k[k])
        reg = HistGradientBoostingRegressor(max_iter=120, max_depth=5, learning_rate=0.08, random_state=42)
        reg.fit(Xk, yk)
        pred_k = reg.predict(Xk)
        mae_after_list.append(float(np.mean(np.abs(yk - pred_k))))
        models.append(reg)

    out_p = Path(output_model_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "preset_id": preset_id,
        "n_images": len(usable),
        "models": models,
    }
    with open(out_p, "wb") as f:
        pickle.dump(bundle, f)

    return {
        "model_path": str(out_p),
        "n_images": len(usable),
        "mae_before_um": round(float(np.mean(mae_before_all)), 3),
        "mae_after_um": round(float(np.mean(mae_after_list)), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Phase 3 Lightweight CPU ML Boundary Plugin")
    parser.add_argument("--projects", nargs="+", required=True, help="Reviewed project .json file(s)")
    parser.add_argument("--output", type=str, default=str(DEFAULT_SKLEARN_MODEL_PATH), help="Output .pkl model path")
    args = parser.parse_args()

    res = train_ml_plugin_from_projects(args.projects, args.output)
    print(
        f"Training complete ({res['n_images']} images) -> {res['model_path']}\n"
        f"Boundary MAE: before={res['mae_before_um']} um -> after={res['mae_after_um']} um"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
