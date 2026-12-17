import base64
import fnmatch
import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file

from app_config import BOUNDARY_COLORS, STACK_PRESETS, get_default_save_dir, load_machine_config, save_machine_config
from core.boundary_finder import find_initial_boundaries
from core.image_io import list_images_in_directory
from core.models import BoundarySpline, ImageAnalysisRecord, PolygonROI, RectROI
from core.pipeline import analyze_image_file
from core.profile_analyzer import analyze_profiles, estimate_cutting_angle_reference
from core.qc_validator import evaluate_qc
from core.scale_manager import calibrate_two_points
from plugins.dl_arch import get_gpu_status_info
from plugins.ml_boundary_plugin import PLUGIN_REGISTRY
from plugins.train_dl_gpu import train_dl_gpu_from_projects
from plugins.train_ml_plugin import train_ml_plugin_from_projects
from reporting.batch_aggregator import aggregate_batches, evaluate_manual_agreement
from reporting.excel_exporter import export_excel_report, export_profile_csv
from reporting.multi_batch_comparator import load_project_records, save_batch_comparison_png
from reporting.visualizer import save_bland_altman_png, save_overlay_png, save_profile_png


def create_web_app(
    preload_project: Optional[str | Path] = None,
    preload_dir: Optional[str | Path] = None,
) -> Flask:
    app = Flask(__name__, template_folder=str(Path(__file__).resolve().parent / "templates"))

    state: Dict = {
        "records": [],  # List[ImageAnalysisRecord]
        "images": {},   # Dict[str, np.ndarray]
        "last_xlsx": None,
    }

    if preload_project and Path(preload_project).exists():
        recs, imgs = load_project_records(preload_project, recompute=True)
        state["records"] = recs
        state["images"] = imgs
    elif preload_dir and Path(preload_dir).exists():
        for fpath in list_images_in_directory(preload_dir, recursive=True):
            rec, img = analyze_image_file(fpath)
            state["records"].append(rec)
            state["images"][rec.file_path] = img

    def _serialize_record_brief(idx: int, rec: ImageAnalysisRecord) -> Dict:
        mag = (rec.scale.detected_mag or rec.scale.filename_mag) if rec.scale else None
        return {
            "idx": idx,
            "filename": rec.filename,
            "batch_id": rec.batch_id,
            "include_in_batch": rec.include_in_batch,
            "preset_id": rec.preset_id,
            "position_tag": rec.position_tag,
            "mounting_mode": rec.mounting_mode,
            "theta_deg": rec.theta_deg,
            "mag": mag,
            "um_per_px": rec.scale.um_per_px if rec.scale else None,
            "qc_warnings": rec.qc.warnings,
            "total_thickness_corr_um": rec.total_thickness_corr_um,
        }

    def _serialize_record_full(idx: int, rec: ImageAnalysisRecord) -> Dict:
        return {
            "idx": idx,
            "filename": rec.filename,
            "file_path": rec.file_path,
            "batch_id": rec.batch_id,
            "width": rec.width,
            "height": rec.height,
            "include_in_batch": rec.include_in_batch,
            "preset_id": rec.preset_id,
            "position_tag": rec.position_tag,
            "mounting_mode": rec.mounting_mode,
            "theta_deg": rec.theta_deg,
            "tilt_deg": rec.tilt_deg,
            "active_x_start": rec.active_x_start,
            "active_x_end": rec.active_x_end,
            "total_thickness_raw_um": rec.total_thickness_raw_um,
            "total_thickness_corr_um": rec.total_thickness_corr_um,
            "scale": asdict(rec.scale) if rec.scale else None,
            "boundaries": [asdict(b) for b in rec.boundaries],
            "exclusion_rois": [asdict(r) for r in rec.exclusion_rois],
            "polygon_rois": [asdict(p) for p in rec.polygon_rois],
            "layer_stats": [
                {
                    "layer_key": s.layer_key,
                    "layer_label": s.layer_label,
                    "valid_width_um": s.valid_width_um,
                    "corr_mean_um": s.corr_mean_um,
                    "corr_std_um": s.corr_std_um,
                    "solid_mean_um": s.solid_mean_um,
                    "solid_std_um": s.solid_std_um,
                    "void_gap_max_um": s.void_gap_max_um,
                }
                for s in rec.layer_stats
            ],
            "etching_results": {
                k: {
                    "layer_label": er.layer_label,
                    "intact_mean_um": er.intact_mean_um,
                    "intact_std_um": er.intact_std_um,
                    "lod_um": er.lod_um,
                    "lod_pct": er.lod_pct,
                    "n_grooves": len(er.grooves),
                    "grooves": [asdict(g) for g in er.grooves],
                }
                for k, er in rec.etching_results.items()
            },
            "qc": asdict(rec.qc),
        }

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/state")
    def api_state():
        return jsonify({
            "default_save_dir": str(get_default_save_dir()),
            "colors": BOUNDARY_COLORS,
            "presets": {k: v.display_name for k, v in STACK_PRESETS.items()},
            "ml_plugins": [p.name for p in PLUGIN_REGISTRY.available_plugins()],
            "gpu_status": get_gpu_status_info(),
            "machine_config": load_machine_config(),
            "records": [_serialize_record_brief(i, r) for i, r in enumerate(state["records"])],
        })

    @app.route("/api/machine_config", methods=["POST"])
    def api_machine_config():
        body = request.get_json(force=True) or {}
        cfg = save_machine_config(body)
        return jsonify({"machine_config": cfg, "default_save_dir": str(get_default_save_dir())})

    @app.route("/api/ml/train_gpu", methods=["POST"])
    def api_train_gpu():
        body = request.get_json(force=True) or {}
        mcfg = load_machine_config()
        epochs = int(body.get("epochs", 50))
        device = str(body.get("device") or mcfg.get("compute_device", "auto"))
        engine = str(body.get("engine") or mcfg.get("train_engine", "auto"))
        if not state["records"]:
            return jsonify({"error": "학습할 이미지가 로드되어 있지 않습니다."}), 400

        gpu_info = get_gpu_status_info()
        if engine == "auto":
            engine = "dl_2dfpn" if gpu_info["torch_installed"] else "sklearn_cpu"

        tmp_proj = Path(get_default_save_dir()) / ".tmp_web_train_project.json"
        tmp_proj.write_text(
            json.dumps({"version": "2.1", "records": [r.to_project_dict() for r in state["records"]]}, ensure_ascii=False),
            encoding="utf-8",
        )
        try:
            if engine == "sklearn_cpu":
                sk_res = train_ml_plugin_from_projects([tmp_proj])
                res = {
                    "engine": "sklearn_cpu",
                    "device": "cpu",
                    "device_label": "CPU (Scikit-Learn GBDT)",
                    "n_images": sk_res["n_images"],
                    "mae_um": sk_res["mae_after_um"],
                    "model_path": sk_res["model_path"],
                }
            else:
                dl_res = train_dl_gpu_from_projects([tmp_proj], epochs=epochs, device=device)
                res = {
                    "engine": "dl_2dfpn",
                    "device": dl_res["device"],
                    "device_label": dl_res["device_label"],
                    "n_images": dl_res["n_images"],
                    "epochs": dl_res["epochs"],
                    "mae_um": dl_res["mae_um"],
                    "model_path": dl_res["onnx_path"],
                }
        finally:
            tmp_proj.unlink(missing_ok=True)
        res["ml_plugins"] = [p.name for p in PLUGIN_REGISTRY.available_plugins()]
        return jsonify(res)

    @app.route("/api/load_folder", methods=["POST"])
    def api_load_folder():
        body = request.get_json(force=True)
        folder = Path(body.get("folder_path", ""))
        glob_pat = body.get("glob", "*") or "*"
        if not folder.exists():
            return jsonify({"error": f"폴더를 찾을 수 없습니다: {folder}"}), 400
        files = [f for f in list_images_in_directory(folder, recursive=True) if fnmatch.fnmatch(f.name, glob_pat)]
        state["records"].clear()
        state["images"].clear()
        for fpath in files:
            rec, img = analyze_image_file(fpath)
            state["records"].append(rec)
            state["images"][rec.file_path] = img
        return jsonify({"loaded": len(state["records"])})

    @app.route("/api/load_project", methods=["POST"])
    def api_load_project():
        body = request.get_json(force=True)
        proj = Path(body.get("project_path", ""))
        merge = bool(body.get("merge", False))
        if not proj.exists():
            return jsonify({"error": f"프로젝트 파일을 찾을 수 없습니다: {proj}"}), 400
        recs, imgs = load_project_records(proj, recompute=True)
        if not merge:
            state["records"] = recs
            state["images"] = imgs
        else:
            seen = {(r.batch_id, r.filename) for r in state["records"]}
            for r in recs:
                if (r.batch_id, r.filename) not in seen:
                    state["records"].append(r)
                    seen.add((r.batch_id, r.filename))
            state["images"].update(imgs)
        return jsonify({"total": len(state["records"])})

    @app.route("/api/save_project", methods=["POST"])
    def api_save_project():
        body = request.get_json(force=True)
        proj = Path(body.get("project_path", str(get_default_save_dir() / "om_project.json")))
        proj.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": "2.1", "records": [r.to_project_dict() for r in state["records"]]}
        proj.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return jsonify({"saved": str(proj)})

    @app.route("/api/record/<int:idx>")
    def api_get_record(idx: int):
        if not (0 <= idx < len(state["records"])):
            return jsonify({"error": "invalid index"}), 404
        return jsonify(_serialize_record_full(idx, state["records"][idx]))

    @app.route("/api/record/<int:idx>/image")
    def api_record_image(idx: int):
        if not (0 <= idx < len(state["records"])):
            return Response(status=404)
        rec = state["records"][idx]
        img = state["images"].get(rec.file_path)
        if img is None:
            return Response(status=404)
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return Response(status=500)
        return Response(buf.tobytes(), mimetype="image/jpeg")

    @app.route("/api/record/<int:idx>/profile_png")
    def api_record_profile_png(idx: int):
        if not (0 <= idx < len(state["records"])):
            return Response(status=404)
        rec = state["records"][idx]
        tmp_buf = Path(get_default_save_dir()) / ".tmp_web_profile.png"
        save_profile_png(rec, tmp_buf)
        data = tmp_buf.read_bytes()
        tmp_buf.unlink(missing_ok=True)
        return Response(data, mimetype="image/png")

    @app.route("/api/record/<int:idx>/update", methods=["POST"])
    def api_update_record(idx: int):
        if not (0 <= idx < len(state["records"])):
            return jsonify({"error": "invalid index"}), 404
        rec: ImageAnalysisRecord = state["records"][idx]
        img = state["images"].get(rec.file_path)
        body = request.get_json(force=True)

        if "include_in_batch" in body:
            rec.include_in_batch = bool(body["include_in_batch"])
        if "mounting_mode" in body:
            rec.mounting_mode = str(body["mounting_mode"])
        if "theta_deg" in body:
            rec.theta_deg = float(body["theta_deg"])
        if "position_tag" in body:
            rec.position_tag = str(body["position_tag"])
        if "active_x_start" in body:
            rec.active_x_start = float(body["active_x_start"])
        if "active_x_end" in body:
            rec.active_x_end = float(body["active_x_end"])
        if "boundaries" in body:
            rec.boundaries = [
                BoundarySpline(name=b["name"], control_points=[tuple(pt) for pt in b["control_points"]])
                for b in body["boundaries"]
            ]
        if "exclusion_rois" in body:
            rec.exclusion_rois = [RectROI(**r) for r in body["exclusion_rois"]]
        if "polygon_rois" in body:
            rec.polygon_rois = [
                PolygonROI(points=[tuple(pt) for pt in p["points"]], kind=p.get("kind", "void"), label=p.get("label", ""))
                for p in body["polygon_rois"]
            ]
        if "two_point_scale" in body:
            tp = body["two_point_scale"]
            rec.scale = calibrate_two_points((tp["x1"], tp["y1"]), (tp["x2"], tp["y2"]), float(tp["length_um"]))
        if "preset_id" in body and body["preset_id"] != rec.preset_id:
            rec.preset_id = str(body["preset_id"])
            if img is not None and rec.scale is not None:
                rec.boundaries = find_initial_boundaries(img, rec.scale.um_per_px, preset_id=rec.preset_id)

        action = body.get("action")
        if action == "redetect" and img is not None and rec.scale is not None:
            rec.boundaries = find_initial_boundaries(img, rec.scale.um_per_px, preset_id=rec.preset_id)
        elif action == "ml_predict" and img is not None and rec.scale is not None:
            plugin = PLUGIN_REGISTRY.select_plugin()
            if plugin is not None:
                rec.boundaries = plugin.predict_boundaries(img, rec.scale.um_per_px, preset_id=rec.preset_id)
        elif action == "add_boundary" and len(rec.boundaries) >= 2:
            xs = np.linspace(0.0, max(1.0, float(rec.width - 1)), 15)
            gaps = [(float(np.mean(rec.boundaries[i + 1].evaluate(xs) - rec.boundaries[i].evaluate(xs))), i) for i in range(len(rec.boundaries) - 1)]
            _, best_i = max(gaps, key=lambda t: t[0])
            y_mid = 0.5 * (rec.boundaries[best_i].evaluate(xs) + rec.boundaries[best_i + 1].evaluate(xs))
            pts = [(round(float(x), 1), round(float(y), 1)) for x, y in zip(xs, y_mid)]
            rec.boundaries.insert(best_i + 1, BoundarySpline(name=f"M{len(rec.boundaries) + 1}", control_points=pts))
        elif action == "del_boundary" and len(rec.boundaries) > 2:
            rec.boundaries.pop(-2)
        elif action == "clear_rois":
            rec.exclusion_rois = [r for r in rec.exclusion_rois if r.kind != "exclusion"]
            rec.polygon_rois.clear()

        analyze_profiles(rec)
        if img is not None:
            evaluate_qc(img, rec)
        return jsonify(_serialize_record_full(idx, rec))

    @app.route("/api/batch/summary")
    def api_batch_summary():
        return jsonify({"batches": aggregate_batches(state["records"])})

    @app.route("/api/batch/comparison_png")
    def api_batch_comparison_png():
        summaries = aggregate_batches(state["records"])
        tmp_buf = Path(get_default_save_dir()) / ".tmp_web_batch_cmp.png"
        save_batch_comparison_png(summaries, tmp_buf)
        data = tmp_buf.read_bytes()
        tmp_buf.unlink(missing_ok=True)
        return Response(data, mimetype="image/png")

    @app.route("/api/tools/inverse_angle", methods=["POST"])
    def api_inverse_angle():
        body = request.get_json(force=True)
        return jsonify(estimate_cutting_angle_reference(float(body["t_gauge"]), float(body["t_raw"])))

    @app.route("/api/tools/bland_altman", methods=["POST"])
    def api_bland_altman():
        body = request.get_json(force=True)
        res = evaluate_manual_agreement(body.get("auto", []), body.get("manual", []))
        if res.get("valid"):
            tmp_buf = Path(get_default_save_dir()) / ".tmp_web_ba.png"
            save_bland_altman_png(res, tmp_buf)
            res["plot_b64"] = base64.b64encode(tmp_buf.read_bytes()).decode("ascii")
            tmp_buf.unlink(missing_ok=True)
        return jsonify(res)

    @app.route("/api/export", methods=["POST"])
    def api_export():
        body = request.get_json(force=True) or {}
        out_dir = Path(body.get("output_dir", str(get_default_save_dir() / "OM_outputs")))
        out_dir.mkdir(parents=True, exist_ok=True)
        xlsx = export_excel_report(state["records"], out_dir / "OM_cross_section_report.xlsx")
        state["last_xlsx"] = str(xlsx)
        summaries = aggregate_batches(state["records"])
        if summaries:
            save_batch_comparison_png(summaries, out_dir / "batch_comparison_chart.png")
        proj_path = out_dir / "om_project.json"
        proj_path.write_text(
            json.dumps({"version": "2.1", "records": [r.to_project_dict() for r in state["records"]]}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        for rec in state["records"]:
            if not rec.include_in_batch:
                continue
            stem = Path(rec.filename).stem
            export_profile_csv(rec, out_dir / "profiles_csv" / f"{stem}_profile.csv")
            img = state["images"].get(rec.file_path)
            if img is not None:
                save_overlay_png(img, rec, out_dir / "visuals_png" / f"{stem}_overlay.png")
            save_profile_png(rec, out_dir / "visuals_png" / f"{stem}_profile.png")
        return jsonify({"xlsx_path": str(xlsx), "project_path": str(proj_path)})

    @app.route("/api/export/download_xlsx")
    def api_download_xlsx():
        if not state["last_xlsx"] or not Path(state["last_xlsx"]).exists():
            return jsonify({"error": "먼저 내보내기를 실행하세요."}), 404
        return send_file(state["last_xlsx"], as_attachment=True, download_name="OM_cross_section_report.xlsx")

    return app
