import argparse
import fnmatch
import json
import sys
from pathlib import Path
from typing import List

from app_config import get_default_save_dir
from core.image_io import list_images_in_directory
from core.pipeline import analyze_image_file
from reporting.batch_aggregator import aggregate_batches
from reporting.excel_exporter import export_excel_report, export_profile_csv
from reporting.multi_batch_comparator import merge_project_files, save_batch_comparison_png
from reporting.visualizer import save_overlay_png, save_profile_png


def run_cli_batch(input_dir: Path, output_dir: Path, glob_pat: str = "*", max_visuals: int = 30) -> int:
    all_files = list_images_in_directory(input_dir, recursive=True)
    files = [f for f in all_files if fnmatch.fnmatch(f.name, glob_pat)]
    if not files:
        print(f"No matching images ({glob_pat}) found in {input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    images = {}
    for idx, fpath in enumerate(files, start=1):
        rec, img = analyze_image_file(fpath)
        records.append(rec)
        if len(images) < max_visuals:
            images[rec.file_path] = img
        if idx % 10 == 0 or idx == len(files):
            print(f"Processed {idx}/{len(files)} images...")

    xlsx_path = export_excel_report(records, output_dir / "OM_cross_section_report.xlsx")
    summaries = aggregate_batches(records)
    if summaries:
        save_batch_comparison_png(summaries, output_dir / "batch_comparison_chart.png")

    proj_path = output_dir / "om_project.json"
    proj_path.write_text(
        json.dumps({"version": "2.1", "records": [r.to_project_dict() for r in records]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    csv_dir = output_dir / "profiles_csv"
    vis_dir = output_dir / "visuals_png"
    for rec in records:
        stem = Path(rec.filename).stem
        export_profile_csv(rec, csv_dir / f"{stem}_profile.csv")
        if rec.file_path in images:
            save_overlay_png(images[rec.file_path], rec, vis_dir / f"{stem}_overlay.png")
            save_profile_png(rec, vis_dir / f"{stem}_profile.png")

    print(f"Batch complete: total={len(records)}\nExcel: {xlsx_path}\nProject: {proj_path}")
    return 0


def run_cli_merge_projects(project_paths: List[str], output_dir: Path) -> int:
    records, _ = merge_project_files(project_paths, recompute=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = export_excel_report(records, output_dir / "OM_merged_report.xlsx")
    summaries = aggregate_batches(records)
    if summaries:
        save_batch_comparison_png(summaries, output_dir / "batch_comparison_chart.png")
    print(f"Merged {len(records)} records from {len(project_paths)} projects -> {xlsx_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="OM Cross-Section Analyzer (v2.1)")
    parser.add_argument("--batch-input", type=str, default=None, help="Run headless CLI batch analysis on folder")
    parser.add_argument("--glob", type=str, default="*", help="Filename glob filter for --batch-input (e.g. '*_x300.jpg')")
    parser.add_argument("--merge-projects", nargs="+", default=None, help="Merge multiple .json projects into one report")
    parser.add_argument("--output-dir", type=str, default=str(get_default_save_dir() / "OM_outputs"), help="Output directory")
    parser.add_argument("--max-visuals", type=int, default=30, help="Max overlay/profile PNGs to save in CLI batch mode")
    parser.add_argument("--web", action="store_true", help="Launch offline-capable Flask Web UI")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web UI host")
    parser.add_argument("--port", type=int, default=8765, help="Web UI port")
    parser.add_argument("--preload-project", type=str, default=None, help="Preload .json project in Web UI")
    args = parser.parse_args()

    if args.batch_input:
        return run_cli_batch(Path(args.batch_input), Path(args.output_dir), glob_pat=args.glob, max_visuals=args.max_visuals)
    if args.merge_projects:
        return run_cli_merge_projects(args.merge_projects, Path(args.output_dir))
    if args.web:
        from web.server import create_web_app
        app = create_web_app(preload_project=args.preload_project)
        print(f"Starting OM Cross-Section Web UI at http://{args.host}:{args.port}", flush=True)
        app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)
        return 0

    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    win.raise_()
    win.activateWindow()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
