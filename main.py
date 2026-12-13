import argparse
import sys
from pathlib import Path

from app_config import get_default_save_dir
from core.image_io import list_images_in_directory
from core.pipeline import analyze_image_file
from reporting.excel_exporter import export_excel_report, export_profile_csv
from reporting.visualizer import save_overlay_png, save_profile_png


def run_cli_batch(input_dir: Path, output_dir: Path, max_visuals: int = 12) -> int:
    files = list_images_in_directory(input_dir, recursive=True)
    if not files:
        print(f"No supported images found in {input_dir}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    images = {}
    for idx, fpath in enumerate(files, start=1):
        rec, img = analyze_image_file(fpath)
        records.append(rec)
        if rec.include_in_batch and rec.is_cross_section and len(images) < max_visuals:
            images[rec.file_path] = img
        if idx % 20 == 0 or idx == len(files):
            print(f"Processed {idx}/{len(files)} images...")

    xlsx_path = export_excel_report(records, output_dir / "OM_cross_section_report.xlsx")
    csv_dir = output_dir / "profiles_csv"
    vis_dir = output_dir / "visuals_png"

    n_included = 0
    n_excluded = 0
    for rec in records:
        if rec.include_in_batch and rec.is_cross_section:
            n_included += 1
            stem = Path(rec.filename).stem
            export_profile_csv(rec, csv_dir / f"{stem}_profile.csv")
            if rec.file_path in images:
                save_overlay_png(images[rec.file_path], rec, vis_dir / f"{stem}_overlay.png")
                save_profile_png(rec, vis_dir / f"{stem}_profile.png")
        else:
            n_excluded += 1

    print(
        f"Batch complete: total={len(records)}, included={n_included}, excluded_non_cs={n_excluded}\n"
        f"Excel report: {xlsx_path}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="OM Cross-Section Analyzer (v2.1 MVP)")
    parser.add_argument("--batch-input", type=str, default=None, help="Run headless CLI batch analysis on folder")
    parser.add_argument("--output-dir", type=str, default=str(get_default_save_dir() / "OM_outputs"), help="Output directory for CLI batch mode")
    parser.add_argument("--max-visuals", type=int, default=12, help="Max overlay/profile PNGs to save in CLI batch mode")
    args = parser.parse_args()

    if args.batch_input:
        return run_cli_batch(Path(args.batch_input), Path(args.output_dir), max_visuals=args.max_visuals)

    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
