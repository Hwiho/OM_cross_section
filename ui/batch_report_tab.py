from pathlib import Path
from typing import Dict, List

import numpy as np
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app_config import STANDARD_BICELL_REPORT_SLOTS, get_default_save_dir
from core.models import ImageAnalysisRecord
from core.profile_analyzer import estimate_cutting_angle_reference
from reporting.batch_aggregator import aggregate_batches, evaluate_manual_agreement
from reporting.excel_exporter import export_excel_report, export_profile_csv
from reporting.multi_batch_comparator import save_batch_comparison_png
from reporting.visualizer import save_bland_altman_png, save_overlay_png, save_profile_png


class BatchReportTab(QWidget):
    """[탭 2] 배치 집계, 참고용 역산기(C4), 수작업 대조 검증(N19) & Excel/CSV/PNG 내보내기."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._records: List[ImageAnalysisRecord] = []
        self._images: Dict[str, np.ndarray] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # ---- 1. Batch Summary Table ----
        batch_box = QGroupBox("배치별 통합 요약 (유효 측정 폭 가중 평균 ± 셀 내 위치 간 표준편차)")
        batch_lay = QVBoxLayout(batch_box)
        self.batch_table = QTableWidget(0, 9)
        self.batch_table.setHorizontalHeaderLabels([
            "배치명", "셀/이미지", "유효폭(µm)", "양극(비식각)", "양극(식각잔여)", "SE(통합)", "음극(통합)", "중심집전체", "평균LOD(µm)"
        ])
        self.batch_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        batch_lay.addWidget(self.batch_table)
        self.lbl_stat_note = QLabel("통계 주석: -")
        self.lbl_stat_note.setWordWrap(True)
        batch_lay.addWidget(self.lbl_stat_note)
        layout.addWidget(batch_box, stretch=2)

        # ---- 2. Reference Cutting-Angle Inverse Calculator (C4) ----
        inv_box = QGroupBox("참고용 절단각 역산 계산기 (C4 — θ에 자동 적용되지 않음)")
        inv_lay = QHBoxLayout(inv_box)
        inv_lay.addWidget(QLabel("실측 총두께 T_gauge (µm):"))
        self.spin_gauge = QDoubleSpinBox()
        self.spin_gauge.setRange(1.0, 10000.0)
        self.spin_gauge.setValue(290.0)
        inv_lay.addWidget(self.spin_gauge)

        inv_lay.addWidget(QLabel("영상 겉보기 평균 총두께 (µm):"))
        self.spin_raw_total = QDoubleSpinBox()
        self.spin_raw_total.setRange(1.0, 10000.0)
        self.spin_raw_total.setValue(296.0)
        inv_lay.addWidget(self.spin_raw_total)

        self.btn_calc_angle = QPushButton("참고각 계산")
        self.btn_calc_angle.clicked.connect(self._on_calc_angle)
        inv_lay.addWidget(self.btn_calc_angle)

        self.lbl_angle_res = QLabel("결과: -")
        inv_lay.addWidget(self.lbl_angle_res, stretch=1)
        layout.addWidget(inv_box)

        # ---- 3. Manual SW Reference Verification Panel (N19) ----
        ver_box = QGroupBox("기존 현미경 SW 수작업 측정값 대조 검증 (Bland-Altman, N19)")
        ver_lay = QVBoxLayout(ver_box)
        self.ver_table = QTableWidget(3, 3)
        self.ver_table.setHorizontalHeaderLabels(["항목/파일명", "자동 측정값 (µm)", "수작업 측정값 (µm)"])
        self.ver_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        ver_lay.addWidget(self.ver_table)

        ver_btn_row = QHBoxLayout()
        self.btn_add_ver_row = QPushButton("+ 비교 행 추가")
        self.btn_add_ver_row.clicked.connect(lambda: self.ver_table.insertRow(self.ver_table.rowCount()))
        ver_btn_row.addWidget(self.btn_add_ver_row)

        self.btn_eval_ba = QPushButton("일치도(Bland-Altman) 계산")
        self.btn_eval_ba.clicked.connect(self._on_eval_bland_altman)
        ver_btn_row.addWidget(self.btn_eval_ba)

        self.lbl_ba_res = QLabel("일치도 결과: -")
        ver_btn_row.addWidget(self.lbl_ba_res, stretch=1)
        ver_lay.addLayout(ver_btn_row)
        layout.addWidget(ver_box, stretch=2)

        # ---- 4. Export Bar ----
        exp_row = QHBoxLayout()
        self.btn_export_all = QPushButton("통합 Excel (.xlsx) + CSV + 오버레이/프로파일 PNG 일괄 내보내기")
        self.btn_export_all.setStyleSheet("font-weight: bold; padding: 8px;")
        self.btn_export_all.clicked.connect(self._on_export_dialog)
        exp_row.addWidget(self.btn_export_all)
        layout.addLayout(exp_row)

    def set_data(self, records: List[ImageAnalysisRecord], images: Dict[str, np.ndarray]) -> None:
        self._records = records
        self._images = images
        self.refresh_summary()

    def refresh_summary(self) -> None:
        summaries = aggregate_batches(self._records)
        self.batch_table.setRowCount(len(summaries))
        notes = []
        raw_totals = [r.total_thickness_raw_um for r in self._records if r.include_in_batch and r.total_thickness_raw_um > 0]
        if raw_totals:
            self.spin_raw_total.setValue(round(float(np.mean(raw_totals)), 2))

        for i, b in enumerate(summaries):
            self.batch_table.setItem(i, 0, QTableWidgetItem(b["batch_id"]))
            self.batch_table.setItem(i, 1, QTableWidgetItem(f"{b['n_cells']}셀 / {b['n_images']}장"))
            self.batch_table.setItem(i, 2, QTableWidgetItem(f"{b['total_valid_width_um']:.1f}"))
            for col_i, sk in enumerate(["cathode_intact", "cathode_etched", "se", "anode", "center_cc"], start=3):
                sd = b["slots"][sk]
                txt = "-" if sd["weighted_mean_um"] is None else f"{sd['weighted_mean_um']:.1f} ± {sd['location_std_um']:.1f}"
                self.batch_table.setItem(i, col_i, QTableWidgetItem(txt))
            lod_txt = "-" if b["mean_lod_um"] is None else f"{b['mean_lod_um']:.2f}"
            self.batch_table.setItem(i, 8, QTableWidgetItem(lod_txt))
            notes.append(f"[{b['batch_id']}] {b['stat_note']}")
        self.lbl_stat_note.setText("\n".join(notes) if notes else "집계 대상 이미지가 없습니다.")

    def _on_calc_angle(self) -> None:
        res = estimate_cutting_angle_reference(self.spin_gauge.value(), self.spin_raw_total.value())
        self.lbl_angle_res.setText(res["message"])

    def _on_eval_bland_altman(self) -> None:
        autos, manuals = [], []
        for r in range(self.ver_table.rowCount()):
            it_a = self.ver_table.item(r, 1)
            it_m = self.ver_table.item(r, 2)
            if it_a and it_m:
                try:
                    autos.append(float(it_a.text()))
                    manuals.append(float(it_m.text()))
                except ValueError:
                    continue
        res = evaluate_manual_agreement(autos, manuals)
        if not res.get("valid"):
            self.lbl_ba_res.setText(res.get("message", "입력 부족"))
            return
        self.lbl_ba_res.setText(
            f"n={res['n']} | Bias={res['bias_um']:+.2f} µm | 95% LoA=[{res['loa_lower_um']:+.2f}, {res['loa_upper_um']:+.2f}] µm | "
            f"MAE={res['mae_um']:.2f} µm ({res['mape_pct']:.1f}%)"
        )

    def _on_export_dialog(self) -> None:
        out_dir = QFileDialog.getExistingDirectory(self, "내보내기 폴더 선택", str(get_default_save_dir()))
        if not out_dir:
            return
        xlsx_path = self.export_all_to_directory(Path(out_dir))
        QMessageBox.information(self, "내보내기 완료", f"리포트가 저장되었습니다:\n{xlsx_path}")

    def export_all_to_directory(self, out_dir: Path, max_visuals: int = 100) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        xlsx_path = export_excel_report(self._records, out_dir / "OM_cross_section_report.xlsx")
        summaries = aggregate_batches(self._records)
        if summaries:
            save_batch_comparison_png(summaries, out_dir / "batch_comparison_chart.png")
        csv_dir = out_dir / "profiles_csv"
        vis_dir = out_dir / "visuals_png"
        saved_vis = 0
        for rec in self._records:
            if not (rec.include_in_batch and rec.is_cross_section):
                continue
            stem = Path(rec.filename).stem
            export_profile_csv(rec, csv_dir / f"{stem}_profile.csv")
            if saved_vis < max_visuals:
                img = self._images.get(rec.file_path)
                if img is not None:
                    save_overlay_png(img, rec, vis_dir / f"{stem}_overlay.png")
                save_profile_png(rec, vis_dir / f"{stem}_profile.png")
                saved_vis += 1
        return xlsx_path
