from typing import Dict, List, Optional

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app_config import BOUNDARY_COLORS, STACK_PRESETS, configure_matplotlib_korean
from core.boundary_finder import find_initial_boundaries
from core.models import ImageAnalysisRecord
from core.profile_analyzer import analyze_profiles
from core.qc_validator import evaluate_qc
from core.scale_manager import calibrate_two_points
from plugins.ml_boundary_plugin import PLUGIN_REGISTRY
from ui.canvas_widget import CrossSectionCanvas


class InspectorTab(QWidget):
    """[탭 1] 단면 측정 & 스플라인 검수 화면."""

    records_updated = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        configure_matplotlib_korean()
        self._records: List[ImageAnalysisRecord] = []
        self._images: Dict[str, np.ndarray] = {}
        self._current_idx: int = -1
        self._updating_ui = False

        self._build_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter)

        # ---- Left Panel: Image List + Filter ----
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("필터:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["전체 이미지", "집계 포함만", "QC 경고만"])
        self.filter_combo.currentIndexChanged.connect(self._refresh_image_table)
        filter_row.addWidget(self.filter_combo)
        left_lay.addLayout(filter_row)

        self.img_table = QTableWidget(0, 6)
        self.img_table.setHorizontalHeaderLabels(["포함", "파일명", "배율", "프리셋", "모드", "QC"])
        self.img_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.img_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.img_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.img_table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self.img_table.itemChanged.connect(self._on_table_item_changed)
        left_lay.addWidget(self.img_table)
        splitter.addWidget(left_w)

        # ---- Center Panel: Toolbar + Interactive Canvas ----
        center_w = QWidget()
        center_lay = QVBoxLayout(center_w)

        tool_row = QHBoxLayout()
        self.tool_combo = QComboBox()
        self.tool_combo.addItems([
            "스플라인 제어점 편집",
            "화면 이동 (팬)",
            "결함 제외 ROI 박스",
            "박리/공극 폴리곤 (우클릭 완료)",
            "변질부 폴리곤 (선택, 우클릭 완료)",
            "수동 2점 스케일 보정",
        ])
        self.tool_combo.currentIndexChanged.connect(self._on_tool_changed)
        tool_row.addWidget(QLabel("도구:"))
        tool_row.addWidget(self.tool_combo)

        self.btn_fit = QPushButton("화면 맞춤")
        self.btn_fit.clicked.connect(lambda: self.canvas.fitInView(self.canvas.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio))
        tool_row.addWidget(self.btn_fit)

        self.btn_redetect = QPushButton("경계선 자동 재탐색")
        self.btn_redetect.clicked.connect(self._on_redetect_boundaries)
        tool_row.addWidget(self.btn_redetect)

        self.btn_ml_predict = QPushButton("ML 플러그인 보정")
        self.btn_ml_predict.clicked.connect(self._on_ml_predict_boundaries)
        tool_row.addWidget(self.btn_ml_predict)

        self.btn_add_bnd = QPushButton("+ 경계선")
        self.btn_add_bnd.setToolTip("다층 적층 셀 등에서 경계선 추가 (C5)")
        self.btn_add_bnd.clicked.connect(self.canvas_add_boundary)
        tool_row.addWidget(self.btn_add_bnd)

        self.btn_del_bnd = QPushButton("- 경계선")
        self.btn_del_bnd.setToolTip("경계선 삭제")
        self.btn_del_bnd.clicked.connect(self.canvas_del_boundary)
        tool_row.addWidget(self.btn_del_bnd)

        self.btn_clear_roi = QPushButton("수동 ROI 초기화")
        self.btn_clear_roi.clicked.connect(self._on_clear_manual_rois)
        tool_row.addWidget(self.btn_clear_roi)
        center_lay.addLayout(tool_row)

        self.canvas = CrossSectionCanvas()
        self.canvas.geometry_changed.connect(self._recompute_current)
        self.canvas.two_point_calibrated.connect(self._on_two_point_calibrated)
        center_lay.addWidget(self.canvas, stretch=1)
        splitter.addWidget(center_w)

        # ---- Right Panel: Controls, Metrics, Profile Plot ----
        right_w = QWidget()
        right_lay = QVBoxLayout(right_w)

        ctrl_box = QGroupBox("측정 설정 및 보정")
        ctrl_lay = QVBoxLayout(ctrl_box)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("구조 프리셋:"))
        self.preset_combo = QComboBox()
        for pid, pspec in STACK_PRESETS.items():
            self.preset_combo.addItem(pspec.display_name, pid)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        row1.addWidget(self.preset_combo)
        ctrl_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("거치 모드:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("모드 A (절단면 정면: ×cos θ)", "A")
        self.mode_combo.addItem("모드 B (적층 수직·흐림: 무보정)", "B")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_or_theta_changed)
        row2.addWidget(self.mode_combo)

        row2.addWidget(QLabel("θ(°):"))
        self.theta_spin = QDoubleSpinBox()
        self.theta_spin.setRange(0.0, 45.0)
        self.theta_spin.setSingleStep(0.5)
        self.theta_spin.setValue(10.0)
        self.theta_spin.valueChanged.connect(self._on_mode_or_theta_changed)
        row2.addWidget(self.theta_spin)
        ctrl_lay.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("단면 범위:"))
        self.pos_combo = QComboBox()
        self.pos_combo.addItem("전체 단면", "full")
        self.pos_combo.addItem("상부 (U)", "U")
        self.pos_combo.addItem("하부 (L)", "L")
        self.pos_combo.addItem("고배율 부분 (상·하 무관)", "unknown")
        self.pos_combo.currentIndexChanged.connect(self._on_pos_changed)
        row3.addWidget(self.pos_combo)

        self.lbl_scale = QLabel("스케일: -")
        row3.addWidget(self.lbl_scale)
        ctrl_lay.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("가로 유효 구간 X (%):"))
        self.x_start_spin = QDoubleSpinBox()
        self.x_start_spin.setRange(0.0, 45.0)
        self.x_start_spin.setSingleStep(1.0)
        self.x_start_spin.setValue(4.0)
        self.x_start_spin.valueChanged.connect(self._on_x_range_changed)
        row4.addWidget(self.x_start_spin)
        row4.addWidget(QLabel("~"))
        self.x_end_spin = QDoubleSpinBox()
        self.x_end_spin.setRange(55.0, 100.0)
        self.x_end_spin.setSingleStep(1.0)
        self.x_end_spin.setValue(96.0)
        self.x_end_spin.valueChanged.connect(self._on_x_range_changed)
        row4.addWidget(self.x_end_spin)
        ctrl_lay.addLayout(row4)

        self.lbl_qc = QLabel("QC 상태: -")
        self.lbl_qc.setWordWrap(True)
        self.lbl_qc.setStyleSheet("padding: 4px; background: #F2F2F7; border-radius: 4px;")
        ctrl_lay.addWidget(self.lbl_qc)
        right_lay.addWidget(ctrl_box)

        # Layer thickness table
        self.layer_table = QTableWidget(0, 4)
        self.layer_table.setHorizontalHeaderLabels(["층명", "경계간(기본, µm)", "공극제외(µm)", "유효폭(µm)"])
        self.layer_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        right_lay.addWidget(self.layer_table, stretch=2)

        # Etching & LOD summary label
        self.lbl_etch = QLabel("양극 식각 / LOD: -")
        self.lbl_etch.setWordWrap(True)
        right_lay.addWidget(self.lbl_etch)

        # Embedded Matplotlib profile figure
        self.fig = Figure(figsize=(5, 2.8), dpi=100)
        self.fig_canvas = FigureCanvasQTAgg(self.fig)
        right_lay.addWidget(self.fig_canvas, stretch=2)

        splitter.addWidget(right_w)
        splitter.setSizes([280, 620, 420])

    def set_data(self, records: List[ImageAnalysisRecord], images: Dict[str, np.ndarray]) -> None:
        self._records = records
        self._images = images
        self._refresh_image_table()
        if self._records:
            self.img_table.selectRow(0)

    def _refresh_image_table(self) -> None:
        self._updating_ui = True
        self.img_table.setRowCount(0)
        f_idx = self.filter_combo.currentIndex()
        for idx, rec in enumerate(self._records):
            if f_idx == 1 and not rec.include_in_batch:
                continue
            if f_idx == 2 and not rec.qc.warnings:
                continue
            r = self.img_table.rowCount()
            self.img_table.insertRow(r)

            chk = QTableWidgetItem()
            chk.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            chk.setCheckState(Qt.CheckState.Checked if rec.include_in_batch else Qt.CheckState.Unchecked)
            chk.setData(Qt.ItemDataRole.UserRole, idx)
            self.img_table.setItem(r, 0, chk)

            self.img_table.setItem(r, 1, QTableWidgetItem(rec.filename))
            mag = (rec.scale.detected_mag or rec.scale.filename_mag) if rec.scale else None
            self.img_table.setItem(r, 2, QTableWidgetItem(f"x{mag}" if mag else "-"))
            self.img_table.setItem(r, 3, QTableWidgetItem(rec.preset_id))
            self.img_table.setItem(r, 4, QTableWidgetItem(rec.mounting_mode))
            qc_txt = "제외" if not rec.is_cross_section else (f"경고({len(rec.qc.warnings)})" if rec.qc.warnings else "정상")
            self.img_table.setItem(r, 5, QTableWidgetItem(qc_txt))
        self._updating_ui = False

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_ui or item.column() != 0:
            return
        rec_idx = item.data(Qt.ItemDataRole.UserRole)
        if rec_idx is not None and 0 <= rec_idx < len(self._records):
            self._records[rec_idx].include_in_batch = item.checkState() == Qt.CheckState.Checked
            self.records_updated.emit()

    def _on_table_selection_changed(self) -> None:
        rows = self.img_table.selectionModel().selectedRows()
        if not rows:
            return
        row = rows[0].row()
        item0 = self.img_table.item(row, 0)
        if item0 is None:
            return
        rec_idx = item0.data(Qt.ItemDataRole.UserRole)
        if rec_idx is not None:
            self.select_record(rec_idx)

    def select_record(self, rec_idx: int) -> None:
        if not (0 <= rec_idx < len(self._records)):
            return
        self._current_idx = rec_idx
        rec = self._records[rec_idx]
        img = self._images.get(rec.file_path)

        self._updating_ui = True
        p_idx = self.preset_combo.findData(rec.preset_id)
        if p_idx >= 0:
            self.preset_combo.setCurrentIndex(p_idx)
        m_idx = self.mode_combo.findData(rec.mounting_mode)
        if m_idx >= 0:
            self.mode_combo.setCurrentIndex(m_idx)
        self.theta_spin.setValue(rec.theta_deg)
        pos_idx = self.pos_combo.findData(rec.position_tag)
        if pos_idx >= 0:
            self.pos_combo.setCurrentIndex(pos_idx)
        if rec.width > 0:
            self.x_start_spin.setValue(round(rec.active_x_start / rec.width * 100.0, 1))
            self.x_end_spin.setValue(round(rec.active_x_end / rec.width * 100.0, 1))
        self._updating_ui = False

        if img is not None:
            self.canvas.load_image_and_record(img, rec)
        self._update_metrics_display()

    def _on_tool_changed(self, idx: int) -> None:
        modes = [
            CrossSectionCanvas.MODE_SPLINE,
            CrossSectionCanvas.MODE_PAN,
            CrossSectionCanvas.MODE_EXCLUSION,
            CrossSectionCanvas.MODE_VOID,
            CrossSectionCanvas.MODE_ALTERED,
            CrossSectionCanvas.MODE_SCALE_2PT,
        ]
        if 0 <= idx < len(modes):
            self.canvas.set_edit_mode(modes[idx])

    def canvas_add_boundary(self) -> None:
        self.canvas.add_boundary_line()

    def canvas_del_boundary(self) -> None:
        self.canvas.remove_last_boundary_line()

    def _on_clear_manual_rois(self) -> None:
        if self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        rec.exclusion_rois = [r for r in rec.exclusion_rois if r.kind != "exclusion"]
        rec.polygon_rois.clear()
        self.canvas.redraw_overlays()
        self._recompute_current()

    def _on_preset_changed(self) -> None:
        if self._updating_ui or self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        rec.preset_id = self.preset_combo.currentData()
        self._on_redetect_boundaries()

    def _on_redetect_boundaries(self) -> None:
        if self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        img = self._images.get(rec.file_path)
        if img is None or rec.scale is None:
            return
        rec.boundaries = find_initial_boundaries(img, rec.scale.um_per_px, preset_id=rec.preset_id)
        self.canvas.redraw_overlays()
        self._recompute_current()

    def _on_ml_predict_boundaries(self) -> None:
        if self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        img = self._images.get(rec.file_path)
        if img is None or rec.scale is None:
            return
        plugin = PLUGIN_REGISTRY.select_plugin()
        if plugin is None:
            return
        rec.boundaries = plugin.predict_boundaries(img, rec.scale.um_per_px, preset_id=rec.preset_id)
        self.canvas.redraw_overlays()
        self._recompute_current()

    def _on_mode_or_theta_changed(self) -> None:
        if self._updating_ui or self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        rec.mounting_mode = self.mode_combo.currentData()
        rec.theta_deg = float(self.theta_spin.value())
        self._recompute_current()

    def _on_pos_changed(self) -> None:
        if self._updating_ui or self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        rec.position_tag = self.pos_combo.currentData()
        self.records_updated.emit()

    def _on_x_range_changed(self) -> None:
        if self._updating_ui or self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        if rec.width <= 0:
            return
        rec.active_x_start = round(rec.width * self.x_start_spin.value() / 100.0, 1)
        rec.active_x_end = round(rec.width * self.x_end_spin.value() / 100.0, 1)
        self.canvas.redraw_overlays()
        self._recompute_current()

    def _on_two_point_calibrated(self, x1: float, y1: float, x2: float, y2: float, length_um: float) -> None:
        if self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        rec.scale = calibrate_two_points((x1, y1), (x2, y2), length_um)
        self._recompute_current()

    def _recompute_current(self) -> None:
        if self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        img = self._images.get(rec.file_path)
        analyze_profiles(rec)
        if img is not None:
            evaluate_qc(img, rec)
        self._update_metrics_display()
        self.records_updated.emit()

    def _update_metrics_display(self) -> None:
        if self._current_idx < 0:
            return
        rec = self._records[self._current_idx]
        if rec.scale:
            self.lbl_scale.setText(f"스케일: {rec.scale.um_per_px:.4f} µm/px ({rec.scale.source})")
        else:
            self.lbl_scale.setText("스케일: -")

        qc_lines = [rec.qc.focus_note] + rec.qc.warnings
        self.lbl_qc.setText("\n".join(x for x in qc_lines if x) or "QC 정상")

        self.layer_table.setRowCount(len(rec.layer_stats))
        for i, st in enumerate(rec.layer_stats):
            self.layer_table.setItem(i, 0, QTableWidgetItem(st.layer_label))
            self.layer_table.setItem(i, 1, QTableWidgetItem(f"{st.corr_mean_um:.2f} ± {st.corr_std_um:.2f}"))
            self.layer_table.setItem(i, 2, QTableWidgetItem(f"{st.solid_mean_um:.2f} ± {st.solid_std_um:.2f}"))
            self.layer_table.setItem(i, 3, QTableWidgetItem(f"{st.valid_width_um:.1f}"))

        if rec.etching_results:
            etch_lines = []
            for er in rec.etching_results.values():
                etch_lines.append(
                    f"[{er.layer_label}] 비식각 {er.intact_mean_um:.1f}±{er.intact_std_um:.1f} µm | "
                    f"LOD={er.lod_um:.1f} µm ({er.lod_pct:.1f}%) | 검출 홈 {len(er.grooves)}개"
                )
            self.lbl_etch.setText("\n".join(etch_lines))
        else:
            self.lbl_etch.setText("양극 식각 / LOD: 해당 없음")

        # Update embedded profile plot
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        for i, st in enumerate(rec.layer_stats):
            if st.s_um and st.t_corr_um:
                ax.plot(st.s_um, st.t_corr_um, label=st.layer_label, color=BOUNDARY_COLORS[i % len(BOUNDARY_COLORS)], linewidth=1.2)
        ax.set_xlabel("s (μm)", fontsize=8)
        ax.set_ylabel("두께 (μm)", fontsize=8)
        ax.grid(True, alpha=0.3)
        if rec.layer_stats:
            ax.legend(loc="best", fontsize=7, ncol=2)
        self.fig.tight_layout()
        self.fig_canvas.draw_idle()
