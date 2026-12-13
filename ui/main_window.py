import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QMainWindow, QMessageBox, QTabWidget

from app_config import get_default_save_dir
from core.image_io import list_images_in_directory, load_microscope_image
from core.models import ImageAnalysisRecord
from core.pipeline import analyze_image_file
from core.profile_analyzer import analyze_profiles
from core.qc_validator import evaluate_qc
from reporting.multi_batch_comparator import load_project_records
from plugins.ml_boundary_plugin import PLUGIN_REGISTRY
from ui.batch_report_tab import BatchReportTab
from ui.inspector_tab import InspectorTab


class MainWindow(QMainWindow):
    """2탭 집중형 PySide6 MVP 메인 윈도우."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("OM Cross-Section Analyzer (v2.1 MVP — 전고체 바이셀 단면 자동 측정)")
        self.resize(1380, 860)

        self.records: List[ImageAnalysisRecord] = []
        self.images: Dict[str, np.ndarray] = {}

        self.tabs = QTabWidget()
        self.inspector_tab = InspectorTab()
        self.batch_tab = BatchReportTab()
        self.tabs.addTab(self.inspector_tab, "1. 단면 측정 & 스플라인 검수")
        self.tabs.addTab(self.batch_tab, "2. 배치 집계 & 검증·Excel 출력")
        self.setCentralWidget(self.tabs)

        self.inspector_tab.records_updated.connect(self.batch_tab.refresh_summary)
        self._build_menu()

    def _build_menu(self) -> None:
        mb = self.menuBar()
        m_file = mb.addMenu("파일")

        act_folder = QAction("폴더 열기 (배치 일괄 분석)", self)
        act_folder.triggered.connect(self._on_open_folder)
        m_file.addAction(act_folder)

        act_files = QAction("이미지 파일 추가", self)
        act_files.triggered.connect(self._on_open_files)
        m_file.addAction(act_files)

        m_file.addSeparator()
        act_save_proj = QAction("프로젝트 저장 (.json)", self)
        act_save_proj.triggered.connect(self._on_save_project)
        m_file.addAction(act_save_proj)

        act_load_proj = QAction("프로젝트 불러오기 (.json)", self)
        act_load_proj.triggered.connect(self._on_load_project)
        m_file.addAction(act_load_proj)

        act_merge_proj = QAction("프로젝트 병합 추가 (.json — 다중 배치 누적 비교)", self)
        act_merge_proj.triggered.connect(self._on_merge_project)
        m_file.addAction(act_merge_proj)

        m_plugin = mb.addMenu("플러그인 (Phase 3)")
        act_ml = QAction("선택형 경량 ML 플러그인 상태 확인", self)
        act_ml.triggered.connect(self._on_plugin_info)
        m_plugin.addAction(act_ml)

    def load_image_paths(self, paths: List[Path]) -> None:
        for p in paths:
            try:
                rec, img = analyze_image_file(p)
                self.records.append(rec)
                self.images[rec.file_path] = img
            except Exception as exc:
                print(f"[WARN] Failed to load {p}: {exc}")
        self.inspector_tab.set_data(self.records, self.images)
        self.batch_tab.set_data(self.records, self.images)

    def _on_open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "현미경 이미지 폴더 선택", str(get_default_save_dir()))
        if not folder:
            return
        files = list_images_in_directory(folder, recursive=True)
        if not files:
            QMessageBox.warning(self, "이미지 없음", "선택한 폴더에서 지원 이미지(TIF/PNG/BMP/JPG)를 찾지 못했습니다.")
            return
        self.records.clear()
        self.images.clear()
        self.load_image_paths(files)

    def _on_open_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "현미경 이미지 선택", str(get_default_save_dir()), "Images (*.tif *.tiff *.png *.bmp *.jpg *.jpeg)"
        )
        if files:
            self.load_image_paths([Path(f) for f in files])

    def _on_save_project(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "프로젝트 저장", str(get_default_save_dir() / "om_project.json"), "JSON (*.json)"
        )
        if not path:
            return
        payload = {"version": "2.1", "records": [r.to_project_dict() for r in self.records]}
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _on_load_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "프로젝트 불러오기", str(get_default_save_dir()), "JSON (*.json)")
        if not path:
            return
        self.records, self.images = load_project_records(path, recompute=True)
        self.inspector_tab.set_data(self.records, self.images)
        self.batch_tab.set_data(self.records, self.images)

    def _on_merge_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "병합할 프로젝트 선택", str(get_default_save_dir()), "JSON (*.json)")
        if not path:
            return
        new_recs, new_imgs = load_project_records(path, recompute=True)
        seen = {(r.batch_id, r.filename) for r in self.records}
        for r in new_recs:
            if (r.batch_id, r.filename) not in seen:
                self.records.append(r)
                seen.add((r.batch_id, r.filename))
        self.images.update(new_imgs)
        self.inspector_tab.set_data(self.records, self.images)
        self.batch_tab.set_data(self.records, self.images)

    def _on_plugin_info(self) -> None:
        avail = PLUGIN_REGISTRY.available_plugins()
        if not avail:
            QMessageBox.information(
                self,
                "Phase 3 ML 플러그인",
                "현재 설치된 선택형 ML 플러그인이 없습니다.\n"
                "코어 앱은 딥러닝 없이 경량 고전 DP + 스플라인 엔진으로 정상 동작하며,\n"
                "실사용 검수 데이터 30~50장 축적 후 Phase 3 플러그인을 연동할 수 있습니다.",
            )
        else:
            names = ", ".join(p.name for p in avail)
            QMessageBox.information(self, "Phase 3 ML 플러그인", f"활성 플러그인: {names}")
