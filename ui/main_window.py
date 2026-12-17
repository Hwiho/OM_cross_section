import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QMainWindow,
    QMessageBox,
    QTabWidget,
)

from app_config import get_default_save_dir, load_machine_config, save_machine_config
from core.image_io import list_images_in_directory, load_microscope_image
from core.models import ImageAnalysisRecord
from core.pipeline import analyze_image_file
from core.profile_analyzer import analyze_profiles
from core.qc_validator import evaluate_qc
from reporting.multi_batch_comparator import load_project_records
from plugins.dl_arch import get_gpu_status_info
from plugins.ml_boundary_plugin import PLUGIN_REGISTRY
from plugins.train_dl_gpu import train_dl_gpu_from_projects
from plugins.train_ml_plugin import train_ml_plugin_from_projects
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
        act_dev = QAction("이 컴퓨터의 연산 장치 / ML 엔진 설정...", self)
        act_dev.triggered.connect(self._on_machine_config_dialog)
        m_plugin.addAction(act_dev)

        act_train = QAction("현재 프로젝트로 ML/GPU 학습 실행", self)
        act_train.triggered.connect(self._on_train_ml)
        m_plugin.addAction(act_train)

        act_ml = QAction("선택형 ML 플러그인 상태 확인", self)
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

    def _on_machine_config_dialog(self) -> None:
        gs = get_gpu_status_info()
        mcfg = load_machine_config()
        dlg = QDialog(self)
        dlg.setWindowTitle("이 컴퓨터의 연산 장치 / ML 엔진 설정")
        form = QFormLayout(dlg)

        dev_cb = QComboBox()
        for o in gs["device_options"]:
            dev_cb.addItem(o["label"], o["id"])
        idx = dev_cb.findData(mcfg["compute_device"])
        if idx >= 0:
            dev_cb.setCurrentIndex(idx)
        form.addRow("연산 장치:", dev_cb)

        eng_cb = QComboBox()
        for o in gs["train_engine_options"]:
            eng_cb.addItem(o["label"], o["id"])
        idx = eng_cb.findData(mcfg["train_engine"])
        if idx >= 0:
            eng_cb.setCurrentIndex(idx)
        form.addRow("학습 엔진:", eng_cb)

        inf_cb = QComboBox()
        for o in gs["inference_backend_options"]:
            inf_cb.addItem(o["label"], o["id"])
        idx = inf_cb.findData(mcfg["inference_backend"])
        if idx >= 0:
            inf_cb.setCurrentIndex(idx)
        form.addRow("추론 백엔드:", inf_cb)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            save_machine_config({
                "compute_device": dev_cb.currentData(),
                "train_engine": eng_cb.currentData(),
                "inference_backend": inf_cb.currentData(),
            })

    def _on_train_ml(self) -> None:
        if not self.records:
            QMessageBox.warning(self, "학습 불가", "먼저 검수된 이미지 프로젝트를 불러오세요.")
            return
        mcfg = load_machine_config()
        gs = get_gpu_status_info()
        engine = mcfg["train_engine"]
        if engine == "auto":
            engine = "dl_2dfpn" if gs["torch_installed"] else "sklearn_cpu"
        tmp_proj = get_default_save_dir() / ".tmp_gui_train_project.json"
        tmp_proj.write_text(
            json.dumps({"version": "2.1", "records": [r.to_project_dict() for r in self.records]}, ensure_ascii=False),
            encoding="utf-8",
        )
        try:
            if engine == "sklearn_cpu":
                res = train_ml_plugin_from_projects([tmp_proj])
                QMessageBox.information(self, "학습 완료", f"경량 CPU GBDT 학습 완료 ({res['n_images']}장, MAE={res['mae_after_um']} μm)")
            else:
                res = train_dl_gpu_from_projects([tmp_proj], epochs=50, device=mcfg["compute_device"])
                QMessageBox.information(
                    self, "GPU 딥러닝 학습 완료",
                    f"장치: {res['device_label']}\n이미지: {res['n_images']}장 | MAE: {res['mae_um']} μm\nONNX: {res['onnx_path']}",
                )
        finally:
            tmp_proj.unlink(missing_ok=True)

    def _on_plugin_info(self) -> None:
        gs = get_gpu_status_info()
        mcfg = load_machine_config()
        avail = PLUGIN_REGISTRY.available_plugins()
        names = ", ".join(p.name for p in avail) if avail else "없음 (미학습)"
        QMessageBox.information(
            self,
            "Phase 3 ML / GPU 상태",
            f"감지된 가속기: {gs['device_label']}\n"
            f"이 컴퓨터 설정: 장치={mcfg['compute_device']}, 엔진={mcfg['train_engine']}, 추론={mcfg['inference_backend']}\n"
            f"활성 학습 모델: {names}",
        )
