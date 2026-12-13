from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QInputDialog,
)

from app_config import BOUNDARY_COLORS
from core.models import BoundarySpline, ImageAnalysisRecord, PolygonROI, RectROI


class _ControlPointItem(QGraphicsEllipseItem):
    def __init__(self, b_idx: int, pt_idx: int, x: float, y: float, color: str, callback):
        r = 6.0
        super().__init__(-r, -r, 2 * r, 2 * r)
        self.b_idx = b_idx
        self.pt_idx = pt_idx
        self._callback = callback
        self.setPos(x, y)
        self.setBrush(QBrush(QColor(color)))
        self.setPen(QPen(QColor("#FFFFFF"), 1.5))
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(20)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self._callback(self.b_idx, self.pt_idx, value.x(), value.y())
        return super().itemChange(change, value)


class CrossSectionCanvas(QGraphicsView):
    """Interactive high-resolution canvas for spline editing, ROIs, active X-range, and 2-point scale."""

    geometry_changed = Signal()
    two_point_calibrated = Signal(float, float, float, float, float)  # x1, y1, x2, y2, length_um

    MODE_PAN = "pan"
    MODE_SPLINE = "spline"
    MODE_EXCLUSION = "exclusion"
    MODE_VOID = "void"
    MODE_ALTERED = "altered"
    MODE_SCALE_2PT = "scale_2pt"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

        self._record: Optional[ImageAnalysisRecord] = None
        self._img_w = 0
        self._img_h = 0
        self._mode = self.MODE_SPLINE

        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self._curve_items: List[QGraphicsPathItem] = []
        self._ctrl_items: List[_ControlPointItem] = []
        self._roi_items: List[QGraphicsItem] = []
        self._x_guide_items: List[QGraphicsLineItem] = []

        # Interactive drawing state
        self._drag_start: Optional[QPointF] = None
        self._temp_rect: Optional[QGraphicsRectItem] = None
        self._poly_pts: List[Tuple[float, float]] = []
        self._scale_pts: List[Tuple[float, float]] = []
        self._suppress_cb = False

    def set_edit_mode(self, mode: str) -> None:
        self._mode = mode
        self._poly_pts.clear()
        self._scale_pts.clear()
        if mode == self.MODE_PAN:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        else:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)

    def load_image_and_record(self, img_bgr: np.ndarray, record: ImageAnalysisRecord) -> None:
        self._record = record
        h, w = img_bgr.shape[:2]
        self._img_w, self._img_h = w, h
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self._scene.clear()
        self._curve_items.clear()
        self._ctrl_items.clear()
        self._roi_items.clear()
        self._x_guide_items.clear()

        self._pixmap_item = self._scene.addPixmap(QPixmap.fromImage(qimg))
        self._pixmap_item.setZValue(0)
        self._scene.setSceneRect(0, 0, w, h)
        self.redraw_overlays()
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def redraw_overlays(self) -> None:
        if self._record is None:
            return
        for item in self._curve_items + self._ctrl_items + self._roi_items + self._x_guide_items:
            if item.scene() is self._scene:
                self._scene.removeItem(item)
        self._curve_items.clear()
        self._ctrl_items.clear()
        self._roi_items.clear()
        self._x_guide_items.clear()

        # Active X-range guides
        if self._record.active_x_end > self._record.active_x_start:
            pen_x = QPen(QColor("#00E5FF"), 2.0, Qt.PenStyle.DashLine)
            for xv in (self._record.active_x_start, self._record.active_x_end):
                line = self._scene.addLine(xv, 0, xv, self._img_h, pen_x)
                line.setZValue(8)
                self._x_guide_items.append(line)

        # Exclusion ROIs
        for roi in self._record.exclusion_rois:
            col = QColor("#FF3B30") if roi.kind == "exclusion" else QColor("#FFD60A")
            pen = QPen(col, 2.0, Qt.PenStyle.DotLine)
            fill = QColor(col.red(), col.green(), col.blue(), 35)
            rect = self._scene.addRect(roi.x, roi.y, roi.w, roi.h, pen, QBrush(fill))
            rect.setZValue(9)
            self._roi_items.append(rect)

        # Polygon ROIs
        for poly in self._record.polygon_rois:
            if len(poly.points) >= 3:
                col = QColor("#00C7BE") if poly.kind == "void" else QColor("#FF9500")
                pen = QPen(col, 2.0)
                fill = QColor(col.red(), col.green(), col.blue(), 60)
                from PySide6.QtGui import QPolygonF
                qpoly = QPolygonF([QPointF(px, py) for px, py in poly.points])
                pitem = self._scene.addPolygon(qpoly, pen, QBrush(fill))
                pitem.setZValue(9)
                self._roi_items.append(pitem)

        # Boundary splines + control points
        self._suppress_cb = True
        xs = np.linspace(0, max(1, self._img_w - 1), min(max(self._img_w, 2), 400))
        for b_idx, sp in enumerate(self._record.boundaries):
            color = BOUNDARY_COLORS[b_idx % len(BOUNDARY_COLORS)]
            ys = sp.evaluate(xs)
            path = QPainterPath()
            path.moveTo(float(xs[0]), float(ys[0]))
            for x_v, y_v in zip(xs[1:], ys[1:]):
                path.lineTo(float(x_v), float(y_v))
            p_item = self._scene.addPath(path, QPen(QColor(color), 2.2))
            p_item.setZValue(15)
            self._curve_items.append(p_item)

            for pt_idx, (px, py) in enumerate(sp.control_points):
                cp = _ControlPointItem(b_idx, pt_idx, px, py, color, self._on_ctrl_moved)
                self._scene.addItem(cp)
                self._ctrl_items.append(cp)
        self._suppress_cb = False

    def _on_ctrl_moved(self, b_idx: int, pt_idx: int, new_x: float, new_y: float) -> None:
        if self._suppress_cb or self._record is None:
            return
        sp = self._record.boundaries[b_idx]
        clamped_x = max(0.0, min(float(self._img_w - 1), float(new_x)))
        clamped_y = max(0.0, min(float(self._img_h - 1), float(new_y)))
        # Enforce monotonic neighbor ordering at this x
        if b_idx > 0:
            y_above = float(self._record.boundaries[b_idx - 1].evaluate(np.array([clamped_x]))[0])
            clamped_y = max(clamped_y, y_above + 2.0)
        if b_idx < len(self._record.boundaries) - 1:
            y_below = float(self._record.boundaries[b_idx + 1].evaluate(np.array([clamped_x]))[0])
            clamped_y = min(clamped_y, y_below - 2.0)

        sp.control_points[pt_idx] = (round(clamped_x, 1), round(clamped_y, 1))
        # Redraw only this curve path for responsiveness
        xs = np.linspace(0, max(1, self._img_w - 1), min(max(self._img_w, 2), 400))
        ys = sp.evaluate(xs)
        path = QPainterPath()
        path.moveTo(float(xs[0]), float(ys[0]))
        for x_v, y_v in zip(xs[1:], ys[1:]):
            path.lineTo(float(x_v), float(y_v))
        if b_idx < len(self._curve_items):
            self._curve_items[b_idx].setPath(path)

    def mouseReleaseEvent(self, event):
        if self._mode == self.MODE_EXCLUSION and self._drag_start is not None and self._record is not None:
            end_pt = self.mapToScene(event.position().toPoint())
            rect = QRectF(self._drag_start, end_pt).normalized()
            if self._temp_rect is not None and self._temp_rect.scene() is self._scene:
                self._scene.removeItem(self._temp_rect)
            self._temp_rect = None
            self._drag_start = None
            if rect.width() > 5 and rect.height() > 5:
                self._record.exclusion_rois.append(
                    RectROI(x=rect.x(), y=rect.y(), w=rect.width(), h=rect.height(), kind="exclusion", label="결함 제외")
                )
                self.redraw_overlays()
                self.geometry_changed.emit()
            return
        super().mouseReleaseEvent(event)
        if self._mode == self.MODE_SPLINE and self._record is not None:
            self.geometry_changed.emit()

    def mousePressEvent(self, event):
        if self._record is None:
            return super().mousePressEvent(event)
        scene_pt = self.mapToScene(event.position().toPoint())

        if self._mode == self.MODE_EXCLUSION and event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = scene_pt
            self._temp_rect = self._scene.addRect(QRectF(scene_pt, scene_pt), QPen(QColor("#FF3B30"), 2.0, Qt.PenStyle.DashLine))
            return

        if self._mode in (self.MODE_VOID, self.MODE_ALTERED):
            if event.button() == Qt.MouseButton.LeftButton:
                self._poly_pts.append((float(scene_pt.x()), float(scene_pt.y())))
                return
            if event.button() == Qt.MouseButton.RightButton and len(self._poly_pts) >= 3:
                kind = "void" if self._mode == self.MODE_VOID else "altered"
                self._record.polygon_rois.append(PolygonROI(points=list(self._poly_pts), kind=kind))
                self._poly_pts.clear()
                self.redraw_overlays()
                self.geometry_changed.emit()
                return

        if self._mode == self.MODE_SCALE_2PT and event.button() == Qt.MouseButton.LeftButton:
            self._scale_pts.append((float(scene_pt.x()), float(scene_pt.y())))
            if len(self._scale_pts) == 2:
                (x1, y1), (x2, y2) = self._scale_pts
                self._scale_pts.clear()
                val, ok = QInputDialog.getDouble(self, "수동 2점 스케일 보정", "두 점 사이의 실제 길이 (µm):", 100.0, 0.1, 100000.0, 2)
                if ok:
                    self.two_point_calibrated.emit(x1, y1, x2, y2, val)
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._mode == self.MODE_EXCLUSION and self._drag_start is not None and self._temp_rect is not None:
            cur = self.mapToScene(event.position().toPoint())
            self._temp_rect.setRect(QRectF(self._drag_start, cur).normalized())
            return
        super().mouseMoveEvent(event)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else (1.0 / 1.15)
        self.scale(factor, factor)

    def add_boundary_line(self) -> None:
        """Add a new horizontal boundary spline at the midpoint of the widest layer (C5 multi-cell support)."""
        if self._record is None or len(self._record.boundaries) < 2:
            return
        xs = np.linspace(0, max(1, self._img_w - 1), 15)
        gaps = []
        for i in range(len(self._record.boundaries) - 1):
            y0 = self._record.boundaries[i].evaluate(xs)
            y1 = self._record.boundaries[i + 1].evaluate(xs)
            gaps.append((float(np.mean(y1 - y0)), i))
        _, idx = max(gaps, key=lambda t: t[0])
        y_mid = 0.5 * (self._record.boundaries[idx].evaluate(xs) + self._record.boundaries[idx + 1].evaluate(xs))
        pts = [(round(float(x), 1), round(float(y), 1)) for x, y in zip(xs, y_mid)]
        new_name = f"M{len(self._record.boundaries) + 1}"
        self._record.boundaries.insert(idx + 1, BoundarySpline(name=new_name, control_points=pts))
        self.redraw_overlays()
        self.geometry_changed.emit()

    def remove_last_boundary_line(self) -> None:
        """Remove the last interior boundary spline while keeping at least 2 boundaries (C5)."""
        if self._record is None or len(self._record.boundaries) <= 2:
            return
        self._record.boundaries.pop(-2)
        self.redraw_overlays()
        self.geometry_changed.emit()
