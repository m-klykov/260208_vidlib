import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QBrush

from .f_slam_tracker import FilterSlamTracker
from .m_slam_long import SlamLongModel, CLS_ROAD, CLS_OBST, CLS_MOVING

# цвета классов точек (BGR для OpenCV)
_CV_COLORS = {
    CLS_ROAD: (60, 200, 60),
    CLS_OBST: (40, 40, 255),
    CLS_MOVING: (255, 0, 255),
}


class FilterSlamTracker2(FilterSlamTracker):
    """
    SLAM Tracker 2: модель по длинной истории точек (SlamLongModel).
    Показывает классы точек (дорога / препятствие / движущаяся), маску застывшей части кадра
    (корпус дрона, экранная графика), контуры независимо движущихся объектов, радар и вид сбоку по высоте над землёй.
    Старый фильтр «SLAM Tracker» (SlamCv2dModel) остаётся без изменений.
    """
    model_class = SlamLongModel
    filter_name = "SLAM Tracker 2"

    def get_params_metadata(self):
        meta = super().get_params_metadata()
        meta["show_masks"] = {"type": "bool", "default": True}
        return meta

    # --- ОБРАБОТКА КАДРА ---

    def process(self, frame, idx):
        model = self.interactive_model
        model.set_params(self.get_params())
        model.update(frame, idx)

        if self.focused:
            self._draw_area(frame)

        if self.get_param("show_masks"):
            self._draw_masks(frame)

        if self.get_param("show_points"):
            self._draw_motion_cv(frame)

        if self.get_param("show_horizon"):
            self._draw_horizon_cv(frame)

        if self.get_param("show_velocity"):
            self._draw_velocity_cv(frame)

        return frame

    # --- ОТРИСОВКА CV2 ---

    def _draw_masks(self, frame):
        model = self.interactive_model
        fm = model.get_frozen_mask()
        if fm is not None and fm.shape[:2] == frame.shape[:2] and fm.any():
            overlay = frame.copy()
            overlay[fm > 0] = (255, 120, 0)
            cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

        mm = model.get_mover_mask()
        if mm is not None and mm.shape[:2] == frame.shape[:2] and mm.any():
            cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, cnts, -1, (255, 0, 255), max(2, frame.shape[0] // 270))

    def _draw_motion_cv(self, frame):
        pts = self.interactive_model.get_points()
        h, w = frame.shape[:2]
        k = max(h / 540.0, 0.5)
        r = max(2, int(2 * k))

        for p in pts:
            x, y = map(int, p['pt'])
            color = _CV_COLORS.get(p['cls'])
            if color is None:  # неизвестный класс: градиент по возрасту
                t = min(p['age'] / 50, 1.0)
                color = (int(160 + 60 * t), int(160 - 60 * t), int(160 - 60 * t))
            cv2.circle(frame, (x, y), r, color, -1)

        foe = self.interactive_model.get_foe()
        if foe is not None:  # найденный горизонт и центр расширения потока (голубое)
            fx, fy = int(foe[0]), int(foe[1])
            cv2.line(frame, (0, fy), (w, fy), (255, 255, 0), 1)
            cv2.drawMarker(frame, (fx, fy), (255, 255, 0), cv2.MARKER_CROSS, int(24 * k), 2)

        counts = self.interactive_model.get_class_counts()
        cal = self.interactive_model.get_calibration()
        turning = " TURN" if getattr(self.interactive_model, "turning", False) else ""
        if not cal.get("ok", True):
            turning += " UNCAL"
        status = (f"SLAM2: pts {len(pts)} | road {counts[CLS_ROAD]} obst {counts[CLS_OBST]} "
                  f"move {counts[CLS_MOVING]} | horizon y={cal['horizon_y']:.0f} foe x={cal['foe_x']:.0f}{turning}"
                  if cal['horizon_y'] is not None else f"SLAM2: pts {len(pts)}")

        bar_h = int(30 * k)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        cv2.putText(frame, status, (int(15 * k), h - int(8 * k)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7 * k, (255, 255, 255), max(1, int(1.5 * k)), cv2.LINE_AA)

    # --- ОТРИСОВКА QPAINTER: радар и вид сбоку по новым 3D-точкам ---

    def _panel_rect(self, viewport_rect, second):
        vw, vh = viewport_rect.width(), viewport_rect.height()
        m_size = int(min(vw, vh) * self.get_param("map_size"))
        m_x = viewport_rect.right() - m_size - int(vw * 0.02)
        m_y = int(vh * self.get_param("map_pos_y")) + viewport_rect.top()
        if second:
            return QRectF(m_x, m_y + m_size + 10, m_size, m_size * 0.6)
        return QRectF(m_x, m_y, m_size, m_size)

    def _draw_radar_map(self, painter, idx, viewport_rect):
        if not self.get_param("show_map"):
            return
        rect = self._panel_rect(viewport_rect, False)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(100, 100, 100, 200), 2))
        painter.setBrush(QBrush(QColor(20, 25, 30, 180)))
        painter.drawRoundedRect(rect, 5, 5)

        max_dist = self.get_param("radar_dist")
        scale = rect.height() / max_dist
        rx, ry = rect.center().x(), rect.bottom() - 20

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 30), 1, Qt.PenStyle.DashLine))
        for i in range(1, 5):
            r = max_dist * i / 4 * scale
            painter.drawEllipse(QPointF(rx, ry), r, r)

        wp = self.interactive_model.get_wpoints()
        cl = self.interactive_model.get_wclasses()
        big = self.interactive_model.get_wbig()
        if wp is not None and len(wp) > 0:
            painter.setPen(Qt.PenStyle.NoPen)
            for (x_m, h_m, z_m), c, b in zip(wp, cl, big):
                if not (0 < z_m < max_dist and abs(x_m) < max_dist / 2):
                    continue
                px, py = rx + x_m * scale, ry - z_m * scale
                if not rect.contains(px, py):
                    continue
                if c == CLS_OBST:
                    painter.setBrush(QBrush(QColor(255, 50, 50, 230 if b else 90)))
                    painter.drawEllipse(QPointF(px, py), 3 if b else 1.5, 3 if b else 1.5)
                else:  # дорога
                    painter.setBrush(QBrush(QColor(0, 255, 100, 70)))
                    painter.drawEllipse(QPointF(px, py), 1.5, 1.5)

        painter.setBrush(QBrush(QColor(255, 150, 0)))
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.drawRect(QRectF(rx - 4, ry - 2, 8, 12))
        painter.restore()

    def _draw_side_view(self, painter, idx, viewport_rect):
        if not self.get_param("show_map"):
            return
        rect = self._panel_rect(viewport_rect, True)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(100, 100, 100, 200), 2))
        painter.setBrush(QBrush(QColor(20, 25, 30, 180)))
        painter.drawRoundedRect(rect, 5, 5)

        max_z = self.get_param("radar_dist")
        cam_h = max(self.get_param("cam_height", 1.0), 1e-6)
        max_h = 2.5 * cam_h  # вверх от земли
        ground_y = rect.bottom() - rect.height() * 0.15
        scale_z = rect.width() / max_z
        scale_h = (ground_y - rect.top()) / max_h
        origin_x = rect.left() + 10

        # земля (H = 0) и уровень камеры (H = cam_height)
        painter.setPen(QPen(QColor(0, 255, 100, 120), 1, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(origin_x, ground_y), QPointF(rect.right(), ground_y))
        painter.setPen(QPen(QColor(255, 255, 255, 50), 1, Qt.PenStyle.DotLine))
        cam_y = ground_y - cam_h * scale_h
        painter.drawLine(QPointF(origin_x, cam_y), QPointF(rect.right(), cam_y))

        wp = self.interactive_model.get_wpoints()
        cl = self.interactive_model.get_wclasses()
        big = self.interactive_model.get_wbig()
        if wp is not None and len(wp) > 0:
            painter.setPen(Qt.PenStyle.NoPen)
            for (x_m, h_m, z_m), c, b in zip(wp, cl, big):
                if not (0.1 < z_m < max_z and -0.5 * cam_h < h_m < max_h):
                    continue
                px, py = origin_x + z_m * scale_z, ground_y - h_m * scale_h
                if not rect.contains(px, py):
                    continue
                if c == CLS_OBST:
                    painter.setBrush(QBrush(QColor(255, 100, 0, 230 if b else 100)))
                    painter.drawEllipse(QPointF(px, py), 2.5 if b else 1.5, 2.5 if b else 1.5)
                else:
                    painter.setBrush(QBrush(QColor(0, 255, 100, 90)))
                    painter.drawEllipse(QPointF(px, py), 1.5, 1.5)

        # камера на высоте cam_height
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.setBrush(QBrush(QColor(255, 50, 50)))
        painter.drawRect(QRectF(origin_x - 5, cam_y - 5, 10, 10))
        painter.restore()
