import cv2
import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QBrush

from .f_slam_tracker import FilterSlamTracker
from .m_slam_long import (SlamLongModel, CLS_UNKNOWN, CLS_ROAD, CLS_OBST, CLS_FROZEN, CLS_MOVING, CLS_LANDMARK,
                          CLS_NOISE)

# цвета классов точек (BGR для OpenCV)
_CV_COLORS = {
    CLS_ROAD: (60, 200, 60),
    CLS_OBST: (40, 40, 255),
    CLS_MOVING: (255, 0, 255),
    CLS_LANDMARK: (200, 160, 120),  # ориентиры (деревья, здания выше горизонта) - серо-голубые
    CLS_FROZEN: (0, 140, 255),
    CLS_NOISE: (150, 150, 150),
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
        meta["mask_block"] = {"type": "int", "min": 8, "max": 48, "default": 16}  # размер блока пикселизации маски, px
        meta["show_noise"] = {"type": "bool", "default": False}  # показывать одиночные аномальные точки (шум)
        meta["font_scale"] = {"type": "float", "min": 0.3, "max": 2.0, "default": 1.0}  # размер текста статуса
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
        h, w = frame.shape[:2]
        k = max(h / 540.0, 0.5)

        # застывшая область (корпус дрона, экранная графика): полупрозрачная пикселизация блоками
        fm = model.get_frozen_mask()
        if fm is not None and fm.shape[:2] == (h, w) and fm.any():
            b = int(self.get_param("mask_block", 16))
            gw, gh = max(1, w // b), max(1, h // b)
            sel = cv2.resize(fm, (gw, gh), interpolation=cv2.INTER_AREA) > 127
            if sel.any():
                overlay = frame.copy()
                ys, xs = np.nonzero(sel)
                for gy, gx in zip(ys, xs):
                    x0, y0 = int(gx * w / gw), int(gy * h / gh)
                    x1, y1 = int((gx + 1) * w / gw), int((gy + 1) * h / gh)
                    cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 120, 0), -1)
                cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
                for gy, gx in zip(ys, xs):  # тонкая сетка блоков
                    x0, y0 = int(gx * w / gw), int(gy * h / gh)
                    x1, y1 = int((gx + 1) * w / gw), int((gy + 1) * h / gh)
                    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (255, 160, 60), 1)

        # движущиеся объекты - области по кластерам точек (выпуклые оболочки, накопленные во времени)
        mm = model.get_mover_mask()
        if mm is not None and mm.shape[:2] == (h, w) and mm.any():
            overlay = frame.copy()
            overlay[mm > 0] = (255, 0, 255)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, cnts, -1, (255, 0, 255), max(2, int(2 * k)))
        for cl in model.get_mover_clusters():
            cx, cy = cl.mean(0)
            cv2.putText(frame, str(len(cl)), (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k,
                        (255, 255, 255), max(1, int(1.5 * k)), cv2.LINE_AA)

    def _put_status(self, frame, lines):
        """Строки статуса снизу кадра; если строка шире кадра - шрифт уменьшается до влезания (font_scale - множитель)."""
        h, w = frame.shape[:2]
        k = max(h / 540.0, 0.5) * self.get_param("font_scale", 1.0)
        font = cv2.FONT_HERSHEY_SIMPLEX
        margin = int(8 * k)
        items = []
        for line in lines:
            scale, thick = 0.7 * k, max(1, int(1.5 * k))
            (tw, th), base = cv2.getTextSize(line, font, scale, thick)
            if tw > w - 2 * margin:
                scale *= (w - 2 * margin) / tw
                thick = max(1, int(thick * (w - 2 * margin) / tw))
                (tw, th), base = cv2.getTextSize(line, font, scale, thick)
            items.append((line, scale, thick, th, base))
        gap = int(6 * k)
        bar_h = sum(it[3] + it[4] + gap for it in items) + gap
        y_top = max(0, h - bar_h)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, y_top), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        y = y_top + gap
        for line, scale, thick, th, base in items:
            y += th
            cv2.putText(frame, line, (margin, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
            y += base + gap

    def _horizon_angles(self, frame):
        """
        Шкала горизонта (исходная отрисовка с градусами) ставится на ОЦЕНЁННЫЙ горизонт: линия проходит через найденный
        центр расширения потока (FOE) и наклонена на крен тела (curr_roll); подписи - курс (yaw).
        """
        model = self.interactive_model
        foe = model.get_foe()
        h, w = frame.shape[:2]
        roll, yaw = float(model.curr_roll), float(model.curr_yaw)
        if foe is None:
            return model.curr_pitch, roll, yaw
        r = np.radians(roll)
        n = np.array([np.sin(r), np.cos(r)])  # нормаль к горизонту (как у cv2.getRotationMatrix2D)
        d = float((np.array(foe, dtype=np.float64) - (w / 2.0, h / 2.0)) @ n)  # расстояние от центра кадра до линии
        px_per_deg = w / self.get_param("fov_h", 111.0)
        return d / px_per_deg, roll, yaw

    def _draw_motion_cv(self, frame):
        model = self.interactive_model
        pts = model.get_points()
        h, w = frame.shape[:2]
        k = max(h / 540.0, 0.5)
        r = max(2, int(2 * k))
        show_noise = self.get_param("show_noise", False)

        for p in pts:
            if p['cls'] == CLS_NOISE and not show_noise:
                continue
            x, y = map(int, p['pt'])
            color = _CV_COLORS.get(p['cls'])
            if color is None:  # неизвестный класс: градиент по возрасту
                t = min(p['age'] / 50, 1.0)
                color = (int(160 + 60 * t), int(160 - 60 * t), int(160 - 60 * t))
            cv2.circle(frame, (x, y), r, color, -1)

        foe = model.get_foe()
        if foe is not None:  # центр расширения потока (сам горизонт рисует шкала с градусами, _draw_horizon_cv)
            fx, fy = int(foe[0]), int(foe[1])
            cv2.drawMarker(frame, (fx, fy), (255, 255, 0), cv2.MARKER_CROSS, int(24 * k), 2)

        cnt = model.get_class_counts()
        cal = model.get_calibration()
        st = model.get_track_stats()
        flags = ""
        if getattr(model, "turning", False):
            flags += " TURN"
        if not cal.get("ok", True):
            flags += " UNCAL"
        if getattr(model, "blurred", False):
            flags += " BLUR"
        lines = [
            f"SLAM2: pts {st['n']} | age max {st['age_max']} mean {st['age_mean']:.0f} | life avg {st['life_mean']:.0f}"
            f" | slips {st['slips']}",
            f"road {cnt[CLS_ROAD]} obst {cnt[CLS_OBST]} land {cnt[CLS_LANDMARK]} frozen {cnt[CLS_FROZEN]} "
            f"move {cnt[CLS_MOVING]} noise {cnt[CLS_NOISE]} unk {cnt[CLS_UNKNOWN]}",
        ]
        if cal['horizon_y'] is not None:
            hor = getattr(model, "hor", {})
            hmode = {"fit": "obs", "freeze": "FREEZE"}.get(hor.get("mode"), "-")
            lines.append(f"horizon y={cal['horizon_y']:.0f} {hmode} lev {hor.get('lev', 0.0):.1f} | foe x={cal['foe_x']:.0f}"
                         f" step {cal['g']:.3f}h{flags}")
        self._put_status(frame, lines)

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
                elif c == CLS_ROAD:  # дорога / рельеф; ориентиры (выше горизонта) на радаре не показываем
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
                elif c == CLS_LANDMARK:  # ориентиры - серо-голубые, не препятствия
                    painter.setBrush(QBrush(QColor(120, 160, 200, 110)))
                    painter.drawEllipse(QPointF(px, py), 1.5, 1.5)
                else:
                    painter.setBrush(QBrush(QColor(0, 255, 100, 90)))
                    painter.drawEllipse(QPointF(px, py), 1.5, 1.5)

        # камера на высоте cam_height
        painter.setPen(QPen(Qt.GlobalColor.white, 1))
        painter.setBrush(QBrush(QColor(255, 50, 50)))
        painter.drawRect(QRectF(origin_x - 5, cam_y - 5, 10, 10))
        painter.restore()
