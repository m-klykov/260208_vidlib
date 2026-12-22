import cv2
import numpy as np

from .f_slam_tracker import FilterSlamTracker
from .m_slam_2d import (Slam2dModel, CLS_NEW, CLS_BG, CLS_FROZEN, CLS_MOVER, CLS_NOISE)

# цвета классов (BGR для OpenCV)
_COLORS = {
    CLS_NEW: (60, 220, 255),  # молодые - жёлтые
    CLS_BG: (60, 200, 60),  # фон - зелёные
    CLS_FROZEN: (0, 140, 255),  # прилипшие к экрану - оранжевые
    CLS_MOVER: (255, 0, 255),  # движутся сами - пурпурные
    CLS_NOISE: (150, 150, 150),
}

# скрытые параметры (в интерфейс не выносятся)
_HIDDEN = {"horizon_alpha": 0.7, "map_size": 0.25, "map_pos_x": 0.02, "map_pos_y": 0.02, "map_scale": 1.0}


class FilterSlam2d(FilterSlamTracker):
    """
    SLAM 2D: только то, что видно на экране - точки (возраст и класс по движению), их траектории, общее движение
    (yaw / pitch / roll), точка схода траекторий = линия горизонта со шкалой азимута. Никакой 3D-реконструкции.
    """
    model_class = Slam2dModel
    filter_name = "SLAM 2D"

    def get_params_metadata(self):
        meta = {
            "show_points": {"type": "bool", "default": True},
            "show_trails": {"type": "bool", "default": True},
            "show_horizon": {"type": "bool", "default": True},
            "show_masks": {"type": "bool", "default": True},
            "show_noise": {"type": "bool", "default": False},
            "show_map": {"type": "bool", "default": True},
            "font_scale": {"type": "float", "min": 0.3, "max": 2.0, "default": 1.0},
        }
        meta.update(self.interactive_model.get_params_metadata())
        return meta

    def get_param(self, key, default=None):
        return super().get_param(key, _HIDDEN.get(key, default))

    # --- ОБРАБОТКА КАДРА ---

    def process(self, frame, idx):
        model = self.interactive_model
        model.set_params(self.get_params())
        model.update(frame, idx)

        if self.focused:
            self._draw_area(frame)
        if self.get_param("show_masks"):
            self._draw_masks(frame)
        if self.get_param("show_trails"):
            self._draw_trails(frame)
        if self.get_param("show_points"):
            self._draw_points(frame)
        if self.get_param("show_horizon"):
            self._draw_horizon_cv(frame)
        self._draw_status(frame)
        return frame

    def render_overlay(self, painter, idx, viewport_rect):
        if not self.get_param("show_map"):
            return
        painter.save()
        self._draw_mini_map(painter, idx, viewport_rect)  # только карта пути; радара и вида сбоку нет
        painter.restore()

    # --- ОТРИСОВКА ---

    def _draw_points(self, frame):
        model = self.interactive_model
        h, w = frame.shape[:2]
        k = max(h / 540.0, 0.5)
        show_noise = self.get_param("show_noise", False)
        for p in model.get_points():
            c = p['cls']
            if c == CLS_NOISE and not show_noise:
                continue
            x, y = int(p['pt'][0]), int(p['pt'][1])
            age = p['age']
            color = _COLORS[c]
            if c == CLS_NEW:  # молодые: маленькое пустое кольцо
                cv2.circle(frame, (x, y), max(2, int(2.5 * k)), color, 1, cv2.LINE_AA)
                continue
            t = min(age, 60) / 60.0  # старше - крупнее и ярче
            r = max(2, int((2 + 3 * t) * k))
            col = tuple(int(v * (0.55 + 0.45 * t)) for v in color)
            cv2.circle(frame, (x, y), r, col, -1, cv2.LINE_AA)
            if age >= 50:  # долгожители: белая обводка
                cv2.circle(frame, (x, y), r + 1, (255, 255, 255), 1, cv2.LINE_AA)
        foe = model.get_foe()
        if foe is not None:  # точка схода траекторий
            cv2.drawMarker(frame, (int(foe[0]), int(foe[1])), (255, 255, 0), cv2.MARKER_CROSS, int(24 * k), 2)

    def _draw_trails(self, frame):
        h = frame.shape[0]
        k = max(h / 540.0, 0.5)
        for c, poly in self.interactive_model.get_trails(min_age=15):
            col = tuple(int(v * 0.8) for v in _COLORS[c])
            cv2.polylines(frame, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], False, col, max(1, int(k)), cv2.LINE_AA)

    def _draw_masks(self, frame):
        model = self.interactive_model
        h, w = frame.shape[:2]
        k = max(h / 540.0, 0.5)
        fm = model.get_frozen_mask()
        if fm is not None and fm.shape[:2] == (h, w) and fm.any():  # прилипшая к экрану область, блоками 16 px
            b = 16
            gw, gh = max(1, w // b), max(1, h // b)
            sel = cv2.resize(fm, (gw, gh), interpolation=cv2.INTER_AREA) > 127
            if sel.any():
                overlay = frame.copy()
                ys, xs = np.nonzero(sel)
                for gy, gx in zip(ys, xs):
                    cv2.rectangle(overlay, (int(gx * w / gw), int(gy * h / gh)),
                                  (int((gx + 1) * w / gw), int((gy + 1) * h / gh)), (255, 120, 0), -1)
                cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
        mm = model.get_mover_mask()
        if mm is not None and mm.shape[:2] == (h, w) and mm.any():  # области движущихся объектов
            overlay = frame.copy()
            overlay[mm > 0] = (255, 0, 255)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, cnts, -1, (255, 0, 255), max(2, int(2 * k)))
        for cl in model.get_mover_clusters():
            cx, cy = cl.mean(0)
            cv2.putText(frame, str(len(cl)), (int(cx), int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k,
                        (255, 255, 255), max(1, int(1.5 * k)), cv2.LINE_AA)

    def _horizon_angles(self, frame):
        """
        Шкала горизонта (исходная отрисовка с градусами) ставится на найденную точку схода траекторий, наклонена на
        roll; подписи - накопленный курс (yaw), поэтому отметки азимута двигаются синхронно со сценой.
        """
        model = self.interactive_model
        foe = model.get_foe()
        h, w = frame.shape[:2]
        roll, yaw = float(model.curr_roll), float(model.curr_yaw)
        if foe is None:
            return 0.0, roll, yaw
        r = np.radians(roll)
        n = np.array([np.sin(r), np.cos(r)])
        d = float((np.array(foe, dtype=np.float64) - (w / 2.0, h / 2.0)) @ n)  # расстояние от центра до горизонта
        return d / (w / self.get_param("fov_h", 111.0)), roll, yaw

    def _draw_status(self, frame):
        model = self.interactive_model
        st = model.get_track_stats()
        cnt = model.get_class_counts()
        cal = model.get_calibration()
        stop = f" | STOP {st['stop_run']}/{st['stop_total']}" if st['stop_total'] else ""
        lines = [
            f"2D: pts {st['n']} | age max {st['age_max']} mean {st['age_mean']:.0f} | life avg {st['life_mean']:.0f}"
            f" | slips {st['slips']}{stop}",
            f"new {cnt['new']} bg {cnt['bg']} frozen {cnt['frozen']} mover {cnt['mover']} noise {cnt['noise']}",
        ]
        if cal['horizon_y'] is not None:
            flag = "" if cal['fit_ok'] else " UNSURE"
            lines.append(f"horizon y={cal['horizon_y']:.0f} {cal['mode']}({cal['lines']}) F x={cal['foe_x']:.0f} | "
                         f"yaw {model.curr_yaw:.0f} roll {model.curr_roll:.1f} | fwd {cal['fwd'] * 100:.2f}%{flag}")
        self._put_status(frame, lines)

    def _put_status(self, frame, lines):
        """Строки статуса снизу кадра; слишком широкая строка уменьшается до влезания (font_scale - множитель)."""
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
