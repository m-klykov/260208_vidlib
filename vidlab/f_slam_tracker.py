import os
import cv2
import numpy as np
from PySide6.QtGui import QPainter, QPen, QColor, QBrush, QPolygonF
from PySide6.QtCore import Qt, QPointF, QRectF

from vidlab.f_asinc_base import FilterAsyncBase
from .m_slam_base import SlamBaseModel  # Или конкретная реализация потомка
from .m_slam_cv2d import SlamCv2dModel

DATA_VERSION = 5

class FilterSlamTracker(FilterAsyncBase):
    model_class = SlamCv2dModel  # потомки подменяют модель SLAM
    filter_name = "SLAM Tracker"

    def __init__(self, num, cache_dir, params=None):
        # Создаем временную модель, чтобы забрать метаданные параметров
        self.interactive_model = self.model_class(is_batch_mode=False)

        super().__init__(num, cache_dir, params)
        self.name = self.filter_name

        # Данные пути для карты
        self._abs_path = np.array([], dtype=np.float32)
        self.load_data()

    def get_params_metadata(self):
        # Базовые параметры UI
        meta = {
            "show_points": {"type": "bool", "default": True},

            "show_horizon": {"type": "bool", "default": True},
            "horizon_alpha": {"type": "float", "min": 0.0, "max": 1.0, "default": 0.7},

            "show_velocity": {"type": "bool", "default": True},
            "velocity_scale": {"type": "float", "min": 0.1, "max": 10.0, "default": 1.0},

            "show_map": {"type": "bool", "default": True},
            "map_size": {"type": "float", "min": 0.1, "max": 0.5, "default": 0.25},
            "map_pos_x": {"type": "float", "min": 0.0, "max": 0.9, "default": 0.02},
            "map_pos_y": {"type": "float", "min": 0.0, "max": 0.9, "default": 0.02},
            "map_scale": {"type": "float", "min": 0.1, "max": 10.0, "default": 1.0},
            "radar_dist": {"type": "float", "min": 1.0, "max": 100.0, "default": 20.0},
        }
        # Параметры логики из модели
        meta.update(self.interactive_model.get_params_metadata())
        return meta

    def get_npy_filename(self):
        return os.path.join(self.cache_dir, f"{self.get_id()}.npy")

    def save_data(self):
        if not self.cache_dir: return
        os.makedirs(self.cache_dir, exist_ok=True)

        payload = {
            "version": DATA_VERSION,
            "ranges": self._analyzed_ranges,
            "marks": self._detected_scenes,
            "abs_path": self._abs_path
        }
        np.save(self.get_npy_filename(), payload)

    def load_data(self):
        path = self.get_npy_filename()
        if os.path.exists(path):
            try:
                payload = np.load(path, allow_pickle=True).item()
                if payload.get("version") == DATA_VERSION:
                    self._analyzed_ranges = payload.get("ranges", [])
                    self._detected_scenes = payload.get("marks", [])
                    self._abs_path = payload.get("abs_path", np.array([]))
            except Exception as e:
                print(f"Error loading {self.name} cache: {e}")

    # --- ЛОГИКА ОБРАБОТКИ ---

    def process(self, frame, idx):
        # 1. Синхронизируем параметры и обновляем интерактивную модель
        self.interactive_model.set_params(self.get_params())
        self.interactive_model.update(frame, idx)

        if self.focused:
            self._draw_area(frame)

        # 2. Рисуем слои оверлея OpenCV (точки, горизонт, скорость)
        if self.get_param("show_points"):
            self._draw_motion_cv(frame)

        if self.get_param("show_horizon"):
            self._draw_horizon_cv(frame)

        if self.get_param("show_velocity"):
            self._draw_velocity_cv(frame)

        return frame

    # --- ОТРИСОВКА CV2 (Интерактив) ---

    def _draw_area(self, frame):
        if self.get_param("roi_left",-1) < 0: return

        h, w = frame.shape[:2]
        x1 = int(w * self.get_param("roi_left")) - 1
        x2 = int(w * self.get_param("roi_right")) + 1
        y1 = int(h * self.get_param("roi_top")) - 1
        y2 = int(h * self.get_param("roi_bottom")) + 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 20, 100), 2)  # Желтая рамка

    def _draw_motion_cv(self, frame):
        # Модель должна возвращать структуру, похожую на результат analyze_frame
        # Для теста SlamBaseModel просто отдает список pts
        pts = self.interactive_model.get_points()
        h, w = frame.shape[:2]

        for p in pts:
            x, y = map(int, p['pt'])
            age = p['age']
            # Цвет от возраста (Градиент)
            t = min(age / 50, 1.0)
            color = (int(255 * t), int(255 * (1 - t)), int(255 * (1 - t)))
            cv2.circle(frame, (x, y), 2, color, -1)

        # 1. Собираем возрасты для статистики
        ages = np.array([p['age'] for p in pts])
        count = len(pts)
        max_age = int(np.max(ages))
        avg_age = float(np.mean(ages))

        # 2. Рисуем статус-бар внизу (черная полоса)
        bar_height = 30
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - bar_height), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # 3. Текст одной строкой
        # Формируем строку: Точки | Макс. возраст | Средний возраст
        status_text = f"TRACKER: Points: {count} | Max Age: {max_age} | Avg Age: {avg_age:.1f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        thickness = 2
        text_color = (255, 255, 255)

        # Центрируем или просто выводим с отступом слева
        cv2.putText(
            frame, status_text, (15, h - 25),
            font, font_scale, text_color,
            thickness, cv2.LINE_AA)

    def _horizon_angles(self, frame):
        """(pitch, roll, yaw) в градусах для шкалы горизонта; наследники могут подставить оценённый горизонт."""
        return self.interactive_model.get_horizon_angles()

    def _draw_horizon_cv(self, frame):
        pitch, roll, yaw = self._horizon_angles(frame)
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2

        overlay = frame.copy()
        R = cv2.getRotationMatrix2D((cx, cy), roll, 1.0)
        px_per_deg = w / self.get_param("fov_h", 111.0)

        # Тангаж (Pitch): инвертируем, чтобы при наклоне камеры вниз линия шла вверх
        pitch_offset = int( pitch * px_per_deg)

        # Рисуем риски шкалы
        # Берем диапазон вокруг текущего yaw
        fov_view = 60
        start_ang = int(yaw - fov_view)
        end_ang = int(yaw + fov_view)

        for ang in range(start_ang, end_ang + 1):
            if ang % 5 == 0:
                # rel_x: если ang > yaw, точка должна быть справа от центра
                rel_x = int((ang - yaw) * px_per_deg)

                pt_x = cx + rel_x
                pt_y = cy + pitch_offset

                # Применяем Roll через матрицу R
                tx = R[0, 0] * pt_x + R[0, 1] * pt_y + R[0, 2]
                ty = R[1, 0] * pt_x + R[1, 1] * pt_y + R[1, 2]

                if 0 <= tx < w and 0 <= ty < h:
                    is_major = (ang % 15 == 0)
                    # Положительные градусы приводим к 0-359 для подписи
                    display_deg = ang % 360

                    color = (255, 255, 255) if is_major else (10, 10, 10)
                    cv2.circle(overlay, (int(tx), int(ty)), 5, color, -1)

                    if is_major:
                        cv2.putText(overlay, str(display_deg), (int(tx) - 10, int(ty) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        alpha = self.get_param("horizon_alpha")
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    def _draw_velocity_cv(self, frame):

        h, w = frame.shape[:2]
        scale = self.get_param("velocity_scale")

        gap = 10 #половина отступа между стрелками
        ar_base_len = 30.0 # базовая длинна стрелки

        vel = self.interactive_model.get_fwd_velocity()
        arrow_len = int(vel * scale * ar_base_len)

        cv2.arrowedLine(frame,
            (w // 2 - gap, int(h * 0.9)),
            (w // 2 - gap, int(h * 0.9) - arrow_len),
            (0, 255, 0), 2)

        vel = self.interactive_model.get_fwd_velocity(True)
        arrow_len = int(vel * scale * ar_base_len)

        cv2.arrowedLine(frame,
                        (w // 2 + gap, int(h * 0.9)),
                        (w // 2 + gap, int(h * 0.9) - arrow_len),
                        (0, 0 , 255), 2)

    # --- ОТРИСОВКА QPAINTER (Карта / Overlay) ---

    def render_overlay(self, painter, idx, viewport_rect):
        if not self.get_param("show_map"):
            return

        # Используем твою логику отрисовки из FilterCameraTracker2D
        painter.save()
        self._draw_mini_map(painter, idx, viewport_rect)
        self._draw_radar_map(painter, idx, viewport_rect)
        self._draw_side_view(painter, idx, viewport_rect)

        painter.restore()

    def _draw_mini_map(self, painter, idx, viewport_rect):
        if not self.get_param("show_map") or len(self._abs_path) <= idx:
            return

        # 1. Рассчитываем размеры и позицию виджета карты
        vw = viewport_rect.width()
        vh = viewport_rect.height()

        m_size = int(min(vw, vh) * self.get_param("map_size"))
        m_x = int(vw * self.get_param("map_pos_x")) + viewport_rect.left()
        m_y = int(vh * self.get_param("map_pos_y")) + viewport_rect.top()

        map_rect = QRectF(m_x, m_y, m_size, m_size)

        # 2. Настройки рисования
        painter.save()  # Сохраняем состояние (кисти, перья)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Рисуем фон карты (полупрозрачный темный квадрат)
        painter.setPen(QPen(QColor(100, 100, 100, 200), 2))
        painter.setBrush(QBrush(QColor(30, 30, 30, 150)))
        painter.drawRoundedRect(map_rect, 5, 5)

        path_to_draw = np.array(self._abs_path, dtype=np.float32)
        # 3. Подготовка данных пути
        step = max(1, len(self._abs_path) // 600)
        path_to_draw = path_to_draw[::step]

        if len(path_to_draw) > 1:
            # Вычисляем границы для нормализации
            p_min = path_to_draw[:, :2].min(axis=0)
            p_max = path_to_draw[:, :2].max(axis=0)
            p_range = np.maximum(p_max - p_min, 1e-6)

            # Масштаб и смещение, чтобы вписать путь в map_rect (с отступом 15%)
            margin = m_size * 0.15
            draw_area_size = m_size - 2 * margin

            scale = draw_area_size / np.max(p_range)
            scale *= self.get_param("map_scale")

            # Центрирование пути внутри map_rect
            offset_x = map_rect.center().x() - ((p_min[0] + p_max[0]) / 2) * scale
            offset_y = map_rect.center().y() - ((p_min[1] + p_max[1]) / 2) * scale

            # 4. Рисуем траекторию
            path_pen = QPen(QColor(0, 255, 100, 180), 1.5)
            path_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(path_pen)

            last_point = None
            for i in range(len(path_to_draw)):
                px = path_to_draw[i][0] * scale + offset_x
                py = path_to_draw[i][1] * scale + offset_y
                current_point = QPointF(px, py)

                if last_point and map_rect.contains(current_point) and map_rect.contains(last_point):
                    painter.drawLine(last_point, current_point)
                last_point = current_point

            # 5. Текущая позиция камеры и "конус обзора"
            curr_data = self._abs_path[idx]
            cx = curr_data[0] * scale + offset_x
            cy = curr_data[1] * scale + offset_y
            camera_pos = QPointF(cx, cy)

            if map_rect.contains(camera_pos):
                angle = np.radians(curr_data[2]+90)  # В радианах
                fov_len = 25.0
                fov_angle = 0.4  # Полуширина конуса

                # Создаем треугольник направления (конус)
                cone = QPolygonF()
                cone.append(camera_pos)
                cone.append(QPointF(cx + fov_len * np.cos(angle - fov_angle),
                                    cy + fov_len * np.sin(angle - fov_angle)))
                cone.append(QPointF(cx + fov_len * np.cos(angle + fov_angle),
                                    cy + fov_len * np.sin(angle + fov_angle)))

                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor(255, 150, 0, 180)))
                painter.drawPolygon(cone)

                # Точка самой камеры
                painter.setBrush(QBrush(QColor(255, 50, 50)))
                painter.setPen(QPen(Qt.GlobalColor.white, 1))
                painter.drawEllipse(camera_pos, 4, 4)

                # графики
                # self._draw_data_gr(painter, idx, viewport_rect)

    def _draw_radar_map(self, painter, idx, viewport_rect):
        if not self.get_param("show_map"):  # Или добавь отдельный параметр show_radar
            return

        # 1. Позиционируем радар в правом верхнем углу
        vw = viewport_rect.width()
        vh = viewport_rect.height()
        m_size = int(min(vw, vh) * self.get_param("map_size"))

        # Смещаем вправо (vw - m_size - отступ)
        m_x = viewport_rect.right() - m_size - int(vw * 0.02)
        m_y = int(vh * self.get_param("map_pos_y")) + viewport_rect.top()

        radar_rect = QRectF(m_x, m_y, m_size, m_size)

        # 2. Фон радара
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(100, 100, 100, 200), 2))
        painter.setBrush(QBrush(QColor(20, 25, 30, 180)))  # Чуть другой оттенок
        painter.drawRoundedRect(radar_rect, 5, 5)

        # 3. Получаем 3D точки
        wpoints = self.interactive_model.get_wpoints()
        if wpoints is not None and len(wpoints) > 0:
            # Настройки масштаба радара (например, 20 метров впереди)
            max_dist = self.get_param("radar_dist")
            scale = m_size / max_dist

            # Точка "робота" — низ центра квадрата
            rx = radar_rect.center().x()
            ry = radar_rect.bottom() - 20

            # Рисуем сетку дальности (круги через каждые 5 метров)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for dist in [5, 10, 15, 20]:
                r = dist * scale
                painter.setPen(QPen(QColor(255, 255, 255, 30), 1, Qt.PenStyle.DashLine))
                painter.drawEllipse(QPointF(rx, ry), r, r)

            # 4. Рисуем точки
            for pt in wpoints:
                x_m, y_m, z_m = pt  # X, Y(высота), Z(дистанция)

                # Проверка границ (от 0 до max_dist метров впереди)
                if 0 < z_m < max_dist and abs(x_m) < max_dist / 2:
                    px = rx + x_m * scale
                    py = ry - z_m * scale

                    if radar_rect.contains(px, py):
                        # Цвет от высоты Y_m (относительно камеры)
                        # Если высота близка к cam_height — это земля (зеленый)
                        # Если высота выше или ниже — препятствие (красный/желтый)
                        h_cam = self.get_param("cam_height", 0.5)
                        # diff = abs(y_m-h_cam)  # Насколько точка отклонилась от "уровня земли"

                        if y_m > h_cam:  # Допуск 10см
                            color = QColor(0, 255, 100, 150)  # Дорога
                        else:
                            color = QColor(255, 50, 50, 200)  # Препятствие

                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QBrush(color))
                        painter.drawEllipse(QPointF(px, py), 2, 2)

            # 5. Маркер самого робота
            painter.setBrush(QBrush(QColor(255, 150, 0)))
            painter.setPen(QPen(Qt.GlobalColor.white, 1))
            painter.drawRect(QRectF(rx - 4, ry - 2, 8, 12))  # Прямоугольник робота

        painter.restore()

    def _draw_side_view(self, painter, idx, viewport_rect):
        if not self.get_param("show_map"):
            return

        vw = viewport_rect.width()
        vh = viewport_rect.height()
        m_size = int(min(vw, vh) * self.get_param("map_size"))

        # Размещаем под основным радаром (смещение по Y на m_size + отступ)
        m_x = viewport_rect.right() - m_size - int(vw * 0.02)
        m_y = int(vh * self.get_param("map_pos_y")) + viewport_rect.top() + m_size + 10

        side_rect = QRectF(m_x, m_y, m_size, m_size * 0.6)  # Делаем его чуть приплюснутым

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(100, 100, 100, 200), 2))
        painter.setBrush(QBrush(QColor(20, 25, 30, 180)))
        painter.drawRoundedRect(side_rect, 5, 5)

        wpoints = self.interactive_model.get_wpoints()
        if wpoints is not None and len(wpoints) > 0:
            max_z = self.get_param("radar_dist")
            max_y = 10.0  # вверх/вниз

            scale_z = side_rect.width() / max_z
            scale_y = side_rect.height() / (max_y * 2)

            # Точка камеры (лево-центр по вертикали)
            origin_x = side_rect.left() + 10
            origin_y = side_rect.center().y()

            # 1. Линия "идеального" уровня земли (на высоте cam_height ниже камеры)
            h_cam = self.get_param("cam_height", 0.5)
            ground_y = origin_y + h_cam * scale_y

            painter.setPen(QPen(QColor(0, 255, 100, 100), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(origin_x, ground_y), QPointF(side_rect.right(), ground_y))

            # 2. Отрисовка точек
            for pt in wpoints:
                x_m, y_m, z_m = pt  # X(бок), Y(высота), Z(дистанция)

                if 0.1 < z_m < max_z and abs(y_m) < max_y:
                    px = origin_x + z_m * scale_z
                    # В Qt ось Y перевернута: минус идет вверх
                    py = origin_y + y_m * scale_y

                    if side_rect.contains(px, py):
                        # Цвет: чем ближе к линии земли, тем зеленее
                        diff = abs(y_m - h_cam)
                        color = QColor(0, 255, 100, 150) if diff < 0.15 else QColor(255, 100, 0, 180)

                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QBrush(color))
                        painter.drawEllipse(QPointF(px, py), 2, 2)

            # 3. Рисуем "корпус" робота/камеры
            painter.setPen(QPen(Qt.GlobalColor.white, 1))
            painter.setBrush(QBrush(QColor(255, 50, 50)))
            painter.drawRect(QRectF(origin_x - 5, origin_y - 5, 10, 10))

        painter.restore()

    # --- АСИНХРОННЫЙ ПРОСЧЕТ ---

    def run_internal_logic(self, worker):
        cap = cv2.VideoCapture(self.video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Создаем пакетную модель
        batch_model = self.model_class(is_batch_mode=True)
        batch_model.set_params(self.get_params())

        for f_idx in range(total_frames):
            if not worker.is_running: break
            ret, frame = cap.read()
            if not ret: break

            batch_model.update(frame, f_idx)

            if f_idx % 200 == 0:
                worker.progress.emit({
                    "abs_path": batch_model.get_full_path(),
                    "progress": int(100 * f_idx / total_frames),
                    "ranges": [[0,f_idx]]
                })

        cap.release()
        worker.progress.emit({
            "abs_path": batch_model.get_full_path(),
            "ranges": [[0, f_idx]],
            "progress": 100
        })

    def _on_worker_progress(self, data):

        if "abs_path" in data: self._abs_path = data["abs_path"]

        if "ranges" in data: self._analyzed_ranges = data["ranges"]

        if "marks" in data: self._detected_scenes = data["marks"]

        if "progress" in data: self.progress = data["progress"]

        self.save_data()