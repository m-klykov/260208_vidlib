"""
SlamLongModel - модель SLAM по ДЛИННОЙ истории точек (замена m_slam_cv2d для камеры наземного дрона).

Старую модель SlamCv2dModel не трогаем: интерфейс тот же (update / get_points / get_wpoints / ...).

Идея. Камера жёстко закреплена на дроне, высота камеры и наклон неизвестны, одометрия грубая.
Всё считаем в единицах высоты камеры (h = 1) по лучам (пиксель -> луч через fov_h).

1. Вращение за кадр (pitch / yaw / roll, вектор w) - из эпиполярного условия на сфере: перемещение камеры идёт
   вдоль оси движения e (луч центра расширения потока FOE), поэтому  r1 . (r0 x e) + w . (r1 x (r0 x e)) = 0 -
   линейно по w. Это корректно и при широком fov, поэтому поворот НЕ прерывает классификацию.
2. Поза: ориентация (курс без утечки, pitch/roll с утечкой - горизонт не заваливается, но тряска учитывается) и
   положение камеры (путь по точкам дороги: точка земли = луч / d_y при высоте камеры 1). Мир: Y вниз, земля y=+1.
3. Каждая точка накапливает информационную матрицу N и вектор s наименьших квадратов пересечения лучей
   (триангуляция по всей истории с коэффициентом забывания): P = N^-1 s. Чем длиннее история и больше параллакс,
   тем меньше неопределённость (sigma_H, sigma_depth) - по ней решается, можно ли доверять классу точки.
4. Высота H = 1 - P_y (над землёй, ед. h), X - вбок от оси движения, Z - вперёд.
   Дорога/рельеф (ниже горизонта, плавно), препятствие (перепад высоты относительно гладкой поверхности земли
   вблизи дрона), ориентир (выше луча камера-горизонт: деревья, здания - не препятствие), застывшая (экранная
   графика, корпус дрона), движущаяся (кластер точек с большой невязкой), шум (одиночные аномальные точки).
"""
import cv2
import numpy as np
from collections import deque

from .m_slam_base import SlamBaseModel

CLS_UNKNOWN = 0
CLS_ROAD = 1
CLS_OBST = 2
CLS_FROZEN = 3
CLS_MOVING = 4
CLS_LANDMARK = 5
CLS_NOISE = 6
ALL_CLASSES = (CLS_UNKNOWN, CLS_ROAD, CLS_OBST, CLS_FROZEN, CLS_MOVING, CLS_LANDMARK, CLS_NOISE)

_I3 = np.eye(3)


def _wmedian(x, w):
    """Взвешенная медиана."""
    idx = np.argsort(x)
    x = x[idx]
    cw = np.cumsum(w[idx])
    return x[min(len(x) - 1, int(np.searchsorted(cw, 0.5 * cw[-1])))]


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rodrigues(w):
    th = float(np.linalg.norm(w))
    K = _skew(w)
    if th < 1e-9:
        return _I3 + K
    K = K / th
    return _I3 + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float64)


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float64)


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


def _euler(R):
    """R = Ry(psi) Rx(phi) Rz(kappa) -> (psi, phi, kappa)."""
    return (np.arctan2(R[0, 2], R[2, 2]), -np.arcsin(np.clip(R[1, 2], -1.0, 1.0)), np.arctan2(R[1, 0], R[1, 1]))


def _from_euler(psi, phi, kap):
    return _rot_y(psi) @ _rot_x(phi) @ _rot_z(kap)


class SlamLongModel(SlamBaseModel):

    # ------------------------------------------------------------------ параметры

    def _add_system_params(self):
        self.lk_params = dict(winSize=(21, 21), maxLevel=3)
        self.min_rot_pts = 12  # минимум точек для оценки вращения
        self.foe_window = 20  # окно (кадров) для оценки центра расширения потока
        self.foe_every = 5  # как часто уточнять FOE
        self.foe_yaw_tol = 6.0  # px: при большем повороте за окно x центра расширения не уточняем
        self.foe_ema = 0.3
        self.tilt_sign = -1.0  # знак поправки наклона по плоскости земли
        self.tilt_gain = 0.05
        self.tilt_range = 40.0  # макс. дальность точек для оценки наклона плоскости, ед. h
        self.hor_zspread_min = 2.2  # мин. разброс дальностей (рычаг) для обновления наклона, ед. h
        self.hor_sig_max = 0.02  # макс. неопределённость наклона плоскости, иначе горизонт замораживается
        self.step_damp = 0.9
        self.pitch_leak = 1.0 / 60.0  # утечка накопленного pitch за кадр
        self.roll_leak = 1.0 / 40.0
        self.roll_prior = 0.03  # сила приора на скорость крена тела (0 - выкл.), в долях суммарного веса
        self.xf = None  # x центра расширения потока (в координатах кадра с компенсированным креном)
        self.fy = None  # y горизонта в стабилизированных координатах
        self.frozen_acc = None
        self.frozen_pts_low = None
        self.noise_ban = None
        self._prev_small = None
        self.mover_acc = None
        self.img_wh = None
        self._k3 = np.ones((3, 3), np.uint8)

    def get_params_metadata(self) -> dict:
        return {
            "roi_left": {"type": "float", "min": 0.0, "max": 0.5, "default": 0.0},
            "roi_right": {"type": "float", "min": 0.5, "max": 1.0, "default": 1.0},
            "roi_top": {"type": "float", "min": 0.0, "max": 0.5, "default": 0.0},
            "roi_bottom": {"type": "float", "min": 0.5, "max": 1.0, "default": 1.0},
            "max_corners": {"type": "int", "min": 50, "max": 1000, "default": 400},
            "min_distance": {"type": "int", "min": 5, "max": 100, "default": 25},
            "fov_h": {"type": "float", "min": 30.0, "max": 160.0, "default": 111.0},
            "cam_height": {"type": "float", "min": 0.05, "max": 20.0, "default": 1.0},  # м, только масштаб вывода
            "horizon_y0": {"type": "float", "min": 0.1, "max": 0.9, "default": 0.5},  # начальное положение горизонта
            "hist_len": {"type": "int", "min": 30, "max": 240, "default": 90},  # окно истории (невязки), кадров
            "min_hist": {"type": "int", "min": 6, "max": 60, "default": 15},  # минимум кадров истории для оценки
            "min_approach": {"type": "float", "min": 0.02, "max": 3.0, "default": 0.3},  # мин. путь (в h) для «застывших»
            "sigma_px": {"type": "float", "min": 0.2, "max": 3.0, "default": 0.7},  # шум измерения точки, px
            "forget": {"type": "float", "min": 0.9, "max": 1.0, "default": 0.99},  # забывание накопленной триангуляции
            "conf_thr": {"type": "float", "min": 0.02, "max": 1.0, "default": 0.12},  # макс. sigma высоты (в h) для класса
            "road_tol": {"type": "float", "min": 0.02, "max": 0.5, "default": 0.12},  # |H|/h для класса «дорога» вдали
            "obst_h": {"type": "float", "min": 0.05, "max": 2.0, "default": 0.25},  # перепад высоты для «препятствия»
            "obst_range": {"type": "float", "min": 2.0, "max": 80.0, "default": 12.0},  # дальность решения «препятствие», h
            "ground_cell": {"type": "float", "min": 0.2, "max": 3.0, "default": 0.5},  # ячейка карты земли, h
            "obst_min_pts": {"type": "int", "min": 1, "max": 20, "default": 3},  # точек в ячейке для «крупного» препятствия
            "mover_px": {"type": "float", "min": 0.5, "max": 10.0, "default": 2.0},  # невязка траектории движущейся точки
            "cluster_min": {"type": "int", "min": 2, "max": 10, "default": 3},  # точек в кластере движущегося объекта
            "cluster_dist": {"type": "float", "min": 0.02, "max": 0.3, "default": 0.06},  # радиус кластера, доля ширины
            "slip_k": {"type": "float", "min": 2.0, "max": 10.0, "default": 4.0},  # порог срыва точки, в сигмах
            "blur_frac": {"type": "float", "min": 0.1, "max": 1.0, "default": 0.5},  # кадр смазан: резкость < доли медианы
            "horizon_pull": {"type": "float", "min": 0.0, "max": 0.02, "default": 0.003},  # пружина горизонта к horizon_y0
            "frozen_px": {"type": "float", "min": 0.2, "max": 5.0, "default": 1.2},  # размах застывшей точки
            "frozen_age": {"type": "int", "min": 10, "max": 200, "default": 30},
            "fb_thr": {"type": "float", "min": 0.2, "max": 3.0, "default": 1.0},  # допуск проверки потока вперёд-назад
            "turn_gate": {"type": "float", "min": 0.2, "max": 10.0, "default": 1.5},  # px/кадр: быстрее - пометка TURN (только индикатор)
        }

    # ------------------------------------------------------------------ состояние

    def _pt_fields(self):
        """Покадрово-точечные массивы: (имя, dtype, хвост формы, значение заполнения)."""
        W = self.W
        return [("cur", np.float32, (2,), 0.0), ("tid", np.int64, (), 0),
                ("hist", np.float32, (W, 2), np.nan), ("raw", np.float32, (W, 2), np.nan),
                ("age", np.int32, (), 0), ("cls", np.int8, (), 0),
                ("kfit", np.float32, (), np.nan), ("hh", np.float32, (), np.nan),
                ("mov_cnt", np.int16, (), 0), ("P", np.float64, (3,), np.nan),
                ("res_ema", np.float32, (), 0.0), ("slips", np.int16, (), 0)]

    def reset(self):
        super().reset()
        self._init_state()

    def _init_state(self):
        W = int(self.get_param("hist_len", 90))
        self.W = W
        self.fcount = 0
        for name, dt, tail, fill in self._pt_fields():
            setattr(self, name, np.full((0,) + tail, fill, dt))
        self.TX_ring = np.zeros(W)
        self.SX_ring = np.zeros(W)
        self.SY_ring = np.zeros(W)
        self.PSI_ring = np.zeros(W)
        self.BW_ring = np.ones(W)  # вес кадра (смазанный - меньше)
        self.D_ring = np.zeros(W)
        self.Rw_ring = np.tile(_I3, (W, 1, 1))
        self.C_ring = np.zeros((W, 3))
        self.Rb = _I3.copy()  # ориентация тело -> мир (курс без утечки, pitch/roll с утечкой)
        self.C = np.zeros(3)  # положение камеры в мире (ед. высоты камеры)
        self.D = 0.0  # пройденный путь
        self.Rm = _I3.copy()  # камера -> тело (крепление: наклон и смещение оси движения)
        self.f_px = 500.0
        self.img_c = np.array([320.0, 240.0])
        self.foe_locked = False
        self.turning = False
        self.calib_ok = True
        self.S = np.zeros(2)
        self.rho = 0.0
        self.next_id = 0
        self.wpts = np.zeros((0, 3))
        self.wbig = np.zeros(0, bool)
        self.wcls = np.zeros(0, np.int8)
        self.wconf = np.zeros(0)
        self.last_frozen_ids = []
        self.n_frozen_dropped = 0
        self.n_noise_dropped = 0
        self._frozen_cache = None
        self._mover_cache = None
        self.mov_clusters = []
        self._last_rot = (np.zeros(2), 0.0)
        self._last_omega = np.zeros(3)
        self._last_g = 0.0
        self.life = deque(maxlen=200)  # возраст завершившихся треков
        self.slip_recent = deque(maxlen=100)
        self.sharp_hist = deque(maxlen=60)
        self.blurred = False
        self.dbg = None
        self.wconf_pt = None
        self.plane_sol, self.plane_n = None, 0
        self.tilt_active = False
        self.hor = {"mode": "init", "b": 0.0, "sig": 1.0, "n": 0, "zs": 0.0}

    # ------------------------------------------------------------------ основной цикл

    def _process_core(self, frame, idx):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        if int(self.get_param("hist_len", 90)) != self.W:  # длина истории изменена в UI
            self.reset()
        if self.prev_gray is not None and gray.shape != self.prev_gray.shape:
            self.reset()
        if self.prev_gray is not None and np.array_equal(gray, self.prev_gray):
            return  # картинка не изменилась
        if self._prev_small is not None and self.prev_gray is not None:
            sm = cv2.resize(gray, (self._prev_small.shape[1], self._prev_small.shape[0]), interpolation=cv2.INTER_AREA)
            if float(cv2.absdiff(sm, self._prev_small).mean()) < 0.35:
                return  # повтор кадра (после сжатия отличается только шумом кодека)

        self.img_wh = (w, h)
        y0_now = self.get_param("horizon_y0", 0.5)
        if self.xf is None or getattr(self, "_prior_y0", None) != y0_now:
            self._prior_y0 = y0_now
            self.fy = h * y0_now - self.S[1] if self.xf is not None else h * y0_now
            self.foe_locked = False
            if self.xf is None:
                self.xf = w / 2.0

        self._update_frozen_acc(gray)
        self._update_sharpness(gray)

        roi = (int(w * self.get_param("roi_left", 0.0)), int(h * self.get_param("roi_top", 0.0)),
               int(w * self.get_param("roi_right", 1.0)), int(h * self.get_param("roi_bottom", 1.0)))

        if self.prev_gray is not None:
            if len(self.cur) > 0:
                p0 = self.cur.reshape(-1, 1, 2)
                p1, st, err = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **self.lk_params)
                ok = np.zeros(len(self.cur), bool)
                lk_err = None
                if p1 is not None:
                    pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **self.lk_params)
                    if pb is not None:
                        fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
                        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < self.get_param("fb_thr", 1.0))
                    p1 = p1.reshape(-1, 2)
                    if err is not None:
                        lk_err = err.ravel()
                self._advance(p1, ok, w, h, roi, lk_err=lk_err)
            else:
                self._advance(None, None, w, h, roi)

        self._replenish_features(gray, roi)
        self.prev_gray = gray.copy()

    def _update_sharpness(self, gray):
        """Резкость кадра (дисперсия лапласиана на 1/4 масштабе) относительно скользящей медианы: смаз при движении."""
        h, w = gray.shape
        small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        sh = float(cv2.Laplacian(small, cv2.CV_64F).var())
        self.blurred = (len(self.sharp_hist) >= 10 and sh < self.get_param("blur_frac", 0.5) * float(np.median(self.sharp_hist)))
        if not self.blurred:  # смазанные кадры не портят эталон резкости
            self.sharp_hist.append(sh)

    # ------------------------------------------------------------------ геометрия: лучи, крепление

    def _set_geometry(self, w, h):
        self.f_px = (w / 2.0) / np.tan(np.radians(self.get_param("fov_h", 111.0)) / 2.0)
        self.img_c = np.array([w / 2.0, h / 2.0])
        self.img_wh = (int(w), int(h))
        if self.xf is not None and self.fy is not None:
            e0 = np.array([(self.xf - self.img_c[0]) / self.f_px, (self.fy - self.img_c[1]) / self.f_px, 1.0])
            e0 /= np.linalg.norm(e0)
            psi0 = np.arctan2(e0[0], e0[2])
            phi0 = np.arctan2(e0[1], np.hypot(e0[0], e0[2]))
            self.Rm = _rot_x(phi0) @ _rot_y(-psi0)  # камера -> тело: ось движения станет осью z, земля - плоскостью y=const

    def _rays(self, px):
        """Пиксели (..., 2) -> единичные лучи камеры (..., 3)."""
        c, f = self.img_c, self.f_px
        x = (px[..., 0] - c[0]) / f
        y = (px[..., 1] - c[1]) / f
        r = np.stack((x, y, np.ones_like(x)), -1)
        return r / np.linalg.norm(r, axis=-1, keepdims=True)

    def _foe_ray(self):
        c = self.img_c
        fx, fy = self._foe_raw(c)
        e = np.array([(fx - c[0]) / self.f_px, (fy - c[1]) / self.f_px, 1.0])
        return e / np.linalg.norm(e)

    def _fwd_dir(self, R):
        """Горизонтальное направление движения (ось z тела в мире)."""
        f = R[:, 2].copy()
        f[1] = 0.0
        nrm = np.linalg.norm(f)
        return f / nrm if nrm > 1e-9 else np.array([0.0, 0.0, 1.0])

    # ------------------------------------------------------------------ геометрическое ядро (без изображений)

    def _advance(self, p1, ok, w, h, roi, lk_err=None):
        """Один шаг по готовым трекам: p1 - новые позиции текущих точек (в порядке self.cur), ok - маска успеха."""
        self._set_geometry(w, h)
        c = self.img_c
        self.fcount += 1
        slot = self.fcount % self.W
        n = len(self.cur)
        x1, y1, x2, y2 = roi
        f = self.f_px

        omega = np.zeros(3)
        res_px = None
        if n > 0 and p1 is not None:
            inroi = (p1[:, 0] >= x1) & (p1[:, 0] <= x2) & (p1[:, 1] >= y1) & (p1[:, 1] <= y2)
            keep = ok & inroi
            # вращение - по точкам, не похожим на движущиеся/шум (иначе когерентный объект тянет оценку)
            rot_keep = keep & (self.mov_cnt < 2) & ~np.isin(self.cls, (CLS_MOVING, CLS_NOISE))
            if rot_keep.sum() < self.min_rot_pts:
                rot_keep = keep
            if rot_keep.sum() >= self.min_rot_pts:
                omega = self._estimate_omega(self.cur[rot_keep].astype(np.float64), p1[rot_keep].astype(np.float64))
            if keep.any():
                res_px = self._epi_res(self.cur[keep].astype(np.float64), p1[keep].astype(np.float64), omega) * f
            newcur = p1[keep]
            lk_k = lk_err[keep] if lk_err is not None else None
        else:
            keep = np.zeros(n, bool)
            newcur = np.zeros((0, 2), np.float32)
            lk_k = None
        self._select(keep)
        self.cur = newcur.astype(np.float32)
        self._last_omega = omega
        t = f * np.array([-omega[1], omega[0]])  # эквивалентный сдвиг кадра (px) для стабилизации пикселей
        om = -omega[2]
        self._last_rot = (t, om)

        # накопленное вращение в пикселях. pitch (S_y) и roll (rho) - с утечкой (фильтр высоких частот): быстрое
        # дрожание компенсируем, а постоянное смещение оценки сокращается. S_x (yaw) без утечки: поворот - реальное движение.
        cr, sr = np.cos(self.rho), np.sin(self.rho)
        dS = np.array([[cr, sr], [-sr, cr]]) @ t  # R(-rho) * t
        self.S = np.array([self.S[0] + dS[0], self.S[1] * (1.0 - self.pitch_leak) + dS[1]])
        self.SX_ring[slot] = self.S[0]
        self.SY_ring[slot] = self.S[1]
        self.TX_ring[slot] = dS[0]

        # поза: ориентация тела в мире (курс без утечки, pitch/roll с утечкой)
        dR = _rodrigues(self.Rm @ omega)
        psi, phi, kap = _euler(self.Rb @ dR)
        kap *= 1.0 - self.roll_leak
        self.Rb = _from_euler(psi, phi * (1.0 - self.pitch_leak), kap)
        # roll для стабилизации пикселей и отображения - КРЕН ТЕЛА (kap), а не накопленная компонента ωz в системе
        # камеры: у наклонённой вниз камеры поворот вокруг вертикали даёт ωz≠0 (горизонт при этом не кренится)
        self.rho = -kap
        self.Rw_ring[slot] = self.Rb
        self.PSI_ring[slot] = psi
        self.BW_ring[slot] = 0.2 if self.blurred else 1.0

        # углы для отображения (знаки как в старой модели)
        ppd = w / self.get_param("fov_h", 111.0)
        self.curr_yaw -= t[0] / ppd
        self.curr_pitch += t[1] / ppd
        self.curr_pitch *= 0.95
        self.curr_roll = float(np.degrees(kap))

        # запись текущего слота истории
        self.age += 1
        if len(self.cur) > 0:
            self.hist[:, slot, :] = self._stabilize(self.cur, c)
            self.raw[:, slot, :] = self.cur
        self._handle_slips(res_px, lk_k)

        # путь: шаг вперёд по точкам дороги, положение камеры
        prevslot = (self.fcount - 1) % self.W
        fwd = self._fwd_dir(self.Rw_ring[prevslot] @ _I3 + self.Rb)
        step = self._estimate_step(fwd) if len(self.cur) > 0 else 0.0
        self._last_g = step
        self.D += step
        self.C = self.C + step * fwd
        self.C_ring[slot] = self.C
        self.D_ring[slot] = self.D
        cam_h = self.get_param("cam_height", 1.0)
        step_m = step * cam_h
        self.curr_step_m = self.step_damp * self.curr_step_m + (1 - self.step_damp) * step_m * 30.0
        self.curr_velocity = self.curr_step_m / max(cam_h, 1e-6)
        yaw_rad = np.radians(self.curr_yaw)
        self.curr_x += step_m * np.sin(-yaw_rad)
        self.curr_y += step_m * np.cos(-yaw_rad)

        recent = self.TX_ring[(self.fcount - 7 + np.arange(8)) % self.W]
        self.turning = abs(float(recent.mean())) > self.get_param("turn_gate", 1.5)  # только индикатор

        if self.fcount >= 15 and self.fcount % self.foe_every == 0:
            self._update_foe(w, h)

        self._classify(w, h)
        self._tilt_update(h)
        self._drop_frozen(c)
        self._drop_noise()
        self._update_mover_acc()
        self._frozen_cache = None
        self._mover_cache = None

    def _tilt_fit(self, Zf, Hh, sigH, stat):
        """
        Наклон плоскости земли b = dH/dZ по ВСЕМ уверенным точкам земли до tilt_range (дальние точки - самые
        чувствительные к наклону: ошибка eps даёт ошибку высоты eps*Z), вес 1/(sigH^2 + s0^2). Точки выше огибающей
        (кусты, препятствия) занижаются. Возвращает b, неопределённость sig_b и число точек; при малом размахе Z - None.
        """
        self.hor = {"mode": "none", "b": 0.0, "sig": 1.0, "n": 0, "zs": 0.0}
        with np.errstate(invalid="ignore"):
            m = stat & np.isfinite(Hh) & (Hh < 1.0) & (Zf > 1.0) & (Zf < self.tilt_range) & (sigH < 0.5)
        if m.sum() < 15:
            return
        Z, H = Zf[m], Hh[m]
        w0 = 1.0 / (sigH[m] ** 2 + 0.05 ** 2)
        # старт - по ближним точкам (устойчиво при большой начальной ошибке наклона), затем все точки до tilt_range
        # с робастными весами: далёкие точки с неправдоподобной высотой (при неверном наклоне) подавляются
        near = Z < 12.0
        wr = np.where(near, w0, 0.0)
        a, b = float(np.percentile(H[near], 30)) if near.sum() >= 5 else float(np.percentile(H, 30)), 0.0
        for it in range(6):
            sw = wr.sum()
            if sw <= 0:
                return
            zm = (wr * Z).sum() / sw
            hm = (wr * H).sum() / sw
            szz = (wr * (Z - zm) ** 2).sum()
            if szz < 1e-9:
                return
            b = float(np.clip((wr * (Z - zm) * (H - hm)).sum() / szz, -0.2, 0.2))
            a = hm - b * zm
            res = H - (a + b * Z)
            rob = 1.0 / (1.0 + (res / 0.25) ** 2)
            wr = w0 * rob * np.where(res > 0.15, np.clip((0.15 / np.maximum(res, 1e-9)) ** 2, 0.02, 1.0), 1.0)
            if it >= 1:
                pass
            else:
                wr = np.where(near | (np.abs(res) < 0.4), wr, 0.0)  # далёкие подключаем, если согласуются с ближней плоскостью
        sw = wr.sum()
        zm = (wr * Z).sum() / sw
        szz = (wr * (Z - zm) ** 2).sum()
        self.hor = {"mode": "fit", "b": b, "sig": float(1.0 / np.sqrt(max(szz, 1e-12))), "n": int(m.sum()),
                    "zs": float(np.sqrt(szz / sw))}

    def _tilt_update(self, h):
        """
        Наклон камеры (строка горизонта fy): замкнутый контур по наклону плоскости земли (_tilt_fit). Если оценка
        ненадёжна (мало точек или малый размах дальностей - нет рычага) - fy замораживается. Всегда действует слабая
        пружина к заданному horizon_y0 (без наблюдений горизонт не «уезжает»).
        """
        self.tilt_active = False
        if self.fcount < 20 or not self.calib_ok:
            return
        f, c = self.f_px, self.img_c
        ex, ey = (self.xf - c[0]) / f, (self.fy - c[1]) / f
        hyp = np.hypot(ex, 1.0)
        phi = np.arctan2(ey, hyp)
        hor = self.hor
        dphi = 0.0
        lev = 0.0  # «рычаг»: разброс дальностей точек (без дальних точек наклон ненаблюдаем)
        if hor["mode"] == "fit" and hor["sig"] < self.hor_sig_max and hor["zs"] > self.hor_zspread_min:
            lev = float(np.clip((hor["zs"] - 2.0) / 5.0, 0.0, 1.0))
            gain = self.tilt_gain * lev
            dphi = float(np.clip(self.tilt_sign * gain * np.arctan(hor["b"]), -0.004, 0.004))
            self.tilt_active = True
        else:
            hor["mode"] = "freeze"
        fy = c[1] + f * np.tan(phi + dphi) * hyp
        hor["lev"] = lev
        pull = self.get_param("horizon_pull", 0.003) * (1.0 + 4.0 * (1.0 - lev))  # слабый рычаг - сильнее к заданному
        fy += pull * (self.get_param("horizon_y0", 0.5) * h - fy)  # слабая пружина к заданному горизонту
        self.fy = float(np.clip(fy, 0.02 * h, 0.98 * h))

    def _stabilize(self, p, c):
        """Исходные пиксели -> (A, Yv): A - x с компенсацией крена, Yv - y с компенсацией крена и pitch (сдвиг S_y)."""
        cr, sr = np.cos(self.rho), np.sin(self.rho)
        q = (p.astype(np.float64) - c) @ np.array([[cr, sr], [-sr, cr]]).T  # R(-rho) * (p - c)
        return np.column_stack((q[:, 0] + c[0], q[:, 1] + c[1] - self.S[1]))

    def _foe_raw(self, c):
        """FOE в исходных пикселях кадра (состояние на предыдущем кадре)."""
        v = np.array([self.xf, self.fy + self.S[1]]) - c
        cr, sr = np.cos(self.rho), np.sin(self.rho)
        return np.array([cr * v[0] - sr * v[1], sr * v[0] + cr * v[1]]) + c

    # ------------------------------------------------------------------ вращение на сфере

    def _estimate_omega(self, p0, p1):
        """
        Вектор вращения камеры w=(pitch, yaw, roll) за кадр. Эпиполярное условие: перемещение вдоль e (луч FOE) =>
        r1 . (r0 x e) + w . (r1 x n) = 0, n = r0 x e. Линейно по w, решаем робастно (Коши).
        """
        r0, r1, e = self._rays(p0), self._rays(p1), self._foe_ray()
        nv = np.cross(r0, e)
        nn = np.linalg.norm(nv, axis=1)
        m = nn > 0.04
        if m.sum() < self.min_rot_pts:
            return np.zeros(3)
        n = nv[m] / nn[m, None]
        rr = r1[m]
        A = np.cross(rr, n)
        y = -(rr * n).sum(1)
        w0 = np.minimum(nn[m] / 0.3, 1.0)
        wgt = w0.copy()
        sol = np.zeros(3)
        floor = 0.1 / self.f_px
        # слабый приор на КРЕН ТЕЛА (ось z тела в системе камеры): роль наземного дрона мал, а его оценка по потоку
        # шумит и растёт вместе с темпом поворота (крен слабо отделим от yaw/pitch при ошибке FOE)
        gz = self.Rm.T @ np.array([0.0, 0.0, 1.0])
        Pz = np.outer(gz, gz)
        for _ in range(4):
            Aw = A * wgt[:, None]
            M = Aw.T @ A + 1e-8 * wgt.sum() * _I3 + self.roll_prior * wgt.sum() * Pz
            try:
                sol = np.linalg.solve(M, Aw.T @ y)
            except np.linalg.LinAlgError:
                return np.zeros(3)
            res = y - A @ sol
            s = max(1.4826 * np.median(np.abs(res)), floor)
            wgt = w0 / (1.0 + (res / (2.0 * s)) ** 2)
        return sol

    def _epi_res(self, p0, p1, omega):
        """Угловая эпиполярная невязка каждой точки (рад) при вращении omega; у FOE (нет информации) - 0."""
        r0, r1, e = self._rays(p0), self._rays(p1), self._foe_ray()
        nv = np.cross(r0, e)
        nn = np.linalg.norm(nv, axis=1)
        res = np.abs((r1 * nv).sum(1) + (np.cross(r1, nv) * omega).sum(1)) / np.maximum(nn, 1e-9)
        return np.where(nn > 0.04, res, 0.0)

    # ------------------------------------------------------------------ срывы трекинга

    def _handle_slips(self, res_px, lk_err):
        """
        Срыв/перескок точки (смаз, подмена патча): у ранее «спокойной» точки вдруг большая эпиполярная невязка.
        История точки сбрасывается (иначе перескок искажает триангуляцию); повторные срывы - точка удаляется.
        """
        n = len(self.cur)
        nslip = 0
        if res_px is not None and n > 0 and len(res_px) == n:
            s_px = max(1.4826 * float(np.median(res_px)), 0.3)
            thr = max(self.get_param("slip_k", 4.0) * s_px, 3.0)
            jump = (res_px > thr) & (self.res_ema < 0.5 * res_px) & (self.age >= 8)
            if lk_err is not None and len(lk_err) == n:
                bad = lk_err > max(4.0 * float(np.median(lk_err)), 12.0)
                jump |= bad & (res_px > 0.5 * thr) & (self.age >= 8)
            if self.blurred:
                jump[:] = False  # на смазанном кадре не трогаем историю, только снижаем вес
            self.res_ema = (0.9 * self.res_ema + 0.1 * np.minimum(res_px, 20.0)).astype(np.float32)
            if jump.any():
                nslip = int(jump.sum())
                slot = self.fcount % self.W
                j = np.flatnonzero(jump)
                keep_h, keep_r = self.hist[j, slot, :].copy(), self.raw[j, slot, :].copy()
                self.hist[j] = np.nan
                self.raw[j] = np.nan
                self.hist[j, slot, :], self.raw[j, slot, :] = keep_h, keep_r
                self.P[j] = np.nan
                self.age[j] = 0
                self.mov_cnt[j] = 0
                self.res_ema[j] = 0.0
                self.cls[j] = CLS_UNKNOWN
                self.slips[j] += 1
                dead = self.slips >= 3
                if dead.any():
                    self._select(~dead)
        self.slip_recent.append(nslip)

    # ------------------------------------------------------------------ путь

    def _estimate_step(self, fwd):
        """
        Шаг вперёд за кадр (ед. h) по точкам земли: точка земли = Q = d / d_y (высота камеры 1), Q по ЛУЧАМ двух кадров
        (с учётом вращения) -> сдвиг камеры = Q_prev - Q_cur вдоль направления движения. Взвешенная медиана.
        """
        prev, slot = (self.fcount - 1) % self.W, self.fcount % self.W
        rp, rc = self.raw[:, prev, :].astype(np.float64), self.raw[:, slot, :].astype(np.float64)
        fin = np.isfinite(rp).all(1) & np.isfinite(rc).all(1) & (self.age >= 2)
        fin &= ~np.isin(self.cls, (CLS_OBST, CLS_MOVING, CLS_FROZEN, CLS_NOISE, CLS_LANDMARK)) & (self.mov_cnt < 2)
        if fin.sum() < 8:
            return 0.9 * self._last_g
        dp = self._rays(rp[fin]) @ (self.Rw_ring[prev] @ self.Rm).T
        dc = self._rays(rc[fin]) @ (self.Rw_ring[slot] @ self.Rm).T
        right = np.array([fwd[2], 0.0, -fwd[0]])
        with np.errstate(divide="ignore", invalid="ignore"):
            Qp = dp / dp[:, 1:2]
            Qc = dc / dc[:, 1:2]
            ok = (dp[:, 1] > 0.12) & (dc[:, 1] > 0.12) & (dc[:, 1] < 0.9)
            lat, lon = Qc @ right, Qc @ fwd
            ok &= (np.abs(lat) < 0.8 * np.abs(lon))
        if ok.sum() < 8:
            return 0.9 * self._last_g
        delta = ((Qp - Qc) @ fwd)[ok]
        wt = (dc[ok, 1] / 0.2) ** 4
        return max(float(_wmedian(delta, wt)), 0.0)

    def _update_foe(self, w, h):
        """
        Ось движения по x (FOE x): пересечение прямых траекторий (сырые координаты) при известной строке горизонта.
        Строку горизонта (наклон камеры) ведёт замкнутый контур по плоскости земли (_tilt_update): старый поиск по
        согласованности дороги ломался от крупных движущихся объектов в нижней части кадра.
        """
        L = min(self.foe_window, self.W)
        order = (self.fcount - L + 1 + np.arange(L)) % self.W
        sx = self.SX_ring[order]
        if abs(sx[-1] - sx[0]) > self.foe_yaw_tol:  # при повороте линии траекторий искривлены - x не уточняем
            self.foe_dbg = "turn"
            return
        x_now = self._foe_x_lines(w, h, self.fy + self.S[1], order)
        self.foe_dbg = f"x={'-' if x_now is None else int(x_now)}"
        if x_now is None:
            return
        if not self.foe_locked:
            self.xf, self.foe_locked = x_now, True
        else:
            self.xf = 0.9 * self.xf + 0.1 * x_now

    def _foe_x_lines(self, w, h, y_foe, order):
        """x центра расширения: пересечение прямых траекторий (сырые координаты) при известном y."""
        sy = self.SY_ring[order]
        H = self.hist[:, order, :].astype(np.float64)
        if len(H) < 12:
            return None
        ux = H[..., 0]
        yv = H[..., 1] + sy[None, :]
        V = np.isfinite(ux) & np.isfinite(yv)
        cnt = V.sum(1)
        sel = cnt >= max(10, int(0.6 * ux.shape[1]))
        if sel.sum() < 12:
            return None
        ux, yv, V, cnt = ux[sel], yv[sel], V[sel], cnt[sel].astype(np.float64)
        mx = np.where(V, ux, 0.0).sum(1) / cnt
        my = np.where(V, yv, 0.0).sum(1) / cnt
        dx, dy = np.where(V, ux - mx[:, None], 0.0), np.where(V, yv - my[:, None], 0.0)
        cxx, cyy, cxy = (dx * dx).sum(1) / cnt, (dy * dy).sum(1) / cnt, (dx * dy).sum(1) / cnt
        tr = cxx + cyy
        lam1 = 0.5 * tr + np.sqrt(np.maximum((0.5 * (cxx - cyy)) ** 2 + cxy ** 2, 0.0))
        lam2 = np.maximum(tr - lam1, 0.0)
        th = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
        nx, ny = -np.sin(th), np.cos(th)
        extent = np.sqrt(12.0 * lam1)
        good = (extent >= 6.0) & (lam2 < 0.1 * lam1 + 0.25) & (np.abs(nx) > 0.2)
        if good.sum() < 12:
            return None
        nx, ny, mx, my, extent = nx[good], ny[good], mx[good], my[good], extent[good]
        # линия: nx*(x-mx) + ny*(y-my) = 0 в точке (f_x, y_foe)
        rhs = nx * mx + ny * (my - y_foe)
        w0 = extent.copy()
        wt = w0.copy()
        f_x = self.xf
        for _ in range(6):
            f_x = (wt * nx * rhs).sum() / max((wt * nx * nx).sum(), 1e-9)
            dist = nx * f_x - rhs
            wt = w0 / (1.0 + (dist / 3.0) ** 2)
        return float(f_x) if -w < f_x < 2 * w else None


    # ------------------------------------------------------------------ классификация

    @staticmethod
    def _components(adj):
        """Связные компоненты по матрице смежности (n небольшое) -> список массивов индексов."""
        n = len(adj)
        seen = np.zeros(n, bool)
        comps = []
        for s in range(n):
            if seen[s]:
                continue
            stack, comp = [s], []
            seen[s] = True
            while stack:
                a = stack.pop()
                comp.append(a)
                for b in np.flatnonzero(adj[a] & ~seen):
                    seen[b] = True
                    stack.append(b)
            comps.append(np.array(comp))
        return comps

    @staticmethod
    def _rng(vals, fin):
        """Размах значений ring-буфера по конечным наблюдениям каждой точки."""
        hi = np.where(fin, vals[None, :], -np.inf).max(1)
        lo = np.where(fin, vals[None, :], np.inf).min(1)
        return np.where(np.isfinite(hi - lo), hi - lo, 0.0)

    @staticmethod
    def _rng_xy(vals, fin):
        """Размах координаты по конечным наблюдениям каждой точки (vals [n, W])."""
        hi = np.where(fin, vals, -np.inf).max(1)
        lo = np.where(fin, vals, np.inf).min(1)
        return np.where(np.isfinite(hi - lo), hi - lo, np.inf)

    def _empty_outputs(self):
        self.wpts = np.zeros((0, 3))
        self.wbig = np.zeros(0, bool)
        self.wcls = np.zeros(0, np.int8)
        self.wconf = np.zeros(0)

    def _find_obstacles(self, X, Z, H):
        """
        Препятствие = перепад высоты относительно гладкой поверхности земли. Поверхность: общая плоскость (нижняя
        огибающая) + локальная высота земли по ячейкам карты вида сверху (нижний квартиль, медиана соседей).
        Плавный склон входит в поверхность и препятствием не считается.
        """
        obst_h = self.get_param("obst_h", 0.25)
        cell = self.get_param("ground_cell", 0.5)
        A = np.column_stack((np.ones_like(H), Z, X))
        sol = np.array([np.percentile(H, 30), 0.0, 0.0])
        sel = H < sol[0] + 0.2
        for _ in range(4):
            if sel.sum() < 6:
                break
            sol = np.linalg.lstsq(A[sel], H[sel], rcond=None)[0]
            sel = (H - A @ sol) < 0.15
        plane = A @ sol
        ij = np.floor(np.column_stack((X, Z)) / cell).astype(np.int64)
        uq, inv = np.unique(ij, axis=0, return_inverse=True)
        inv = inv.ravel()
        k = len(uq)
        low = np.array([np.percentile(H[inv == c], 25) for c in range(k)])
        plane_c = np.array([plane[inv == c].mean() for c in range(k)])
        lookup = {(int(a), int(b)): c for c, (a, b) in enumerate(uq)}
        ref = np.empty(k)
        for c, (a, b) in enumerate(uq):
            nb = [low[lookup[(int(a) + da, int(b) + db)]] for da in range(-2, 3) for db in range(-2, 3)
                  if (int(a) + da, int(b) + db) in lookup]
            ref[c] = min(low[c], float(np.median(nb)))
        ref = np.clip(ref, plane_c - 0.3, plane_c + 0.5 * obst_h)
        return (H - ref[inv]) > obst_h, sol

    def _classify(self, w, h):
        n = len(self.cur)
        self.mov_clusters = []
        if n == 0:
            self._empty_outputs()
            self.dbg = None
            return
        W = self.W
        f = self.f_px
        sig = self.get_param("sigma_px", 0.7) / f
        min_hist = self.get_param("min_hist", 15)

        # --- положение точек: пересечение лучей по окну истории (с текущим креплением Rm), веса 1/расстояние^2
        order = (self.fcount - W + 1 + np.arange(W)) % W
        raw = self.raw[:, order, :].astype(np.float64)
        fin = np.isfinite(raw).all(-1)
        rr = self._rays(np.where(fin[..., None], raw, 0.0))
        d = np.einsum("wij,nwj->nwi", self.Rw_ring[order] @ self.Rm, rr)
        Cw = self.C_ring[order]
        Cn = self.C
        lam_w = self.get_param("forget", 0.99) ** (W - 1 - np.arange(W)) * self.BW_ring[order]
        rel = Cw - Cn
        dr = np.einsum("nwi,wi->nw", d, rel)
        with np.errstate(all="ignore"):
            rho = np.clip(np.where(d[..., 1] > 0.05, 1.0 / np.maximum(d[..., 1], 0.05), 30.0), 1.0, 150.0)
            P = np.full((n, 3), np.nan)
            Ninv = np.full((n, 3, 3), np.nan)
            for _ in range(2):
                wt = np.where(fin, lam_w[None] / rho ** 2, 0.0)
                N = wt.sum(1)[:, None, None] * _I3[None] - np.einsum("nw,nwi,nwj->nij", wt, d, d)
                sv = wt @ rel - np.einsum("nw,nwi->ni", wt * dr, d)
                try:
                    Ninv = np.linalg.inv(N + 1e-10 * _I3)
                except np.linalg.LinAlgError:
                    break
                P = np.einsum("nij,nj->ni", Ninv, sv) + Cn
                rho_new = np.linalg.norm(P[:, None, :] - Cw[None], axis=2)
                rho = np.clip(np.where(np.isfinite(rho_new), rho_new, rho), 1.0, 150.0)
        have = ((fin.sum(1) >= 3) & np.isfinite(P).all(1) & (Ninv[:, 0, 0] > 0) & (Ninv[:, 1, 1] > 0)
                & (Ninv[:, 2, 2] > 0))
        self.P = np.where(have[:, None], P, np.nan)
        fwd = self._fwd_dir(self.Rb)
        right = np.array([fwd[2], 0.0, -fwd[0]])
        v = np.where(have[:, None], P - Cn, 0.0)
        Zf, Xr = v @ fwd, v @ right
        Hh = np.where(have, 1.0 - P[:, 1], np.nan)  # высота над землёй (ед. h); камера на высоте 1
        with np.errstate(invalid="ignore"):
            sigH = np.where(have, sig * np.sqrt(np.maximum(Ninv[:, 1, 1], 0.0)), np.inf)

        # --- невязки по окну истории (угловые -> px)
        vv = np.where(have[:, None, None], P[:, None, :] - Cw[None], 0.0)
        vn = np.linalg.norm(vv, axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            ang = np.arctan2(np.linalg.norm(np.cross(d, vv), axis=2), (d * vv).sum(2))  # угол луч - направление на P
        okw = fin & have[:, None]
        nvalid = okw.sum(1)
        rms = np.sqrt(np.where(okw, (np.minimum(ang, 0.3) * f) ** 2, 0.0).sum(1) / np.maximum(nvalid, 1))

        cand = have & (nvalid >= min_hist) & np.isfinite(rms)  # есть достаточная история и решение
        good = cand & (Zf > 0.3)
        # порог «движущейся» адаптивный: не меньше mover_px и не меньше 3 медианных невязок популяции
        med_err = float(np.median(rms[good])) if good.any() else 0.0
        mov_raw = cand & (rms > max(self.get_param("mover_px", 2.0), 3.0 * med_err))
        # если модель «статичная сцена + горизонт» не подходит почти ко всем трекам - калибровка не сошлась
        self.calib_ok = not (cand.sum() >= 20 and mov_raw.sum() > 0.4 * cand.sum())
        if not self.calib_ok:
            good = np.zeros_like(good)
            mov_raw = np.zeros_like(mov_raw)
        if not self.blurred:  # на смазанном кадре гистерезис не меняем
            self.mov_cnt = np.where(mov_raw, np.minimum(self.mov_cnt + 1, 20),
                                    np.maximum(self.mov_cnt - 2, 0)).astype(np.int16)
        mov_p = mov_raw & (self.mov_cnt >= 5)
        stat = good & ~mov_raw
        conf = stat & (sigH < self.get_param("conf_thr", 0.12))

        self._tilt_fit(Zf, Hh, sigH, stat)

        # --- дорога / рельеф / препятствие / ориентир
        obst_range = self.get_param("obst_range", 12.0)
        landmark = conf & (Hh >= 1.0)  # выше луча камера-горизонт: деревья, здания - не препятствия
        below = conf & (Hh < 1.0)
        near = below & (Zf > 0) & (Zf <= obst_range) & (np.abs(Xr) <= obst_range)
        obst = np.zeros(n, bool)
        self.plane_sol, self.plane_n = None, int(near.sum())
        if near.sum() >= 6:
            om, self.plane_sol = self._find_obstacles(Xr[near], Zf[near], Hh[near])
            obst[np.flatnonzero(near)] = om
        road = below & ~obst & ((Zf <= obst_range) | (np.abs(Hh) < self.get_param("road_tol", 0.12)))

        # --- движущиеся: кластеры аномальных точек; одиночные аномальные точки - шум (снег, мусор, капли)
        moving = np.zeros(n, bool)
        noise = np.zeros(n, bool)
        mi = np.flatnonzero(mov_p)
        if len(mi) > 0:
            pos = self.cur[mi].astype(np.float64)
            dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
            for comp in self._components(dist < self.get_param("cluster_dist", 0.06) * w):
                if len(comp) >= self.get_param("cluster_min", 3):
                    moving[mi[comp]] = True
                    self.mov_clusters.append(pos[comp])
                else:
                    noise[mi[comp]] = True

        # --- застывшие: почти не двигаются в кадре, хотя дрон едет/поворачивает, и далеко от FOE
        with np.errstate(invalid="ignore"):
            rng = np.maximum(self._rng_xy(raw[..., 0], fin), self._rng_xy(raw[..., 1], fin))
        rng = np.where(np.isfinite(rng), rng, np.inf)
        dD = self._rng(self.D_ring[order], fin)
        dPsi = self._rng(self.PSI_ring[order], fin)
        c = self.img_c
        rn = np.linalg.norm(self.cur - self._foe_raw(c), axis=1)
        frozen = ((fin.sum(1) >= self.get_param("frozen_age", 30)) & (rng < self.get_param("frozen_px", 1.2))
                  & ((dD >= self.get_param("min_approach", 0.3)) | (dPsi >= 0.03)) & (rn > 0.15 * w))

        cls = np.zeros(n, np.int8)
        cls[road] = CLS_ROAD
        cls[landmark] = CLS_LANDMARK
        cls[obst] = CLS_OBST
        cls[moving] = CLS_MOVING
        cls[noise] = CLS_NOISE
        cls[frozen] = CLS_FROZEN
        self.cls = cls
        self.kfit = np.full(n, np.nan, np.float32)
        self.hh = np.where(stat, Hh, np.nan).astype(np.float32)
        with np.errstate(invalid="ignore"):
            wc = np.where(conf, np.clip(1.0 - sigH / self.get_param("conf_thr", 0.12), 0.0, 1.0), np.nan)
        self.wconf_pt = wc
        self.dbg = {"err": rms, "good": good, "sigH": sigH, "H": Hh, "Z": Zf, "X": Xr, "nvalid": nvalid, "conf": conf}

        # --- 3D-облако (X, H, Z) в метрах (единицы h * cam_height) для дороги, препятствий и ориентиров
        use = (road | obst | landmark)
        sc = self.get_param("cam_height", 1.0)
        pts = np.column_stack((Xr[use], Hh[use], Zf[use]))
        cl = cls[use]
        cf = wc[use]
        keep = (pts[:, 2] > 0) & (pts[:, 2] < 500) if len(pts) else np.zeros(0, bool)
        pts, cl, cf = pts[keep] * sc, cl[keep], cf[keep]
        big = np.zeros(len(pts), bool)
        ob = cl == CLS_OBST
        if ob.any():
            cell = self.get_param("ground_cell", 0.5) * sc
            ij = np.floor(pts[ob][:, [0, 2]] / cell).astype(np.int64)
            _, inv, cnt = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
            big[np.flatnonzero(ob)] = cnt[inv.ravel()] >= self.get_param("obst_min_pts", 3)
        self.wpts, self.wcls, self.wbig, self.wconf = pts, cl, big, cf

    def _drop_frozen(self, c):
        """Застывшие точки: запоминаем место в маске посева и убираем из трекинга."""
        fr = self.cls == CLS_FROZEN
        if not fr.any():
            return
        self.n_frozen_dropped += int(fr.sum())
        self.last_frozen_ids = list(self.tid[fr][-50:])
        if self.frozen_pts_low is not None:
            for x, y in self.cur[fr]:
                cv2.circle(self.frozen_pts_low, (int(x / 4), int(y / 4)), 3, 255, -1)
        self._select(~fr, record=False)

    def _drop_noise(self):
        """Одиночные аномальные точки: убираем из трекинга и ненадолго запрещаем пересев на том же месте."""
        nz = self.cls == CLS_NOISE
        if not nz.any():
            return
        self.n_noise_dropped += int(nz.sum())
        if self.noise_ban is not None:
            for x, y in self.cur[nz]:
                cv2.circle(self.noise_ban, (int(x / 4), int(y / 4)), 4, 40, -1)
        self._select(~nz, record=False)

    def _select(self, keep, record=True):
        keep = np.asarray(keep, bool)
        if record and (~keep).any():
            self.life.extend(self.age[~keep].tolist())
        n_old = len(keep)
        for name, _, _, _ in self._pt_fields():
            setattr(self, name, getattr(self, name)[keep])
        if self.dbg is not None:
            self.dbg = {k: (v[keep] if len(v) == n_old else v) for k, v in self.dbg.items()}
        if getattr(self, "wconf_pt", None) is not None and len(self.wconf_pt) == n_old:
            self.wconf_pt = self.wconf_pt[keep]

    # ------------------------------------------------------------------ добавление точек

    def _add_points(self, xy, c, ids=None):
        """Добавляет новые точки (xy - исходные пиксели текущего кадра)."""
        m = len(xy)
        if m == 0:
            return
        self._set_geometry(2.0 * c[0], 2.0 * c[1])
        W = self.W
        slot = self.fcount % W
        if ids is None:
            ids = np.arange(self.next_id, self.next_id + m, dtype=np.int64)
        self.next_id = max(self.next_id, int(np.max(ids)) + 1)
        xy = np.asarray(xy, np.float32)
        for name, dt, tail, fill in self._pt_fields():
            new = np.full((m,) + tail, fill, dt)
            if name == "cur":
                new = xy.copy()
            elif name == "tid":
                new = np.asarray(ids, np.int64)
            elif name == "hist":
                new[:, slot, :] = self._stabilize(xy, c)
            elif name == "raw":
                new[:, slot, :] = xy
            setattr(self, name, np.concatenate([getattr(self, name), new]))

    def _replenish_features(self, gray, roi_coords):
        x1, y1, x2, y2 = roi_coords
        h, w = gray.shape
        max_total = self.get_param("max_corners", 400)
        min_dist = self.get_param("min_distance", 25)
        c = np.array([w / 2.0, h / 2.0])

        excl = self.get_frozen_mask()  # где нельзя сеять точки
        ban = None
        if self.noise_ban is not None and (self.noise_ban > 0).any():
            ban = cv2.resize((self.noise_ban > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        zone_w = (x2 - x1) // 3
        zones = [(x1, x1 + zone_w), (x1 + zone_w, x1 + 2 * zone_w), (x1 + 2 * zone_w, x2)]
        target = max_total // 3
        cur = self.cur.astype(np.float64)
        new_all = []

        for zx1, zx2 in zones:
            if len(cur) > 0:
                cnt = int(((cur[:, 0] >= zx1) & (cur[:, 0] < zx2)).sum())
            else:
                cnt = 0
            needed = target - cnt
            if needed <= 0:
                continue
            mask = np.zeros_like(gray)
            mask[y1:y2, zx1:zx2] = 255
            if excl is not None:
                mask[excl > 0] = 0
            if ban is not None:
                mask[ban > 0] = 0
            feats = cv2.goodFeaturesToTrack(gray, maxCorners=needed, qualityLevel=0.01,
                                            minDistance=min_dist, mask=mask)
            if feats is None:
                continue
            for nc in feats.reshape(-1, 2):
                if len(cur) > 0 and np.min(np.linalg.norm(cur - nc, axis=1)) < min_dist:
                    continue
                new_all.append(nc)
                cur = np.vstack([cur, nc]) if len(cur) > 0 else nc.reshape(1, 2)

        if new_all:
            self._add_points(np.array(new_all, np.float32), c)

    # ------------------------------------------------------------------ маски

    def _update_frozen_acc(self, gray):
        h, w = gray.shape
        small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        if self.frozen_acc is None or self.frozen_acc.shape != small.shape:
            self.frozen_acc = np.zeros(small.shape, np.float32)
            self.edge_acc = np.zeros(small.shape, np.float32)
            self.frozen_pts_low = np.zeros(small.shape, np.uint8)
            self.noise_ban = np.zeros(small.shape, np.uint8)
            self.mover_acc = np.zeros(small.shape, np.float32)
            self._prev_small = None
        if self.noise_ban is not None:
            np.subtract(self.noise_ban, 1, out=self.noise_ban, where=self.noise_ban > 0)
        if self._prev_small is not None:
            d = cv2.absdiff(small, self._prev_small)
            if float(d.mean()) > 1.0:  # сцена меняется (дрон едет)
                still = (d < 3).astype(np.float32)
                self.frozen_acc = 0.98 * self.frozen_acc + 0.02 * still
                gx = cv2.Sobel(small, cv2.CV_16S, 1, 0, ksize=3)
                gy = cv2.Sobel(small, cv2.CV_16S, 0, 1, ksize=3)
                edge = ((np.abs(gx) + np.abs(gy)) > 60).astype(np.float32)
                self.edge_acc = 0.98 * self.edge_acc + 0.02 * edge
        self._prev_small = small

    def _update_mover_acc(self):
        """Накопленная карта областей движущихся объектов: выпуклые оболочки кластеров (+ круги у точек)."""
        if self.mover_acc is None:
            return
        m = np.zeros(self.mover_acc.shape, np.uint8)
        for cl in self.mov_clusters:
            q = np.round(cl / 4.0).astype(np.int32)
            for x, y in q:
                cv2.circle(m, (int(x), int(y)), 3, 255, -1)
            if len(q) >= 3:
                cv2.fillConvexPoly(m, cv2.convexHull(q), 255)
        self.mover_acc = 0.8 * self.mover_acc + 0.2 * (m > 0).astype(np.float32)

    def get_frozen_mask(self):
        """uint8 (0/255) размера кадра: области, где изображение стабильно перекрыто (корпус дрона, графика)."""
        if self.frozen_acc is None or self.img_wh is None:
            return None
        if self._frozen_cache is None:
            # застывшее = неподвижное И со стабильной структурой (края); плоское небо/туман не считается
            stable = (self.frozen_acc > 0.85) & (self.edge_acc > 0.85)
            low = ((stable | (self.frozen_pts_low > 0)).astype(np.uint8)) * 255
            low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            self._frozen_cache = cv2.resize(low, self.img_wh, interpolation=cv2.INTER_NEAREST)
        return self._frozen_cache

    def get_mover_mask(self):
        """uint8 (0/255) размера кадра: области независимо движущихся объектов."""
        if self.mover_acc is None or self.img_wh is None:
            return None
        if self._mover_cache is None:
            low = (self.mover_acc > 0.35).astype(np.uint8) * 255
            low = cv2.morphologyEx(low, cv2.MORPH_CLOSE, self._k3)
            self._mover_cache = cv2.resize(low, self.img_wh, interpolation=cv2.INTER_NEAREST)
        return self._mover_cache

    # ------------------------------------------------------------------ геттеры для фильтра

    def get_points(self):
        """[{'pt': (x, y), 'age': int, 'cls': int}] - все отслеживаемые точки."""
        return [{'pt': (float(p[0]), float(p[1])), 'age': int(a), 'cls': int(c)}
                for p, a, c in zip(self.cur, self.age, self.cls)]

    def get_wpoints(self):
        """np[N,3]: (X боковое, H высота над землёй, Z вперёд) в метрах (единицы высоты камеры * cam_height)."""
        return self.wpts

    def get_wclasses(self):
        return self.wcls

    def get_wbig(self):
        """Маска «крупных» препятствий (плотная ячейка карты) для get_wpoints()."""
        return self.wbig

    def get_wconf(self):
        """Уверенность 0..1 (по неопределённости высоты) для get_wpoints()."""
        return self.wconf

    def get_calibration(self):
        return {"foe_x": self.xf, "horizon_y": self.fy, "G": self.D, "g": self._last_g, "ok": self.calib_ok}

    def get_foe(self):
        """(x, y) центра расширения потока / горизонта в пикселях текущего кадра или None."""
        if self.img_wh is None or self.xf is None:
            return None
        c = np.array([self.img_wh[0] / 2.0, self.img_wh[1] / 2.0])
        foe = self._foe_raw(c)
        return float(foe[0]), float(foe[1])

    def get_class_counts(self):
        return {cl: int((self.cls == cl).sum()) for cl in ALL_CLASSES}

    def get_track_stats(self):
        """Статистика жизни точек: число, возраст max/mean (кадров), средняя жизнь завершённых, срывы за ~100 кадров."""
        n = len(self.age)
        return {"n": n,
                "age_max": int(self.age.max()) if n else 0,
                "age_mean": float(self.age.mean()) if n else 0.0,
                "life_mean": float(np.mean(self.life)) if len(self.life) else 0.0,
                "slips": int(sum(self.slip_recent)),
                "noise_dropped": self.n_noise_dropped}

    def get_mover_clusters(self):
        """Кластеры точек движущихся объектов: список np[k,2] (пиксели текущего кадра)."""
        return self.mov_clusters
