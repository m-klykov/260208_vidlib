"""
SlamLongModel - модель SLAM по ДЛИННОЙ истории точек (замена m_slam_cv2d для камеры наземного дрона).

Старую модель SlamCv2dModel не трогаем: интерфейс тот же (update / get_points / get_wpoints / ...).

Идея. Камера жёстко закреплена на дроне, высота камеры, fov и наклон неизвестны, одометрия грубая.
Поэтому всё считаем в единицах высоты камеры (h = 1) и по траекториям точек за длинное окно.
Для неподвижной точки после компенсации вращения камеры (yaw / pitch / roll):
  b = y - y_h           - расстояние от горизонта (y_h - строка центра расширения потока FOE)
  a = x - x_f           - смещение от оси движения
  1/b линейно по накопленному пути G:  1/b_k = c - k * G_k,   k = 1 / (1 - H/h)  (H - высота над землёй)
  a/b постоянно (поправка на yaw: rho_k = a_k/b_k - sum(t_j / b_j))
G (путь в единицах f*h) берётся из точек дороги (нижняя центральная часть кадра): g = 1/b_prev - 1/b_cur.
Отсюда: H/h = 1 - 1/k, X/h = (a/b)/k, Z/h = f/(k*b).
Классы точек: дорога / препятствие / застывшая (элементы дрона, экранная графика) / движущаяся.
"""
import cv2
import numpy as np

from .m_slam_base import SlamBaseModel

CLS_UNKNOWN = 0
CLS_ROAD = 1
CLS_OBST = 2
CLS_FROZEN = 3
CLS_MOVING = 4


def _wmedian(x, w):
    """Взвешенная медиана."""
    idx = np.argsort(x)
    x = x[idx]
    cw = np.cumsum(w[idx])
    return x[min(len(x) - 1, int(np.searchsorted(cw, 0.5 * cw[-1])))]


class SlamLongModel(SlamBaseModel):

    # ------------------------------------------------------------------ параметры

    def _add_system_params(self):
        self.lk_params = dict(winSize=(21, 21), maxLevel=3)
        self.min_rot_pts = 12  # минимум точек для оценки вращения
        self.foe_window = 20  # окно (кадров) для оценки центра расширения потока
        self.foe_every = 5  # как часто уточнять FOE
        self.foe_yaw_tol = 6.0  # px: при большем повороте за окно FOE не уточняем
        self.foe_ema = 0.3
        self.b_min_frac = 0.02  # |b| меньше этой доли высоты кадра - точка у горизонта, 1/b ненадёжно
        self.step_damp = 0.9
        self.pitch_leak = 1.0 / 60.0  # утечка накопленного pitch за кадр
        self.roll_leak = 1.0 / 150.0
        self.lat_mode = 1  # поправка на yaw в боковом тесте: 0 нет, 1 по t_x, 2 по сглаженному t_x
        self.xf = None  # x центра расширения потока (в координатах кадра с компенсированным креном)
        self.fy = None  # y горизонта в стабилизированных координатах
        self.frozen_acc = None
        self.frozen_pts_low = None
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
            "hist_len": {"type": "int", "min": 30, "max": 240, "default": 90},  # длина истории точек, кадров
            "min_hist": {"type": "int", "min": 6, "max": 60, "default": 15},  # минимум кадров истории для оценки
            "min_approach": {"type": "float", "min": 0.02, "max": 1.0, "default": 0.15},  # минимальная база (сближение)
            "road_tol": {"type": "float", "min": 0.02, "max": 0.5, "default": 0.12},  # |H|/h для класса «дорога»
            "obst_h": {"type": "float", "min": 0.05, "max": 2.0, "default": 0.25},  # H/h для класса «препятствие»
            "obst_min_pts": {"type": "int", "min": 1, "max": 20, "default": 3},  # точек в ячейке для «крупного» препятствия
            "mover_px": {"type": "float", "min": 0.5, "max": 10.0, "default": 2.0},  # невязка траектории движущейся точки
            "frozen_px": {"type": "float", "min": 0.2, "max": 5.0, "default": 1.2},  # размах застывшей точки
            "frozen_age": {"type": "int", "min": 10, "max": 200, "default": 30},
            "fb_thr": {"type": "float", "min": 0.2, "max": 3.0, "default": 1.0},  # допуск проверки потока вперёд-назад
            "turn_gate": {"type": "float", "min": 0.2, "max": 10.0, "default": 1.5},  # px/кадр: быстрее - поворот, классификацию пропускаем
        }

    # ------------------------------------------------------------------ состояние

    def reset(self):
        super().reset()
        self._init_state()

    def _init_state(self):
        W = int(self.get_param("hist_len", 90))
        self.W = W
        self.fcount = 0
        self.cur = np.zeros((0, 2), np.float32)  # позиции точек в последнем кадре
        self.tid = np.zeros(0, np.int64)
        self.hist = np.full((0, W, 2), np.nan, np.float32)  # (A, Yv) - стабилизированные координаты
        self.raw = np.full((0, W, 2), np.nan, np.float32)  # исходные пиксели
        self.age = np.zeros(0, np.int32)
        self.cls = np.zeros(0, np.int8)
        self.kfit = np.full(0, np.nan, np.float32)
        self.hh = np.full(0, np.nan, np.float32)
        self.mov_cnt = np.zeros(0, np.int16)
        self.G_ring = np.zeros(W)
        self.TX_ring = np.zeros(W)
        self.SX_ring = np.zeros(W)
        self.SY_ring = np.zeros(W)
        self.foe_locked = False
        self.turning = False
        self.calib_ok = True
        self.S = np.zeros(2)
        self.rho = 0.0
        self.G = 0.0
        self.next_id = 0
        self.wpts = np.zeros((0, 3))
        self.wbig = np.zeros(0, bool)
        self.wcls = np.zeros(0, np.int8)
        self.last_frozen_ids = []
        self.n_frozen_dropped = 0
        self._frozen_cache = None
        self._mover_cache = None
        self._last_rot = (np.zeros(2), 0.0)
        self._last_g = 0.0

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

        roi = (int(w * self.get_param("roi_left", 0.0)), int(h * self.get_param("roi_top", 0.0)),
               int(w * self.get_param("roi_right", 1.0)), int(h * self.get_param("roi_bottom", 1.0)))

        if self.prev_gray is not None:
            if len(self.cur) > 0:
                p0 = self.cur.reshape(-1, 1, 2)
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **self.lk_params)
                ok = np.zeros(len(self.cur), bool)
                if p1 is not None:
                    pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **self.lk_params)
                    if pb is not None:
                        fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
                        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < self.get_param("fb_thr", 1.0))
                    p1 = p1.reshape(-1, 2)
                self._advance(p1, ok, w, h, roi)
            else:
                self._advance(None, None, w, h, roi)

        self._replenish_features(gray, roi)
        self.prev_gray = gray.copy()

    # ------------------------------------------------------------------ геометрическое ядро (без изображений)

    def _advance(self, p1, ok, w, h, roi):
        """Один шаг по готовым трекам: p1 - новые позиции текущих точек (в порядке self.cur), ok - маска успеха."""
        c = np.array([w / 2.0, h / 2.0])
        self.fcount += 1
        slot = self.fcount % self.W
        n = len(self.cur)
        x1, y1, x2, y2 = roi

        t, om = np.zeros(2), 0.0
        if n > 0 and p1 is not None:
            inroi = (p1[:, 0] >= x1) & (p1[:, 0] <= x2) & (p1[:, 1] >= y1) & (p1[:, 1] <= y2)
            keep = ok & inroi
            if keep.sum() >= self.min_rot_pts:
                t, om = self._estimate_rotation(self.cur[keep].astype(np.float64),
                                                p1[keep].astype(np.float64), c)
            newcur = p1[keep]
        else:
            keep = np.zeros(n, bool)
            newcur = np.zeros((0, 2), np.float32)
        self._select(keep)
        self.cur = newcur.astype(np.float32)
        self._last_rot = (t, om)

        # накопленное вращение. pitch (S_y) и roll (rho) - с утечкой (фильтр высоких частот): быстрое дрожание
        # компенсируем, а постоянное смещение/дрейф оценки (он положительной обратной связью через FOE уводил S_y в сотни px)
        # в разностях между кадрами сокращается. S_x (yaw) без утечки: поворот - реальное движение.
        self.rho = self.rho * (1.0 - self.roll_leak) + om
        cr, sr = np.cos(self.rho), np.sin(self.rho)
        dS = np.array([[cr, sr], [-sr, cr]]) @ t  # R(-rho) * t
        self.S = np.array([self.S[0] + dS[0], self.S[1] * (1.0 - self.pitch_leak) + dS[1]])
        self.SX_ring[slot] = self.S[0]
        self.SY_ring[slot] = self.S[1]
        self.TX_ring[slot] = dS[0]

        # углы для отображения (знаки как в старой модели; поворот по yaw/pitch - из сдвига кадра)
        ppd = w / self.get_param("fov_h", 111.0)
        self.curr_yaw -= t[0] / ppd
        self.curr_pitch += t[1] / ppd
        self.curr_roll -= np.degrees(om)
        self.curr_pitch *= 0.95
        self.curr_roll *= 0.95

        # запись текущего слота истории
        self.age += 1
        if len(self.cur) > 0:
            self.hist[:, slot, :] = self._stabilize(self.cur, c)
            self.raw[:, slot, :] = self.cur

        # путь G по точкам дороги
        g = self._estimate_g(w, h) if len(self.cur) > 0 else 0.0
        self._last_g = g
        self.G += g
        self.G_ring[slot] = self.G
        f_px = (w / 2.0) / np.tan(np.radians(self.get_param("fov_h", 111.0)) / 2.0)
        step_m = g * f_px * self.get_param("cam_height", 1.0)
        self.curr_step_m = self.step_damp * self.curr_step_m + (1 - self.step_damp) * step_m * 30.0
        self.curr_velocity = self.curr_step_m / max(self.get_param("cam_height", 1.0), 1e-6)
        yaw_rad = np.radians(self.curr_yaw)
        self.curr_x += step_m * np.sin(-yaw_rad)
        self.curr_y += step_m * np.cos(-yaw_rad)

        recent = self.TX_ring[(self.fcount - 7 + np.arange(8)) % self.W]
        self.turning = abs(float(recent.mean())) > self.get_param("turn_gate", 1.5)

        if self.fcount >= 15 and self.fcount % self.foe_every == 0:
            self._update_foe(w, h)

        if self.turning:
            # модель вращения - сдвиг кадра; при быстром повороте (широкий fov) она неточна, не классифицируем
            self.cls[self.cls != CLS_FROZEN] = CLS_UNKNOWN
            self.wpts, self.wcls, self.wbig = np.zeros((0, 3)), np.zeros(0, np.int8), np.zeros(0, bool)
        else:
            self._classify(w, h)
        self._drop_frozen(c)
        self._update_mover_acc()
        self._frozen_cache = None
        self._mover_cache = None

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

    def _estimate_rotation(self, p0, p1, c):
        """
        Сдвиг кадра t=(tx,ty) и поворот om из условия: поток от поступательного движения направлен от FOE,
        то есть n_i . (delta_i - t - om*perp(p0_i - c)) = 0, n_i - нормаль к лучу из FOE. Робастно (Коши).
        """
        zero = (np.zeros(2), 0.0)
        foe = self._foe_raw(c)
        r = p0 - foe
        rn = np.linalg.norm(r, axis=1)
        m = rn > 15.0
        if m.sum() < self.min_rot_pts:
            return zero
        p0, p1, r, rn = p0[m], p1[m], r[m], rn[m]
        nrm = np.column_stack((-r[:, 1], r[:, 0])) / rn[:, None]
        pc = p0 - c
        perp = np.column_stack((-pc[:, 1], pc[:, 0])) / 300.0  # масштаб столбца крена для обусловленности
        M = np.column_stack((nrm[:, 0], nrm[:, 1], (nrm * perp).sum(1)))
        y = (nrm * (p1 - p0)).sum(1)
        w0 = np.minimum(rn, 150.0) / 150.0
        w = w0.copy()
        sol = np.zeros(3)
        for _ in range(4):
            Mw = M * w[:, None]
            A = Mw.T @ M + 1e-6 * w.sum() * np.eye(3)
            try:
                sol = np.linalg.solve(A, Mw.T @ y)
            except np.linalg.LinAlgError:
                return zero
            res = y - M @ sol
            s = max(1.4826 * np.median(np.abs(res)), 0.1)
            w = w0 / (1.0 + (res / (2.0 * s)) ** 2)
        return sol[:2], sol[2] / 300.0

    def _estimate_g(self, w, h):
        """Приращение пути g за кадр (в единицах 1/px: S/(f*h)) по точкам дороги."""
        prev = (self.fcount - 1) % self.W
        slot = self.fcount % self.W
        hp = self.hist[:, prev, :].astype(np.float64)
        hc = self.hist[:, slot, :].astype(np.float64)
        b0 = hp[:, 1] - self.fy
        b1 = hc[:, 1] - self.fy
        a1 = hc[:, 0] - self.xf
        lo, hi = 0.04 * h, 0.5 * h
        with np.errstate(invalid="ignore"):
            m = (np.isfinite(b0) & np.isfinite(b1) & (b0 > lo) & (b1 > lo) & (b1 < hi)
                 & (np.abs(a1) < 0.4 * w) & (self.age >= 3))
        if m.sum() < 8:
            return 0.0
        dz = 1.0 / b0[m] - 1.0 / b1[m]
        wt = (b1[m] / lo) ** 4
        return max(float(_wmedian(dz, wt)), 0.0)

    def _update_foe(self, w, h):
        """
        Центр расширения потока (FOE) по СЫРЫМ координатам (с компенсацией только крена, без сдвигов S):
        иначе смещение оценки вращения (которое само зависит от FOE) накапливалось бы и уводило FOE.
        y (горизонт) - из согласованности дороги, x - из пересечения прямых траекторий при известном y.
        """
        L = min(self.foe_window, self.W)
        order = (self.fcount - L + 1 + np.arange(L)) % self.W
        sx = self.SX_ring[order]
        y_now = self._foe_y_search(w, h)
        if y_now is None:
            return
        x_now = None
        if abs(sx[-1] - sx[0]) <= self.foe_yaw_tol:  # при повороте линии траекторий искривлены - x не уточняем
            x_now = self._foe_x_lines(w, h, y_now, order)
        self.foe_dbg = f"ok y={y_now:.0f} x={'-' if x_now is None else int(x_now)}"
        fy_u = y_now - self.S[1]  # в стабилизированной системе
        if not self.foe_locked:
            self.xf = self.xf if x_now is None else x_now
            self.fy, self.foe_locked = fy_u, True
        else:
            a = self.foe_ema * 0.4  # горизонт - свойство крепления камеры, меняется медленно
            self.fy = (1 - a) * self.fy + a * fy_u
            if x_now is not None:
                self.xf = (1 - 0.1) * self.xf + 0.1 * x_now

    def _foe_y_search(self, w, h):
        """
        Горизонт y_h (строка FOE в текущем кадре) по точкам нижней части кадра (дорога).
        Для дороги сближение 1/b0 - 1/b1 за лаг одинаково у всех точек, если y_h выбран верно;
        общий сдвиг кадра по pitch s за лаг подбираем вместе (в сетке).
        """
        L = min(10, self.W - 1)
        if self.fcount < L + 5 or len(self.cur) < 25:
            return None
        prior = self.get_param("horizon_y0", 0.5) * h  # положение горизонта, заданное пользователем
        sl0, sl1 = (self.fcount - L) % self.W, self.fcount % self.W
        h0 = self.hist[:, sl0, :].astype(np.float64)
        h1 = self.hist[:, sl1, :].astype(np.float64)
        y0 = h0[:, 1] + self.SY_ring[sl0]
        y1 = h1[:, 1] + self.SY_ring[sl1]
        with np.errstate(invalid="ignore"):
            m = (np.isfinite(y0) & np.isfinite(y1) & (y0 > max(0.62 * h, prior + 0.14 * h)) & (y1 > y0)
                 & (np.abs(h1[:, 0] - self.xf) < 0.4 * w))
        if m.sum() < 25:
            self.foe_dbg = "few_road"
            return None
        y0, y1 = y0[m], y1[m]

        def cost(yh, sh):
            b0 = y0[None, None, :] - yh[:, None, None]
            b1 = y1[None, None, :] - sh[None, :, None] - yh[:, None, None]
            bad = (b0 < 15) | (b1 < 15)
            b0 = np.where(bad, 1.0, b0)
            b1 = np.where(bad, 1.0, b1)
            d = 1.0 / b0 - 1.0 / b1
            d = np.where(bad, np.nan, d)
            med = np.nanmedian(d, axis=2, keepdims=True)
            r = (d - med) * b1 ** 2
            c = np.nanmean(np.minimum(r ** 2, 9.0), axis=2)
            return np.where(np.isfinite(c), c, 9.0), med[..., 0] * np.mean(b1) ** 2

        yh = np.arange(max(prior - 0.12 * h, 0.02 * h), prior + 0.12 * h, 3.0)
        sh = np.arange(-24.0, 24.1, 2.0)
        c, sig = cost(yh, sh)
        iy, isx = np.unravel_index(np.argmin(c), c.shape)
        cmin = c[iy, isx]
        if sig[iy, isx] < 1.5 or cmin * 1.8 > float(np.mean(c)):
            self.foe_dbg = f"weak(sig={sig[iy, isx]:.1f},c={cmin:.2f}/{np.mean(c):.2f})"
            return None
        yh2 = np.arange(yh[iy] - 6, yh[iy] + 6.1, 1.0)
        sh2 = np.arange(sh[isx] - 3, sh[isx] + 3.1, 0.5)
        c2, _ = cost(yh2, sh2)
        iy2, is2 = np.unravel_index(np.argmin(c2), c2.shape)
        return float(yh2[iy2] + sh2[is2])  # горизонт в текущем кадре (в кадре n-L был yh2, затем сдвиг s)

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

    def _classify(self, w, h):
        n = len(self.cur)
        if n == 0:
            self.wpts = np.zeros((0, 3))
            self.wbig = np.zeros(0, bool)
            self.wcls = np.zeros(0, np.int8)
            return
        W = self.W
        order = (self.fcount - W + 1 + np.arange(W)) % W
        Hs = self.hist[:, order, :].astype(np.float64)
        Rw = self.raw[:, order, :].astype(np.float64)
        Gv = self.G_ring[order]
        TX = self.TX_ring[order]
        A, Y = Hs[..., 0], Hs[..., 1]
        fin = np.isfinite(A) & np.isfinite(Y)
        b = Y - self.fy
        bmin = self.b_min_frac * h
        with np.errstate(invalid="ignore"):
            okb = fin & (np.abs(b) > bmin)
        nvalid = okb.sum(1)
        bb = np.where(okb, b, 1.0)

        Gb = np.broadcast_to(Gv - Gv[-1], A.shape)
        gmax = np.where(fin, Gb, -np.inf).max(1)
        gmin = np.where(fin, Gb, np.inf).min(1)
        dG = np.where(np.isfinite(gmax - gmin), gmax - gmin, 0.0)
        min_dG = self.get_param("min_approach", 0.15) / (0.25 * h)

        # 1/b = icpt + slope * G, веса b^4 (шум пикселя -> шум 1/b ~ 1/b^2)
        z = np.where(okb, 1.0 / bb, 0.0)
        wt = np.where(okb, (bb / (0.25 * h)) ** 4, 0.0)
        Sw = wt.sum(1)
        Swg, Swz = (wt * Gb).sum(1), (wt * z).sum(1)
        Swgg, Swgz = (wt * Gb * Gb).sum(1), (wt * Gb * z).sum(1)
        den = Sw * Swgg - Swg ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (Sw * Swgz - Swg * Swz) / den
            icpt = (Swz - slope * Swg) / Sw
            resid = z - (icpt[:, None] + slope[:, None] * Gb)
            rb = np.sqrt(np.where(okb, (resid * bb ** 2) ** 2, 0.0).sum(1) / np.maximum(nvalid, 1))
            k = -slope
            # боковое постоянство a/b с поправкой на yaw
            a = A - self.xf
            rho = np.where(okb, a / bb, 0.0)
            both = okb[:, 1:] & okb[:, :-1]
            if self.lat_mode == 0:
                TXu = np.zeros_like(TX)
            elif self.lat_mode == 2:
                TXu = np.convolve(np.pad(TX, (4, 4), mode="edge"), np.ones(9) / 9.0, mode="valid")
            else:
                TXu = TX
            term = np.where(both, TXu[None, 1:] / bb[:, :-1], 0.0)
            C = np.concatenate([np.zeros((n, 1)), np.cumsum(term, axis=1)], axis=1)
            wb = np.where(okb, bb ** 2, 0.0)
            wsum = np.maximum(wb.sum(1), 1e-9)
            inv = np.where(okb, 1.0 / bb, 0.0)
            minv = (wb * inv).sum(1) / wsum
            ub = np.where(okb, (inv - minv[:, None]) * bb, 0.0)  # d(невязка)/d(x_f), px на 1 px сдвига x_f

            def lat_resid(Cc):
                rt = rho - Cc
                mrt = (wb * rt).sum(1) / wsum
                # горизонтальное смещение (rt-mrt)*b -> расстояние до луча из FOE (делим на sqrt(1+rho^2)):
                # иначе точки сбоку и у горизонта раздувают невязку шумом в b
                return np.where(okb, (rt - mrt[:, None]) * bb / np.sqrt(1.0 + mrt[:, None] ** 2), 0.0)

            # a/b постоянно только при точном x_f. Невязка линейна по сдвигу x_f, поэтому x_f уточняем по ВСЕМ трекам
            # длинной истории. Без поправки на yaw (смещение оценки t_x неотличимо от ошибки x_f) и только при малом yaw.
            sxr = self.SX_ring[order]
            if np.ptp(sxr) < 12.0 and self.fcount >= self.W:
                e0 = lat_resid(np.zeros_like(C))
                ra0 = np.sqrt((e0 ** 2).sum(1) / np.maximum(nvalid, 1))
                sel = (nvalid >= self.get_param("min_hist", 15)) & np.isfinite(ra0)
                if sel.sum() >= 15:
                    wq = 1.0 / (1.0 + (ra0[sel] / (2.0 * max(np.median(ra0[sel]), 0.3))) ** 2)
                    dxf = float((wq * (e0[sel] * ub[sel]).sum(1)).sum()
                                / max((wq * (ub[sel] ** 2).sum(1)).sum(), 1e-9))
                    self.xf += 0.1 * float(np.clip(dxf, -25.0, 25.0))
                    rho = np.where(okb, (A - self.xf) / bb, 0.0)
            e = lat_resid(C)
            ra = np.sqrt((e ** 2).sum(1) / np.maximum(nvalid, 1))

        min_hist = self.get_param("min_hist", 15)
        good = ((nvalid >= min_hist) & np.isfinite(slope) & np.isfinite(k) & (dG >= min_dG)
                & (den > 1e-9 * Sw * np.maximum(Swgg, 1e-30)))
        err = np.maximum(rb, ra)
        self.dbg = {"rb": rb, "ra": ra, "k": k, "good": good, "dG": dG, "nvalid": nvalid}
        # порог «движущейся» адаптивный: не меньше mover_px и не меньше 3 медианных невязок популяции
        # (на сжатом видео шум трекинга выше, чем на синтетике)
        med_err = float(np.median(err[good])) if good.any() else 0.0
        mov_raw = good & (err > max(self.get_param("mover_px", 2.0), 3.0 * med_err))
        # если модель «дорога + горизонт» не подходит почти ко всем трекам - калибровка не сошлась (а не «все движутся»)
        self.calib_ok = not (good.sum() >= 20 and mov_raw.sum() > 0.4 * good.sum())
        if not self.calib_ok:
            good = np.zeros_like(good)
            mov_raw = np.zeros_like(mov_raw)
        # «движущаяся» только если нарушение держится несколько кадров подряд (иначе мерцание классов)
        self.mov_cnt = np.where(mov_raw, np.minimum(self.mov_cnt + 1, 20), np.maximum(self.mov_cnt - 2, 0)).astype(np.int16)
        mov = mov_raw & (self.mov_cnt >= 5)
        stat = good & ~mov_raw & (np.abs(k) > 0.05)
        with np.errstate(divide="ignore", invalid="ignore"):
            Hh = np.clip(1.0 - 1.0 / k, -20.0, 20.0)
        road = stat & (np.abs(Hh) < self.get_param("road_tol", 0.12)) & (k > 0)
        obst = stat & (Hh >= self.get_param("obst_h", 0.25))

        # застывшие: почти не двигаются в кадре, хотя дрон едет, и далеко от FOE
        with np.errstate(invalid="ignore"):
            rng = np.maximum(np.nanmax(Rw[..., 0], axis=1) - np.nanmin(Rw[..., 0], axis=1),
                             np.nanmax(Rw[..., 1], axis=1) - np.nanmin(Rw[..., 1], axis=1))
        c = np.array([w / 2.0, h / 2.0])
        rn = np.linalg.norm(self.cur - self._foe_raw(c), axis=1)
        frozen = ((fin.sum(1) >= self.get_param("frozen_age", 30)) & (rng < self.get_param("frozen_px", 1.2))
                  & (dG >= min_dG) & (rn > 0.15 * w))

        cls = np.zeros(n, np.int8)
        cls[road] = CLS_ROAD
        cls[obst] = CLS_OBST
        cls[mov] = CLS_MOVING
        cls[frozen] = CLS_FROZEN
        self.cls = cls
        self.kfit = np.where(good, k, np.nan).astype(np.float32)
        self.hh = np.where(stat, Hh, np.nan).astype(np.float32)

        # 3D-облако (X, H, Z) в метрах (единицы h * cam_height) для дороги и препятствий
        use = (road | obst) & okb[:, -1]
        f_px = (w / 2.0) / np.tan(np.radians(self.get_param("fov_h", 111.0)) / 2.0)
        sc = self.get_param("cam_height", 1.0)
        if use.any():
            bc, ac, kc = b[use, -1], A[use, -1] - self.xf, k[use]
            X = ac / (bc * kc)
            Z = f_px / (kc * bc)
            Hm = Hh[use]
            keep = (Z > 0) & (Z < 500)
            pts = np.column_stack((X, Hm, Z))[keep] * sc
            cl = cls[use][keep]
        else:
            pts, cl = np.zeros((0, 3)), np.zeros(0, np.int8)
        big = np.zeros(len(pts), bool)
        ob = cl == CLS_OBST
        if ob.any():
            cell = 0.5 * sc
            ij = np.floor(pts[ob][:, [0, 2]] / cell).astype(np.int64)
            _, inv, cnt = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
            big[np.flatnonzero(ob)] = cnt[inv.ravel()] >= self.get_param("obst_min_pts", 3)
        self.wpts, self.wcls, self.wbig = pts, cl, big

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
        self._select(~fr)
        self.cur = self.cur[~fr]

    def _select(self, keep):
        self.tid = self.tid[keep]
        self.hist = self.hist[keep]
        self.raw = self.raw[keep]
        self.age = self.age[keep]
        self.cls = self.cls[keep]
        self.kfit = self.kfit[keep]
        self.hh = self.hh[keep]
        self.mov_cnt = self.mov_cnt[keep]

    # ------------------------------------------------------------------ добавление точек

    def _add_points(self, xy, c, ids=None):
        """Добавляет новые точки (xy - исходные пиксели текущего кадра)."""
        m = len(xy)
        if m == 0:
            return
        W = self.W
        slot = self.fcount % W
        if ids is None:
            ids = np.arange(self.next_id, self.next_id + m, dtype=np.int64)
        self.next_id = max(self.next_id, int(np.max(ids)) + 1)
        hist = np.full((m, W, 2), np.nan, np.float32)
        raw = np.full((m, W, 2), np.nan, np.float32)
        hist[:, slot, :] = self._stabilize(xy, c)
        raw[:, slot, :] = xy
        self.cur = np.vstack([self.cur, np.asarray(xy, np.float32)])
        self.tid = np.concatenate([self.tid, np.asarray(ids, np.int64)])
        self.hist = np.concatenate([self.hist, hist])
        self.raw = np.concatenate([self.raw, raw])
        self.age = np.concatenate([self.age, np.zeros(m, np.int32)])
        self.cls = np.concatenate([self.cls, np.zeros(m, np.int8)])
        self.kfit = np.concatenate([self.kfit, np.full(m, np.nan, np.float32)])
        self.hh = np.concatenate([self.hh, np.full(m, np.nan, np.float32)])
        self.mov_cnt = np.concatenate([self.mov_cnt, np.zeros(m, np.int16)])

    def _replenish_features(self, gray, roi_coords):
        x1, y1, x2, y2 = roi_coords
        h, w = gray.shape
        max_total = self.get_param("max_corners", 400)
        min_dist = self.get_param("min_distance", 25)
        c = np.array([w / 2.0, h / 2.0])

        excl = self.get_frozen_mask()  # где нельзя сеять точки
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
            self.mover_acc = np.zeros(small.shape, np.float32)
            self._prev_small = None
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
        if self.mover_acc is None:
            return
        m = np.zeros(self.mover_acc.shape, np.uint8)
        mv = self.cls == CLS_MOVING
        for x, y in self.cur[mv]:
            cv2.circle(m, (int(x / 4), int(y / 4)), 5, 255, -1)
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

    def get_calibration(self):
        return {"foe_x": self.xf, "horizon_y": self.fy, "G": self.G, "g": self._last_g, "ok": self.calib_ok}

    def get_foe(self):
        """(x, y) центра расширения потока / горизонта в пикселях текущего кадра или None."""
        if self.img_wh is None or self.xf is None:
            return None
        c = np.array([self.img_wh[0] / 2.0, self.img_wh[1] / 2.0])
        foe = self._foe_raw(c)
        return float(foe[0]), float(foe[1])

    def get_class_counts(self):
        return {cl: int((self.cls == cl).sum()) for cl in (CLS_UNKNOWN, CLS_ROAD, CLS_OBST, CLS_FROZEN, CLS_MOVING)}
