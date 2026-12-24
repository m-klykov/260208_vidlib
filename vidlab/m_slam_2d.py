"""
Slam2dModel - плоская (2D) модель движения камеры по последовательности кадров, БЕЗ трёхмерной реконструкции.

Что делает каждый обработанный кадр:
  1. Трекинг точек (LK вперёд-назад). Возраст точки = число настоящих кадров видео, которые её удаётся отслеживать.
  2. Общее движение за кадр из смещений всех фоновых точек (робастный МНК, веса растут с возрастом точки):
         d = t + rho*J(p - c) + k*(p - F)
     t - сдвиг кадра (yaw/pitch), rho - крен (roll), k - разлёт точек от точки схода F (фронтальное движение).
     Никаких матриц поворота: только сдвиг + поворот плоскости + масштаб.
  3. Траектории: у каждой точки хранится очередь положений (номер кадра, x, y). Общее движение накапливается
     (поворот R и сдвиг S), поэтому прошлое положение пересчитывается в текущий кадр - траектория двигается на экране
     вместе со сценой при повороте.
  4. Точка схода F (она же линия горизонта): пересечение прямых траекторий фоновых точек после компенсации поворота.
     F всегда лежит в кадре; без наблюдений замораживается и слабо тянется к заданному horizon_y0.
  5. Класс точки - только по поведению на экране: NEW / BG (фон) / FROZEN (приклеена к экрану) / MOVER (движется
     сама, кластер) / NOISE (одинокая аномалия, удаляется).
Стоп-кадр (кадр совпадает с предыдущим): данные не трогаем, растёт счётчик; при следующем изменении картинки
траектория просто соединяет позиции до и после (скорости делятся на число прошедших кадров).
"""
import cv2
import numpy as np
from collections import deque

from .m_slam_base import SlamBaseModel

CLS_NEW, CLS_BG, CLS_FROZEN, CLS_MOVER, CLS_NOISE = 0, 1, 2, 3, 4
K_UNK, K_ROAD, K_OBST, K_LAND = 0, 1, 2, 3  # статус стабильной точки (поверх класса BG)
CLASS_NAMES = {CLS_NEW: "new", CLS_BG: "bg", CLS_FROZEN: "frozen", CLS_MOVER: "mover", CLS_NOISE: "noise"}


def simplify_polyline(P, eps):
    """Рамер-Дуглас-Пейкер: точки на одной прямой (в пределах eps) сводятся к одному отрезку."""
    n = len(P)
    if n < 3:
        return P
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        d = P[b] - P[a]
        L = float(np.hypot(d[0], d[1]))
        seg = P[a + 1:b] - P[a]
        if L < 1e-9:
            dist = np.hypot(seg[:, 0], seg[:, 1])
        else:
            dist = np.abs(seg[:, 0] * d[1] - seg[:, 1] * d[0]) / L
        i = int(np.argmax(dist))
        if dist[i] > eps:
            m = a + 1 + i
            keep[m] = True
            stack.append((a, m))
            stack.append((m, b))
    return P[keep]


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


class Slam2dModel(SlamBaseModel):
    def get_params_metadata(self):
        return {
            "roi_left": {"type": "float", "min": 0.0, "max": 0.5, "default": 0.0},
            "roi_right": {"type": "float", "min": 0.5, "max": 1.0, "default": 1.0},
            "roi_top": {"type": "float", "min": 0.0, "max": 0.5, "default": 0.0},
            "roi_bottom": {"type": "float", "min": 0.5, "max": 1.0, "default": 1.0},
            "max_corners": {"type": "int", "min": 50, "max": 1000, "default": 300},
            "min_distance": {"type": "int", "min": 5, "max": 100, "default": 25},
            "fov_h": {"type": "float", "min": 30.0, "max": 160.0, "default": 111.0},
            "horizon_y0": {"type": "float", "min": 0.1, "max": 0.9, "default": 0.5},
            "trail_len": {"type": "int", "min": 5, "max": 200, "default": 30},  # сколько положений помнить и рисовать
        }

    def _add_system_params(self):
        """Пороги - внутренние константы (в интерфейс не выносятся)."""
        self.internal_seed = 42
        self.lk_params = dict(winSize=(21, 21), maxLevel=3)
        self.FB_THR = 1.0  # допуск проверки LK вперёд-назад, px
        self.MIN_FIT_PTS = 12  # минимум фоновых точек для оценки общего движения
        self.MAX_FIT_S = 3.0  # px: робастный разброс остатков, выше - модель не доверяем (классы не обновляем)
        self.NEW_AGE = 10  # моложе - NEW
        self.MOV_THR = 1.2  # px/кадр: устойчивый остаток движущейся точки
        self.MOV_N = 5  # кадров подряд для признака «движется»
        self.CLUSTER_MIN = 3  # минимум точек в кластере движущихся
        self.CLUSTER_DIST = 0.06  # радиус кластера, доля ширины кадра
        self.FROZEN_N = 10  # кадров «не движется при движущейся сцене» для прилипшей точки
        self.FZ_D = 0.3  # px/кадр: СЫРОЕ смещение (до компенсации поворота) застывшей точки
        self.REF_MOVE = 1.0  # px/кадр: 85-й процентиль сырых смещений - «сцена движется», только тогда ищем застывших
        self.REF_PCT = 85  # по высокому процентилю: графика может занимать большую часть точек
        self.FZ_EXCL = 3  # кадров застывания, после которых точка уже не участвует в оценке поворота
        self.F_GAIN = 0.15  # сглаживание точки схода
        self.F_SPRING = 0.004  # тяга к horizon_y0 без наблюдений
        self.ROLL_LEAK = 0.97  # утечка отображаемого roll за кадр
        self.PITCH_LEAK = 0.95
        self.TRAIL_EPS = 1.0  # допуск упрощения траекторий, px
        self.NOISE_BAN = 40  # кадров запрета досева на месте удалённой аномалии
        self.SPEED_K = 2.0  # масштаб разлёта -> шаг пути на мини-карте
        # дорога / препятствия: r = реальный поток / поток плоскости земли, копится по истории точки
        self.FORGET = 0.985  # забывание накопленных sw, swr за кадр
        self.MIN_FLOW = 0.5  # px/кадр: поток плоскости меньше - r не измеряем
        self.MIN_DY = 0.03  # доля высоты кадра: ближе к горизонту r и расстояние не определяем
        self.W_CAP = 25.0  # потолок веса одного кадра (px^2)
        self.SW_MIN = 15.0  # минимум накопленного веса для статуса дорога/препятствие
        self.R_BANDS = 6  # полос по высоте кадра для опорной дороги r_ref(y)
        self.DR = 0.3  # превышение r над дорогой для препятствия (hrel ~ 0.25); дорога - ниже DR/2
        self.MIN_REF_PTS = 10  # минимум надёжных точек для опорной дороги
        self.CORRIDOR = 1.5  # полуширина коридора перед дроном (высоты камеры): по нему берётся опорная дорога
        # опорное r дороги зажато около 1: плоскость уже подогнана по дороге, опора лишь поправляет мелкий наклон и
        # не даёт препятствию, занявшему весь коридор, самому стать «дорогой»
        self.REF_LIM = (0.8, 1.15)

    # ------------------------------------------------------------------ состояние

    def reset(self):
        super().reset()
        self._init_state()

    def _init_state(self):
        Ts = max(int(self.get_param("trail_len", 30)), 24)
        self.Ts = Ts
        self.pos = np.zeros((0, 2), np.float32)
        self.age = np.zeros(0, np.int32)
        self.pid = np.zeros(0, np.int64)
        self.cls = np.zeros(0, np.int8)
        self.ev = np.zeros((0, 2), np.float32)  # сглаженный остаток движения
        self.movc = np.zeros(0, np.int16)
        self.frz = np.zeros(0, np.int16)
        self.slips = np.zeros(0, np.int8)
        self.sw = np.zeros(0, np.float32)  # накопленный вес измерений r
        self.swr = np.zeros(0, np.float32)  # накопленная сумма вес*r
        self.kind = np.zeros(0, np.int8)  # K_UNK / K_ROAD / K_OBST / K_LAND
        self.gx = np.zeros(0, np.float32)  # положение на карте сверху (высоты камеры), NaN - нет
        self.gz = np.zeros(0, np.float32)
        self.hr = np.zeros(0, np.float32)  # высота над дорогой в высотах камеры
        self.tr_f = np.full((0, Ts), -1, np.int32)
        self.tr_p = np.zeros((0, Ts, 2), np.float32)
        self.next_id = 0
        self.G = Ts * 8 + 400  # кольцо общего движения по номеру кадра
        self.g_f = np.full(self.G, -1, np.int64)
        self.g_R = np.zeros(self.G)
        self.g_S = np.zeros((self.G, 2))
        self.R = 0.0  # накопленный крен сцены, рад (без утечки - только для траекторий)
        self.S = np.zeros(2)  # накопленный сдвиг сцены, px
        self.proc_idx = None
        self.F = None  # точка схода в пикселях текущего кадра
        self.f_mode = "init"
        self.f_lines = 0
        self.fwd = 0.0
        self.stop_frames = 0
        self.stop_run = 0
        self.life = deque(maxlen=200)
        self.slip_recent = deque(maxlen=100)
        self.bans = []
        self.img_wh = None
        self.frozen_acc = None
        self.mover_acc = None
        self._frozen_cache = None
        self._mover_cache = None
        self.mov_clusters = []
        self.obst_clusters = []
        self.obst_acc = None
        self._obst_cache = None
        self.fit_ok = False
        self.fit_n = 0
        self.fit_s = 0.0
        self._prev_small = None

    # ------------------------------------------------------------------ основной цикл

    def _process_core(self, frame, idx):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if max(int(self.get_param("trail_len", 30)), 24) != self.Ts:
            self.reset()
        if self.prev_gray is not None and gray.shape != self.prev_gray.shape:
            self.reset()
        small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        if self.prev_gray is not None and self._prev_small is not None and self.proc_idx is not None:
            if np.array_equal(gray, self.prev_gray) or float(cv2.absdiff(small, self._prev_small).mean()) < 0.35:
                self.stop_frames += 1  # стоп-кадр: данные не трогаем
                self.stop_run += 1
                return
        self.stop_run = 0

        roi = (int(w * self.get_param("roi_left", 0.0)), int(h * self.get_param("roi_top", 0.0)),
               int(w * self.get_param("roi_right", 1.0)), int(h * self.get_param("roi_bottom", 1.0)))
        span = 1 if self.proc_idx is None else max(1, idx - self.proc_idx)

        p1, ok = None, None
        if self.prev_gray is not None and len(self.pos) > 0:
            p0 = self.pos.reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **self.lk_params)
            ok = np.zeros(len(self.pos), bool)
            if p1 is not None:
                pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **self.lk_params)
                if pb is not None:
                    fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
                    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < self.FB_THR * (1.0 + 0.3 * (span - 1)))
                p1 = p1.reshape(-1, 2)
        self._advance2d(p1, ok, w, h, roi, idx, span)
        self._replenish(gray, roi, idx)
        self.prev_gray = gray.copy()
        self._prev_small = small
        self.proc_idx = idx

    # ------------------------------------------------------------------ ядро (без изображений - можно тестировать на синтетике)

    def _advance2d(self, p1, ok, w, h, roi, idx, span):
        """Один шаг по готовым трекам: p1 - новые позиции текущих точек, ok - маска успеха, span - прошедших кадров."""
        c = np.array([w / 2.0, h / 2.0])
        self.img_wh = (w, h)
        if self.F is None:
            self.F = np.array([w / 2.0, h * self.get_param("horizon_y0", 0.5)])
        n = len(self.pos)
        x1, y1, x2, y2 = roi
        if n > 0 and p1 is not None and ok is not None:
            keep = ok & (p1[:, 0] >= x1) & (p1[:, 0] <= x2) & (p1[:, 1] >= y1) & (p1[:, 1] <= y2)
        else:
            keep = np.zeros(n, bool)
            p1 = np.zeros((n, 2))
        p0k = self.pos[keep].astype(np.float64)
        p1k = p1[keep].astype(np.float64)
        d = (p1k - p0k) / span  # смещение за кадр
        cl = self.cls[keep]
        ag = self.age[keep]
        # застывшие (графика, корпус) определяются по СЫРОМУ смещению, до любой компенсации: у них нет ни поворота,
        # ни разлёта. Эталон движения сцены - высокий процентиль, потому что графика может занимать большинство точек.
        dm = np.hypot(d[:, 0], d[:, 1])
        scene_moves = False
        if len(dm) >= self.MIN_FIT_PTS:
            scene_moves = float(np.percentile(dm, self.REF_PCT)) >= self.REF_MOVE
        stat_now = (dm < self.FZ_D) & scene_moves
        fz_prev = self.frz[keep] >= self.FZ_EXCL
        w0 = np.where(((cl == CLS_NEW) | (cl == CLS_BG)) & ~stat_now & ~fz_prev, 0.3 + np.log1p(ag), 0.0)

        t, rho, s, nused = np.zeros(2), 0.0, 0.0, 0
        fit = None
        sel = w0 > 0
        if sel.sum() >= self.MIN_FIT_PTS:
            fit = self._fit_global(p0k[sel], d[sel], w0[sel], c, w, h)
            t, rho, s, nused = fit["t"], fit["rho"], fit["s"], int(sel.sum())
        self.fit_n, self.fit_s = nused, s
        self.fit_ok = nused >= self.MIN_FIT_PTS and s < self.MAX_FIT_S
        pred = self._predict(p0k, fit, c) if fit is not None else np.zeros_like(d)
        e = d - pred

        self._select(keep)
        if fit is not None and self.fit_ok and fit["mode"] == "plane":
            self._accumulate_r(p0k, d, pred, fit, c, h, span, stat_now)
        self.pos = p1k.astype(np.float32)
        self.age = self.age + span

        # накопленное общее движение (для траекторий) и углы для отображения
        tt, rt = t * span, rho * span
        self.S = _rot(rt) @ self.S + tt
        self.R += rt
        F_prev = self.F.copy()
        self.F = _rot(rt) @ (self.F - c) + c + tt
        ppd = w / self.get_param("fov_h", 111.0)
        self.curr_yaw -= tt[0] / ppd
        self.curr_pitch = (self.curr_pitch + tt[1] / ppd) * self.PITCH_LEAK ** span
        self.curr_roll = (self.curr_roll - np.degrees(rt)) * self.ROLL_LEAK ** span
        if fit is not None and fit["mode"] == "plane" and self.fit_ok:
            self.fwd = 0.9 * self.fwd + 0.1 * fit["fwd"]
        else:
            self.fwd *= 0.97
        self.curr_velocity = self.fwd * 100.0
        self.curr_step_m = self.curr_velocity * 0.05
        step = max(self.fwd, 0.0) * self.SPEED_K * span
        yaw_rad = np.radians(self.curr_yaw)
        self.curr_x += step * np.sin(-yaw_rad)
        self.curr_y += step * np.cos(-yaw_rad)
        slot = idx % self.G
        self.g_f[slot], self.g_R[slot], self.g_S[slot] = idx, self.R, self.S

        # очередь положений
        if len(self.pos) > 0:
            self.tr_f[:, :-1] = self.tr_f[:, 1:]
            self.tr_p[:, :-1] = self.tr_p[:, 1:]
            self.tr_f[:, -1] = idx
            self.tr_p[:, -1] = self.pos

        self._classify(e, d, pred, s, idx, w, h, stat_now, scene_moves)
        self._update_F(fit, F_prev, rt, tt, c, w, h)
        self._update_kinds(w, h)
        self._update_masks(w, h)

    def _irls(self, A, b, w0, ridge):
        """Взвешенный МНК с весами Коши; A - (2n, m) (строки x,y по очереди). Возвращает решение и разброс остатков."""
        wv = np.repeat(w0, 2)
        u = np.zeros(A.shape[1])
        s = 1.0
        for _ in range(5):
            Aw = A * wv[:, None]
            try:
                u = np.linalg.solve(Aw.T @ A + ridge * np.eye(A.shape[1]), Aw.T @ b)
            except np.linalg.LinAlgError:
                return None, 99.0
            res = b - A @ u
            rm = np.hypot(res[0::2], res[1::2])
            s = max(1.4826 * float(np.median(rm)), 0.3)
            wv = np.repeat(w0 / (1.0 + (rm / (2.5 * s)) ** 2), 2)
        return u, s

    def _fit_global(self, p0, d, w0, c, w, h):
        """
        Общее движение за кадр. Сдвиг кадра и точка схода по одному равномерному разлёту неразличимы, поэтому разлёт
        моделируется течением плоскости земли (точки ниже горизонта): чем ниже в кадре точка, тем быстрее она движется.
            dx = tx - rho*ry + kappa*(y-yh)*(x-xf),   dy = ty + rho*rx + kappa*(y-yh)^2
        Линейно по (tx', ty', rho, kappa, kappa*yh, kappa*xf). Отсюда roll, сдвиг (yaw/pitch), точка схода (xf, yh) и
        разлёт kappa. Если структуры не хватает (мало точек, нет разброса по высоте, дрон стоит) - запасной вариант:
        равномерный разлёт от прежней точки схода (без наблюдения горизонта).
        """
        S = 300.0
        Fy = self.F[1]
        r = p0 - c
        X, Y = r[:, 0] / S, r[:, 1] / S
        below = p0[:, 1] > Fy
        out = {"mode": "sim", "t": np.zeros(2), "rho": 0.0, "s": 99.0, "k_above": 0.0}
        yr = float(np.ptp(p0[below, 1])) if below.sum() > 3 else 0.0
        if below.sum() >= 40 and yr >= 0.2 * h:
            nb = int(below.sum())
            Xb, Yb = X[below], Y[below]
            A = np.zeros((2 * nb, 6))
            A[0::2, 0] = 1.0
            A[1::2, 1] = 1.0
            A[0::2, 2] = -Yb
            A[1::2, 2] = Xb
            A[0::2, 3] = Xb * Yb
            A[1::2, 3] = Yb * Yb
            A[0::2, 4] = -Xb
            A[1::2, 4] = -2.0 * Yb
            A[0::2, 5] = -Yb
            u, s = self._irls(A, d[below].reshape(-1), w0[below], 1e-4 * float(w0[below].sum()))
            if u is not None:
                tx_, ty_, rho_s, kap, m1, m2 = u
                if kap >= 0.3:
                    yh_n, xf_n = m1 / kap, m2 / kap
                    yh, xf = c[1] + S * yh_n, c[0] + S * xf_n
                    if 0.05 * h <= yh <= 0.95 * h and abs(xf - c[0]) <= w:
                        out.update(mode="plane", t=np.array([tx_ - m1 * m2 / kap, ty_ - m1 * m1 / kap]), rho=rho_s / S,
                                   s=s, kappa=kap, yh=float(yh), xf=float(xf), S=S,
                                   fwd=float(kap * ((h - yh) / S) ** 2 / h))
        if out["mode"] == "sim":  # запасной вариант: равномерный разлёт от прежней точки схода
            n = len(p0)
            q = p0 - self.F
            A = np.zeros((2 * n, 4))
            A[0::2, 0] = 1.0
            A[1::2, 1] = 1.0
            A[0::2, 2] = -Y
            A[1::2, 2] = X
            A[0::2, 3] = q[:, 0] / S
            A[1::2, 3] = q[:, 1] / S
            u, s = self._irls(A, d.reshape(-1), w0, 1e-4 * float(w0.sum()))
            if u is not None:
                out.update(t=u[:2].copy(), rho=float(u[2] / S), s=s, k_sim=float(u[3] / S))
        # точки выше горизонта (деревья, дальние объекты): разлёт от точки схода, свой коэффициент
        Fx_, Fy_ = (out["xf"], out["yh"]) if out["mode"] == "plane" else (self.F[0], self.F[1])
        out["F_fit"] = np.array([Fx_, Fy_])
        rest = d - out["t"] - out["rho"] * np.column_stack((-r[:, 1], r[:, 0]))
        up = (p0[:, 1] < Fy_ - 5) & (np.hypot(p0[:, 0] - Fx_, p0[:, 1] - Fy_) > 0.1 * w)
        if up.sum() >= 8:
            q = p0[up] - out["F_fit"]
            out["k_above"] = float(np.median((rest[up] * q).sum(1) / np.maximum((q * q).sum(1), 1.0)))
        return out

    def _predict(self, p, fit, c):
        """Предсказанное смещение за кадр по общему движению (для остатков)."""
        r = p - c
        pred = fit["t"] + fit["rho"] * np.column_stack((-r[:, 1], r[:, 0]))
        Fx_, Fy_ = fit["F_fit"]
        if fit["mode"] == "plane":
            S = fit["S"]
            X, Y = r[:, 0] / S, r[:, 1] / S
            Xf, Yf = (Fx_ - c[0]) / S, (Fy_ - c[1]) / S
            below = p[:, 1] >= Fy_
            kb = fit["kappa"] * (Y - Yf)
            pred[below, 0] += (kb * (X - Xf))[below]
            pred[below, 1] += (kb * (Y - Yf))[below]
            ab = ~below
            pred[ab] += fit["k_above"] * (p[ab] - fit["F_fit"])
        else:
            pred += fit.get("k_sim", 0.0) * (p - self.F)
        return pred

    # ------------------------------------------------------------------ классы

    def _classify(self, e, d, pred, s, idx, w, h, stat_now, scene_moves):
        n = len(self.pos)
        self.mov_clusters = []
        if n == 0:
            return
        # застывание - только по сырому смещению (без подгонки), поэтому работает и когда подгонка не удалась
        if scene_moves:
            self.frz = np.where(stat_now, self.frz + 1, np.maximum(self.frz - 2, 0)).astype(np.int16)
        fzs = (self.frz >= self.FROZEN_N) | stat_now  # их остатки не анализируем: они не часть сцены
        if self.fit_ok:
            en = np.hypot(e[:, 0], e[:, 1])
            evn_prev = np.hypot(self.ev[:, 0], self.ev[:, 1])
            # срыв трекинга: резкий скачок остатка у ранее спокойной точки
            slip = (en > max(6.0, 5.0 * s)) & (evn_prev < 1.0) & (self.age >= 8) & ~fzs
            if slip.any():
                j = np.flatnonzero(slip)
                self.slips[j] += 1
                self.age[j] = 0
                self.ev[j] = 0
                self.movc[j] = 0
                self.frz[j] = 0
                self.sw[j] = 0
                self.swr[j] = 0
                self.kind[j] = K_UNK
                self.gx[j] = np.nan
                self.gz[j] = np.nan
                keep_f, keep_p = self.tr_f[j, -1].copy(), self.tr_p[j, -1].copy()
                self.tr_f[j] = -1
                self.tr_p[j] = 0
                self.tr_f[j, -1], self.tr_p[j, -1] = keep_f, keep_p
                self.slip_recent.extend([idx] * len(j))
            ok_pt = ~slip & ~fzs
            self.ev[ok_pt] = (0.7 * self.ev[ok_pt] + 0.3 * e[ok_pt]).astype(np.float32)
            self.ev[fzs] *= 0.5
            self.movc[fzs] = 0
            evn = np.hypot(self.ev[:, 0], self.ev[:, 1])
            cand = (evn > self.MOV_THR) & (self.age >= self.NEW_AGE) & ok_pt
            self.movc = np.where(cand, self.movc + 1, np.maximum(self.movc - 1, 0)).astype(np.int16)

        fz = self.frz >= self.FROZEN_N
        mvc = (self.movc >= self.MOV_N) & ~fz
        cls = np.where(self.age < self.NEW_AGE, CLS_NEW, CLS_BG).astype(np.int8)
        cls[fz] = CLS_FROZEN
        noise = np.zeros(n, bool)
        if mvc.any():
            ii = np.flatnonzero(mvc)
            P = self.pos[ii].astype(np.float64)
            dist = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
            near = (dist < self.CLUSTER_DIST * w).sum(1) - 1  # соседи, кроме себя
            in_cl = near >= self.CLUSTER_MIN - 1
            cls[ii[in_cl]] = CLS_MOVER
            noise[ii[~in_cl]] = True
            cls[ii[~in_cl]] = CLS_NOISE
            for comp in self._components(P[in_cl], self.CLUSTER_DIST * w):
                if len(comp) >= self.CLUSTER_MIN:
                    self.mov_clusters.append(comp)
        self.cls = cls
        too_slipped = self.slips >= 3
        drop = noise | too_slipped
        if drop.any():
            for x, y in self.pos[drop]:
                self.bans.append((float(x), float(y), idx + self.NOISE_BAN))
            self._select(~drop)

    @staticmethod
    def _components(P, rad):
        """Связные компоненты точек (расстояние < rad); список массивов координат."""
        n = len(P)
        if n == 0:
            return []
        seen = np.zeros(n, bool)
        out = []
        for i in range(n):
            if seen[i]:
                continue
            stack, comp = [i], []
            seen[i] = True
            while stack:
                a = stack.pop()
                comp.append(a)
                nb = np.flatnonzero((np.linalg.norm(P - P[a], axis=1) < rad) & ~seen)
                seen[nb] = True
                stack.extend(nb.tolist())
            out.append(P[comp])
        return out

    # ------------------------------------------------------------------ дорога / препятствия

    def _accumulate_r(self, p0k, d, pred, fit, c, h, span, stat_now):
        """
        r точки = масштаб её потока относительно потока плоскости земли g (после вычета сдвига кадра и roll).
        Дорога: r~1; точка на высоте Hp над дорогой: r = h/(h-Hp). Копится по всей истории (вес |g|^2).
        """
        n = len(p0k)
        f = self.FORGET ** span
        self.sw *= f
        self.swr *= f
        if n == 0:
            return
        r_ = p0k - c
        base = fit["t"] + fit["rho"] * np.column_stack((-r_[:, 1], r_[:, 0]))
        g = pred - base
        g2 = (g * g).sum(1)
        okp = (p0k[:, 1] > fit["F_fit"][1] + self.MIN_DY * h) & (g2 > self.MIN_FLOW ** 2) & \
              ((self.cls == CLS_NEW) | (self.cls == CLS_BG)) & ~stat_now & (self.frz < self.FZ_EXCL)
        if okp.any():
            rr = np.clip(((d[okp] - base[okp]) * g[okp]).sum(1) / g2[okp], 0.2, 6.0)
            wt = np.minimum(g2[okp], self.W_CAP) * span
            self.sw[okp] += wt
            self.swr[okp] += wt * rr

    def _update_kinds(self, w, h):
        """Статусы стабильных точек: дорога / препятствие / ориентир; положение (X, Z) на карте сверху."""
        n = len(self.pos)
        self.obst_clusters = []
        if n == 0 or self.F is None:
            return
        kind = self.kind
        Fx, Fy = float(self.F[0]), float(self.F[1])
        y = self.pos[:, 1]
        stable = (self.cls == CLS_BG)
        kind[~stable] = K_UNK
        land = stable & (y < Fy - 0.01 * h)
        kind[land] = K_LAND
        low = stable & (y >= Fy + self.MIN_DY * h)
        rel = low & (self.sw >= self.SW_MIN)
        kind[stable & ~land & ~rel] = K_UNK
        ii = np.flatnonzero(rel)
        if len(ii) >= self.MIN_REF_PTS:
            r_e = self.swr[ii] / np.maximum(self.sw[ii], 1e-6)
            yy = y[ii]
            edges = np.linspace(Fy + self.MIN_DY * h, h, self.R_BANDS + 1)
            # опорная дорога - коридор прямо перед дроном (|X| = |x-xf|/(y-yh)); обочины и валы в неё не входят.
            # Если в коридоре точек нет (дорога без текстуры), опора - вся ширина кадра.
            corr = np.abs(self.pos[ii, 0] - Fx) < self.CORRIDOR * np.maximum(yy - Fy, 1.0)
            cen, med = [], []
            for pick in (corr, np.ones(len(ii), bool)):
                for a, b in zip(edges[:-1], edges[1:]):
                    m = (yy >= a) & (yy < b + 1e-6) & pick
                    if m.sum() >= 4:
                        cen.append(0.5 * (a + b))
                        med.append(float(np.median(r_e[m])))
                if cen:
                    break
            if cen:
                rref = np.clip(np.interp(yy, cen, med), *self.REF_LIM)
                dd = r_e - rref
                prev = kind[ii]
                # выше дороги - препятствие; сильно медленнее дороги (едет вместе с нами, яма, шум) - неизвестно
                newk = np.where(dd > self.DR, K_OBST, np.where(dd < -self.DR, K_UNK, np.where(np.abs(dd) < 0.5 * self.DR, K_ROAD,
                                np.where((prev == K_OBST) | (prev == K_ROAD), prev, K_UNK)))).astype(np.int8)
                ob = np.flatnonzero(newk == K_OBST)
                if len(ob):  # препятствие - кластер >= CLUSTER_MIN точек, одиночные не считаем
                    P = self.pos[ii[ob]].astype(np.float64)
                    dist = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
                    near = (dist < self.CLUSTER_DIST * w).sum(1) - 1
                    single = near < self.CLUSTER_MIN - 1
                    newk[ob[single]] = K_UNK
                    for comp in self._components(P[~single], self.CLUSTER_DIST * w):
                        if len(comp) >= self.CLUSTER_MIN:
                            self.obst_clusters.append(comp)
                kind[ii] = newk
                # положение на карте сверху по сглаженному r (в высотах камеры): Z=f/(dy*r), X=(x-xf)/(dy*r)
                gi = ii[(newk == K_ROAD) | (newk == K_OBST)]
                if len(gi):
                    fpx = (w / 2.0) / np.tan(np.radians(self.get_param("fov_h", 111.0)) / 2.0)
                    rg = np.clip(self.swr[gi] / np.maximum(self.sw[gi], 1e-6), 0.3, 5.0)
                    dy = np.maximum(y[gi] - Fy, self.MIN_DY * h)
                    Zn = fpx / (dy * rg)
                    Xn = (self.pos[gi, 0] - Fx) / (dy * rg)
                    old_ok = np.isfinite(self.gz[gi])
                    a = 0.4
                    self.gz[gi] = np.where(old_ok, (1 - a) * self.gz[gi] + a * Zn, Zn)
                    self.gx[gi] = np.where(old_ok, (1 - a) * self.gx[gi] + a * Xn, Xn)
                    self.hr[gi] = 1.0 - 1.0 / rg
            else:
                kind[ii] = K_UNK
        else:
            kind[ii] = K_UNK
        bad = (kind != K_ROAD) & (kind != K_OBST)
        self.gx[bad] = np.nan
        self.gz[bad] = np.nan

    # ------------------------------------------------------------------ точка схода (горизонт)

    def _update_F(self, fit, F_prev, rt, tt, c, w, h):
        """
        Точка схода (линия горизонта): в кадре, где траектории сходятся после компенсации поворота. Измерение - из
        течения плоскости земли (xf, yh) в координатах предыдущего кадра, переносится в текущий и сглаживается.
        Без наблюдения - заморозка и слабая тяга к horizon_y0.
        """
        y0 = self.get_param("horizon_y0", 0.5)
        self.f_mode = "hold"
        self.f_lines = 0
        if fit is not None and fit["mode"] == "plane" and self.fit_ok:
            Fm = _rot(rt) @ (np.array([fit["xf"], fit["yh"]]) - c) + c + tt
            step = Fm - self.F
            lim = 0.08 * h  # за кадр не больше: одиночный выброс не дёргает горизонт
            step = np.clip(step, -lim, lim)
            self.F = self.F + self.F_GAIN * step
            self.f_mode = "plane"
            self.f_lines = self.fit_n
        else:
            self.F[1] += self.F_SPRING * (y0 * h - self.F[1])
        self.F[0] = float(np.clip(self.F[0], 0.1 * w, 0.9 * w))
        self.F[1] = float(np.clip(self.F[1], 0.1 * h, 0.9 * h))

    # ------------------------------------------------------------------ маски

    def _update_masks(self, w, h):
        gw, gh = max(1, w // 8), max(1, h // 8)
        if self.frozen_acc is None or self.frozen_acc.shape != (gh, gw):
            self.frozen_acc = np.zeros((gh, gw), np.float32)
            self.mover_acc = np.zeros((gh, gw), np.float32)
            self.obst_acc = np.zeros((gh, gw), np.float32)
        self.frozen_acc *= 0.98
        self.obst_acc *= 0.9
        self.mover_acc *= 0.9
        if len(self.pos) > 0:
            fz = self.cls == CLS_FROZEN
            if fz.any():
                gx = np.clip((self.pos[fz, 0] / 8).astype(int), 0, gw - 1)
                gy = np.clip((self.pos[fz, 1] / 8).astype(int), 0, gh - 1)
                np.add.at(self.frozen_acc, (gy, gx), 0.15)
                np.clip(self.frozen_acc, 0, 1, out=self.frozen_acc)
        for comp in self.mov_clusters:
            if len(comp) >= 3:
                hull = cv2.convexHull((comp / 8).astype(np.float32)).astype(np.int32)
                tmp = np.zeros_like(self.mover_acc)
                cv2.fillConvexPoly(tmp, hull, 1.0)
                self.mover_acc = np.maximum(self.mover_acc, tmp)
        for comp in self.obst_clusters:
            hull = cv2.convexHull((comp / 8).astype(np.float32)).astype(np.int32)
            tmp = np.zeros_like(self.obst_acc)
            cv2.fillConvexPoly(tmp, hull, 1.0)
            self.obst_acc = np.maximum(self.obst_acc, tmp)
        self._frozen_cache = None
        self._mover_cache = None
        self._obst_cache = None

    # ------------------------------------------------------------------ массивы точек

    def _pt_arrays(self):
        return ("pos", "age", "pid", "cls", "ev", "movc", "frz", "slips", "sw", "swr", "kind", "gx", "gz", "hr", "tr_f", "tr_p")

    def _select(self, keep):
        if len(keep) != len(self.pos):
            return
        if not keep.all():
            self.life.extend(int(a) for a in self.age[~keep] if a >= 3)
        for name in self._pt_arrays():
            setattr(self, name, getattr(self, name)[keep])

    def _add_points(self, xy, idx):
        """Новые точки (m,2) с первым положением в кадре idx."""
        m = len(xy)
        if m == 0:
            return
        xy = np.asarray(xy, np.float32).reshape(-1, 2)
        trf = np.full((m, self.Ts), -1, np.int32)
        trp = np.zeros((m, self.Ts, 2), np.float32)
        trf[:, -1] = idx
        trp[:, -1] = xy
        add = {"pos": xy, "age": np.zeros(m, np.int32), "pid": np.arange(self.next_id, self.next_id + m, dtype=np.int64),
               "cls": np.full(m, CLS_NEW, np.int8), "ev": np.zeros((m, 2), np.float32), "movc": np.zeros(m, np.int16),
               "frz": np.zeros(m, np.int16), "slips": np.zeros(m, np.int8), "sw": np.zeros(m, np.float32),
               "swr": np.zeros(m, np.float32), "kind": np.zeros(m, np.int8), "gx": np.full(m, np.nan, np.float32),
               "gz": np.full(m, np.nan, np.float32), "hr": np.zeros(m, np.float32), "tr_f": trf, "tr_p": trp}
        self.next_id += m
        for name in self._pt_arrays():
            setattr(self, name, np.concatenate((getattr(self, name), add[name])))

    def _replenish(self, gray, roi, idx):
        x1, y1, x2, y2 = roi
        maxc = int(self.get_param("max_corners", 300))
        md = int(self.get_param("min_distance", 25))
        live = self.cls != CLS_FROZEN  # застывшие не занимают бюджет: реальной сцене остаются все max_corners
        if int(live.sum()) >= maxc:
            return
        self.bans = [b for b in self.bans if b[2] > idx]
        mask = np.zeros(gray.shape, np.uint8)
        mask[y1:y2, x1:x2] = 255
        for x, y in self.pos:
            cv2.circle(mask, (int(x), int(y)), md, 0, -1)
        fzm = self.get_frozen_mask()
        if fzm is not None and fzm.shape == mask.shape:
            mask[fzm > 0] = 0
        for bx, by, _ in self.bans:
            cv2.circle(mask, (int(bx), int(by)), max(12, md // 2), 0, -1)
        third = max(1, (x2 - x1) // 3)
        bounds = [(x1, x1 + third), (x1 + third, x1 + 2 * third), (x1 + 2 * third, x2)]
        quota = maxc // 3
        new = []
        for za, zb in bounds:
            inzone = int(((self.pos[:, 0] >= za) & (self.pos[:, 0] < zb) & live).sum()) if len(self.pos) else 0
            need = quota - inzone
            if need <= 0:
                continue
            zm = np.zeros_like(mask)
            zm[:, za:zb] = mask[:, za:zb]
            feats = cv2.goodFeaturesToTrack(gray, maxCorners=need, qualityLevel=0.01, minDistance=md, mask=zm)
            if feats is not None:
                new.append(feats.reshape(-1, 2))
        if new:
            self._add_points(np.concatenate(new), idx)

    # ------------------------------------------------------------------ геттеры для фильтра

    def get_points(self):
        return [{'pt': self.pos[i], 'age': int(self.age[i]), 'cls': int(self.cls[i]), 'id': int(self.pid[i]),
                 'kind': int(self.kind[i])}
                for i in range(len(self.pos))]

    def get_foe(self):
        """Точка схода (она же горизонт) в пикселях текущего кадра или None."""
        return None if self.F is None else (float(self.F[0]), float(self.F[1]))

    def get_class_counts(self):
        return {name: int((self.cls == c).sum()) for c, name in CLASS_NAMES.items()}

    def get_kind_counts(self):
        return {"road": int((self.kind == K_ROAD).sum()), "obst": int((self.kind == K_OBST).sum()),
                "land": int((self.kind == K_LAND).sum())}

    def get_ground_points(self):
        """Точки дороги и препятствий для карты сверху: [(X, Z, hrel, kind, age)], единицы - высоты камеры."""
        sel = ((self.kind == K_ROAD) | (self.kind == K_OBST)) & np.isfinite(self.gz) & np.isfinite(self.gx)
        return [(float(self.gx[i]), float(self.gz[i]), float(self.hr[i]), int(self.kind[i]), int(self.age[i]))
                for i in np.flatnonzero(sel)]

    def get_nearest_obstacle(self):
        """Расстояние (высоты камеры) до ближайшей точки препятствия или None."""
        sel = (self.kind == K_OBST) & np.isfinite(self.gz)
        return float(self.gz[sel].min()) if sel.any() else None

    def get_obst_mask(self):
        if self.obst_acc is None or self.img_wh is None:
            return None
        if self._obst_cache is None:
            low = ((self.obst_acc > 0.3) * 255).astype(np.uint8)
            self._obst_cache = cv2.resize(low, self.img_wh, interpolation=cv2.INTER_NEAREST)
            if self.F is not None:  # выше горизонта препятствий не бывает (хвост маски от прежних кадров)
                self._obst_cache[:max(0, int(self.F[1]))] = 0
        return self._obst_cache

    def get_track_stats(self):
        n = len(self.pos)
        return {"n": n, "age_max": int(self.age.max()) if n else 0, "age_mean": float(self.age.mean()) if n else 0.0,
                "life_mean": float(np.mean(self.life)) if self.life else 0.0, "slips": len(self.slip_recent),
                "stop_run": self.stop_run, "stop_total": self.stop_frames}

    def get_calibration(self):
        return {"foe_x": None if self.F is None else float(self.F[0]), "horizon_y": None if self.F is None else float(self.F[1]),
                "mode": self.f_mode, "lines": self.f_lines, "fwd": self.fwd, "fit_ok": self.fit_ok}

    def get_trails(self, min_age=15, n_last=None):
        """
        Траектории в ТЕКУЩИХ экранных координатах: [(класс, массив (m,2))]. Прошлые положения пересчитываются с учётом
        накопленного общего движения (при повороте траектория двигается вместе со сценой) и упрощаются (RDP).
        """
        if self.img_wh is None or len(self.pos) == 0:
            return []
        n_last = int(n_last or self.get_param("trail_len", 30))
        n_last = max(2, min(n_last, self.Ts))
        ii = np.flatnonzero((self.age >= min_age) & (self.cls != CLS_NOISE) & (self.cls != CLS_FROZEN))
        if len(ii) == 0:
            return []
        c = np.array([self.img_wh[0] / 2.0, self.img_wh[1] / 2.0])
        f = self.tr_f[ii, -n_last:]
        P = self.tr_p[ii, -n_last:].astype(np.float64)
        slot = np.where(f >= 0, f % self.G, 0)
        valid = (f >= 0) & (self.g_f[slot] == f)
        Rj, Sj = self.g_R[slot], self.g_S[slot]
        a = self.R - Rj
        co, si = np.cos(a), np.sin(a)
        v = P - c - Sj
        X = np.stack((co * v[..., 0] - si * v[..., 1], si * v[..., 0] + co * v[..., 1]), axis=-1) + c + self.S
        out = []
        for r, i in enumerate(ii):
            pts = X[r][valid[r]]
            if len(pts) >= 2:
                out.append((int(self.cls[i]), simplify_polyline(pts, self.TRAIL_EPS)))
        return out

    def get_frozen_mask(self):
        if self.frozen_acc is None or self.img_wh is None:
            return None
        if self._frozen_cache is None:
            low = cv2.dilate(((self.frozen_acc > 0.5) * 255).astype(np.uint8), np.ones((3, 3), np.uint8))
            self._frozen_cache = cv2.resize(low, self.img_wh, interpolation=cv2.INTER_NEAREST)
        return self._frozen_cache

    def get_mover_mask(self):
        if self.mover_acc is None or self.img_wh is None:
            return None
        if self._mover_cache is None:
            low = ((self.mover_acc > 0.3) * 255).astype(np.uint8)
            self._mover_cache = cv2.resize(low, self.img_wh, interpolation=cv2.INTER_NEAREST)
        return self._mover_cache

    def get_mover_clusters(self):
        return self.mov_clusters
