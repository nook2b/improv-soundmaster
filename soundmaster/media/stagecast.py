"""Состав сцены: кто на сцене, кто за кулисами, когда сцена опустела (`docs/scene-cast-plan.md`, шаги 1–2).

Рамки людей приходят от того же YOLO и `FastTracker`, что у детектора прохода (`media/peoplecut.py`).
Здесь они переводятся в координаты всего кадра (граница сцены задана в них: приближение меняют на
ходу, а запись пишется целиком), и по ступням решается, где человек: на сцене, за кулисами или в зале.

Решения (`CastEvent`):
  - dip — сцена опустела (никого ≥ 1 с, сцена не тёмная): музыка приглушается, это обратимо;
  - back — вернулся кто-то из состава сцены (был разрыв трека, а не уход): музыка возвращается;
  - cut — новая сцена: после пустой сцены вошёл новый (self_cut); компания сменилась целиком без
    пустой сцены (full_swap); после затемнения (blackout, если включено);
  - enter / leave / blackout / light — только в журнал.

Узнавание по внешности (`media/reid.py`, если включено): описания приходят из своего потока (appearance) и
  - склеивают вернувшегося с тем, кого видели последние ~5 мин (вышел из кадра и вернулся — тот же человек);
  - разделяют, когда под одним треком внешность резко сменилась (FastTracker подменил человека);
  - откладывают решение о новичке до его описания (не дольше reid_wait с).
«Тот же» — только если он заметно ближе остальных недавних (выбор из немногих), и порог свой на каждом шоу:
двое на сцене одновременно — заведомо разные, один трек через несколько секунд — заведомо тот же; по этим парам
набирается, насколько похожи разные люди в этот вечер (одинаковая чёрная одежда — разные похожи сильнее).
Без описаний (нет torch, сеть не загрузилась) — по месту, как раньше: тот же — пока не прервался трек.
"""

from __future__ import annotations

import queue
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 — доли кадра
View = tuple[float, float, float]  # приближение, центр x, центр y (как CameraReader.zoom/center)
NO_VIEW: View = (1.0, 0.5, 0.5)
ANKLES = (11, 12)  # левая и правая щиколотка в точках позы (learn/signals.POSE_POINTS: 15 и 16 по COCO)


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return min(hi, max(lo, float(v)))


def view_origin(view: View) -> tuple[float, float, float]:
    """Где приближенный кадр лежит во всём кадре: (x0, y0, доля) — с тем же прижатием к краю, что crop_zoom."""
    zoom, cx, cy = view
    s = 1.0 / max(1.0, float(zoom))
    return _clamp(cx - s / 2, 0.0, 1.0 - s), _clamp(cy - s / 2, 0.0, 1.0 - s), s


def view_to_full(b: Box, view: View) -> Box:
    x0, y0, s = view_origin(view)
    return (x0 + b[0] * s, y0 + b[1] * s, x0 + b[2] * s, y0 + b[3] * s)


def full_to_view(x: float, y: float, view: View) -> tuple[float, float]:
    x0, y0, s = view_origin(view)
    return (x - x0) / s, (y - y0) / s


@dataclass
class StageBounds:
    """Граница сцены в долях всего кадра.

    Лучше всего — пол сцены (floor): 4 угла на кадре — передний левый, передний правый, задний правый, задний
    левый. По ним программа понимает перспективу: место ступней переводится в «ширину и глубину» сцены
    (проекция пола), и внутри четырёхугольника — сцена, сбоку — кулисы (полосы вдоль стен), ближе переднего
    края — зрители. Без пола — запасной вариант: боковые линии от верха до низа кадра (могут быть
    наклонными) и передний край по желанию."""

    left: tuple[float, float] = (0.0, 0.0)  # x левой линии кулис: вверху и внизу кадра
    right: tuple[float, float] = (1.0, 1.0)  # x правой линии
    front: tuple[float, float] | None = None  # y переднего края сцены: слева и справа; ступни ниже — зритель
    floor: tuple[tuple[float, float], ...] | None = None  # 4 угла пола сцены (см. выше)

    @classmethod
    def from_dict(cls, d: dict | None) -> "StageBounds":
        d = d or {}

        def pair(v, default):
            if v is None:
                return default
            a, b = (float(x) for x in v)
            return _clamp(a), _clamp(b)

        left, right = pair(d.get("left"), (0.0, 0.0)), pair(d.get("right"), (1.0, 1.0))
        front = pair(d.get("front"), None)
        if front is not None and min(front) >= 0.999:
            front = None  # край на самом низу кадра — то же, что «не задан»
        if min(right) - max(left) < 0.05:
            raise ValueError("граница сцены: правая линия должна быть правее левой")
        floor = None
        if d.get("floor"):
            pts = [(float(_clamp(x)), float(_clamp(y))) for x, y in d["floor"]]
            if len(pts) != 4:
                raise ValueError("пол сцены: нужно 4 угла — передний левый, передний правый, задний правый, задний левый")
            fl, fr, br, bl = pts
            if not (fr[0] > fl[0] and br[0] > bl[0] and (fl[1] + fr[1]) / 2 > (bl[1] + br[1]) / 2):
                raise ValueError("пол сцены: углы по порядку — передний левый, передний правый, задний правый, "
                                 "задний левый (передний край ниже заднего на кадре)")
            if abs(_area(pts)) < 0.005:
                raise ValueError("пол сцены: углы слишком близко друг к другу")
            floor = tuple(pts)
        return cls(left, right, front, floor)

    def to_dict(self) -> dict:
        d = {k: (list(v) if v is not None else None) for k, v in asdict(self).items()}
        d["floor"] = [list(p) for p in self.floor] if self.floor else None
        return d

    def floor_uv(self, x: float, y: float) -> tuple[float, float] | None:
        """Место на кадре → (поперёк сцены 0…1 слева направо, в глубину 0…1 от переднего края к заднему).
        Без пола или за линией горизонта — None."""
        if self.floor is None:
            return None
        h = _floor_h(self.floor)
        u, v, w = h @ np.array([x, y, 1.0])
        if w <= 1e-9:
            return None
        return float(u / w), float(v / w)

    def inside_mask(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Какие точки (доли всего кадра) внутри сцены — для яркости сцены."""
        if self.floor is not None:
            h = _floor_h(self.floor)
            u = h[0, 0] * X + h[0, 1] * Y + h[0, 2]
            v = h[1, 0] * X + h[1, 1] * Y + h[1, 2]
            w = h[2, 0] * X + h[2, 1] * Y + h[2, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                u, v = u / w, v / w
            return (w > 0) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        m = (X >= self.left[0] + (self.left[1] - self.left[0]) * Y) & (X <= self.right[0] + (self.right[1] - self.right[0]) * Y)
        if self.front is not None:
            m &= Y <= self.front[0] + (self.front[1] - self.front[0]) * X
        return m

    def x_left(self, y: float) -> float:
        return self.left[0] + (self.left[1] - self.left[0]) * y

    def x_right(self, y: float) -> float:
        return self.right[0] + (self.right[1] - self.right[0]) * y

    def y_front(self, x: float) -> float:
        return 1.0 if self.front is None else self.front[0] + (self.front[1] - self.front[0]) * x

    def inside(self, x: float, y: float) -> bool:
        return self.x_left(y) <= x <= self.x_right(y) and y <= self.y_front(x)


@dataclass
class StageCastConfig:
    join: float = 2.0  # столько на сцене — в составе сцены
    leave: float = 2.0  # столько за линией или не видно — ушёл из состава
    empty: float = 1.0  # никого на сцене столько — сцена опустела (приглушить)
    glue: float = 2.0  # новый трек в пределах стольких секунд рядом с местом пропавшего — тот же человек
    glue_dist: float = 0.12  # «рядом» — доля ширины кадра
    glue_floor: float = 0.15  # то же, если задан пол сцены: доля ширины сцены (одинаково у рампы и в глубине)
    adopt_after: float = 4.0  # новичок свой, если через столько секунд после выхода кто-то из прежних ещё на сцене
    pause: float = 10.0  # после любой смены сцены: не менять сцену и не приглушать, только набирать состав
    full_swap: str = "cut"  # cut — компания сменилась целиком без пустой сцены → новая сцена | off
    blackout: str = "off"  # off — затемнение только в журнал | cut — приглушить, после света — новая сцена
    dark_drop: float = 3.0  # затемнение — яркость сцены упала во столько раз
    dark_fall: float = 1.0  # ... не дольше чем за столько секунд (медленное приглушение света — не затемнение)
    dark_hold: float = 1.5  # ... и держится столько секунд
    dark_level: float = 12.0  # темнее этого (0–255) сцена тёмная всегда: пустой её не считать
    audience_top: float = 0.5  # запасное правило «зритель» (передний край не задан): рамка у нижнего края кадра, верх ниже
    # узнавание по внешности
    reid: bool = True  # описания внешности (если есть torch и веса); false — только по месту
    reid_every: float = 1.0  # описание каждого человека — раз в столько секунд
    reid_memory: float = 300.0  # с кем сравнивать вернувшегося: кого видели не дольше стольких секунд назад
    reid_margin: float = 0.05  # «тот же» — только если ближе второго кандидата хотя бы на столько
    reid_wait: float = 2.0  # решение о новичке ждёт его описание не дольше стольких секунд сверх join
    reid_same: float = 0.65  # порог «тот же», пока пар этого шоу мало (потом — свой, по парам)

    @classmethod
    def from_dict(cls, d: dict | None) -> "StageCastConfig":
        c = cls()
        for k, v in (d or {}).items():
            if isinstance(v, bool) and k in ("full_swap", "blackout"):
                v = "cut" if v else "off"  # YAML читает off/on без кавычек как false/true
            if hasattr(c, k):
                setattr(c, k, type(getattr(c, k))(v))
        if c.full_swap not in ("cut", "off") or c.blackout not in ("cut", "off"):
            raise ValueError("scene_cast: full_swap и blackout — cut или off")
        return c


@dataclass
class CastEvent:
    kind: str  # dip | back | cut | enter | leave | blackout | light
    t: float
    reason: str = ""
    on_stage: int = 0  # сколько на сцене сейчас
    cast: int = 0  # сколько в составе (стоят ≥ join с)
    detail: dict = field(default_factory=dict)


@dataclass
class Person:
    pid: int
    x: float  # ступни, доли всего кадра
    y: float
    place: str  # stage | wings | audience
    t_seen: float
    t_on: float | None = None  # с какого момента на сцене (разрывы короче leave не считаются)
    t_last_on: float = -1e9
    in_cast: bool = False
    emb: np.ndarray | None = None  # описание внешности (среднее по замерам, длина 1)
    n_emb: int = 0
    t_emb: float = -1e9


def feet(view_box: Box, pose: list[float] | None, view: View) -> tuple[float, float, bool]:
    """Ступни в долях всего кадра: щиколотки из позы, если видны, иначе середина низа рамки. Третье — видны ли."""
    pts = []
    if pose and len(pose) >= 2 * (max(ANKLES) + 1):
        for i in ANKLES:
            x, y = pose[2 * i], pose[2 * i + 1]
            if x >= 0 and y >= 0:
                pts.append((x, y))
    if pts:
        vx, vy, seen = sum(p[0] for p in pts) / len(pts), max(p[1] for p in pts), True
    else:
        vx, vy, seen = (view_box[0] + view_box[2]) / 2, view_box[3], False
    x0, y0, s = view_origin(view)
    return x0 + vx * s, y0 + vy * s, seen


def place_of(view_box: Box, pose: list[float] | None, view: View, bounds: StageBounds,
             cfg: StageCastConfig) -> tuple[str, float, float]:
    """Где человек: stage | wings | audience, и где его ступни (доли всего кадра)."""
    x, y, ankles = feet(view_box, pose, view)
    if bounds.floor is not None:  # проекция пола: ширина и глубина сцены
        uv = bounds.floor_uv(x, y)
        if uv is None:
            return "wings", x, y
        u, v = uv
        if v < -0.03:
            return "audience", x, y  # ближе переднего края
        if u < 0.0 or u > 1.0 or v > 1.05:
            return "wings", x, y  # сбоку от пола сцены (вдоль стен) или за задним краем
        return "stage", x, y
    if bounds.front is not None:
        if y > bounds.y_front(x) + 0.01:
            return "audience", x, y
    elif view_box[3] >= 0.97 and view_box[1] >= cfg.audience_top and not ankles:
        # край сцены не задан: рамка упирается в низ кадра (ступней не видно) и голова низко — зритель
        return "audience", x, y
    if x < bounds.x_left(y) or x > bounds.x_right(y):
        return "wings", x, y
    return "stage", x, y


class StageBrightness:
    """Средняя яркость кадра внутри границы сцены (зал, экран пульта и телефоны не мешают). Кадр — тот,
    что видит YOLO (приближенный); маска по сетке каждого 8-го пикселя пересчитывается при смене границы."""

    STEP = 8

    def __init__(self):
        self._key = None
        self._mask: np.ndarray | None = None

    def __call__(self, rgb: np.ndarray, bounds: StageBounds, view: View) -> float:
        small = rgb[:: self.STEP, :: self.STEP]
        h, w = small.shape[:2]
        key = (h, w, tuple(bounds.left), tuple(bounds.right), bounds.front, bounds.floor, tuple(view))
        if key != self._key:
            x0, y0, s = view_origin(view)
            ys = y0 + (np.arange(h) + 0.5) / h * s
            xs = x0 + (np.arange(w) + 0.5) / w * s
            X, Y = np.meshgrid(xs, ys)
            self._key, self._mask = key, bounds.inside_mask(X, Y)
        lum = small[..., 0] * 0.299 + small[..., 1] * 0.587 + small[..., 2] * 0.114
        m = self._mask
        return float(lum[m].mean()) if m is not None and m.any() else float(lum.mean())


class StageCast:
    """Ведёт состав сцены по рамкам людей и решает: опустела, вернулись, новая сцена."""

    def __init__(self, cfg: StageCastConfig | None = None, bounds: StageBounds | None = None,
                 scene_start: Callable[[], float] = lambda: 0.0):
        self.cfg = cfg or StageCastConfig()
        self.bounds = bounds or StageBounds()  # меняется с пульта (присваивание целиком — без блокировок)
        self.scene_start = scene_start
        self.people: dict[int, Person] = {}
        self.by_track: dict[int, int] = {}
        self._next = 1
        # для пульта (читается из другого потока: оба словаря подменяются целиком, а не меняются на месте)
        self.places: dict[int, str] = {}  # трек → место в последнем кадре (для окна камеры)
        self.snapshot: dict = {"on_stage": 0, "cast": 0, "emptied": False, "dark": False, "blackout": False}
        # состав этой сцены и новички, ещё не ставшие своими (тег-аут или смена компании)
        self.members: set[int] = set()
        self.pending: dict[int, float] = {}
        self.pause_until = -1e9
        self._adopt_at: float | None = None  # конец паузы: кто тогда в составе — состав новой сцены
        self.empty_since: float | None = None
        self.emptied = False  # сцена опустела (приглушено), ждём: вернулись свои или вошёл новый
        self._known_start: float | None = None
        self._own_cut_t: float | None = None
        # яркость сцены и затемнение
        self.light: deque[tuple[float, float]] = deque()
        self.dark = False  # сейчас темно: пустой сцену не считать
        self._dark_since: float | None = None
        self.blackout = False
        self.after_blackout = False  # затемнение (blackout: cut): кто выйдет после света — новая сцена
        self._ref_before = 0.0
        self._last_t = 0.0
        # узнавание: описания из потока re-ID; сходства пар этого шоу (разные / тот же) — свой порог
        self._emb_in: queue.SimpleQueue = queue.SimpleQueue()
        self.reid_on = False
        self.neg: deque[float] = deque(maxlen=400)
        self.pos: deque[float] = deque(maxlen=400)
        self._waiting: dict[int, float] = {}  # новички, ждущие описания: pid → с какого момента
        self._events: list[CastEvent] = []

    # ---- вход --------------------------------------------------------------------------
    def push(self, t: float, boxes: dict[int, Box], pose: dict[int, list[float]] | None = None,
             brightness: float | None = None, view: View = NO_VIEW) -> list[CastEvent]:
        c = self.cfg
        out: list[CastEvent] = []
        self._check_scene_start(t)
        self._last_t = t
        self._events = []
        if brightness is not None:
            out += self._light(t, brightness)
        # где каждый
        frame: dict[int, Person] = {}
        places: dict[int, str] = {}
        new_tracks = []
        for tid, b in boxes.items():
            where, x, y = place_of(b, (pose or {}).get(tid), view, self.bounds, c)
            places[tid] = where
            pid = self.by_track.get(tid)
            if pid is None or pid not in self.people:
                new_tracks.append((tid, where, x, y))
                continue
            frame[pid] = self._update(self.people[pid], t, where, x, y)
        for tid, where, x, y in new_tracks:
            pid = self._glue(t, x, y, set(frame))
            if pid is None:
                pid = self._next
                self._next += 1
                self.people[pid] = Person(pid, x, y, where, t)
            self.by_track[tid] = pid
            frame[pid] = self._update(self.people[pid], t, where, x, y)
        self.places = places
        self._apply_appearance(t, frame)  # описания из потока re-ID: подмена трека, вернувшийся
        frame = {pid: self.people[pid] for pid in {self.by_track.get(tid) for tid in boxes} if pid in self.people}
        on_now = [p for p in frame.values() if p.place == "stage"]
        if self.dark:
            # в темноте YOLO не видит людей: состав замирает (никто не «ушёл»), после света вернувшиеся
            # на те же места склеиваются с прежними (_glue)
            for p in self.people.values():
                if p.in_cast and p.pid not in frame:
                    p.t_seen = t
                    if p.place == "stage":
                        p.t_last_on = t

        # состав: кто простоял join с — в составе; кто leave с не на сцене — ушёл
        joined = []
        for p in self.people.values():
            if not p.in_cast and p.t_on is not None and p.t_last_on == t and t - p.t_on >= c.join:
                p.in_cast = True
                joined.append(p)
                out.append(self._ev("enter", t, detail={"person": p.pid, "x": round(p.x, 3)}))
            elif p.in_cast and t - p.t_last_on >= c.leave:
                p.in_cast, p.t_on = False, None
                self.pending.pop(p.pid, None)
                out.append(self._ev("leave", t, detail={"person": p.pid, "x": round(p.x, 3)}))
        for pid in [k for k, p in self.people.items() if not p.in_cast and t - p.t_seen > 60.0]:
            del self.people[pid]
        self.by_track = {k: v for k, v in self.by_track.items() if v in self.people}

        if self._adopt_at is not None and t >= self._adopt_at:
            self.members |= {p.pid for p in self.cast()}  # кто остался после паузы — в составе этой сцены
            self._adopt_at = None
        for p in joined:
            out += self._joined(t, p)
        for pid, since in list(self._waiting.items()):  # новички, ждавшие описания
            p = self.people.get(pid)
            if p is None or not p.in_cast or p.pid in self.members:
                self._waiting.pop(pid, None)
            elif p.n_emb or t - since >= self.cfg.reid_wait:
                self._waiting.pop(pid, None)
                out += self._joined(t, p)
        out = self._events + out
        out += self._swap(t)
        out += self._empty(t, on_now)
        self.snapshot = {"on_stage": len(on_now), "cast": len(self.cast()), "emptied": self.emptied,
                         "dark": self.dark, "blackout": self.blackout}
        return out

    def cast(self) -> list[Person]:
        return [p for p in self.people.values() if p.in_cast]

    def on_stage(self) -> int:
        """Сколько на сцене в последнем кадре."""
        return sum(1 for p in self.people.values() if p.place == "stage" and p.t_seen == self._last_t)

    def status(self) -> dict:
        """Для пульта (из потока пульта: снимок последнего кадра, а не живые словари потока YOLO)."""
        return dict(self.snapshot)

    # ---- люди --------------------------------------------------------------------------
    def _update(self, p: Person, t: float, where: str, x: float, y: float) -> Person:
        if where == "stage":
            if p.t_on is None or t - p.t_last_on > self.cfg.leave:
                p.t_on = t
            p.t_last_on = t
        p.x, p.y, p.place, p.t_seen = x, y, where, t
        return p

    def _glue(self, t: float, x: float, y: float, taken: set[int]) -> int | None:
        """Новый трек рядом с местом, где недавно пропал человек, — тот же человек (FastTracker забывает
        трек через 1 с и выдаёт новый номер; его max_age не трогаем — от него зависят признаки прохода)."""
        best, best_d = None, self.cfg.glue_dist
        here = self.bounds.floor_uv(x, y)
        for p in self.people.values():
            if p.pid in taken or p.t_seen >= t or t - p.t_seen > self.cfg.glue:
                continue
            there = self.bounds.floor_uv(p.x, p.y) if here is not None else None
            if here is not None and there is not None:
                # по полу сцены: «рядом» одинаково и у рампы, и в глубине (на кадре дальние люди мельче)
                d = float(np.hypot(here[0] - there[0], here[1] - there[1])) * self.cfg.glue_dist / self.cfg.glue_floor
            else:
                d = abs(p.x - x) + 0.5 * abs(p.y - y)
            if d <= best_d:
                best, best_d = p.pid, d
        return best

    # ---- узнавание по внешности ----------------------------------------------------------
    def appearance(self, t: float, embs: dict[int, np.ndarray]) -> None:
        """Описания внешности {трек: описание} из потока re-ID (потокобезопасно; применяются в push)."""
        self._emb_in.put((t, embs))

    def same_threshold(self) -> float:
        """Порог «тот же человек» для этого шоу: выше почти всех сходств заведомо разных (двое на сцене
        одновременно) и не ниже середины между разными и тем же. Пока пар мало — reid_same."""
        if len(self.neg) < 20 or len(self.pos) < 10:
            return self.cfg.reid_same
        neg, pos = np.array(self.neg), np.array(self.pos)
        return float(max(np.quantile(neg, 0.97), 0.5 * (np.quantile(neg, 0.9) + np.quantile(pos, 0.25))))

    def split_threshold(self) -> float:
        """Ниже этого новое описание трека — уже другой человек (FastTracker подменил): как типичные разные."""
        return float(np.quantile(np.array(self.neg), 0.5)) if len(self.neg) >= 20 else self.cfg.reid_same - 0.2

    def _apply_appearance(self, t: float, frame: dict[int, Person]) -> None:
        while True:
            try:
                te, embs = self._emb_in.get_nowait()
            except queue.Empty:
                return
            self.reid_on = True
            got = {}
            for tid, e in embs.items():
                pid = self.by_track.get(tid)
                if pid is None or pid not in self.people:
                    continue
                p = self.people[pid]
                if p.emb is not None and p.n_emb >= 3 and float(e @ p.emb) < self.split_threshold():
                    p = self._detach(tid, p, t)  # под этим треком теперь другой человек
                elif p.emb is not None and te - p.t_emb >= 5.0:
                    self.pos.append(float(e @ p.emb))  # тот же трек через несколько секунд — «тот же»
                p.emb = e if p.emb is None else _unit(0.7 * p.emb + 0.3 * e)
                p.n_emb += 1
                p.t_emb = te
                got[tid] = p
            pids = list({p.pid: p for p in got.values()}.values())
            for a in range(len(pids)):  # двое в одном кадре — заведомо разные
                for b in range(a + 1, len(pids)):
                    self.neg.append(float(pids[a].emb @ pids[b].emb))
            for p in pids:
                if p.n_emb == 1:
                    self._reidentify(t, p)

    def _detach(self, tid: int, p: Person, t: float) -> Person:
        q = Person(self._next, p.x, p.y, p.place, p.t_seen, t_on=t if p.place == "stage" else None,
                   t_last_on=p.t_last_on if p.place == "stage" else -1e9)
        self._next += 1
        self.people[q.pid] = q
        self.by_track[tid] = q.pid
        p.t_seen = min(p.t_seen, t - 0.01)  # прежний человек этого трека больше не виден
        self._events.append(self._ev("reid", t, "split", detail={"was": p.pid, "now": q.pid}))
        return q

    def _reidentify(self, t: float, p: Person) -> None:
        """Новый человек (первое описание): не вернулся ли кто-то из недавних? Выбор из немногих — с запасом."""
        cands = [q for q in self.people.values() if q.pid != p.pid and q.emb is not None
                 and q.t_seen < t - 0.3 and t - q.t_seen <= self.cfg.reid_memory]
        if not cands:
            return
        sims = sorted(((float(p.emb @ q.emb), q) for q in cands), key=lambda x: -x[0])
        best, q = sims[0]
        second = sims[1][0] if len(sims) > 1 else -1.0
        th = self.same_threshold()
        if best >= th and best - second >= self.cfg.reid_margin:
            self._merge(p, q)
            self._events.append(self._ev("reid", t, "returned", detail={"person": q.pid, "sim": round(best, 3),
                                                                        "threshold": round(th, 3)}))

    def _merge(self, new: Person, old: Person) -> None:
        """new — это old вернулся: треки, место, время на сцене — к old; new удаляется."""
        for tid, pid in list(self.by_track.items()):
            if pid == new.pid:
                self.by_track[tid] = old.pid
        if old.t_on is None or new.t_seen - old.t_last_on > self.cfg.leave:
            old.t_on = new.t_on
        old.t_last_on = max(old.t_last_on, new.t_last_on)
        old.x, old.y, old.place, old.t_seen = new.x, new.y, new.place, new.t_seen
        old.in_cast = old.in_cast or new.in_cast
        old.emb = _unit(0.7 * old.emb + 0.3 * new.emb) if new.emb is not None else old.emb
        old.n_emb += new.n_emb
        if new.pid in self.members:
            self.members.discard(new.pid)
            self.members.add(old.pid)
        self.pending.pop(new.pid, None)
        self._waiting.pop(new.pid, None)
        del self.people[new.pid]

    # ---- сцена -------------------------------------------------------------------------
    def _check_scene_start(self, t: float) -> None:
        """Сцену сменили не мы (проход, кнопка N): пауза, состав новой сцены набирается заново."""
        s = self.scene_start()
        if self._known_start is None:
            self._known_start = s
            return
        if s <= self._known_start + 1e-6:
            return
        self._known_start = s
        if self._own_cut_t is not None and abs(s - self._own_cut_t) < 3.0:
            return  # это наша же смена сцены дошла до контроллера
        self._start_scene(s, set())
        self._adopt_at = s + self.cfg.pause

    def _start_scene(self, t: float, members: set[int]) -> None:
        self.members = members
        self.pending.clear()
        self.emptied = False
        self.empty_since = None
        self.pause_until = t + self.cfg.pause

    def _cut(self, t: float, reason: str) -> CastEvent:
        self._start_scene(t, {p.pid for p in self.cast()})
        self._own_cut_t = t
        return self._ev("cut", t, reason)

    def _joined(self, t: float, p: Person) -> list[CastEvent]:
        if p.pid in self.members:
            return []
        if self.reid_on and p.n_emb == 0 and p.pid not in self._waiting and t >= self.pause_until and self.members:
            self._waiting[p.pid] = t  # сначала узнать (может, это свой вернулся), потом решать
            return []
        if t < self.pause_until or not self.members:
            self.members.add(p.pid)  # пауза после смены сцены или у сцены ещё нет состава (начало шоу)
            return []
        if self.emptied:
            return [self._cut(t, "blackout" if self.after_blackout else "self_cut")]
        self.pending[p.pid] = p.t_on if p.t_on is not None else t
        return []

    def _swap(self, t: float) -> list[CastEvent]:
        """Новички: свои, если кто-то из прежних остаётся на сцене (тег-аут); если из прежних в составе никого —
        компания сменилась целиком (флешбэк, когда новые вышли, пока прежние уходили)."""
        if not self.pending:
            return []
        members_in_cast = any(self.people[m].in_cast for m in self.members if m in self.people)
        if not members_in_cast:
            if self.cfg.full_swap == "cut" and t >= self.pause_until:
                return [self._cut(t, "full_swap")]
            self.members |= set(self.pending)
            self.pending.clear()
            return []
        member_here = any(t - self.people[m].t_last_on <= 0.5 for m in self.members if m in self.people)
        for pid, t_ent in list(self.pending.items()):
            if member_here and t - t_ent >= self.cfg.adopt_after:
                self.members.add(pid)
                del self.pending[pid]
        return []

    def _empty(self, t: float, on_now: list[Person]) -> list[CastEvent]:
        c = self.cfg
        if on_now:
            self.empty_since = None
            if self.emptied and any(p.pid in self.members for p in on_now) and not self.after_blackout:
                self.emptied = False
                return [self._ev("back", t, "member_returned")]
            return []
        if self.dark:
            self.empty_since = None  # темнота — не пустота
            return []
        if self.empty_since is None:
            self.empty_since = t
        if (not self.emptied and self.members and t >= self.pause_until and t - self.empty_since >= c.empty):
            self.emptied = True
            return [self._ev("dip", t, "empty")]
        return []

    # ---- свет --------------------------------------------------------------------------
    def _light(self, t: float, b: float) -> list[CastEvent]:
        c = self.cfg
        out: list[CastEvent] = []
        ref_pts = [v for tt, v in self.light if tt <= t - c.dark_fall]
        ref = float(np.median(ref_pts)) if ref_pts else None
        recent = [v for tt, v in self.light if tt > t - c.dark_fall]
        if not self.blackout:
            sharp = (ref is not None and ref > c.dark_level and b * c.dark_drop <= ref
                     and (self._dark_since is not None or max(recent, default=ref) >= ref / c.dark_drop * 1.5))
            if sharp:
                if self._dark_since is None:
                    self._dark_since, self._ref_before = t, ref
                if t - self._dark_since >= c.dark_hold:
                    self.blackout = True
                    out.append(self._ev("blackout", t, detail={"before": round(self._ref_before, 1),
                                                               "now": round(b, 1)}))
                    if c.blackout == "cut" and self.members and t >= self.pause_until:
                        self.emptied = True
                        self.after_blackout = True
                        out.append(self._ev("dip", t, "blackout"))
            else:
                self._dark_since = None
        elif b >= self._ref_before * 0.5:
            self.blackout, self._dark_since = False, None
            out.append(self._ev("light", t, detail={"now": round(b, 1)}))
            if self.after_blackout:
                # в темноте кто угодно мог уйти и выйти: все на сцене после света — новички
                self.people.clear()
                self.by_track.clear()
        self.dark = self.blackout or self._dark_since is not None or b < c.dark_level
        if not self.dark or not self.light:
            self.light.append((t, b))  # опорная яркость — по светлым кадрам
        while self.light and self.light[0][0] < t - 6.0:
            self.light.popleft()
        return out

    def _ev(self, kind: str, t: float, reason: str = "", detail: dict | None = None) -> CastEvent:
        if kind == "cut":
            self.after_blackout = False
        return CastEvent(kind, t, reason, self.on_stage(), len(self.cast()), detail or {})


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (float(np.linalg.norm(v)) + 1e-9)


def _area(pts) -> float:
    return 0.5 * sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                     for i in range(len(pts)))


_H_CACHE: dict = {}


def _floor_h(floor) -> np.ndarray:
    """Проекция кадр → пол сцены: углы (передний левый, передний правый, задний правый, задний левый) →
    (0,0), (1,0), (1,1), (0,1)."""
    h = _H_CACHE.get(floor)
    if h is None:
        dst = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        a, b = [], []
        for (x, y), (u, v) in zip(floor, dst):
            a.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
            a.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
        h = np.append(np.linalg.solve(np.array(a), np.array(b)), 1.0).reshape(3, 3)
        cx, cy = sum(p[0] for p in floor) / 4, sum(p[1] for p in floor) / 4
        if (h @ np.array([cx, cy, 1.0]))[2] < 0:
            h = -h  # знак проекции произвольный: «перед горизонтом» (w > 0) — там, где сам пол
        _H_CACHE[floor] = h
    return h
