"""Состав сцены (docs/scene-cast-plan.md, шаги 1–2): граница сцены, самомонтаж, тег-аут, смена компании целиком,
пауза после смены сцены, затемнение — на синтетических рамках, 5 кадров в секунду."""

import numpy as np
import pytest

from soundmaster.media.ffmpeg import crop_zoom
from soundmaster.media.stagecast import (
    StageBounds, StageBrightness, StageCast, StageCastConfig, full_to_view, place_of, view_to_full,
)

FPS = 5
BOUNDS = StageBounds((0.15, 0.15), (0.85, 0.85))  # кулисы — левее 0,15 и правее 0,85


def walk(t, t0, x0, t1, x1):
    if t <= t0:
        return x0
    if t >= t1:
        return x1
    return x0 + (x1 - x0) * (t - t0) / (t1 - t0)


def box(x, top=0.35, bottom=0.9):
    return (x - 0.05, top, x + 0.05, bottom)


def run(people, seconds, cast=None, light=None, scene_start=None):
    """people(t) → {трек: x ступней}; light(t) → яркость сцены. Возвращает события и сам StageCast."""
    cast = cast or StageCast(StageCastConfig(), BOUNDS, scene_start or (lambda: 0.0))
    evs = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        boxes = {k: box(x) for k, x in people(t).items()}
        evs += cast.push(t, boxes, brightness=light(t) if light else None)
    return evs, cast


def kinds(evs, keep=("dip", "back", "cut")):
    return [(e.kind, e.reason) for e in evs if e.kind in keep]


def at(evs, kind):
    return next(e.t for e in evs if e.kind == kind)


# ---- граница сцены ---------------------------------------------------------------------------
def test_slanted_wing_line():
    b = StageBounds((0.10, 0.25), (0.90, 0.75))  # перспектива: внизу кадра кулисы ближе к центру
    cfg = StageCastConfig()
    assert place_of((0.15, 0.1, 0.2, 0.3), None, (1, .5, .5), b, cfg)[0] == "stage"  # в глубине, x 0,175
    assert place_of((0.15, 0.6, 0.2, 0.9), None, (1, .5, .5), b, cfg)[0] == "wings"  # тот же x у рампы — кулисы


def test_front_edge_and_fallback_audience():
    cfg = StageCastConfig()
    front = StageBounds((0.1, 0.1), (0.9, 0.9), (0.8, 0.8))
    assert place_of((0.4, 0.3, 0.5, 0.75), None, (1, .5, .5), front, cfg)[0] == "stage"
    assert place_of((0.4, 0.6, 0.5, 0.95), None, (1, .5, .5), front, cfg)[0] == "audience"
    plain = StageBounds((0.1, 0.1), (0.9, 0.9))
    # край не задан: голова низко, рамка у низа кадра — зритель; сидящий на сцене (ступни видны) — нет
    assert place_of((0.4, 0.62, 0.5, 1.0), None, (1, .5, .5), plain, cfg)[0] == "audience"
    ankles = [-1.0] * 22 + [0.44, 0.96, 0.47, 0.96]
    assert place_of((0.4, 0.62, 0.5, 1.0), ankles, (1, .5, .5), plain, cfg)[0] == "stage"


def test_bounds_from_dict_validates():
    b = StageBounds.from_dict({"left": [0.1, 0.2], "right": [0.9, 0.8], "front": [1, 1]})
    assert b.front is None and b.left == (0.1, 0.2)
    assert StageBounds.from_dict(b.to_dict()) == b
    with pytest.raises(ValueError):
        StageBounds.from_dict({"left": [0.6, 0.6], "right": [0.5, 0.5]})


@pytest.mark.parametrize("view", [(1.0, 0.5, 0.5), (2.0, 0.5, 0.5), (2.0, 0.9, 0.1), (1.6, 0.3, 0.7)])
def test_view_to_full_matches_crop_zoom(view):
    full = np.zeros((360, 640, 3), np.uint8)
    full[..., 0] = (np.arange(640) * 255 // 639)[None, :]
    full[..., 1] = (np.arange(360) * 255 // 359)[:, None]
    crop = crop_zoom(full, 320, 180, *view)
    for vx, vy in [(0.1, 0.2), (0.5, 0.5), (0.9, 0.8)]:
        px = crop[int(vy * 180), int(vx * 320)]
        fx, fy, _, _ = view_to_full((vx, vy, vx, vy), view)
        assert px[0] / 255 == pytest.approx(fx, abs=0.01) and px[1] / 255 == pytest.approx(fy, abs=0.01)
        assert full_to_view(fx, fy, view) == pytest.approx((vx, vy), abs=1e-6)


def test_brightness_only_inside_stage():
    rgb = np.zeros((360, 640, 3), np.uint8)
    rgb[:, :96] = 255  # светло только в левой кулисе (лампа, экран)
    assert StageBrightness()(rgb, BOUNDS, (1, .5, .5)) < 5
    assert StageBrightness()(rgb, StageBounds(), (1, .5, .5)) > 30


# ---- виды монтажа --------------------------------------------------------------------------
def test_self_cut_empty_then_new_actor():
    def people(t):
        p = {1: walk(t, 10, 0.4, 11, 0.05), 2: walk(t, 10, 0.6, 11, 0.95)}  # ушли за кулисы и стоят там
        if t >= 14:
            p[3] = walk(t, 14, 0.05, 15, 0.4)
        return p
    evs, _ = run(people, 25)
    assert kinds(evs) == [("dip", "empty"), ("cut", "self_cut")]
    assert 11.2 <= at(evs, "dip") <= 12.2  # ~1 с после того, как ушёл последний
    assert 16.0 <= at(evs, "cut") <= 17.0  # новый простоял 2 с


def test_same_actor_returns_from_wings_is_not_a_new_scene():
    def people(t):
        return {1: walk(t, 10, 0.5, 11, 0.05) if t < 14 else walk(t, 14, 0.05, 15, 0.5)}
    evs, _ = run(people, 25)
    assert kinds(evs) == [("dip", "empty"), ("back", "member_returned")]


@pytest.mark.parametrize("gap,expected", [(0.6, []), (1.6, [("dip", "empty"), ("back", "member_returned")])])
def test_track_break_on_stage(gap, expected):
    """YOLO потеряла человека: новый номер трека рядом с тем же местом — тот же человек."""
    def people(t):
        if 8.0 <= t < 8.0 + gap:
            return {}
        return {1 if t < 8 else 5: 0.5}
    evs, _ = run(people, 20)
    assert kinds(evs) == expected


def test_tag_out_and_chained_tag_outs_keep_scene():
    def people(t):
        p = {1: 0.4 if t < 20 else walk(t, 20, 0.4, 21, 0.05)}  # А → потом его меняет Г
        p[2] = walk(t, 10, 0.6, 11, 0.95)  # Б уходит
        if t >= 10.5:
            p[3] = walk(t, 10.5, 0.95, 11.5, 0.6)  # В заменяет Б
        if t >= 20.5:
            p[4] = walk(t, 20.5, 0.05, 21.5, 0.4)  # Г заменяет А, В остаётся: А,Б → А,В → Г,В
        return p
    evs, cast = run(people, 35)
    assert kinds(evs) == []
    assert len(cast.members) == 4


def test_movement_inside_scene_is_nothing():
    evs, _ = run(lambda t: {1: 0.5 + 0.3 * np.sin(t), 2: 0.5 - 0.3 * np.sin(1.3 * t)}, 40)
    assert kinds(evs) == []


def test_full_swap_without_empty_stage():
    """«Как это было»: новые вышли, пока прежние ещё уходят, — сцена не пустела, компания другая."""
    def people(t):
        p = {1: walk(t, 11, 0.4, 13, 0.05), 2: walk(t, 11, 0.6, 13, 0.95)}
        if t >= 10:
            p[3], p[4] = walk(t, 10, 0.05, 11, 0.35), walk(t, 10, 0.95, 11, 0.65)
        return p
    evs, _ = run(people, 25)
    assert kinds(evs) == [("cut", "full_swap")]
    assert 13.5 <= at(evs, "cut") <= 15.5
    off, _ = run(people, 25, StageCast(StageCastConfig(full_swap="off"), BOUNDS))
    assert kinds(off) == []


def test_single_actor_replaced_is_full_swap():
    """Спорный случай из плана: единственного актёра заменили — компания сменилась целиком."""
    def people(t):
        p = {1: walk(t, 11, 0.5, 12, 0.05)}
        if t >= 10:
            p[2] = walk(t, 10, 0.95, 11, 0.6)
        return p
    evs, _ = run(people, 25)
    assert kinds(evs) == [("cut", "full_swap")]


def test_people_only_in_wings_and_audience():
    evs, cast = run(lambda t: {1: 0.05, 2: 0.95}, 20)
    assert kinds(evs) == [] and not cast.members and cast.on_stage() == 0


# ---- одна смена сцены на один монтаж --------------------------------------------------------
def test_pass_cut_then_stage_empties_no_second_cut():
    start = {"t": 0.0}

    def people(t):
        if t >= 10:
            start["t"] = 10.0  # монтажник пробежал — сцену сменил детектор прохода
        p = {1: walk(t, 10, 0.4, 11.5, 0.05), 2: walk(t, 10, 0.6, 11.5, 0.95)}
        if t >= 14:
            p[3] = walk(t, 14, 0.05, 15, 0.4)
        if t >= 35:
            p[3] = walk(t, 35, 0.4, 36, 0.05)  # потом новый сам уходит — это уже его сцена
        return p
    evs, cast = run(people, 45, scene_start=lambda: start["t"])
    assert kinds(evs) == [("dip", "empty")]
    assert at(evs, "dip") > 36


def test_after_external_cut_empty_stage_first_entry_is_that_scene():
    start = {"t": 0.0}

    def people(t):
        if t >= 10:
            start["t"] = 10.0
        p = {1: walk(t, 10, 0.5, 11, 0.05)}
        if t >= 25:
            p[2] = walk(t, 25, 0.95, 26, 0.6)  # сцена стояла пустой дольше паузы
        return p
    evs, _ = run(people, 35, scene_start=lambda: start["t"])
    assert kinds(evs) == []


def test_own_cut_is_not_taken_for_external_one():
    start = {"t": 0.0}
    cast = StageCast(StageCastConfig(), BOUNDS, lambda: start["t"])

    def people(t):
        p = {1: walk(t, 10, 0.5, 11, 0.05)}
        if t >= 14:
            p[2] = walk(t, 14, 0.95, 15, 0.6)
        if t >= 17.0:
            start["t"] = 17.0  # контроллер принял нашу смену сцены (чуть позже: переход между потоками)
        if t >= 30:
            p[2] = walk(t, 30, 0.6, 31, 0.95)
        return p
    evs, _ = run(people, 40, cast)
    assert kinds(evs) == [("dip", "empty"), ("cut", "self_cut"), ("dip", "empty")]


# ---- затемнение ----------------------------------------------------------------------------
def dark_scene(t):
    return {} if 10 <= t < 15 else {(1 if t < 10 else 7): 0.4, (2 if t < 10 else 8): 0.6}


def dark_light(t):
    return 8.0 if 10 <= t < 15 else 100.0


def test_blackout_off_dark_is_not_empty():
    evs, _ = run(dark_scene, 25, light=dark_light)
    assert kinds(evs) == []
    assert [e.kind for e in evs if e.kind in ("blackout", "light")] == ["blackout", "light"]
    assert 11.3 <= at(evs, "blackout") <= 12.0


def test_blackout_cut_new_scene_after_light():
    evs, _ = run(dark_scene, 25, StageCast(StageCastConfig(blackout="cut"), BOUNDS), light=dark_light)
    assert kinds(evs) == [("dip", "blackout"), ("cut", "blackout")]
    assert at(evs, "cut") >= 17


def test_slow_dimming_is_not_blackout_and_stays_lit_enough():
    evs, _ = run(lambda t: {1: 0.5}, 30, light=lambda t: walk(t, 5, 100, 20, 25))
    assert [e.kind for e in evs if e.kind == "blackout"] == []


def test_very_dark_stage_is_never_empty():
    """Контровой свет или полутьма: людей не видно, но и пустой сцену не считаем."""
    evs, _ = run(lambda t: {1: 0.5} if t < 13.6 else {}, 25, light=lambda t: walk(t, 8, 60, 14, 5))
    assert kinds(evs) == []


# ---- связка: детектор → слушатель → контроллер ------------------------------------------------
def test_detector_listener_controller_self_cut():
    """Рамки идут через PeopleCutDetector (как на шоу), решения состава — через Listener в контроллер."""
    from soundmaster.listener import Listener
    from soundmaster.media.peoplecut import PeopleCutConfig, PeopleCutDetector
    from tests.test_peoplecut import const_model

    class Ctl:
        def __init__(self):
            self.calls = []
            self.state = type("S", (), {"scene_id": 1, "t_scene_start": 0.0})()

        def __getattr__(self, name):
            return lambda *a, **k: self.calls.append(name)

    def people(rgb, t):
        p = {1: box(walk(t, 10, 0.4, 11, 0.05))}
        if t >= 14:
            p[3] = box(walk(t, 14, 0.95, 15, 0.6))
        return p

    class Journal:
        records = []

        def write(self, kind, **kw):
            self.records.append({"kind": kind, **kw})

    ctl, journal = Ctl(), Journal()
    det = PeopleCutDetector(const_model(0.1, 0.1), people, PeopleCutConfig(),
                            cast=StageCast(StageCastConfig(), BOUNDS))
    lis = Listener(ctl, journal, None, None, scenecut=det, synchronous=True)
    rgb = np.full((36, 64, 3), 120, np.uint8)
    for i in range(25 * FPS):
        lis.feed_frame(i / FPS, rgb)
    assert ctl.calls == ["scene_cast_dip", "scene_cast_cut"]
    assert [r["kind"] for r in journal.records if r["kind"] == "scene_cast" and r.get("reason")] == ["scene_cast"] * 2
    assert lis.last_cast["kind"] == "cut" and lis.last_cast["reason"] == "self_cut"


def test_camera_view_draws_stage_lines_and_place_colors():
    import struct
    import zlib

    from soundmaster.panel.camview import LINE, PLACE_COLORS, camera_view

    cast = StageCast(StageCastConfig(), BOUNDS)
    cast.push(0.0, {1: box(0.5), 2: box(0.05)})

    class Det:
        log = [(0.0, {1: box(0.5), 2: box(0.05)})]
        passes = type("P", (), {"pending": []})()
        view = staticmethod(lambda: (1.0, 0.5, 0.5))

    Det.cast = cast

    class Lis:
        last_frame = (0.0, np.zeros((90, 160, 3), np.uint8))
        scenecut = Det()

    data = camera_view(Lis())
    idat = data[data.index(b"IDAT") + 4:data.index(b"IEND") - 8]
    w, h = struct.unpack(">II", data[16:24])
    img = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, w * 3 + 1)[:, 1:].reshape(h, w, 3)
    assert tuple(img[45, int(0.15 * 160)]) == LINE  # линия кулис
    assert tuple(img[int(0.35 * 90), int(0.5 * 160)]) == PLACE_COLORS["stage"]  # верх рамки актёра
    assert tuple(img[int(0.35 * 90), int(0.05 * 160)]) == PLACE_COLORS["wings"]


# ---- узнавание по внешности (описания — как из потока re-ID) ---------------------------------
def unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


LOOK = {k: unit(np.random.default_rng(ord(k)).normal(size=16)) for k in "ABCD"}


def run_reid(people, looks, seconds, cast=None):
    """people(t) → {трек: x}; looks(t) → {трек: буква человека}: описание раз в секунду, как поток re-ID."""
    cast = cast or StageCast(StageCastConfig(), BOUNDS)
    evs, rng = [], np.random.default_rng(0)
    for i in range(int(seconds * FPS)):
        t = i / FPS
        p = people(t)
        if i % FPS == 0 and looks is not None:
            cast.appearance(t, {k: unit(LOOK[w] + 0.15 * rng.normal(size=16)) for k, w in looks(t).items() if k in p})
        evs += cast.push(t, {k: box(x) for k, x in p.items()})
    return evs, cast


def gone_and_back(t):
    """А один на сцене, в 10 с уходит из кадра совсем (дольше склейки), в 20 с возвращается новым треком."""
    if t < 10:
        return {1: 0.5}
    if t < 20:
        return {}
    return {5: 0.5}


def test_member_left_frame_and_returned_is_recognized():
    looks = lambda t: {1: "A", 5: "A"}  # noqa: E731
    evs, cast = run_reid(gone_and_back, looks, 30)
    assert kinds(evs) == [("dip", "empty"), ("back", "member_returned")]  # без узнавания — новая сцена
    assert [e.reason for e in evs if e.kind == "reid"] == ["returned"]
    plain, _ = run(gone_and_back, 30)
    assert kinds(plain) == [("dip", "empty"), ("cut", "self_cut")]


def test_newcomer_with_other_look_is_new_scene():
    evs, _ = run_reid(gone_and_back, lambda t: {1: "A", 5: "B"}, 30)
    assert kinds(evs) == [("dip", "empty"), ("cut", "self_cut")]


def test_tracker_swap_splits_person():
    """FastTracker подменил человека под треком 1 (А ушёл, на его месте Б) — описание резко другое."""
    looks = lambda t: {1: "A" if t < 12 else "B", 2: "C"}  # noqa: E731
    evs, cast = run_reid(lambda t: {1: 0.4, 2: 0.6}, looks, 20)
    assert [e.reason for e in evs if e.kind == "reid"] == ["split"]


def test_threshold_follows_this_show():
    """В одинаковой одежде разные люди похожи сильнее — порог «тот же» поднимается сам."""
    cast = StageCast(StageCastConfig(), BOUNDS)
    assert cast.same_threshold() == cast.cfg.reid_same
    cast.neg.extend([0.70, 0.72, 0.74, 0.68] * 6)
    cast.pos.extend([0.85, 0.9, 0.88] * 4)
    assert 0.74 <= cast.same_threshold() < 0.85


def test_detector_sends_crops_to_reid_and_cast_gets_looks():
    """Детектор раз в секунду отдаёт вырезки людей (из полного кадра) потоку узнавания, описания — в состав."""
    import time

    from soundmaster.media.peoplecut import PeopleCutConfig, PeopleCutDetector
    from soundmaster.media.reid import AppearanceWorker
    from tests.test_peoplecut import const_model

    cast = StageCast(StageCastConfig(), BOUNDS)
    det = PeopleCutDetector(const_model(0.1, 0.1), lambda rgb, t: {1: box(0.4), 2: box(0.6)}, PeopleCutConfig(), cast=cast)
    sizes = []

    def net(crops):
        sizes.extend(c.shape for c in crops)
        return np.stack([unit(np.ones(4) + i) for i in range(len(crops))])
    det.reid = AppearanceWorker(lambda: net, cast.appearance)
    full = np.full((720, 1280, 3), 100, np.uint8)
    for i in range(3 * FPS):
        det.push(i / FPS, full[::2, ::2], full)
        time.sleep(0.01)
    det.reid.stop()
    det.push(3.0, full[::2, ::2], full)  # описания применяются на следующем кадре
    assert cast.reid_on and all(p.emb is not None for p in cast.people.values())
    assert sizes and sizes[0][0] == int(round(0.9 * 720)) - int(round(0.35 * 720))  # вырезка из полного кадра 720


# ---- пол сцены: перспектива ------------------------------------------------------------------
ROOM = StageBounds.from_dict({"floor": [[0.15, 0.92], [0.85, 0.92], [0.72, 0.62], [0.28, 0.62]]})  # как зал 26.11


def test_floor_projection_corners_and_depth():
    assert ROOM.floor_uv(0.15, 0.92) == pytest.approx((0, 0), abs=1e-6)
    assert ROOM.floor_uv(0.72, 0.62) == pytest.approx((1, 1), abs=1e-6)
    u, v = ROOM.floor_uv(0.5, 0.75)
    assert 0.4 < u < 0.6 and 0 < v < 1


def test_floor_places_wings_along_walls_and_audience_in_front():
    cfg = StageCastConfig()

    def at(x, y):
        return place_of((x - 0.03, y - 0.3, x + 0.03, y), None, (1, .5, .5), ROOM, cfg)[0]
    assert at(0.5, 0.64) == "stage"  # в глубине, у задника
    assert at(0.3, 0.88) == "stage"  # у рампы слева
    assert at(0.2, 0.72) == "wings"  # вдоль левой стены в глубине: на кадре x тот же, что у сцены у рампы
    assert at(0.8, 0.70) == "wings"  # вдоль правой стены
    assert at(0.5, 0.97) == "audience"  # ближе переднего края


def test_floor_validation():
    with pytest.raises(ValueError, match="углы по порядку"):
        StageBounds.from_dict({"floor": [[0.85, 0.92], [0.15, 0.92], [0.72, 0.62], [0.28, 0.62]]})
    with pytest.raises(ValueError, match="4 угла"):
        StageBounds.from_dict({"floor": [[0.1, 0.9], [0.9, 0.9], [0.5, 0.6]]})
    assert StageBounds.from_dict(ROOM.to_dict()) == ROOM and StageBounds.from_dict({"floor": None}).floor is None


def test_floor_glue_is_by_stage_distance():
    """В глубине сцены люди на кадре ближе друг к другу: склейка разрыва — по полу, а не по пикселям."""
    cast = StageCast(StageCastConfig(), ROOM)
    far = {1: (0.47, 0.40, 0.49, 0.64)}  # человек у задника
    for i in range(10):
        cast.push(i / FPS, far)
    cast.push(2.6, {})  # пропал
    # новый трек у задника в 0,08 ширины кадра — по полу это ~25% ширины сцены: другой человек
    cast.push(2.8, {7: (0.55, 0.40, 0.57, 0.64)})
    assert cast.by_track[7] != cast.by_track[1]


def test_camera_view_draws_floor_quad():
    import struct
    import zlib

    from soundmaster.panel.camview import FRONT, LINE, camera_view

    class Det:
        log = [(0.0, {})]
        passes = type("P", (), {"pending": []})()
        view = staticmethod(lambda: (1.0, 0.5, 0.5))
        cast = StageCast(StageCastConfig(), ROOM)

    class Lis:
        last_frame = (0.0, np.zeros((90, 160, 3), np.uint8))
        scenecut = Det()

    data = camera_view(Lis())
    idat = data[data.index(b"IDAT") + 4:data.index(b"IEND") - 8]
    w, h = struct.unpack(">II", data[16:24])
    img = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, w * 3 + 1)[:, 1:].reshape(h, w, 3)
    assert tuple(img[int(0.92 * 90), int(0.5 * 160)]) == FRONT  # передний край пола
    assert tuple(img[int(0.62 * 90), int(0.5 * 160)]) == LINE  # задний край
