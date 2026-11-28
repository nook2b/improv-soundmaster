"""Окно камеры на пульте: последний кадр + рамки людей, которых видит детектор «монтажа», и граница сцены
(PNG без Pillow). Цвет рамки — где человек: на сцене, за кулисами, в зале; жёлтая — чей проход оценивается."""

from __future__ import annotations

import struct
import zlib

import numpy as np

YELLOW, WHITE = (255, 220, 0), (235, 235, 235)
PLACE_COLORS = {"stage": (80, 220, 120), "wings": (140, 140, 140), "audience": (90, 150, 255)}
LINE, FRONT = (255, 140, 0), (0, 210, 230)


def png(rgb: np.ndarray) -> bytes:
    """RGB uint8 H×W×3 → PNG (zlib из стандартной библиотеки)."""
    h, w = rgb.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), np.ascontiguousarray(rgb).reshape(h, w * 3)], axis=1)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw.tobytes(), 3)) + chunk(b"IEND", b""))


def box(img: np.ndarray, b, color, t: int = 2) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(b[0] * w), int(b[1] * h), int(b[2] * w), int(b[3] * h)
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
    img[y1:y1 + t, x1:x2 + 1] = color
    img[max(0, y2 - t + 1):y2 + 1, x1:x2 + 1] = color
    img[y1:y2 + 1, x1:x1 + t] = color
    img[y1:y2 + 1, max(0, x2 - t + 1):x2 + 1] = color


def line(img: np.ndarray, a, b, color, t: int = 2) -> None:
    """Отрезок a → b (доли кадра) — точками; что за краем кадра, не рисуется."""
    h, w = img.shape[:2]
    n = int(max(abs(b[0] - a[0]) * w, abs(b[1] - a[1]) * h)) + 1
    for i in range(n + 1):
        x = int((a[0] + (b[0] - a[0]) * i / n) * w)
        y = int((a[1] + (b[1] - a[1]) * i / n) * h)
        if 0 <= x < w and 0 <= y < h:
            img[max(0, y - t // 2):y + t - t // 2, max(0, x - t // 2):x + t - t // 2] = color


def stage_lines(img: np.ndarray, bounds, view) -> None:
    """Граница сцены (она задана во всём кадре) — поверх приближенного кадра."""
    from ..media.stagecast import full_to_view

    if bounds.floor is not None:  # пол сцены: четырёхугольник, передний край — голубой
        pts = [full_to_view(x, y, view) for x, y in bounds.floor]
        for i in range(4):
            line(img, pts[i], pts[(i + 1) % 4], FRONT if i == 0 else LINE)
        return
    for xs in (bounds.left, bounds.right):
        line(img, full_to_view(xs[0], 0.0, view), full_to_view(xs[1], 1.0, view), LINE)
    if bounds.front is not None:
        line(img, full_to_view(0.0, bounds.front[0], view), full_to_view(1.0, bounds.front[1], view), FRONT)


def camera_view(listener) -> bytes | None:
    """Кадр для пульта: граница сцены, рамки людей по месту (жёлтая — тот, чей проход сейчас оценивается)."""
    if listener is None or listener.last_frame is None:
        return None
    img = np.array(listener.last_frame[1], np.uint8, copy=True)
    det = listener.scenecut
    cast = getattr(det, "cast", None)
    places = dict(cast.places) if cast is not None else {}
    if cast is not None:
        stage_lines(img, cast.bounds, det.view())
    log = getattr(det, "log", None)
    if log:
        passes = getattr(det, "passes", None)
        active = {p.c.track for p in passes.pending} if passes is not None else set()
        for tid, b in log[-1][1].items():
            box(img, b, YELLOW if tid in active else PLACE_COLORS.get(places.get(tid, ""), WHITE))
    return png(img)
