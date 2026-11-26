"""Окно камеры на пульте: последний кадр + рамки людей, которых видит детектор «монтажа» (PNG без Pillow)."""

from __future__ import annotations

import struct
import zlib

import numpy as np

YELLOW, WHITE = (255, 220, 0), (235, 235, 235)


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


def camera_view(listener) -> bytes | None:
    """Кадр для пульта: рамки людей (жёлтая — тот, чей проход сейчас оценивается)."""
    if listener is None or listener.last_frame is None:
        return None
    img = np.array(listener.last_frame[1], np.uint8, copy=True)
    det = listener.scenecut
    log = getattr(det, "log", None)
    if log:
        passes = getattr(det, "passes", None)
        active = {p.c.track for p in passes.pending} if passes is not None else set()
        for tid, b in log[-1][1].items():
            box(img, b, YELLOW if tid in active else WHITE)
    return png(img)
