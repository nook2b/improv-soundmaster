"""Чтение звука и кадров через ffmpeg: из файла (прогон записей) и с камеры (macOS / Windows / Linux).

ffmpeg на Mac: `brew install ffmpeg`. Кадры приходят как RGB-массивы маленького размера:
для детектора движения и для отправки модели этого достаточно.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np


class FFmpegError(RuntimeError):
    pass


def ffmpeg_bin(name: str = "ffmpeg") -> str:
    path = shutil.which(name)
    if not path:
        raise FFmpegError(f"{name} не найден. На Mac: brew install ffmpeg")
    return path


@dataclass
class MediaInfo:
    duration: float
    has_audio: bool
    has_video: bool
    width: int = 0
    height: int = 0


def probe(path: str | Path) -> MediaInfo:
    out = subprocess.run(
        [ffmpeg_bin("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise FFmpegError(f"ffprobe не смог прочитать {path}: {out.stderr.strip()[:300]}")
    data = json.loads(out.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and s.get("disposition", {}).get("attached_pic", 0) == 0), None)
    width = int(video.get("width", 0)) if video else 0
    height = int(video.get("height", 0)) if video else 0
    if video and abs(video_rotation(video)) % 180 == 90:
        # Телефон снимал вертикально: ffmpeg поворачивает кадры сам, размер — после поворота.
        width, height = height, width
    return MediaInfo(
        duration=float(data.get("format", {}).get("duration") or 0.0),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        has_video=video is not None,
        width=width,
        height=height,
    )


def video_rotation(stream: dict) -> int:
    """Поворот видеопотока в градусах: side_data «Display Matrix» (новые ffprobe) или тег rotate."""
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"])))
            except (TypeError, ValueError):
                pass
    try:
        return int(round(float((stream.get("tags") or {}).get("rotate", 0))))
    except (TypeError, ValueError):
        return 0


def scaled_size(width: int, height: int, target_width: int) -> tuple[int, int]:
    """Размер после масштабирования до target_width с чётной высотой."""
    h = int(round(height * target_width / width / 2)) * 2
    return target_width, max(2, h)


def read_audio_blocks(path: str | Path, sample_rate: int = 16000, block: int = 1600) -> Iterator[np.ndarray]:
    """Моно float32 из любого файла (видео или аудио), блоками по `block` отсчётов."""
    proc = subprocess.Popen(
        [ffmpeg_bin(), "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sample_rate),
         "-f", "f32le", "-"],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    nbytes = block * 4
    try:
        while True:
            raw = proc.stdout.read(nbytes)
            if not raw:
                break
            yield np.frombuffer(raw[: len(raw) // 4 * 4], np.float32)
    finally:
        proc.kill()
        proc.wait()


def _frame_args(fps: float, width: int, height: int) -> list[str]:
    return ["-vf", f"fps={fps},scale={width}:{height}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]


ZOOM_RES = 2  # кадр читается вдвое крупнее: приближение вырезает часть без потери чёткости


def crop_zoom(rgb: np.ndarray, out_w: int, out_h: int, zoom: float = 1.0,
              cx: float = 0.5, cy: float = 0.5) -> np.ndarray:
    """Цифровое приближение (в режиме веб-камеры угол обзора камеры не настраивается): вырезать часть кадра
    в zoom раз меньше с центром (cx, cy) в долях кадра и привести к out_w×out_h. Пропорции сохраняются."""
    h, w = rgb.shape[:2]
    zoom = max(1.0, float(zoom))
    cw, ch = max(1, int(w / zoom)), max(1, int(h / zoom))
    x0 = min(max(int(cx * w - cw / 2), 0), w - cw)
    y0 = min(max(int(cy * h - ch / 2), 0), h - ch)
    ys = y0 + (np.arange(out_h) * ch) // out_h
    xs = x0 + (np.arange(out_w) * cw) // out_w
    return rgb[ys][:, xs]


def read_video_frames(path: str | Path, fps: float = 5.0, width: int = 320) -> Iterator[tuple[float, np.ndarray]]:
    """(время кадра в секундах, RGB uint8 H×W×3) из файла с заданной частотой."""
    info = probe(path)
    if not info.has_video:
        return
    w, h = scaled_size(info.width, info.height, width)
    # На Mac — аппаратный декодер (4K HEVC с камеры/телефона), на других системах — программный.
    hw = ["-hwaccel", "videotoolbox"] if sys.platform == "darwin" else []
    proc = subprocess.Popen([ffmpeg_bin(), "-v", "error", *hw, "-i", str(path), "-an",
                             *_frame_args(fps, w, h)], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    size = w * h * 3
    i = 0
    try:
        while True:
            raw = proc.stdout.read(size)
            if len(raw) < size:
                break
            yield i / fps, np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            i += 1
    finally:
        proc.kill()
        proc.wait()


def camera_name(camera: str) -> str:
    """Имя камеры без хвоста « [uid:…]»: новые ffmpeg на Mac показывают его в списке, но по такому имени
    камеру не открывают."""
    return re.sub(r"\s*\[uid:[^\]]*\]\s*$", "", camera.strip())


def camera_input_args(camera: str, capture_size: str, capture_fps: int) -> list[str]:
    """Аргументы ffmpeg для живой камеры: macOS — avfoundation, Windows — DirectShow, Linux — v4l2."""
    if sys.platform == "darwin":
        return ["-f", "avfoundation", "-framerate", str(capture_fps), "-video_size", capture_size,
                "-i", f"{camera_name(camera)}:none"]
    if sys.platform == "win32":
        return ["-f", "dshow", "-framerate", str(capture_fps), "-video_size", capture_size,
                "-i", f"video={camera}"]
    dev = camera if camera.startswith("/dev/") else f"/dev/video{camera if camera.isdigit() else 0}"
    return ["-f", "v4l2", "-framerate", str(capture_fps), "-video_size", capture_size, "-i", dev]


def list_cameras() -> str:
    """Список камер (имена для config: video.camera)."""
    if sys.platform == "darwin":
        cmd = [ffmpeg_bin(), "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
    elif sys.platform == "win32":
        cmd = [ffmpeg_bin(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"]
    else:
        return "Linux: камеры — /dev/video0, /dev/video1 … (укажите путь или номер в video.camera)"
    return subprocess.run(cmd, capture_output=True, text=True).stderr


_MODE_RE = re.compile(r"\s(\d+)x(\d+)@\[([\d.]+)\s+([\d.]+)\]fps")


def pick_camera_mode(lines: list[str], size: str, fps: int) -> tuple[str, Any] | None:
    """Если камера отказала в размере/частоте кадров (macOS avfoundation печатает «Supported modes»),
    выбрать поддерживаемый режим: тот же размер (иначе ближайший), частота ≤ нужной + 1 — самая высокая,
    записанная ровно так, как её назвала камера (30.000030)."""
    modes = []
    for ln in lines:
        m = _MODE_RE.search(ln)
        if m:
            modes.append((int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)))
    if not modes:
        return None
    try:
        want_w, want_h = (int(v) for v in size.lower().split("x"))
    except ValueError:
        want_w, want_h = 1280, 720

    def rate(m):  # (частота как её назвала камера, насколько она мимо нужной)
        lo, hi = float(m[2]), float(m[3])
        if lo <= fps <= hi + 0.01:
            return (m[3] if hi - fps < 1 else str(fps)), 0.0
        return (m[3], fps - hi) if hi < fps else (m[2], lo - fps)

    best = min(modes, key=lambda m: (abs(m[0] * m[1] - want_w * want_h), rate(m)[1]))
    return f"{best[0]}x{best[1]}", rate(best)[0]


def camera_hint(lines: list[str], camera: str) -> str:
    """Понятная причина по сообщениям ffmpeg."""
    text = " ".join(lines).lower()
    if "not authorized" in text or "permission" in text or "access" in text and "denied" in text:
        return ("нет доступа к камере: Системные настройки → Конфиденциальность и безопасность → Камера → "
                "включить Терминал, затем перезапустить")
    if "not found" in text or "could not find" in text or "no such" in text or "i/o error" in text:
        return f"камера «{camera}» не найдена — выберите её на пульте («Запуск и устройства»)"
    if "busy" in text or "in use" in text:
        return "камеру занимает другая программа (Zoom, FaceTime, Photo Booth…) — закройте её"
    if not lines:
        return ("ffmpeg молча завершился — на Mac так бывает без разрешения на камеру: Системные настройки → "
                "Конфиденциальность и безопасность → Камера → Терминал")
    return ""


class CameraReader:
    """Живая камера через ffmpeg (macOS, Windows, Linux). Для каждого кадра вызывает on_frame.

    На реальной камере ещё не проверено — проверить с Logitech Brio.
    """

    def __init__(self, camera: str, fps: float, width: int, height: int, on_frame, clock,
                 capture_size: str = "1280x720", capture_fps: int = 30, record: Path | None = None,
                 zoom: float = 1.0, center: tuple[float, float] = (0.5, 0.5), pass_full: bool = False):
        self.camera = camera
        self.fps = fps
        self.width = width
        self.height = height
        self.on_frame = on_frame
        self.clock = clock
        self.capture_size = capture_size
        self.capture_fps = capture_fps
        # запись камеры в файл тем же ffmpeg (вторым выходом): разбор монтажей и дообучение по своей площадке.
        # mkv — читается, даже если программа закрылась аварийно (mp4 без завершения не открыть).
        self.record = record  # пишется весь кадр — приближение можно поменять и после
        # приближение для анализа и окна пульта; меняется на ходу (set_view), без перезапуска камеры
        self.zoom, self.center = max(1.0, zoom), (float(center[0]), float(center[1]))
        self.pass_full = pass_full  # on_frame(t, кадр, полный кадр): вырезки людей для узнавания — из полного
        self.t_record_start: float | None = None
        self.error: str | None = None
        self.frame_errors = 0
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._err_thread: threading.Thread | None = None
        # Последние строки stderr: читаются постоянно, иначе труба переполняется (DirectShow
        # пишет о пропущенных кадрах) и ffmpeg встаёт.
        self._stderr_tail: deque[str] = deque(maxlen=300)  # с запасом: список режимов камеры длинный
        self._stopping = False
        self._swap = False  # запись включили/выключили на ходу: ffmpeg перезапускается, кадры идут дальше

    def start(self) -> None:
        self._spawn()

    def _spawn(self) -> None:
        cmd = [ffmpeg_bin(), "-v", "error", *camera_input_args(self.camera, self.capture_size, self.capture_fps),
               *_frame_args(self.fps, self.width * ZOOM_RES, self.height * ZOOM_RES)]
        if self.record is not None:
            self.record.parent.mkdir(parents=True, exist_ok=True)
            cmd += ["-map", "0:v", "-vf", f"fps={max(10.0, self.fps)},scale=-2:720", "-c:v", "libx264",
                    "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p", "-y", str(self.record)]
            self.t_record_start = self.clock.now()
        self._stderr_tail.clear()
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if self.record else None,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._err_thread = threading.Thread(target=self._drain_stderr, name="camera-stderr", daemon=True)
        self._err_thread.start()
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
            self._thread.start()

    def _drain_stderr(self) -> None:
        assert self._proc and self._proc.stderr
        for line in self._proc.stderr:
            self._stderr_tail.append(line.decode(errors="replace").rstrip())

    def _run(self) -> None:
        W, H = self.width * ZOOM_RES, self.height * ZOOM_RES
        size = W * H * 3
        frames = 0
        retried = False
        while True:
            assert self._proc and self._proc.stdout
            raw = self._proc.stdout.read(size)
            if len(raw) < size:
                if self._err_thread:
                    self._err_thread.join(timeout=1.0)  # дочитать последние строки ffmpeg
                lines = list(self._stderr_tail)
                if self._stopping:
                    return  # остановили сами — это не сбой
                if self._swap:
                    self._swap = False
                    self._proc.wait()
                    self._spawn()
                    continue
                if frames == 0 and not retried and not self._stopping:
                    # macOS: камера принимает только свои режимы (Brio — «30.000030», не «30») → берём из списка
                    mode = pick_camera_mode(lines, self.capture_size, self.capture_fps)
                    if mode and (mode[0], mode[1]) != (self.capture_size, self.capture_fps):
                        self.capture_size, self.capture_fps = mode
                        retried = True
                        self._proc.wait()
                        self._spawn()
                        continue
                hint = camera_hint(lines, self.camera)
                err = " | ".join(ln for ln in lines if not _MODE_RE.search(ln))[-300:] or " | ".join(lines[-5:])
                self.error = f"камера остановилась: {hint + ' — ' if hint else ''}{err.strip()[:300]}"
                return
            frames += 1
            try:
                full = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                view = crop_zoom(full, self.width, self.height, self.zoom, *self.center)
                if self.pass_full:
                    self.on_frame(self.clock.now(), view, full)
                else:
                    self.on_frame(self.clock.now(), view)
            except Exception as e:  # noqa: BLE001 — сбой обработки кадра не должен останавливать камеру
                self.frame_errors += 1
                self.error = f"обработка кадра: {type(e).__name__}: {e}"[:300]

    def set_view(self, zoom: float, cx: float, cy: float) -> None:
        """Приближение и его центр — с пульта, сразу (следующий кадр уже другой)."""
        self.zoom = min(3.0, max(1.0, float(zoom)))
        self.center = (min(1.0, max(0.0, float(cx))), min(1.0, max(0.0, float(cy))))

    def set_record(self, path: Path | None) -> None:
        """Включить запись в файл path или выключить (None) на ходу: ffmpeg закрывает прежний файл и
        перезапускается с новыми настройками (кадров нет ~1 с), анализ продолжается."""
        if path == self.record:
            return
        old = self._proc
        self.record = path
        if path is None:
            self.t_record_start = None
        if old is None or old.poll() is not None:
            return
        self._swap = True
        self._close_proc(old)

    def _close_proc(self, proc: subprocess.Popen, timeout: float = 5.0) -> None:
        if proc.poll() is None and proc.stdin:
            try:  # «q» — ffmpeg сам закроет файл записи
                proc.stdin.write(b"q")
                proc.stdin.flush()
                proc.wait(timeout=timeout)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if proc.poll() is None:
            proc.kill()
        proc.wait()

    def stop(self) -> None:
        self._stopping = True
        if self._proc:
            self._close_proc(self._proc)
