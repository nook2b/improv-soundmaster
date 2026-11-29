import pytest
import numpy as np

from soundmaster.clock import FakeClock
from soundmaster.media.asr import ASRWorker, ScriptedASR, clean_text, load_transcript_file
from soundmaster.media.scenecut import SceneCutDetector
from soundmaster.media.vad import EnergyVAD

SR = 16000


def speech_like(sec, amp=0.2, f=220):
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def silence(sec, amp=0.002):
    return (amp * np.random.default_rng(1).standard_normal(int(sec * SR))).astype(np.float32)


def run_vad(signal, vad, block=1600):
    out = []
    for i in range(0, len(signal), block):
        out += vad.push(signal[i:i + block], i / SR)
    out += vad.flush(len(signal) / SR)
    return out


def test_vad_finds_two_phrases():
    sig = np.concatenate([silence(1.0), speech_like(1.0), silence(0.8), speech_like(1.5), silence(1.0)])
    utts = run_vad(sig, EnergyVAD(SR))
    assert len(utts) == 2
    assert abs(utts[0].t_start - 1.0) < 0.3 and abs(utts[0].t_end - 2.0) < 0.6
    assert abs(utts[1].t_start - 2.8) < 0.3


def test_vad_force_cuts_long_speech():
    sig = np.concatenate([silence(1.0), speech_like(14.0), silence(1.0)])
    utts = run_vad(sig, EnergyVAD(SR, max_utterance_s=6.0))
    assert len(utts) >= 3 and utts[0].forced_cut
    assert all(u.t_end - u.t_start <= 6.1 for u in utts)


def test_vad_pauses_over_steady_bed():
    """Ровная подложка −25 dBFS (музыка/колонки в рекордере) + реплики с паузами:
    фразы заканчиваются на паузах, а не принудительными кусками по 6 с."""
    rng = np.random.default_rng(3)
    parts, ends = [], []
    t = 0.0
    for i in range(12):
        pause = 1.0 + 0.5 * (i % 3)
        dur = 1.5 + 0.3 * (i % 4)
        parts += [np.zeros(int(pause * SR), np.float32), speech_like(dur, amp=0.8)]
        t += pause + dur
        ends.append(t)
    parts.append(np.zeros(SR, np.float32))
    x = np.concatenate(parts)
    n = np.arange(len(x)) / SR
    bed = 10 ** (-25 / 20) * np.sqrt(2) * np.sin(2 * np.pi * 330 * n) + 0.01 * rng.standard_normal(len(x))
    vad = EnergyVAD(SR)
    utts = run_vad((x + bed).astype(np.float32), vad)
    assert not any(u.forced_cut for u in utts)
    assert len(utts) == 12
    for u, e in zip(utts, ends):
        assert e - 0.1 < u.t_end < e + 0.8
    assert vad.noise_db > -30


def test_hallucinations_removed():
    assert clean_text("Продолжение следует...") == ""
    assert clean_text("  ...  ") == ""
    assert clean_text("Кто-то звонит в дверь") == "Кто-то звонит в дверь"


def test_scripted_asr_and_worker(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("# расшифровка\n0:01-0:02.5 Сейчас вылетит птичка\n4 5 чик\n", encoding="utf-8")
    lines = load_transcript_file(p)
    assert lines[0] == (1.0, 2.5, "Сейчас вылетит птичка")
    asr = ScriptedASR(lines)
    got = []
    w = ASRWorker(asr, FakeClock(0), got.append)
    sig = np.concatenate([silence(1.0), speech_like(1.5), silence(1.5), speech_like(0.6), silence(1.0)])
    for u in run_vad(sig, EnergyVAD(SR)):
        tr = w.process(u)
        if tr:
            got.append(tr)
    assert [t.text for t in got] == ["Сейчас вылетит птичка", "чик"]


def frames_with_rect(n, positions, rect_w=12, rect_h=0.8, w=96, h=54, bg=30, fg=200, light_at=None):
    out = []
    for i in range(n):
        f = np.full((h, w, 3), bg, np.uint8)
        x = positions(i)
        if x is not None:
            x0 = int(x * (w - rect_w))
            y0 = int(h * (1 - rect_h))
            f[y0:, x0:x0 + rect_w] = fg
        if light_at is not None and i >= light_at:
            f = np.clip(f.astype(int) + 120, 0, 255).astype(np.uint8)
        out.append(f)
    return out


def detect(frames, fps=10.0):
    d = SceneCutDetector()
    events = []
    for i, f in enumerate(frames):
        e = d.push(i / fps, f)
        if e:
            events.append(e)
    # Пустые кадры в конце закрывают трек.
    for j in range(10):
        e = d.push((len(frames) + j) / fps, frames[0] * 0 + 30)
        if e:
            events.append(e)
    return events


def test_scenecut_detects_fast_sweep():
    frames = frames_with_rect(25, lambda i: min(1.0, i / 15) if i <= 15 else None)  # 1.5 с слева направо
    ev = detect(frames)
    assert len(ev) == 1 and ev[0].direction == "left_to_right"


def test_scenecut_detects_right_to_left():
    frames = frames_with_rect(25, lambda i: max(0.0, 1 - i / 15) if i <= 15 else None)
    ev = detect(frames)
    assert len(ev) == 1 and ev[0].direction == "right_to_left"


def test_scenecut_ignores_small_figure_far_away():
    frames = frames_with_rect(25, lambda i: min(1.0, i / 15) if i <= 15 else None, rect_h=0.2)
    assert detect(frames) == []


def test_scenecut_ignores_moving_in_place():
    frames = frames_with_rect(60, lambda i: 0.4 + 0.1 * np.sin(i / 2))
    assert detect(frames) == []


def test_scenecut_ignores_light_change():
    frames = frames_with_rect(30, lambda i: None, light_at=10)
    assert detect(frames) == []


def test_scenecut_ignores_slow_walk():
    frames = frames_with_rect(120, lambda i: min(1.0, i / 100))  # 10 с через сцену — это не монтаж
    assert detect(frames) == []


def test_url_detection():
    from soundmaster.media.download import is_url

    assert is_url("https://youtu.be/Zha1fA7l6gY?si=x")
    assert is_url("http://drive.google.com/file/d/1/view")
    assert not is_url("/Users/me/scene.mp4") and not is_url("scene.mp4")


def test_download_requires_yt_dlp(monkeypatch, tmp_path):
    import shutil as sh

    import pytest

    from soundmaster.media import download as dl

    monkeypatch.setattr(sh, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="yt-dlp"):
        dl.download("https://youtu.be/x", tmp_path)


def test_prompt_echo_removed():
    prompt = "Импровизационное шоу. Реплики актёров на русском языке."
    assert clean_text("Реплика актёров на русском языке.", prompt) == ""
    assert clean_text("Импровизационное шоу.", prompt) == ""
    assert clean_text("Кто-то звонит в дверь", prompt) == "Кто-то звонит в дверь"


def test_camera_args_per_platform(monkeypatch):
    import sys as _sys

    from soundmaster.media import ffmpeg as ff

    monkeypatch.setattr(_sys, "platform", "darwin")
    assert ff.camera_input_args("BRIO", "1280x720", 30)[:2] == ["-f", "avfoundation"]
    assert ff.camera_input_args("BRIO", "1280x720", 30)[-1] == "BRIO:none"
    monkeypatch.setattr(_sys, "platform", "win32")
    args = ff.camera_input_args("Logitech BRIO", "1280x720", 30)
    assert args[:2] == ["-f", "dshow"] and args[-1] == "video=Logitech BRIO"
    monkeypatch.setattr(_sys, "platform", "linux")
    assert ff.camera_input_args("1", "1280x720", 30)[-1] == "/dev/video1"


def test_probe_swaps_size_for_rotated_video(monkeypatch):
    import json as _json
    import subprocess as _sp

    from soundmaster.media import ffmpeg as ff

    def fake_probe(rotation_stream):
        data = {"format": {"duration": "3.0"}, "streams": [
            {"codec_type": "video", "width": 1920, "height": 1080, **rotation_stream},
            {"codec_type": "audio"}]}
        return lambda *a, **k: _sp.CompletedProcess(a, 0, _json.dumps(data), "")

    monkeypatch.setattr(ff, "ffmpeg_bin", lambda name="ffmpeg": name)
    for extra, size in [({"side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}]}, (1080, 1920)),
                        ({"tags": {"rotate": "270"}}, (1080, 1920)),
                        ({"tags": {"rotate": "180"}}, (1920, 1080)),
                        ({}, (1920, 1080))]:
        monkeypatch.setattr(ff.subprocess, "run", fake_probe(extra))
        info = ff.probe("phone.mov")
        assert (info.width, info.height) == size


def test_camera_reader_survives_stderr_flood_and_frame_errors(monkeypatch):
    import sys as _sys

    from soundmaster.media import ffmpeg as ff

    w, h = 4, 2
    script = ("import sys\n"
              "for i in range(4000): sys.stderr.write('frame dropped %d\\n' % i)\n"
              "sys.stderr.flush()\n"
              f"sys.stdout.buffer.write(bytes({w * ff.ZOOM_RES * h * ff.ZOOM_RES * 3 * 3}))\n"
              "sys.stdout.flush()\n"
              "sys.stderr.write('конец\\n')\n")
    real_popen = ff.subprocess.Popen
    # Вместо ffmpeg — скрипт: много строк в stderr (как DirectShow о пропусках), затем 3 кадра.
    monkeypatch.setattr(ff, "ffmpeg_bin", lambda name="ffmpeg": name)
    monkeypatch.setattr(ff.subprocess, "Popen", lambda cmd, **k: real_popen([_sys.executable, "-c", script], **k))
    got = []

    def on_frame(t, rgb):
        got.append(rgb.shape)
        if len(got) == 1:
            raise ValueError("сбой детектора")

    cam = ff.CameraReader("0", 5, w, h, on_frame, FakeClock(0))
    cam.start()
    cam._thread.join(timeout=10)
    assert not cam._thread.is_alive()
    assert got == [(h, w, 3)] * 3 and cam.frame_errors == 1
    assert cam.error and "камера остановилась" in cam.error and "конец" in cam.error
    cam.stop()


def test_asr_worker_busy_until_processed():
    import threading as _threading

    gate = _threading.Event()

    class SlowASR(ScriptedASR):
        def transcribe(self, audio, t_start=0.0, t_end=0.0):
            gate.wait(5)
            return "текст"

    got = []
    w = ASRWorker(SlowASR([]), FakeClock(0), got.append)
    assert not w.busy
    w.start()
    assert w.wait_ready(5) and w.state == "ready"
    u = run_vad(np.concatenate([silence(0.5), speech_like(1.0), silence(1.0)]), EnergyVAD(SR))[0]
    w.submit(u)
    import time as _time
    _time.sleep(0.1)
    assert w.q.empty() and w.busy  # фраза взята из очереди, но ещё распознаётся
    gate.set()
    for _ in range(100):
        if not w.busy:
            break
        _time.sleep(0.02)
    assert not w.busy and [t.text for t in got] == ["текст"]
    w.stop()


def test_camera_records_to_file_while_analysing(tmp_path, monkeypatch):
    """Камера на шоу: кадры идут в анализ и одновременно пишутся в camera.mkv (разбор и дообучение)."""
    import shutil
    import time

    if shutil.which("ffmpeg") is None:
        pytest.skip("нет ffmpeg")
    from soundmaster.clock import Clock
    from soundmaster.media import ffmpeg as ff

    monkeypatch.setattr(ff, "camera_input_args", lambda cam, size, fps: [
        "-re", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}"])
    got = []
    cam = ff.CameraReader("0", 10, 64, 36, lambda t, rgb: got.append(rgb.shape), Clock(),
                          capture_size="320x240", capture_fps=25, record=tmp_path / "camera.mkv")
    cam.start()
    deadline = time.monotonic() + 10
    while len(got) < 15 and time.monotonic() < deadline:
        time.sleep(0.1)
    cam.stop()
    assert got and got[0] == (36, 64, 3) and cam.t_record_start is not None
    info = ff.probe(tmp_path / "camera.mkv")
    assert info.has_video and info.duration > 0.5


def test_camera_zoom_crop_and_run_flags():
    import numpy as np

    from soundmaster.app import apply_run_overrides
    from soundmaster.media.ffmpeg import crop_zoom

    img = np.zeros((40, 80, 3), np.uint8)
    img[:, 40:] = 200  # правая половина светлая
    assert crop_zoom(img, 20, 10).shape == (10, 20, 3)
    right = crop_zoom(img, 20, 10, zoom=2.0, cx=1.0, cy=0.5)  # приближение к правому краю
    assert right.min() == 200
    assert crop_zoom(img, 20, 10, zoom=1.0)[:, :10].max() == 0  # без приближения — весь кадр

    class Cfg:
        raw = {"video": {"enabled": True}}

    apply_run_overrides(Cfg, zoom=1.3, center="0.5,0.6")
    assert Cfg.raw["video"]["zoom"] == 1.3 and Cfg.raw["video"]["center"] == [0.5, 0.6]


def test_scripted_asr_line_goes_out_once():
    """Строка расшифровки, которая перекрывает несколько фраз VAD, уходит один раз, а не в каждую."""
    from soundmaster.media.asr import ScriptedASR

    a = ScriptedASR([(0.0, 5.0, "длинная реплика"), (5.5, 6.0, "короткая")])
    assert a.transcribe(None, 0.5, 2.0) == "длинная реплика"
    assert a.transcribe(None, 2.5, 4.0) == ""  # та же строка второй раз не приходит
    assert a.transcribe(None, 5.4, 6.2) == "короткая"


def test_camera_mode_picked_from_supported_list():
    """macOS: Brio не принимает «-framerate 30» (у неё 30.000030) — берём режим из списка ffmpeg."""
    from soundmaster.media.ffmpeg import camera_hint, pick_camera_mode

    lines = ["[avfoundation @ 0x1] Selected framerate (30.000000) is not supported by the device.",
             "[avfoundation @ 0x1] Supported modes:",
             "[avfoundation @ 0x1]   640x480@[5.000000 30.000030]fps",
             "[avfoundation @ 0x1]   1280x720@[5.000000 30.000030]fps",
             "[avfoundation @ 0x1]   1920x1080@[60.000240 60.000240]fps"]
    assert pick_camera_mode(lines, "1280x720", 30) == ("1280x720", "30.000030")
    assert pick_camera_mode(lines[-1:], "1280x720", 30) == ("1920x1080", "60.000240")
    assert pick_camera_mode(["Input/output error"], "1280x720", 30) is None
    assert "не найдена" in camera_hint(["Video device not found"], "BRIO")
    assert "Камера" in camera_hint([], "BRIO")  # молча завершился — подсказка про разрешение


def test_camera_restarts_with_supported_mode(monkeypatch):
    import sys as _sys

    from soundmaster.media import ffmpeg as ff

    w, h = 8, 6
    frame = w * ff.ZOOM_RES * h * ff.ZOOM_RES * 3
    calls = []
    real_popen = ff.subprocess.Popen

    def popen(cmd, **k):
        calls.append(cmd)
        if len(calls) == 1:  # первая попытка: камера отказала и перечислила режимы
            script = ("import sys\nsys.stderr.write('Selected framerate (30.000000) is not supported\\n"
                      "Supported modes:\\n  1280x720@[5.000000 30.000030]fps\\n')\n")
        else:
            script = f"import sys\nsys.stdout.buffer.write(bytes({frame * 2}))\n"
        return real_popen([_sys.executable, "-c", script], **k)

    monkeypatch.setattr(ff.subprocess, "Popen", popen)
    monkeypatch.setattr(ff, "camera_input_args", lambda cam, size, fps: ["-framerate", str(fps), "-video_size", size])
    monkeypatch.setattr(ff, "ffmpeg_bin", lambda name="ffmpeg": name)  # ffmpeg не нужен: вместо него — скрипт
    got = []
    cam = ff.CameraReader("BRIO", 5, w, h, lambda t, rgb: got.append(1), FakeClock(0))
    cam.start()
    cam._thread.join(timeout=10)
    assert len(calls) == 2 and "30.000030" in calls[1] and len(got) == 2
    assert cam.capture_fps == "30.000030"
    cam.stop()


def test_camera_name_without_uid_tail(monkeypatch):
    """Новые ffmpeg на Mac: «FaceTime HD Camera [uid:…]» в списке, открыть можно только «FaceTime HD Camera»."""
    from soundmaster import launch
    from soundmaster.media import ffmpeg as ff

    name = "FaceTime HD Camera [uid:3F45E80A-0176-46F7-B185-BB9E2C0E82E3]"
    assert ff.camera_name(name) == "FaceTime HD Camera"
    assert ff.camera_name("Logitech BRIO") == "Logitech BRIO"
    monkeypatch.setattr(ff.sys, "platform", "darwin")
    assert ff.camera_input_args(name, "1280x720", 30)[-1] == "FaceTime HD Camera:none"
    text = ("[AVFoundation indev @ 0x1] AVFoundation video devices:\n"
            f"[AVFoundation indev @ 0x1] [0] {name}\n"
            "[AVFoundation indev @ 0x1] [1] Logitech BRIO [uid:0x1100046d085e]\n"
            "[AVFoundation indev @ 0x1] [2] Capture screen 0\n"
            "[AVFoundation indev @ 0x1] AVFoundation audio devices:\n")
    assert launch.parse_cameras(text) == ["FaceTime HD Camera", "Logitech BRIO"]


def test_camera_record_toggled_live_keeps_frames(monkeypatch, tmp_path):
    """Запись камеры выключают и включают на ходу: ffmpeg перезапускается, кадры для анализа идут дальше."""
    import sys as _sys
    import time as _time

    from soundmaster.media import ffmpeg as ff

    w, h = 8, 6
    frame = w * ff.ZOOM_RES * h * ff.ZOOM_RES * 3
    calls = []
    real_popen = ff.subprocess.Popen

    def popen(cmd, **k):
        calls.append(cmd)
        script = (f"import sys,time\nfor _ in range(200):\n    sys.stdout.buffer.write(bytes({frame}))\n"
                  "    sys.stdout.flush()\n    time.sleep(0.01)\n")
        return real_popen([_sys.executable, "-c", script], **k)

    monkeypatch.setattr(ff.subprocess, "Popen", popen)
    monkeypatch.setattr(ff, "ffmpeg_bin", lambda name="ffmpeg": name)
    monkeypatch.setattr(ff, "camera_input_args", lambda cam, size, fps: [])
    got = []
    cam = ff.CameraReader("BRIO", 5, w, h, lambda t, rgb: got.append(1), FakeClock(0), record=tmp_path / "camera.mkv")
    cam.start()
    _time.sleep(0.3)
    cam.set_record(None)  # выключили запись
    _time.sleep(0.3)
    n = len(got)
    cam.set_record(tmp_path / "camera_2.mkv")  # снова включили — в новый файл
    _time.sleep(0.3)
    cam.stop()
    assert len(calls) == 3 and str(tmp_path / "camera.mkv") in calls[0]
    assert all("camera" not in str(a) for a in calls[1]) and str(tmp_path / "camera_2.mkv") in calls[2]
    assert len(got) > n > 0 and cam.error is None
