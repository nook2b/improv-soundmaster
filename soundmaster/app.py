"""Сборка системы из config/show.yaml."""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import __version__
from .audio.devices import NullOutput, SoundDeviceInput, SoundDeviceOutput
from .audio.inputs import InputProfile, load_input_profile
from .audio.mixer import Mixer
from .audio.recording import Recorder
from .brain.providers import make_brain
from .brain.scheduler import BrainScheduler, SchedulerConfig
from .clock import Clock
from .controller import Controller
from .engine import Engine, LoadReport
from .fastrules import FastRules
from .listener import ASR_RATE, Listener
from .media.asr import ASRWorker, make_asr
from .media.ffmpeg import CameraReader
from .media.peoplecut import PeopleCutDetector, make_scenecut
from .media.stagecast import StageBounds
from .media.vad import EnergyVAD
from .journal import Journal
from .music.director import MusicDirector
from .music.generators import make_generator
from .registry import Registry, load_registry


@dataclass
class ShowConfig:
    path: Path
    raw: dict[str, Any]

    def rel(self, p: str) -> Path:
        return (self.path.parent / p).resolve()

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return (self.raw.get(section) or {}).get(key, default)


def resolve_input_profile(cfg: ShowConfig, override: str | None = None) -> Path:
    """Профиль из show.yaml или из --input: имя (mac-mic) или путь к YAML."""
    if not override:
        return cfg.rel(cfg.raw["input_profile"])
    p = Path(override)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p.resolve()
    candidate = cfg.rel(f"inputs/{override}.yaml")
    if not candidate.exists():
        names = sorted(x.stem for x in cfg.rel("inputs").glob("*.yaml"))
        raise FileNotFoundError(f"профиль входа {override!r} не найден. Есть: {', '.join(names)}")
    return candidate


def autonomy_kwargs(cfg: ShowConfig) -> dict[str, Any]:
    """Что AI делает сам, без человека (show.yaml, раздел autonomy)."""
    a = cfg.raw.get("autonomy") or {}
    return {"music_mode": str(a.get("music", "SUGGEST")), "music_min_hold": float(a.get("music_min_hold", 30)),
            "music_first_hold": float(a.get("music_first_hold", 10)), "music_neutral": a.get("music_neutral")}


def apply_run_overrides(cfg: ShowConfig, *, asr: str | None = None, asr_model: str | None = None,
                        brain: str | None = None, camera: str | None = None, music: str | None = None,
                        output: str | None = None, zoom: float | None = None,
                        center: str | None = None, record: str | None = None) -> None:
    """Флаги командной строки поверх show.yaml — чтобы не править файл ради домашней проверки."""
    if asr:
        listen = cfg.raw.setdefault("listen", {})
        listen["asr"] = asr
        if asr_model:
            listen[f"{asr}_model"] = asr_model
    if brain:
        cfg.raw.setdefault("brain", {})["provider"] = brain
    if zoom or center:  # приближение камеры: --zoom 1.3, --center 0.5,0.6 (доли кадра)
        video = cfg.raw.setdefault("video", {})
        if zoom:
            video["zoom"] = zoom
        if center:
            video["center"] = [float(v) for v in center.split(",")]
    if output:  # часть имени устройства вывода (python -m soundmaster devices): наушники, колонка
        cfg.raw.setdefault("output", {})["device"] = output
    if music:  # pool — только записанный пул (без Lyria и интернета для музыки); lyria — генератор
        m = cfg.raw.setdefault("music", {})
        m["generator_enabled"] = music == "lyria"
        if music == "pool":
            m["generator"] = "none"  # без google-genai и GEMINI_API_KEY
    if record:  # запись звука и камеры: on / off (с пульта или --record off); журнал событий ведётся всегда
        cfg.raw.setdefault("recording", {})["enabled"] = record == "on"
    if camera == "off":  # камера выключена с пульта
        cfg.raw.setdefault("video", {})["enabled"] = False
    elif camera:
        video = cfg.raw.setdefault("video", {})
        video["enabled"] = True
        video["camera"] = camera


def load_show_config(path: str | Path) -> ShowConfig:
    path = Path(path).resolve()
    return ShowConfig(path, yaml.safe_load(path.read_text(encoding="utf-8")) or {})


class InputMonitor:
    """Забирает блоки входа из очереди захвата: запись + уровни по ролям для пульта."""

    def __init__(self, capture: SoundDeviceInput, profile: InputProfile, recorder: Recorder | None,
                 listener=None):
        self.capture = capture
        self.listener = listener
        self.profile = profile
        self.track = recorder.track("input", profile.device_channels, profile.sample_rate) if recorder else None
        self.levels: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="input-monitor", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                block, t = self.capture.blocks.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.track:
                self.track.push(block, t)
            if self.listener is not None and self.listener.loop is not None:
                try:
                    self.listener.feed_audio(self.profile.ai_feed(block), t, self.profile.sample_rate)
                except Exception as e:  # noqa: BLE001 — слух не должен мешать записи и звуку
                    self.listener.journal.write("error", where="listener_audio", error=f"{type(e).__name__}: {e}")
            levels = {}
            for ch in self.profile.channels:
                rms = float(np.sqrt(np.mean(block[:, ch.index] ** 2)) + 1e-12)
                levels[f"{ch.index + 1}:{ch.name or ch.role}"] = round(20 * np.log10(rms), 1)
            self.levels = levels

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1)


class App:
    def __init__(self, config_path: str | Path, *, null_audio: bool = False, no_input: bool = False,
                 input_profile: str | None = None, overrides: dict[str, Any] | None = None, standby: bool = False):
        self.cfg = load_show_config(config_path)
        apply_run_overrides(self.cfg, **(overrides or {}))
        # Режим просмотра: только пульт — без звука, входа, камеры, распознавания, «мозга» и записи
        # (посмотреть дизайн, настроить площадку); «Запустить звукаря» на пульте включает всё (перезапуск).
        self.standby = standby
        if standby:
            null_audio = no_input = True
            apply_run_overrides(self.cfg, asr="off", brain="off", camera="off", record="off", music="pool")
        self.launch: dict[str, Any] = {}  # настройки запуска, с которыми работает программа (для пульта)
        self.restart_command: list[str] | None = None  # как перезапуститься с пульта (задаёт команда run)
        self.standby_command: list[str] | None = None  # как перейти в режим просмотра (только пульт)
        self.clock = Clock()
        self.show_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        self.registry: Registry = load_registry(self.cfg.rel(self.cfg.raw.get("registry", "registry.yaml")))
        self.profile: InputProfile = load_input_profile(resolve_input_profile(self.cfg, input_profile))
        self.input_enabled = bool(self.cfg.raw.get("input_enabled", True)) and not no_input and not null_audio

        rec_enabled = bool(self.cfg.get("recording", "enabled", True))
        self.run_dir = self.cfg.rel(self.cfg.get("recording", "dir", "../recordings")) / self.show_id
        if standby:  # в режиме просмотра папка записи не создаётся, журнал — только в памяти
            self.journal = Journal(None, self.clock, base={"show_id": self.show_id})
            self.recorder: Recorder | None = None
        else:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.journal = Journal(self.run_dir / "journal.jsonl", self.clock,
                                   base={"show_id": self.show_id})
            # запись есть всегда, но может стоять на паузе: выключить и включить можно на ходу (кнопка «Запись»)
            self.recorder = Recorder(self.run_dir, self.journal, paused=not rec_enabled)
        self.camera_record_on = True  # писать ли камеру, когда запись включена (video.record)
        self._camera_segment = 0

        sr = int(self.cfg.get("output", "sample_rate", 48000))
        self.mixer = Mixer(sample_rate=sr)
        self.mixer.set_master_gain_db(float(self.cfg.get("output", "master_gain_db", 0)))
        self.engine = Engine(self.registry, self.mixer, self.clock, self.journal)

        generator = make_generator(self.cfg.get("music", "generator"), sr)
        self.music = MusicDirector(self.registry, self.engine, self.journal, generator)
        self.music.set_generator_enabled(bool(self.cfg.get("music", "generator_enabled", False)))

        sc = self.cfg.raw.get("scene_cut") or {}
        self.controller = Controller(self.registry, self.engine, self.music, self.journal, self.clock,
                                     clean_actor_feed=self.profile.clean_actor_feed,
                                     scene_cut_mode=str(sc.get("mode", "SUGGEST")),
                                     scene_cut_music=str(sc.get("music", "stop")),
                                     scene_cut_cooldown=float(sc.get("cooldown", 10)),
                                     scene_cast_mode=str((self.cfg.raw.get("scene_cast") or {}).get("mode", "AUTO")),
                                     **autonomy_kwargs(self.cfg))
        self._build_listener(null_audio)

        ref_track = self.recorder.track("output_reference", 2, sr) if self.recorder else None

        def on_block(block: np.ndarray, t_out: float) -> None:
            self.engine.on_output_block(block, t_out)
            if ref_track:
                ref_track.push(block, t_out)

        blocksize = int(self.cfg.get("output", "blocksize", 256))
        if null_audio:
            self.output = NullOutput(self.mixer, self.clock, blocksize, on_block)
        else:
            self.output = SoundDeviceOutput(self.mixer, self.clock, self.cfg.get("output", "device"),
                                            blocksize, on_block=on_block)
        self.capture: SoundDeviceInput | None = None
        self.monitor: InputMonitor | None = None
        self.load_report: LoadReport | None = None
        self.input_error: str | None = None

    def _build_listener(self, null_audio: bool) -> None:
        """Слух (распознавание + правила), «мозг» и камера — если включены в show.yaml."""
        listen = self.cfg.raw.get("listen") or {}
        bcfg = self.cfg.raw.get("brain") or {}
        vcfg = self.cfg.raw.get("video") or {}
        sc = self.cfg.raw.get("scene_cut") or {}
        self.listener: Listener | None = None
        self.scheduler: BrainScheduler | None = None
        self.camera: CameraReader | None = None
        self.listen_error: str | None = None
        asr = None
        try:
            asr = make_asr(listen.get("asr") or "off", listen)
        except Exception as e:  # noqa: BLE001 — без распознавания пульт всё равно работает
            self.listen_error = f"распознавание: {e}"
        brain = make_brain(bcfg.get("provider") or "off", self.registry, bcfg)
        video_on = bool(vcfg.get("enabled", False)) and not null_audio
        if not (asr or brain or video_on):
            return
        if brain:
            self.scheduler = BrainScheduler(brain, self.controller, self.journal, self.clock,
                                            SchedulerConfig.from_dict(bcfg))
        # Детектор строится при любой камере: режим OFF/SUGGEST/AUTO проверяет контроллер,
        # и включённый с пульта «монтаж» начинает работать сразу.
        scenecut = (make_scenecut(sc, lambda: self.controller.state.t_scene_start,
                                  self.cfg.raw.get("scene_cast") or {}, self.load_stage_bounds())
                    if video_on else None)
        self.listener = Listener(
            self.controller, self.journal, self.clock, None,
            vad=EnergyVAD(ASR_RATE, **(listen.get("vad") or {})),
            asr_worker=ASRWorker(asr, self.clock, lambda tr: None) if asr else None,
            rules=FastRules(self.registry), scheduler=self.scheduler, scenecut=scenecut, threaded_cut=True,
        )
        if video_on:
            # приближение камеры: флаг --zoom / show.yaml, иначе — последнее, выставленное на пульте
            view = {"zoom": 1.0, "center": [0.5, 0.5]}
            try:
                view.update(json.loads(self.camera_view_path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass
            if "zoom" in vcfg:
                view["zoom"] = vcfg["zoom"]
            if "center" in vcfg:
                view["center"] = vcfg["center"]
            self.camera = CameraReader(str(vcfg.get("camera", "0")), float(vcfg.get("fps", 5)),
                                       int(vcfg.get("width", 640)), int(vcfg.get("height", 360)),
                                       self.listener.feed_frame, self.clock,
                                       capture_size=str(vcfg.get("capture_size", "1280x720")),
                                       zoom=float(view["zoom"]),
                                       center=(float(view["center"][0]), float(view["center"][1])),
                                       pass_full=True,  # вырезки людей для узнавания — из полного кадра
                                       record=None)
            self.camera_record_on = bool(vcfg.get("record", True))
            if self.recording:
                self.camera.record = self._next_camera_file()
            if isinstance(scenecut, PeopleCutDetector):
                cam = self.camera
                scenecut.view = lambda: (cam.zoom, cam.center[0], cam.center[1])  # граница сцены — во всём кадре

    @property
    def recording(self) -> bool:
        return self.recorder is not None and not self.recorder.paused

    def _next_camera_file(self) -> Path | None:
        if not self.camera_record_on:
            return None
        self._camera_segment += 1
        n = self._camera_segment
        return self.run_dir / ("camera.mkv" if n == 1 else f"camera_{n}.mkv")

    def set_recording(self, on: bool) -> None:
        """Кнопка «Запись» на пульте: звук и камера пишутся или нет — сразу, без перезапуска. Журнал ведётся
        всегда. После паузы — новые файлы (input_2.wav, camera_2.mkv), их начало — в журнале.
        Камера перезапускается (~1 с без кадров) — вызывать не из asyncio-цикла (to_thread)."""
        if self.recorder is None or on == self.recording:
            return
        self.recorder.set_paused(not on)
        if self.camera is not None:
            try:
                self.camera.set_record(self._next_camera_file() if on else None)
            except Exception as e:  # noqa: BLE001 — звук пишется/не пишется в любом случае
                self.camera.error = f"запись камеры: {type(e).__name__}: {e}"
        self.journal.write("operator", action="recording", enabled=on)
        if on and self.camera is not None and self.camera.record is not None:
            self.journal.write("camera_record", file=self.camera.record.name, t=self.camera.t_record_start)

    def attach_loop(self, loop) -> list:
        """Запуск слуха внутри asyncio-цикла пульта. Возвращает фоновые задачи."""
        tasks = []
        if self.listener:
            self.listener.loop = loop
            if self.listener.asr_worker:
                self.listener.asr_worker.start()  # модель загружается в потоке распознавания
            if self.camera:
                try:
                    self.camera.start()
                except Exception as e:  # noqa: BLE001
                    self.camera.error = f"{type(e).__name__}: {e}"
                # приближение и граница сцены — в журнал с первого кадра: по ним запись разбирается так,
                # как её видела YOLO (раньше в журнал шли только изменения с пульта)
                self.journal.write("system", action="camera_view", zoom=round(self.camera.zoom, 2),
                                   center=[round(v, 3) for v in self.camera.center],
                                   stage=self.stage_bounds.to_dict() if self.stage_bounds else None)
                if self.camera.record is not None:
                    # момент начала записи камеры на часах журнала — чтобы сопоставить видео и решения
                    self.journal.write("camera_record", file=self.camera.record.name, t=self.camera.t_record_start)
        if self.scheduler:
            tasks.append(loop.create_task(self.scheduler.run()))
        self.journal.write("listen", asr=self.listener.asr_worker.asr.name
                           if self.listener and self.listener.asr_worker else None,
                           brain=f"{self.scheduler.brain.name}:{self.scheduler.brain.model}" if self.scheduler else None,
                           camera=bool(self.camera), error=self.listen_error)
        return tasks

    async def detach_loop(self) -> None:
        if self.camera:
            self.camera.stop()
        if self.listener and self.listener.cut_worker:
            self.listener.cut_worker.stop()
        if self.listener and getattr(self.listener.scenecut, "reid", None):
            self.listener.scenecut.reid.stop()
        if self.listener and self.listener.asr_worker:
            self.listener.asr_worker.stop()
        if self.scheduler:
            await self.scheduler.brain.close()

    def start(self) -> None:
        self.journal.write("start", version=__version__, input_profile=self.profile.name,
                           clean_actor_feed=self.profile.clean_actor_feed,
                           wall_start=self.clock.wall_start, config=str(self.cfg.path.name))
        self.load_report = self.engine.preload()
        self.output.start()
        self.journal.write("output", latency=getattr(self.output, "output_latency", None),
                           sample_rate=self.mixer.sample_rate)
        # Первая сцена тоже не в тишине: нейтральная музыка, пока модель не поймёт сцену.
        self.controller.start_neutral_music()
        if self.input_enabled:
            # Ошибка входа не должна ронять ручной пульт: звук в зал важнее записи.
            try:
                self.capture = SoundDeviceInput(self.profile, self.clock)
                self.capture.start()
                self.monitor = InputMonitor(self.capture, self.profile, self.recorder, self.listener)
                self.monitor.start()
            except Exception as e:  # noqa: BLE001
                self.capture = None
                self.input_error = f"{type(e).__name__}: {e}"
                self.journal.write("input_error", error=self.input_error)

    def restart(self, cmd: list[str] | None = None) -> None:
        """Перезапуск с настройками запуска, сохранёнными с пульта (config/launch.json): камера, звук,
        распознавание открываются при запуске. Всё закрывается (запись камеры — правильно), процесс заменяется.
        Без cmd — в том же режиме (просмотр остаётся просмотром)."""
        import os

        cmd = cmd or (self.standby_command if self.standby else self.restart_command)
        if not cmd:
            return
        self.journal.write("operator", action="restart")
        try:
            if self.camera:
                self.camera.stop()
            if self.listener and self.listener.cut_worker:
                self.listener.cut_worker.stop()
            if self.listener and getattr(self.listener.scenecut, "reid", None):
                self.listener.scenecut.reid.stop()
            if self.listener and self.listener.asr_worker:
                self.listener.asr_worker.stop()
            self.stop()
        finally:
            os.execv(cmd[0], cmd)

    def power_on(self) -> str:
        """«Запустить звукаря» из режима просмотра. Пульт, запущенный автозапуском (вход в систему), открывает
        Терминал с `Звукарь.command` и уходит — тогда доступ к камере и микрофону у Терминала, как обычно;
        иначе программа просто перезапускается в полном режиме."""
        import os
        import subprocess
        import sys

        if not self.standby:
            return "already_on"
        launcher = Path(__file__).resolve().parent.parent / "Звукарь.command"
        if os.environ.get("SOUNDMASTER_AGENT") == "1" and sys.platform == "darwin" and launcher.exists():
            subprocess.Popen(["open", "-a", "Terminal", str(launcher)])
            self.journal.write("operator", action="power_on", via="terminal")
            return "terminal"  # ярлык сам попросит этот пульт уйти (/api/power/handover)
        self.journal.write("operator", action="power_on", via="restart")
        return "restart"

    def stop(self) -> None:
        self.music.stop_all()
        time.sleep(0.05)
        if self.capture:
            self.capture.stop()
        if self.monitor:
            self.monitor.stop()
        self.output.stop()
        self.controller.tick()
        if self.recorder:
            self.recorder.close()
        self.journal.write("stop")
        self.journal.close()

    @property
    def camera_view_path(self) -> Path:
        """Последнее приближение камеры с пульта (локально, не в git)."""
        return self.cfg.rel("camera_view.json")

    @property
    def stage_bounds_path(self) -> Path:
        """Граница сцены с пульта (локально, не в git): своя на каждой площадке."""
        return self.cfg.rel("stage_bounds.json")

    @property
    def stage_cast(self):
        det = self.listener.scenecut if self.listener else None
        return det.cast if isinstance(det, PeopleCutDetector) else None

    @property
    def stage_bounds(self) -> StageBounds | None:
        return self.stage_cast.bounds if self.stage_cast else None

    def reid_state(self) -> str:
        """Узнавание по внешности для пульта: работает / загружается / выключено / ошибка."""
        w = getattr(self.listener.scenecut, "reid", None) if self.listener else None
        if w is None:
            return "выключено"
        if w.error:
            return "ошибка: " + w.error
        return "работает" if self.stage_cast and self.stage_cast.reid_on else "загружается"

    def load_stage_bounds(self) -> StageBounds:
        try:
            return StageBounds.from_dict(json.loads(self.stage_bounds_path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return StageBounds()  # не задана или испорчена — весь кадр

    def set_stage_bounds(self, d: dict[str, Any]) -> dict[str, Any]:
        cast = self.stage_cast
        if cast is None:
            raise ValueError("состав сцены не работает: нет камеры или YOLO")
        bounds = StageBounds.from_dict(d)  # неверная граница → ошибка на пульт
        cast.bounds = bounds  # поток YOLO берёт новую целиком со следующего кадра
        try:
            self.stage_bounds_path.write_text(json.dumps(bounds.to_dict()), encoding="utf-8")
        except OSError:
            pass  # не сохранилось — работает до перезапуска
        self.journal.write("operator", action="stage_bounds", **bounds.to_dict())
        return bounds.to_dict()

    def set_camera_view(self, zoom: float, cx: float, cy: float) -> dict[str, Any]:
        if not self.camera:
            raise ValueError("камера не включена")
        self.camera.set_view(zoom, cx, cy)
        view = {"zoom": round(self.camera.zoom, 2), "center": [round(v, 3) for v in self.camera.center]}
        try:
            self.camera_view_path.write_text(json.dumps(view), encoding="utf-8")
        except OSError:
            pass  # не сохранилось — работает до перезапуска
        self.journal.write("operator", action="camera_view", **view)
        return view

    def status(self) -> dict[str, Any]:
        s = self.controller.snapshot()
        s["input"] = {
            "profile": self.profile.name,
            "enabled": self.input_enabled,
            "levels": self.monitor.levels if self.monitor else {},
            "overflows": self.capture.overflows if self.capture else 0,
            "error": self.input_error,
        }
        # ошибки внутри аудио-callback копятся там без журнала (callback не должен блокироваться) — пишем отсюда
        errors, last = self.output.take_error() if hasattr(self.output, "take_error") else (0, None)
        if last:
            self.journal.write("output_error", count=errors, error=last)
        s["output"] = {"xruns": self.output.xruns, "limited_blocks": self.mixer.limited_blocks,
                       "latency_ms": round(1000 * float(getattr(self.output, "output_latency", 0.0)), 1),
                       "render_errors": errors, "peaks": self.mixer.take_peaks()}
        s["recording"] = str(self.run_dir) if self.recording else None
        s["standby"] = self.standby
        s["listen"] = {
            "enabled": self.listener is not None,
            "asr": self.listener.asr_worker.asr.name if self.listener and self.listener.asr_worker else None,
            "recent": self.listener.recent if self.listener else [],
            "speech": bool(self.listener and self.listener.vad.in_speech),
            "asr_state": self.listener.asr_worker.state if self.listener and self.listener.asr_worker else None,
            "error": self.listen_error or (self.listener.asr_worker.last_error
                                           if self.listener and self.listener.asr_worker else None),
            "camera_error": self.camera.error if self.camera else None,
            "scene_cut_detector": getattr(self.listener.scenecut, "kind", "pixel")
            if self.listener and self.listener.scenecut else None,
            "scene_cut_error": getattr(self.listener.scenecut, "error", None) if self.listener else None,
            "scene_cut_last": self.listener.last_cut if self.listener else None,
            "scene_cast": ({**self.stage_cast.status(), "last": self.listener.last_cast, "reid": self.reid_state()}
                           if self.stage_cast and self.listener else None),
            "stage_bounds": self.stage_bounds.to_dict() if self.stage_bounds else None,
            "camera": bool(self.camera),
            "camera_view": {"zoom": round(self.camera.zoom, 2), "center": list(self.camera.center)}
            if self.camera else None,
            "brain": self.scheduler.status() if self.scheduler else None,
        }
        return s

    def describe_library(self) -> dict[str, Any]:
        return {
            "effects": [
                {"id": e.id, "label": e.label, "hotkey": e.hotkey, "channel": e.channel, "class": e.cls,
                 "risk": e.risk, "available": self.engine.available(e)}
                for e in self.registry.effects.values()
            ],
            "music": [
                {"id": m.id, "label": m.label, "hotkey": m.hotkey, "channel": m.channel,
                 "has_file": bool(m.file and m.file in self.engine.sounds), "has_generator": bool(m.generator)}
                for m in self.registry.music_states.values()
            ],
            "pool": [
                {"genre": g, "label": self.registry.vocabulary.genres[g].label if self.registry.vocabulary else g,
                 "total": len(tracks), "available": len(self.music.pool_tracks(g))}
                for g, tracks in self.registry.pool.items()
            ],
            "missing": self.load_report.missing if self.load_report else [],
            "errors": self.load_report.errors if self.load_report else [],
        }
