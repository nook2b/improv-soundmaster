"""Настройки запуска с пульта: камера, вход звука, вывод, распознавание, «мозг», музыка.

Выбор с пульта хранится в config/launch.json (локально, не в git) — обычный `run` без флагов берёт его оттуда,
флаги командной строки по-прежнему главнее. Применяются перезапуском программы (камера, звук и модель
распознавания открываются при запуске): пульт сохраняет выбор, программа перезапускается сама, пульт
переподключается.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

KEYS = ("input", "camera", "output", "asr", "asr_model", "brain", "music", "record")
ASR = ("mlx", "faster", "off")
BRAIN = ("openai", "gemini", "off")
MUSIC = ("pool", "lyria")
RECORD = ("on", "off")


def launch_path(cfg) -> Path:
    return cfg.rel("launch.json")


def load_launch(cfg) -> dict[str, Any]:
    try:
        d = json.loads(launch_path(cfg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: d[k] for k in KEYS if isinstance(d, dict) and d.get(k) not in (None, "")}


def check_launch(cfg, d: dict[str, Any]) -> dict[str, Any]:
    """Только известные ключи и допустимые значения (выбор с пульта — не произвольный текст в конфиг)."""
    out: dict[str, Any] = {}
    for k in KEYS:
        v = d.get(k)
        if v in (None, ""):
            continue
        v = str(v)
        if k == "asr" and v not in ASR or k == "brain" and v not in BRAIN or k == "music" and v not in MUSIC \
                or k == "record" and v not in RECORD:
            raise ValueError(f"{k}: {v!r} — нет такого варианта")
        if k == "input" and not cfg.rel(f"inputs/{v}.yaml").exists():
            raise ValueError(f"профиль входа {v!r} не найден")
        if len(v) > 200 or any(ch in v for ch in "\n\r\0"):
            raise ValueError(f"{k}: слишком длинное или странное значение")
        out[k] = v
    return out


def save_launch(cfg, d: dict[str, Any]) -> dict[str, Any]:
    d = check_launch(cfg, d)
    launch_path(cfg).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def merge(saved: dict[str, Any], cli: dict[str, Any]) -> dict[str, Any]:
    """Флаги командной строки поверх сохранённого с пульта."""
    return {k: (cli.get(k) if cli.get(k) not in (None, "") else saved.get(k)) for k in KEYS}


# ---- что есть на этом компьютере -------------------------------------------------------------
def camera_name(name: str) -> str:
    from .media.ffmpeg import camera_name as clean

    return clean(name)


def parse_cameras(text: str) -> list[str]:
    """Имена камер из вывода ffmpeg (macOS avfoundation, Windows DirectShow); экраны — не камеры."""
    names: list[str] = []
    if "AVFoundation" in text:
        part = text.split("AVFoundation audio devices")[0]
        for m in re.finditer(r"\]\s*\[(\d+)\]\s*(.+)", part):
            name = camera_name(m.group(2))
            if not name.lower().startswith("capture screen"):
                names.append(name)
    else:
        for m in re.finditer(r'"([^"]+)"\s*\(video\)', text):
            names.append(m.group(1))
    return names


def cameras() -> list[str]:
    if sys.platform not in ("darwin", "win32"):
        return [p.name for p in sorted(Path("/dev").glob("video*"))]
    from .media.ffmpeg import list_cameras

    try:
        return parse_cameras(list_cameras())
    except (OSError, subprocess.SubprocessError):
        return []


def audio_devices() -> tuple[list[str], list[str]]:
    """(входы, выходы) — имена устройств звука."""
    try:
        import sounddevice as sd

        devs = sd.query_devices()
    except Exception:  # noqa: BLE001 — нет звуковой карты или библиотеки: списки пустые, пульт работает
        return [], []
    ins = [d["name"] for d in devs if d.get("max_input_channels", 0) > 0]
    outs = [d["name"] for d in devs if d.get("max_output_channels", 0) > 0]
    return list(dict.fromkeys(ins)), list(dict.fromkeys(outs))


def input_profiles(cfg) -> list[dict[str, str]]:
    import yaml

    out = []
    for p in sorted(cfg.rel("inputs").glob("*.yaml")):
        try:
            d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            continue
        first = next((ln.lstrip("# ").strip() for ln in p.read_text(encoding="utf-8").splitlines()
                      if ln.startswith("#")), "")  # первая строка-комментарий профиля — что это за вход
        out.append({"id": p.stem, "name": first or p.stem, "device": str(d.get("device") or "")})
    return out


def options(cfg) -> dict[str, Any]:
    """Варианты для пульта: что найдено на этом компьютере и что можно выбрать."""
    ins, outs = audio_devices()
    return {
        "cameras": cameras(),
        "inputs": input_profiles(cfg),
        "input_devices": ins,
        "outputs": outs,
        "asr": [{"id": "mlx", "name": "Whisper на Mac (mlx)", "ok": sys.platform == "darwin", "why": "только на Mac"},
                {"id": "faster", "name": "Whisper на процессоре/видеокарте (faster)", "ok": True},
                {"id": "off", "name": "без распознавания", "ok": True}],
        "brain": [{"id": "openai", "name": "OpenAI (GPT-5 mini)", "ok": bool(os.environ.get("OPENAI_API_KEY")),
                   "why": "нет ключа OPENAI_API_KEY"},
                  {"id": "gemini", "name": "Gemini Flash", "ok": bool(os.environ.get("GEMINI_API_KEY")),
                   "why": "нет ключа GEMINI_API_KEY"},
                  {"id": "off", "name": "без «мозга»", "ok": True}],
        "music": [{"id": "pool", "name": "записанный пул (без интернета для музыки)", "ok": True},
                  {"id": "lyria", "name": "Lyria — живая генерация", "ok": bool(os.environ.get("GEMINI_API_KEY")),
                   "why": "нет ключа GEMINI_API_KEY"}],
        "record": [{"id": "on", "name": "писать звук и камеру (для разбора и дообучения)", "ok": True},
                   {"id": "off", "name": "не писать (журнал событий всё равно ведётся)", "ok": True}],
    }


def restart_argv(config: str | Path, *, null_audio: bool = False, no_input: bool = False,
                 standby: bool = False) -> list[str]:
    """Команда перезапуска: настройки устройств — из launch.json, браузер второй раз не открывать.
    standby — режим просмотра (только пульт)."""
    argv = [sys.executable, "-m", "soundmaster", "--config", str(Path(config).resolve()), "run", "--no-browser"]
    if standby:
        argv.append("--standby")
    if null_audio:
        argv.append("--null-audio")
    if no_input:
        argv.append("--no-input")
    return argv
