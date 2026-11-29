"""Пульт всегда под рукой: на Mac пульт в режиме просмотра запускается сам при входе в систему (launchd).

`python -m soundmaster autostart on` — включить, `off` — выключить, `status` — проверить. Пульт открыт по адресу
из show.yaml (обычно http://127.0.0.1:8765): звук, камера и «мозг» выключены. «Запустить звукаря» на пульте
открывает Терминал с `Звукарь.command` (доступ к камере и микрофону — у Терминала, как обычно); ярлык
просит пульт просмотра уйти и запускает полную программу; когда звукарь остановлен, пульт просмотра
поднимается снова.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

LABEL = "com.improv-soundmaster.panel"
REPO = Path(__file__).resolve().parent.parent


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def build_plist(config: Path, python: str = sys.executable) -> dict:
    log = Path.home() / "Library" / "Logs" / "soundmaster-panel.log"
    return {
        "Label": LABEL,
        "ProgramArguments": [python, "-m", "soundmaster", "--config", str(config.resolve()), "run",
                             "--standby", "--no-browser"],
        "WorkingDirectory": str(REPO),
        # ffmpeg (список камер на «Площадке») — из Homebrew; SOUNDMASTER_AGENT — «запуск» через Терминал
        "EnvironmentVariables": {"SOUNDMASTER_AGENT": "1",
                                 "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"},
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},  # упал — поднять; ушёл сам (звукарь запущен) — не трогать
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }


def _launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["launchctl", *args], capture_output=True, text=True)


def _domain() -> str:
    return f"gui/{os.getuid()}"


def enable(config: Path) -> str:
    if sys.platform != "darwin":
        raise RuntimeError("автозапуск пульта пока только на Mac")
    p = plist_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(plistlib.dumps(build_plist(config)))
    _launchctl("bootout", f"{_domain()}/{LABEL}")  # если был — перезагрузить с новыми настройками
    r = _launchctl("bootstrap", _domain(), str(p))
    if r.returncode != 0:
        raise RuntimeError(f"launchctl: {(r.stderr or r.stdout).strip()}")
    return str(p)


def disable() -> bool:
    if sys.platform != "darwin":
        return False
    _launchctl("bootout", f"{_domain()}/{LABEL}")
    p = plist_path()
    if p.exists():
        p.unlink()
        return True
    return False


def status() -> str:
    if sys.platform != "darwin":
        return "автозапуск пульта — только на Mac"
    if not plist_path().exists():
        return "выключен"
    r = _launchctl("print", f"{_domain()}/{LABEL}")
    running = r.returncode == 0 and "state = running" in r.stdout
    return "включён, пульт " + ("работает" if running else "сейчас не запущен (идёт звукарь или ещё не поднялся)")
