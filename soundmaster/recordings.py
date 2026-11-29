"""Записи запусков (recordings/<дата-время>/) для пульта: список, файл для просмотра, папка, удаление.

Пульт только на localhost; всё равно имена проверяются строго: id записи — только «ГГГГ-ММ-ДД_ЧЧ-ММ-СС»,
файл — только прямо в её папке (никаких путей наверх).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

RUN_ID = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")
VIDEO = (".mkv", ".mp4")
AUDIO = (".wav", ".flac", ".mp3")


def _kind(name: str) -> str:
    low = name.lower()
    if low.endswith(VIDEO):
        return "video"
    if low.endswith(AUDIO):
        return "audio"
    if low.endswith(".jsonl"):
        return "journal"
    return "other"


def _journal_span(path: Path) -> float | None:
    """Длительность записи по журналу: время последней строки (часы журнала идут от запуска)."""
    try:
        with path.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 8192))
            tail = f.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(tail):
        try:
            t = json.loads(line).get("t")
        except ValueError:
            continue
        if isinstance(t, (int, float)):
            return float(t)
    return None


def list_runs(root: Path, current: str | None = None) -> list[dict[str, Any]]:
    """Записи, новые сверху: файлы (камера, звук, журнал), размер, длительность, идёт ли сейчас."""
    out = []
    if not root.is_dir():
        return out
    for d in sorted((p for p in root.iterdir() if p.is_dir() and RUN_ID.match(p.name)), reverse=True):
        files = []
        for f in sorted(d.iterdir()):
            if not f.is_file() or f.name.endswith(".tmp.mp4"):
                continue
            if f.suffix.lower() == ".mp4" and f.with_suffix(".mkv").exists():
                continue  # перепакованная для браузера копия camera.mkv — показываем сам mkv
            files.append({"name": f.name, "kind": _kind(f.name), "size": f.stat().st_size})
        size = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
        started = datetime.strptime(d.name, "%Y-%m-%d_%H-%M-%S")
        out.append({"id": d.name, "started": started.isoformat(timespec="minutes"), "size": size,
                    "seconds": _journal_span(d / "journal.jsonl"), "files": files, "current": d.name == current})
    return out


def run_dir(root: Path, run_id: str) -> Path:
    if not RUN_ID.match(run_id or ""):
        raise ValueError("нет такой записи")
    d = root / run_id
    if not d.is_dir():
        raise FileNotFoundError("нет такой записи")
    return d


def run_file(root: Path, run_id: str, name: str) -> Path:
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise ValueError("нет такого файла")
    f = run_dir(root, run_id) / name
    if not f.is_file():
        raise FileNotFoundError("нет такого файла")
    return f


def browser_playable(f: Path) -> Path:
    """mkv браузер не играет — рядом перепакованный mp4 (без перекодирования, секунды)."""
    if f.suffix.lower() != ".mkv":
        return f
    from .learn.label import playable

    return playable(f)


def delete_run(root: Path, run_id: str, current: str | None) -> None:
    if run_id == current:
        raise ValueError("эта запись идёт сейчас — её нельзя удалить")
    shutil.rmtree(run_dir(root, run_id))


def reveal(path: Path) -> None:
    """Открыть папку в Finder / Проводнике (не ждёт)."""
    if sys.platform == "darwin":
        cmd = ["open", str(path)]
    elif sys.platform == "win32":
        cmd = ["explorer", str(path)]
    else:
        cmd = ["xdg-open", str(path)]
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
