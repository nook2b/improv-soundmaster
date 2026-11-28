"""Варианты эффектов и атмосферы через ElevenLabs Sound Effects: запись, выбор, установка на кнопку.

Запросы — `config/sfx_prompts.yaml`. Варианты — `sounds/variants/<id>/<n>.mp3` (+ `.json` с запросом).
Выбранный вариант копируется в файл кнопки из реестра (wav), для новых id — `sfx/<id>.wav`.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

SFX_URL = "https://api.elevenlabs.io/v1/sound-generation"
SFX_MODEL = "eleven_text_to_sound_v2"


@dataclass(frozen=True)
class SfxVariant:
    sound: str
    n: int
    label: str
    kind: str              # effect | ambience
    text: str
    seconds: float
    influence: float
    loop: bool

    @property
    def rel(self) -> str:
        return f"variants/{self.sound}/{self.n}.mp3"

    def body(self) -> dict:
        b = {"text": self.text, "duration_seconds": self.seconds, "prompt_influence": self.influence,
             "model_id": SFX_MODEL}
        if self.loop:
            b["loop"] = True
        return b


def load_prompts(path: Path) -> list[SfxVariant]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults = data.get("defaults", {})
    out: list[SfxVariant] = []
    for sid, s in data["sounds"].items():
        kind = s.get("type", "effect")
        d = {**defaults.get(kind, {}), **{k: v for k, v in s.items() if k in ("seconds", "influence", "loop", "style")}}
        for i, v in enumerate(s["variants"], 1):
            text = f"{v}, {d['style']}" if d.get("style") else v
            out.append(SfxVariant(sid, i, s.get("label", sid), kind, text, float(d.get("seconds", 2.5)),
                                  float(d.get("influence", 0.5)), bool(d.get("loop", False))))
    return out


def select(variants: list[SfxVariant], only: str | None) -> list[SfxVariant]:
    """Все или только `knock` / `knock/2`; через запятую — несколько."""
    if not only:
        return variants
    want = [p.strip() for p in only.split(",") if p.strip()]
    known = {v.sound for v in variants}
    for w in want:
        if w.partition("/")[0] not in known:
            raise KeyError(f"нет звука {w!r}; есть: {', '.join(sorted(known))}")
    return [v for v in variants if any(v.sound == w or f"{v.sound}/{v.n}" == w for w in want)]


class SfxFatal(RuntimeError):
    """Ключ или кредиты: повтор не поможет."""


async def _record(v: SfxVariant, key: str, timeout: float = 180.0) -> bytes:
    import aiohttp

    headers = {"xi-api-key": key} if key else {}
    async with aiohttp.ClientSession(trust_env=True, timeout=aiohttp.ClientTimeout(total=timeout)) as s:
        async with s.post(SFX_URL, params={"output_format": "mp3_44100_192"}, headers=headers, json=v.body()) as r:
            data = await r.read()
            if r.status == 429 or r.status >= 500:
                raise RuntimeError(f"ElevenLabs {r.status}: {data[:200].decode(errors='replace')}")
            if r.status != 200:
                raise SfxFatal(f"ElevenLabs {r.status}: {data[:300].decode(errors='replace')}")
    return data


@dataclass
class SfxReport:
    made: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)


def make_sfx(sounds_dir: Path, variants: list[SfxVariant], key: str = "", force: bool = False, parallel: int = 3,
             progress: Callable[[str], None] = print, record=None) -> SfxReport:
    rep = SfxReport()
    todo = []
    for v in variants:
        p = sounds_dir / v.rel
        (rep.skipped.append(v.rel) if p.exists() and not force else todo.append(v))
    record = record or _record
    sem = asyncio.Semaphore(parallel)
    fatal: list[str] = []

    async def one(v: SfxVariant) -> None:
        async with sem:
            if fatal:
                rep.errors.append((v.rel, "пропущено после ошибки ключа"))
                return
            for attempt in range(3):
                try:
                    data = await record(v, key)
                    break
                except SfxFatal as e:
                    fatal.append(str(e))
                    rep.errors.append((v.rel, str(e)))
                    return
                except Exception as e:  # noqa: BLE001 — сеть/перегрузка: повтор
                    if attempt == 2:
                        rep.errors.append((v.rel, str(e)))
                        return
                    await asyncio.sleep(2 * (attempt + 1))
            p = sounds_dir / v.rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            p.with_suffix(".json").write_text(json.dumps(v.body(), ensure_ascii=False, indent=1), encoding="utf-8")
            rep.made.append(v.rel)
            progress(f"[{len(rep.made)}/{len(todo)}] {v.label} {v.n}: {v.rel}")

    async def main() -> None:
        await asyncio.gather(*(one(v) for v in todo))

    asyncio.run(main())
    return rep


def target_file(registry, sound: str) -> str:
    """Файл кнопки: из реестра (эффект или атмосфера), для нового id — sfx/<id>.wav."""
    if sound in registry.effects and registry.effects[sound].file:
        return registry.effects[sound].file
    if sound in registry.music_states and registry.music_states[sound].file:
        return registry.music_states[sound].file
    return f"sfx/{sound}.wav"


def choose(registry, sounds_dir: Path, choice: str) -> str:
    """`knock=2` → sounds/variants/knock/2.mp3 → файл кнопки (wav через ffmpeg)."""
    sound, _, n = choice.partition("=")
    src = sounds_dir / "variants" / sound.strip() / f"{n.strip()}.mp3"
    if not src.exists():
        raise FileNotFoundError(f"нет варианта {src}")
    from .importsounds import convert  # та же обрезка тишины и громкость, что у import-sounds

    sid = sound.strip()
    dst = sounds_dir / target_file(registry, sid)
    channel = (registry.effects[sid].channel if sid in registry.effects
               else registry.music_states[sid].channel if sid in registry.music_states else "sfx")
    convert(src, dst, channel)
    return str(dst.relative_to(sounds_dir))
