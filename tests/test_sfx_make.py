"""Варианты эффектов ElevenLabs: разбор запросов, запись (без сети), выбор на кнопку."""
import shutil
from pathlib import Path

import pytest

from soundmaster import sfx_make
from soundmaster.registry import load_registry

ROOT = Path(__file__).resolve().parents[1]


def test_prompts_cover_registry_and_are_dry():
    vs = sfx_make.load_prompts(ROOT / "config/sfx_prompts.yaml")
    reg = load_registry(ROOT / "config/registry.yaml")
    sounds = {v.sound for v in vs}
    assert set(reg.effects) <= sounds  # у каждой кнопки эффекта есть запросы
    amb = [v for v in vs if v.kind == "ambience"]
    assert amb and all(v.loop and v.seconds == 30 and "no music" in v.text for v in amb)
    assert {"restaurant", "restaurant_outside", "rain"} <= {v.sound for v in amb}
    fx = [v for v in vs if v.kind == "effect"]
    assert all(not v.loop and v.seconds <= 5 and "dry" in v.text for v in fx)
    assert [f"{v.sound}/{v.n}" for v in sfx_make.select(vs, "knock/2, rain")] == ["knock/2", "rain/1", "rain/2", "rain/3"]
    with pytest.raises(KeyError):
        sfx_make.select(vs, "nope")


def test_make_and_choose(tmp_path):
    vs = sfx_make.select(sfx_make.load_prompts(ROOT / "config/sfx_prompts.yaml"), "knock")
    calls = []

    async def fake(v, key):
        calls.append(v.body())
        return b"ID3fake"

    rep = sfx_make.make_sfx(tmp_path, vs, record=fake, progress=lambda s: None)
    assert len(rep.made) == len(vs) and (tmp_path / "variants/knock/1.json").exists()
    assert "loop" not in calls[0] and calls[0]["duration_seconds"] == 2.5
    again = sfx_make.make_sfx(tmp_path, vs, record=fake, progress=lambda s: None)
    assert len(again.skipped) == len(vs) and not again.made

    async def fatal(v, key):
        raise sfx_make.SfxFatal("401")

    bad = sfx_make.make_sfx(tmp_path, vs, record=fatal, force=True, progress=lambda s: None)
    assert len(bad.errors) == len(vs)

    reg = load_registry(ROOT / "config/registry.yaml")
    assert sfx_make.target_file(reg, "knock") == "sfx/knock.wav"
    assert sfx_make.target_file(reg, "rain") == "ambience/rain.wav"
    assert sfx_make.target_file(reg, "phone_mobile") == "sfx/phone_mobile.wav"
    if shutil.which("ffmpeg") is None:
        pytest.skip("нет ffmpeg")
    import subprocess
    src = tmp_path / "variants/knock/2.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=0.3", str(src)], check=True)
    assert sfx_make.choose(reg, tmp_path, "knock=2") == "sfx/knock.wav"
    assert (tmp_path / "sfx/knock.wav").stat().st_size > 1000
