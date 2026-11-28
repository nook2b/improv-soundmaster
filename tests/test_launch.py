"""Настройки запуска с пульта (soundmaster/launch.py): камеры, профили, сохранение, приоритет флагов."""

import asyncio
import json
from pathlib import Path

import pytest

from soundmaster.app import load_show_config
from soundmaster.launch import check_launch, input_profiles, load_launch, merge, parse_cameras, save_launch

ROOT = Path(__file__).resolve().parent.parent

MAC = """[AVFoundation indev @ 0xc05400180] AVFoundation video devices:
[AVFoundation indev @ 0xc05400180] [0] Logitech BRIO
[AVFoundation indev @ 0xc05400180] [1] FaceTime HD Camera
[AVFoundation indev @ 0xc05400180] [2] Камера (iPhone (nook2b))
[AVFoundation indev @ 0xc05400180] [4] Capture screen 0
[AVFoundation indev @ 0xc05400180] AVFoundation audio devices:
[AVFoundation indev @ 0xc05400180] [0] Logitech BRIO
[AVFoundation indev @ 0xc05400180] [2] MacBook Pro Microphone
"""
WIN = '''[dshow @ 000001] "Logitech BRIO" (video)
[dshow @ 000001]   Alternative name "@device_pnp_..."
[dshow @ 000001] "Microphone (Logitech BRIO)" (audio)
'''


def test_parse_cameras_mac_and_windows():
    assert parse_cameras(MAC) == ["Logitech BRIO", "FaceTime HD Camera", "Камера (iPhone (nook2b))"]
    assert parse_cameras(WIN) == ["Logitech BRIO"]


def cfg_in(tmp_path):
    (tmp_path / "inputs").mkdir()
    for p in (ROOT / "config" / "inputs").glob("*.yaml"):
        (tmp_path / "inputs" / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "show.yaml").write_text("input_profile: inputs/mac-mic.yaml\n", encoding="utf-8")
    return load_show_config(tmp_path / "show.yaml")


def test_save_load_validate_and_flags_win(tmp_path):
    cfg = cfg_in(tmp_path)
    assert load_launch(cfg) == {}
    saved = save_launch(cfg, {"camera": "Logitech BRIO", "input": "brio-mic", "asr": "mlx", "music": "pool",
                              "output": "", "unknown": "x"})
    assert saved == {"camera": "Logitech BRIO", "input": "brio-mic", "asr": "mlx", "music": "pool"}
    assert load_launch(cfg) == saved
    for bad in ({"asr": "magic"}, {"input": "нет-такого"}, {"camera": "a\nb"}, {"record": "maybe"}):
        with pytest.raises(ValueError):
            check_launch(cfg, bad)
    eff = merge(load_launch(cfg), {"camera": "0", "asr": None})
    assert eff["camera"] == "0" and eff["asr"] == "mlx" and eff["input"] == "brio-mic"  # флаг главнее, остальное — с пульта
    assert save_launch(cfg, {"record": "off"}) == {"record": "off"}  # запись выключена с пульта
    names = {p["id"]: p["name"] for p in input_profiles(cfg)}
    assert names["brio-mic"].startswith("Микрофоны веб-камеры Logitech Brio")


def test_panel_launch_endpoints(tmp_path, monkeypatch):
    """Пульт: списки и выбор; сохранение — в launch.json и журнал; неверный выбор — понятная ошибка."""
    from aiohttp.test_utils import TestClient, TestServer

    from soundmaster import launch
    from soundmaster.panel.server import make_web_app
    from tests.test_app_panel import make_app

    monkeypatch.setattr(launch, "cameras", lambda: ["Logitech BRIO"])
    app = make_app(tmp_path)
    for p in (ROOT / "config" / "inputs").glob("*.yaml"):  # заготовка кладёт только recorder
        (tmp_path / "inputs" / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    app.launch = {"input": "recorder"}

    async def go():
        async with TestClient(TestServer(make_web_app(app))) as c:
            got = await (await c.get("/api/launch")).json()
            ok = await c.post("/api/launch", json={"settings": {"camera": "Logitech BRIO", "input": "brio-mic"},
                                                   "restart": True})
            bad = await c.post("/api/launch", json={"settings": {"brain": "skynet"}})
            return got, ok.status, await ok.json(), bad.status
    got, status, ok, bad = asyncio.run(go())
    assert got["options"]["cameras"] == ["Logitech BRIO"] and got["current"] == {"input": "recorder"}
    assert any(p["id"] == "brio-mic" for p in got["options"]["inputs"])
    assert status == 200 and ok["saved"]["camera"] == "Logitech BRIO" and ok["restarting"] is False  # перезапуск — только из run
    assert bad == 400
    assert json.loads((tmp_path / "launch.json").read_text(encoding="utf-8"))["input"] == "brio-mic"
    app.journal.close()
    rows = [json.loads(x) for x in (app.run_dir / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(r.get("action") == "launch_saved" for r in rows)


def test_camera_off_from_panel(tmp_path):
    from soundmaster.app import apply_run_overrides

    cfg = cfg_in(tmp_path)
    cfg.raw["video"] = {"enabled": True, "camera": "0"}
    apply_run_overrides(cfg, camera="off")
    assert cfg.raw["video"]["enabled"] is False
