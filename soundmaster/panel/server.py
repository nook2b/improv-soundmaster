"""Пульт техника: веб-страница на localhost + WebSocket. Работает без интернета."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

from ..app import App
from .camview import camera_view

STATIC = Path(__file__).parent / "static"
SEND_TIMEOUT = 1.0  # медленный клиент дольше этого — отключаем, цикл пульта его не ждёт


def handle_command(app: App, msg: dict[str, Any]) -> dict[str, Any] | None:
    c = app.controller
    cmd = msg.get("cmd")
    if cmd == "play":
        d = c.manual_play(msg["effect"])
        return {"result": d.result, "blocked_by": d.blocked_by, "effect": d.effect}
    if cmd == "stop_effect":
        c.manual_stop(msg["effect"])
    elif cmd == "music":
        return {"result": c.manual_music(msg.get("state"))}
    elif cmd == "pool":
        return {"result": c.manual_pool(str(msg["genre"]))}
    elif cmd == "release_music":
        return {"result": "released" if c.release_music() else "nothing_to_release"}
    elif cmd == "stop_channel":
        c.manual_stop_channel("ambience" if msg.get("channel") == "ambience" else "music")
    elif cmd == "confirm":
        d = c.confirm(int(msg["id"]))
        return {"result": d.result, "blocked_by": d.blocked_by}
    elif cmd == "confirm_kind":
        # Отдельная клавиша на каждый тип подсказки: подтверждается самая свежая подсказка этого типа.
        kinds = {"music", "music_style"} if msg["kind"] == "music" else {msg["kind"]}
        items = [s for s in c.state.suggestions.values() if s.kind in kinds]
        if items:
            d = c.confirm(max(items, key=lambda s: s.t_created).id)
            return {"result": d.result, "blocked_by": d.blocked_by}
    elif cmd == "dismiss":
        c.dismiss(int(msg["id"]))
    elif cmd == "undo_scene_cut":
        d = c.undo_scene_cut()
        return {"result": d.result, "blocked_by": d.blocked_by}
    elif cmd == "new_scene":
        c.new_scene(msg.get("hint", ""), keep_music=bool(msg.get("keep_music", False)))
    elif cmd == "automation":
        c.set_automation(bool(msg["enabled"]))
    elif cmd == "effects_auto":
        c.set_effects_auto(bool(msg["enabled"]))
    elif cmd == "stop_ai":
        c.stop_ai_sound()
    elif cmd == "stop_all":
        c.stop_all()
    elif cmd == "generator":
        app.music.set_generator_enabled(bool(msg["enabled"]))
    elif cmd == "set_mode":
        c.set_mode(msg["effect"], msg["mode"])
    elif cmd == "fire":
        d = c.fire("operator")
        return {"result": d.result, "effect": d.effect, "blocked_by": d.blocked_by}
    elif cmd == "disarm":
        if c.state.armed:
            c._disarm("operator")
    elif cmd == "brain":
        if app.scheduler:
            app.scheduler.enabled = bool(msg["enabled"])
            app.journal.write("operator", action="brain_enabled", enabled=app.scheduler.enabled)
    elif cmd == "camera_view":
        return {"result": app.set_camera_view(float(msg["zoom"]), float(msg["cx"]), float(msg["cy"]))}
    elif cmd == "scene_cut_mode":
        return {"result": c.set_scene_cut_mode(str(msg["mode"]))}  # неизвестный режим → ошибка на пульт
    elif cmd == "scene_cast_mode":
        return {"result": c.set_scene_cast_mode(str(msg["mode"]))}
    elif cmd == "stage_bounds":
        # граница сцены: линии кулис (x вверху и внизу кадра) и передний край (y слева и справа; 1 — нет)
        return {"result": app.set_stage_bounds({k: msg.get(k) for k in ("left", "right", "front", "floor")})}
    elif cmd == "mark":
        # Отметка техника «здесь было событие» — черновик эталонной дорожки для разметки.
        app.journal.write("mark", label=msg.get("label", ""), scene_id=c.state.scene_id)
    else:
        return {"error": f"неизвестная команда {cmd}"}
    return None


def make_web_app(app: App) -> web.Application:
    clients: set[web.WebSocketResponse] = set()

    async def index(_req: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC / "index.html")

    async def library(_req: web.Request) -> web.Response:
        return web.json_response(app.describe_library())

    async def camera(_req: web.Request) -> web.Response:
        img = camera_view(app.listener)
        if img is None:
            return web.Response(status=404, text="камера не включена или ещё нет кадров")
        return web.Response(body=img, content_type="image/png", headers={"Cache-Control": "no-store"})

    async def launch_get(_req: web.Request) -> web.Response:
        """Настройки запуска: что найдено на компьютере (камеры, звук) и что выбрано."""
        from ..launch import load_launch, options

        opts = await asyncio.to_thread(options, app.cfg)
        return web.json_response({"options": opts, "current": app.launch, "saved": load_launch(app.cfg),
                                  "can_restart": bool(app.restart_command), "recording": app.recording})

    async def launch_post(req: web.Request) -> web.Response:
        """Сохранить выбор с пульта и (по желанию) перезапуститься с ним."""
        from ..launch import save_launch

        body = await req.json()
        try:
            saved = save_launch(app.cfg, body.get("settings") or {})
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        app.journal.write("operator", action="launch_saved", **saved)
        restarting = bool(body.get("restart") and app.restart_command)
        if restarting:
            asyncio.get_running_loop().call_later(0.5, app.restart)  # сначала ответ пульту, потом перезапуск
        return web.json_response({"ok": True, "saved": saved, "restarting": restarting})

    # ---- режим просмотра и запуск всего с пульта ----
    async def power_get(_req: web.Request) -> web.Response:
        import os

        return web.json_response({"standby": app.standby, "agent": os.environ.get("SOUNDMASTER_AGENT") == "1"})

    async def power_post(req: web.Request) -> web.Response:
        """{on: true} — «Запустить звукаря» (из просмотра); {on: false} — выключить всё, оставить пульт."""
        on = bool((await req.json()).get("on"))
        loop = asyncio.get_running_loop()
        if on:
            how = app.power_on()
            if how == "restart" and app.restart_command:
                loop.call_later(0.5, app.restart, app.restart_command)
            return web.json_response({"ok": True, "how": how})
        if app.standby or not app.standby_command:
            return web.json_response({"ok": True, "how": "already_off"})
        app.journal.write("operator", action="power_off")
        loop.call_later(0.5, app.restart, app.standby_command)
        return web.json_response({"ok": True, "how": "restart"})

    async def power_handover(_req: web.Request) -> web.Response:
        """Ярлык запускает полную программу: пульт в режиме просмотра освобождает порт и выходит."""
        import os

        if not app.standby:
            return web.json_response({"error": "звукарь уже запущен"}, status=409)

        def leave() -> None:
            try:
                app.stop()
            finally:
                os._exit(0)  # код 0: автозапуск не поднимает пульт снова, пока работает звукарь

        asyncio.get_running_loop().call_later(0.2, leave)
        return web.json_response({"ok": True})

    # ---- записи запусков (вкладка «Журнал»): список, просмотр, папка, удаление ----
    def rec_root() -> Path:
        return app.run_dir.parent

    async def recordings_list(_req: web.Request) -> web.Response:
        from ..recordings import list_runs

        runs = await asyncio.to_thread(list_runs, rec_root(), app.run_dir.name)
        return web.json_response({"runs": runs})

    async def recording_file(req: web.Request) -> web.StreamResponse:
        from ..recordings import browser_playable, run_file

        try:
            f = run_file(rec_root(), req.match_info["run"], req.match_info["name"])
            if req.match_info["run"] != app.run_dir.name:  # идущую запись камеры не перепаковываем на ходу
                f = await asyncio.to_thread(browser_playable, f)
        except (ValueError, FileNotFoundError) as e:
            return web.Response(status=404, text=str(e))
        except Exception as e:  # noqa: BLE001 — например, нет ffmpeg: понятный ответ, пульт работает
            return web.Response(status=500, text=f"не получилось открыть: {type(e).__name__}: {e}")
        return web.FileResponse(f)

    async def recording_action(req: web.Request) -> web.Response:
        from ..recordings import delete_run, reveal, run_dir

        run, action = req.match_info["run"], req.match_info["action"]
        try:
            if action == "delete":
                await asyncio.to_thread(delete_run, rec_root(), run, app.run_dir.name)
                app.journal.write("operator", action="recording_deleted", run=run)
            elif action == "open":
                reveal(run_dir(rec_root(), run))
            else:
                return web.json_response({"error": "нет такого действия"}, status=400)
        except (ValueError, FileNotFoundError, OSError) as e:
            return web.json_response({"error": str(e)}, status=400)
        return web.json_response({"ok": True})

    async def ws_handler(req: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=5)
        await ws.prepare(req)
        clients.add(ws)
        try:
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    continue
                try:
                    msg = json.loads(m.data)
                    if msg.get("cmd") == "recording":
                        # запись вкл/выкл: камера перезапускается (до ~5 с) — не в цикле пульта
                        on = bool(msg.get("enabled"))
                        await asyncio.to_thread(app.set_recording, on)
                        reply = {"result": "recording_on" if app.recording else "recording_off"}
                    else:
                        reply = handle_command(app, msg)
                except Exception as e:  # noqa: BLE001 — ошибку показать на пульте, сервер не ронять
                    reply = {"error": f"{type(e).__name__}: {e}"}
                if reply:
                    await ws.send_json({"type": "reply", **reply})
                await ws.send_json({"type": "state", **app.status()})
        finally:
            clients.discard(ws)
        return ws

    sending: dict[web.WebSocketResponse, asyncio.Task] = {}

    async def send_one(ws: web.WebSocketResponse, data: str) -> None:
        try:
            await asyncio.wait_for(ws.send_str(data), SEND_TIMEOUT)
        except Exception:  # noqa: BLE001 — оборванный или зависший клиент: отключаем, остальные работают
            clients.discard(ws)
            if not ws.closed:
                asyncio.get_running_loop().create_task(ws.close())
        finally:
            sending.pop(ws, None)

    def broadcast(data: str) -> None:
        """Состояние всем клиентам в отдельных задачах: tick не ждёт сокеты и не падает от них."""
        for ws in list(clients):
            if ws.closed:
                clients.discard(ws)
            elif ws not in sending:  # предыдущее ещё не ушло — это состояние пропускаем
                sending[ws] = asyncio.create_task(send_one(ws, data))

    async def ticker(_web_app: web.Application):
        async def loop():
            n = 0
            while True:
                try:
                    app.controller.tick()
                except Exception as e:  # noqa: BLE001 — цикл пульта не должен умирать
                    app.journal.write("error", where="tick", error=f"{type(e).__name__}: {e}")
                n += 1
                if n % 4 == 0 and clients:
                    try:
                        state = json.dumps({"type": "state", **app.status()}, ensure_ascii=False)
                    except Exception as e:  # noqa: BLE001 — без состояния пульт поживёт, tick — нет
                        app.journal.write("error", where="status", error=f"{type(e).__name__}: {e}")
                    else:
                        broadcast(state)
                await asyncio.sleep(0.05)

        task = asyncio.create_task(loop())
        bg = app.attach_loop(asyncio.get_running_loop())
        yield
        task.cancel()
        for t in list(sending.values()):
            t.cancel()
        for t in bg:
            t.cancel()
        await app.detach_loop()

    web_app = web.Application()
    web_app.router.add_get("/", index)
    web_app.router.add_get("/library", library)
    web_app.router.add_get("/camera.png", camera)
    web_app.router.add_get("/api/launch", launch_get)
    web_app.router.add_post("/api/launch", launch_post)
    web_app.router.add_get("/ws", ws_handler)
    web_app.router.add_get("/api/power", power_get)
    web_app.router.add_post("/api/power", power_post)
    web_app.router.add_post("/api/power/handover", power_handover)
    web_app.router.add_get("/api/recordings", recordings_list)
    web_app.router.add_get("/rec/{run}/{name}", recording_file)
    web_app.router.add_post("/api/recordings/{run}/{action}", recording_action)
    web_app.router.add_static("/static", STATIC)
    web_app.cleanup_ctx.append(ticker)
    return web_app


def run_panel(app: App, host: str, port: int) -> None:
    app.start()
    try:
        web.run_app(make_web_app(app), host=host, port=port, print=lambda *_: None)
    finally:
        app.stop()
