"""FastAPI backend with bounded GPU queue, WebSockets (~100 users), and strict privacy headers."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional, Set

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from .config import MarkovBaseConfig
from .database import MarkovDatabase
from .markov import MarkovEngine
from .models import HelperEngine, StudentEngine
from .router import HybridRouter
from .security import extract_client_ip, hash_client_ip, is_valid_session_id

logger = logging.getLogger("markovbase.server")


class ConnectionManager:
    """Tracks up to ~150 active WebSocket connections and broadcasts public aggregate stats only.

    Maintains an owner-only anonymous presence table (NO raw IPs) for the Colab/terminal TUI.
    """

    def __init__(self, max_connections: int = 150) -> None:
        self.max_connections = max_connections
        self._connections: Set[WebSocket] = set()
        self._visitors: Dict[WebSocket, Dict[str, Any]] = {}
        self._visitor_seq = 0
        self._lock = asyncio.Lock()

    @property
    def active_count(self) -> int:
        return len(self._connections)

    async def connect(self, ws: WebSocket) -> bool:
        async with self._lock:
            if len(self._connections) >= self.max_connections:
                return False
            await ws.accept()
            self._visitor_seq += 1
            now = time.time()
            self._connections.add(ws)
            self._visitors[ws] = {
                "visitor_tag": f"visitor-{self._visitor_seq:02d}",
                "session_id": "",
                "session_short": "pending…",
                "ip_hash_short": "—",
                "connected_at": now,
                "last_active": now,
                "messages_sent": 0,
                "opt_in_learn": True,
                "status": "ONLINE",
            }
            return True

    async def update_visitor(
        self,
        ws: WebSocket,
        *,
        session_id: Optional[str] = None,
        ip_hash: Optional[str] = None,
        status: Optional[str] = None,
        opt_in_learn: Optional[bool] = None,
        increment_messages: bool = False,
    ) -> None:
        async with self._lock:
            info = self._visitors.get(ws)
            if info is None:
                return
            info["last_active"] = time.time()
            if session_id is not None:
                info["session_id"] = session_id
                info["session_short"] = (session_id[:10] + "…") if len(session_id) > 10 else session_id
            if ip_hash is not None:
                info["ip_hash_short"] = ip_hash[:8] + "…"
            if status is not None:
                info["status"] = status
            if opt_in_learn is not None:
                info["opt_in_learn"] = bool(opt_in_learn)
            if increment_messages:
                info["messages_sent"] = int(info["messages_sent"]) + 1

    def get_connected_visitors(self) -> list[Dict[str, Any]]:
        """Return snapshot of currently connected anonymous visitors (owner-only TUI)."""
        now = time.time()
        rows: list[Dict[str, Any]] = []
        for info in list(self._visitors.values()):
            rows.append(
                {
                    "visitor_tag": info["visitor_tag"],
                    "session_short": info["session_short"],
                    "ip_hash_short": info["ip_hash_short"],
                    "connected_sec": max(0, int(now - info["connected_at"])),
                    "idle_sec": max(0, int(now - info["last_active"])),
                    "messages_sent": int(info["messages_sent"]),
                    "opt_in_learn": bool(info["opt_in_learn"]),
                    "status": info["status"],
                }
            )
        rows.sort(key=lambda r: r["idle_sec"])
        return rows

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(ws)
            self._visitors.pop(ws, None)

    async def send_json(self, ws: WebSocket, payload: Dict[str, Any]) -> bool:
        try:
            await ws.send_json(payload)
            return True
        except Exception:
            await self.disconnect(ws)
            return False

    async def broadcast_stats(self, stats: Dict[str, Any]) -> None:
        """Broadcast ONLY public aggregate stats—never private chats or user IDs."""
        message = {"type": "stats", "stats": stats}
        async with self._lock:
            targets = list(self._connections)
        if not targets:
            return

        stale: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        if stale:
            async with self._lock:
                for ws in stale:
                    self._connections.discard(ws)
                    self._visitors.pop(ws, None)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Apply baseline security headers without breaking single-file inline UI."""

    async def dispatch(self, request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self' ws: wss:; img-src 'self' data:; base-uri 'none'; form-action 'self'; "
            "frame-ancestors 'self' https://colab.research.google.com https://*.googleusercontent.com",
        )
        return response


def _load_default_html() -> str:
    """Load web/index.html relative to repo root, or return a safe minimal fallback."""
    candidates = [
        Path(__file__).resolve().parents[2] / "web" / "index.html",
        Path("web/index.html"),
    ]
    for path in candidates:
        if path.exists():
            return path.read_text(encoding="utf-8")
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>MarkovBase</title></head>"
        "<body style='background:#1F1F1F;color:#EEEEEE;font-family:monospace;padding:2rem'>"
        "<h1>MarkovBase</h1><p>Frontend HTML missing (expected web/index.html).</p></body></html>"
    )


def create_app(
    config: Optional[MarkovBaseConfig] = None,
    db: Optional[MarkovDatabase] = None,
    markov: Optional[MarkovEngine] = None,
    student: Optional[StudentEngine] = None,
    helper: Optional[HelperEngine] = None,
    html_content: Optional[str] = None,
    seed_on_startup: bool = True,
) -> FastAPI:
    """Factory creating a fully wired MarkovBase FastAPI application."""
    cfg = config or MarkovBaseConfig()
    database = db or MarkovDatabase(cfg.db_path)
    if seed_on_startup:
        from .config import STARTER_SEED_PAIRS

        if cfg.seed_mode == "empty":
            database.seed_starter_pairs([])
        elif cfg.seed_mode == "minimal":
            database.seed_starter_pairs(STARTER_SEED_PAIRS[:3])
        else:
            database.seed_starter_pairs()

    mk_engine = markov or MarkovEngine(
        database,
        confidence_threshold=cfg.markov_confidence_threshold,
        min_transitions=cfg.markov_min_transitions,
        max_tokens=cfg.markov_max_tokens,
        max_chars=cfg.max_reply_chars,
    )
    st_engine = student or StudentEngine(cfg)
    hl_engine = helper or HelperEngine(cfg)
    ws_manager = ConnectionManager(max_connections=cfg.max_ws_connections)
    page_html = html_content if html_content is not None else _load_default_html()
    started_at = time.monotonic()

    last_broadcast_ts = [0.0]

    async def broadcast_stats_debounced(force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - last_broadcast_ts[0]) < 0.25:
            return
        last_broadcast_ts[0] = now
        await ws_manager.broadcast_stats(router.build_public_stats(ws_manager.active_count))

    router = HybridRouter(
        config=cfg,
        db=database,
        markov=mk_engine,
        student=st_engine,
        helper=hl_engine,
        on_stats_changed=lambda: broadcast_stats_debounced(force=False),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> Any:
        router.start_worker()
        try:
            yield
        finally:
            await router.stop_worker()

    app = FastAPI(
        title="MarkovBase (GlorifiedMarkov)",
        version="1.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(SecurityHeadersMiddleware)

    # Expose handles for notebook diagnostics/tests without exposing over HTTP
    app.state.config = cfg
    app.state.db = database
    app.state.markov = mk_engine
    app.state.student = st_engine
    app.state.helper = hl_engine
    app.state.router = router
    app.state.ws_manager = ws_manager

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=page_html, status_code=200)

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "uptime_sec": round(time.monotonic() - started_at, 1),
                "online_users": ws_manager.active_count,
                "queue_depth": router.queue_depth,
                "training_active": router.training_active,
                "models": {
                    "markov": "ready",
                    "student_loaded": st_engine.is_loaded,
                    "helper_loaded": hl_engine.is_loaded,
                    "student_model": st_engine.model_id,
                    "helper_model": hl_engine.model_id,
                },
                "limits": cfg.safe_public_summary(),
            }
        )

    @app.get("/stats")
    async def stats() -> JSONResponse:
        return JSONResponse(router.build_public_stats(ws_manager.active_count))

    @app.get("/api/history")
    async def history(
        session_id: str = Query(..., min_length=8, max_length=64),
        limit: int = Query(50, ge=1, le=100),
    ) -> JSONResponse:
        if not is_valid_session_id(session_id):
            raise HTTPException(status_code=400, detail="Invalid session_id format.")
        rows = await asyncio.to_thread(database.get_session_history, session_id, limit)
        return JSONResponse({"session_id": session_id, "messages": rows})

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        accepted = await ws_manager.connect(ws)
        if not accepted:
            await ws.close(code=1013, reason="Server busy (max connections reached)")
            return

        # Compute HMAC-hashed IP once; never store or broadcast raw IP
        raw_ip = extract_client_ip(
            dict(ws.headers),
            ws.client.host if ws.client else "unknown",
        )
        ip_hash = hash_client_ip(raw_ip, cfg.hmac_secret)
        query_sid = ws.query_params.get("session_id", "")
        session_id = query_sid if is_valid_session_id(query_sid) else f"sess_{uuid.uuid4().hex[:20]}"
        client_key = f"{session_id}:{ip_hash[:12]}"
        await ws_manager.update_visitor(ws, session_id=session_id, ip_hash=ip_hash, status="ONLINE")
        visitor_tag = "visitor"
        for v in ws_manager.get_connected_visitors():
            if v["session_short"] == ((session_id[:10] + "…") if len(session_id) > 10 else session_id):
                visitor_tag = v["visitor_tag"]
                break

        await ws_manager.send_json(
            ws,
            {
                "type": "welcome",
                "session_id": session_id,
                "stats": router.build_public_stats(ws_manager.active_count),
            },
        )
        await broadcast_stats_debounced(force=True)

        try:
            while True:
                raw_payload = await ws.receive_text()
                if len(raw_payload.encode("utf-8", errors="ignore")) > cfg.max_ws_payload_bytes:
                    await ws_manager.send_json(
                        ws,
                        {
                            "type": "error",
                            "error": "Payload too large (8 KB max).",
                        },
                    )
                    continue

                try:
                    data = json.loads(raw_payload)
                except json.JSONDecodeError:
                    await ws_manager.send_json(ws, {"type": "error", "error": "Invalid JSON payload."})
                    continue

                if not isinstance(data, dict):
                    await ws_manager.send_json(ws, {"type": "error", "error": "Payload must be a JSON object."})
                    continue

                msg_type = str(data.get("type", "chat")).lower()

                if msg_type == "ping":
                    await ws_manager.update_visitor(ws, status="ONLINE")
                    await ws_manager.send_json(ws, {"type": "pong", "ts": int(time.time())})
                    continue

                if msg_type == "clear_session":
                    # Rotate client's opaque session ID (keeps past DB records untouched for audit)
                    new_sid = data.get("new_session_id", "")
                    session_id = new_sid if is_valid_session_id(new_sid) else f"sess_{uuid.uuid4().hex[:20]}"
                    client_key = f"{session_id}:{ip_hash[:12]}"
                    await ws_manager.update_visitor(ws, session_id=session_id, status="ONLINE")
                    await ws_manager.send_json(ws, {"type": "session_cleared", "session_id": session_id})
                    continue

                if msg_type == "get_stats":
                    await ws_manager.send_json(
                        ws,
                        {"type": "stats", "stats": router.build_public_stats(ws_manager.active_count)},
                    )
                    continue

                if msg_type != "chat":
                    await ws_manager.send_json(ws, {"type": "error", "error": "Unsupported message type."})
                    continue

                user_text = data.get("message", "")
                opt_in = bool(data.get("opt_in_learn", True))
                client_req_id = str(data.get("request_id", ""))[:40]
                await ws_manager.update_visitor(
                    ws, status="CHATTING", opt_in_learn=opt_in, increment_messages=True
                )

                async def on_queue_update(pos: int, total: int, status_text: str) -> None:
                    await ws_manager.update_visitor(ws, status="QUEUED")
                    await ws_manager.send_json(
                        ws,
                        {
                            "type": "queue",
                            "request_id": client_req_id,
                            "position": pos,
                            "total": total,
                            "message": status_text,
                        },
                    )

                result = await router.handle_message(
                    session_id=session_id,
                    client_key=client_key,
                    ip_hash=ip_hash,
                    raw_message=user_text,
                    opt_in_learn=opt_in,
                    visitor_tag=visitor_tag,
                    on_queue_update=on_queue_update,
                )
                await ws_manager.update_visitor(ws, status="ONLINE")
                payload = result.to_ws_payload()
                payload["request_id"] = client_req_id
                await ws_manager.send_json(ws, payload)

        except WebSocketDisconnect:
            pass
        except Exception as exc:
            logger.debug("WebSocket session ended with exception: %s", exc)
        finally:
            await ws_manager.disconnect(ws)
            await broadcast_stats_debounced(force=True)

    return app
