"""Öznur_ai yerel arayüz sunucusu. Yalnızca standart kütüphane + mevcut model."""
from __future__ import annotations

import json
import os
import platform
import secrets
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
UI = ROOT / "ui" / "index.html"
CKPT = ROOT / "checkpoints" / "genesis_bi_v1.npz"
META = ROOT / "checkpoints" / "genesis_bi_v1.npz.json"
TOKEN_FILE = ROOT / ".admin_token"
START = time.time()
SESSIONS: set[str] = set()
LOGS: list[dict] = []
LOCK = threading.Lock()
_MODEL = None


def get_token() -> str:
    env = os.environ.get("OZNUR_ADMIN_TOKEN", "").strip()
    if env:
        return env
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    token = secrets.token_urlsafe(18)
    TOKEN_FILE.write_text(token + "\n", encoding="utf-8")
    try:
        TOKEN_FILE.chmod(0o600)
    except OSError:
        pass
    return token


ADMIN_TOKEN = get_token()


def log(action: str, status: str, detail: str = "") -> None:
    with LOCK:
        LOGS.append({"ts": time.time(), "action": action, "status": status, "detail": detail})
        del LOGS[:-300]


def model():
    global _MODEL
    if _MODEL is None:
        import chat_genesis
        _MODEL = chat_genesis
    return _MODEL


def titan_status() -> dict:
    if not CKPT.exists():
        return {"configured": False, "message": "Checkpoint yok."}
    try:
        import numpy as np
        data = np.load(CKPT)
        params = int(sum(v.size for v in data.values()))
        meta = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}
        history = meta.get("history", [])
        return {
            "configured": True,
            "parameters": params,
            "steps": meta.get("steps", 0),
            "vocab_size": meta.get("vocab_size", 0),
            "block_size": 16,
            "history": history[-12:],
            "model": "GENESIS-BI v0.1.1",
            "note": "Deneysel; 527 train tokeni ile egitildi.",
        }
    except Exception as exc:
        return {"configured": False, "message": f"Checkpoint okunamadi: {exc}"}


def generate(prompt: str, n: int = 32, temp: float = 0.8) -> str:
    return model().generate(prompt, n=max(1, min(n, 80)), temp=max(0.1, min(temp, 1.5)))


class Handler(BaseHTTPRequestHandler):
    server_version = "OznurUI/0.2"

    def send_json(self, data: dict, code: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def send_html(self) -> None:
        raw = UI.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def body(self) -> dict:
        size = int(self.headers.get("Content-Length", "0"))
        if size <= 0 or size > 16384:
            return {}
        try:
            return json.loads(self.rfile.read(size).decode("utf-8"))
        except Exception:
            return {}

    def auth(self) -> bool:
        head = self.headers.get("Authorization", "")
        return head.startswith("Bearer ") and head[7:] in SESSIONS

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/admin", "/index.html"):
            if not UI.exists():
                self.send_json({"success": False, "error": {"message": "ui/index.html yok"}}, 500)
            else:
                self.send_html()
            return
        if path == "/api/health":
            self.send_json({
                "success": True, "status": "ok", "uptime_s": round(time.time() - START, 1),
                "engines": 1, "proofs": 0, "sse_clients": 0,
                "model_configured": False, "model_name": "GENESIS-BI (yerel)",
                "load": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else "n/a",
                "memory_mb": 0,
            })
            return
        if path == "/api/assistant/status":
            st = titan_status()
            self.send_json({"success": True, "model": {"configured": False}, "titan": st})
            return
        if path == "/api/titan/status":
            self.send_json({"success": True, **titan_status()})
            return
        if path == "/api/models":
            self.send_json({"success": True, "models": [], "status": {"configured": False}})
            return
        if path == "/api/engines":
            self.send_json({"success": True, "engines": [
                {"name": "GENESIS-BI", "engine_id": "genesis-bi", "version": "0.1.1"},
                {"name": "TITAN Native", "engine_id": "titan", "version": "0.1.0"},
            ]})
            return
        if path == "/api/proofs":
            self.send_json({"success": True, "proofs": []})
            return
        if path == "/api/admin/dashboard":
            if not self.auth():
                self.send_json({"success": False, "error": {"message": "Yetkisiz"}}, 401)
                return
            st = titan_status()
            self.send_json({"success": True, "dashboard": {
                "uptime_s": time.time() - START, "engines": 2, "proofs": 0,
                "sse_clients": 0, "model_configured": False,
                "model_name": "GENESIS-BI yerel", "load": "n/a",
                "memory_mb": 0, "titan": st,
            }})
            return
        if path == "/api/admin/logs":
            if not self.auth():
                self.send_json({"success": False, "error": {"message": "Yetkisiz"}}, 401)
                return
            self.send_json({"success": True, "logs": LOGS[-100:]})
            return
        if path == "/api/admin/system":
            if not self.auth():
                self.send_json({"success": False, "error": {"message": "Yetkisiz"}}, 401)
                return
            usage = shutil.disk_usage(ROOT)
            self.send_json({"success": True, "system": {
                "platform": platform.platform(), "python": platform.python_version(),
                "cwd": str(ROOT), "disk_free_mb": round(usage.free / 1048576),
                "checkpoint_mb": round(CKPT.stat().st_size / 1048576, 2) if CKPT.exists() else 0,
                "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(START)),
            }})
            return
        self.send_json({"success": False, "error": {"message": "Bulunamadi"}}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        data = self.body()
        if path == "/api/admin/login":
            if secrets.compare_digest(str(data.get("token", "")), ADMIN_TOKEN):
                session = secrets.token_urlsafe(32)
                SESSIONS.add(session)
                log("admin_login", "OK")
                self.send_json({"success": True, "session": session})
            else:
                log("admin_login", "FAIL")
                self.send_json({"success": False, "error": {"message": "Gecersiz token"}}, 401)
            return
        if path == "/api/titan/generate":
            prompt = str(data.get("prompt", "")).strip()[:240]
            if not prompt:
                self.send_json({"success": False, "error": {"message": "Prompt bos"}}, 400)
                return
            t0 = time.time()
            try:
                out = generate(prompt, int(data.get("max_new_tokens", 32)), float(data.get("temperature", 0.8)))
                self.send_json({"success": True, "output": out, "model": "GENESIS-BI v0.1.1",
                                "latency_ms": int((time.time() - t0) * 1000)})
            except Exception as exc:
                self.send_json({"success": False, "error": {"message": str(exc)}}, 500)
            return
        if path == "/api/assistant/chat":
            message = str(data.get("message", "")).strip()[:1000]
            if not message:
                self.send_json({"success": False, "error": {"message": "Mesaj bos"}}, 400)
                return
            try:
                out = generate(message, 40, 0.8)
                self.send_json({
                    "success": True, "content": out, "kind": "titan-deneysel",
                    "model": "GENESIS-BI v0.1.1",
                    "verification": {"status": "NOT_APPLICABLE"},
                })
            except Exception as exc:
                self.send_json({"success": False, "error": {"message": str(exc)}}, 500)
            return
        self.send_json({"success": False, "error": {"message": "Bulunamadi"}}, 404)

    def log_message(self, fmt: str, *args) -> None:
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    log("server_start", "OK", f"port={port}")
    print(f"OZNUR_AI: http://127.0.0.1:{port}", flush=True)
    print(f"ADMIN TOKEN: {ADMIN_TOKEN}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
