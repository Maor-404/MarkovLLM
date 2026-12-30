"""Public tunnel manager: free cloudflared Quick Tunnel with optional pyngrok fallback."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("markovbase.tunnel")

TRYCLOUDFLARE_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)
CLOUDFLARED_DEB_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb"
)
CLOUDFLARED_BIN_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)


@dataclass
class TunnelInfo:
    provider: str  # "cloudflared" | "ngrok" | "local_only"
    public_url: Optional[str]
    error: str = ""


def ensure_cloudflared_binary(install_dir: str | Path = ".") -> Optional[str]:
    """Locate or download the cloudflared Linux amd64 binary (no account required)."""
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    target = Path(install_dir) / "cloudflared"
    if target.exists() and os.access(target, os.X_OK):
        return str(target.resolve())

    try:
        logger.info("Downloading cloudflared binary from GitHub Releases...")
        urllib.request.urlretrieve(CLOUDFLARED_BIN_URL, str(target))
        os.chmod(str(target), 0o755)
        return str(target.resolve())
    except Exception as exc:
        logger.warning("Direct cloudflared download failed: %s", exc)
        return None


class TunnelManager:
    """Manage a free cloudflared Quick Tunnel (or optional pyngrok fallback)."""

    def __init__(self, port: int = 8000, ngrok_auth_token: Optional[str] = None) -> None:
        self.port = port
        self.ngrok_auth_token = ngrok_auth_token
        self._proc: Optional[subprocess.Popen[str]] = None
        self._ngrok_tunnel: object = None
        self.info = TunnelInfo(provider="local_only", public_url=None)
        self._log_lines: list[str] = []

    def start(self, timeout_sec: float = 35.0) -> TunnelInfo:
        """Start cloudflared Quick Tunnel first, then fall back to pyngrok if configured."""
        info = self._start_cloudflared(timeout_sec=timeout_sec)
        if info.public_url:
            self.info = info
            return info

        if self.ngrok_auth_token:
            logger.info("cloudflared unavailable (%s); trying pyngrok fallback...", info.error)
            ng_info = self._start_ngrok()
            if ng_info.public_url:
                self.info = ng_info
                return ng_info
            self.info = TunnelInfo(
                provider="local_only",
                public_url=None,
                error=f"cloudflared={info.error}; ngrok={ng_info.error}",
            )
            return self.info

        self.info = info
        return info

    def _start_cloudflared(self, timeout_sec: float) -> TunnelInfo:
        binary = ensure_cloudflared_binary()
        if not binary:
            return TunnelInfo(
                provider="local_only",
                public_url=None,
                error="cloudflared binary not found or download failed",
            )

        cmd = [binary, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            return TunnelInfo(provider="local_only", public_url=None, error=str(exc))

        found_url: list[Optional[str]] = [None]
        event = threading.Event()

        def _reader() -> None:
            if self._proc is None or self._proc.stdout is None:
                return
            for line in self._proc.stdout:
                self._log_lines.append(line.rstrip())
                if len(self._log_lines) > 100:
                    self._log_lines.pop(0)
                match = TRYCLOUDFLARE_RE.search(line)
                if match and not found_url[0]:
                    found_url[0] = match.group(0)
                    event.set()

        t = threading.Thread(target=_reader, daemon=True, name="cloudflared-log-reader")
        t.start()
        event.wait(timeout=timeout_sec)

        if found_url[0]:
            return TunnelInfo(provider="cloudflared", public_url=found_url[0])

        self.stop()
        return TunnelInfo(
            provider="local_only",
            public_url=None,
            error="Timed out waiting for trycloudflare.com URL",
        )

    def _start_ngrok(self) -> TunnelInfo:
        try:
            from pyngrok import ngrok  # type: ignore[import-not-found]

            ngrok.set_auth_token(self.ngrok_auth_token)
            tunnel = ngrok.connect(self.port, bind_tls=True)
            self._ngrok_tunnel = tunnel
            return TunnelInfo(provider="ngrok", public_url=tunnel.public_url)
        except Exception as exc:
            return TunnelInfo(provider="local_only", public_url=None, error=str(exc))

    def stop(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                self._proc = None

        if self._ngrok_tunnel is not None:
            try:
                from pyngrok import ngrok  # type: ignore[import-not-found]

                ngrok.disconnect(self._ngrok_tunnel.public_url)  # type: ignore[attr-defined]
            except Exception:
                pass
            finally:
                self._ngrok_tunnel = None
