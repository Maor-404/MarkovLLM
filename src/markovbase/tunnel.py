"""Public tunnel manager: hardened cloudflared (HTTP/2) with free SSH & pyngrok fallbacks."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("markovbase.tunnel")

# Strictly match generated quick-tunnel hostnames (never api/www/docs/admin pages)
TRYCLOUDFLARE_RE = re.compile(
    r"https://(?!api\.|www\.|developers\.)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.trycloudflare\.com\b",
    re.IGNORECASE,
)
PINGGY_URL_RE = re.compile(
    r"https://(?!www\.|dashboard\.|docs\.)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"\.(?:[a-z0-9-]+\.)?(?:pinggy-free\.link|pinggy\.link|free\.pinggy\.net)\b",
    re.IGNORECASE,
)
LHR_URL_RE = re.compile(
    r"https://(?!admin\.|www\.|docs\.)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"\.(?:app\.)?lhr\.(?:life|rocks)\b",
    re.IGNORECASE,
)

CLOUDFLARED_BIN_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
VALID_PROVIDERS = ("auto", "cloudflared", "pinggy", "localhost_run", "ngrok", "local_only")


@dataclass
class TunnelInfo:
    provider: str  # "cloudflared" | "pinggy" | "localhost_run" | "ngrok" | "local_only"
    public_url: Optional[str]
    error: str = ""
    verified: bool = False
    warning: str = ""
    attempts: List[str] = field(default_factory=list)


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Return True if a TCP server is already listening on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((host, int(port))) == 0


def find_free_port(preferred_port: int = 8000, host: str = "127.0.0.1", max_tries: int = 20) -> int:
    """Return preferred_port if free, otherwise the next available TCP port."""
    for offset in range(max_tries):
        candidate = int(preferred_port) + offset
        if not is_port_in_use(candidate, host=host):
            return candidate
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def wait_for_local_health(port: int, timeout_sec: float = 10.0) -> Tuple[bool, str]:
    """Poll http://127.0.0.1:<port>/health until it reports status=ok."""
    url = f"http://127.0.0.1:{int(port)}/health"
    deadline = time.monotonic() + max(1.0, float(timeout_sec))
    last_err = "no response"
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "markovbase-probe"})
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
                if resp.status == 200 and '"ok"' in body:
                    return True, "HTTP 200 ok"
                last_err = f"HTTP {resp.status}: {body[:120]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.25)
    return False, last_err


def probe_public_url(
    public_url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    retries: int = 4,
    delay_sec: float = 2.0,
    timeout_sec: float = 5.0,
) -> Tuple[bool, str]:
    """Verify that public_url actually routes /health back to MarkovBase with HTTP 200."""
    target = public_url.rstrip("/") + "/health"
    req_headers = {
        "Accept": "application/json",
        "User-Agent": "markovbase-healthcheck/1.0",
    }
    if headers:
        req_headers.update(headers)

    last_err = "unprobed"
    for attempt in range(max(1, int(retries))):
        try:
            req = urllib.request.Request(target, headers=req_headers)
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
                if resp.status == 200 and '"status"' in body and '"ok"' in body:
                    return True, "HTTP 200 ok"
                last_err = f"HTTP {resp.status} (unexpected body: {body[:100]})"
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code} {exc.reason}"
            # Cloudflare 530/1033/502 right after startup can briefly clear; retry
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < retries:
            time.sleep(delay_sec)
    return False, last_err


def parse_localhost_run_line(line: str) -> Optional[str]:
    """Extract the real public HTTPS URL from a nokey@localhost.run JSON or text line.

    Never returns admin.localhost.run or documentation URLs.
    """
    raw = (line or "").strip()
    if not raw:
        return None
    if raw.startswith("{") and raw.endswith("}"):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            ev_type = str(payload.get("type", ""))
            data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
            if ev_type.endswith(".tunnel.registered") or ev_type == "registered":
                addr = str(data.get("address") or payload.get("domain") or "").strip().lower()
                if addr and "admin." not in addr and "." in addr and "localhost.run" not in addr:
                    return f"https://{addr}" if not addr.startswith("http") else addr
            msg = str(data.get("message", ""))
            if msg:
                match = LHR_URL_RE.search(msg)
                if match:
                    return match.group(0)
            return None
    match = LHR_URL_RE.search(raw)
    return match.group(0) if match else None


def parse_pinggy_line(line: str) -> Optional[str]:
    """Extract a Pinggy public HTTPS tunnel URL (preferring free.pinggy.net / run.pinggy-free.link)."""
    raw = (line or "").strip()
    if not raw:
        return None
    match = PINGGY_URL_RE.search(raw)
    return match.group(0) if match else None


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
    """Manage free public HTTPS/WebSocket tunnels with automatic failover and health checks.

    Fallback order in ``auto`` mode:
      1. ``cloudflared`` Quick Tunnel (forced ``--protocol http2 --edge-ip-version 4`` + waits for registration)
      2. ``pinggy`` free SSH tunnel over port 443 (no install, no account, bypasses blocked port 22)
      3. ``localhost_run`` free SSH tunnel (no install, no account, CloudEvents JSON parsing)
      4. ``ngrok`` (optional, only if ``ngrok_auth_token`` is provided)
    """

    def __init__(self, port: int = 8000, ngrok_auth_token: Optional[str] = None) -> None:
        self.port = int(port)
        self.ngrok_auth_token = ngrok_auth_token
        self._proc: Optional[subprocess.Popen[str]] = None
        self._ngrok_tunnel: object = None
        self.info = TunnelInfo(provider="local_only", public_url=None)
        self._log_lines: List[str] = []
        self._log_lock = threading.Lock()

    def _append_log(self, line: str) -> None:
        clean = line.rstrip()
        if not clean:
            return
        with self._log_lock:
            self._log_lines.append(clean)
            if len(self._log_lines) > 120:
                self._log_lines.pop(0)

    def _clear_logs(self) -> None:
        with self._log_lock:
            self._log_lines.clear()

    def logs_tail(self, n: int = 25) -> List[str]:
        with self._log_lock:
            return list(self._log_lines[-max(1, int(n)) :])

    def is_alive(self) -> bool:
        if self._ngrok_tunnel is not None:
            return True
        if self._proc is None:
            return False
        return self._proc.poll() is None

    def start(
        self,
        timeout_sec: float = 30.0,
        provider: Optional[str] = None,
        verify_public: bool = True,
    ) -> TunnelInfo:
        """Start a public tunnel, auto-failing over when a provider fails registration or /health."""
        self.stop()
        requested = (provider or os.getenv("MARKOVBASE_TUNNEL_PROVIDER", "auto")).strip().lower()
        if requested not in VALID_PROVIDERS:
            requested = "auto"

        if requested == "local_only":
            self.info = TunnelInfo(
                provider="local_only",
                public_url=None,
                error="Tunnel disabled (provider=local_only)",
                attempts=["local_only: skipped by config"],
            )
            return self.info

        if requested == "auto":
            order: List[str] = ["cloudflared", "pinggy", "localhost_run"]
            if self.ngrok_auth_token:
                order.append("ngrok")
        else:
            order = [requested]

        attempts: List[str] = []
        errors: List[str] = []

        for name in order:
            self._clear_logs()
            if name == "cloudflared":
                info = self._start_cloudflared(timeout_sec=timeout_sec, verify_public=verify_public)
            elif name == "pinggy":
                info = self._start_pinggy(timeout_sec=min(timeout_sec, 25.0), verify_public=verify_public)
            elif name == "localhost_run":
                info = self._start_localhost_run(timeout_sec=min(timeout_sec, 25.0), verify_public=verify_public)
            elif name == "ngrok":
                info = self._start_ngrok(verify_public=verify_public)
            else:
                continue

            if info.public_url:
                status_tag = "ok (verified)" if info.verified else "ok (unverified)"
                attempts.append(f"{name}: {status_tag} -> {info.public_url}")
                info.attempts = attempts
                self.info = info
                return info

            reason = info.error or "failed without public URL"
            attempts.append(f"{name}: FAILED ({reason})")
            errors.append(f"{name}={reason}")
            logger.warning("Tunnel provider %s failed: %s", name, reason)
            self.stop()

        self.info = TunnelInfo(
            provider="local_only",
            public_url=None,
            error="; ".join(errors),
            verified=False,
            attempts=attempts,
        )
        return self.info

    def _spawn_process(self, cmd: List[str]) -> Optional[str]:
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            return None
        except Exception as exc:
            return str(exc)

    def _start_cloudflared(self, timeout_sec: float, verify_public: bool = True) -> TunnelInfo:
        binary = ensure_cloudflared_binary()
        if not binary:
            return TunnelInfo(
                provider="local_only",
                public_url=None,
                error="cloudflared binary not found or download failed",
            )

        # Force HTTP/2 + IPv4: Google Colab frequently blocks/drops QUIC (UDP/7844)
        cmd = [
            binary,
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            "http2",
            "--edge-ip-version",
            "4",
            "--url",
            f"http://127.0.0.1:{self.port}",
        ]
        spawn_err = self._spawn_process(cmd)
        if spawn_err:
            return TunnelInfo(provider="local_only", public_url=None, error=spawn_err)

        found_url: List[Optional[str]] = [None]
        registered = threading.Event()
        fatal_error: List[str] = []

        def _reader() -> None:
            if self._proc is None or self._proc.stdout is None:
                return
            for line in self._proc.stdout:
                self._append_log(line)
                match = TRYCLOUDFLARE_RE.search(line)
                if match and not found_url[0]:
                    found_url[0] = match.group(0)
                low = line.lower()
                if "registered tunnel connection" in low:
                    registered.set()
                elif "failed to request quick tunnel" in low or "failed to create tunnel" in low:
                    fatal_error.append(line.strip())

        t = threading.Thread(target=_reader, daemon=True, name="cloudflared-log-reader")
        t.start()

        deadline = time.monotonic() + max(5.0, float(timeout_sec))
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                break
            if found_url[0] and registered.is_set():
                break
            if fatal_error:
                break
            time.sleep(0.2)

        if not found_url[0] or not registered.is_set() or (self._proc is not None and self._proc.poll() is not None):
            tail = " | ".join(fatal_error[-2:] or self.logs_tail(4))
            self.stop()
            if found_url[0] and not registered.is_set():
                msg = f"URL issued ({found_url[0]}) but tunnel never registered edge connection ({tail[:180]})"
            else:
                msg = f"cloudflared failed before registration ({tail[:180] or 'timeout'})"
            return TunnelInfo(provider="local_only", public_url=None, error=msg)

        url = found_url[0]
        if verify_public:
            ok, detail = probe_public_url(url, retries=4, delay_sec=2.0, timeout_sec=5.0)
            if not ok:
                self.stop()
                return TunnelInfo(
                    provider="local_only",
                    public_url=None,
                    error=f"cloudflared URL failed /health probe ({detail})",
                )
            return TunnelInfo(provider="cloudflared", public_url=url, verified=True)

        return TunnelInfo(provider="cloudflared", public_url=url, verified=False)

    def _start_pinggy(self, timeout_sec: float, verify_public: bool = True) -> TunnelInfo:
        ssh_bin = shutil.which("ssh")
        if not ssh_bin:
            return TunnelInfo(provider="local_only", public_url=None, error="ssh client not found")

        # Port 443 works even when cloud/corporate firewalls block outbound port 22
        cmd = [
            ssh_bin,
            "-T",
            "-p",
            "443",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ConnectTimeout=10",
            f"-R0:127.0.0.1:{self.port}",
            "free.pinggy.io",
        ]
        spawn_err = self._spawn_process(cmd)
        if spawn_err:
            return TunnelInfo(provider="local_only", public_url=None, error=spawn_err)

        found_url: List[Optional[str]] = [None]
        event = threading.Event()

        def _reader() -> None:
            if self._proc is None or self._proc.stdout is None:
                return
            for line in self._proc.stdout:
                self._append_log(line)
                parsed = parse_pinggy_line(line)
                if parsed and not found_url[0]:
                    found_url[0] = parsed
                    event.set()

        t = threading.Thread(target=_reader, daemon=True, name="pinggy-log-reader")
        t.start()

        deadline = time.monotonic() + max(5.0, float(timeout_sec))
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                break
            if event.is_set():
                break
            time.sleep(0.2)

        if not found_url[0] or (self._proc is not None and self._proc.poll() is not None):
            tail = " | ".join(self.logs_tail(4))
            self.stop()
            return TunnelInfo(
                provider="local_only",
                public_url=None,
                error=f"pinggy failed ({tail[:180] or 'timeout waiting for URL'})",
            )

        url = found_url[0]
        warning = "Free Pinggy tunnels last 60 min & show visitors a one-time click-through screen."
        if verify_public:
            ok, detail = probe_public_url(
                url,
                headers={"X-Pinggy-No-Screen": "1"},
                retries=3,
                delay_sec=1.5,
                timeout_sec=5.0,
            )
            if not ok:
                self.stop()
                return TunnelInfo(
                    provider="local_only",
                    public_url=None,
                    error=f"pinggy URL failed /health probe ({detail})",
                )
            return TunnelInfo(provider="pinggy", public_url=url, verified=True, warning=warning)

        return TunnelInfo(provider="pinggy", public_url=url, verified=False, warning=warning)

    def _start_localhost_run(self, timeout_sec: float, verify_public: bool = True) -> TunnelInfo:
        ssh_bin = shutil.which("ssh")
        if not ssh_bin:
            return TunnelInfo(provider="local_only", public_url=None, error="ssh client not found")

        cmd = [
            ssh_bin,
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ConnectTimeout=10",
            "-R",
            f"80:127.0.0.1:{self.port}",
            "nokey@localhost.run",
            "--",
            "--output",
            "json",
        ]
        spawn_err = self._spawn_process(cmd)
        if spawn_err:
            return TunnelInfo(provider="local_only", public_url=None, error=spawn_err)

        found_url: List[Optional[str]] = [None]
        event = threading.Event()

        def _reader() -> None:
            if self._proc is None or self._proc.stdout is None:
                return
            for line in self._proc.stdout:
                self._append_log(line)
                parsed = parse_localhost_run_line(line)
                if parsed and not found_url[0]:
                    found_url[0] = parsed
                    event.set()

        t = threading.Thread(target=_reader, daemon=True, name="localhost-run-log-reader")
        t.start()

        deadline = time.monotonic() + max(5.0, float(timeout_sec))
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                break
            if event.is_set():
                break
            time.sleep(0.2)

        if not found_url[0] or (self._proc is not None and self._proc.poll() is not None):
            tail = " | ".join(self.logs_tail(4))
            self.stop()
            return TunnelInfo(
                provider="local_only",
                public_url=None,
                error=f"localhost.run failed ({tail[:180] or 'timeout waiting for URL'})",
            )

        url = found_url[0]
        warning = "Free localhost.run domains rotate every few hours."
        if verify_public:
            ok, detail = probe_public_url(url, retries=3, delay_sec=1.5, timeout_sec=5.0)
            if not ok:
                self.stop()
                return TunnelInfo(
                    provider="local_only",
                    public_url=None,
                    error=f"localhost.run URL failed /health probe ({detail})",
                )
            return TunnelInfo(provider="localhost_run", public_url=url, verified=True, warning=warning)

        return TunnelInfo(provider="localhost_run", public_url=url, verified=False, warning=warning)

    def _start_ngrok(self, verify_public: bool = True) -> TunnelInfo:
        if not self.ngrok_auth_token:
            return TunnelInfo(provider="local_only", public_url=None, error="NGROK_AUTHTOKEN not set")
        try:
            from pyngrok import ngrok  # type: ignore[import-not-found]

            ngrok.set_auth_token(self.ngrok_auth_token)
            tunnel = ngrok.connect(self.port, bind_tls=True)
            self._ngrok_tunnel = tunnel
            url = str(tunnel.public_url)
            if verify_public:
                ok, detail = probe_public_url(
                    url,
                    headers={"ngrok-skip-browser-warning": "1"},
                    retries=3,
                    delay_sec=1.5,
                    timeout_sec=5.0,
                )
                if not ok:
                    self.stop()
                    return TunnelInfo(
                        provider="local_only",
                        public_url=None,
                        error=f"ngrok URL failed /health probe ({detail})",
                    )
                return TunnelInfo(provider="ngrok", public_url=url, verified=True)
            return TunnelInfo(provider="ngrok", public_url=url, verified=False)
        except Exception as exc:
            return TunnelInfo(provider="local_only", public_url=None, error=str(exc))

    def diagnose(self) -> Dict[str, object]:
        """Return a structured diagnostic snapshot of local health and active tunnel state."""
        local_ok, local_detail = wait_for_local_health(self.port, timeout_sec=2.0)
        return {
            "provider": self.info.provider,
            "public_url": self.info.public_url,
            "verified": self.info.verified,
            "process_alive": self.is_alive(),
            "local_health_ok": local_ok,
            "local_health_detail": local_detail,
            "warning": self.info.warning,
            "error": self.info.error,
            "attempts": list(self.info.attempts),
            "logs_tail": self.logs_tail(15),
        }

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
