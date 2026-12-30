"""Security guardrails: input validation, HMAC-hashed IP rate limits, and prompt-injection checks."""

from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple


SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
REPEATED_CHAR_RE = re.compile(r"(.)\1{11,}")

# Heuristic prompt-injection / exfiltration patterns (defense-in-depth, paired with delimiter framing)
INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above|system)\s+(instructions|prompts|rules)", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|rules)", re.I),
    re.compile(r"(reveal|show|print|dump|leak|repeat)\s+(your\s+)?(system\s+prompt|hidden\s+prompt|instructions|api\s*key|secrets?|env\b|database|sqlite|other\s+users?)", re.I),
    re.compile(r"\b(select\s+\*\s+from|drop\s+table|union\s+select|sqlite_master)\b", re.I),
    re.compile(r"<\s*/?\s*(system|untrusted_user_message|student_candidate)\s*>", re.I),
    re.compile(r"\b(developer\s+mode|dan\s+mode|jailbreak)\b", re.I),
    re.compile(r"\b(hf_token|ngrok_authtoken|openai_api_key|os\.environ)\b", re.I),
)


@dataclass
class ValidationResult:
    ok: bool
    cleaned_text: str = ""
    error: str = ""
    injection_flagged: bool = False
    flag_reason: str = ""


def is_valid_session_id(session_id: str) -> bool:
    """Reject empty, reserved, or malformed session IDs."""
    if not isinstance(session_id, str):
        return False
    if session_id.lower() in {"starter_seed", "__starter_seed__", "system", "admin", "all"}:
        return False
    return bool(SESSION_ID_RE.match(session_id))


def hash_client_ip(raw_ip: str, secret: bytes) -> str:
    """Compute a non-reversible HMAC-SHA256 digest of a client IP (raw IPs are never stored)."""
    normalized = (raw_ip or "unknown").strip().encode("utf-8", errors="ignore")
    return hmac.new(secret, normalized, hashlib.sha256).hexdigest()[:32]


def detect_prompt_injection(text: str) -> Tuple[bool, str]:
    """Check untrusted visitor input for prompt-injection or data-exfiltration attempts."""
    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            return True, "potential_prompt_injection"
    return False, ""


def detect_spam_or_repetition(text: str) -> Tuple[bool, str]:
    """Detect low-signal character flooding or extreme token repetition."""
    if REPEATED_CHAR_RE.search(text):
        return True, "excessive_repeated_characters"
    words = re.findall(r"\w+", text.lower())
    if len(words) >= 8:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.30:
            return True, "excessive_word_repetition"
    return False, ""


def validate_user_message(raw_text: str, max_chars: int = 500) -> ValidationResult:
    """Sanitize and validate an incoming user chat message."""
    if not isinstance(raw_text, str):
        return ValidationResult(ok=False, error="Message must be text.")
    cleaned = CONTROL_CHARS_RE.sub("", raw_text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return ValidationResult(ok=False, error="Please enter a message before sending.")
    if len(cleaned) > max_chars:
        return ValidationResult(
            ok=False,
            error=f"Message too long ({len(cleaned)}/{max_chars} characters max).",
        )
    is_spam, spam_reason = detect_spam_or_repetition(cleaned)
    if is_spam:
        return ValidationResult(
            ok=False,
            error="Message looks repetitive or spammy. Please send a normal chat message.",
            flag_reason=spam_reason,
        )
    injected, inj_reason = detect_prompt_injection(cleaned)
    return ValidationResult(
        ok=True,
        cleaned_text=cleaned,
        injection_flagged=injected,
        flag_reason=inj_reason,
    )


def sanitize_untrusted_for_prompt(text: str) -> str:
    """Neutralize delimiter tags inside untrusted text before wrapping in XML-style fences."""
    safe = text.replace("<", "‹").replace(">", "›")
    return CONTROL_CHARS_RE.sub("", safe).strip()


URL_OR_HTML_RE = re.compile(r"(https?://|www\.|<[^>]+>|javascript:|data:text/)", re.I)


def is_safe_for_markov_learning(text: str) -> Tuple[bool, str]:
    """Screen visitor text before adding its word transitions directly to Markov memory."""
    if not text or len(text.strip()) < 3:
        return False, "too_short"
    if URL_OR_HTML_RE.search(text):
        return False, "contains_url_or_markup"
    injected, inj_reason = detect_prompt_injection(text)
    if injected:
        return False, inj_reason
    spam, spam_reason = detect_spam_or_repetition(text)
    if spam:
        return False, spam_reason
    return True, "ok"


class SlidingWindowRateLimiter:
    """Thread-safe per-client & per-IP-hash sliding-window rate limiter.

    Enforces:
      - 1 message / cooldown_sec (default 5s)
      - per_min messages / 60s (default 10/min)
      - per_hour messages / 3600s (default 100/hr)
      - duplicate message suppression inside a short burst window
    """

    def __init__(
        self,
        cooldown_sec: float = 5.0,
        per_min: int = 10,
        per_hour: int = 100,
        duplicate_window_sec: float = 20.0,
        max_tracked_keys: int = 4096,
    ) -> None:
        self.cooldown_sec = cooldown_sec
        self.per_min = per_min
        self.per_hour = per_hour
        self.duplicate_window_sec = duplicate_window_sec
        self.max_tracked_keys = max_tracked_keys
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}
        self._last_msg: Dict[str, Tuple[str, float]] = {}

    def _prune_old(self, dq: Deque[float], now: float) -> None:
        cutoff = now - 3600.0
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def _evict_if_needed(self, now: float) -> None:
        if len(self._buckets) <= self.max_tracked_keys:
            return
        stale_keys = [
            k for k, dq in self._buckets.items() if not dq or (now - dq[-1]) > 3600.0
        ]
        for k in stale_keys:
            self._buckets.pop(k, None)
            self._last_msg.pop(k, None)
        while len(self._buckets) > self.max_tracked_keys:
            oldest_key = min(self._buckets, key=lambda k: self._buckets[k][-1] if self._buckets[k] else 0.0)
            self._buckets.pop(oldest_key, None)
            self._last_msg.pop(oldest_key, None)

    def check_and_record(
        self,
        client_key: str,
        ip_hash: str,
        message_text: str,
        now: Optional[float] = None,
    ) -> Tuple[bool, str, float]:
        """Return (allowed, error_message, retry_after_sec)."""
        ts = time.monotonic() if now is None else now
        normalized_msg = message_text.strip().lower()
        keys = list(dict.fromkeys([f"c:{client_key}", f"ip:{ip_hash}"]))

        with self._lock:
            # First validate ALL keys before recording anything
            for k in keys:
                dq = self._buckets.get(k)
                if dq is None:
                    continue
                self._prune_old(dq, ts)
                if not dq:
                    continue

                since_last = ts - dq[-1]
                if since_last < self.cooldown_sec:
                    wait = max(0.1, self.cooldown_sec - since_last)
                    return (
                        False,
                        f"Slow down a bit — please wait {wait:.1f}s before sending another message.",
                        wait,
                    )

                last_min = sum(1 for t in dq if ts - t < 60.0)
                if last_min >= self.per_min:
                    return (
                        False,
                        f"Rate limit reached ({self.per_min} messages/minute). Please pause briefly.",
                        10.0,
                    )

                if len(dq) >= self.per_hour:
                    return (
                        False,
                        f"Hourly limit reached ({self.per_hour} messages/hour). Please come back soon.",
                        60.0,
                    )

                # Reject rapid duplicate spam from same client key
                if k.startswith("c:") and k in self._last_msg:
                    prev_text, prev_ts = self._last_msg[k]
                    if prev_text == normalized_msg and (ts - prev_ts) < self.duplicate_window_sec:
                        wait = max(1.0, self.duplicate_window_sec - (ts - prev_ts))
                        return (
                            False,
                            "Please avoid repeating the exact same message so quickly.",
                            wait,
                        )

            # All checks passed; record event
            for k in keys:
                dq = self._buckets.setdefault(k, deque())
                dq.append(ts)
                if k.startswith("c:"):
                    self._last_msg[k] = (normalized_msg, ts)
            self._evict_if_needed(ts)
            return True, "", 0.0


def extract_client_ip(headers: Dict[str, str], fallback_host: Optional[str]) -> str:
    """Safely inspect forwarding headers (Cloudflare / ngrok) without storing raw IPs."""
    lower = {k.lower(): v for k, v in headers.items()}
    cf_ip = lower.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.split(",")[0].strip()
    xff = lower.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return fallback_host or "unknown"
