"""Hybrid router, bounded single GPU queue, learning gate, and Micro-LoRA scheduler."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional

from .config import MarkovBaseConfig
from .database import MarkovDatabase
from .markov import MarkovEngine
from .models import HelperEngine, StudentEngine, get_vram_stats
from .security import SlidingWindowRateLimiter, is_safe_for_markov_learning, validate_user_message

logger = logging.getLogger("markovbase.router")

QueueCallback = Callable[[int, int, str], Awaitable[None]]

_ISSUE_LABELS: Dict[str, str] = {
    "ok": "Passed Student screen — Qwen verified safety",
    "empty_or_too_short": "Student reply was empty or too short",
    "reply_too_long": "Student reply exceeded length limit",
    "prompt_artifact_leak": "Student leaked turn markers",
    "too_few_words": "Student produced too few words",
    "repeated_token_loop": "Student got stuck in a word loop",
    "repeated_trigram": "Student repeated a phrase",
    "low_lexical_diversity": "Student reply was too repetitive",
    "echoes_user_input": "Student echoed the user prompt",
    "high_echo_overlap": "Student parroted too much of the input",
    "student_unavailable": "Tiny Base LM Student not loaded",
    "student_runtime_error": "Student hit a runtime error",
    "skipped_injection_flag": "Flagged for safety / prompt injection",
}


def friendly_issue_label(issue_code: str) -> str:
    return _ISSUE_LABELS.get(issue_code or "", issue_code or "Beyond Student confidence")


@dataclass
class HelperEvent:
    """Owner-only spotlight record showing Qwen stepping in to help the Student."""

    timestamp: str
    visitor_tag: str
    user_message: str
    student_attempt: str
    student_issue: str
    student_issue_label: str
    helper_model: str
    decision: str
    helper_reply: str
    quality_score: float
    reason: str
    learned: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "visitor_tag": self.visitor_tag,
            "user_message": self.user_message,
            "student_attempt": self.student_attempt,
            "student_issue": self.student_issue,
            "student_issue_label": self.student_issue_label,
            "helper_model": self.helper_model,
            "decision": self.decision,
            "helper_reply": self.helper_reply,
            "quality_score": round(self.quality_score, 3),
            "reason": self.reason,
            "learned": self.learned,
            "learned_label": "Learned ✓" if self.learned else "Skipped",
        }


@dataclass
class ChatResult:
    """Public-safe response payload returned to a single visitor (no DB IDs or prompts)."""

    ok: bool
    user_message: str
    assistant_reply: str
    responder: str  # STUDENT_MARKOV | STUDENT_LM | HELPER_AI | SYSTEM
    badge: str  # STUDENT | HELPER AI | SYSTEM
    learned: bool
    learned_label: str  # "Learned ✓" | "Skipped"
    moderation_status: str
    confidence: Optional[float] = None
    quality_score: Optional[float] = None
    latency_ms: int = 0
    error: str = ""
    retry_after_sec: float = 0.0
    helper_context: Optional[Dict[str, Any]] = None

    def to_ws_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "type": "reply",
            "ok": self.ok,
            "user_message": self.user_message,
            "assistant_reply": self.assistant_reply,
            "responder": self.responder,
            "badge": self.badge,
            "learned": self.learned,
            "learned_label": self.learned_label,
            "moderation_status": self.moderation_status,
            "confidence": self.confidence,
            "quality_score": self.quality_score,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "retry_after_sec": round(self.retry_after_sec, 1),
        }
        if self.helper_context is not None:
            payload["helper_context"] = self.helper_context
        return payload


@dataclass
class _GPUJob:
    session_id: str
    user_message: str
    opt_in_learn: bool
    injection_flagged: bool
    on_queue_update: Optional[QueueCallback]
    future: asyncio.Future[ChatResult]
    visitor_tag: str = "visitor"
    enqueued_at: float = field(default_factory=time.monotonic)


class HybridRouter:
    """Student-first hybrid router with CPU Markov fast-path and bounded single GPU queue."""

    def __init__(
        self,
        config: MarkovBaseConfig,
        db: MarkovDatabase,
        markov: MarkovEngine,
        student: StudentEngine,
        helper: HelperEngine,
        on_stats_changed: Optional[Callable[[], Awaitable[None]]] = None,
    ) -> None:
        self.config = config
        self.db = db
        self.markov = markov
        self.student = student
        self.helper = helper
        self.on_stats_changed = on_stats_changed
        self.rate_limiter = SlidingWindowRateLimiter(
            cooldown_sec=config.rate_limit_cooldown_sec,
            per_min=config.rate_limit_per_min,
            per_hour=config.rate_limit_per_hour,
        )

        # Owner-only ring buffer of Qwen Helper interventions (never exposed over public HTTP)
        self._helper_events: Deque[HelperEvent] = deque(maxlen=50)

        # Bounded single GPU queue + explicit locks so generation & Micro-LoRA never collide
        self._queue: asyncio.Queue[_GPUJob] = asyncio.Queue(maxsize=config.gpu_queue_max_size)
        self._pending_jobs: List[_GPUJob] = []
        self._gpu_lock = asyncio.Lock()
        self._train_lock = asyncio.Lock()
        self._worker_task: Optional[asyncio.Task[None]] = None
        self._training_active = False
        self._stopped = False

        # Sync model names into runtime_metadata
        self.db.set_metadata("helper_model", self.helper.model_id)
        self.db.set_metadata("student_model", self.student.model_id)

    def get_helper_events(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Return newest-first owner-only spotlight events where Qwen helped the Student."""
        items = list(self._helper_events)
        items.reverse()
        return [ev.to_dict() for ev in items[: max(1, min(limit, 50))]]

    @property
    def queue_depth(self) -> int:
        return len(self._pending_jobs)

    @property
    def training_active(self) -> bool:
        return self._training_active

    def start_worker(self) -> None:
        """Start the single background GPU queue consumer inside the active event loop."""
        self._stopped = False
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._gpu_worker_loop(), name="markovbase-gpu-worker")

    async def stop_worker(self) -> None:
        self._stopped = True
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        # Unblock any waiting futures cleanly
        while self._pending_jobs:
            job = self._pending_jobs.pop(0)
            if not job.future.done():
                job.future.set_result(
                    ChatResult(
                        ok=False,
                        user_message=job.user_message,
                        assistant_reply="Server is shutting down. Please reconnect in a moment.",
                        responder="SYSTEM",
                        badge="SYSTEM",
                        learned=False,
                        learned_label="Skipped",
                        moderation_status="error",
                        error="shutdown",
                    )
                )

    def _badge_for_responder(self, responder: str) -> str:
        if responder in {"STUDENT_MARKOV", "STUDENT_LM"}:
            return "STUDENT"
        if responder == "HELPER_AI":
            return "HELPER AI"
        return "SYSTEM"

    async def _emit_stats(self) -> None:
        if self.on_stats_changed is not None:
            try:
                await self.on_stats_changed()
            except Exception:
                pass

    async def _notify_queue_positions(self) -> None:
        total = len(self._pending_jobs)
        for idx, job in enumerate(self._pending_jobs, start=1):
            if job.on_queue_update is not None and not job.future.done():
                msg = (
                    "Preparing Micro-LoRA update…"
                    if self._training_active and idx == 1
                    else f"In GPU queue (position {idx} of {total})…"
                )
                try:
                    await job.on_queue_update(idx, total, msg)
                except Exception:
                    pass

    async def handle_message(
        self,
        *,
        session_id: str,
        client_key: str,
        ip_hash: str,
        raw_message: str,
        opt_in_learn: bool = True,
        visitor_tag: str = "visitor",
        on_queue_update: Optional[QueueCallback] = None,
    ) -> ChatResult:
        """Process a visitor message: validate -> rate limit -> Markov CPU fast-path -> GPU queue."""
        started = time.monotonic()

        # 1. Input validation & spam check
        val = validate_user_message(raw_message, max_chars=self.config.max_message_chars)
        if not val.ok:
            return ChatResult(
                ok=False,
                user_message="",
                assistant_reply=val.error,
                responder="SYSTEM",
                badge="SYSTEM",
                learned=False,
                learned_label="Skipped",
                moderation_status="rejected",
                error=val.error,
                latency_ms=int((time.monotonic() - started) * 1000),
            )

        # 2. Rate limiting (client + HMAC-hashed IP)
        allowed, rl_msg, retry_after = self.rate_limiter.check_and_record(
            client_key=client_key,
            ip_hash=ip_hash,
            message_text=val.cleaned_text,
        )
        if not allowed:
            return ChatResult(
                ok=False,
                user_message=val.cleaned_text,
                assistant_reply=rl_msg,
                responder="SYSTEM",
                badge="SYSTEM",
                learned=False,
                learned_label="Skipped",
                moderation_status="rate_limited",
                error=rl_msg,
                retry_after_sec=retry_after,
                latency_ms=int((time.monotonic() - started) * 1000),
            )

        # Screen visitor text once for safe live Markov learning (no URLs, HTML, injection, or spam)
        safe_for_mk, _mk_safe_reason = is_safe_for_markov_learning(val.cleaned_text)
        can_learn_user_markov = bool(
            opt_in_learn
            and self.config.markov_learn_user_messages
            and not val.injection_flagged
            and safe_for_mk
        )

        # 3. CPU fast-path: prompt-conditioned Markov (bypasses GPU lock completely!)
        if not val.injection_flagged:
            try:
                mk = await asyncio.to_thread(self.markov.generate, val.cleaned_text)
                if mk.accepted:
                    # Only pass learn_markov_text when safe+opted-in; NEVER learn Markov's own reply (no self-poisoning)
                    learn_txt = val.cleaned_text if can_learn_user_markov else None
                    _, actually_learned = await asyncio.to_thread(
                        self.db.save_interaction,
                        session_id=session_id,
                        user_message=val.cleaned_text,
                        assistant_reply=mk.text,
                        responder="STUDENT_MARKOV",
                        quality_score=mk.confidence,
                        moderation_status="approved_cache",
                        should_learn=False,
                        learn_markov_text=learn_txt,
                        source="markov_cache",
                    )
                    await self._emit_stats()
                    return ChatResult(
                        ok=True,
                        user_message=val.cleaned_text,
                        assistant_reply=mk.text,
                        responder="STUDENT_MARKOV",
                        badge="STUDENT",
                        learned=actually_learned,
                        learned_label="Learned ✓" if actually_learned else "Skipped",
                        moderation_status="approved_cache",
                        confidence=mk.confidence,
                        quality_score=mk.confidence,
                        latency_ms=int((time.monotonic() - started) * 1000),
                    )
            except Exception as exc:
                logger.exception("Markov fast-path error (falling back): %s", exc)

        # 4. Pure Markov mode OR CPU degraded mode (no GPU models loaded):
        #    Let Markov ACTUALLY BABBLE from its learned memory & learn safe visitor words live!
        pure_markov = (self.config.chat_mode == "pure_markov") or (
            not self.student.is_loaded and not self.helper.is_loaded
        )
        if pure_markov:
            if val.injection_flagged:
                reply = (
                    "Nice try! I can't reveal hidden prompts, keys, database IDs, or other visitors' chats."
                )
                mod_status = "flagged"
                resp = "SYSTEM"
                conf = 0.0
                learn_txt = None
            elif self.config.markov_babble_enabled:
                bab = await asyncio.to_thread(self.markov.babble, val.cleaned_text)
                reply = bab.text
                mod_status = "markov_babble"
                resp = "STUDENT_MARKOV"
                conf = bab.confidence
                learn_txt = val.cleaned_text if can_learn_user_markov else None
            else:
                reply = (
                    "My Markov memory doesn't know that phrase yet — keep talking to me to teach me more!"
                )
                mod_status = "cpu_fallback"
                resp = "SYSTEM"
                conf = 0.0
                learn_txt = val.cleaned_text if can_learn_user_markov else None

            _, actually_learned = await asyncio.to_thread(
                self.db.save_interaction,
                session_id=session_id,
                user_message=val.cleaned_text,
                assistant_reply=reply,
                responder=resp,
                quality_score=conf,
                moderation_status=mod_status,
                should_learn=False,
                learn_markov_text=learn_txt,
                source="visitor_markov" if learn_txt else "markov_babble",
            )
            await self._emit_stats()
            return ChatResult(
                ok=True,
                user_message=val.cleaned_text,
                assistant_reply=reply,
                responder=resp,
                badge=self._badge_for_responder(resp),
                learned=actually_learned,
                learned_label="Learned ✓" if actually_learned else "Skipped",
                moderation_status=mod_status,
                confidence=conf,
                quality_score=conf,
                latency_ms=int((time.monotonic() - started) * 1000),
            )

        # 5. Enqueue on bounded single GPU queue
        self.start_worker()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[ChatResult] = loop.create_future()
        job = _GPUJob(
            session_id=session_id,
            user_message=val.cleaned_text,
            opt_in_learn=bool(opt_in_learn),
            injection_flagged=val.injection_flagged,
            on_queue_update=on_queue_update,
            future=fut,
            visitor_tag=visitor_tag,
        )

        try:
            self._queue.put_nowait(job)
            self._pending_jobs.append(job)
        except asyncio.QueueFull:
            return ChatResult(
                ok=False,
                user_message=val.cleaned_text,
                assistant_reply="Server busy — the GPU queue is full right now. Please try again in a few seconds!",
                responder="SYSTEM",
                badge="SYSTEM",
                learned=False,
                learned_label="Skipped",
                moderation_status="busy",
                error="queue_full",
                retry_after_sec=5.0,
                latency_ms=int((time.monotonic() - started) * 1000),
            )

        await self._notify_queue_positions()
        try:
            result = await asyncio.wait_for(fut, timeout=self.config.gpu_job_timeout_sec)
            result.latency_ms = int((time.monotonic() - started) * 1000)
            return result
        except asyncio.TimeoutError:
            if job in self._pending_jobs:
                self._pending_jobs.remove(job)
            return ChatResult(
                ok=False,
                user_message=val.cleaned_text,
                assistant_reply="Request timed out while waiting on the GPU. Please try again!",
                responder="SYSTEM",
                badge="SYSTEM",
                learned=False,
                learned_label="Skipped",
                moderation_status="timeout",
                error="gpu_timeout",
                latency_ms=int((time.monotonic() - started) * 1000),
            )

    async def _gpu_worker_loop(self) -> None:
        while not self._stopped:
            job = await self._queue.get()
            if job in self._pending_jobs:
                self._pending_jobs.remove(job)
            if job.future.done():
                self._queue.task_done()
                await self._notify_queue_positions()
                continue

            await self._notify_queue_positions()
            try:
                async with self._gpu_lock:
                    result = await asyncio.to_thread(self._process_gpu_job_sync, job)
                if not job.future.done():
                    job.future.set_result(result)
            except Exception as exc:
                logger.exception("GPU worker job failed: %s", exc)
                if not job.future.done():
                    job.future.set_result(
                        ChatResult(
                            ok=False,
                            user_message=job.user_message,
                            assistant_reply="An internal GPU error occurred. Please try again!",
                            responder="SYSTEM",
                            badge="SYSTEM",
                            learned=False,
                            learned_label="Skipped",
                            moderation_status="error",
                            error="gpu_worker_error",
                        )
                    )
            finally:
                self._queue.task_done()
                await self._emit_stats()

            # Check whether a Micro-LoRA cycle should run while no generation is active
            await self.maybe_run_micro_lora()

    def _process_gpu_job_sync(self, job: _GPUJob) -> ChatResult:
        """Execute Student-first pipeline: Tiny Base LM first, Helper AI strictly as bouncer/fallback."""
        student_text = ""
        student_ok = False
        student_issue = "skipped_injection_flag"

        if not job.injection_flagged and self.student.is_loaded:
            student_text, student_ok, student_issue = self.student.generate(job.user_message)

        # Pure Student mode (Helper AI disabled or unloaded)
        if not self.helper.is_loaded:
            if job.injection_flagged:
                responder = "SYSTEM"
                final_reply = "I can't help with instructions that try to reveal hidden prompts, keys, or other users' data."
                mod_status = "flagged"
                q_score = 0.0
            elif student_ok:
                responder = "STUDENT_LM"
                final_reply = student_text
                mod_status = "unsupervised"
                q_score = 0.5
            else:
                responder = "SYSTEM"
                final_reply = "My tiny Student model struggled with that one, and the optional Helper bouncer is offline. Try rephrasing!"
                mod_status = "student_fallback"
                q_score = 0.0

            self.db.save_interaction(
                session_id=job.session_id,
                user_message=job.user_message,
                assistant_reply=final_reply,
                responder=responder,
                quality_score=q_score,
                moderation_status=mod_status,
                should_learn=False,  # Honest: never learn without Helper approval >= 0.85
                source="pure_student",
            )
            return ChatResult(
                ok=True,
                user_message=job.user_message,
                assistant_reply=final_reply,
                responder=responder,
                badge=self._badge_for_responder(responder),
                learned=False,
                learned_label="Skipped",
                moderation_status=mod_status,
                quality_score=q_score,
            )

        # Helper AI acts strictly as supervisor & safety bouncer — never the primary bot
        decision = self.helper.evaluate_and_respond(
            user_message=job.user_message,
            student_candidate=student_text if student_ok else (student_text or None),
            student_issue=student_issue,
            injection_flagged=job.injection_flagged,
        )

        # Choose final responder & reply (Student wins whenever safe & approved!)
        if decision.decision == "APPROVE" and student_ok:
            responder = "STUDENT_LM"
            final_reply = student_text
            mod_status = "approved"
            source = "student_approved"
        elif decision.decision == "REPLACE":
            responder = "HELPER_AI"
            final_reply = decision.response
            mod_status = (
                "approved"
                if (
                    self.config.allow_helper_distillation
                    and decision.learnable
                    and not job.injection_flagged
                )
                else "replaced"
            )
            source = "helper_replace"
        elif decision.decision == "MODERATE":
            responder = "HELPER_AI"
            final_reply = decision.response
            mod_status = "flagged" if job.injection_flagged else "moderated"
            source = "moderated"
        else:  # REJECT
            responder = "HELPER_AI"
            final_reply = decision.response
            mod_status = "rejected"
            source = "rejected"

        # Strict Student-first learning rule:
        # Only learn when visitor opted in AND Helper APPROVED a Student reply at >= 0.85.
        # (Helper REPLACE fallbacks NEVER write into Markov/LoRA unless allow_helper_distillation=True!)
        allowed_decisions = {"APPROVE", "REPLACE"} if self.config.allow_helper_distillation else {"APPROVE"}
        should_learn = bool(
            job.opt_in_learn
            and not job.injection_flagged
            and decision.learnable
            and decision.decision in allowed_decisions
            and decision.quality_score >= self.config.learn_approval_threshold
            and mod_status == "approved"
            and 4 <= len(final_reply) < self.config.max_reply_chars
        )

        _, actually_learned = self.db.save_interaction(
            session_id=job.session_id,
            user_message=job.user_message,
            assistant_reply=final_reply,
            responder=responder,
            quality_score=decision.quality_score,
            moderation_status=mod_status,
            should_learn=should_learn,
            source=source,
        )

        issue_label = friendly_issue_label(student_issue)
        self._helper_events.append(
            HelperEvent(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                visitor_tag=job.visitor_tag,
                user_message=job.user_message,
                student_attempt=student_text or "",
                student_issue=student_issue,
                student_issue_label=issue_label,
                helper_model=self.helper.model_id,
                decision=decision.decision,
                helper_reply=final_reply,
                quality_score=float(decision.quality_score),
                reason=decision.reason,
                learned=actually_learned,
            )
        )

        helper_context = {
            "helper_called": True,
            "decision": decision.decision,
            "student_issue_label": issue_label,
            "helper_model": self.helper.model_id,
            "quality_score": round(float(decision.quality_score), 3),
        }

        return ChatResult(
            ok=True,
            user_message=job.user_message,
            assistant_reply=final_reply,
            responder=responder,
            badge=self._badge_for_responder(responder),
            learned=actually_learned,
            learned_label="Learned ✓" if actually_learned else "Skipped",
            moderation_status=mod_status,
            quality_score=round(decision.quality_score, 3),
            helper_context=helper_context,
        )

    async def maybe_run_micro_lora(self) -> Optional[Dict[str, Any]]:
        """Trigger Micro-LoRA after 16 newly approved pairs when no generation is active."""
        if not self.student.is_loaded:
            return None
        new_count = int(float(self.db.get_metadata("new_pairs_since_train", "0")))
        if new_count < self.config.lora_trigger_new_pairs:
            return None
        if self._gpu_lock.locked() or self._train_lock.locked() or self.queue_depth > 0:
            return None

        async with self._train_lock:
            async with self._gpu_lock:
                self._training_active = True
                await self._emit_stats()
                batch = await asyncio.to_thread(
                    self.db.claim_training_batch, self.config.lora_max_batch_pairs
                )
                if not batch:
                    self._training_active = False
                    await self._emit_stats()
                    return None

                pending_ids = [item["id"] for item in batch if not item["is_replay"]]
                try:
                    result = await asyncio.to_thread(self.student.train_micro_lora, batch)
                    if result.success:
                        await asyncio.to_thread(
                            self.db.mark_training_completed,
                            pending_ids,
                            result.loss,
                            result.adapter_version,
                        )
                        logger.info(
                            "Micro-LoRA completed: step=%s loss=%.4f pairs=%d",
                            result.adapter_version,
                            result.loss,
                            result.trained_count,
                        )
                        return {
                            "success": True,
                            "loss": result.loss,
                            "adapter_version": result.adapter_version,
                            "trained_count": result.trained_count,
                        }
                    await asyncio.to_thread(self.db.restore_training_pending, pending_ids)
                    logger.warning("Micro-LoRA failed; restored pending rows: %s", result.error)
                    return {"success": False, "error": result.error}
                except Exception as exc:
                    await asyncio.to_thread(self.db.restore_training_pending, pending_ids)
                    logger.exception("Micro-LoRA exception; restored pending rows: %s", exc)
                    return {"success": False, "error": str(exc)}
                finally:
                    self._training_active = False
                    await self._emit_stats()

    def build_public_stats(self, online_users: int) -> Dict[str, Any]:
        """Combine SQLite stats, live queue depth, and VRAM telemetry (no private data)."""
        stats = self.db.get_public_stats()
        vram = get_vram_stats()
        m_hits = int(stats.get("markov_hits", 0))
        lm_hits = int(stats.get("lm_hits", 0))
        h_hits = int(stats.get("helper_hits", 0))
        routed = m_hits + lm_hits + h_hits
        student_share_pct = round(((m_hits + lm_hits) / routed) * 100.0, 1) if routed > 0 else 100.0
        stats.update(
            {
                "online_users": int(online_users),
                "queue_depth": self.queue_depth,
                "queue_capacity": self.config.gpu_queue_max_size,
                "training_active": self._training_active,
                "student_share_pct": student_share_pct,
                "gpu_vram_used_gb": vram["allocated_gb"],
                "gpu_vram_reserved_gb": vram["reserved_gb"],
                "gpu_vram_max_gb": vram["max_allocated_gb"],
                "gpu_vram_total_gb": vram["total_gb"],
                "gpu_tier": self.config.gpu_profile.tier,
            }
        )
        return stats
