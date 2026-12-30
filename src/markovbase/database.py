"""SQLite persistence layer (WAL mode, foreign keys, single writer lock, idempotent seed)."""

from __future__ import annotations

import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .config import SCHEMA_VERSION, STARTER_SEED_PAIRS

BOS_TOKEN = "__bos__"
EOS_TOKEN = "__eos__"
MARKOV_TOKEN_RE = re.compile(r"\d+\.\d+|[A-Za-z0-9'’-]+|[.,!?;:]")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tokenize_for_markov(text: str) -> List[str]:
    """Split text into word and punctuation tokens preserving original token casing."""
    if not text:
        return []
    return MARKOV_TOKEN_RE.findall(text)


REV1_PREFIX = "__r1__"
REV2_PREFIX = "__r2__"


def extract_markov_transitions(assistant_reply: str) -> List[Tuple[str, str]]:
    """Build forward AND reverse (lowercased_context, next_token) pairs.

    Forward contexts:  `<t-1>` -> t, `<t-2> <t-1>` -> t  (bigram & trigram)
    Reverse contexts:  `__r1__ <t+1>` -> t, `__r2__ <t+2> <t+1>` -> t (MegaHAL bidirectional walk)
    Stored inside the same 4-table schema with zero extra tables.
    """
    tokens = tokenize_for_markov(assistant_reply)
    if not tokens:
        return []
    pairs: List[Tuple[str, str]] = []
    padded = [BOS_TOKEN, BOS_TOKEN] + tokens + [EOS_TOKEN]
    for idx in range(2, len(padded)):
        nxt = padded[idx]
        uni_ctx = padded[idx - 1].lower()
        bi_ctx = f"{padded[idx - 2].lower()} {padded[idx - 1].lower()}"
        pairs.append((uni_ctx, nxt))
        pairs.append((bi_ctx, nxt))

    rev_padded = [EOS_TOKEN, EOS_TOKEN] + list(reversed(tokens)) + [BOS_TOKEN]
    for idx in range(2, len(rev_padded)):
        prev_tok = rev_padded[idx]
        r1_ctx = f"{REV1_PREFIX} {rev_padded[idx - 1].lower()}"
        r2_ctx = f"{REV2_PREFIX} {rev_padded[idx - 2].lower()} {rev_padded[idx - 1].lower()}"
        pairs.append((r1_ctx, prev_tok))
        pairs.append((r2_ctx, prev_tok))
    return pairs


class MarkovDatabase:
    """Thread-safe SQLite database wrapper with WAL mode and a single writer lock."""

    def __init__(self, db_path: str | Path = "markovbase.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self.init_schema()

    def _configure_pragmas(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.commit()

    def init_schema(self) -> None:
        """Create the exact 4-table MarkovBase schema and indexes."""
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS markov_transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    context TEXT NOT NULL,
                    next_token TEXT NOT NULL,
                    frequency INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(context, next_token)
                );
                CREATE INDEX IF NOT EXISTS idx_markov_context
                    ON markov_transitions(context);

                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    assistant_reply TEXT NOT NULL,
                    responder TEXT NOT NULL CHECK(responder IN ('STUDENT_MARKOV','STUDENT_LM','HELPER_AI','SYSTEM')),
                    quality_score REAL,
                    learned INTEGER NOT NULL DEFAULT 0 CHECK(learned IN (0,1)),
                    moderation_status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_session_id
                    ON chat_history(session_id, id);

                CREATE TABLE IF NOT EXISTS training_buffer (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id INTEGER UNIQUE REFERENCES chat_history(id) ON DELETE CASCADE,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    quality_score REAL NOT NULL,
                    moderation_status TEXT NOT NULL,
                    training_status TEXT NOT NULL CHECK(training_status IN ('pending','training','trained','rejected')),
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    trained_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_training_status
                    ON training_buffer(training_status, source);

                CREATE TABLE IF NOT EXISTS runtime_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._init_default_metadata_locked()
            self._conn.commit()

    def _init_default_metadata_locked(self) -> None:
        now = utc_now_iso()
        defaults = {
            "schema_version": SCHEMA_VERSION,
            "lora_steps": "0",
            "last_loss": "0.0",
            "approved_count": "0",
            "rejected_count": "0",
            "helper_model": "unloaded",
            "student_model": "unloaded",
            "student_adapter_version": "v0",
            "last_training_time": "",
            "new_pairs_since_train": "0",
            "total_messages": "0",
            "markov_hits": "0",
            "lm_hits": "0",
            "helper_hits": "0",
            "seed_applied": "0",
        }
        self._conn.executemany(
            """
            INSERT OR IGNORE INTO runtime_metadata (key, value, updated_at)
            VALUES (?, ?, ?)
            """,
            [(k, v, now) for k, v in defaults.items()],
        )

    def seed_starter_pairs(
        self, pairs: Optional[Sequence[Tuple[str, str]]] = None
    ) -> int:
        """Idempotently seed optional Q&A pairs (empty / 0 pairs by default for manual learning).

        Returns the number of newly inserted pairs (0 when blank-slate or already seeded).
        """
        seed_pairs = list(pairs if pairs is not None else STARTER_SEED_PAIRS)
        inserted = 0
        now = utc_now_iso()

        with self._lock:
            existing_rows = self._conn.execute(
                """
                SELECT LOWER(TRIM(user_text)) AS u
                FROM training_buffer
                WHERE source = 'starter_seed'
                """
            ).fetchall()
            existing_prompts = {row["u"] for row in existing_rows}

            for user_text, assistant_text in seed_pairs:
                norm_u = user_text.strip().lower()
                if norm_u in existing_prompts:
                    continue

                cur = self._conn.execute(
                    """
                    INSERT INTO chat_history
                        (session_id, user_message, assistant_reply, responder,
                         quality_score, learned, moderation_status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "starter_seed",
                        user_text.strip(),
                        assistant_text.strip(),
                        "SYSTEM",
                        1.0,
                        1,
                        "approved",
                        now,
                    ),
                )
                chat_id = int(cur.lastrowid)

                self._conn.execute(
                    """
                    INSERT OR IGNORE INTO training_buffer
                        (chat_id, user_text, assistant_text, quality_score,
                         moderation_status, training_status, source, created_at, trained_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chat_id,
                        user_text.strip(),
                        assistant_text.strip(),
                        1.0,
                        "approved",
                        "pending",
                        "starter_seed",
                        now,
                        None,
                    ),
                )
                self._upsert_transitions_locked(assistant_text.strip(), now)
                inserted += 1

            self._set_meta_locked("seed_applied", "1", now)
            self._conn.commit()
        return inserted

    def _upsert_transitions_locked(self, assistant_reply: str, now: str) -> int:
        transitions = extract_markov_transitions(assistant_reply)
        if not transitions:
            return 0
        self._conn.executemany(
            """
            INSERT INTO markov_transitions (context, next_token, frequency, created_at, updated_at)
            VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(context, next_token)
            DO UPDATE SET frequency = frequency + 1, updated_at = excluded.updated_at
            """,
            [(ctx, nxt, now, now) for ctx, nxt in transitions],
        )
        return len(transitions)

    def add_markov_transitions(self, assistant_reply: str) -> int:
        """Update markov_transitions from an approved assistant reply."""
        now = utc_now_iso()
        with self._lock:
            count = self._upsert_transitions_locked(assistant_reply, now)
            self._conn.commit()
        return count

    def save_interaction(
        self,
        *,
        session_id: str,
        user_message: str,
        assistant_reply: str,
        responder: str,
        quality_score: Optional[float],
        moderation_status: str,
        should_learn: bool,
        learn_markov_text: Optional[str] = None,
        source: str = "visitor_chat",
    ) -> Tuple[int, bool]:
        """Atomically persist chat_history and update Markov and/or training_buffer.

        - When `should_learn=True` and `moderation_status == 'approved'`: inserts into
          `training_buffer` (for Micro-LoRA) AND updates `markov_transitions` from `assistant_reply`.
        - When `learn_markov_text` is provided: updates `markov_transitions` directly from the
          screened visitor message so Markov genuinely learns to speak from crowd messages,
          without putting unreviewed babble into the neural `training_buffer`.

        Returns (chat_id, actually_learned).
        """
        if responder not in {"STUDENT_MARKOV", "STUDENT_LM", "HELPER_AI", "SYSTEM"}:
            raise ValueError(f"Invalid responder: {responder}")

        now = utc_now_iso()
        learned_flag = 0
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO chat_history
                    (session_id, user_message, assistant_reply, responder,
                     quality_score, learned, moderation_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    user_message,
                    assistant_reply,
                    responder,
                    quality_score,
                    0,
                    moderation_status,
                    now,
                ),
            )
            chat_id = int(cur.lastrowid)

            if should_learn and moderation_status == "approved":
                buf_cur = self._conn.execute(
                    """
                    INSERT INTO training_buffer
                        (chat_id, user_text, assistant_text, quality_score,
                         moderation_status, training_status, source, created_at, trained_at)
                    VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, NULL)
                    ON CONFLICT(chat_id) DO UPDATE SET
                        user_text = excluded.user_text,
                        assistant_text = excluded.assistant_text,
                        quality_score = excluded.quality_score,
                        moderation_status = excluded.moderation_status
                    """,
                    (
                        chat_id,
                        user_message,
                        assistant_reply,
                        float(quality_score if quality_score is not None else 0.0),
                        moderation_status,
                        source,
                        now,
                    ),
                )
                if buf_cur.rowcount > 0:
                    self._upsert_transitions_locked(assistant_reply, now)
                    learned_flag = 1
                    self._inc_meta_locked("approved_count", 1, now)
                    self._inc_meta_locked("new_pairs_since_train", 1, now)

            if learn_markov_text:
                added = self._upsert_transitions_locked(learn_markov_text, now)
                if added > 0:
                    learned_flag = 1

            if learned_flag:
                self._conn.execute(
                    "UPDATE chat_history SET learned = 1 WHERE id = ?",
                    (chat_id,),
                )

            if moderation_status in {"rejected", "moderated", "flagged"}:
                self._inc_meta_locked("rejected_count", 1, now)

            self._inc_meta_locked("total_messages", 1, now)
            if responder == "STUDENT_MARKOV":
                self._inc_meta_locked("markov_hits", 1, now)
            elif responder == "STUDENT_LM":
                self._inc_meta_locked("lm_hits", 1, now)
            elif responder == "HELPER_AI":
                self._inc_meta_locked("helper_hits", 1, now)

            self._conn.commit()
        return chat_id, bool(learned_flag)

    def get_session_history(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Fetch sanitized chat history for ONE session (never leaks DB IDs or other sessions)."""
        if session_id == "starter_seed":
            return []
        safe_limit = max(1, min(int(limit), 100))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT user_message, assistant_reply, responder, quality_score,
                       learned, moderation_status, created_at
                FROM chat_history
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, safe_limit),
            ).fetchall()
        rows = list(reversed(rows))
        return [
            {
                "user_message": r["user_message"],
                "assistant_reply": r["assistant_reply"],
                "responder": r["responder"],
                "quality_score": r["quality_score"],
                "learned": bool(r["learned"]),
                "moderation_status": r["moderation_status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_recent_chats_admin(
        self, limit: int = 40, include_seed: bool = False
    ) -> List[Dict[str, Any]]:
        """Owner-only chat feed for the Colab/terminal TUI (never exposed via public HTTP/WS)."""
        safe_limit = max(1, min(int(limit), 200))
        with self._lock:
            if include_seed:
                rows = self._conn.execute(
                    """
                    SELECT session_id, user_message, assistant_reply, responder,
                           quality_score, learned, moderation_status, created_at
                    FROM chat_history
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT session_id, user_message, assistant_reply, responder,
                           quality_score, learned, moderation_status, created_at
                    FROM chat_history
                    WHERE session_id != 'starter_seed'
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
        return [
            {
                "session_short": (r["session_id"][:10] + "…") if len(r["session_id"]) > 10 else r["session_id"],
                "session_id": r["session_id"],
                "user_message": r["user_message"],
                "assistant_reply": r["assistant_reply"],
                "responder": r["responder"],
                "quality_score": r["quality_score"],
                "learned": bool(r["learned"]),
                "moderation_status": r["moderation_status"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_approved_qa_pairs(self) -> List[Tuple[str, str]]:
        """Return approved (user_text, assistant_text) pairs for prompt-conditioned Markov matching."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT user_text, assistant_text
                FROM training_buffer
                WHERE moderation_status = 'approved'
                  AND training_status != 'rejected'
                ORDER BY quality_score DESC, id DESC
                LIMIT 2000
                """
            ).fetchall()
        return [(r["user_text"], r["assistant_text"]) for r in rows]

    def get_transitions(self, context: str) -> List[Tuple[str, int]]:
        """Return [(next_token, frequency), ...] for a lowercased context."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT next_token, frequency
                FROM markov_transitions
                WHERE context = ?
                ORDER BY frequency DESC
                """,
                (context.lower(),),
            ).fetchall()
        return [(r["next_token"], int(r["frequency"])) for r in rows]

    def get_token_frequency(self, token: str) -> int:
        """Return total observed forward outgoing frequency for a token (used for MegaHAL rare-keyword selection)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COALESCE(SUM(frequency), 0) AS total
                FROM markov_transitions
                WHERE context = ?
                """,
                (token.lower(),),
            ).fetchone()
        return int(row["total"]) if row else 0

    def claim_training_batch(self, max_batch: int = 32) -> List[Dict[str, Any]]:
        """Atomically claim pending pairs (plus replay buffer of trained pairs up to max_batch)."""
        with self._lock:
            pending_rows = self._conn.execute(
                """
                SELECT id, user_text, assistant_text, quality_score, source
                FROM training_buffer
                WHERE training_status = 'pending' AND moderation_status = 'approved'
                ORDER BY id ASC
                LIMIT ?
                """,
                (max_batch,),
            ).fetchall()
            if not pending_rows:
                return []

            pending_ids = [int(r["id"]) for r in pending_rows]
            placeholders = ",".join("?" for _ in pending_ids)
            self._conn.execute(
                f"UPDATE training_buffer SET training_status = 'training' WHERE id IN ({placeholders})",
                pending_ids,
            )

            replay_slots = max(0, max_batch - len(pending_rows))
            replay_rows: List[sqlite3.Row] = []
            if replay_slots > 0:
                replay_rows = self._conn.execute(
                    """
                    SELECT id, user_text, assistant_text, quality_score, source
                    FROM training_buffer
                    WHERE training_status = 'trained' AND moderation_status = 'approved'
                    ORDER BY RANDOM()
                    LIMIT ?
                    """,
                    (min(replay_slots, 12),),
                ).fetchall()

            self._conn.commit()

        batch: List[Dict[str, Any]] = []
        for r in pending_rows:
            batch.append(
                {
                    "id": int(r["id"]),
                    "user_text": r["user_text"],
                    "assistant_text": r["assistant_text"],
                    "is_replay": False,
                }
            )
        for r in replay_rows:
            batch.append(
                {
                    "id": int(r["id"]),
                    "user_text": r["user_text"],
                    "assistant_text": r["assistant_text"],
                    "is_replay": True,
                }
            )
        return batch

    def mark_training_completed(
        self, pair_ids: Iterable[int], loss: float, adapter_version: str
    ) -> None:
        ids = [int(i) for i in pair_ids]
        now = utc_now_iso()
        with self._lock:
            if ids:
                placeholders = ",".join("?" for _ in ids)
                self._conn.execute(
                    f"""
                    UPDATE training_buffer
                    SET training_status = 'trained', trained_at = ?
                    WHERE id IN ({placeholders})
                    """,
                    [now, *ids],
                )
            self._inc_meta_locked("lora_steps", 1, now)
            self._set_meta_locked("last_loss", f"{loss:.4f}", now)
            self._set_meta_locked("student_adapter_version", adapter_version, now)
            self._set_meta_locked("last_training_time", now, now)
            self._set_meta_locked("new_pairs_since_train", "0", now)
            self._conn.commit()

    def restore_training_pending(self, pair_ids: Iterable[int]) -> None:
        """Rollback claimed rows back to 'pending' on LoRA failure."""
        ids = [int(i) for i in pair_ids]
        if not ids:
            return
        with self._lock:
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(
                f"""
                UPDATE training_buffer
                SET training_status = 'pending'
                WHERE id IN ({placeholders}) AND training_status = 'training'
                """,
                ids,
            )
            self._conn.commit()

    def _set_meta_locked(self, key: str, value: str, now: str) -> None:
        self._conn.execute(
            """
            INSERT INTO runtime_metadata (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (key, value, now),
        )

    def _inc_meta_locked(self, key: str, delta: int, now: str) -> int:
        row = self._conn.execute(
            "SELECT value FROM runtime_metadata WHERE key = ?", (key,)
        ).fetchone()
        current = int(float(row["value"])) if row else 0
        updated = current + delta
        self._set_meta_locked(key, str(updated), now)
        return updated

    def set_metadata(self, key: str, value: str) -> None:
        now = utc_now_iso()
        with self._lock:
            self._set_meta_locked(key, str(value), now)
            self._conn.commit()

    def get_metadata(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM runtime_metadata WHERE key = ?", (key,)
            ).fetchone()
        return row["value"] if row else default

    def get_all_metadata(self) -> Dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM runtime_metadata").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def get_public_stats(self) -> Dict[str, Any]:
        """Return safe aggregate DB metrics (no user text or row IDs)."""
        with self._lock:
            vocab_row = self._conn.execute(
                "SELECT COUNT(DISTINCT LOWER(next_token)) AS c FROM markov_transitions WHERE next_token NOT IN (?, ?)",
                (EOS_TOKEN, BOS_TOKEN),
            ).fetchone()
            pair_row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM training_buffer WHERE training_status != 'rejected'"
            ).fetchone()
            pending_row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM training_buffer WHERE training_status = 'pending'"
            ).fetchone()
            trans_row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM markov_transitions"
            ).fetchone()
            meta = {
                r["key"]: r["value"]
                for r in self._conn.execute("SELECT key, value FROM runtime_metadata").fetchall()
            }

        return {
            "vocab_size": int(vocab_row["c"]) if vocab_row else 0,
            "transition_count": int(trans_row["c"]) if trans_row else 0,
            "training_pairs": int(pair_row["c"]) if pair_row else 0,
            "pending_pairs": int(pending_row["c"]) if pending_row else 0,
            "new_pairs_since_train": int(float(meta.get("new_pairs_since_train", "0"))),
            "lora_steps": int(float(meta.get("lora_steps", "0"))),
            "last_loss": float(meta.get("last_loss", "0.0")),
            "approved_count": int(float(meta.get("approved_count", "0"))),
            "rejected_count": int(float(meta.get("rejected_count", "0"))),
            "helper_model": meta.get("helper_model", "unloaded"),
            "student_model": meta.get("student_model", "unloaded"),
            "student_adapter_version": meta.get("student_adapter_version", "v0"),
            "last_training_time": meta.get("last_training_time", ""),
            "schema_version": meta.get("schema_version", SCHEMA_VERSION),
            "markov_hits": int(float(meta.get("markov_hits", "0"))),
            "lm_hits": int(float(meta.get("lm_hits", "0"))),
            "helper_hits": int(float(meta.get("helper_hits", "0"))),
            "total_messages": int(float(meta.get("total_messages", "0"))),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
