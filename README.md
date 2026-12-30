# MarkovBase (GlorifiedMarkov)

> *A tiny chatbot with a surprisingly big memory.*

**MarkovBase** is a free-to-access, public multi-user experimental chatbot (`~100` concurrent WebSocket visitors) where **the Student IS the chatbot**: a SQLite-backed prompt-conditioned **Markov chain** paired with a **tiny pretrained base causal LM (`Qwen/Qwen2.5-0.5B`) + LoRA**.

An optional quantized **Qwen Helper AI** acts strictly as a **safety bouncer & rare fallback** — **never** the primary bot, and by default (`allow_helper_distillation=False`) its `REPLACE` fallback replies are **not** written into Markov's memory or LoRA buffer. Set `MARKOVBASE_ENABLE_HELPER=0` to run pure Student mode with zero Helper AI loaded.

## Quick Start (Google Colab — No Repo Clone Needed)

1. Open [`notebooks/MarkovBase_Colab.ipynb`](notebooks/MarkovBase_Colab.ipynb) in Google Colab.
2. Select a GPU runtime (`Runtime -> Change runtime type`):
   - **Student (Primary Chatbot on all tiers):** Prompt-conditioned Markov chain (CPU fast-path) + non-instruct base LM (`Qwen/Qwen2.5-0.5B` on T4/L4/A100-40, or `Qwen/Qwen2.5-1.5B` on A100-80) with dynamic LoRA (`r=8`, `alpha=16`, `dropout=0.05`).
   - **Optional Helper AI (Safety Bouncer & Rare Fallback only):**
     - **A100 80 GB:** Checks `Qwen/Qwen4-35B-A3B` (4-bit NF4 via `AutoModelForMultimodalLM` + `AutoProcessor`, `reasoning_effort="off"`) with fallback to `Qwen/Qwen3-14B` / `Qwen2.5-14B-Instruct`.
     - **A100 40 GB:** `Qwen/Qwen3-14B` (4-bit NF4, `enable_thinking=False`) / `Qwen/Qwen2.5-14B-Instruct`. Never forces FP8.
     - **L4 24 GB:** `Qwen/Qwen3-8B` (4-bit NF4) / `Qwen/Qwen2.5-7B-Instruct`. Never forces FP8.
     - **T4 16 GB:** `Qwen/Qwen3-4B` (4-bit NF4) / `Qwen/Qwen2.5-3B-Instruct`.
     - **CPU-only:** Safe degraded mode with live Markov fast-path & full Web UI.
3. Run Cells **1 → 14** in order. Cell 14 verifies local `/health` and opens a free public HTTPS/WebSocket tunnel with automatic failover:
   `cloudflared` (HTTP/2 + IPv4) → `pinggy` (`free.pinggy.io:443`, no account/install) → `localhost.run` (no account/install) → `pyngrok` (optional `NGROK_AUTHTOKEN` secret).
   If Cloudflare is blocked in your browser/ISP, set `MARKOVBASE_TUNNEL_PROVIDER=pinggy` (or `localhost_run`) or run `switch_tunnel("pinggy")` inside Colab without losing state.

## Architecture

```text
Visitor Browser (HTML/CSS/JS, #1F1F1F)
       │  WebSocket /ws  (≤ 8 KB, rate-limited, HMAC IP hash)
       ▼
FastAPI Backend (~100 concurrent WS, security headers)
       │
       ├── 1. Input Validation, Spam & Prompt-Injection Guardrails
       ├── 2. [CPU Fast-Path] [STUDENT] Prompt-Conditioned Markov Chain (bypasses GPU lock!)
       │         └─ accepted if confidence ≥ 0.65, ≥ 3 transitions, non-repetitive, < 400 chars
       └── 3. Bounded Single GPU Queue (live position updates over WS)
                 ├─ [STUDENT] Tiny Base LM + LoRA (BF16/FP16, bare User:/Assistant: prompt)
                 ├─ [HELPER AI] Optional Safety Bouncer (APPROVE-biased; fallback ONLY on failure/safety)
                 └─ Learning Gate (opt-in ∧ Helper APPROVES Student reply ∧ score ≥ 0.85)
                       ├─ Immediate SQLite markov_transitions + training_buffer update ("Learned ✓")
                       └─ Micro-LoRA every 16 newly approved pairs (batch ≤ 32, replay, rollback on error)
```

## How MarkovBase Actually Learns (Classic Chatbot + Continual ML Research)

Grounded in classic Markov chatterbot engineering (**MegaHAL**, **Automaton2000**, **Baeldung**) and continual LoRA research:

1. **100% blank slate (`0` pre-loaded Q&A, `0` words, `0` few-shot prompts):**
   - Starts completely empty and speaks `"0 words learned yet"` until humans send real messages and teach it manually.
2. **MegaHAL-style rare-keyword seeding:**
   - On novel messages, picks the **lowest-frequency** shared content word in the visitor's message (highest information content) instead of common stopwords.
3. **Bidirectional forward + backward walk:**
   - Expands **both backward** (`__r2__` / `__r1__` keys stored in `markov_transitions`) to `__bos__` and **forward** (trigram / bigram) to `__eos__`, stitching them into natural fragments that evolve from gibberish to coherent speech as frequencies accumulate.
4. **Automaton2000 guardrails (no self-poisoning & soft EOS ramping):**
   - The bot **never** learns its own generated gibberish (prevents runaway feedback loops).
   - Softly boosts `__bos__` / `__eos__` probabilities near the length cap while suppressing premature stops below 3 transitions.
5. **Dual-track safe learning:**
   - Screened, opted-in visitor messages (no URLs, HTML/script tags, spam, or prompt injection) update **`markov_transitions`** live (`Learned ✓`, growing `Vocab Size` immediately!).
   - Neural **Micro-LoRA** `training_buffer` stays high quality: only Helper-approved `STUDENT_LM` replies (`quality_score ≥ 0.85`), mixed with experience replay to prevent catastrophic forgetting.
   - Optional Helper `REPLACE` fallbacks **never** overwrite Student memory by default (`allow_helper_distillation=False`).

## SQLite Schema (`markovbase.sqlite3`)

Configured with `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=5000`, and a single writer lock:

- `markov_transitions`: `(id, context, next_token, frequency, created_at, updated_at, UNIQUE(context, next_token))`
- `chat_history`: `(id, session_id, user_message, assistant_reply, responder, quality_score, learned, moderation_status, created_at)`
- `training_buffer`: `(id, chat_id FK, user_text, assistant_text, quality_score, moderation_status, training_status, source, created_at, trained_at)`
- `runtime_metadata`: `(key PK, value, updated_at)`

Starts completely empty (`0` Q&A pairs, `0` Markov words) so the AI learns 100% manually from visitors.

## Repository Structure

```text
.
├── LICENSE
├── .gitignore
├── README.md
├── pyproject.toml
├── requirements.txt
├── notebooks/
│   └── MarkovBase_Colab.ipynb   # Self-contained 14-cell Google Colab notebook
├── scripts/
│   └── build_notebook.py        # Rebuilds the notebook from src/ and web/
├── src/
│   └── markovbase/
│       ├── __init__.py
│       ├── config.py            # GPU detection, memory budgets, starter seed
│       ├── database.py          # SQLite WAL layer, FK, single writer lock
│       ├── markov.py            # Prompt-conditioned trigram/bigram Markov engine
│       ├── models.py            # Qwen4/Qwen3/Qwen2.5 Helper & Student LoRA engines
│       ├── router.py            # Hybrid router, bounded GPU queue, Micro-LoRA scheduler
│       ├── security.py          # Validation, HMAC IP hashing, rate limits, injection defense
│       ├── server.py            # FastAPI backend & WebSocket manager
│       ├── tui.py               # Owner-only dark TUI (visitors, every chat, Qwen spotlight)
│       └── tunnel.py            # cloudflared HTTP/2 + pinggy + localhost.run + pyngrok fallback
├── web/
│   └── index.html               # Minimalist #1F1F1F retro frontend (zero external CDN deps)
└── tests/
    └── test_markovbase.py       # Unit, integration, privacy, & 100-WS concurrency tests
```

## Security & Privacy Guardrails

- **No raw IPs stored:** Client IPs are HMAC-SHA256 hashed per runtime secret.
- **Rate limits:** 1 msg / 5s, 10/min, 100/hr per client & IP hash, plus duplicate-burst suppression.
- **Payload bounds:** Max 500 chars/message and 8 KB WebSocket payload.
- **Prompt-injection defense:** Untrusted delimiter fencing + heuristic pre-screening + strict Pydantic JSON validation (`REJECT`/`MODERATE` always force `learnable=false`).
- **Session privacy:** Broadcasts send aggregate public stats only; `/api/history` is strictly scoped by validated opaque `session_id` and never exposes DB row IDs or other visitors' chats.
- **Honest UI badges:** User messages show `Learned ✓` only after an actual write to `training_buffer` + `markov_transitions`, otherwise `Skipped`.

## Local Development & Tests

```bash
pip install -e . pytest pytest-asyncio httpx websockets
pytest -v
python3 scripts/build_notebook.py
```

To run the server locally in CPU degraded mode (Markov fast-path + live UI):

```bash
python3 -m uvicorn --factory markovbase.server:create_app --host 127.0.0.1 --port 8000
```

## License

MIT License — Copyright (c) 2026 Maor Duha.
