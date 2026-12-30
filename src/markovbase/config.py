"""Configuration, GPU tier detection, memory budgets, and starter seed data."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import torch
except ImportError:  # pragma: no cover - CPU/test environments without torch
    torch = None  # type: ignore[assignment]


SCHEMA_VERSION = "1.0.0"

# Exact 15 friendly starter Q&A pairs for idempotent DB seeding
STARTER_SEED_PAIRS: List[Tuple[str, str]] = [
    (
        "hello",
        "Hey there! I'm MarkovBase, a tiny chatbot with a surprisingly big memory. How can I help today?",
    ),
    (
        "hi there",
        "Hi! Welcome to MarkovBase. Chat with me, ask a question, or help teach my memory new tricks!",
    ),
    (
        "who are you",
        "I'm MarkovBase, also known as GlorifiedMarkov! I blend a fast Markov chain with a tiny neural language model supervised by a helper AI.",
    ),
    (
        "what is markovbase",
        "MarkovBase is an experimental public chatbot that starts small, remembers approved replies in SQLite, and gradually improves through LoRA fine-tuning.",
    ),
    (
        "how do you work",
        "First my prompt-conditioned Markov chain checks for a good memory match on CPU. If it's unsure, my tiny base model tries, and a quantized Qwen Helper AI steps in when needed.",
    ),
    (
        "what is a markov chain",
        "A Markov chain predicts the next word using only the last one or two words! It's fast, quirky, and surprisingly expressive when seeded with good conversations.",
    ),
    (
        "tell me a joke",
        "Why did the Markov chain break up with its planner? Because it only cared about what happened right before!",
    ),
    (
        "tell me another joke",
        "Why do tiny language models love snacks? Because they always run out of context bytes!",
    ),
    (
        "what is ai",
        "Artificial intelligence is software that learns patterns from data to do tasks like language, vision, and reasoning—sometimes with just a tiny model and clever memory.",
    ),
    (
        "what is lora",
        "LoRA stands for Low-Rank Adaptation. Instead of updating every weight in a neural net, it trains tiny adapter matrices so I can learn cheaply right inside a single GPU.",
    ),
    (
        "can i teach you",
        "Yes! Leave the learning toggle on in the footer. When you send a safe, helpful message and our Helper AI approves the reply at 0.85 or higher, I learn from it.",
    ),
    (
        "are my messages private",
        "Other visitors never see your chat history, and we don't store raw IPs. Still, avoid sharing secrets because opted-in, approved replies help improve shared memory.",
    ),
    (
        "how are you",
        "Running smoothly on warm memory tables and small gradients! How is your day going?",
    ),
    (
        "thank you",
        "You're very welcome! Thanks for chatting with MarkovBase and keeping the feedback loop friendly.",
    ),
    (
        "goodbye",
        "Bye for now! Come back anytime to see what MarkovBase has learned.",
    ),
]


@dataclass
class GPUProfile:
    """Detected hardware capabilities and chosen model tier."""

    tier: str
    device_name: str
    cuda_available: bool
    vram_gb: float
    host_ram_gb: float
    compute_capability: Tuple[int, int]
    bf16_supported: bool
    recommended_helper_candidates: List[str]
    recommended_student_model: str
    allow_4bit: bool
    allow_fp8: bool
    notes: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "tier": self.tier,
            "device_name": self.device_name,
            "cuda_available": self.cuda_available,
            "vram_gb": round(self.vram_gb, 2),
            "host_ram_gb": round(self.host_ram_gb, 2),
            "compute_capability": f"{self.compute_capability[0]}.{self.compute_capability[1]}",
            "bf16_supported": self.bf16_supported,
            "recommended_helper_candidates": list(self.recommended_helper_candidates),
            "recommended_student_model": self.recommended_student_model,
            "allow_4bit": self.allow_4bit,
            "allow_fp8": self.allow_fp8,
            "notes": self.notes,
        }


def _detect_host_ram_gb() -> float:
    """Read total system RAM in GiB without requiring psutil."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return (pages * page_size) / (1024.0 ** 3)
    except (ValueError, OSError, AttributeError):
        return 0.0


def detect_gpu_profile() -> GPUProfile:
    """Inspect CUDA hardware and select safe, non-OOM model candidates.

    Policy:
      - Qwen/Qwen4-35B-A3B (4-bit NF4) is ONLY attempted on A100/H100 80 GB GPUs.
      - L4 24 GB and A100 40 GB fall back to compatible 4-bit Qwen Instruct models (7B-14B).
      - FP8 is NEVER forced on 24 GB or 40 GB GPUs.
    """
    host_ram_gb = _detect_host_ram_gb()

    if torch is None or not torch.cuda.is_available():
        return GPUProfile(
            tier="cpu",
            device_name="CPU (no CUDA GPU detected)",
            cuda_available=False,
            vram_gb=0.0,
            host_ram_gb=host_ram_gb,
            compute_capability=(0, 0),
            bf16_supported=False,
            recommended_helper_candidates=[],
            recommended_student_model="Qwen/Qwen2.5-0.5B",
            allow_4bit=False,
            allow_fp8=False,
            notes="Running in CPU degraded mode: Markov fast-path active; GPU models disabled by default.",
        )

    props = torch.cuda.get_device_properties(0)
    name = props.name
    vram_gb = props.total_memory / (1024.0 ** 3)
    cc = (props.major, props.minor)
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported()) and cc[0] >= 8
    except Exception:
        bf16_ok = cc[0] >= 8

    # Qwen4-35B-A3B has ~35B main params + ~20.5B PLE n-gram table (~57B total weights).
    # Restrict primary candidate strictly to 80 GB-class GPUs (>= 72 GiB reported).
    if vram_gb >= 72.0:
        return GPUProfile(
            tier="a100_80",
            device_name=name,
            cuda_available=True,
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            compute_capability=cc,
            bf16_supported=bf16_ok,
            recommended_helper_candidates=[
                "Qwen/Qwen4-35B-A3B",
                "Qwen/Qwen3-14B",
                "Qwen/Qwen2.5-14B-Instruct",
                "Qwen/Qwen2.5-7B-Instruct",
            ],
            recommended_student_model="Qwen/Qwen2.5-1.5B",
            allow_4bit=True,
            allow_fp8=False,  # Keep NF4 default for predictable memory headroom
            notes="80 GB class detected: Qwen4-35B-A3B 4-bit NF4 eligible (checked for arch/RAM compatibility).",
        )

    if vram_gb >= 36.0:
        return GPUProfile(
            tier="a100_40",
            device_name=name,
            cuda_available=True,
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            compute_capability=cc,
            bf16_supported=bf16_ok,
            recommended_helper_candidates=[
                "Qwen/Qwen3-14B",
                "Qwen/Qwen2.5-14B-Instruct",
                "Qwen/Qwen3-8B",
                "Qwen/Qwen2.5-7B-Instruct",
            ],
            recommended_student_model="Qwen/Qwen2.5-0.5B",
            allow_4bit=True,
            allow_fp8=False,
            notes="40 GB class detected: skipping Qwen4-35B-A3B and FP8; using 4-bit NF4 14B/8B Instruct fallback.",
        )

    if vram_gb >= 20.0:
        return GPUProfile(
            tier="l4_24",
            device_name=name,
            cuda_available=True,
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            compute_capability=cc,
            bf16_supported=bf16_ok,
            recommended_helper_candidates=[
                "Qwen/Qwen3-8B",
                "Qwen/Qwen2.5-7B-Instruct",
                "Qwen/Qwen3-4B",
            ],
            recommended_student_model="Qwen/Qwen2.5-0.5B",
            allow_4bit=True,
            allow_fp8=False,
            notes="24 GB class detected (e.g. L4): FP8 disabled; using 4-bit NF4 7B-8B Instruct fallback.",
        )

    if vram_gb >= 12.0:
        return GPUProfile(
            tier="t4_16",
            device_name=name,
            cuda_available=True,
            vram_gb=vram_gb,
            host_ram_gb=host_ram_gb,
            compute_capability=cc,
            bf16_supported=False,
            recommended_helper_candidates=[
                "Qwen/Qwen3-4B",
                "Qwen/Qwen2.5-3B-Instruct",
                "Qwen/Qwen2.5-1.5B-Instruct",
            ],
            recommended_student_model="Qwen/Qwen2.5-0.5B",
            allow_4bit=True,
            allow_fp8=False,
            notes="16 GB class detected (e.g. T4): using FP16 Student + 4-bit NF4 3B-4B Helper fallback.",
        )

    return GPUProfile(
        tier="low_vram",
        device_name=name,
        cuda_available=True,
        vram_gb=vram_gb,
        host_ram_gb=host_ram_gb,
        compute_capability=cc,
        bf16_supported=bf16_ok,
        recommended_helper_candidates=[
            "Qwen/Qwen2.5-1.5B-Instruct",
        ],
        recommended_student_model="Qwen/Qwen2.5-0.5B",
        allow_4bit=True,
        allow_fp8=False,
        notes="Low VRAM GPU (<12 GB): using compact 1.5B Helper + 0.5B Student.",
    )


@dataclass
class MarkovBaseConfig:
    """Central runtime configuration and memory budgets."""

    # Storage
    db_path: Path = field(
        default_factory=lambda: Path(os.getenv("MARKOVBASE_DB_PATH", "markovbase.sqlite3"))
    )
    adapter_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MARKOVBASE_ADAPTER_DIR", "markovbase_adapters"))
    )

    # Server & concurrency (~100 concurrent WebSocket visitors)
    host: str = os.getenv("MARKOVBASE_HOST", "0.0.0.0")
    port: int = int(os.getenv("MARKOVBASE_PORT", "8000"))
    max_ws_connections: int = int(os.getenv("MARKOVBASE_MAX_WS", "150"))
    gpu_queue_max_size: int = int(os.getenv("MARKOVBASE_GPU_QUEUE_SIZE", "24"))
    gpu_job_timeout_sec: float = float(os.getenv("MARKOVBASE_GPU_TIMEOUT_SEC", "45.0"))

    # Security & rate limits
    hmac_secret: bytes = field(
        default_factory=lambda: (
            os.getenv("MARKOVBASE_HMAC_SECRET", "").encode("utf-8")
            if os.getenv("MARKOVBASE_HMAC_SECRET")
            else secrets.token_bytes(32)
        )
    )
    max_message_chars: int = 500
    max_ws_payload_bytes: int = 8192
    max_reply_chars: int = 400
    rate_limit_cooldown_sec: float = 5.0
    rate_limit_per_min: int = 10
    rate_limit_per_hour: int = 100

    # Markov acceptance thresholds & authentic babble/learning behavior
    chat_mode: str = field(
        default_factory=lambda: os.getenv("MARKOVBASE_MODE", "markov_first").strip().lower()
    )  # "markov_first" | "pure_markov"
    seed_mode: str = field(
        default_factory=lambda: os.getenv("MARKOVBASE_SEED_MODE", "starter").strip().lower()
    )  # "starter" (15 pairs) | "minimal" (3 pairs) | "empty" (0 pairs - pure blank slate)
    markov_confidence_threshold: float = 0.65
    markov_min_transitions: int = 3
    markov_max_tokens: int = 50
    markov_babble_enabled: bool = field(
        default_factory=lambda: os.getenv("MARKOVBASE_MARKOV_BABBLE", "1") == "1"
    )
    markov_learn_user_messages: bool = field(
        default_factory=lambda: os.getenv("MARKOVBASE_LEARN_USER_MESSAGES", "1") == "1"
    )

    # Helper AI & Student memory budgets (conservative defaults)
    helper_max_context_tokens: int = 2048
    helper_max_new_tokens: int = 256
    student_max_context_tokens: int = 768  # 512-1024 range
    student_max_new_tokens: int = 128

    # Learning & Micro-LoRA (Student-first: only Helper-APPROVED Student replies learn by default)
    learn_approval_threshold: float = 0.85
    allow_helper_distillation: bool = field(
        default_factory=lambda: os.getenv("MARKOVBASE_ALLOW_HELPER_DISTILLATION", "0") == "1"
    )
    enable_helper_ai: bool = field(
        default_factory=lambda: os.getenv("MARKOVBASE_ENABLE_HELPER", "1") == "1"
    )
    student_few_shot_examples: int = 3
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_trigger_new_pairs: int = 16
    lora_max_batch_pairs: int = 32
    lora_epochs: int = 1
    lora_lr: float = 1e-5
    lora_grad_accum: int = 2
    lora_max_grad_norm: float = 1.0

    # Optional overrides
    helper_model_override: Optional[str] = field(
        default_factory=lambda: os.getenv("MARKOVBASE_HELPER_MODEL") or None
    )
    student_model_override: Optional[str] = field(
        default_factory=lambda: os.getenv("MARKOVBASE_STUDENT_MODEL") or None
    )
    load_models_on_cpu: bool = field(
        default_factory=lambda: os.getenv("MARKOVBASE_LOAD_CPU_MODELS", "0") == "1"
    )
    ngrok_auth_token: Optional[str] = field(
        default_factory=lambda: os.getenv("NGROK_AUTHTOKEN") or None
    )

    # Detected hardware profile
    gpu_profile: GPUProfile = field(default_factory=detect_gpu_profile)

    def resolved_helper_candidates(self) -> List[str]:
        if self.helper_model_override:
            chain = [self.helper_model_override]
            for c in self.gpu_profile.recommended_helper_candidates:
                if c not in chain:
                    chain.append(c)
            return chain
        return list(self.gpu_profile.recommended_helper_candidates)

    def resolved_student_model(self) -> str:
        return self.student_model_override or self.gpu_profile.recommended_student_model

    def safe_public_summary(self) -> Dict[str, object]:
        """Return non-sensitive config summary safe to expose via /health or /stats."""
        return {
            "schema_version": SCHEMA_VERSION,
            "gpu_tier": self.gpu_profile.tier,
            "vram_gb": round(self.gpu_profile.vram_gb, 2),
            "enable_helper_ai": self.enable_helper_ai,
            "allow_helper_distillation": self.allow_helper_distillation,
            "student_few_shot_examples": self.student_few_shot_examples,
            "helper_ctx": self.helper_max_context_tokens,
            "helper_max_new": self.helper_max_new_tokens,
            "student_ctx": self.student_max_context_tokens,
            "student_max_new": self.student_max_new_tokens,
            "lora_trigger_pairs": self.lora_trigger_new_pairs,
            "max_ws_connections": self.max_ws_connections,
            "gpu_queue_max_size": self.gpu_queue_max_size,
        }
