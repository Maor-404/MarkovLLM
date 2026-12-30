"""Prompt-conditioned Markov Chain engine (CPU fast-path).

Note: The returned `confidence` value is a heuristic routing score in [0.0, 1.0],
NOT a calibrated probability.
"""

from __future__ import annotations

import difflib
import random
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .database import BOS_TOKEN, EOS_TOKEN, MarkovDatabase, tokenize_for_markov

STOPWORDS = frozenset(
    {"the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "on", "for", "and", "or", "it", "this", "that"}
)
END_PUNCTUATION = frozenset({".", "!", "?"})
NO_SPACE_BEFORE = frozenset({".", ",", "!", "?", ";", ":"})


def normalize_prompt(text: str) -> str:
    """Lowercase and strip punctuation/extra spaces for similarity matching."""
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _content_tokens(normalized: str) -> List[str]:
    tokens = normalized.split()
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered if filtered else tokens


def prompt_similarity(query: str, candidate: str) -> float:
    """Compute exact or token-overlap similarity in [0.0, 1.0]."""
    q_norm = normalize_prompt(query)
    c_norm = normalize_prompt(candidate)
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 1.0

    q_tokens = set(_content_tokens(q_norm))
    c_tokens = set(_content_tokens(c_norm))
    if not q_tokens or not c_tokens:
        return 0.0

    inter = len(q_tokens & c_tokens)
    union = len(q_tokens | c_tokens)
    jaccard = inter / union
    overlap_coeff = inter / min(len(q_tokens), len(c_tokens))
    # Gentle fuzzy ratio boost for minor typos (e.g., "hllo", "whu are u")
    seq_ratio = difflib.SequenceMatcher(None, q_norm, c_norm).ratio()
    if inter == 0:
        return round(min(0.45, seq_ratio * 0.55), 4)
    score = 0.45 * jaccard + 0.35 * overlap_coeff + 0.20 * seq_ratio
    return round(min(0.99, score), 4)


def detokenize(tokens: Sequence[str]) -> str:
    """Join word and punctuation tokens into clean readable text."""
    out: List[str] = []
    for tok in tokens:
        if tok in {BOS_TOKEN, EOS_TOKEN}:
            continue
        if tok in NO_SPACE_BEFORE and out:
            out[-1] = out[-1] + tok
        else:
            out.append(tok)
    return " ".join(out).strip()


def is_repetitive_text(tokens: Sequence[str]) -> bool:
    """Reject outputs with immediate token loops, repeated trigrams, or low lexical diversity."""
    words = [t.lower() for t in tokens if re.match(r"[A-Za-z0-9]", t)]
    if not words:
        return True
    # 3 identical words in a row
    for i in range(2, len(words)):
        if words[i] == words[i - 1] == words[i - 2]:
            return True
    # Repeated trigram anywhere
    if len(words) >= 6:
        seen_trigrams = set()
        for i in range(len(words) - 2):
            tri = (words[i], words[i + 1], words[i + 2])
            if tri in seen_trigrams:
                return True
            seen_trigrams.add(tri)
    if len(words) >= 8 and (len(set(words)) / len(words)) < 0.55:
        return True
    return False


@dataclass
class MarkovResponse:
    """Result from prompt-conditioned Markov generation."""

    text: str
    confidence: float  # Heuristic routing score, NOT a calibrated probability
    transitions: int
    trigram_hits: int
    bigram_hits: int
    similarity: float
    matched_prompt: str
    accepted: bool
    reason: str


class MarkovEngine:
    """Prompt-conditioned trigram/bigram Markov chain backed by SQLite."""

    def __init__(
        self,
        db: MarkovDatabase,
        *,
        confidence_threshold: float = 0.65,
        min_transitions: int = 3,
        max_tokens: int = 50,
        max_chars: int = 400,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.db = db
        self.confidence_threshold = confidence_threshold
        self.min_transitions = min_transitions
        self.max_tokens = max_tokens
        self.max_chars = max_chars
        self._rng = rng or random.Random()

    def _weighted_choice(self, options: Sequence[Tuple[str, int]]) -> Optional[Tuple[str, int]]:
        if not options:
            return None
        total = sum(max(1, freq) for _, freq in options)
        pick = self._rng.uniform(0.0, float(total))
        upto = 0.0
        for tok, freq in options:
            w = float(max(1, freq))
            upto += w
            if pick <= upto:
                return tok, freq
        return options[-1]

    def find_best_match(self, user_message: str) -> Tuple[float, str, str]:
        """Return (similarity, matched_user_prompt, matched_assistant_reply)."""
        qa_pairs = self.db.get_approved_qa_pairs()
        best_sim = 0.0
        best_u = ""
        best_a = ""
        for u_text, a_text in qa_pairs:
            sim = prompt_similarity(user_message, u_text)
            if sim > best_sim:
                best_sim = sim
                best_u = u_text
                best_a = a_text
                if sim == 1.0:
                    break
        return best_sim, best_u, best_a

    def generate(self, user_message: str) -> MarkovResponse:
        """Attempt a prompt-conditioned Markov reply without touching the GPU."""
        sim, matched_u, matched_a = self.find_best_match(user_message)
        if sim < 0.40 or not matched_a:
            return MarkovResponse(
                text="",
                confidence=round(sim * 0.5, 4),
                transitions=0,
                trigram_hits=0,
                bigram_hits=0,
                similarity=sim,
                matched_prompt=matched_u,
                accepted=False,
                reason="low_prompt_similarity",
            )

        seed_tokens = tokenize_for_markov(matched_a)
        if not seed_tokens:
            return MarkovResponse(
                text="",
                confidence=0.0,
                transitions=0,
                trigram_hits=0,
                bigram_hits=0,
                similarity=sim,
                matched_prompt=matched_u,
                accepted=False,
                reason="empty_seed_tokens",
            )

        # Try up to 3 fast CPU rollouts so a single unlucky loop doesn't force GPU/Helper fallback
        last_result: Optional[MarkovResponse] = None
        for _attempt in range(3):
            candidate_res = self._sample_once(sim, matched_u, matched_a, seed_tokens)
            if candidate_res.accepted:
                return candidate_res
            last_result = candidate_res
            if candidate_res.reason not in {"repetitive_output", "too_few_transitions", "reply_too_long"}:
                return candidate_res
        return last_result  # type: ignore[return-value]

    def _sample_once(
        self,
        sim: float,
        matched_u: str,
        matched_a: str,
        seed_tokens: Sequence[str],
    ) -> MarkovResponse:
        # Anchor start using the matched approved reply's opening token(s)
        generated: List[str] = [seed_tokens[0]]
        history = [BOS_TOKEN, seed_tokens[0]]
        transitions = 0
        trigram_hits = 0
        bigram_hits = 0
        freq_sum = 0

        for _ in range(self.max_tokens - 1):
            tri_ctx = f"{history[-2].lower()} {history[-1].lower()}"
            uni_ctx = history[-1].lower()

            options = self.db.get_transitions(tri_ctx)
            used_trigram = False
            if options:
                used_trigram = True
            else:
                options = self.db.get_transitions(uni_ctx)

            # Avoid premature EOS before minimum transitions if another option exists
            if transitions < self.min_transitions and options:
                non_eos = [(t, f) for t, f in options if t != EOS_TOKEN]
                if non_eos:
                    options = non_eos

            chosen = self._weighted_choice(options)
            if chosen is None:
                break
            nxt_tok, nxt_freq = chosen
            if nxt_tok == EOS_TOKEN:
                break

            candidate = generated + [nxt_tok]
            candidate_text = detokenize(candidate)
            if len(candidate_text) >= self.max_chars:
                break

            generated.append(nxt_tok)
            history.append(nxt_tok)
            transitions += 1
            freq_sum += nxt_freq
            if used_trigram:
                trigram_hits += 1
            else:
                bigram_hits += 1

            if nxt_tok in END_PUNCTUATION and transitions >= self.min_transitions:
                # Allow short multi-sentence greetings to continue only if matched seed was longer
                if len(generated) >= min(len(seed_tokens), 12):
                    break

        text = detokenize(generated)
        if not text:
            return MarkovResponse(
                text="",
                confidence=0.0,
                transitions=0,
                trigram_hits=0,
                bigram_hits=0,
                similarity=sim,
                matched_prompt=matched_u,
                accepted=False,
                reason="empty_output",
            )

        if is_repetitive_text(generated):
            return MarkovResponse(
                text=text,
                confidence=0.25,
                transitions=transitions,
                trigram_hits=trigram_hits,
                bigram_hits=bigram_hits,
                similarity=sim,
                matched_prompt=matched_u,
                accepted=False,
                reason="repetitive_output",
            )

        if transitions < self.min_transitions:
            return MarkovResponse(
                text=text,
                confidence=round(0.35 * sim, 4),
                transitions=transitions,
                trigram_hits=trigram_hits,
                bigram_hits=bigram_hits,
                similarity=sim,
                matched_prompt=matched_u,
                accepted=False,
                reason="too_few_transitions",
            )

        if len(text) >= self.max_chars:
            return MarkovResponse(
                text=text[: self.max_chars],
                confidence=0.30,
                transitions=transitions,
                trigram_hits=trigram_hits,
                bigram_hits=bigram_hits,
                similarity=sim,
                matched_prompt=matched_u,
                accepted=False,
                reason="reply_too_long",
            )

        trigram_ratio = trigram_hits / max(1, transitions)
        support_score = min(1.0, (freq_sum / max(1, transitions)) / 2.0)
        # Heuristic confidence (explicitly NOT a calibrated probability)
        confidence = round(
            min(1.0, 0.62 * sim + 0.25 * trigram_ratio + 0.13 * support_score),
            4,
        )
        accepted = confidence >= self.confidence_threshold
        reason = "accepted" if accepted else "below_confidence_threshold"

        return MarkovResponse(
            text=text,
            confidence=confidence,
            transitions=transitions,
            trigram_hits=trigram_hits,
            bigram_hits=bigram_hits,
            similarity=sim,
            matched_prompt=matched_u,
            accepted=accepted,
            reason=reason,
        )

    def _pick_rare_keyword(self, user_message: str) -> Optional[str]:
        """MegaHAL-inspired keyword selector: pick the visitor's rarest known content word."""
        tokens_in = [
            t.lower()
            for t in tokenize_for_markov(user_message)
            if re.match(r"[A-Za-z0-9]", t) and t.lower() not in STOPWORDS
        ]
        scored: List[Tuple[int, str]] = []
        seen = set()
        for w in tokens_in:
            if w in seen:
                continue
            seen.add(w)
            freq = self.db.get_token_frequency(w)
            if freq > 0:
                scored.append((freq, w))
        if not scored:
            return None
        scored.sort(key=lambda pair: pair[0])
        min_freq = scored[0][0]
        # Randomly choose among rare words close to the rarest frequency
        rarest_pool = [w for f, w in scored if f <= max(min_freq * 2, min_freq + 1)]
        return self._rng.choice(rarest_pool)

    def babble(self, user_message: str) -> MarkovResponse:
        """Generate authentic MegaHAL-style bidirectional Markov babble from SQLite memory.

        Combines three classic Markov chatbot techniques:
          1. Rare-keyword seeding (MegaHAL): anchors on the lowest-frequency content word
             shared with the visitor's message, else falls back to a weighted __bos__ start.
          2. Bidirectional walk (MegaHAL / Cobe): expands BOTH backward (__r2__/__r1__) to
             __bos__ and forward (trigram/bigram) to __eos__, then stitches them together.
          3. Entropy-safe soft EOS ramping (Automaton2000): suppresses early EOS before
             min_transitions and boosts EOS probability near the length cap.
        """
        keyword = self._pick_rare_keyword(user_message)
        if not keyword:
            bos_opts = [(t, f) for t, f in self.db.get_transitions(BOS_TOKEN) if t not in {EOS_TOKEN, BOS_TOKEN}]
            picked_bos = self._weighted_choice(bos_opts)
            if picked_bos is not None:
                keyword = picked_bos[0]

        if not keyword:
            return MarkovResponse(
                text="... (0 words learned yet — say something friendly to teach me my first words!)",
                confidence=0.0,
                transitions=0,
                trigram_hits=0,
                bigram_hits=0,
                similarity=0.0,
                matched_prompt="",
                accepted=False,
                reason="empty_memory",
            )

        # Preserve natural casing for the anchor if available
        anchor_display = keyword
        for tok in tokenize_for_markov(user_message):
            if tok.lower() == keyword:
                anchor_display = tok
                break

        max_side = max(8, min(self.max_tokens // 2, 18))
        transitions = 0
        trigram_hits = 0
        bigram_hits = 0

        # 1. Backward walk from keyword -> __bos__
        back_tokens: List[str] = []
        back_hist = [EOS_TOKEN, keyword]
        for step in range(max_side):
            r2_ctx = f"__r2__ {back_hist[-2].lower()} {back_hist[-1].lower()}"
            r1_ctx = f"__r1__ {back_hist[-1].lower()}"
            use_r2 = self._rng.random() < 0.40
            options: List[Tuple[str, int]] = []
            used_tri = False
            if use_r2:
                options = self.db.get_transitions(r2_ctx)
                used_tri = bool(options)
            if not options:
                options = self.db.get_transitions(r1_ctx)
                used_tri = False
            if not options:
                break

            # Automaton2000 soft stop ramp toward __bos__
            if step >= max_side - 5:
                boosted = [
                    (t, f * (3 if t == BOS_TOKEN else 1))
                    for t, f in options
                ]
                options = boosted

            chosen = self._weighted_choice(options)
            if chosen is None or chosen[0] in {BOS_TOKEN, EOS_TOKEN}:
                break
            prev_tok = chosen[0]
            back_tokens.append(prev_tok)
            back_hist.append(prev_tok)
            transitions += 1
            if used_tri:
                trigram_hits += 1
            else:
                bigram_hits += 1

        # 2. Forward walk from keyword -> __eos__
        fwd_tokens: List[str] = []
        fwd_seed_prev = back_tokens[0] if back_tokens else BOS_TOKEN
        fwd_hist = [fwd_seed_prev, anchor_display]
        for step in range(max_side):
            tri_ctx = f"{fwd_hist[-2].lower()} {fwd_hist[-1].lower()}"
            uni_ctx = fwd_hist[-1].lower()
            use_tri = self._rng.random() < 0.40
            options = []
            used_tri = False
            if use_tri:
                options = self.db.get_transitions(tri_ctx)
                used_tri = bool(options)
            if not options:
                options = self.db.get_transitions(uni_ctx)
                used_tri = False
            if not options:
                break

            if transitions + len(fwd_tokens) < self.min_transitions:
                non_eos = [(t, f) for t, f in options if t not in {EOS_TOKEN, BOS_TOKEN}]
                if non_eos:
                    options = non_eos
            elif step >= max_side - 5:
                options = [(t, f * (3 if t == EOS_TOKEN else 1)) for t, f in options]

            chosen = self._weighted_choice(options)
            if chosen is None or chosen[0] in {EOS_TOKEN, BOS_TOKEN}:
                break
            nxt_tok = chosen[0]
            fwd_tokens.append(nxt_tok)
            fwd_hist.append(nxt_tok)
            transitions += 1
            if used_tri:
                trigram_hits += 1
            else:
                bigram_hits += 1

            if nxt_tok in END_PUNCTUATION and transitions >= max(5, self.min_transitions):
                if self._rng.random() < 0.72:
                    break

        combined = list(reversed(back_tokens)) + [anchor_display] + fwd_tokens
        text = detokenize(combined)
        if len(text) >= self.max_chars:
            text = text[: self.max_chars - 1].rsplit(" ", 1)[0] + "…"
        if text and text[0].islower():
            text = text[0].upper() + text[1:]

        return MarkovResponse(
            text=text,
            confidence=round(min(0.60, 0.12 + 0.03 * min(transitions, 12)), 4),
            transitions=transitions,
            trigram_hits=trigram_hits,
            bigram_hits=bigram_hits,
            similarity=0.0,
            matched_prompt=keyword,
            accepted=False,
            reason="babble",
        )

    def learn(self, approved_assistant_reply: str) -> int:
        """Record forward & reverse transitions from approved reply or screened visitor message."""
        return self.db.add_markov_transitions(approved_assistant_reply)
