"""Text-normalization-aware CER/WER quality metrics for ASR round-trip filtering (Apache-2.0)."""

from __future__ import annotations

import re
import unicodedata

from nepali_tts.frontend.normalizer import normalize_nepali_text

_STRIP_PUNCT_RE = re.compile(r"[।॥,.?!;:'\"()\-–—]")
_SPACE_RE = re.compile(r"\s+")


def canonicalize_for_cer(text: str) -> str:
    """Normalize Nepali/English text for fair round-trip CER comparison."""
    norm = normalize_nepali_text(text)
    norm = unicodedata.normalize("NFC", norm).lower()
    norm = _STRIP_PUNCT_RE.sub(" ", norm)
    return _SPACE_RE.sub(" ", norm).strip()


def levenshtein_distance(seq_a: str, seq_b: str) -> int:
    """Standard dynamic-programming Levenshtein edit distance (O(min(m, n)) memory)."""
    if seq_a == seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, ch_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len(seq_b)
        for j, ch_b in enumerate(seq_b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) between reference and ASR transcript."""
    ref = canonicalize_for_cer(reference).replace(" ", "")
    hyp = canonicalize_for_cer(hypothesis).replace(" ", "")
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein_distance(ref, hyp) / float(len(ref))
