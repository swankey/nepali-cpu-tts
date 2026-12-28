"""Text-normalization- & IPA-aware CER/PER quality metrics for ASR filtering (Apache-2.0)."""

from __future__ import annotations

import re
import unicodedata
from typing import Optional, Sequence

from nepali_tts.frontend.normalizer import normalize_nepali_text
from nepali_tts.frontend.tokenizer import PUNCTUATION_TOKENS, NepaliTTSFrontend

_STRIP_PUNCT_RE = re.compile(r"[।॥,.?!;:'\"()\-–—]")
_SPACE_RE = re.compile(r"\s+")
_SKIP_PHONEMES = set(PUNCTUATION_TOKENS) | {" "}


def canonicalize_for_cer(text: str) -> str:
    """Normalize Nepali/English text for fair round-trip CER comparison."""
    norm = normalize_nepali_text(text)
    norm = unicodedata.normalize("NFC", norm).lower()
    norm = _STRIP_PUNCT_RE.sub(" ", norm)
    return _SPACE_RE.sub(" ", norm).strip()


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Generic dynamic-programming Levenshtein distance for strings or token sequences."""
    if list(seq_a) == list(seq_b):
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i] + [0] * len(seq_b)
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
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


def compute_per(
    reference: str,
    hypothesis: str,
    frontend: Optional[NepaliTTSFrontend] = None,
) -> float:
    """Compute script-agnostic IPA Phoneme Error Rate (PER) for Nepanglish ASR gating.

    Solves Devanagari-vs-Latin script mismatch (e.g., reference 'Zoom meeting' vs
    ASR output 'जुम मिटिङ' compare nearly identically in unified IPA!).
    """
    fe = frontend or NepaliTTSFrontend(use_cmudict=False)
    ref_p = [p for p in fe.text_to_phonemes(reference, normalize=True) if p not in _SKIP_PHONEMES]
    hyp_p = [p for p in fe.text_to_phonemes(hypothesis, normalize=True) if p not in _SKIP_PHONEMES]
    if not ref_p:
        return 0.0 if not hyp_p else 1.0
    return levenshtein_distance(ref_p, hyp_p) / float(len(ref_p))
