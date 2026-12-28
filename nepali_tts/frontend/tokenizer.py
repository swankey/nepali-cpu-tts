"""Unified Nepali + Nepanglish IPA Tokenizer & Frontend Pipeline (Apache-2.0).

Combines:
1. Nepali Text Normalizer (BS dates, numbers, currency, time, abbreviations)
2. Token-level Language Router (Devanagari vs Latin/English vs Punctuation)
3. Schwa-Aware Nepali G2P + Zero-GPL English G2P
4. Fixed, deterministic IPA symbol table (~78 tokens) shared by Matcha-TTS
   training (Colab Pro) and zero-PyTorch ONNX CPU inference.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from nepali_tts.frontend.english_g2p import EnglishG2P
from nepali_tts.frontend.nepali_g2p import NepaliG2P
from nepali_tts.frontend.normalizer import normalize_nepali_text

# ---------------------------------------------------------------------------
# Unified Nepali + English IPA Symbol Table (Fixed Order — Do Not Reorder!)
# ---------------------------------------------------------------------------
SPECIAL_TOKENS: List[str] = ["<pad>", "<bos>", "<eos>", "<unk>", " "]
PUNCTUATION_TOKENS: List[str] = ["।", ",", "?", "!", ".", "-", ";", ":"]

# Shared + Nepali + English IPA phonemes
IPA_PHONEMES: List[str] = [
    # Oral vowels & diphthongs
    "ʌ", "a", "i", "u", "e", "o", "æ", "ɔ", "ʌi", "ʌu", "eɪ", "ɔi",
    # Nasalized Nepali vowels
    "ʌ̃", "ã", "ĩ", "ũ", "ẽ", "õ", "ʌĩ", "ʌũ",
    # Velars
    "k", "kʰ", "ɡ", "ɡʱ", "ŋ",
    # Alveolar / Palatal affricates (Nepali ts/dz + English tʃ/dʒ)
    "ts", "tsʰ", "dz", "dzʱ", "tʃ", "dʒ",
    # Retroflexes
    "ʈ", "ʈʰ", "ɖ", "ɖʱ", "ɳ", "ɽ", "ɽʱ",
    # Dentals
    "t̪", "t̪ʰ", "d̪", "d̪ʱ", "n",
    # Labials & Labiodentals
    "p", "pʰ", "b", "bʱ", "m", "f", "v",
    # Approximants, Liquids, Sibilants, Glottal
    "j", "r", "l", "w", "s", "ʃ", "z", "ʒ", "ɦ",
]

SYMBOLS: List[str] = SPECIAL_TOKENS + PUNCTUATION_TOKENS + IPA_PHONEMES
SYMBOL_TO_ID: Dict[str, int] = {sym: idx for idx, sym in enumerate(SYMBOLS)}
ID_TO_SYMBOL: Dict[int, str] = {idx: sym for idx, sym in enumerate(SYMBOLS)}

PAD_ID = SYMBOL_TO_ID["<pad>"]
BOS_ID = SYMBOL_TO_ID["<bos>"]
EOS_ID = SYMBOL_TO_ID["<eos>"]
UNK_ID = SYMBOL_TO_ID["<unk>"]
SPACE_ID = SYMBOL_TO_ID[" "]

# Tokenizer regex splits Devanagari words (excluding danda U+0964/U+0965), Latin words, and punctuation cleanly
_TOKEN_RE = re.compile(
    r"([\u0900-\u0963\u0966-\u097f]+)|([A-Za-z]+(?:'[A-Za-z]+)?)|([।,?!.\-;:]+)"
)


class NepaliTTSFrontend:
    """End-to-end pure-Python frontend for Nepali + Nepanglish TTS."""

    def __init__(
        self,
        nepali_lexicon: Optional[Dict[str, List[str]]] = None,
        use_cmudict: bool = True,
    ) -> None:
        self.nepali_g2p = NepaliG2P(custom_lexicon=nepali_lexicon)
        self.english_g2p = EnglishG2P(use_cmudict=use_cmudict)

    @property
    def vocab_size(self) -> int:
        return len(SYMBOLS)

    def normalize(self, text: str, expand_numbers: bool = True) -> str:
        """Normalize raw Nepali/Nepanglish text into speakable Devanagari + English."""
        return normalize_nepali_text(text, expand_numbers=expand_numbers)

    def text_to_phonemes(self, text: str, normalize: bool = True) -> List[str]:
        """Convert input text to a sequence of unified IPA phoneme & punctuation tokens."""
        clean = self.normalize(text) if normalize else text
        tokens: List[str] = []

        for match in _TOKEN_RE.finditer(clean):
            ne_word, en_word, punct = match.groups()
            if ne_word:
                if tokens and tokens[-1] != " ":
                    tokens.append(" ")
                tokens.extend(self.nepali_g2p.word_to_phonemes(ne_word))
            elif en_word:
                if tokens and tokens[-1] != " ":
                    tokens.append(" ")
                tokens.extend(self.english_g2p.word_to_phonemes(en_word))
            elif punct:
                # Attach punctuation directly (compress repeated marks like '...')
                p_char = punct[0]
                if p_char in SYMBOL_TO_ID:
                    tokens.append(p_char)
                    tokens.append(" ")

        while tokens and tokens[-1] == " ":
            tokens.pop()
        return tokens

    def phonemes_to_ids(
        self,
        phonemes: List[str],
        add_bos_eos: bool = True,
        intersperse_blank: bool = True,
    ) -> List[int]:
        """Map IPA tokens to integer IDs (with optional blank interspersing for Matcha-TTS)."""
        ids = [SYMBOL_TO_ID.get(tok, UNK_ID) for tok in phonemes]
        if add_bos_eos:
            ids = [BOS_ID] + ids + [EOS_ID]
        if intersperse_blank:
            # Matcha-TTS / VITS standard: insert PAD_ID (0) between every phoneme token
            spaced: List[int] = [PAD_ID] * (len(ids) * 2 + 1)
            spaced[1::2] = ids
            return spaced
        return ids

    def text_to_ids(
        self,
        text: str,
        normalize: bool = True,
        add_bos_eos: bool = True,
        intersperse_blank: bool = True,
    ) -> Tuple[List[int], List[str]]:
        """Full pipeline: raw text -> (token_ids, ipa_phonemes)."""
        phonemes = self.text_to_phonemes(text, normalize=normalize)
        ids = self.phonemes_to_ids(
            phonemes,
            add_bos_eos=add_bos_eos,
            intersperse_blank=intersperse_blank,
        )
        return ids, phonemes

    @staticmethod
    def ids_to_tokens(ids: List[int]) -> List[str]:
        return [ID_TO_SYMBOL.get(i, "<unk>") for i in ids]

    @staticmethod
    def format_ipa(phonemes: List[str]) -> str:
        """Human-readable IPA string for debugging and evaluation logs."""
        parts: List[str] = []
        current: List[str] = []
        for tok in phonemes:
            if tok == " ":
                if current:
                    parts.append("".join(current))
                    current = []
            elif tok in PUNCTUATION_TOKENS:
                if current:
                    parts.append("".join(current))
                    current = []
                parts.append(tok)
            else:
                current.append(tok)
        if current:
            parts.append("".join(current))
        return " ".join(parts)
