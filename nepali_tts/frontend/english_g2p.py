"""Commercial-Safe English G2P for Nepanglish Code-Switching (Apache-2.0).

Maps English words appearing inside Nepali sentences (e.g., 'Zoom', 'meeting',
'deadline', 'payment', 'download') into our shared Nepali+English IPA inventory.

Hierarchy:
1. Built-in curated Nepanglish English lexicon (zero dependencies, instant)
2. Optional `cmudict` (BSD/public domain) when installed -> mapped ARPAbet to IPA
3. Pure-Python letter-to-sound fallback for unseen English words / acronyms
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

# ARPAbet (CMUdict) -> Unified IPA symbols compatible with our Nepali inventory
ARPABET_TO_IPA: Dict[str, str] = {
    # Vowels
    "AA": "a",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔ",
    "AW": "ʌu",
    "AY": "ʌi",
    "EH": "e",
    "ER": "ʌr",
    "EY": "eɪ",
    "IH": "i",
    "IY": "i",
    "OW": "o",
    "OY": "ɔi",
    "UH": "u",
    "UW": "u",
    # Consonants
    "B": "b",
    "CH": "tʃ",
    "D": "ɖ",
    "DH": "d̪",
    "F": "f",
    "G": "ɡ",
    "HH": "ɦ",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    "R": "r",
    "S": "s",
    "SH": "ʃ",
    "T": "ʈ",
    "TH": "t̪ʰ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}

# Letter names for spoken acronyms (e.g., AI, ATM, QR, SIM, OTP, NTC, NCELL, PDF)
LETTER_NAMES_IPA: Dict[str, List[str]] = {
    "a": ["eɪ"], "b": ["b", "i"], "c": ["s", "i"], "d": ["ɖ", "i"],
    "e": ["i"], "f": ["e", "f"], "g": ["dʒ", "i"], "h": ["eɪ", "tʃ"],
    "i": ["ʌi"], "j": ["dʒ", "eɪ"], "k": ["k", "eɪ"], "l": ["e", "l"],
    "m": ["e", "m"], "n": ["e", "n"], "o": ["o"], "p": ["p", "i"],
    "q": ["k", "j", "u"], "r": ["a", "r"], "s": ["e", "s"], "t": ["ʈ", "i"],
    "u": ["j", "u"], "v": ["v", "i"], "w": ["ɖ", "ʌ", "b", "ʌ", "l", "j", "u"],
    "x": ["e", "k", "s"], "y": ["w", "ʌi"], "z": ["z", "i"],
}

# Curated high-frequency English words in Nepali/Nepanglish speech (Nepali-natural IPA)
NEPANGLISH_LEXICON: Dict[str, List[str]] = {
    "meeting": ["m", "i", "ʈ", "i", "ŋ"],
    "office": ["ɔ", "f", "i", "s"],
    "zoom": ["z", "u", "m"],
    "call": ["k", "ɔ", "l"],
    "phone": ["f", "o", "n"],
    "mobile": ["m", "o", "b", "ʌi", "l"],
    "message": ["m", "e", "s", "i", "dʒ"],
    "email": ["i", "m", "eɪ", "l"],
    "mail": ["m", "eɪ", "l"],
    "internet": ["i", "n", "ʈ", "ʌ", "r", "n", "e", "ʈ"],
    "wifi": ["w", "ʌi", "f", "ʌi"],
    "laptop": ["l", "æ", "p", "ʈ", "ɔ", "p"],
    "computer": ["k", "ʌ", "m", "p", "j", "u", "ʈ", "ʌ", "r"],
    "software": ["s", "ɔ", "f", "ʈ", "w", "e", "r"],
    "hardware": ["ɦ", "a", "r", "ɖ", "w", "e", "r"],
    "app": ["æ", "p"],
    "website": ["w", "e", "b", "s", "ʌi", "ʈ"],
    "download": ["ɖ", "ʌu", "n", "l", "o", "ɖ"],
    "upload": ["ʌ", "p", "l", "o", "ɖ"],
    "update": ["ʌ", "p", "ɖ", "eɪ", "ʈ"],
    "password": ["p", "a", "s", "w", "ʌ", "r", "ɖ"],
    "login": ["l", "ɔ", "ɡ", "i", "n"],
    "account": ["ʌ", "k", "ʌu", "n", "ʈ"],
    "bank": ["b", "æ", "ŋ", "k"],
    "payment": ["p", "eɪ", "m", "e", "n", "ʈ"],
    "online": ["ɔ", "n", "l", "ʌi", "n"],
    "offline": ["ɔ", "f", "l", "ʌi", "n"],
    "delivery": ["ɖ", "i", "l", "i", "v", "ʌ", "r", "i"],
    "order": ["ɔ", "r", "ɖ", "ʌ", "r"],
    "ticket": ["ʈ", "i", "k", "e", "ʈ"],
    "hotel": ["ɦ", "o", "ʈ", "e", "l"],
    "flight": ["f", "l", "ʌi", "ʈ"],
    "bus": ["b", "ʌ", "s"],
    "taxi": ["ʈ", "æ", "k", "s", "i"],
    "bike": ["b", "ʌi", "k"],
    "road": ["r", "o", "ɖ"],
    "traffic": ["ʈ", "r", "æ", "f", "i", "k"],
    "school": ["s", "k", "u", "l"],
    "college": ["k", "ɔ", "l", "e", "dʒ"],
    "university": ["j", "u", "n", "i", "v", "ʌ", "r", "s", "i", "ʈ", "i"],
    "class": ["k", "l", "a", "s"],
    "exam": ["i", "ɡ", "z", "æ", "m"],
    "result": ["r", "i", "z", "ʌ", "l", "ʈ"],
    "project": ["p", "r", "ɔ", "dʒ", "e", "k", "ʈ"],
    "deadline": ["ɖ", "e", "ɖ", "l", "ʌi", "n"],
    "team": ["ʈ", "i", "m"],
    "sir": ["s", "ʌ", "r"],
    "madam": ["m", "æ", "ɖ", "ʌ", "m"],
    "doctor": ["ɖ", "ɔ", "k", "ʈ", "ʌ", "r"],
    "hospital": ["ɦ", "ɔ", "s", "p", "i", "ʈ", "ʌ", "l"],
    "police": ["p", "u", "l", "i", "s"],
    "market": ["m", "a", "r", "k", "e", "ʈ"],
    "price": ["p", "r", "ʌi", "s"],
    "discount": ["ɖ", "i", "s", "k", "ʌu", "n", "ʈ"],
    "free": ["f", "r", "i"],
    "video": ["v", "i", "ɖ", "i", "o"],
    "photo": ["f", "o", "ʈ", "o"],
    "audio": ["ɔ", "ɖ", "i", "o"],
    "voice": ["v", "ɔi", "s"],
    "model": ["m", "ɔ", "ɖ", "e", "l"],
    "server": ["s", "ʌ", "r", "v", "ʌ", "r"],
    "data": ["ɖ", "eɪ", "ʈ", "a"],
    "code": ["k", "o", "ɖ"],
    "file": ["f", "ʌi", "l"],
    "link": ["l", "i", "ŋ", "k"],
    "group": ["ɡ", "r", "u", "p"],
    "chat": ["tʃ", "æ", "ʈ"],
    "friend": ["f", "r", "e", "n", "ɖ"],
    "family": ["f", "æ", "m", "i", "l", "i"],
    "happy": ["ɦ", "æ", "p", "i"],
    "sorry": ["s", "ɔ", "r", "i"],
    "thank": ["t̪ʰ", "æ", "ŋ", "k"],
    "thanks": ["t̪ʰ", "æ", "ŋ", "k", "s"],
    "you": ["j", "u"],
    "please": ["p", "l", "i", "z"],
    "ok": ["o", "k", "eɪ"],
    "okay": ["o", "k", "eɪ"],
    "yes": ["j", "e", "s"],
    "no": ["n", "o"],
    "hello": ["ɦ", "e", "l", "o"],
    "hi": ["ɦ", "ʌi"],
    "bye": ["b", "ʌi"],
    "time": ["ʈ", "ʌi", "m"],
    "ready": ["r", "e", "ɖ", "i"],
    "problem": ["p", "r", "ɔ", "b", "l", "e", "m"],
    "system": ["s", "i", "s", "ʈ", "ʌ", "m"],
    "network": ["n", "e", "ʈ", "w", "ʌ", "r", "k"],
    "recharge": ["r", "i", "tʃ", "a", "r", "dʒ"],
    "balance": ["b", "æ", "l", "e", "n", "s"],
    "card": ["k", "a", "r", "ɖ"],
    "scan": ["s", "k", "æ", "n"],
    "esewa": ["i", "s", "e", "w", "a"],
    "khalti": ["kʰ", "ʌ", "l", "t̪", "i"],
    "ncell": ["e", "n", "s", "e", "l"],
    "youtube": ["j", "u", "ʈ", "j", "u", "b"],
    "google": ["ɡ", "u", "ɡ", "ʌ", "l"],
    "facebook": ["f", "eɪ", "s", "b", "u", "k"],
    "whatsapp": ["w", "ɔ", "ʈ", "s", "æ", "p"],
    "viber": ["v", "ʌi", "b", "ʌ", "r"],
    "tiktok": ["ʈ", "i", "k", "ʈ", "ɔ", "k"],
    "very": ["v", "e", "r", "i"],
    "good": ["ɡ", "u", "ɖ"],
    "nice": ["n", "ʌi", "s"],
    "send": ["s", "e", "n", "ɖ"],
    "check": ["tʃ", "e", "k"],
    "start": ["s", "ʈ", "a", "r", "ʈ"],
    "stop": ["s", "ʈ", "ɔ", "p"],
    "open": ["o", "p", "ʌ", "n"],
    "close": ["k", "l", "o", "z"],
    "save": ["s", "eɪ", "v"],
    "share": ["ʃ", "e", "r"],
    "submit": ["s", "ʌ", "b", "m", "i", "ʈ"],
    "confirm": ["k", "ʌ", "n", "f", "ʌ", "r", "m"],
    "cancel": ["k", "æ", "n", "s", "ʌ", "l"],
    "today": ["ʈ", "u", "ɖ", "eɪ"],
    "tomorrow": ["ʈ", "u", "m", "ɔ", "r", "o"],
    "morning": ["m", "ɔ", "r", "n", "i", "ŋ"],
    "night": ["n", "ʌi", "ʈ"],
    "weather": ["w", "e", "d̪", "ʌ", "r"],
    "news": ["n", "j", "u", "z"],
    "report": ["r", "i", "p", "ɔ", "r", "ʈ"],
    "budget": ["b", "ʌ", "dʒ", "e", "ʈ"],
    "tax": ["ʈ", "æ", "k", "s"],
    "service": ["s", "ʌ", "r", "v", "i", "s"],
    "support": ["s", "ʌ", "p", "ɔ", "r", "ʈ"],
    "version": ["v", "ʌ", "r", "ʒ", "ʌ", "n"],
    "training": ["ʈ", "r", "eɪ", "n", "i", "ŋ"],
    "cpu": ["s", "i", "p", "i", "j", "u"],
    "gpu": ["dʒ", "i", "p", "i", "j", "u"],
    "ai": ["eɪ", "ʌi"],
    "tts": ["ʈ", "i", "ʈ", "i", "e", "s"],
    "stt": ["e", "s", "ʈ", "i", "ʈ", "i"],
    "onnx": ["ɔ", "n", "i", "k", "s"],
}

# Digraphs & single-letter fallback rules (used only when word not in lexicon/CMUdict)
_FALLBACK_DIGRAPHS: Dict[str, List[str]] = {
    "sh": ["ʃ"],
    "ch": ["tʃ"],
    "th": ["t̪ʰ"],
    "ph": ["f"],
    "ng": ["ŋ"],
    "ck": ["k"],
    "ee": ["i"],
    "ea": ["i"],
    "oo": ["u"],
    "ou": ["ʌu"],
    "ow": ["o"],
    "ai": ["eɪ"],
    "ay": ["eɪ"],
    "oi": ["ɔi"],
    "oy": ["ɔi"],
    "qu": ["k", "w"],
}

_FALLBACK_SINGLE: Dict[str, List[str]] = {
    "a": ["æ"], "b": ["b"], "c": ["k"], "d": ["ɖ"], "e": ["e"],
    "f": ["f"], "g": ["ɡ"], "h": ["ɦ"], "i": ["i"], "j": ["dʒ"],
    "k": ["k"], "l": ["l"], "m": ["m"], "n": ["n"], "o": ["ɔ"],
    "p": ["p"], "q": ["k"], "r": ["r"], "s": ["s"], "t": ["ʈ"],
    "u": ["ʌ"], "v": ["v"], "w": ["w"], "x": ["k", "s"], "y": ["j"], "z": ["z"],
}

_ACRONYM_RE = re.compile(r"^[A-Z]{2,5}$")


class EnglishG2P:
    """Zero-GPL English G2P for code-switched Nepanglish tokens."""

    def __init__(self, use_cmudict: bool = True) -> None:
        self._cmu: Optional[Dict[str, List[List[str]]]] = None
        if use_cmudict:
            try:
                import cmudict  # type: ignore

                self._cmu = cmudict.dict()
            except ImportError:
                self._cmu = None

    def _arpabet_to_ipa(self, phones: List[str]) -> List[str]:
        out: List[str] = []
        for p in phones:
            base = re.sub(r"[012]$", "", p)
            mapped = ARPABET_TO_IPA.get(base)
            if mapped:
                if mapped == "ʌr":
                    out.extend(["ʌ", "r"])
                else:
                    out.append(mapped)
        return out

    def _rule_fallback(self, word_lower: str) -> List[str]:
        """Lightweight English grapheme-to-IPA fallback for OOV words."""
        # Drop silent trailing 'e' on words longer than 3 chars
        w = word_lower
        if len(w) > 3 and w.endswith("e") and w[-2] not in "aeiou":
            w = w[:-1]

        out: List[str] = []
        i = 0
        n = len(w)
        while i < n:
            if i + 2 <= n and w[i : i + 2] in _FALLBACK_DIGRAPHS:
                out.extend(_FALLBACK_DIGRAPHS[w[i : i + 2]])
                i += 2
                continue
            ch = w[i]
            # Soft c before e/i/y
            if ch == "c" and i + 1 < n and w[i + 1] in "eiy":
                out.append("s")
            elif ch in _FALLBACK_SINGLE:
                # Avoid duplicate adjacent consonants from doubled letters (e.g. 'tt')
                cand = _FALLBACK_SINGLE[ch]
                if not (out and len(cand) == 1 and out[-1] == cand[0] and ch not in "aeiou"):
                    out.extend(cand)
            i += 1
        return out

    def word_to_phonemes(self, word: str) -> List[str]:
        """Convert an English word or acronym into shared IPA tokens."""
        raw = word.strip()
        if not raw:
            return []
        lower = raw.lower()

        # 1. Curated Nepanglish lexicon
        if lower in NEPANGLISH_LEXICON:
            return list(NEPANGLISH_LEXICON[lower])

        # 2. All-caps short acronyms (e.g., ATM, OTP, QR, NTC, PDF)
        if _ACRONYM_RE.match(raw) and lower not in ("ok", "hi", "no", "yes"):
            # Spell out unless it's a pronounceable known word in CMUdict
            if not (self._cmu and lower in self._cmu and len(raw) >= 4):
                spelled: List[str] = []
                for ch in lower:
                    spelled.extend(LETTER_NAMES_IPA.get(ch, []))
                return spelled

        # 3. Optional CMUdict lookup (BSD/public domain)
        if self._cmu and lower in self._cmu:
            return self._arpabet_to_ipa(self._cmu[lower][0])

        # 4. Pure-Python fallback
        return self._rule_fallback(lower)
