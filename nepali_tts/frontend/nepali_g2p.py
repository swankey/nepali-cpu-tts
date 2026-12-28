"""Schwa-Aware Nepali Grapheme-to-Phoneme (G2P) Converter (Apache-2.0).

Pure-Python Devanagari -> IPA engine tailored specifically to spoken Nepali
phonology (zero GPL / espeak-ng dependency):
- Nepali vowel system: ʌ, a, i, u, e, o + diphthongs ʌi, ʌu + nasalization
- Nepali sibilant merger: श, ष, स -> s
- Nepali affricates: च/छ/ज/झ -> ts, tsʰ, dz, dzʱ
- Special conjuncts: क्ष, त्र, ज्ञ, श्र
- Context- & morphology-aware Nepali schwa deletion (distinct from Hindi!)
- Curated JSON exception lexicon for high-frequency Nepali words & place names
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HALANT = "\u094d"
CHANDRABINDU = "\u0901"
ANUSVARA = "\u0902"
VISARGA = "\u0903"
NUKTA = "\u093c"
ZWJ = "\u200d"
ZWNJ = "\u200c"

# Independent Devanagari vowels -> IPA phoneme sequence
INDEPENDENT_VOWELS: Dict[str, List[str]] = {
    "अ": ["ʌ"],
    "आ": ["a"],
    "इ": ["i"],
    "ई": ["i"],
    "उ": ["u"],
    "ऊ": ["u"],
    "ऋ": ["r", "i"],
    "ए": ["e"],
    "ऐ": ["ʌi"],
    "ओ": ["o"],
    "औ": ["ʌu"],
    "ऑ": ["ɔ"],
}

# Dependent vowel signs (matras) -> IPA phoneme sequence
MATRAS: Dict[str, List[str]] = {
    "ा": ["a"],
    "ि": ["i"],
    "ी": ["i"],
    "ु": ["u"],
    "ू": ["u"],
    "ृ": ["r", "i"],
    "े": ["e"],
    "ै": ["ʌi"],
    "ो": ["o"],
    "ौ": ["ʌu"],
    "ॉ": ["ɔ"],
}

# Nasalized IPA mapping for vowels
NASAL_VOWEL_MAP: Dict[str, str] = {
    "ʌ": "ʌ̃",
    "a": "ã",
    "i": "ĩ",
    "u": "ũ",
    "e": "ẽ",
    "o": "õ",
    "ʌi": "ʌĩ",
    "ʌu": "ʌũ",
}

# Base Devanagari consonants -> Nepali IPA
CONSONANTS: Dict[str, str] = {
    "क": "k",
    "ख": "kʰ",
    "ग": "ɡ",
    "घ": "ɡʱ",
    "ङ": "ŋ",
    "च": "ts",
    "छ": "tsʰ",
    "ज": "dz",
    "झ": "dzʱ",
    "ञ": "n",
    "ट": "ʈ",
    "ठ": "ʈʰ",
    "ड": "ɖ",
    "ढ": "ɖʱ",
    "ण": "ɳ",
    "त": "t̪",
    "थ": "t̪ʰ",
    "द": "d̪",
    "ध": "d̪ʱ",
    "न": "n",
    "प": "p",
    "फ": "pʰ",
    "ब": "b",
    "भ": "bʱ",
    "म": "m",
    "य": "j",
    "र": "r",
    "ल": "l",
    "व": "w",
    "श": "s",
    "ष": "s",
    "स": "s",
    "ह": "ɦ",
    # Nukta variants occasionally seen in loanwords
    "क़": "k",
    "ख़": "kʰ",
    "ग़": "ɡ",
    "ज़": "z",
    "ड़": "ɽ",
    "ढ़": "ɽʱ",
    "फ़": "f",
}

# Place-of-articulation nasal assimilation for anusvara (ं) before a following consonant
_VELAR_SET = {"क", "ख", "ग", "घ", "ङ"}
_PALATAL_ALV_SET = {"च", "छ", "ज", "झ", "ञ", "त", "थ", "द", "ध", "न"}
_RETROFLEX_SET = {"ट", "ठ", "ड", "ढ", "ण"}
_LABIAL_SET = {"प", "फ", "ब", "भ", "म"}

# Common Nepali inflectional/derivational suffixes whose boundary triggers
# word-final-like schwa deletion on the stem (e.g., नेपाल + को -> nepalko).
NEPALI_SUFFIXES: Tuple[str, ...] = (
    "हरूलाई",
    "हरूको",
    "हरूले",
    "हरूमा",
    "हरूबाट",
    "हरूसँग",
    "हरू",
    "लाई",
    "बाट",
    "सँग",
    "सम्म",
    "भित्र",
    "बाहिर",
    "माथि",
    "तिर",
    "जस्तै",
    "जस्तो",
    "वाला",
    "को",
    "का",
    "की",
    "मा",
    "ले",
    "नै",
)

# Short Nepali words (typically 2-3 syllables) that OBLIGATORILY retain final schwa
_FINAL_SCHWA_RETAIN_WORDS = {
    "गर", "भन", "बस", "पढ", "लेख", "हेर", "सुन", "बोल", "खेल", "चढ", "झर",
    "मर", "डर", "भर", "छर", "तर", "अब", "जब", "तब", "अनि", "पनि", "आज",
    "तिर", "तल", "मात्र", "भित्र", "बाहिर", "उपर", "तल", "बाट", "सँग",
    "छैन", "होइन", "थिएन", "हुँदैन", "पर्दैन", "गर्दैन", "सक्दैन", "जान्न",
    "किन", "मन", "धन",
}

# Words where word-final schwa is deleted even though they are short
_FINAL_SCHWA_DELETE_WORDS = {
    "मन", "धन", "वन", "जन", "तन", "दिन", "रात", "हात", "बात", "साथ",
    "नाम", "काम", "दाम", "गाम", "घाम", "राम", "श्याम", "घर", "डर", "भर",
    "सर", "कर", "वर", "पर", "फल", "जल", "बल", "पल", "कल", "छल",
    "सब", "कब", "तप", "जप", "खप", "लत", "मत", "गत", "शत", "खत",
    "एक", "तीन", "चार", "पाँच", "सात", "आठ", "दस", "बीस", "तीस", "सय",
}


@dataclass
class _OrthUnit:
    """One orthographic syllable/onset-nucleus unit in a Devanagari word."""

    consonants: List[str]  # Devanagari consonant chars in this onset (len>=2 => conjunct)
    vowel: Optional[List[str]]  # Explicit vowel IPA, or ["ʌ"] for inherent schwa, or None (halant)
    inherent_schwa: bool = False
    nasal_type: Optional[str] = None  # "chandrabindu" | "anusvara"
    has_visarga: bool = False
    first_raw_consonant: Optional[str] = None  # For anusvara assimilation lookup


def _load_default_lexicon() -> Dict[str, List[str]]:
    lex_path = Path(__file__).resolve().parent / "lexicon" / "nepali_exceptions.json"
    if not lex_path.exists():
        return {}
    raw: Dict[str, str] = json.loads(lex_path.read_text(encoding="utf-8"))
    return {unicodedata.normalize("NFC", k): v.split() for k, v in raw.items()}


class NepaliG2P:
    """Schwa-aware Nepali Devanagari -> IPA grapheme-to-phoneme converter."""

    def __init__(self, custom_lexicon: Optional[Dict[str, List[str]]] = None) -> None:
        self.lexicon: Dict[str, List[str]] = _load_default_lexicon()
        if custom_lexicon:
            for k, v in custom_lexicon.items():
                self.lexicon[unicodedata.normalize("NFC", k)] = list(v)

    def _parse_word_units(self, word: str) -> List[_OrthUnit]:
        """Parse a normalized Devanagari word into orthographic onset+nucleus units."""
        chars = [c for c in word if c not in (ZWJ, ZWNJ)]
        units: List[_OrthUnit] = []
        i = 0
        n = len(chars)

        while i < n:
            ch = chars[i]

            # Handle independent vowel
            if ch in INDEPENDENT_VOWELS:
                unit = _OrthUnit(
                    consonants=[],
                    vowel=list(INDEPENDENT_VOWELS[ch]),
                    inherent_schwa=False,
                )
                i += 1
                i = self._consume_modifiers(chars, i, unit)
                units.append(unit)
                continue

            # Handle consonant (possibly starting a conjunct cluster via HALANT)
            if ch in CONSONANTS:
                cluster: List[str] = []
                while i < n and chars[i] in CONSONANTS:
                    c_token = chars[i]
                    # Combine consonant + nukta if present
                    if i + 1 < n and chars[i + 1] == NUKTA:
                        combined = c_token + NUKTA
                        c_token = combined if combined in CONSONANTS else c_token
                        i += 2
                    else:
                        i += 1
                    cluster.append(c_token)

                    # If followed by HALANT and another consonant, keep building cluster
                    if i < n and chars[i] == HALANT:
                        if i + 1 < n and chars[i + 1] in CONSONANTS:
                            i += 1  # consume halant, continue loop
                            continue
                        else:
                            # Word-final or pre-non-consonant explicit halant -> no vowel!
                            i += 1
                            unit = _OrthUnit(
                                consonants=cluster,
                                vowel=None,
                                inherent_schwa=False,
                                first_raw_consonant=cluster[0],
                            )
                            i = self._consume_modifiers(chars, i, unit)
                            units.append(unit)
                            cluster = []
                            break
                    else:
                        break

                if not cluster:
                    continue

                # Check for explicit matra
                if i < n and chars[i] in MATRAS:
                    matra_ipa = list(MATRAS[chars[i]])
                    i += 1
                    unit = _OrthUnit(
                        consonants=cluster,
                        vowel=matra_ipa,
                        inherent_schwa=False,
                        first_raw_consonant=cluster[0],
                    )
                else:
                    # Bare consonant / conjunct carries inherent schwa
                    unit = _OrthUnit(
                        consonants=cluster,
                        vowel=["ʌ"],
                        inherent_schwa=True,
                        first_raw_consonant=cluster[0],
                    )

                i = self._consume_modifiers(chars, i, unit)
                units.append(unit)
                continue

            # Skip unknown non-Devanagari characters inside word
            i += 1

        return units

    @staticmethod
    def _consume_modifiers(chars: List[str], i: int, unit: _OrthUnit) -> int:
        while i < len(chars):
            if chars[i] == CHANDRABINDU:
                unit.nasal_type = "chandrabindu"
                i += 1
            elif chars[i] == ANUSVARA:
                unit.nasal_type = "anusvara"
                i += 1
            elif chars[i] == VISARGA:
                unit.has_visarga = True
                i += 1
            else:
                break
        return i

    def _apply_schwa_deletion(self, word: str, units: List[_OrthUnit]) -> None:
        """Apply Nepali-specific word-final and medial schwa deletion in-place."""
        num = len(units)
        if num <= 1:
            return

        # 1. Word-final schwa deletion
        last = units[-1]
        if last.inherent_schwa and not last.nasal_type and not last.has_visarga:
            is_cluster = len(last.consonants) >= 2
            # Retain final schwa after a consonant cluster (अन्त, शब्द, चन्द्र, मात्र)
            # or for known Nepali schwa-retaining words (गर, अब, तर, छैन, होइन)
            # or when ending in य after high/mid vowel (प्रिय)
            ends_in_y_after_front = (
                last.consonants == ["य"]
                and units[-2].vowel in (["i"], ["u"], ["e"], ["o"])
            )
            # Nepali verb inflections that obligatorily retain final schwa:
            # -एर/-ेर (खाएर, गरेर, बढेर -> -erʌ), -छ (हुनेछ, आउँछ -> -tsʰʌ), -दैन/-एन (हुँदैन, थिएन -> -nʌ)
            is_nepali_verb_schwa_ending = word.endswith(("एर", "ेर", "छ", "दैन", "एन", "इन")) and len(word) >= 3
            if word in _FINAL_SCHWA_DELETE_WORDS:
                last.vowel = None
                last.inherent_schwa = False
            elif not (
                is_cluster
                or ends_in_y_after_front
                or is_nepali_verb_schwa_ending
                or word in _FINAL_SCHWA_RETAIN_WORDS
            ):
                last.vowel = None
                last.inherent_schwa = False

        # 2. Word-medial schwa deletion (left-to-right prosodic pass)
        # Example: कमला (क-म-ला -> kʌmla), सरकार (स-र-का-र् -> sʌrkar), जनता (ज-न-ता -> dzʌnt̪a)
        # Whereas: कलम (क-ल-म् -> kʌlʌm, medial ल is followed by vowel-less म् so it stays!)
        for idx in range(1, num - 1):
            cur = units[idx]
            prev_u = units[idx - 1]
            next_u = units[idx + 1]

            if not cur.inherent_schwa or cur.nasal_type or cur.has_visarga:
                continue
            # Do not delete schwa after a consonant cluster or before a consonant cluster
            if len(cur.consonants) >= 2 or len(next_u.consonants) >= 2:
                continue
            # Preceding unit must currently have a vowel (no 3-consonant pile-up)
            if prev_u.vowel is None:
                continue
            # Following unit must have a sounded vowel (not a vowel-less coda)
            if next_u.vowel is None:
                continue
            # Do not delete if preceded by anusvara nasal consonant (avoids awkward cluster)
            if prev_u.nasal_type == "anusvara":
                continue

            # Delete medial schwa when followed by a non-inherent vowel OR when
            # there are >= 4 units (e.g. सगरमाथा -> sʌɡʌr-mat̪ʰa, नगरपालिका -> nʌɡʌrpalika)
            if not next_u.inherent_schwa or (num >= 4 and idx % 2 == 1):
                cur.vowel = None
                cur.inherent_schwa = False

    def _consonant_cluster_to_ipa(self, cluster: List[str], is_word_initial: bool) -> List[str]:
        """Convert a Devanagari consonant cluster to Nepali IPA phonemes."""
        # Handle special high-frequency Nepali conjuncts
        if cluster == ["क", "ष"]:
            return ["tsʰ"] if is_word_initial else ["k", "tsʰ"]
        if cluster == ["ज", "ञ"]:
            return ["ɡ", "j"]
        if cluster == ["त", "र"]:
            return ["t̪", "r"]
        if cluster == ["श", "र"]:
            return ["s", "r"]

        ipa: List[str] = []
        for idx, c in enumerate(cluster):
            # Nepali initial व before front vowels (वि, वे, वै, व्य) is typically /b/
            if is_word_initial and idx == 0 and c == "व" and len(cluster) > 1:
                ipa.append("b")
            else:
                phon = CONSONANTS.get(c)
                if phon:
                    ipa.append(phon)
        return ipa

    def _units_to_ipa(self, units: List[_OrthUnit]) -> List[str]:
        phonemes: List[str] = []
        num = len(units)
        for idx, unit in enumerate(units):
            is_initial = idx == 0

            # Initial single 'व' before i/e/ʌi/r+i or in words like वर्ष/वृद्धि in Nepali -> /b/
            if (
                is_initial
                and unit.consonants == ["व"]
                and (
                    unit.vowel in (["i"], ["e"], ["ʌi"], ["r", "i"])
                    or (unit.vowel == ["ʌ"] and num >= 2)
                )
            ):
                phonemes.append("b")
            else:
                phonemes.extend(self._consonant_cluster_to_ipa(unit.consonants, is_initial))

            # Emit vowel (with nasalization if chandrabindu)
            if unit.vowel:
                if unit.nasal_type == "chandrabindu":
                    for v in unit.vowel[:-1]:
                        phonemes.append(v)
                    last_v = unit.vowel[-1]
                    phonemes.append(NASAL_VOWEL_MAP.get(last_v, last_v))
                else:
                    phonemes.extend(unit.vowel)

            # Emit anusvara (homorganic nasal before stop, otherwise nasalized / ŋ)
            if unit.nasal_type == "anusvara":
                next_c = (
                    units[idx + 1].first_raw_consonant
                    if idx + 1 < num
                    else None
                )
                if next_c in _VELAR_SET:
                    phonemes.append("ŋ")
                elif next_c in _RETROFLEX_SET:
                    phonemes.append("ɳ")
                elif next_c in _PALATAL_ALV_SET:
                    phonemes.append("n")
                elif next_c in _LABIAL_SET:
                    phonemes.append("m")
                elif phonemes and phonemes[-1] in NASAL_VOWEL_MAP:
                    phonemes[-1] = NASAL_VOWEL_MAP[phonemes[-1]]
                else:
                    phonemes.append("ŋ")

            if unit.has_visarga:
                phonemes.append("ɦ")

        return phonemes

    def word_to_phonemes(self, word: str) -> List[str]:
        """Convert a single Devanagari Nepali word into a list of IPA phonemes."""
        w = unicodedata.normalize("NFC", word).strip()
        if not w:
            return []

        # 1. Exact lexicon override
        if w in self.lexicon:
            return list(self.lexicon[w])

        # 2. Morphological suffix splitting (e.g., नेपालको -> नेपाल + को -> nepal + ko)
        # Only split if stem has at least 2 Devanagari characters to avoid false splits.
        for suffix in NEPALI_SUFFIXES:
            if w.endswith(suffix) and len(w) - len(suffix) >= 2:
                stem = w[: -len(suffix)]
                # Avoid splitting if stem ends with halant (means suffix wasn't a clean boundary)
                if not stem.endswith(HALANT):
                    stem_ipa = self.word_to_phonemes(stem)
                    suffix_ipa = self._raw_word_to_phonemes(suffix)
                    return stem_ipa + suffix_ipa

        return self._raw_word_to_phonemes(w)

    def _raw_word_to_phonemes(self, word: str) -> List[str]:
        if word in self.lexicon:
            return list(self.lexicon[word])
        units = self._parse_word_units(word)
        self._apply_schwa_deletion(word, units)
        return self._units_to_ipa(units)
