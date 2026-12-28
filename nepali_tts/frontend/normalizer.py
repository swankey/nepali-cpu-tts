"""Pure-Python Nepali + Nepanglish Text Normalizer (Apache-2.0).

Converts real-world Nepali & code-switched Nepali-English text into clean,
speakable form before G2P conversion or teacher-TTS distillation:
- Complete Nepali number-to-words (0..99 traditional forms, up to kharba)
- Decimals, negative numbers, percentages, and 9-10 digit phone numbers
- Nepali currency (रु., रू., Rs., NPR) with rupees & paisa
- Bikram Sambat (BS) dates (YYYY/MM/DD, YYYY-MM-DD, वि.सं.)
- Natural Nepali time expressions (साढे, सवा, पौने, बजेर ... मिनेट)
- Common Nepali abbreviations (डा., प्रा., वि.सं., कि.मि., नं., etc.)
- Unicode & punctuation normalization (Devanagari danda, stray spaces)
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List

# ---------------------------------------------------------------------------
# Digit mappings & Nepali 0..99 traditional number vocabulary
# ---------------------------------------------------------------------------

DEVANAGARI_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

NEPALI_0_TO_99: List[str] = [
    "शून्य", "एक", "दुई", "तीन", "चार", "पाँच", "छ", "सात", "आठ", "नौ",
    "दस", "एघार", "बाह्र", "तेह्र", "चौध", "पन्ध्र", "सोह्र", "सत्र", "अठार", "उन्नाइस",
    "बीस", "एक्काइस", "बाइस", "तेइस", "चौबिस", "पच्चिस", "छब्बिस", "सत्ताइस", "अठ्ठाइस", "उनन्तीस",
    "तीस", "एकतीस", "बत्तीस", "तेत्तीस", "चौँतीस", "पैँतीस", "छत्तीस", "सैँतीस", "अठतीस", "उनन्चालीस",
    "चालीस", "एकचालीस", "बयालीस", "त्रिचालीस", "चवालीस", "पैँतालीस", "छयालीस", "सतचालीस", "अठचालीस", "उनन्चास",
    "पचास", "एकाउन्न", "बाउन्न", "त्रिपन्न", "चउन्न", "पचपन्न", "छपन्न", "सन्ताउन्न", "अन्ठाउन्न", "उनन्साठी",
    "साठी", "एकसट्ठी", "बयसट्ठी", "त्रिसट्ठी", "चौसट्ठी", "पैँसट्ठी", "छयसट्ठी", "सतसट्ठी", "अठसट्ठी", "उनन्सत्तरी",
    "सत्तरी", "एकहत्तर", "बहत्तर", "त्रिहत्तर", "चौहत्तर", "पचहत्तर", "छयहत्तर", "सतहत्तर", "अठहत्तर", "उनासी",
    "असी", "एकासी", "बयासी", "त्रियासी", "चौरासी", "पचासी", "छयासी", "सतासी", "अठासी", "उनान्नब्बे",
    "नब्बे", "एकानब्बे", "बयानब्बे", "त्रियानब्बे", "चौरानब्बे", "पन्चानब्बे", "छयानब्बे", "सन्तानब्बे", "अन्ठानब्बे", "उनान्सय",
]

NEPALI_MONTHS: Dict[int, str] = {
    1: "वैशाख",
    2: "जेठ",
    3: "असार",
    4: "साउन",
    5: "भदौ",
    6: "असोज",
    7: "कात्तिक",
    8: "मंसिर",
    9: "पुस",
    10: "माघ",
    11: "फागुन",
    12: "चैत",
}

# Common Nepali abbreviations -> spoken Devanagari expansion.
# Ordered longest-first at compile time so multi-dot forms match before short ones.
NEPALI_ABBREVIATIONS: Dict[str, str] = {
    "वि.सं.": "विक्रम संवत्",
    "ई.सं.": "ईस्वी संवत्",
    "ने.रा.बैंक": "नेपाल राष्ट्र बैंक",
    "ने.क.पा.": "नेकपा",
    "कि.मि.": "किलोमिटर",
    "कि.मी.": "किलोमिटर",
    "कि.ग्रा.": "किलोग्राम",
    "मि.लि.": "मिलिलिटर",
    "मि.मि.": "मिलिमिटर",
    "से.मि.": "सेन्टिमिटर",
    "वि.वि.": "विश्वविद्यालय",
    "प्रा.डा.": "प्राध्यापक डाक्टर",
    "प्रा.लि.": "प्राइभेट लिमिटेड",
    "प्र.म.": "प्रधानमन्त्री",
    "म.न.पा.": "महानगरपालिका",
    "उ.म.न.पा.": "उपमहानगरपालिका",
    "न.पा.": "नगरपालिका",
    "गा.पा.": "गाउँपालिका",
    "डा.": "डाक्टर",
    "प्रा.": "प्राध्यापक",
    "इं.": "इन्जिनियर",
    "नं.": "नम्बर",
    "पृ.": "पृष्ठ",
    "अ.": "अध्याय",
    "ता.": "तारीख",
    "स्व.": "स्वर्गीय",
    "श्री.": "श्री",
    "ह.": "हजार",
    "ल.": "लाख",
}

# Scale units in the South Asian (Nepali) numbering system:
# 10^2 = सय, 10^3 = हजार, 10^5 = लाख, 10^7 = करोड, 10^9 = अर्ब, 10^11 = खर्ब
_SCALE_UNITS = [
    (10**11, "खर्ब"),
    (10**9, "अर्ब"),
    (10**7, "करोड"),
    (10**5, "लाख"),
    (10**3, "हजार"),
    (10**2, "सय"),
]


def to_ascii_digits(text: str) -> str:
    """Convert Devanagari digits (०-९) to ASCII digits (0-9)."""
    return text.translate(DEVANAGARI_TO_ASCII_DIGITS)


def int_to_nepali_words(n: int) -> str:
    """Convert an integer (up to 99 kharba) into spoken Nepali Devanagari words."""
    if n < 0:
        return f"माइनस {int_to_nepali_words(-n)}"
    if n < 100:
        return NEPALI_0_TO_99[n]

    parts: List[str] = []
    remainder = n
    for divisor, label in _SCALE_UNITS:
        if remainder >= divisor:
            chunk, remainder = divmod(remainder, divisor)
            if chunk > 0:
                parts.append(f"{int_to_nepali_words(chunk)} {label}")
    if remainder > 0:
        parts.append(NEPALI_0_TO_99[remainder])
    return " ".join(parts)


def digits_to_nepali_words(digit_str: str) -> str:
    """Read a sequence of digits one by one (e.g., phone numbers, fractional digits)."""
    clean = to_ascii_digits(digit_str)
    return " ".join(NEPALI_0_TO_99[int(ch)] for ch in clean if ch.isdigit())


def number_str_to_nepali_words(num_str: str) -> str:
    """Convert a formatted integer or decimal number string into Nepali words."""
    clean = to_ascii_digits(num_str).replace(",", "").strip()
    if not clean:
        return ""

    negative = clean.startswith("-")
    if negative:
        clean = clean[1:]

    # Leading-zero codes or 9-10 digit phone numbers (e.g., 9841234567, 014412345)
    if "." not in clean and (
        (len(clean) >= 9 and clean.startswith(("98", "97", "96", "01", "02", "03", "04", "05", "06", "07", "08", "09")))
        or (len(clean) > 1 and clean.startswith("0"))
    ):
        spoken = digits_to_nepali_words(clean)
        return f"माइनस {spoken}" if negative else spoken

    if "." in clean:
        int_part, frac_part = clean.split(".", 1)
        int_words = int_to_nepali_words(int(int_part)) if int_part else NEPALI_0_TO_99[0]
        frac_words = digits_to_nepali_words(frac_part)
        spoken = f"{int_words} दशमलव {frac_words}" if frac_words else int_words
    else:
        val = int(clean)
        if val >= 10**13:
            spoken = digits_to_nepali_words(clean)
        else:
            spoken = int_to_nepali_words(val)

    return f"माइनस {spoken}" if negative else spoken


# ---------------------------------------------------------------------------
# Regex patterns for structured Non-Standard Words (NSWs)
# ---------------------------------------------------------------------------

_DIGIT = r"[0-9०-९]"
_NUM_BODY = rf"{_DIGIT}+(?:,{_DIGIT}+)*(?:\.{_DIGIT}+)?"

# 1. Bikram Sambat / numeric dates: 2082/01/15 or २०८२-०१-१५ (year 1900-2199)
_BS_DATE_RE = re.compile(
    rf"(?<!{_DIGIT})(?P<year>(?:20|21|२०|२१){_DIGIT}{{2}})\s*[/\-]\s*"
    rf"(?P<month>{_DIGIT}{{1,2}})\s*[/\-]\s*"
    rf"(?P<day>{_DIGIT}{{1,2}})(?!{_DIGIT})"
)

# 2. Time expressions: 4:30 बजे, १०:१५ बजे, 09:45 AM/PM
_TIME_NE_RE = re.compile(
    rf"(?<!{_DIGIT})(?P<hour>{_DIGIT}{{1,2}})\s*:\s*(?P<minute>{_DIGIT}{{2}})"
    rf"(?:\s*(?P<baje>बजे))?"
)

# 3. Currency: रु. ४,५०० / रू ५०० / Rs. 1,250.50 / NPR 500
_CURRENCY_RE = re.compile(
    rf"(?:रु\.?|रू\.?|Rs\.?|NPR)\s*(?P<amount>{_NUM_BODY})",
    re.IGNORECASE,
)

# 4. Percentage: 15% / १२.५%
_PERCENT_RE = re.compile(rf"(?P<val>-?{_NUM_BODY})\s*%")

# 5. Phone numbers: +977-9841234567, +977 01-4412345, 01-4412345, 9841-234567
_PHONE_RE = re.compile(
    rf"(?P<cc>\+(?:977|९७७)[\s\-]?)?(?P<p1>{_DIGIT}{{2,4}})-(?P<p2>{_DIGIT}{{6,8}})(?!{_DIGIT})"
    rf"|(?P<cc2>\+(?:977|९७७)[\s\-]?)(?P<p3>{_DIGIT}{{9,10}})(?!{_DIGIT})"
)

# 6. Generic standalone numbers (optional negative sign)
_GENERIC_NUM_RE = re.compile(rf"(?<!{_DIGIT})(?P<num>-?{_NUM_BODY})(?!{_DIGIT})")

# Compiled abbreviation regex (longest keys first)
_ABBREV_KEYS = sorted(NEPALI_ABBREVIATIONS.keys(), key=len, reverse=True)
_ABBREV_RE = re.compile("|".join(re.escape(k) for k in _ABBREV_KEYS))


def _replace_bs_date(match: re.Match[str]) -> str:
    year = int(to_ascii_digits(match.group("year")))
    month = int(to_ascii_digits(match.group("month")))
    day = int(to_ascii_digits(match.group("day")))
    if 1 <= month <= 12 and 1 <= day <= 32:
        month_name = NEPALI_MONTHS[month]
        return f"{int_to_nepali_words(year)} साल {month_name} {int_to_nepali_words(day)} गते"
    return match.group(0)


def _replace_time(match: re.Match[str]) -> str:
    hour = int(to_ascii_digits(match.group("hour")))
    minute = int(to_ascii_digits(match.group("minute")))
    has_baje = bool(match.group("baje"))
    if hour > 24 or minute > 59:
        return match.group(0)

    next_hour = 1 if hour == 12 else (hour + 1) % 24
    if minute == 0:
        base = f"{int_to_nepali_words(hour)} बजे"
    elif minute == 15:
        base = f"सवा {int_to_nepali_words(hour)} बजे"
    elif minute == 30:
        if hour == 1:
            base = "डेढ बजे"
        elif hour == 2:
            base = "अढाई बजे"
        else:
            base = f"साढे {int_to_nepali_words(hour)} बजे"
    elif minute == 45:
        base = f"पौने {int_to_nepali_words(next_hour)} बजे"
    else:
        base = f"{int_to_nepali_words(hour)} बजेर {int_to_nepali_words(minute)} मिनेट"

    return base if (has_baje or minute in (0, 15, 30, 45)) else base


def _replace_currency(match: re.Match[str]) -> str:
    raw = to_ascii_digits(match.group("amount")).replace(",", "")
    if "." in raw:
        rupees_s, paisa_s = raw.split(".", 1)
        rupees = int(rupees_s) if rupees_s else 0
        # Pad single fractional digit (.5 -> 50 paisa), truncate beyond 2 digits
        paisa_norm = (paisa_s + "00")[:2]
        paisa = int(paisa_norm)
        parts: List[str] = []
        if rupees > 0 or paisa == 0:
            parts.append(f"{int_to_nepali_words(rupees)} रुपैयाँ")
        if paisa > 0:
            parts.append(f"{int_to_nepali_words(paisa)} पैसा")
        return " ".join(parts)
    return f"{int_to_nepali_words(int(raw))} रुपैयाँ"


def _replace_percent(match: re.Match[str]) -> str:
    return f"{number_str_to_nepali_words(match.group('val'))} प्रतिशत"


def _replace_phone(match: re.Match[str]) -> str:
    if match.group("p3"):
        p3 = digits_to_nepali_words(match.group("p3"))
        return f"प्लस नौ सात सात, {p3}"
    p1 = digits_to_nepali_words(match.group("p1"))
    p2 = digits_to_nepali_words(match.group("p2"))
    prefix = "प्लस नौ सात सात, " if match.group("cc") else ""
    return f"{prefix}{p1}, {p2}"


def _replace_abbrev(match: re.Match[str]) -> str:
    return NEPALI_ABBREVIATIONS[match.group(0)]


def normalize_nepali_text(text: str, expand_numbers: bool = True) -> str:
    """Normalize raw Nepali / Nepanglish text into clean speakable text.

    Args:
        text: Input string in Devanagari or mixed Devanagari + English.
        expand_numbers: Whether to expand numeric expressions into Nepali words.

    Returns:
        Normalized text string ready for G2P or teacher-TTS synthesis.
    """
    if not text:
        return ""

    # Normalize Unicode to NFC so composed Devanagari vowels/nuktas are consistent.
    out = unicodedata.normalize("NFC", text)

    # Normalize common punctuation variants
    out = out.replace("॥", "।")
    out = out.replace("|", "।")
    out = out.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    out = out.replace("–", "-").replace("—", ", ")
    out = out.replace("…", "...")
    out = out.replace("₹", "रु. ")

    # Remove invisible control/BOM characters (keep ZWJ/ZWNJ only inside Devanagari)
    out = out.replace("\ufeff", "").replace("\u200b", "")

    # Expand Nepali abbreviations first (so वि.सं. or रु. don't split strangely)
    # Note: handle currency before generic abbreviations so रु. + amount stays intact
    if expand_numbers:
        out = _CURRENCY_RE.sub(_replace_currency, out)
        out = _BS_DATE_RE.sub(_replace_bs_date, out)
        out = _TIME_NE_RE.sub(_replace_time, out)
        out = _PERCENT_RE.sub(_replace_percent, out)
        out = _PHONE_RE.sub(_replace_phone, out)

    out = _ABBREV_RE.sub(_replace_abbrev, out)

    if expand_numbers:
        out = _GENERIC_NUM_RE.sub(lambda m: number_str_to_nepali_words(m.group("num")), out)

    # Standardize spacing around punctuation
    out = re.sub(r"\s+([।,?!;:])", r"\1", out)
    out = re.sub(r"([।?!])([^\s\"')\]])", r"\1 \2", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out
