"""Offline pronunciation-based English & digit to Devanagari converter for IndicF5."""

from __future__ import annotations

import gzip
import json
import os
import re
import threading
from typing import Mapping

_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmudict.json.gz")
_DICT_LOCK = threading.Lock()
_CMU_DICT: dict[str, str] | None = None

_ASCII_CHECK_RE = re.compile(r"[A-Za-z0-9]")

# Built-in defaults for common domain acronyms/brands; user phonetic_map overrides these
_DEFAULT_PHONETIC_MAP: dict[str, str] = {
    "BizRTC": "बिज़ आर टी सी",
    "BizVoice": "बिज़ वॉयस",
    "BizAI": "बिज़ ए आई",
    "IndicF5": "इंडिक एफ़ फाइव",
    "WhatsApp": "व्हॉट्सऐप",
    "YouTube": "यूट्यूब",
    "WiFi": "वाई फाई",
    "Wi-Fi": "वाई फाई",
    "TTS": "टी टी एस",
    "STT": "एस टी टी",
    "IVR": "आई वी आर",
    "OTP": "ओ टी पी",
    "API": "ए पी आई",
    "URL": "यू आर एल",
    "CRM": "सी आर एम",
    "KYC": "के वाई सी",
    "UPI": "यू पी आई",
    "PIN": "पिन",
    "CVV": "सी वी वी",
    "EMI": "ई एम आई",
    "GST": "जी एस टी",
    "PDF": "पी डी एफ़",
    "SMS": "एस एम एस",
    "AI": "ए आई",
    "UI": "यू आई",
    "ID": "आई डी",
    "OK": "ओके",
}

# Function words where conversational Indian English pronunciation is clearer than stressed CMU forms
_COMMON_WORD_OVERRIDES: dict[str, str] = {
    "a": "अ",
    "an": "ऐन",
    "and": "ऐंड",
    "are": "आर",
    "because": "बिकॉज़",
    "bye": "बाय",
    "for": "फॉर",
    "from": "फ्रॉम",
    "hello": "हेलो",
    "hi": "हाय",
    "i": "आई",
    "in": "इन",
    "into": "इंटू",
    "is": "इज़",
    "it": "इट",
    "my": "माय",
    "no": "नो",
    "of": "ऑफ",
    "ok": "ओके",
    "okay": "ओके",
    "on": "ऑन",
    "only": "ओनली",
    "or": "ऑर",
    "the": "द",
    "to": "टू",
    "today": "टुडे",
    "tomorrow": "टुमॉरो",
    "we": "वी",
    "you": "यू",
    "your": "यॉर",
}

# Common all-caps acronyms to spell letter-by-letter when not overridden in phonetic_map
_ACRONYMS = {
    "AI", "API", "ATM", "CEO", "CFO", "CRM", "CTO", "CVV", "DNS", "EMI", "FAQ",
    "GPS", "GST", "HR", "HTTP", "HTTPS", "ID", "IP", "IT", "IVR", "KYC", "LAN",
    "OTP", "PAN", "PDF", "QA", "RAM", "RTC", "SIM", "SIP", "SLA", "SMS", "SQL",
    "SSL", "STT", "TLS", "TTS", "UAE", "UI", "UK", "UPI", "URL", "US", "USA",
    "USB", "UX", "VPN", "WSS",
}

_LETTER_NAMES: dict[str, str] = {
    "A": "ए", "B": "बी", "C": "सी", "D": "डी", "E": "ई", "F": "एफ़", "G": "जी",
    "H": "एच", "I": "आई", "J": "जे", "K": "के", "L": "एल", "M": "एम", "N": "एन",
    "O": "ओ", "P": "पी", "Q": "क्यू", "R": "आर", "S": "एस", "T": "टी", "U": "यू",
    "V": "वी", "W": "डब्ल्यू", "X": "एक्स", "Y": "वाय", "Z": "ज़ेड",
}

_DIGIT_WORDS_EN = {
    "0": "ज़ीरो", "1": "वन", "2": "टू", "3": "थ्री", "4": "फोर",
    "5": "फाइव", "6": "सिक्स", "7": "सेवन", "8": "एट", "9": "नाइन",
}

_ONES_EN = [
    "ज़ीरो", "वन", "टू", "थ्री", "फोर", "फाइव", "सिक्स", "सेवन", "एट", "नाइन",
    "टेन", "इलेवन", "ट्वेल्व", "थर्टीन", "फोर्टीन", "फिफ्टी", "सिक्सटीन",
    "सेवनटीन", "एटीन", "नाइनटीन",
]
_ONES_EN[15] = "फिफ्टीन"

_TENS_EN = {
    2: "ट्वेंटी", 3: "थर्टी", 4: "फॉर्टी", 5: "फिफ्टी",
    6: "सिक्स्टी", 7: "सेवंटी", 8: "एटी", 9: "नाइंटी",
}

_ORDINALS_EN = {
    "1st": "फर्स्ट", "2nd": "सेकंड", "3rd": "थर्ड", "4th": "फोर्थ", "5th": "फिफ्थ",
    "6th": "सिक्स्थ", "7th": "सेवंथ", "8th": "एट्थ", "9th": "नाइंथ", "10th": "टेंथ",
    "11th": "इलेवंथ", "12th": "ट्वेल्थ", "20th": "ट्वेंटिएथ", "21st": "ट्वेंटी फर्स्ट",
    "30th": "थर्टिएथ",
}

_CONSONANTS: dict[str, str] = {
    "P": "प", "B": "ब", "T": "ट", "D": "ड", "K": "क", "G": "ग",
    "CH": "च", "JH": "ज", "F": "फ", "V": "व", "TH": "थ", "DH": "द",
    "S": "स", "Z": "ज़", "SH": "श", "ZH": "ज़", "HH": "ह",
    "M": "म", "N": "न", "NG": "ङ", "L": "ल", "R": "र", "W": "व", "Y": "य",
}

_VOWELS = {
    "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER",
    "EY", "IH", "IY", "OW", "OY", "UH", "UW",
}

# (standalone, post-consonant matra)
_SIMPLE_VOWELS: dict[str, tuple[str, str]] = {
    "AE": ("ऐ", "ै"),
    "AO": ("ऑ", "ॉ"),
    "AW": ("आउ", "ाउ"),
    "AY": ("आइ", "ाइ"),
    "EH": ("ए", "े"),
    "EY": ("ए", "े"),
    "IH": ("इ", "ि"),
    "IY": ("ई", "ी"),
    "OW": ("ओ", "ो"),
    "OY": ("ऑय", "ॉय"),
    "UH": ("उ", "ु"),
    "UW": ("ऊ", "ू"),
}


def _load_cmu_dict() -> dict[str, str]:
    global _CMU_DICT
    if _CMU_DICT is not None:
        return _CMU_DICT
    with _DICT_LOCK:
        if _CMU_DICT is None:
            if os.path.isfile(_DATA_PATH):
                with gzip.open(_DATA_PATH, "rt", encoding="utf-8") as fp:
                    _CMU_DICT = json.load(fp)
            else:
                _CMU_DICT = {}
    return _CMU_DICT


def _int_to_devanagari(n: int) -> str:
    if n < 20:
        return _ONES_EN[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS_EN[tens] if rem == 0 else f"{_TENS_EN[tens]} {_ONES_EN[rem]}"
    if n < 1000:
        hund, rem = divmod(n, 100)
        head = f"{_ONES_EN[hund]} हंड्रेड"
        return head if rem == 0 else f"{head} {_int_to_devanagari(rem)}"
    if n % 1000 == 0 and n <= 999000:
        thou = n // 1000
        return f"{_int_to_devanagari(thou)} थाउज़ेंड"
    return " ".join(_DIGIT_WORDS_EN[d] for d in str(n))


def _number_token_to_devanagari(raw: str) -> str:
    clean = raw.replace(",", "")
    if clean.lower() in _ORDINALS_EN:
        return _ORDINALS_EN[clean.lower()]
    if clean.startswith("$"):
        amt = clean[1:]
        return f"{_number_token_to_devanagari(amt)} डॉलर्स"
    if clean.startswith("₹"):
        amt = clean[1:]
        return f"{_number_token_to_devanagari(amt)} रुपीज़"
    if clean.endswith("%"):
        amt = clean[:-1]
        return f"{_number_token_to_devanagari(amt)} परसेंट"
    if "." in clean:
        parts = clean.split(".")
        if all(p.isdigit() for p in parts if p != ""):
            rendered = []
            for idx, part in enumerate(parts):
                if idx == 0:
                    rendered.append(_number_token_to_devanagari(part or "0"))
                else:
                    rendered.append(" ".join(_DIGIT_WORDS_EN[d] for d in part))
            return " पॉइंट ".join(rendered)
    if clean.isdigit():
        if len(clean) >= 5 or (len(clean) > 1 and clean.startswith("0")):
            return " ".join(_DIGIT_WORDS_EN[d] for d in clean)
        val = int(clean)
        if 1000 <= val <= 9999 and val % 1000 != 0:
            # Read 4-digit codes/extensions/ports like 5105 or 5004 digit by digit
            return " ".join(_DIGIT_WORDS_EN[d] for d in clean)
        return _int_to_devanagari(val)
    return raw


def _split_stress(phoneme: str) -> tuple[str, str]:
    if phoneme and phoneme[-1] in "012":
        return phoneme[:-1], phoneme[-1]
    return phoneme, ""


def _arpabet_to_devanagari(phonemes: list[str]) -> str:
    """Render an ARPAbet phoneme sequence into natural Devanagari spelling."""
    if not phonemes:
        return ""
    parsed = [_split_stress(p) for p in phonemes]
    out: list[str] = []
    n = len(parsed)
    i = 0
    prev_is_cons = False

    while i < n:
        base, stress = parsed[i]
        next_base = parsed[i + 1][0] if i + 1 < n else ""

        if base not in _VOWELS:
            if base == "NG":
                # NG before K/G uses anusvara only ("थैंक"); elsewhere "ंग" ("कॉलिंग")
                if prev_is_cons:
                    out.append("्")
                out.append("ं")
                if next_base not in {"K", "G"}:
                    out.append("ग")
                    prev_is_cons = True
                else:
                    prev_is_cons = False
                i += 1
                continue

            cons = _CONSONANTS.get(base, "")
            if not cons:
                i += 1
                continue
            if prev_is_cons:
                out.append("्")
            out.append(cons)
            prev_is_cons = True
            i += 1
            continue

        # Vowel handling
        if base == "ER":
            if not prev_is_cons:
                out.append("अ")
            out.append("र")
            if next_base and next_base not in _VOWELS:
                out.append("्")
                prev_is_cons = False
            elif next_base in _VOWELS:
                prev_is_cons = True
            else:
                prev_is_cons = False
            i += 1
            continue

        if base == "AH":
            is_end = (i == n - 1)
            prev_base = parsed[i - 1][0] if i > 0 else ""
            if stress == "0" and is_end and prev_base in {"IY", "EY", "AY"}:
                # "India" -> "इंडिया", "area" -> "एरिया", "via" -> "वाया"
                if out and out[-1] == "ी":
                    out[-1] = "ि"
                out.append("या")
            elif stress == "0" and is_end and prev_is_cons:
                # "extra" -> "एक्स्ट्रा", "data" -> "डेटा"
                out.append("ा")
            elif not prev_is_cons:
                out.append("अ")
            # else inherent 'अ' after consonant -> no explicit matra needed
            prev_is_cons = False
            i += 1
            continue

        if base == "EH" and next_base == "R":
            after_r = parsed[i + 2][0] if i + 2 < n else ""
            if not after_r or after_r not in _VOWELS:
                # "share/there/where/care" -> "शेयर/देयर/वेयर/केयर"
                out.append("ेय" if prev_is_cons else "एय")
                prev_is_cons = False
                i += 1
                continue

        if base == "AA":
            # "car/start/father" -> "आ/ा"; short closed "not/from/stop/box" -> "ऑ/ॉ"
            open_aa = (
                next_base in {"R", "DH", ""}
                or (next_base in _VOWELS)
            )
            standalone, matra = ("आ", "ा") if open_aa else ("ऑ", "ॉ")
            out.append(matra if prev_is_cons else standalone)
            prev_is_cons = False
            i += 1
            continue

        if base == "AY" and i == n - 1 and prev_is_cons:
            out.append("ाय")
            prev_is_cons = False
            i += 1
            continue

        standalone, matra = _SIMPLE_VOWELS.get(base, ("अ", ""))
        out.append(matra if prev_is_cons else standalone)
        prev_is_cons = False
        i += 1

    return "".join(out)


def _rule_grapheme_to_arpabet(word: str) -> list[str]:
    """Lightweight rule-based English/name G2P fallback when word is absent from CMUdict."""
    w = word.lower()
    if not w:
        return []

    # Silent trailing 'e' heuristic for VCe long vowels (make, line, home, tune, phone)
    silent_e = False
    if len(w) > 3 and w.endswith("e") and not w.endswith(("ee", "ie", "ye", "oe", "ue", "le")):
        if w[-2] not in "aeiouy" and len(w) >= 3 and w[-3] in "aeiou":
            silent_e = True
            w = w[:-1]

    ph: list[str] = []
    i = 0
    L = len(w)
    while i < L:
        rem = w[i:]
        # Suffixes
        if rem in {"tion", "sion"}:
            ph.extend(["SH", "AH0", "N"])
            break
        if rem == "ture":
            ph.extend(["CH", "ER0"])
            break
        if rem == "ing" and i > 0:
            ph.extend(["IH0", "NG"])
            break

        # Digraphs & clusters
        if w.startswith("ph", i):
            ph.append("F"); i += 2; continue
        if w.startswith("sh", i):
            ph.append("SH"); i += 2; continue
        if w.startswith("ch", i):
            ph.append("CH"); i += 2; continue
        if w.startswith("th", i):
            ph.append("TH"); i += 2; continue
        if w.startswith("zh", i):
            ph.append("ZH"); i += 2; continue
        if w.startswith("ng", i):
            ph.append("NG"); i += 2; continue
        if w.startswith("ck", i):
            ph.append("K"); i += 2; continue
        if w.startswith("qu", i):
            ph.extend(["K", "W"]); i += 2; continue
        if w.startswith("wh", i):
            ph.append("W"); i += 2; continue
        if w.startswith("kn", i) and i == 0:
            ph.append("N"); i += 2; continue
        if w.startswith("wr", i) and i == 0:
            ph.append("R"); i += 2; continue

        # Vowel digraphs
        if w.startswith(("ee", "ea"), i):
            ph.append("IY1"); i += 2; continue
        if w.startswith("oo", i):
            ph.append("UW1"); i += 2; continue
        if w.startswith(("ai", "ay"), i):
            ph.append("EY1"); i += 2; continue
        if w.startswith(("oa", "ow"), i):
            ph.append("OW1"); i += 2; continue
        if w.startswith("ou", i):
            ph.append("AW1"); i += 2; continue
        if w.startswith(("au", "aw"), i):
            ph.append("AO1"); i += 2; continue
        if w.startswith(("oi", "oy"), i):
            ph.append("OY1"); i += 2; continue
        if w.startswith(("er", "ir", "ur"), i) and (i + 2 == L or w[i + 2] not in "aeiou"):
            ph.append("ER1"); i += 2; continue
        if w.startswith("ar", i) and (i + 2 == L or w[i + 2] not in "aeiou"):
            ph.extend(["AA1", "R"]); i += 2; continue
        if w.startswith("or", i) and (i + 2 == L or w[i + 2] not in "aeiou"):
            ph.extend(["AO1", "R"]); i += 2; continue

        ch = w[i]
        nxt = w[i + 1] if i + 1 < L else ""

        # Collapse double identical consonants
        if ch not in "aeiouy" and ch == nxt:
            i += 1
            continue

        # Single vowels
        is_long_last = silent_e and i == L - 2
        if ch == "a":
            if is_long_last:
                ph.append("EY1")
            elif i == L - 1:
                ph.append("AH0")
            else:
                ph.append("AE1" if L <= 4 else "AH0")
        elif ch == "e":
            ph.append("IY1" if is_long_last else "EH1")
        elif ch == "i":
            if nxt == "y" and i + 2 < L and w[i + 2] in "aeiou":
                ph.append("IH0")
            else:
                ph.append("AY1" if is_long_last else "IH1")
        elif ch == "o":
            ph.append("OW1" if (is_long_last or i == L - 1) else "AA1")
        elif ch == "u":
            ph.append("UW1" if is_long_last else "UH1")
        elif ch == "y":
            if i == 0 or nxt in "aeiou":
                ph.append("Y")
            elif i == L - 1:
                ph.append("IY0" if L > 3 else "AY1")
            else:
                ph.append("IH1")
        elif ch == "c":
            ph.append("S" if nxt in "eiy" else "K")
        elif ch == "g":
            ph.append("JH" if nxt in "eiy" else "G")
        elif ch == "j":
            ph.append("JH")
        elif ch == "x":
            ph.extend(["K", "S"])
        else:
            mapped = {
                "b": "B", "d": "D", "f": "F", "h": "HH", "k": "K", "l": "L",
                "m": "M", "n": "N", "p": "P", "r": "R", "s": "S", "t": "T",
                "v": "V", "w": "W", "z": "Z",
            }.get(ch)
            if mapped:
                ph.append(mapped)
        i += 1
    return ph


def _convert_single_word(token: str, cmu: Mapping[str, str]) -> str:
    if not token:
        return token

    if token.isupper() and len(token) >= 2:
        has_vowel = any(c in "AEIOUY" for c in token)
        if token in _ACRONYMS or (len(token) <= 5 and not has_vowel):
            return " ".join(_LETTER_NAMES.get(c, c) for c in token)

    low = token.lower()
    if low in _COMMON_WORD_OVERRIDES:
        return _COMMON_WORD_OVERRIDES[low]

    if low in cmu:
        return _arpabet_to_devanagari(cmu[low].split())

    # Possessive / plural fallback: "Kunjan's" -> Kunjan + स/ज़
    if low.endswith("'s") and len(low) > 2:
        stem = _convert_single_word(token[:-2], cmu)
        return stem + "्स"

    # Split CamelCase sub-tokens like "BizAgent" -> "Biz Agent"
    camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)", token)
    if len(camel_parts) > 1:
        return " ".join(_convert_single_word(p, cmu) for p in camel_parts)

    return _arpabet_to_devanagari(_rule_grapheme_to_arpabet(token))


_TOKEN_RE = re.compile(
    r"(?:"
    r"[$₹]?\d[\d,]*(?:\.\d+)?%?"
    r"|\d+(?:st|nd|rd|th)"
    r"|[A-Za-z]+(?:'[A-Za-z]+)?"
    r")",
    re.IGNORECASE,
)


def english_to_devanagari(
    text: str,
    phonetic_map: Mapping[str, str] | None = None,
) -> str:
    """Convert English words, acronyms, and numbers to Devanagari phonetics while preserving Indic scripts."""
    if not text or not _ASCII_CHECK_RE.search(text):
        return text

    merged_map = dict(_DEFAULT_PHONETIC_MAP)
    if phonetic_map:
        for k, v in phonetic_map.items():
            key = str(k).strip()
            val = str(v).strip()
            if key and val:
                merged_map[key] = val

    working = text
    if merged_map:
        # Replace longest keys first on token boundaries before word-level G2P
        sorted_keys = sorted(merged_map.keys(), key=len, reverse=True)
        pattern = re.compile(
            r"(?<![A-Za-z0-9])(" + "|".join(re.escape(k) for k in sorted_keys) + r")(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        lookup = {k.lower(): v for k, v in merged_map.items()}
        working = pattern.sub(lambda m: lookup[m.group(1).lower()], working)

    if not _ASCII_CHECK_RE.search(working):
        return working

    cmu = _load_cmu_dict()

    def _replace_token(match: re.Match[str]) -> str:
        tok = match.group(0)
        if tok[0] in "$₹0123456789":
            return _number_token_to_devanagari(tok)
        return _convert_single_word(tok, cmu)

    result = _TOKEN_RE.sub(_replace_token, working)
    return re.sub(r"\s+", " ", result).strip()
