"""
spelling.py - fixes words the speech model reliably mishears, after transcription.

Whole words only, from a fixed list, so nothing else in the transcript can change. Two kinds:
  - medical Urdu spelt wrong: "بکھار" for "بخار" (fever) in a real visit, four times in one recording;
  - medicine names written in Urdu script: "پینڈول" for Panadol. The note AI and the medicine check
    work far better on the English name.
A hospital can add its own pairs in a file (SCRIBE_SPELLING_FILE), one "wrong = right" per line.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

BUILT_IN = {
    # Urdu medical words
    "بکھار": "بخار", "بخھار": "بخار", "بُکھار": "بخار",
    "سر درت": "سر درد", "سردرت": "سردرد",
    # medicines heard in Urdu script -> the English name
    "پینڈول": "Panadol", "پینڈولز": "Panadol", "پیناڈول": "Panadol", "پینا ڈول": "Panadol", "پنا ڈول": "Panadol", "پینا دال": "Panadol", "پیناڈال": "Panadol",
    "پیراسیٹامول": "Paracetamol", "پیرا سیٹامول": "Paracetamol", "پیراسٹامول": "Paracetamol",
    "کیلپول": "Calpol", "بروفین": "Brufen", "پونسٹان": "Ponstan", "پونستان": "Ponstan",
    "آگمنٹن": "Augmentin", "اگمنٹن": "Augmentin", "آگمینٹن": "Augmentin",
    "رسیک": "Risek", "فلیجل": "Flagyl", "فلاجل": "Flagyl", "میٹفارمن": "metformin", "میٹفورمن": "metformin",
}
LETTER = r"؀-ۿA-Za-z"


@lru_cache(maxsize=4)
def _table(extra: str) -> tuple[re.Pattern, dict]:
    pairs = dict(BUILT_IN)
    if extra and os.path.exists(extra):
        with open(extra, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0]
                if "=" in line:
                    wrong, right = (x.strip() for x in line.split("=", 1))
                    if wrong and right:
                        pairs[wrong] = right
    words = sorted(pairs, key=len, reverse=True)             # longest first: "پینڈولز" before "پینڈول"
    pattern = re.compile(rf"(?<![{LETTER}])(?:{'|'.join(map(re.escape, words))})(?![{LETTER}])")
    return pattern, pairs


def fix(text: str, extra: str = "") -> str:
    if not text:
        return text
    pattern, pairs = _table(extra or os.environ.get("SCRIBE_SPELLING_FILE", ""))
    return pattern.sub(lambda m: pairs[m.group(0)], text)
