"""
medicines.py - catches medicine names the speech model or the AI may have got wrong.

English drug names spoken inside Urdu are the weakest part of the transcription ("paracetamol syrup"
came out as "Perseumol صرف" in a test). The scribe never corrects a medicine by itself: it adds a line
to the note's "Please check" list, with the closest known name when there is one, and the doctor
decides. Names are checked against app/data/medicines.txt plus the hospital's own list
(SCRIBE_MEDICINES_FILE).
"""
from __future__ import annotations

import difflib
import os
import re
from functools import lru_cache
from typing import Iterable, Optional

BUILT_IN = os.path.join(os.path.dirname(__file__), "data", "medicines.txt")
PREFIX = "Medicine name:"        # lines this module adds; replaced, never duplicated, on each check
CLOSE = 0.75                     # similarity above which a name is offered as "did you mean"

# words that describe the form or strength, not the medicine
FORM = {"tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules", "syp", "syrup", "susp",
        "suspension", "inj", "injection", "drop", "drops", "cream", "oint", "ointment", "gel", "lotion",
        "inhaler", "puff", "puffs", "sachet", "sachets", "spray", "nebulisation", "nebulization", "neb",
        "iv", "im", "sc", "oral", "po", "xr", "sr", "er", "cr", "mr", "ds", "forte", "plus", "eye", "ear",
        "nasal", "solution", "infusion", "vial", "ampoule", "amp", "tsp", "teaspoon", "mg", "ml", "mcg",
        "ug", "g", "gm", "iu", "units", "unit", "percent"}
# words that mean the line is a test, not a medicine (the AI sometimes files "CBC test" under medicines)
TESTS = {"test", "tests", "cbc", "lft", "lfts", "rft", "rfts", "hba1c", "x-ray", "xray", "ultrasound",
         "usg", "ecg", "echo", "mri", "ct", "scan", "report", "reports", "culture", "urine r/e",
         "urinalysis", "lipid profile", "tsh", "blood sugar", "esr", "crp"}


def _norm(name: str) -> str:
    s = name.lower().replace("sulph", "sulf").replace("-", " ").replace("_", " ")
    s = re.sub(r"\(.*?\)", " ", s)                        # "Augmentin (co-amoxiclav)" -> "augmentin"
    s = re.sub(r"[^a-z0-9%/+&. ]", " ", s)
    words = [w for w in re.split(r"[\s.]+", s)
             if w and w not in FORM and not re.fullmatch(r"[\d.,/%]+(mg|ml|mcg|g|iu)?", w)]
    return " ".join(words)


@lru_cache(maxsize=4)
def _load(extra: str) -> dict[str, str]:
    """normalised name -> name as written in the list"""
    known: dict[str, str] = {}
    for path in (BUILT_IN, extra):
        if not path or not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                for part in line.split("="):
                    part = part.strip()
                    if part and _norm(part):
                        known.setdefault(_norm(part), part)
    return known


def known_names(extra: str = "") -> dict[str, str]:
    return _load(extra or os.environ.get("SCRIBE_MEDICINES_FILE", ""))


def _parts(norm: str) -> list[str]:
    """'paracetamol + caffeine' -> ['paracetamol', 'caffeine']"""
    return [p.strip() for p in re.split(r"\s*(?:\+|/|&|\band\b|\bwith\b)\s*", norm) if p.strip()]


def _is_known(norm: str, known: dict[str, str]) -> bool:
    if norm in known:
        return True
    words = norm.split()
    for n in (3, 2, 1):                                    # "panadol extra" or "brufen" inside a longer name
        for i in range(len(words) - n + 1):
            if " ".join(words[i:i + n]) in known:
                return True
    return False


def suggest(name: str, extra: str = "") -> Optional[str]:
    """The closest known name, if it is close enough to be a likely misspelling."""
    known = known_names(extra)
    norm = _norm(name)
    candidates = [norm] + norm.split()
    best, score = None, 0.0
    for c in candidates:
        if len(c) < 4:
            continue
        for k in difflib.get_close_matches(c, known.keys(), n=1, cutoff=CLOSE):
            r = difflib.SequenceMatcher(None, c, k).ratio()
            if r > score:
                best, score = known[k], r
    return best


def check(names: Iterable[str], extra: str = "") -> list[str]:
    """One 'Please check' line per medicine name that is not on the list."""
    known = known_names(extra)
    out = []
    for name in names:
        name = (name or "").strip()
        norm = _norm(name)
        if not norm:
            continue
        if any(w in TESTS for w in norm.split()) or any(t in norm for t in TESTS if " " in t):
            out.append(f"{PREFIX} \"{name}\" looks like a test, not a medicine. Move it to Tests ordered if it is one.")
            continue
        parts = _parts(norm)
        if all(_is_known(p, known) for p in parts):
            continue
        hint = suggest(name, extra)
        if hint and _norm(hint) != norm:
            out.append(f"{PREFIX} \"{name}\" is not in the medicine list. Did you mean {hint}? "
                       "Check the name against the recording.")
        else:
            out.append(f"{PREFIX} \"{name}\" is not in the medicine list. Check the name and spelling.")
    return out


def refresh(note, extra: str = ""):
    """Replace this module's lines in note.uncertain with a fresh check of note.medications.
    Returns the note (changed in place)."""
    keep = [u for u in note.uncertain if not u.startswith(PREFIX)]
    note.uncertain = check([m.name for m in note.medications], extra) + keep
    return note
