"""
tidy.py - cleans the AI draft before the doctor sees it. Same rules for every note writer.

Smaller local models (an 8B model on a laptop) make a few mistakes the prompt alone does not stop,
seen in real visits:
  - a diagnosis named after its own certainty ("confirmed", "suspected", "ruled_out"),
  - placeholder text such as "not specified" or "N/A" in a field that should be empty,
  - parts of the English note written in Urdu (the transcript copied instead of written up),
  - the same medicine listed twice with nothing that tells the two apart.
Wrong items are removed only when they carry no clinical content. Anything else stays in the note and
is pointed out in "Please check"; this never rewrites what the doctor will read as clinical text.
"""
from __future__ import annotations

import re

from .models import ConsultNote

PLACEHOLDER = re.compile(r"^\s*(?:n/?a|none|nil|unknown|not (?:specified|mentioned|documented|stated|given|said|"
                         r"discussed|recorded|available)|-+|-\d+|\.+)\s*\.?\s*$", re.I)   # "-1" is the schema's "not said"
NOT_A_DIAGNOSIS = {"confirmed", "suspected", "ruled out", "ruled_out", "likely", "possible", "diagnosis",
                   "no diagnosis", "undiagnosed"}
URDU = re.compile(r"[؀-ۿ]")


def _blank(v):
    return None if v is None or PLACEHOLDER.match(v) else v


def tidy(note: ConsultNote) -> ConsultNote:
    """Fixes the note in place and returns it."""
    # placeholders -> empty
    for f in ("chief_complaint", "history", "examination"):
        if PLACEHOLDER.match(getattr(note, f) or ""):
            setattr(note, f, "")
    for s in note.symptoms:
        s.duration, s.detail = _blank(s.duration), _blank(s.detail)
    for m in note.medications:
        m.dose, m.frequency, m.duration, m.instructions = (_blank(m.dose), _blank(m.frequency),
                                                           _blank(m.duration), _blank(m.instructions))
    for d in note.assessment:
        d.icd10 = _blank(d.icd10)
    note.follow_up.reason = _blank(note.follow_up.reason)
    for f in ("tests_ordered", "advice", "red_flags"):
        setattr(note, f, [x for x in getattr(note, f) if x.strip() and not PLACEHOLDER.match(x)])

    # names in plain words ("body_ache" -> "body ache")
    for x in (*note.symptoms, *note.assessment):
        x.name = x.name.replace("_", " ").strip()

    # empty or non-diagnosis entries
    note.assessment = [d for d in note.assessment
                       if d.name.strip() and not PLACEHOLDER.match(d.name)
                       and d.name.strip().lower().replace("-", " ") not in NOT_A_DIAGNOSIS]
    note.symptoms = [s for s in note.symptoms if s.name.strip() and not PLACEHOLDER.match(s.name)]
    note.medications = [m for m in note.medications if m.name.strip() and not PLACEHOLDER.match(m.name)]

    # exact duplicates (same medicine, dose, frequency, duration)
    seen, meds = set(), []
    for m in note.medications:
        key = tuple((x or "").strip().lower() for x in (m.name, m.dose, m.frequency, m.duration))
        if key not in seen:
            seen.add(key)
            meds.append(m)
    note.medications = meds
    names = [m.name.strip().lower() for m in note.medications]
    twice = sorted({m.name for m in note.medications if names.count(m.name.strip().lower()) > 1})

    # English fields written in Urdu
    urdu = [label for label, text in (
        ("chief complaint", note.chief_complaint), ("history", note.history), ("examination", note.examination),
        ("symptoms", " ".join(s.name + " " + (s.detail or "") for s in note.symptoms)),
        ("diagnoses", " ".join(d.name for d in note.assessment)),
        ("medicines", " ".join(" ".join(filter(None, (m.name, m.dose, m.frequency, m.duration, m.instructions)))
                               for m in note.medications)),
        ("advice", " ".join(note.advice)), ("follow-up reason", note.follow_up.reason or ""),
    ) if URDU.search(text)]

    flags = []
    if urdu:
        flags.append(f"Written in Urdu where the note should be in English: {', '.join(urdu)}. "
                     "Check the meaning and rewrite in English.")
    for name in twice:
        flags.append(f"{name} is listed more than once. Check whether one is the old dose and one the new.")
    # a medicine's course ("5 days") read as a follow-up time: a common slip of small models
    fu = note.follow_up
    if fu.needed and fu.in_days:
        for m in note.medications:
            d = re.fullmatch(r"\s*(\d+)\s*(?:days?|din)\s*", m.duration or "", re.I)
            if d and int(d.group(1)) == fu.in_days:
                flags.append(f"Follow-up in {fu.in_days} days is the same as how long {m.name} is taken. "
                             "Check that the doctor asked the patient to come back.")
                break
    note.uncertain = [u for u in note.uncertain if u not in flags] + flags
    return note
