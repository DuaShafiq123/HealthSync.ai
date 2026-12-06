"""
dialogue.py - the transcript shown to the doctor, line for line.

The note AI also returns a `dialogue` (the transcript split into doctor / patient turns), but a model can
shorten it or drop turns: in one real visit the local model left out four of ten turns. So the turns
shown on screen are rebuilt from the transcript itself. The AI's dialogue is only used to learn which
voice ("Speaker 1", "Speaker 2", ...) is the doctor; every word comes from the transcript.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from typing import Optional, Sequence

from .models import Turn

LINE = re.compile(r"^\s*(Doctor|Patient|Speaker \d+|Speaker \?)\s*:\s*(.*)$")
FIXED = {"Doctor": "doctor", "Patient": "patient"}


def _lines(transcript: str) -> Optional[list[tuple[str, str]]]:
    """[(label, text)] when every non-empty line carries a speaker label, else None."""
    out = []
    for raw in transcript.splitlines():
        if not raw.strip():
            continue
        m = LINE.match(raw)
        if not m:
            return None
        if m.group(2).strip():
            out.append((m.group(1), m.group(2).strip()))
    return out or None


def rebuild(transcript: str, ai_turns: Sequence[Turn]) -> Optional[list[Turn]]:
    """Every transcript line as a turn. Returns None when the transcript has no speaker labels
    (speaker separation off), so the caller keeps the AI's dialogue."""
    lines = _lines(transcript or "")
    if not lines:
        return None
    # each AI turn votes for the role of the transcript line it came from
    votes: dict[str, Counter] = defaultdict(Counter)
    for t in ai_turns:
        best, score = None, 0.0
        for label, text in lines:
            r = difflib.SequenceMatcher(None, t.text, text).ratio()
            if t.text and (t.text in text or text in t.text):
                r = max(r, 0.9)
            if r > score:
                best, score = label, r
        if best and score >= 0.5:
            votes[best][t.speaker] += 1
    roles = {}
    for label in dict.fromkeys(l for l, _ in lines):
        roles[label] = FIXED.get(label) or (votes[label].most_common(1)[0][0] if votes[label] else None)
    # a voice the AI never matched: if no one is the doctor yet, it is the first voice that speaks;
    # anyone else is the patient when there are two voices, otherwise "other"
    unknown = [l for l, r in roles.items() if r is None]
    if unknown:
        if "doctor" not in roles.values():
            roles[unknown.pop(0)] = "doctor"
        for l in unknown:
            roles[l] = "patient" if len(roles) == 2 and "patient" not in roles.values() else "other"
    return [Turn(speaker=roles[label], text=text) for label, text in lines]
