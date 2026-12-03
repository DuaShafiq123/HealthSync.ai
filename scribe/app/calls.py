"""
calls.py - automated follow-up phone calls after a visit (same approach as BookedLine).

When the doctor approves a note, and the patient agreed to calls when they gave consent:
  * wellbeing call  SCRIBE_WELLBEING_AFTER_DAYS after the visit: how are you, taking the medicines,
                    any side effects, any of the warning signs the doctor named
  * reminder call   the day before the follow-up the doctor asked for: confirm or ask to change it

The voice agent never gives medical advice and never changes a medicine. If the patient is worse,
names a warning sign or wants to talk to someone, the call is flagged "needs attention" for the
doctor and the front desk; in an emergency the agent tells them to come to the emergency department
or call 1122, and says nothing else.

Calls go out only inside the hospital's calling hours, at most SCRIBE_CALL_ATTEMPTS times.
Each call keeps its own copy of the phone number and first name (encrypted), so the retention rule
can clear the visit without cancelling a reminder that is still due.

Providers
  fake    simulated calls (demos and tests)
  twilio  real calls: Twilio places the call and streams the audio to /calls/stream, which bridges it
          to the OpenAI Live voice API (the protocol BookedLine runs in production)
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional, Protocol
from zoneinfo import ZoneInfo

import httpx

from .config import Settings
from .crypto import Cipher

log = logging.getLogger("scribe.calls")
ENCRYPTED = ("phone", "patient_name", "context", "outcome", "transcript")
OPEN = ("scheduled", "calling")
EMERGENCY_NUMBER = "1122"


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def e164_pk(phone: Optional[str]) -> Optional[str]:
    """0300-1234567 / 0092... / +92... -> +923001234567 (Pakistani mobiles); other +numbers as given."""
    if not phone:
        return None
    raw = phone.strip()
    digits = "".join(ch for ch in raw if ch.isdigit())
    if digits.startswith("0092"):
        digits = digits[2:]
    if digits.startswith("03") and len(digits) == 11:
        digits = "92" + digits[1:]
    if digits.startswith("923") and len(digits) == 12:
        return "+" + digits
    if raw.startswith("+") and 8 <= len(digits) <= 15:
        return "+" + digits
    return None


# ---------------- storage ----------------
class CallStore:
    def __init__(self, db: sqlite3.Connection, lock: threading.Lock, cipher: Cipher):
        self._db, self._lock, self.cipher = db, lock, cipher
        with self._lock:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS calls (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL, doctor_id TEXT, doctor TEXT,
                    kind TEXT NOT NULL CHECK (kind IN ('wellbeing', 'reminder')),
                    due_at TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                    last_attempt_at TEXT, provider_ref TEXT, ended_at TEXT, error TEXT,
                    phone TEXT, patient_name TEXT, context TEXT, outcome TEXT, transcript TEXT,
                    needs_attention INTEGER NOT NULL DEFAULT 0, attention_reason TEXT,
                    resolved_at TEXT, resolved_by TEXT, created_at TEXT NOT NULL, purged_at TEXT);
                CREATE INDEX IF NOT EXISTS calls_due ON calls (status, due_at);
                CREATE INDEX IF NOT EXISTS calls_session ON calls (session_id);""")
            self._db.commit()

    def _enc(self, cid: str, f: dict) -> dict:
        out = {}
        for k, v in f.items():
            if isinstance(v, (dict, list)):
                v = json.dumps(v, ensure_ascii=False)
            out[k] = self.cipher.encrypt(v, f"calls.{k}.{cid}") if k in ENCRYPTED else v
        return out

    def _dec(self, r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in ENCRYPTED:
            d[k] = self.cipher.decrypt(d[k], f"calls.{k}.{d['id']}")
        for k in ("context", "outcome", "transcript"):
            d[k] = json.loads(d[k]) if d[k] else None
        d["needs_attention"] = bool(d["needs_attention"])
        return d

    def add(self, **f) -> str:
        cid = uuid.uuid4().hex[:12]
        f = self._enc(cid, {"id": cid, "status": "scheduled", "created_at": now_utc().isoformat(timespec="seconds"), **f})
        with self._lock:
            self._db.execute(f"INSERT INTO calls ({', '.join(f)}) VALUES ({', '.join('?' for _ in f)})",
                             tuple(f.values()))
            self._db.commit()
        return cid

    def get(self, cid: str) -> Optional[dict]:
        with self._lock:
            r = self._db.execute("SELECT * FROM calls WHERE id = ?", (cid,)).fetchone()
        return self._dec(r) if r else None

    def update(self, cid: str, allowed_from: Optional[tuple] = None, **f) -> bool:
        f = self._enc(cid, f)
        sql = f"UPDATE calls SET {', '.join(f'{k} = ?' for k in f)} WHERE id = ?"
        args = [*f.values(), cid]
        if allowed_from:
            sql += f" AND status IN ({', '.join('?' for _ in allowed_from)})"
            args += list(allowed_from)
        with self._lock:
            n = self._db.execute(sql, args).rowcount
            self._db.commit()
        return n == 1

    def list(self, *, doctor_id: Optional[str] = None, session_id: Optional[str] = None,
             attention: bool = False, limit: int = 200) -> list[dict]:
        sql, where, args = "SELECT * FROM calls", [], []
        if doctor_id:
            where.append("doctor_id = ?"); args.append(doctor_id)
        if session_id:
            where.append("session_id = ?"); args.append(session_id)
        if attention:
            where.append("needs_attention = 1 AND resolved_at IS NULL")
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY due_at DESC LIMIT ?", (*args, limit)).fetchall()
        return [self._dec(r) for r in rows]

    def due(self, now_iso: str) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM calls WHERE status = 'scheduled' AND due_at <= ? ORDER BY due_at",
                                    (now_iso,)).fetchall()
        return [self._dec(r) for r in rows]

    def cancel_for_session(self, session_id: str, reason: str) -> int:
        with self._lock:
            n = self._db.execute("UPDATE calls SET status = 'cancelled', error = ? WHERE session_id = ? AND status = 'scheduled'",
                                 (reason, session_id)).rowcount
            self._db.commit()
        return n

    def purge_before(self, cutoff_iso: str) -> int:
        """Finished calls older than the cutoff: keep that the call happened, drop what was said."""
        with self._lock:
            n = self._db.execute(
                "UPDATE calls SET phone = NULL, patient_name = NULL, context = NULL, outcome = NULL, transcript = NULL,"
                " purged_at = ? WHERE purged_at IS NULL AND status NOT IN ('scheduled', 'calling')"
                " AND COALESCE(ended_at, due_at) < ?", (now_utc().isoformat(timespec="seconds"), cutoff_iso)).rowcount
            self._db.commit()
        return n


# ---------------- when to call ----------------
def call_window(settings: Settings) -> tuple[int, int]:
    try:
        a, b = (int(x) for x in settings.call_hours.split("-"))
        if 0 <= a < b <= 24:
            return a, b
    except ValueError:
        pass
    return 10, 19


def next_slot(when: datetime, settings: Settings) -> datetime:
    """The first moment at or after `when` inside calling hours (hospital time). Fridays 13-15 skipped
    (Jumu'ah)."""
    tz = ZoneInfo(settings.timezone)
    start, end = call_window(settings)
    t = when.astimezone(tz)
    for _ in range(14):
        if t.hour < start:
            t = t.replace(hour=start, minute=0, second=0, microsecond=0)
        if t.weekday() == 4 and 13 <= t.hour < 15:
            t = t.replace(hour=15, minute=0, second=0, microsecond=0)
        if t.hour < end:
            return t.astimezone(timezone.utc)
        t = (t + timedelta(days=1)).replace(hour=start, minute=0, second=0, microsecond=0)
    return t.astimezone(timezone.utc)


def plan_calls(settings: Settings, visit, approved_at: str) -> list[dict]:
    """The calls a sent visit gets (none if the patient did not agree, or there is no usable phone)."""
    consent = visit.consent or {}
    phone = e164_pk(visit.patient.phone)
    if settings.call_provider == "off" or not consent.get("follow_up_calls") or consent.get("withdrawn_at") or not phone:
        return []
    tz = ZoneInfo(settings.timezone)
    visit_day = datetime.fromisoformat(approved_at).astimezone(tz)
    note = visit.note
    fu = note.follow_up if note else None
    appointment = None
    if fu and fu.needed and fu.in_days:
        appointment = (visit_day.date() + timedelta(days=fu.in_days)).isoformat()
    first = visit.patient.name.split()[0] if visit.patient.name.split() else ""
    context = {
        "doctor": visit.doctor, "department": visit.department, "visit_date": visit_day.date().isoformat(),
        "appointment": appointment,
        "medicines": [m.name for m in note.medications] if note else [],
        "watch_for": list(note.red_flags) if note else [],
        "guardian": consent.get("guardian_name") if consent.get("given_by") == "guardian" else None,
        "age": visit.patient.age,
    }
    base = dict(session_id=visit.id, doctor_id=visit.doctor_id, doctor=visit.doctor, phone=phone,
                patient_name=first, context=context)
    out = []
    wb = visit_day.replace(hour=11, minute=0, second=0, microsecond=0) + timedelta(days=settings.wellbeing_after_days)
    if settings.wellbeing_after_days > 0 and (not fu or not fu.in_days or settings.wellbeing_after_days < fu.in_days - 1):
        out.append({**base, "kind": "wellbeing", "due_at": next_slot(wb, settings).isoformat(timespec="seconds")})
    if appointment and fu.in_days >= 2:
        day_before = visit_day.replace(hour=11, minute=0, second=0, microsecond=0) + timedelta(days=fu.in_days - 1)
        out.append({**base, "kind": "reminder", "due_at": next_slot(day_before, settings).isoformat(timespec="seconds")})
    return out


# ---------------- what the agent says and records ----------------
OUTCOME_TOOL = {
    "type": "function", "name": "save_outcome",
    "description": "Save what you learned on this call. Call it once, before saying goodbye.",
    "parameters": {"type": "object", "additionalProperties": False, "properties": {
        "reached": {"type": "string", "enum": ["patient", "guardian", "wrong_person", "voicemail", "refused"]},
        "feeling": {"type": "string", "enum": ["better", "same", "worse", "unknown"]},
        "taking_medicines": {"type": "string", "enum": ["yes", "partly", "no", "unknown"]},
        "side_effects": {"type": "string", "description": "In English, as the patient described them; empty if none"},
        "warning_signs": {"type": "string", "description": "Any of the warning signs, or anything that sounds "
                                                           "serious, in English; empty if none"},
        "appointment": {"type": "string", "enum": ["confirmed", "wants_change", "will_not_come", "not_discussed"]},
        "wants_callback": {"type": "boolean", "description": "They asked to speak to a doctor, nurse or the front desk"},
        "stop_calls": {"type": "boolean", "description": "They asked not to be called again"},
        "summary": {"type": "string", "description": "Two short sentences in English for the doctor"},
    }, "required": ["reached", "feeling", "taking_medicines", "side_effects", "warning_signs", "appointment",
                    "wants_callback", "stop_calls", "summary"]},
}
END_TOOL = {"type": "function", "name": "end_call", "description": "Hang up after your goodbye.",
            "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}}


def instructions(settings: Settings, call: dict) -> str:
    c = call["context"] or {}
    who = c.get("guardian") or call["patient_name"] or "the patient"
    lines = [
        f"You are the automated follow-up assistant of {settings.hospital_name}, calling on behalf of {c.get('doctor')}.",
        "Speak Urdu the way people in Pakistan speak it on the phone, mixing in common English words "
        "(medicine, report, appointment). Short sentences, warm and respectful (aap, ji). If they answer in English, "
        "speak English.",
        f"First ask to speak to {who}. Until you know you are speaking to {who}"
        + (" or the patient" if c.get("guardian") else "") + ", say only that you are calling from the hospital; "
        "never say the doctor's name, department, medicines or why they visited. If it is the wrong person, apologise, "
        "save the outcome with reached=wrong_person and end the call.",
        "Say early in the call that you are a computer assistant, not a person.",
        "Never give medical advice, never say a symptom is fine or not, never change or explain a dose. "
        "For any medical question say the doctor will answer it and set wants_callback.",
        f"If they describe an emergency (chest pain, trouble breathing, fainting, heavy bleeding, fits, confusion, "
        f"very high fever in a child, or anything they say is severe) tell them to go to the emergency department now "
        f"or call {EMERGENCY_NUMBER}, record it in warning_signs, and end the call politely.",
    ]
    if call["kind"] == "wellbeing":
        lines.append(f"This call: they saw {c.get('doctor')} on {c.get('visit_date')}. Ask how they feel now compared "
                     "with the visit (better, same, worse).")
        if c.get("medicines"):
            lines.append("Ask whether they are taking the medicines the doctor gave ("
                         + ", ".join(c["medicines"]) + ") and whether they noticed any side effects. Do not name doses.")
        if c.get("watch_for"):
            lines.append("Ask gently, one at a time, about these warning signs the doctor asked to watch for: "
                         + "; ".join(c["watch_for"]) + ".")
        if c.get("appointment"):
            lines.append(f"Remind them of the next appointment on {c['appointment']} and ask if they can come.")
    else:
        lines.append(f"This call: remind them of the follow-up appointment with {c.get('doctor')} on "
                     f"{c.get('appointment')} (tomorrow). Ask them to bring their reports and medicines. Ask if they can "
                     "come; if not, say the front desk will call to find a new time (appointment=wants_change).")
    if settings.hospital_phone:
        lines.append(f"If they want to call back, the hospital number is {settings.hospital_phone}.")
    lines += [
        "If they ask not to be called again, agree, set stop_calls and end the call.",
        "Before saying goodbye, call save_outcome once with everything you learned, then say goodbye and call end_call.",
        "Keep the whole call under three minutes.",
    ]
    return "\n".join(lines)


def opening_line(settings: Settings, call: dict) -> str:
    who = (call["context"] or {}).get("guardian") or call["patient_name"]
    return (f"Assalam o alaikum. Main {settings.hospital_name} ki taraf se automated assistant bol rahi hoon. "
            f"Kya meri baat {who + ' se' if who else 'mareez se'} ho rahi hai?")


def attention(outcome: Optional[dict]) -> Optional[str]:
    """Why a person at the hospital should look at this call, or None."""
    if not outcome:
        return "The call ended before the assistant could save what was said"
    reasons = []
    if (outcome.get("warning_signs") or "").strip():
        reasons.append("warning signs: " + outcome["warning_signs"].strip())
    if outcome.get("feeling") == "worse":
        reasons.append("feels worse")
    if (outcome.get("side_effects") or "").strip():
        reasons.append("side effects: " + outcome["side_effects"].strip())
    if outcome.get("taking_medicines") in ("no", "partly"):
        reasons.append(f"taking medicines: {outcome['taking_medicines']}")
    if outcome.get("appointment") in ("wants_change", "will_not_come"):
        reasons.append("appointment: " + outcome["appointment"].replace("_", " "))
    if outcome.get("wants_callback"):
        reasons.append("asked for a call back")
    return "; ".join(reasons) or None


# ---------------- providers ----------------
class CallProvider(Protocol):
    def place(self, call: dict) -> str: ...


@dataclass
class FakeProvider:
    """Answers at once with a simulated conversation. `script` can be swapped in tests."""
    finish: Callable[[str, dict, list], None] = None     # set by Calls
    outcome: dict = field(default_factory=lambda: {
        "reached": "patient", "feeling": "better", "taking_medicines": "yes", "side_effects": "",
        "warning_signs": "", "appointment": "confirmed", "wants_callback": False, "stop_calls": False,
        "summary": "Feeling better, taking the medicines, will come to the follow-up."})
    answer: bool = True

    def place(self, call: dict) -> str:
        ref = "FAKE-" + uuid.uuid4().hex[:8]
        if not self.answer:
            self.finish(call["id"], None, [], status="no_answer")
            return ref
        transcript = [
            {"role": "agent", "text": "Assalam o alaikum. Main hospital ki taraf se automated assistant bol rahi hoon."},
            {"role": "patient", "text": "Wa alaikum assalam, ji main hi hoon."},
            {"role": "agent", "text": "Aap ki tabiyat ab kaisi hai, doctor sahab se milne ke baad?"},
            {"role": "patient", "text": "Pehle se behtar hai, dawai le rahi hoon."},
        ]
        self.finish(call["id"], dict(self.outcome), transcript)
        return ref


class TwilioProvider:
    """Places the call with Twilio's REST API; Twilio then opens /calls/stream with the call's audio."""

    def __init__(self, settings: Settings, token_for: Callable[[str], str], http: Optional[httpx.Client] = None):
        missing = [n for n, v in (("TWILIO_ACCOUNT_SID", settings.twilio_sid), ("TWILIO_AUTH_TOKEN", settings.twilio_token),
                                  ("TWILIO_FROM_NUMBER", settings.twilio_from), ("OPENAI_API_KEY", settings.openai_api_key),
                                  ("SCRIBE_PUBLIC_URL", settings.public_url)) if not v]
        if missing:
            raise ValueError("SCRIBE_CALLS=twilio needs " + ", ".join(missing))
        self.s, self.token_for = settings, token_for
        self.http = http or httpx.Client(timeout=20)
        self.base = settings.public_url.rstrip("/")

    def twiml(self, cid: str) -> str:
        ws = self.base.replace("https://", "wss://").replace("http://", "ws://") + "/calls/stream"
        return ('<?xml version="1.0" encoding="UTF-8"?><Response><Connect>'
                f'<Stream url="{ws}"><Parameter name="callId" value="{cid}"/>'
                f'<Parameter name="token" value="{self.token_for(cid)}"/></Stream></Connect></Response>')

    def place(self, call: dict) -> str:
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.s.twilio_sid}/Calls.json"
        data = {"To": call["phone"], "From": self.s.twilio_from, "Twiml": self.twiml(call["id"]),
                "StatusCallback": f"{self.base}/calls/twilio/status/{call['id']}", "StatusCallbackMethod": "POST",
                "Timeout": "30", "TimeLimit": "420",
                "StatusCallbackEvent": ["initiated", "ringing", "answered", "completed"]}
        r = self.http.post(url, data=data, auth=(self.s.twilio_sid, self.s.twilio_token))
        if r.status_code >= 300:
            raise RuntimeError(f"Twilio refused the call ({r.status_code}): {r.text[:200]}")
        return r.json()["sid"]

    def hangup(self, call_sid: str) -> None:
        url = f"https://api.twilio.com/2010-04-01/Accounts/{self.s.twilio_sid}/Calls/{call_sid}.json"
        self.http.post(url, data={"Status": "completed"}, auth=(self.s.twilio_sid, self.s.twilio_token))


def twilio_signature_ok(token: str, url: str, params: dict, signature: str) -> bool:
    """Twilio's X-Twilio-Signature: HMAC-SHA1 over the URL plus the sorted form fields."""
    payload = url + "".join(k + params[k] for k in sorted(params))
    good = base64.b64encode(hmac.new(token.encode(), payload.encode(), hashlib.sha1).digest()).decode()
    return bool(signature) and hmac.compare_digest(good, signature)


# ---------------- the scheduler ----------------
class Calls:
    def __init__(self, settings: Settings, store: CallStore, provider: Optional[CallProvider] = None,
                 on_event: Callable[[str, dict], None] = lambda action, call: None):
        self.s, self.store, self.on_event = settings, store, on_event
        self._key = hashlib.sha256(b"healthsync/call-stream/" + store.cipher._index).digest()
        if provider is None:
            provider = (FakeProvider() if settings.call_provider == "fake" else
                        TwilioProvider(settings, self.stream_token) if settings.call_provider == "twilio" else None)
        if isinstance(provider, FakeProvider):
            provider.finish = self.finish
        self.provider = provider
        self._tick_lock = threading.Lock()

    def stream_token(self, cid: str) -> str:
        exp = str(int(time.time()) + 3600)
        return exp + "." + hmac.new(self._key, f"{cid}.{exp}".encode(), hashlib.sha256).hexdigest()

    def stream_token_ok(self, cid: str, token: str) -> bool:
        exp, _, sig = (token or "").partition(".")
        good = hmac.new(self._key, f"{cid}.{exp}".encode(), hashlib.sha256).hexdigest()
        return exp.isdigit() and int(exp) > time.time() and hmac.compare_digest(sig, good)

    def schedule(self, visit, approved_at: str) -> list[str]:
        ids = [self.store.add(**c) for c in plan_calls(self.s, visit, approved_at)]
        for cid in ids:
            self.on_event("call_scheduled", self.store.get(cid))
        return ids

    def tick(self, now: Optional[datetime] = None) -> int:
        """Place every call that is due and inside calling hours. Returns how many were placed."""
        if self.provider is None:
            return 0
        now = now or now_utc()
        placed = 0
        with self._tick_lock:
            for call in self.store.due(now.isoformat(timespec="seconds")):
                slot = next_slot(now, self.s)
                if slot > now:                               # outside calling hours: move it, do not call
                    self.store.update(call["id"], ("scheduled",), due_at=slot.isoformat(timespec="seconds"))
                    continue
                if not self.store.update(call["id"], ("scheduled",), status="calling", attempts=call["attempts"] + 1,
                                         last_attempt_at=now.isoformat(timespec="seconds"), error=None):
                    continue
                try:
                    ref = self.provider.place(self.store.get(call["id"]))
                    self.store.update(call["id"], provider_ref=ref)
                    placed += 1
                except Exception as e:                       # noqa: BLE001 - keep the call, retry later
                    log.warning("placing call %s failed: %s", call["id"], e)
                    self.retry_or_give_up(call["id"], f"{type(e).__name__}: {e}"[:300], "failed")
        return placed

    def retry_or_give_up(self, cid: str, error: str, final_status: str) -> None:
        call = self.store.get(cid)
        if call is None or call["status"] != "calling":
            return
        if call["attempts"] < self.s.call_attempts:
            nxt = next_slot(now_utc() + timedelta(hours=2), self.s)
            self.store.update(cid, ("calling",), status="scheduled", due_at=nxt.isoformat(timespec="seconds"), error=error)
        else:
            self.store.update(cid, ("calling",), status=final_status, error=error,
                              ended_at=now_utc().isoformat(timespec="seconds"), needs_attention=1,
                              attention_reason=f"Could not reach the patient after {call['attempts']} attempts")
            self.on_event("call_unreached", self.store.get(cid))

    def finish(self, cid: str, outcome: Optional[dict], transcript: list, status: str = "completed") -> None:
        """End of a call: save what was said and decide whether someone at the hospital must act."""
        if status != "completed":
            return self.retry_or_give_up(cid, status.replace("_", " "), status)
        if outcome and outcome.get("reached") in ("voicemail",) or (outcome is None and not any(
                t["role"] == "patient" for t in transcript)):
            self.store.update(cid, transcript=transcript, outcome=outcome)
            return self.retry_or_give_up(cid, "no conversation (voicemail or hung up)", "no_answer")
        why = attention(outcome)
        if outcome and outcome.get("reached") == "wrong_person":
            why = "Wrong number: check the patient's phone number"
        self.store.update(cid, ("calling",), status="completed", outcome=outcome, transcript=transcript,
                          ended_at=now_utc().isoformat(timespec="seconds"), needs_attention=int(bool(why)),
                          attention_reason=why)
        call = self.store.get(cid)
        if outcome and outcome.get("stop_calls"):
            self.store.cancel_for_session(call["session_id"], "patient asked not to be called")
        self.on_event("call_completed", call)

    def call_now(self, cid: str) -> bool:
        return self.store.update(cid, ("scheduled", "no_answer", "failed"), status="scheduled",
                                 due_at=now_utc().isoformat(timespec="seconds"))


# ---------------- the live audio bridge (Twilio media stream <-> OpenAI Live) ----------------
class LiveBridge:
    """One phone call. `twilio_recv`/`twilio_send` talk to Twilio's media stream; `openai` is a connected
    websocket to the OpenAI Live API. Both are passed in, so the logic is testable without a network."""

    def __init__(self, settings: Settings, call: dict, twilio_send, openai, *, max_seconds: int = 420,
                 silence_seconds: int = 40):
        self.s, self.call, self.twilio_send, self.ai = settings, call, twilio_send, openai
        self.stream_sid: Optional[str] = None
        self.transcript: list[dict] = []
        self.outcome: Optional[dict] = None
        self.ended = asyncio.Event()
        self.end_reason = "caller_hung_up"
        self.ready = False
        self.max_seconds, self.silence_seconds = max_seconds, silence_seconds
        self.last_heard = time.monotonic()

    async def start(self) -> None:
        await self.ai.send(json.dumps({"type": "session.start", "session": {
            "model": self.s.openai_live_model,
            "instructions": instructions(self.s, self.call),
            "audio": {"format": {"type": "audio/pcmu", "rate": 8000}, "output": {"voice": self.s.openai_live_voice}},
            "delegation": {"type": "responses", "responses": {
                "model": self.s.openai_delegate_model, "instructions": instructions(self.s, self.call),
                "tools": [OUTCOME_TOOL, END_TOOL]}},
        }}))

    def _text(self, role: str, text) -> None:
        if not isinstance(text, str) or not text:
            return
        if self.transcript and self.transcript[-1]["role"] == role:
            self.transcript[-1]["text"] += text
        else:
            self.transcript.append({"role": role, "text": text.lstrip()})
        if role == "patient":
            self.last_heard = time.monotonic()

    async def on_openai(self, ev: dict) -> None:
        t = str(ev.get("type", ""))
        if t == "session.started":
            self.ready = True
            line = opening_line(self.s, self.call)
            await self.ai.send(json.dumps({"type": "session.instructions.append", "delegation_id": None,
                                           "content": f'Your first spoken line on this call is, verbatim: "{line}"'}))
            await self.ai.send(json.dumps({"type": "session.commentary.append", "delegation_id": None, "content": line}))
        elif t == "session.output_audio.delta" and ev.get("delta"):
            await self.twilio_send({"event": "media", "streamSid": self.stream_sid, "media": {"payload": ev["delta"]}})
        elif t == "session.output_transcript.delta":
            self._text("agent", ev.get("delta"))
        elif t == "response.event":
            inner = ev.get("event") or {}
            item = inner.get("item") or {}
            if inner.get("type") == "response.output_item.done" and item.get("type") == "function_call":
                await self.on_tool(item)
        elif t == "error":
            log.warning("openai live error on call %s: %s", self.call["id"], str(ev.get("error"))[:300])
            if not self.ready:
                self.end_reason = "model_error"
                self.ended.set()
        elif "input" in t and "transcript" in t:
            self._text("patient", ev.get("delta") if ev.get("delta") is not None else ev.get("transcript"))
        elif any(k in t for k in ("interrupt", "speech_started")):
            await self.twilio_send({"event": "clear", "streamSid": self.stream_sid})

    async def on_tool(self, item: dict) -> None:
        try:
            args = json.loads(item.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        if item.get("name") == "save_outcome":
            self.outcome = {k: args.get(k) for k in OUTCOME_TOOL["parameters"]["properties"]}
            out = {"ok": True}
        elif item.get("name") == "end_call":
            out = {"ok": True, "note": "The call ends after your goodbye. Say nothing else."}
            self.end_reason = "agent_ended"
            asyncio.get_running_loop().call_later(4.0, self.ended.set)   # let the goodbye play
        else:
            out = {"ok": False, "error": f"unknown tool {item.get('name')}"}
        await self.ai.send(json.dumps({"type": "response.item.create", "item": {
            "type": "function_call_output", "call_id": item.get("call_id"), "output": json.dumps(out)}}))
        await self.ai.send(json.dumps({"type": "response.create"}))

    async def on_twilio(self, msg: dict) -> None:
        ev = msg.get("event")
        if ev == "start":
            self.stream_sid = (msg.get("start") or {}).get("streamSid")
        elif ev == "media" and self.ready:
            if (msg.get("media") or {}).get("track", "inbound") == "inbound":
                await self.ai.send(json.dumps({"type": "session.input_audio.append", "audio": msg["media"]["payload"]}))
        elif ev == "stop":
            self.ended.set()

    async def watchdog(self) -> None:
        started = time.monotonic()
        while not self.ended.is_set():
            await asyncio.sleep(1)
            now = time.monotonic()
            if now - started > self.max_seconds:
                self.end_reason = "max_duration"; self.ended.set()
            elif self.ready and now - self.last_heard > self.silence_seconds:
                self.end_reason = "silence"; self.ended.set()


def staff_action(call: dict) -> Optional[str]:
    """What the front desk should do, without clinical detail (that is for the doctor)."""
    if not call["needs_attention"] or call.get("resolved_at"):
        return None
    o = call.get("outcome") or {}
    if o.get("reached") == "wrong_person":
        return "Wrong number: update the patient's phone"
    if call["status"] in ("no_answer", "failed"):
        return "Could not reach the patient: try by hand"
    if o.get("appointment") in ("wants_change", "will_not_come"):
        return "Find a new appointment time"
    if o.get("wants_callback"):
        return "Patient asked for a call back"
    return "For the doctor to review"


def basic_view(call: dict) -> dict:
    c = call.get("context") or {}
    o = call.get("outcome") or {}
    return {k: call[k] for k in ("id", "session_id", "kind", "due_at", "status", "attempts", "patient_name", "phone",
                                 "doctor", "needs_attention", "resolved_at", "ended_at")} | {
        "appointment_date": c.get("appointment"), "appointment": o.get("appointment"),
        "action": staff_action(call), "purged": bool(call.get("purged_at"))}


def full_view(call: dict) -> dict:
    return basic_view(call) | {k: call.get(k) for k in ("outcome", "transcript", "attention_reason", "error",
                                                         "resolved_by", "context")}
