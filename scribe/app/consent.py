"""
consent.py - what the patient is told before recording, and the record of what they agreed to.

The text depends on how this hospital runs the scribe: whether the note AI runs in the cloud or on
the hospital's own server, how long text is kept, and whether follow-up calls are switched on. The
doctor reads it out (Urdu or English); the exact text, its version and a hash of it are saved with
the visit, so it can be shown later exactly what the patient was told.
"""
from __future__ import annotations

import hashlib
from typing import Optional

from .config import Settings
from .models import ConsentIn
from .store import now_iso

VERSION = "2026-12-v1"


def ai_location(settings: Settings) -> str:
    return {"claude": "cloud", "local": "on-premises"}.get(settings.note_writer, "demo")


def texts(settings: Settings) -> dict:
    """{"ur": {"recording": ..., "calls": ...}, "en": {...}} for this hospital's set-up."""
    days = settings.retention_days
    cloud = ai_location(settings) == "cloud"
    cloud_calls = settings.call_provider == "twilio"
    en_where = ("The text of the conversation, without your name, MR number or phone number, is sent to an "
                "AI service outside Pakistan (Anthropic)." if cloud else
                "The AI runs on the hospital's own computer; the conversation does not leave the hospital.")
    ur_where = ("گفتگو کا متن، آپ کے نام، ایم آر نمبر اور فون نمبر کے بغیر، پاکستان سے باہر ایک AI سروس "
                "(Anthropic) کو بھیجا جاتا ہے۔" if cloud else
                "یہ AI ہسپتال کے اپنے کمپیوٹر پر چلتا ہے؛ گفتگو ہسپتال سے باہر نہیں جاتی۔")
    en_keep = (f"The recording is deleted as soon as it has been turned into text, and the text is deleted from "
               f"this system {days} days after the note is saved in your hospital record." if days else
               "The recording is deleted as soon as it has been turned into text.")
    ur_keep = (f"ریکارڈنگ متن بنتے ہی مٹا دی جاتی ہے، اور نوٹ آپ کے ہسپتال ریکارڈ میں محفوظ ہونے کے {days} دن بعد "
               f"یہ متن اس نظام سے مٹا دیا جاتا ہے۔" if days else
               "ریکارڈنگ متن بنتے ہی مٹا دی جاتی ہے۔")
    en = {
        "recording": " ".join([
            "This consultation will be recorded so that a computer (AI) can write the doctor's note.", en_where,
            "The doctor reads and corrects the note before it goes into your record.", en_keep,
            "You can say no; your treatment will not change. You can withdraw this permission later by "
            "telling the hospital."]),
        "calls": ("After the visit, the hospital's automated assistant may phone you to ask how you are and to "
                  "remind you of your next appointment. The call is made by a computer, not a person"
                  + (", using a voice service outside Pakistan (OpenAI)." if cloud_calls else ".")
                  + " You can stop these calls at any time."),
    }
    ur = {
        "recording": " ".join([
            "اس معائنے کی گفتگو ریکارڈ کی جائے گی تاکہ کمپیوٹر (AI) ڈاکٹر کا نوٹ لکھ سکے۔", ur_where,
            "ڈاکٹر نوٹ کو آپ کے ریکارڈ میں جانے سے پہلے خود پڑھ کر درست کرتے ہیں۔", ur_keep,
            "آپ انکار کر سکتے ہیں؛ اس سے آپ کے علاج پر کوئی فرق نہیں پڑے گا۔ آپ بعد میں بھی ہسپتال کو بتا کر "
            "یہ اجازت واپس لے سکتے ہیں۔"]),
        "calls": ("معائنے کے بعد ہسپتال کا خودکار اسسٹنٹ آپ کو فون کر کے آپ کی طبیعت پوچھ سکتا ہے اور اگلی ملاقات "
                  "یاد دلا سکتا ہے۔ یہ کال ایک کمپیوٹر کرتا ہے، کوئی انسان نہیں"
                  + ("، اور اس کے لیے پاکستان سے باہر کی ایک وائس سروس (OpenAI) استعمال ہوتی ہے۔" if cloud_calls else "۔")
                  + " آپ جب چاہیں یہ کالیں بند کروا سکتے ہیں۔"),
    }
    return {"version": VERSION, "ur": ur, "en": en, "calls_enabled": settings.call_provider != "off"}


def record(settings: Settings, given: ConsentIn | bool, by_id: Optional[str], by_name: str) -> dict:
    """The consent record saved with the visit (encrypted, like the rest of the patient data)."""
    if isinstance(given, bool):                 # older clients: one checkbox for the recording
        given = ConsentIn(recording=given)
    t = texts(settings)[given.language]
    shown = t["recording"] + ("\n\n" + t["calls"] if given.follow_up_calls else "")
    return {
        "version": VERSION, "language": given.language, "text": shown,
        "text_sha256": hashlib.sha256(shown.encode()).hexdigest(),
        "recording": given.recording, "doctor_agreed": given.doctor_agreed,
        "follow_up_calls": given.follow_up_calls and settings.call_provider != "off",
        "given_by": given.given_by, "guardian_name": given.guardian_name,
        "guardian_relation": given.guardian_relation,
        "ai": ai_location(settings), "retention_days": settings.retention_days,
        "recorded_by": by_id, "recorded_by_name": by_name, "at": now_iso(),
        "withdrawn_at": None,
    }


def problems(given: ConsentIn | bool) -> Optional[str]:
    if isinstance(given, bool):
        return None if given else "Recording needs the consent of the patient and the doctor"
    if not given.recording or not given.doctor_agreed:
        return "Recording needs the consent of the patient and the doctor"
    if given.given_by == "guardian" and not (given.guardian_name or "").strip():
        return "Enter the name of the guardian who gave consent"
    return None
