"""Follow-up calls: scheduled from an approved note when the patient agreed, placed only inside
calling hours, results shown by role, and the live voice bridge."""
import asyncio
import base64
import hashlib
import hmac
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from app.calls import (FakeProvider, LiveBridge, TwilioProvider, attention, e164_pk, next_slot,
                       twilio_signature_ok)
from app.config import Settings
from conftest import PATIENT, make_scribe, upload
from test_roles import PW, login

CONSENT = {"recording": True, "doctor_agreed": True, "follow_up_calls": True, "language": "ur"}
UTC = timezone.utc


def visit(client, consent=CONSENT, patient=None):
    r = client.post("/api/sessions", json={"patient": patient or PATIENT, "doctor": "Dr. Sana Malik",
                                           "department": "Medicine OPD", "consent": consent})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    upload(client, sid)
    assert client.post(f"/api/sessions/{sid}/approve").json()["status"] == "sent"
    return sid


@pytest.fixture
def fake():
    return FakeProvider()


@pytest.fixture
def scribe(tmp_path, erp, fake):
    return make_scribe(tmp_path, erp, call_provider="fake", fake_provider=fake)


def later():
    """A moment inside calling hours after the wellbeing call is due."""
    return next_slot(datetime.now(UTC) + timedelta(days=4), Settings())


def tick(client, when):
    """Run the scheduler as if it were `when` (calls are due days later)."""
    return client.app.state.calls.tick(when)


def test_approved_note_schedules_a_wellbeing_call_and_a_reminder(scribe):
    sid = visit(scribe)
    calls = scribe.get(f"/api/sessions/{sid}/calls").json()
    assert sorted(c["kind"] for c in calls) == ["reminder", "wellbeing"]
    by = {c["kind"]: c for c in calls}
    assert by["wellbeing"]["phone"] == "+923001234567" and by["wellbeing"]["patient_name"] == "Ayesha"
    assert by["reminder"]["context"]["medicines"] == ["Ferrous sulphate"]
    approved = datetime.fromisoformat(scribe.get(f"/api/sessions/{sid}").json()["approved_at"])
    wb = datetime.fromisoformat(by["wellbeing"]["due_at"])
    rem = datetime.fromisoformat(by["reminder"]["due_at"])
    assert timedelta(days=2) < wb - approved < timedelta(days=4)
    assert timedelta(days=12) < rem - approved < timedelta(days=14)
    assert by["reminder"]["appointment_date"] == (approved.astimezone(
        __import__("zoneinfo").ZoneInfo("Asia/Karachi")).date() + timedelta(days=14)).isoformat()


def test_no_calls_without_consent_or_phone(scribe):
    sid = visit(scribe, consent={**CONSENT, "follow_up_calls": False})
    assert scribe.get(f"/api/sessions/{sid}/calls").json() == []
    sid = visit(scribe, patient={**PATIENT, "phone": "abc"})
    assert scribe.get(f"/api/sessions/{sid}/calls").json() == []


def test_calls_switched_off_means_none_scheduled_and_consent_says_so(tmp_path, erp):
    c = make_scribe(tmp_path, erp)                       # SCRIBE_CALLS defaults to off
    r = c.post("/api/sessions", json={"patient": PATIENT, "doctor": "Dr", "consent": CONSENT})
    assert r.json()["consent"]["follow_up_calls"] is False
    assert c.get("/api/consent-text").json()["calls_enabled"] is False
    assert c.get("/api/me").json()["calls"] is False               # the screen hides the calls pages
    sid = r.json()["id"]
    upload(c, sid)
    assert c.post(f"/api/sessions/{sid}/approve").json()["status"] == "sent"
    assert c.get(f"/api/sessions/{sid}/calls").json() == []


def test_due_call_is_placed_and_completed(scribe):
    sid = visit(scribe)
    assert tick(scribe, datetime.now(UTC)) == 0                     # not due yet
    later = next_slot(datetime.now(UTC) + timedelta(days=4), Settings())
    assert tick(scribe, later) == 1
    wb = [c for c in scribe.get(f"/api/sessions/{sid}/calls").json() if c["kind"] == "wellbeing"][0]
    assert wb["status"] == "completed" and wb["attempts"] == 1 and not wb["needs_attention"]
    assert wb["outcome"]["feeling"] == "better" and wb["transcript"][1]["role"] == "patient"


def test_calls_wait_for_calling_hours(scribe):
    visit(scribe)
    night = datetime(2030, 1, 7, 20, 0, tzinfo=UTC)               # 01:00 in Karachi
    assert tick(scribe, night) == 0
    due = {c["kind"]: c["due_at"] for c in scribe.get("/api/calls").json()}
    assert datetime.fromisoformat(due["wellbeing"]).astimezone(
        __import__("zoneinfo").ZoneInfo("Asia/Karachi")).hour == 10
    friday_prayer = datetime(2030, 1, 4, 8, 30, tzinfo=UTC)        # Friday 13:30 in Karachi
    assert next_slot(friday_prayer, Settings()).astimezone(__import__("zoneinfo").ZoneInfo("Asia/Karachi")).hour == 15


def test_worse_patient_needs_attention_and_staff_see_no_clinical_detail(scribe, fake):
    fake.outcome |= {"feeling": "worse", "warning_signs": "fainted twice", "summary": "Worse, fainted."}
    visit(scribe)
    tick(scribe, later())
    c = scribe.get("/api/calls", params={"attention": True}).json()
    assert len(c) == 1 and "fainted twice" in c[0]["attention_reason"]
    assert c[0]["action"] == "For the doctor to review"


def test_patient_who_asks_to_stop_gets_no_more_calls(scribe, fake):
    fake.outcome |= {"stop_calls": True}
    sid = visit(scribe)
    tick(scribe, later())
    status = {c["kind"]: c["status"] for c in scribe.get(f"/api/sessions/{sid}/calls").json()}
    assert status == {"wellbeing": "completed", "reminder": "cancelled"}


def test_unanswered_call_is_retried_then_flagged(tmp_path, erp):
    fake = FakeProvider(answer=False)
    c = make_scribe(tmp_path, erp, call_provider="fake", fake_provider=fake, call_attempts=2)
    sid = visit(c)
    t = datetime.now(UTC) + timedelta(days=4)
    tick(c, next_slot(t, Settings()))
    wb = [x for x in c.get(f"/api/sessions/{sid}/calls").json() if x["kind"] == "wellbeing"][0]
    assert wb["status"] == "scheduled" and wb["attempts"] == 1          # second try in 2 hours
    tick(c, next_slot(t + timedelta(hours=3), Settings()))
    wb = [x for x in c.get(f"/api/sessions/{sid}/calls").json() if x["kind"] == "wellbeing"][0]
    assert wb["status"] == "no_answer" and wb["needs_attention"]
    assert wb["action"] == "Could not reach the patient: try by hand"


def test_withdrawing_consent_cancels_calls(scribe):
    sid = visit(scribe)
    scribe.post(f"/api/sessions/{sid}/withdraw")
    assert {c["status"] for c in scribe.app.state.call_store.list(session_id=sid)} == {"cancelled"}


def test_call_now_resolve_and_audit(scribe):
    sid = visit(scribe)
    wb = [c for c in scribe.get(f"/api/sessions/{sid}/calls").json() if c["kind"] == "wellbeing"][0]
    r = scribe.post(f"/api/calls/{wb['id']}/call-now")
    # placed straight away if it is calling hours now, otherwise moved to the next slot
    assert r.status_code == 200 and r.json()["status"] in ("completed", "scheduled")
    assert scribe.post(f"/api/calls/{wb['id']}/resolve").status_code == 409     # nothing to resolve
    rem = [c for c in scribe.get(f"/api/sessions/{sid}/calls").json() if c["kind"] == "reminder"][0]
    assert scribe.post(f"/api/calls/{rem['id']}/cancel").json()["status"] == "cancelled"
    acts = [r["action"] for r in scribe.get("/api/audit").json()]
    assert "call_scheduled" in acts and "call_now" in acts and "call_cancel" in acts


def test_roles_see_calls_differently(tmp_path, erp):
    fake = FakeProvider()
    fake.outcome |= {"side_effects": "stomach upset", "appointment": "wants_change"}
    app = make_scribe(tmp_path, erp, call_provider="fake", fake_provider=fake).app
    people = {u: TestClient(app) for u in PW}
    people["admin"].post("/api/users", json={"username": "admin", "name": "Admin", "role": "admin", "password": PW["admin"]})
    login(people["admin"], "admin")
    for u, n, role in [("dr_sana", "Dr. Sana Malik", "doctor"), ("dr_ali", "Dr. Ali Raza", "doctor"),
                       ("nurse", "Nurse Rabia", "staff")]:
        people["admin"].post("/api/users", json={"username": u, "name": n, "role": role, "password": PW[u]})
        login(people[u], u)
    visit(people["dr_sana"])
    app.state.calls.tick(later())
    nurse = people["nurse"].get("/api/calls", params={"attention": True}).json()
    assert len(nurse) == 1 and nurse[0]["action"] == "Find a new appointment time"
    assert "outcome" not in nurse[0] and "stomach" not in json.dumps(nurse)
    sana = people["dr_sana"].get("/api/calls", params={"attention": True}).json()
    assert "stomach upset" in sana[0]["attention_reason"]
    assert people["dr_ali"].get("/api/calls").json() == []
    assert people["dr_ali"].post(f"/api/calls/{sana[0]['id']}/resolve").status_code == 404
    r = people["nurse"].post(f"/api/calls/{nurse[0]['id']}/resolve")
    assert r.status_code == 200 and r.json()["action"] is None
    assert people["nurse"].get("/api/calls", params={"attention": True}).json() == []


def test_phone_numbers():
    assert e164_pk("0300-1234567") == "+923001234567"
    assert e164_pk("+92 300 1234567") == "+923001234567"
    assert e164_pk("00923001234567") == "+923001234567"
    assert e164_pk("+44 7700 900123") == "+447700900123"
    assert e164_pk("12345") is None and e164_pk(None) is None


def test_attention_rules():
    ok = {"reached": "patient", "feeling": "better", "taking_medicines": "yes", "side_effects": "",
          "warning_signs": "", "appointment": "confirmed", "wants_callback": False}
    assert attention(ok) is None
    assert "side effects" in attention(ok | {"side_effects": "nausea"})
    assert "appointment" in attention(ok | {"appointment": "wants_change"})
    assert attention(None)


# ---------------- Twilio ----------------
def test_twilio_signature():
    url, params = "https://scribe.example/calls/twilio/status/abc", {"CallStatus": "no-answer", "CallSid": "CA1"}
    sig = base64.b64encode(hmac.new(b"tok", (url + "CallSidCA1CallStatusno-answer").encode(), hashlib.sha1).digest()).decode()
    assert twilio_signature_ok("tok", url, params, sig)
    assert not twilio_signature_ok("tok", url, params | {"CallStatus": "completed"}, sig)
    assert not twilio_signature_ok("tok", url, params, "")


def twilio_settings(**kw):
    return Settings(call_provider="twilio", twilio_sid="AC" + "0" * 32, twilio_token="tok", twilio_from="+15550001111",
                    openai_api_key="sk-test", public_url="https://scribe.example", **kw)


def test_twilio_provider_places_the_call_with_a_signed_stream():
    seen = {}

    def handler(req):
        seen["url"], seen["body"] = str(req.url), req.content.decode()
        return httpx.Response(201, json={"sid": "CA123"})

    p = TwilioProvider(twilio_settings(), lambda cid: "signed-token", http=httpx.Client(transport=httpx.MockTransport(handler)))
    assert p.place({"id": "c1", "phone": "+923001234567"}) == "CA123"
    assert seen["url"].endswith("/Accounts/AC" + "0" * 32 + "/Calls.json")
    body = httpx.QueryParams(seen["body"])
    assert body["To"] == "+923001234567" and "wss://scribe.example/calls/stream" in body["Twiml"]
    assert "signed-token" in body["Twiml"] and body["StatusCallback"].endswith("/calls/twilio/status/c1")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        TwilioProvider(Settings(call_provider="twilio", twilio_sid="x", twilio_token="y", twilio_from="z",
                                public_url="https://a"), lambda c: "")


def test_twilio_status_webhook_checks_signature_and_retries(tmp_path, erp):
    s = dict(call_provider="fake", twilio_token="tok", public_url="https://scribe.example")
    c = make_scribe(tmp_path, erp, **s)
    sid = visit(c)
    cid = [x for x in c.get(f"/api/sessions/{sid}/calls").json() if x["kind"] == "wellbeing"][0]["id"]
    c.app.state.call_store.update(cid, status="calling", attempts=1)
    url = f"https://scribe.example/calls/twilio/status/{cid}"
    form = {"CallSid": "CA1", "CallStatus": "no-answer"}
    good = base64.b64encode(hmac.new(b"tok", (url + "CallSidCA1CallStatusno-answer").encode(), hashlib.sha1).digest()).decode()
    anon = TestClient(c.app)
    assert anon.post(f"/calls/twilio/status/{cid}", data=form, headers={"X-Twilio-Signature": "bad"}).status_code == 403
    assert anon.post(f"/calls/twilio/status/{cid}", data=form, headers={"X-Twilio-Signature": good}).status_code == 200
    assert c.app.state.call_store.get(cid)["status"] == "scheduled"        # will try again


# ---------------- the live bridge, with stand-in sockets ----------------
class FakeSocket:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(json.loads(raw))


def test_live_bridge_speaks_first_forwards_audio_and_saves_the_outcome():
    async def run():
        ai, to_twilio = FakeSocket(), []

        async def tw(msg):
            to_twilio.append(msg)

        call = {"id": "c1", "kind": "wellbeing", "patient_name": "Ayesha",
                "context": {"doctor": "Dr. Sana", "visit_date": "2026-12-01", "medicines": ["Ferrous sulphate"],
                            "watch_for": ["black stools"], "appointment": "2026-12-15"}}
        b = LiveBridge(Settings(hospital_name="Civil Hospital"), call, tw, ai)
        await b.start()
        start = ai.sent[0]["session"]
        assert start["audio"]["format"] == {"type": "audio/pcmu", "rate": 8000}
        assert "black stools" in start["instructions"] and "1122" in start["instructions"]
        assert [t["name"] for t in start["delegation"]["responses"]["tools"]] == ["save_outcome", "end_call"]
        await b.on_twilio({"event": "start", "start": {"streamSid": "MZ1"}})
        await b.on_twilio({"event": "media", "media": {"payload": "AAAA"}})
        assert not any(m["type"] == "session.input_audio.append" for m in ai.sent)     # not ready yet
        await b.on_openai({"type": "session.started"})
        assert "Ayesha" in ai.sent[-1]["content"] and "Civil Hospital" in ai.sent[-1]["content"]
        await b.on_twilio({"event": "media", "media": {"payload": "AAAA", "track": "inbound"}})
        assert ai.sent[-1] == {"type": "session.input_audio.append", "audio": "AAAA"}
        await b.on_openai({"type": "session.output_audio.delta", "delta": "BBBB"})
        assert to_twilio[-1] == {"event": "media", "streamSid": "MZ1", "media": {"payload": "BBBB"}}
        await b.on_openai({"type": "session.output_transcript.delta", "delta": "Aap ki tabiyat "})
        await b.on_openai({"type": "session.output_transcript.delta", "delta": "kaisi hai?"})
        await b.on_openai({"type": "session.input_audio_transcript.delta", "delta": "Behtar hai"})
        assert b.transcript == [{"role": "agent", "text": "Aap ki tabiyat kaisi hai?"},
                                {"role": "patient", "text": "Behtar hai"}]
        args = {"reached": "patient", "feeling": "better", "taking_medicines": "yes", "side_effects": "",
                "warning_signs": "", "appointment": "confirmed", "wants_callback": False, "stop_calls": False,
                "summary": "ok"}
        await b.on_openai({"type": "response.event", "event": {"type": "response.output_item.done", "item": {
            "type": "function_call", "name": "save_outcome", "call_id": "fc1", "arguments": json.dumps(args)}}})
        assert b.outcome["feeling"] == "better"
        assert ai.sent[-2]["item"]["call_id"] == "fc1" and ai.sent[-1] == {"type": "response.create"}
        await b.on_openai({"type": "session.input_speech_started"})
        assert to_twilio[-1] == {"event": "clear", "streamSid": "MZ1"}
        await b.on_twilio({"event": "stop"})
        assert b.ended.is_set()
    asyncio.run(run())


def test_agent_does_not_reveal_details_before_identity_is_confirmed():
    from app.calls import instructions
    text = instructions(Settings(), {"kind": "reminder", "patient_name": "Ayesha",
                                     "context": {"doctor": "Dr. Sana", "appointment": "2026-12-15", "guardian": None}})
    assert "never say the doctor's name" in text and "computer assistant" in text and "medical advice" in text
