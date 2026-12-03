"""Compliance basics: patient data encrypted in the file, a consent record per visit, withdrawal,
and the retention rule that removes patient data once the hospital system has the note."""
import base64
import json
import os
import sqlite3

import pytest

from app.config import Settings
from app.consent import texts
from app.crypto import Cipher, DataKeyError, load_cipher
from app.store import Store
from conftest import PATIENT, make_scribe, start_visit, upload

KEY = base64.b64encode(b"k" * 32).decode()


def sent_visit(client):
    sid = start_visit(client).json()["id"]
    upload(client, sid)
    assert client.post(f"/api/sessions/{sid}/approve").json()["status"] == "sent"
    return sid


def db_text(tmp_path) -> str:
    db = sqlite3.connect(tmp_path / "scribe" / "scribe.db")
    return "\n".join(str(r) for r in db.execute("SELECT * FROM sessions"))


# ---------------- encryption ----------------
def test_patient_data_is_not_readable_in_the_database_file(scribe, tmp_path):
    sid = sent_visit(scribe)
    raw = db_text(tmp_path)
    for secret in (PATIENT["name"], PATIENT["mrn"], PATIENT["phone"], "chakkar", "ferrous", "anaemia"):
        assert secret.lower() not in raw.lower(), secret
    assert "enc1:" in raw
    s = scribe.get(f"/api/sessions/{sid}").json()           # the app still reads it normally
    assert s["patient"]["name"] == PATIENT["name"] and "chakkar" in s["transcript"]
    assert [x["id"] for x in scribe.get("/api/sessions", params={"mrn": " MR-1001 "}).json()] == [sid]


def test_a_value_moved_to_another_row_does_not_decrypt(scribe, tmp_path):
    a = start_visit(scribe).json()["id"]
    b = start_visit(scribe, {**PATIENT, "name": "Bilal", "mrn": "MR-2"}).json()["id"]
    db = sqlite3.connect(tmp_path / "scribe" / "scribe.db")
    pa = db.execute("SELECT patient FROM sessions WHERE id = ?", (a,)).fetchone()[0]
    db.execute("UPDATE sessions SET patient = ? WHERE id = ?", (pa, b))
    db.commit()
    with pytest.raises(DataKeyError):
        Store(str(tmp_path / "scribe")).get(b)


def test_old_plain_rows_are_encrypted_at_start_up(tmp_path, erp):
    c = make_scribe(tmp_path, erp)
    sid = start_visit(c).json()["id"]
    db = sqlite3.connect(tmp_path / "scribe" / "scribe.db")        # make it look like an old database
    db.execute("UPDATE sessions SET patient = ?, mrn_index = NULL, consent = NULL WHERE id = ?",
               (json.dumps(PATIENT), sid))
    db.commit()
    assert PATIENT["name"] in db_text(tmp_path)
    store = Store(str(tmp_path / "scribe"))
    assert PATIENT["name"] not in db_text(tmp_path)
    assert store.get(sid).patient.name == PATIENT["name"]
    assert [v.id for v in store.list(mrn="mr-1001")] == [sid]


def test_wrong_key_is_refused_not_misread(tmp_path, erp):
    c = make_scribe(tmp_path, erp, data_key=KEY)
    sid = start_visit(c).json()["id"]
    other = Cipher(b"x" * 32, "environment")
    with pytest.raises(DataKeyError, match="wrong SCRIBE_DATA_KEY"):
        Store(str(tmp_path / "scribe"), other).get(sid)
    with pytest.raises(DataKeyError, match="base64"):
        load_cipher(str(tmp_path), "not base64!!")


@pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix file modes (the data folder's ACL applies)")
def test_key_file_is_private(tmp_path):
    load_cipher(str(tmp_path))
    assert oct(os.stat(tmp_path / "data.key").st_mode & 0o777) == "0o600"


# ---------------- consent ----------------
def full_consent(**kw):
    return {"recording": True, "doctor_agreed": True, "follow_up_calls": False, "language": "ur", **kw}


def test_consent_record_is_saved_and_sent_with_the_note(scribe, erp):
    r = scribe.post("/api/sessions", json={"patient": PATIENT, "doctor": "Dr. Sana", "consent": full_consent(
        given_by="guardian", guardian_name="Imran Khan", guardian_relation="husband")})
    assert r.status_code == 201
    c = r.json()["consent"]
    assert c["version"] and c["language"] == "ur" and c["given_by"] == "guardian"
    assert "ریکارڈ" in c["text"] and len(c["text_sha256"]) == 64 and c["ai"] == "demo"
    sid = r.json()["id"]
    upload(scribe, sid)
    scribe.post(f"/api/sessions/{sid}/approve")
    consent = erp.get("/fhir/Consent").json()["entry"][0]["resource"]
    assert consent["status"] == "active" and "Imran Khan" in json.dumps(consent)


@pytest.mark.parametrize("consent, msg", [
    (False, "consent"),
    (full_consent(recording=False), "consent"),
    (full_consent(doctor_agreed=False), "consent"),
    (full_consent(given_by="guardian"), "guardian"),
])
def test_recording_without_proper_consent_is_refused(scribe, consent, msg):
    r = scribe.post("/api/sessions", json={"patient": PATIENT, "doctor": "Dr. Sana", "consent": consent})
    assert r.status_code == 400 and msg in r.json()["detail"]


def test_consent_text_follows_the_hospital_set_up():
    t = texts(Settings(note_writer="claude", retention_days=30, call_provider="twilio"))
    assert "Anthropic" in t["en"]["recording"] and "30 days" in t["en"]["recording"]
    assert "OpenAI" in t["en"]["calls"] and "Anthropic" in t["ur"]["recording"]
    t = texts(Settings(note_writer="local", retention_days=0, call_provider="off"))
    assert "does not leave the hospital" in t["en"]["recording"] and "days" not in t["en"]["recording"]
    assert t["calls_enabled"] is False


def test_withdrawal_deletes_the_recording_text_and_note(scribe, tmp_path):
    sid = start_visit(scribe).json()["id"]
    upload(scribe, sid)
    r = scribe.post(f"/api/sessions/{sid}/withdraw")
    assert r.status_code == 200, r.text
    s = r.json()
    assert s["status"] == "withdrawn" and s["transcript"] is None and s["note"] is None
    assert s["consent"]["withdrawn_at"]
    assert scribe.post(f"/api/sessions/{sid}/approve").status_code == 409
    assert "chakkar" not in db_text(tmp_path)
    assert os.listdir(tmp_path / "scribe" / "audio") == []


def test_withdrawal_after_sending_says_the_hospital_record_keeps_it(scribe):
    sid = sent_visit(scribe)
    s = scribe.post(f"/api/sessions/{sid}/withdraw").json()
    assert s["status"] == "withdrawn" and "hospital record" in s["error"]


# ---------------- retention ----------------
def age(tmp_path, sid, days):
    db = sqlite3.connect(tmp_path / "scribe" / "scribe.db")
    old = f"2020-01-{days:02d}T00:00:00+00:00"
    db.execute("UPDATE sessions SET created_at = ?, sent_at = ?, approved_at = ? WHERE id = ?",
               (old, old, old, sid))
    db.commit()


def test_retention_removes_patient_data_but_keeps_review_and_statistics(scribe, tmp_path):
    old_sent = sent_visit(scribe)
    old_review = start_visit(scribe).json()["id"]
    upload(scribe, old_review)
    new_sent = sent_visit(scribe)
    age(tmp_path, old_sent, 1)
    age(tmp_path, old_review, 1)
    assert scribe.post("/api/compliance/purge").json() == {"purged": 1}
    gone = scribe.get(f"/api/sessions/{old_sent}").json()
    assert gone["purged_at"] and gone["transcript"] is None and gone["note"] is None
    assert gone["patient"]["name"].startswith("(removed") and gone["edit_stats"] is not None
    assert scribe.get(f"/api/sessions/{old_review}").json()["note"] is not None   # doctor not done yet
    assert scribe.get(f"/api/sessions/{new_sent}").json()["note"] is not None
    assert scribe.get("/api/sessions", params={"mrn": PATIENT["mrn"]}).json()[0]["id"] != old_sent
    c = scribe.get("/api/compliance").json()
    assert c["retention"]["purged_total"] == 1 and c["retention"]["notes_waiting_for_doctor"] == 1
    assert c["encryption"]["key_source"] == "key file" and c["encryption"]["warning"]
    assert c["audit"]["ok"]
    assert ("system", "retention_purge") in [(r["username"], r["action"]) for r in scribe.get("/api/audit").json()]


def test_retention_off_keeps_everything(tmp_path, erp):
    c = make_scribe(tmp_path, erp, retention_days=0)
    sid = sent_visit(c)
    age(tmp_path, sid, 1)
    assert c.post("/api/compliance/purge").json() == {"purged": 0}
