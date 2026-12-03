"""Accounts and roles: admin / doctor / staff, ownership of visits, and the audit log."""
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.users import MAX_FAILED, UserStore, check_password, hash_password
from conftest import PATIENT, make_scribe, start_visit, upload

PW = {"admin": "green-lamp-2026", "dr_sana": "blue-river-2026", "dr_ali": "red-kite-2026x",
      "nurse": "quiet-hill-2026"}


@pytest.fixture
def hospital(tmp_path, erp):
    """A scribe with an admin, two doctors and a nurse; one logged-in client per person."""
    first = make_scribe(tmp_path, erp)
    app = first.app
    assert first.get("/api/me").json()["mode"] == "open"
    assert first.post("/api/users", json={"username": "nurse", "name": "Nurse Rabia", "role": "staff",
                                          "password": PW["nurse"]}).status_code == 400   # first must be admin
    assert first.post("/api/users", json={"username": "admin", "name": "Admin", "role": "admin",
                                          "password": PW["admin"]}).status_code == 201
    assert first.get("/api/sessions").status_code == 401                 # logins are now required
    c = {}
    for name in PW:
        c[name] = TestClient(app)
    login(c["admin"], "admin")
    for u, n, role in [("dr_sana", "Dr. Sana Malik", "doctor"), ("dr_ali", "Dr. Ali Raza", "doctor"),
                       ("nurse", "Nurse Rabia", "staff")]:
        r = c["admin"].post("/api/users", json={"username": u, "name": n, "role": role, "password": PW[u]})
        assert r.status_code == 201, r.text
    for u in ("dr_sana", "dr_ali", "nurse"):
        login(c[u], u)
    c["app"] = app
    return c


def login(client, username, password=None):
    r = client.post("/api/login", json={"username": username, "password": password or PW[username]})
    assert r.status_code == 200, r.text
    return r


def visit(client, patient=None):
    r = start_visit(client, patient)
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    upload(client, sid)
    return sid


def actions(admin, **q):
    return [(r["username"], r["action"]) for r in admin.get("/api/audit", params=q).json()]


def test_doctor_sees_and_edits_only_own_visits(hospital):
    sana, ali, admin = hospital["dr_sana"], hospital["dr_ali"], hospital["admin"]
    sid = visit(sana)
    s = sana.get(f"/api/sessions/{sid}").json()
    assert s["doctor"] == "Dr. Sana Malik"                    # recorded as herself, whatever the form said
    assert ali.get(f"/api/sessions/{sid}").status_code == 403
    assert ali.put(f"/api/sessions/{sid}/note", json=s["note"]).status_code == 403
    assert ali.post(f"/api/sessions/{sid}/approve").status_code == 403
    assert ali.get(f"/api/sessions/{sid}/fhir").status_code == 403
    assert [x["id"] for x in sana.get("/api/sessions").json()] == [sid]
    assert ali.get("/api/sessions").json() == []
    # the patient's history by MR number is open to any doctor (continuity of care), and logged
    assert [x["id"] for x in ali.get("/api/sessions", params={"mrn": PATIENT["mrn"]}).json()] == [sid]
    log = actions(admin)
    assert ("dr_ali", "denied") in log and ("dr_ali", "view_history") in log
    assert sana.post(f"/api/sessions/{sid}/approve").json()["status"] == "sent"


def test_staff_never_see_clinical_content(hospital):
    sana, nurse = hospital["dr_sana"], hospital["nurse"]
    sid = visit(sana)
    assert start_visit(nurse).status_code == 403
    assert nurse.get(f"/api/sessions/{sid}").status_code == 403
    assert nurse.get("/api/sessions").status_code == 403
    assert nurse.get("/api/sessions", params={"mrn": PATIENT["mrn"]}).status_code == 403
    assert nurse.get("/api/stats").status_code == 403
    v = nurse.get("/api/visits").json()[0]
    assert v["follow_up_due"] is None                          # not approved yet
    assert set(v) == {"id", "status", "created_at", "patient_name", "mrn", "phone", "doctor", "department",
                      "follow_up_due"}
    sana.post(f"/api/sessions/{sid}/approve")
    v = nurse.get("/api/visits").json()[0]
    assert v["status"] == "sent" and v["follow_up_due"]        # 14 days after approval
    assert "CBC" not in str(v) and "anaemia" not in str(v).lower()


def test_admin_reads_everything_logged_but_cannot_act_as_doctor(hospital):
    sana, admin = hospital["dr_sana"], hospital["admin"]
    sid = visit(sana)
    note = admin.get(f"/api/sessions/{sid}").json()["note"]
    assert admin.put(f"/api/sessions/{sid}/note", json=note).status_code == 403
    assert admin.post(f"/api/sessions/{sid}/approve").status_code == 403
    assert start_visit(admin).status_code == 403
    assert ("admin", "view_visit") in actions(admin, session=sid)
    assert sana.get("/api/users").status_code == 403 and sana.get("/api/audit").status_code == 403


def test_deactivating_or_resetting_a_user_ends_their_login(hospital):
    admin, ali = hospital["admin"], hospital["dr_ali"]
    uid = {u["username"]: u["id"] for u in admin.get("/api/users").json()}
    assert ali.get("/api/sessions").status_code == 200
    admin.patch(f"/api/users/{uid['dr_ali']}", json={"password": "new-ali-pass-26"})
    assert ali.get("/api/sessions").status_code == 401         # old login no longer valid
    login(ali, "dr_ali", "new-ali-pass-26")
    assert ali.get("/api/sessions").status_code == 200
    admin.patch(f"/api/users/{uid['dr_ali']}", json={"active": False})
    assert ali.get("/api/sessions").status_code == 401
    assert ali.post("/api/login", json={"username": "dr_ali", "password": "new-ali-pass-26"}).status_code == 401


def test_last_admin_cannot_be_removed_and_passwords_are_checked(hospital):
    admin = hospital["admin"]
    uid = {u["username"]: u["id"] for u in admin.get("/api/users").json()}
    r = admin.patch(f"/api/users/{uid['admin']}", json={"role": "doctor"})
    assert r.status_code == 400 and "last active admin" in r.json()["detail"]
    r = admin.post("/api/users", json={"username": "x", "name": "X", "role": "staff", "password": "short"})
    assert r.status_code == 400 and "at least" in r.json()["detail"]
    r = admin.post("/api/users", json={"username": "dr_sana", "name": "Y", "role": "staff", "password": "long-enough-1"})
    assert r.status_code == 400 and "taken" in r.json()["detail"]


def test_lockout_after_wrong_passwords(hospital):
    app, admin = hospital["app"], hospital["admin"]
    c = TestClient(app)
    for _ in range(MAX_FAILED):
        assert c.post("/api/login", json={"username": "nurse", "password": "wrong-password"}).status_code == 401
    r = c.post("/api/login", json={"username": "nurse", "password": PW["nurse"]})
    assert r.status_code == 401                                # locked even with the right password
    failed = [r for r in admin.get("/api/audit").json() if r["action"] == "login_failed"]
    assert failed[0]["detail"] == "locked" and any("too many" in r["detail"] for r in failed)


def test_forged_cookie_is_rejected(hospital):
    c = TestClient(hospital["app"])
    real = hospital["dr_sana"].cookies.get("scribe_user")
    uid, sec, micro, sig = real.split(".")
    c.cookies.set("scribe_user", f"{uid}.{int(sec) + 999999}.{micro}.{sig}")
    assert c.get("/api/sessions").status_code == 401
    c.cookies.set("scribe_user", "nonsense")
    assert c.get("/api/sessions").status_code == 401


def test_audit_chain_detects_tampering(hospital, tmp_path):
    sana, admin = hospital["dr_sana"], hospital["admin"]
    visit(sana)
    v = admin.get("/api/audit/verify").json()
    assert v["ok"] and v["rows"] > 5
    db = sqlite3.connect(tmp_path / "scribe" / "scribe.db")
    db.execute("UPDATE audit SET username = 'someone_else' WHERE action = 'create_visit'")
    db.commit()
    v = admin.get("/api/audit/verify").json()
    assert not v["ok"] and v["broken_at"] is not None


def test_first_admin_from_environment(tmp_path, erp):
    c = make_scribe(tmp_path, erp, admin_username="boss", admin_password="tall-cedar-2026")
    assert c.get("/api/me").json()["mode"] == "users"
    assert c.get("/api/sessions").status_code == 401
    login(c, "boss", "tall-cedar-2026")
    assert c.get("/api/me").json()["role"] == "admin"


def test_password_hashes():
    h = hash_password("correct horse")
    assert h.startswith("scrypt$") and "correct" not in h
    assert check_password("correct horse", h) and not check_password("wrong", h)
    assert not check_password("x", "garbage")
