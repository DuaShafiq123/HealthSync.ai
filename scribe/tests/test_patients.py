"""Patient register and the staff checks (heart rate from the face, ECG photo)."""
import struct

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.modules.hr_engine import HRResult
from app.vitals import HeartRateCheck, hr_next_text
from conftest import PATIENT, make_scribe
from test_roles import PW, actions, hospital, login, visit  # noqa: F401  (fixture)

NEW = {"name": "Bilal Ahmed", "age": 52, "sex": "male", "phone": "0321-5550000"}


def test_staff_register_find_and_update(hospital):
    nurse = hospital["nurse"]
    r = nurse.post("/api/patients", json=NEW)
    assert r.status_code == 200, r.text
    p = r.json()
    assert p["mrn"].startswith("HS-") and p["name"] == "Bilal Ahmed"          # MR made when none given
    assert nurse.post("/api/patients", json={**NEW, "mrn": p["mrn"]}).status_code == 409
    assert [x["id"] for x in nurse.get("/api/patients", params={"q": "bilal"}).json()] == [p["id"]]
    assert nurse.get("/api/patients", params={"q": "nobody"}).json() == []
    r = nurse.put(f"/api/patients/{p['id']}", json={**NEW, "phone": "0300-0000000"})
    assert r.json()["phone"] == "0300-0000000" and r.json()["mrn"] == p["mrn"]
    log = actions(hospital["admin"])
    assert ("nurse", "patient_create") in log and ("nurse", "patient_update") in log


def test_details_are_encrypted_at_rest(hospital):
    hospital["nurse"].post("/api/patients", json=NEW)
    db = hospital["app"].state.patients.s._db
    raw = " ".join(str(v) for r in db.execute("SELECT * FROM patients") for v in tuple(r))
    assert "Bilal" not in raw and "0321" not in raw


def test_staff_see_approved_summary_not_transcript(hospital):
    sana, nurse = hospital["dr_sana"], hospital["nurse"]
    sid = visit(sana)
    pid = nurse.post("/api/patients", json=PATIENT).json()["id"]
    v = nurse.get(f"/api/patients/{pid}").json()["visits"]
    assert [x["id"] for x in v] == [sid] and v[0]["summary"] is None            # not approved yet: nothing
    assert sana.post(f"/api/sessions/{sid}/approve").json()["status"] == "sent"
    v = nurse.get(f"/api/patients/{pid}").json()["visits"][0]
    assert v["summary"]["medications"] and "transcript" not in v and "transcript" not in v["summary"]
    assert nurse.get(f"/api/sessions/{sid}").status_code == 403                 # the full note stays closed


def test_doctor_form_fills_from_register(hospital):
    hospital["nurse"].post("/api/patients", json=PATIENT)
    p = hospital["dr_sana"].get("/api/patients/by-mrn", params={"mrn": PATIENT["mrn"]}).json()
    assert p["name"] == PATIENT["name"] and p["checks"] == []
    assert hospital["dr_sana"].get("/api/patients/by-mrn", params={"mrn": "MR-none"}).json() is None


def test_admin_cannot_take_checks(hospital):
    pid = hospital["nurse"].post("/api/patients", json=NEW).json()["id"]
    r = hospital["admin"].post(f"/api/patients/{pid}/ecg", files={"photos": ("a.jpg", b"x", "image/jpeg")})
    assert r.status_code == 403


def test_ecg_without_models_says_why(tmp_path, erp):
    c = make_scribe(tmp_path, erp, ecg_models=str(tmp_path / "none"))
    pid = c.post("/api/patients", json=NEW).json()["id"]
    assert c.get("/api/checks/status").json()["ecg"] is False
    ok, jpg = cv2.imencode(".jpg", np.full((400, 600, 3), 255, np.uint8))
    r = c.post(f"/api/patients/{pid}/ecg", files={"photos": ("ecg.jpg", jpg.tobytes(), "image/jpeg")})
    assert r.status_code == 503


def _frame(t, img):
    ok, jpg = cv2.imencode(".jpg", img)
    return struct.pack("<d", t) + jpg.tobytes()


def test_hr_socket_without_a_face(tmp_path, erp):
    c = make_scribe(tmp_path, erp)
    pid = c.post("/api/patients", json=NEW).json()["id"]
    with c.websocket_connect(f"/api/patients/{pid}/hr") as ws:
        ws.send_bytes(_frame(100.0, np.zeros((240, 320, 3), np.uint8)))
        s = ws.receive_json()
        assert s["phase"] == "Looking for the face" and s["bpm"] is None and not s["done"]
        ws.send_text("stop")
        end = ws.receive_json()
        assert end["done"] and end["saved"] is None                      # nothing measured, nothing saved
    assert c.get(f"/api/patients/{pid}").json()["checks"] == []


class _Engine:
    """Stands in for the camera engine: a steady 72 BPM with good quality after 5 s."""
    def process(self, frame, now):
        r = HRResult()
        r.face_box, r.regions, r.quality, r.label = (10, 10, 50, 50), [], 80, "Good"
        if now >= 5:
            r.bpm, r.new_estimate, r.warmup = 72.0, True, 1.0
        return r


def test_hr_check_runs_30_seconds_then_reports():
    chk = HeartRateCheck(engine=_Engine())
    img = np.zeros((100, 100, 3), np.uint8)
    t, s = 0.0, None
    while t < 60 and not (s and s["done"]):
        s = chk.step(img, t)
        t += 0.5
    assert s["done"] and 35 <= s["elapsed"] <= 36                     # 5 s to settle + the 30 s check
    assert s["report"]["bpm"] == 72 and s["report"]["verdict"] == "Reliable"
    assert "usual resting range" in hr_next_text(s["report"])


def test_hr_check_gives_up_without_a_steady_reading():
    class NoBeat(_Engine):
        def process(self, frame, now):
            r = super().process(frame, 0)
            return r
    chk = HeartRateCheck(engine=NoBeat())
    img = np.zeros((10, 10, 3), np.uint8)
    t = 0.0
    while not chk.step(img, t)["done"]:
        t += 1
    assert 75 < t <= 77 and chk.report["verdict"] == "Retake"


def test_hr_socket_needs_the_checks_permission(hospital):
    pid = hospital["nurse"].post("/api/patients", json=NEW).json()["id"]
    admin = hospital["admin"]
    with admin.websocket_connect(f"/api/patients/{pid}/hr") as ws:
        try:
            ws.receive_json()
            assert False, "admin should be refused"
        except Exception as e:                                          # closed with 4403
            assert "4403" in str(e) or getattr(e, "code", None) == 4403


def test_staff_enter_readings_by_hand(hospital):
    nurse = hospital["nurse"]
    pid = nurse.post("/api/patients", json=NEW).json()["id"]
    r = nurse.post(f"/api/patients/{pid}/checks", json={"kind": "heart_rate", "bpm": 72, "source": "oximeter"})
    assert r.status_code == 200 and r.json()["result"]["manual"] and r.json()["result"]["bpm"] == 72
    r = nurse.post(f"/api/patients/{pid}/checks", json={"kind": "ecg", "result": "ABNORMAL",
                                                       "finding": "ST elevation in V2-V4", "source": "ECG machine"})
    assert r.status_code == 200
    assert nurse.post(f"/api/patients/{pid}/checks", json={"kind": "heart_rate", "bpm": 900, "source": "x"}).status_code == 422
    assert nurse.post(f"/api/patients/{pid}/checks", json={"kind": "heart_rate", "source": "oximeter"}).status_code == 400
    assert nurse.post(f"/api/patients/{pid}/checks", json={"kind": "ecg", "source": "ECG machine"}).status_code == 400
    assert hospital["admin"].post(f"/api/patients/{pid}/checks",
                                  json={"kind": "heart_rate", "bpm": 70, "source": "oximeter"}).status_code == 403
    kinds = [(c["kind"], c["result"].get("manual")) for c in nurse.get(f"/api/patients/{pid}").json()["checks"]]
    assert kinds == [("ecg", True), ("heart_rate", True)]
    assert ("nurse", "manual_check") in actions(hospital["admin"])
