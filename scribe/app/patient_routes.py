"""
patient_routes.py - the patient register and the staff checks (heart rate from the face, ECG photo).

Who may do what (auth.PERMISSIONS): staff and doctors register patients and take checks; staff, admins
and doctors see a patient's checks and the summary of the doctor's APPROVED notes (no transcript, no
draft). Every read and every check is in the audit log.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Callable, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect

from .models import ManualCheck, PatientIn, SessionView
from .patients import PatientError, PatientStore
from .store import Store
from .vitals import EcgService, HeartRateCheck, VitalsUnavailable, decode_frame, hr_available, hr_next_text

log = logging.getLogger("scribe")
MAX_PHOTO_MB = 15
MAX_PHOTOS = 4


def visit_summary(s: SessionView) -> Optional[dict]:
    """What the doctor approved, for staff. None until the note is approved."""
    n = s.note
    if n is None or not s.approved_at:
        return None
    return {
        "chief_complaint": n.chief_complaint,
        "diagnoses": [{"name": d.name, "certainty": d.certainty} for d in n.assessment if d.certainty != "ruled_out"],
        "medications": [m.model_dump() for m in n.medications],
        "tests_ordered": n.tests_ordered, "advice": n.advice, "red_flags": n.red_flags,
        "follow_up": n.follow_up.model_dump(), "patient_summary_urdu": n.patient_summary_urdu,
    }


def register(app: FastAPI, *, store: Store, auth, need: Callable, audit: Callable, users, ecg_models: str,
             hr_check_factory: Callable[[], HeartRateCheck] = HeartRateCheck,
             ecg: Optional[EcgService] = None) -> PatientStore:
    patients = PatientStore(store)
    ecg = ecg or EcgService(ecg_models)

    def must(pid: str) -> dict:
        p = patients.get(pid)
        if p is None:
            raise HTTPException(404, "No such patient")
        return p

    @app.get("/api/checks/status")
    def checks_status(request: Request) -> dict:
        need(request, "patients")
        hr = hr_available()
        return {"heart_rate": hr is None, "heart_rate_problem": hr, "ecg": ecg.problem() is None,
                "ecg_problem": ecg.problem()}

    @app.get("/api/patients")
    def list_patients(request: Request, q: str = "", limit: int = 200) -> list[dict]:
        need(request, "patients")
        audit(request, "list_patients", detail=f"search {q!r}" if q else "")
        out = patients.list(q, min(max(limit, 1), 500))
        for p in out:
            last = patients.checks(p["id"], 1)
            p["last_check"] = last[0] if last else None
        return out

    @app.post("/api/patients")
    def create_patient(body: PatientIn, request: Request) -> dict:
        p = need(request, "patients")
        try:
            out = patients.create(body, created_by=p.name or "open")
        except PatientError as e:
            raise HTTPException(409, str(e)) from e
        audit(request, "patient_create", detail=f"patient {out['id']}")
        return out

    @app.put("/api/patients/{pid}")
    def update_patient(pid: str, body: PatientIn, request: Request) -> dict:
        need(request, "patients")
        must(pid)
        try:
            out = patients.update(pid, body)
        except PatientError as e:
            raise HTTPException(409, str(e)) from e
        audit(request, "patient_update", detail=f"patient {pid}")
        return out

    @app.get("/api/patients/by-mrn")
    def patient_by_mrn(mrn: str, request: Request) -> Optional[dict]:
        """The doctor's consent form fills the patient's details from the register."""
        who = request.state.principal
        if who is None or not (who.can("patients") or who.can("record")):
            raise HTTPException(403, "Your role does not allow this")
        p = patients.by_mrn(mrn.strip())
        if p:
            audit(request, "patient_lookup", detail=f"patient {p['id']}")
            p["checks"] = patients.checks(p["id"], 5)
        return p

    @app.get("/api/patients/{pid}")
    def get_patient(pid: str, request: Request) -> dict:
        pr = need(request, "patients")
        p = must(pid)
        audit(request, "patient_view", detail=f"patient {pid}")
        show = pr.can("visit_summary") or pr.can("history") or pr.can("clinical_all")
        visits = []
        for s in store.list(100, mrn=p["mrn"]):
            visits.append({"id": s.id, "status": s.status, "created_at": s.created_at, "doctor": s.doctor,
                           "department": s.department, "approved_at": s.approved_at,
                           "summary": visit_summary(s) if show else None})
        return {**p, "checks": patients.checks(pid), "visits": visits}

    @app.post("/api/patients/{pid}/checks")
    def manual_check(pid: str, body: ManualCheck, request: Request) -> dict:
        """A reading typed in by staff (oximeter, pulse by hand, the ECG machine's printout)."""
        pr = need(request, "checks")
        must(pid)
        if body.kind == "heart_rate":
            if body.bpm is None:
                raise HTTPException(400, "Enter the heart rate in beats per minute")
            result = {"bpm": body.bpm, "verdict": "Entered", "manual": True, "source": body.source,
                      "note": body.note, "next": hr_next_text({"verdict": "Reliable", "bpm": body.bpm})}
        else:
            if body.result is None:
                raise HTTPException(400, "Choose the ECG result")
            result = {"result": body.result, "finding": body.finding, "manual": True, "source": body.source,
                      "note": body.note}
        saved = patients.add_check(pid, body.kind, result, pr.name or "open", pr.id)
        audit(request, "manual_check", detail=f"patient {pid}: {body.kind} entered")
        return saved

    @app.post("/api/patients/{pid}/ecg")
    async def ecg_check(pid: str, request: Request, photos: list[UploadFile] = File(...),
                        rotate: int = Form(0)) -> dict:
        pr = need(request, "checks")
        must(pid)
        if not photos or len(photos) > MAX_PHOTOS:
            raise HTTPException(400, f"Send 1 to {MAX_PHOTOS} photos of the same ECG")
        if rotate % 90:
            raise HTTPException(400, "Turn the photo by 0, 90, 180 or 270 degrees")
        data = []
        for f in photos:
            b = await f.read(MAX_PHOTO_MB * 1024 * 1024 + 1)
            if len(b) > MAX_PHOTO_MB * 1024 * 1024:
                raise HTTPException(413, f"A photo is larger than {MAX_PHOTO_MB} MB")
            data.append(b)
        try:
            result = await asyncio.to_thread(ecg.check, data, rotate)
        except VitalsUnavailable as e:
            raise HTTPException(503, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if result["result"] == "RETAKE":                 # nothing to keep: the photo was not usable
            audit(request, "ecg_check", detail=f"patient {pid}: retake")
            return {"saved": False, "result": result}
        saved = patients.add_check(pid, "ecg", result, pr.name or "open", pr.id)
        audit(request, "ecg_check", detail=f"patient {pid}: {result['result']}")
        return {"saved": True, **saved}

    @app.websocket("/api/patients/{pid}/hr")
    async def hr_socket(ws: WebSocket, pid: str):
        """The browser sends frames (8-byte time + JPEG); each answer is the live state. The final result
        is saved when the 30 s check ends, or when the browser stops early after enough readings."""
        pr = auth.principal(ws)
        await ws.accept()
        if pr is None or not pr.can("checks"):
            await ws.close(code=4403, reason="Your role does not allow this")
            return
        if patients.get(pid) is None:
            await ws.close(code=4404, reason="No such patient")
            return
        why = hr_available()
        if why:
            await ws.close(code=4503, reason="The heart-rate module cannot run here")
            return
        check = hr_check_factory()
        ip = ws.client.host if ws.client else ""

        def log_it(action, detail):
            users.audit(action, pr.user, detail=detail, username=None if pr.user else "open",
                        role=None if pr.user else "legacy", ip=ip)

        async def finish(report, early=False):
            if report is None:
                return None
            report = {**report, "next": hr_next_text(report)}
            if report.get("bpm") is None:
                log_it("hr_check", f"patient {pid}: no result")
                return None
            saved = patients.add_check(pid, "heart_rate", report, pr.name or "open", pr.id)
            log_it("hr_check", f"patient {pid}: {report['bpm']} BPM {report['verdict']}" + (" (stopped early)" if early else ""))
            return saved

        log_it("hr_check_start", f"patient {pid}")
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    raise WebSocketDisconnect()
                if msg.get("text") == "stop":
                    saved = await finish(check.stop(), early=True)
                    await ws.send_json({"done": True, "report": saved and saved["result"], "saved": saved})
                    break
                data = msg.get("bytes")
                if not data:
                    continue
                try:
                    t, frame = decode_frame(data)
                except ValueError:
                    continue
                state = await asyncio.to_thread(check.step, frame, t)
                if state["done"]:
                    saved = await finish(check.report)
                    state["report"] = saved["result"] if saved else {**check.report, "next": hr_next_text(check.report)}
                    state["saved"] = saved
                    await ws.send_json(state)
                    break
                await ws.send_json(state)
        except WebSocketDisconnect:
            return
        await ws.close()

    return patients
