"""
main.py - the scribe web service.

Flow for one consultation:
  1. POST /api/sessions                 doctor enters patient + confirms consent
  2. POST /api/sessions/{id}/audio      browser uploads the recording when the doctor presses Stop
     -> background: speech-to-text -> Claude drafts the note -> status "review"
  3. PUT  /api/sessions/{id}/note       doctor edits the draft
     PUT  /api/sessions/{id}/answers    doctor answers the AI's after-visit questions (typed, or
     POST /api/sessions/{id}/dictate    spoken: a short clip -> text for one answer)
     POST /api/sessions/{id}/revise     the AI puts the answers into the note (doctor still reviews)
  4. POST /api/sessions/{id}/approve    doctor approves -> FHIR bundle -> hospital system
Run:  uvicorn app.main:app --port 8090   (see README for Docker)
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from .auth import COOKIE, MAX_AGE, PERMISSIONS, USER_COOKIE, Auth, Principal
from .config import Settings, get_settings
from .erp import ErpClient, ErpError
from .edits import compare
from .fhir import build_bundle
from .stats import summarise
from .models import (Answers, ConsultNote, LoginBody, SessionCreate, SessionView, StaffVisit, UserCreate,
                     UserUpdate)
from .note import NoteError, NoteWriter, answered, make_note_writer
from .store import Store, now_iso
from .users import UserError, UserStore
from .transcribe import Transcriber, make_transcriber

log = logging.getLogger("scribe")
STATIC = os.path.join(os.path.dirname(__file__), "static")
LOW_CONFIDENCE = 0.35         # below this, the doctor is warned that the audio was hard to hear
AUDIO_TYPES = {"audio/webm": ".webm", "audio/ogg": ".ogg", "audio/wav": ".wav", "audio/x-wav": ".wav",
               "audio/mpeg": ".mp3", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a"}
EDITABLE = {"review", "send_failed"}
MAX_DICTATION_MB = 10          # one spoken answer, not a consultation


def create_app(settings: Optional[Settings] = None, transcriber: Optional[Transcriber] = None,
               note_writer: Optional[NoteWriter] = None, erp: Optional[ErpClient] = None) -> FastAPI:
    settings = settings or get_settings()
    store = Store(settings.data_dir)
    erp = erp or ErpClient(settings)
    app = FastAPI(title="HealthSync Consultation Scribe")
    users = UserStore(store._db, store._lock)
    auth = Auth(users, settings.access_code, os.path.join(settings.data_dir, "secret.key"))
    app.middleware("http")(auth.middleware)
    if not users.count() and settings.admin_username and settings.admin_password:
        admin = users.create(settings.admin_username, settings.admin_name, "admin", settings.admin_password)
        users.audit("user_create", None, username="system", role="system", detail=f"first admin {admin.username}")
        log.info("created the first admin account %r from SCRIBE_ADMIN_USERNAME", admin.username)
    if auth.mode() == "open":
        log.warning("No accounts and no SCRIBE_ACCESS_CODE: anyone who can reach this port can read notes")

    # ---------------- who is asking, and may they? ----------------
    def who(request: Request) -> Principal:
        return request.state.principal

    def audit(request: Request, action: str, sid: Optional[str] = None, detail: str = "") -> None:
        p = who(request)
        users.audit(action, p.user if p else None, session_id=sid, detail=detail,
                    username=None if (p and p.user) else ("shared code" if auth.mode() == "code" else "open"),
                    role=None if (p and p.user) else "legacy",
                    ip=request.client.host if request.client else "")

    def need(request: Request, perm: str) -> Principal:
        p = who(request)
        if p is None or not p.can(perm):
            raise HTTPException(403, "Your role does not allow this")
        return p

    def may_read(p: Principal, s: SessionView) -> bool:
        return p.can("clinical_all") or (p.can("clinical_own") and s.doctor_id == p.id)

    def may_edit(p: Principal, s: SessionView) -> bool:
        """Only the visit's own doctor changes or approves it (before accounts: anyone, as before)."""
        return p.can("edit_any") or (p.role == "doctor" and s.doctor_id == p.id)

    def readable(request: Request, sid: str, action: str) -> SessionView:
        s = must_get(sid)
        if not may_read(who(request), s):
            audit(request, "denied", sid, action)
            raise HTTPException(403, "This visit belongs to another doctor")
        audit(request, action, sid)
        return s

    def editable(request: Request, sid: str, action: str) -> SessionView:
        s = must_get(sid)
        if not may_edit(who(request), s):
            audit(request, "denied", sid, action)
            raise HTTPException(403, "Only the visit's doctor can do this")
        audit(request, action, sid)
        return s

    # The speech model is big: load it once, on first use, not at start-up.
    lazy: dict = {"transcriber": transcriber, "note_writer": note_writer}
    lock = threading.Lock()

    def get(name: str):
        with lock:
            if lazy[name] is None:
                lazy[name] = make_transcriber(settings) if name == "transcriber" else make_note_writer(settings)
            return lazy[name]

    if n := store.recover_interrupted():
        log.warning("%d consultation(s) were interrupted by a restart and can be retried", n)

    if settings.preload:
        # Download and load the speech model when the container starts, so the first
        # patient of the day does not wait for it.
        def preload():
            try:
                get("transcriber")
                log.info("speech model ready")
            except Exception:
                log.exception("speech model preload failed; it will be retried on the first recording")
        threading.Thread(target=preload, daemon=True).start()

    def must_get(sid: str) -> SessionView:
        s = store.get(sid)
        if s is None:
            raise HTTPException(404, "No such consultation")
        return s

    def context_for(s: SessionView) -> str:
        """What the AI may know about the visit besides the transcript. No name, MRN or phone."""
        return (f"department: {s.department or 'general OPD'}; "
                f"patient age: {s.patient.age if s.patient.age is not None else 'not given'}; "
                f"sex: {s.patient.sex or 'not given'}")

    # ---------------- background work ----------------
    def process(sid: str) -> None:
        """Background work. Every write is conditional on the status this task expects, so a
        late or duplicate run can never overwrite the doctor's edits or an approved note."""
        row = store.raw(sid)
        busy = ("transcribing", "drafting")
        try:
            transcript, conf = row["transcript"], row["transcript_confidence"]
            if transcript is None:
                t = get("transcriber").transcribe(row["audio_path"])
                transcript, conf = t.text, t.confidence
                if not store.transition(sid, ("transcribing",), transcript=transcript,
                                        transcript_confidence=conf):
                    return                               # someone else changed this visit meanwhile
                if not settings.keep_audio and row["audio_path"] and os.path.exists(row["audio_path"]):
                    os.remove(row["audio_path"])
                    store.update(sid, audio_path=None)
            if not transcript.strip():
                store.transition(sid, busy, status="failed",
                                 error="No speech was heard in the recording. Please record again.")
                return
            if not store.transition(sid, busy, status="drafting"):
                return
            note = get("note_writer").write(transcript, context_for(store.get(sid)))
            if conf is not None and conf < LOW_CONFIDENCE:
                note.uncertain.insert(0, f"Speech recognition confidence was low ({conf:.2f}). "
                                         "Check the whole note against what was said.")
            # keep the AI draft separately: comparing it with the approved note measures quality
            store.transition(sid, ("drafting",), note=note, draft_note=note, status="review",
                             ready_at=now_iso())
        except NoteError as e:
            store.transition(sid, busy, status="failed", error=str(e))
        except Exception as e:                       # keep the session, show the error, allow retry
            log.exception("processing %s failed", sid)
            store.transition(sid, busy, status="failed", error=f"{type(e).__name__}: {e}")

    # ---------------- routes ----------------
    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC, "index.html"))

    @app.post("/api/login")
    async def login(body: LoginBody, request: Request):
        ip = request.client.host if request.client else ""
        mode = auth.mode()
        if mode == "open":
            return {"ok": True}
        if mode == "code":
            if not auth.gate.code_ok(body.code or body.password):
                users.audit("login_failed", None, username="shared code", role="legacy", ip=ip)
                await asyncio.sleep(1.0)            # slows down guessing without blocking a worker thread
                raise HTTPException(401, "Wrong access code")
            users.audit("login", None, username="shared code", role="legacy", ip=ip)
            r = JSONResponse({"ok": True})
            r.set_cookie(COOKIE, auth.gate.make_cookie(), max_age=MAX_AGE, httponly=True, samesite="strict",
                         secure=request.url.scheme == "https")
            return r
        user, reason = users.authenticate(body.username, body.password)
        if user is None:
            users.audit("login_failed", None, username=body.username.strip().lower()[:40], ip=ip, detail=reason)
            await asyncio.sleep(1.0)
            raise HTTPException(401, "Wrong username or password, or the account is locked")
        users.audit("login", user, ip=ip)
        r = JSONResponse({"ok": True, "user": user.public()})
        r.set_cookie(USER_COOKIE, auth.make_cookie(user), max_age=MAX_AGE, httponly=True, samesite="strict",
                     secure=request.url.scheme == "https")
        return r

    @app.post("/api/logout")
    def logout(request: Request):
        if who(request) is not None and auth.mode() != "open":
            audit(request, "logout")
        r = JSONResponse({"ok": True})
        r.delete_cookie(COOKIE)
        r.delete_cookie(USER_COOKIE)
        return r

    @app.get("/api/me")
    def me(request: Request) -> dict:
        p = who(request)
        return {"mode": auth.mode(), "logged_in": p is not None,
                "user": p.user.public() if p and p.user else None, "role": p.role if p else None,
                "can": sorted(PERMISSIONS[p.role]) if p else []}

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "access_code": auth.mode() != "open", "auth_mode": auth.mode(),
                "transcriber": settings.transcriber, "note_writer": settings.note_writer,
                "erp_mode": settings.erp_mode, "speech_model_ready": lazy["transcriber"] is not None}

    @app.post("/api/sessions", status_code=201)
    def create_session(body: SessionCreate, request: Request) -> SessionView:
        p = need(request, "record")
        if not body.consent:
            raise HTTPException(400, "Recording needs the consent of the patient and the doctor")
        # a logged-in doctor always records as themselves
        doctor = p.name if p.role == "doctor" else body.doctor.strip()
        sid = store.create(body.patient, doctor, body.department, doctor_id=p.id)
        audit(request, "create_visit", sid, "consent confirmed")
        return store.get(sid)

    @app.get("/api/sessions")
    def list_sessions(request: Request, limit: int = 50, mrn: Optional[str] = None) -> list[SessionView]:
        """Recent consultations (a doctor sees their own); with ?mrn= that patient's earlier visits
        with any doctor, which a doctor needs for continuity of care (logged)."""
        p = who(request)
        limit = min(max(limit, 1), 500)
        if mrn and mrn.strip():
            need(request, "history")
            audit(request, "view_history", detail=f"mrn {mrn.strip()}")
            return store.list(limit, mrn=mrn.strip())
        if p.can("clinical_all"):
            audit(request, "list_visits")
            return store.list(limit)
        if p.can("clinical_own"):
            return store.list(limit, doctor_id=p.id)
        raise HTTPException(403, "Your role does not allow this")

    @app.get("/api/visits")
    def staff_visits(request: Request, limit: int = 100) -> list[StaffVisit]:
        """Reception / nursing view: no transcript, note, diagnosis or follow-up reason."""
        need(request, "visits_basic")
        audit(request, "list_visits_basic")
        out = []
        for s in store.list(min(max(limit, 1), 500)):
            due = None
            fu = s.note.follow_up if s.note else None
            if s.status == "sent" and fu and fu.needed and fu.in_days is not None and s.approved_at:
                tz = ZoneInfo(settings.timezone)
                due = (datetime.fromisoformat(s.approved_at).astimezone(tz).date()
                       + timedelta(days=fu.in_days)).isoformat()
            out.append(StaffVisit(id=s.id, status=s.status, created_at=s.created_at, patient_name=s.patient.name,
                                  mrn=s.patient.mrn, phone=s.patient.phone, doctor=s.doctor,
                                  department=s.department, follow_up_due=due))
        return out

    @app.get("/api/stats")
    def stats(request: Request) -> dict:
        """How the scribe is doing: turnaround times and how much doctors change the AI draft."""
        need(request, "stats")
        return summarise(store.rows())

    @app.get("/api/sessions/{sid}")
    def get_session(sid: str, request: Request) -> SessionView:
        return readable(request, sid, "view_visit")

    def can_take_audio(row) -> bool:
        """A new recording is accepted before the first one, or after a recording with no speech."""
        if row["status"] == "waiting_for_audio":
            return True
        return row["status"] == "failed" and not (row["transcript"] or "").strip() and not row["audio_path"]

    @app.post("/api/sessions/{sid}/audio", status_code=202)
    def upload_audio(sid: str, request: Request, background: BackgroundTasks,
                     audio: UploadFile = File(...)) -> SessionView:
        editable(request, sid, "upload_recording")
        limit = settings.max_audio_mb * 1024 * 1024
        if int(request.headers.get("content-length") or 0) > limit + 64 * 1024:
            raise HTTPException(413, f"Recording is larger than {settings.max_audio_mb} MB")
        row = store.raw(sid)
        if not can_take_audio(row):
            raise HTTPException(409, f"This consultation already has a recording (status: {row['status']})")
        ctype = (audio.content_type or "").split(";")[0].strip()
        suffix = AUDIO_TYPES.get(ctype) or os.path.splitext(audio.filename or "")[1].lower()
        if suffix not in set(AUDIO_TYPES.values()):
            raise HTTPException(415, f"Unsupported audio type {ctype or audio.filename!r}")
        # claim the visit first, so two uploads at the same time cannot both write the file
        before = row["status"]
        if not store.transition(sid, (before,), status="transcribing", transcript=None,
                                transcript_confidence=None, error=None):
            raise HTTPException(409, "Another recording is being uploaded for this consultation")
        path, size = store.audio_path_for(sid, suffix), 0
        try:
            with open(path, "wb") as f:
                while chunk := audio.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"Recording is larger than {settings.max_audio_mb} MB")
                    f.write(chunk)
            if size == 0:
                raise HTTPException(400, "The recording is empty")
        except BaseException:
            if os.path.exists(path):
                os.remove(path)
            store.update(sid, status=before)              # give the visit back, nothing was lost
            raise
        store.update(sid, audio_path=path, audio_at=now_iso())
        background.add_task(process, sid)
        return store.get(sid)

    @app.post("/api/sessions/{sid}/retry", status_code=202)
    def retry(sid: str, request: Request, background: BackgroundTasks) -> SessionView:
        editable(request, sid, "retry")
        row = store.raw(sid)
        if row["status"] != "failed":
            raise HTTPException(409, "Only a failed consultation can be retried")
        has_text = bool((row["transcript"] or "").strip())
        has_audio = bool(row["audio_path"] and os.path.exists(row["audio_path"]))
        if not has_text and not has_audio:
            raise HTTPException(409, "There is no recording to retry; please record again")
        nxt = "drafting" if has_text else "transcribing"
        fields = {} if has_text else {"transcript": None, "transcript_confidence": None}
        if not store.transition(sid, ("failed",), status=nxt, error=None, **fields):
            raise HTTPException(409, "This consultation is already being processed")
        background.add_task(process, sid)
        return store.get(sid)

    @app.put("/api/sessions/{sid}/note")
    def edit_note(sid: str, note: ConsultNote, request: Request) -> SessionView:
        editable(request, sid, "edit_note")
        if not store.transition(sid, tuple(EDITABLE), note=note):
            raise HTTPException(409, f"The note cannot be edited now (status: {store.get(sid).status})")
        return store.get(sid)

    @app.put("/api/sessions/{sid}/answers")
    def save_answers(sid: str, body: Answers, request: Request) -> SessionView:
        """Store the doctor's answers on the note. Unknown question ids are refused."""
        s = editable(request, sid, "answer_questions")
        if s.status not in EDITABLE or s.note is None:
            raise HTTPException(409, f"Answers can be given only while the note is in review (status: {s.status})")
        ids = {q.id for q in s.note.questions}
        if unknown := set(body.answers) - ids:
            raise HTTPException(400, f"Unknown question(s): {', '.join(sorted(unknown))}")
        note = s.note.model_copy(deep=True)
        for q in note.questions:
            if q.id in body.answers:
                q.answer = body.answers[q.id].strip()[:2000] or None
        if not store.transition(sid, tuple(EDITABLE), note=note):
            raise HTTPException(409, "The note changed status while saving; reload it")
        return store.get(sid)

    @app.post("/api/sessions/{sid}/revise")
    def revise(sid: str, request: Request) -> SessionView:
        """The AI updates the note with the doctor's answers. Runs while the doctor waits (it is
        short), and only replaces the note if the visit is still in review afterwards."""
        s = editable(request, sid, "revise_note")
        if s.status not in EDITABLE or s.note is None:
            raise HTTPException(409, f"Only a note in review can be updated (status: {s.status})")
        if not answered(s.note):
            raise HTTPException(400, "Answer at least one question first")
        transcript = store.raw(sid)["transcript"] or ""
        try:
            note = get("note_writer").revise(transcript, s.note, context_for(s))
        except NoteError as e:
            raise HTTPException(502, str(e)) from e
        except Exception as e:
            log.exception("revising %s failed", sid)
            raise HTTPException(502, f"Updating the note failed: {type(e).__name__}") from e
        if not store.transition(sid, tuple(EDITABLE), note=note):
            raise HTTPException(409, "The note was approved or changed meanwhile; nothing was overwritten")
        return store.get(sid)

    @app.post("/api/sessions/{sid}/dictate")
    def dictate(sid: str, request: Request, audio: UploadFile = File(...)) -> dict:
        """A short spoken answer -> text. The clip is deleted straight after."""
        s = editable(request, sid, "dictate_answer")
        if s.status not in EDITABLE:
            raise HTTPException(409, f"Dictation is for notes in review (status: {s.status})")
        limit = MAX_DICTATION_MB * 1024 * 1024
        ctype = (audio.content_type or "").split(";")[0].strip()
        suffix = AUDIO_TYPES.get(ctype) or os.path.splitext(audio.filename or "")[1].lower()
        if suffix not in set(AUDIO_TYPES.values()):
            raise HTTPException(415, f"Unsupported audio type {ctype or audio.filename!r}")
        path = os.path.join(store.audio_dir, f"{sid}-answer-{os.urandom(4).hex()}{suffix}")
        try:
            size = 0
            with open(path, "wb") as f:
                while chunk := audio.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"A spoken answer must be under {MAX_DICTATION_MB} MB")
                    f.write(chunk)
            if size == 0:
                raise HTTPException(400, "The recording is empty")
            text = get("transcriber").transcribe(path).text.strip()
        finally:
            if os.path.exists(path):
                os.remove(path)
        return {"text": text}

    def bundle_for(s: SessionView, approved_at: str) -> dict:
        return build_bundle(patient=s.patient, doctor=s.doctor, department=s.department, note=s.note,
                            encounter_start=s.created_at, approved_at=approved_at,
                            mrn_system=settings.hospital_system, session_id=s.id, tz=settings.timezone)

    @app.get("/api/sessions/{sid}/fhir")
    def preview_fhir(sid: str, request: Request) -> dict:
        s = readable(request, sid, "view_fhir")
        if s.note is None:
            raise HTTPException(409, "There is no note yet")
        return bundle_for(s, s.approved_at or now_iso())

    @app.post("/api/sessions/{sid}/approve")
    def approve(sid: str, request: Request) -> SessionView:
        s = editable(request, sid, "approve")
        if s.status not in EDITABLE or s.note is None:
            raise HTTPException(409, f"Only a reviewed note can be approved (status: {s.status})")
        approved_at = s.approved_at or now_iso()
        row = store.raw(sid)
        edit_stats = None
        if row["draft_note"]:
            edit_stats = compare(ConsultNote.model_validate_json(row["draft_note"]), s.note)
        # only one approval can move the visit to "sending"; a second click or tab gets 409
        if not store.transition(sid, tuple(EDITABLE), status="sending", approved_at=approved_at,
                                error=None, edit_stats=edit_stats):
            raise HTTPException(409, "This note is already being sent")
        s = store.get(sid)
        payload = {"session": s.id, "patient": s.patient.model_dump(), "doctor": s.doctor,
                   "department": s.department, "approved_at": approved_at,
                   "note": s.note.model_dump(exclude={"dialogue"})}
        try:
            ref = erp.send(bundle_for(s, approved_at), payload)
            store.transition(sid, ("sending",), status="sent", erp_reference=ref, sent_at=now_iso())
        except ErpError as e:
            store.transition(sid, ("sending",), status="send_failed", error=str(e))
        except Exception as e:                       # never leave a visit stuck in "sending"
            log.exception("sending %s failed", sid)
            store.transition(sid, ("sending",), status="send_failed", error=f"{type(e).__name__}: {e}")
        return store.get(sid)

    # ---------------- accounts and audit (admin) ----------------
    def account_admin(request: Request) -> Principal:
        """Admins manage accounts. Before any account exists, whoever can open the scribe may create
        the first one (an admin); from then on logins are required."""
        return need(request, "users")

    @app.get("/api/users")
    def list_users(request: Request) -> list[dict]:
        account_admin(request)
        return [u.public() for u in users.list()]

    @app.post("/api/users", status_code=201)
    def create_user(body: UserCreate, request: Request) -> dict:
        account_admin(request)
        if not users.count() and body.role != "admin":
            raise HTTPException(400, "The first account must be an admin")
        try:
            u = users.create(body.username, body.name, body.role, body.password)
        except UserError as e:
            raise HTTPException(400, str(e)) from e
        audit(request, "user_create", detail=f"{u.username} as {u.role}")
        return u.public()

    @app.patch("/api/users/{uid}")
    def update_user(uid: str, body: UserUpdate, request: Request) -> dict:
        account_admin(request)
        try:
            u = users.update(uid, name=body.name, role=body.role, active=body.active, password=body.password)
        except UserError as e:
            raise HTTPException(400, str(e)) from e
        changes = [k for k, v in body.model_dump().items() if v is not None]
        detail = f"{u.username}: " + ", ".join("password reset" if k == "password" else f"{k}={getattr(body, k)}"
                                              for k in changes)
        audit(request, "user_update", detail=detail)
        return u.public()

    @app.get("/api/audit")
    def audit_log(request: Request, limit: int = 200, session: Optional[str] = None,
                  user: Optional[str] = None) -> list[dict]:
        need(request, "audit")
        return users.audit_rows(min(max(limit, 1), 2000), session_id=session, user_id=user)

    @app.get("/api/audit/verify")
    def audit_verify(request: Request) -> dict:
        need(request, "audit")
        return users.verify()

    return app


app = create_app() if os.environ.get("SCRIBE_NO_APP") != "1" else None
