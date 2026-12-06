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
import inspect
import logging
import os
import threading
from datetime import datetime, timedelta
from typing import Optional
from zoneinfo import ZoneInfo

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from .auth import COOKIE, MAX_AGE, PERMISSIONS, USER_COOKIE, Auth, Principal
from . import consent as consent_text
from . import dialogue, medicines, patient_routes, tidy
from .calls import (CallProvider, Calls, CallStore, LiveBridge, basic_view, full_view, twilio_signature_ok)
from .config import Settings, get_settings
from .crypto import load_cipher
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
               note_writer: Optional[NoteWriter] = None, erp: Optional[ErpClient] = None,
               call_provider: Optional[CallProvider] = None) -> FastAPI:
    settings = settings or get_settings()
    os.makedirs(settings.data_dir, exist_ok=True)
    store = Store(settings.data_dir, load_cipher(settings.data_dir, settings.data_key))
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

    # other modules (follow-up calls) react to these events
    hooks = {"withdrawn": lambda sid: None, "purged": lambda sid: None, "sent": lambda sid: None}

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

    def voice_owner(doctor_id: Optional[str], doctor: str) -> str:
        """Whose voiceprint: the doctor's account, or (before accounts) the doctor's name."""
        return f"user:{doctor_id}" if doctor_id else "name:" + " ".join(doctor.lower().split())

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
                vp = store.voiceprint(voice_owner(row["doctor_id"], row["doctor"]))
                # older transcribers take only the path: pass a voiceprint only when there is one
                t = (get("transcriber").transcribe(row["audio_path"], doctor_print=vp[0]) if vp
                     else get("transcriber").transcribe(row["audio_path"]))
                transcript, conf = t.text, t.confidence
                if not store.transition(sid, ("transcribing",), transcript=transcript,
                                        transcript_confidence=conf, speakers=getattr(t, "speakers", None)):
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
            # show every transcript line; the AI's own dialogue can drop turns
            note.dialogue = dialogue.rebuild(transcript, note.dialogue) or note.dialogue
            tidy.tidy(note)                                      # model slips: placeholders, Urdu in English fields
            medicines.refresh(note, settings.medicines_file)     # flag drug names not on the list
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
                "can": sorted(PERMISSIONS[p.role]) if p else [],
                "calls": settings.call_provider != "off"}       # follow-up calls switched on for this scribe

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "access_code": auth.mode() != "open", "auth_mode": auth.mode(),
                "transcriber": settings.transcriber, "note_writer": settings.note_writer,
                "erp_mode": settings.erp_mode, "speech_model_ready": lazy["transcriber"] is not None}

    @app.post("/api/sessions", status_code=201)
    def create_session(body: SessionCreate, request: Request) -> SessionView:
        p = need(request, "record")
        if msg := consent_text.problems(body.consent):
            raise HTTPException(400, msg)
        # a logged-in doctor always records as themselves
        doctor = p.name if p.role == "doctor" else body.doctor.strip()
        rec = consent_text.record(settings, body.consent, p.id, p.name if p.user else doctor)
        sid = store.create(body.patient, doctor, body.department, doctor_id=p.id, consent=rec)
        audit(request, "create_visit", sid, f"consent {rec['version']} ({rec['language']}) by {rec['given_by']}"
                                            f"{', follow-up calls' if rec['follow_up_calls'] else ''}")
        return store.get(sid)

    @app.get("/api/consent-text")
    def get_consent_text(request: Request) -> dict:
        """What the doctor reads to the patient before recording, for this hospital's set-up."""
        need(request, "record")
        return consent_text.texts(settings)

    @app.post("/api/sessions/{sid}/withdraw")
    def withdraw(sid: str, request: Request) -> SessionView:
        """The patient takes back their consent: the recording, transcript and note are deleted here
        and any follow-up calls cancelled. A note already sent stays in the hospital record, where the
        hospital's own process applies; the answer says so."""
        p = who(request)
        s = must_get(sid)
        if not (may_edit(p, s) or p.can("compliance")):
            audit(request, "denied", sid, "withdraw_consent")
            raise HTTPException(403, "Only the visit's doctor or an admin can record a withdrawal")
        if s.status in ("transcribing", "drafting", "sending"):
            raise HTTPException(409, "Wait until the current step finishes, then withdraw")
        if s.status == "withdrawn":
            return s
        was_sent = s.status == "sent"
        c = dict(s.consent or {})
        c["withdrawn_at"] = now_iso()
        store.wipe(sid, status="withdrawn")
        store.update(sid, consent=c, error=("The note had already been sent to the hospital record "
                                            f"({s.erp_reference}); ask medical records to restrict it." if was_sent
                                            else None))
        hooks["withdrawn"](sid)
        audit(request, "withdraw_consent", sid, "after sending" if was_sent else "")
        return store.get(sid)

    # ---------------- retention ----------------
    retention = {"last_run": None, "last_purged": 0}

    def run_retention() -> int:
        if settings.retention_days <= 0:
            return 0
        cutoff = (datetime.now(ZoneInfo("UTC")) - timedelta(days=settings.retention_days)).isoformat(timespec="seconds")
        ids = store.due_for_purge(cutoff)
        for sid in ids:
            store.wipe(sid, purged=True)
            hooks["purged"](sid)
        calls_purged = call_store.purge_before(cutoff)
        retention.update(last_run=now_iso(), last_purged=len(ids), calls_purged=calls_purged)
        if ids:
            users.audit("retention_purge", None, username="system", role="system",
                        detail=f"{len(ids)} visit(s) older than {settings.retention_days} days")
        return len(ids)

    def retention_loop():
        import time
        while True:
            try:
                run_retention()
            except Exception:
                log.exception("retention run failed")
            time.sleep(6 * 3600)


    @app.get("/api/compliance")
    def compliance(request: Request) -> dict:
        need(request, "compliance")
        rows = store.rows()
        waiting = [r for r in rows if r["status"] in ("review", "send_failed") and not r["purged_at"]]
        return {
            "encryption": {"on": True, "algorithm": "AES-256-GCM", "key_source": store.cipher.source,
                           "warning": None if store.cipher.source == "environment" else
                           "The data key is a file next to the database. Set SCRIBE_DATA_KEY on a hospital server."},
            "retention": {"days": settings.retention_days, **retention,
                          "purged_total": sum(1 for r in rows if r["purged_at"]),
                          "notes_waiting_for_doctor": len(waiting)},
            "consent": {"version": consent_text.VERSION,
                        "withdrawn": sum(1 for r in rows if r["status"] == "withdrawn"),
                        "visits_without_record": sum(1 for r in rows if not r["consent"] and not r["purged_at"])},
            "note_ai": consent_text.ai_location(settings), "keep_audio": settings.keep_audio,
            "auth_mode": auth.mode(), "audit": users.verify(),
        }

    @app.post("/api/compliance/purge")
    def purge_now(request: Request) -> dict:
        need(request, "compliance")
        n = run_retention()
        audit(request, "retention_run", detail=f"{n} purged")
        return {"purged": n}

    # ---------------- follow-up calls ----------------
    def call_event(action: str, call: dict) -> None:
        users.audit(action, None, username="system", role="system", session_id=call["session_id"],
                    detail=f"{call['kind']} call {call['id']}: {call['status']}"
                           + (", needs attention" if call["needs_attention"] else ""))

    call_store = CallStore(store._db, store._lock, store.cipher)
    calls = Calls(settings, call_store, call_provider, on_event=call_event)
    live_calls: set = set()                  # calls whose audio is being bridged right now
    app.state.calls, app.state.call_store = calls, call_store

    def schedule_calls(sid: str) -> None:
        s = store.get(sid)
        if s and s.approved_at:
            calls.schedule(s, s.approved_at)

    hooks["sent"] = schedule_calls
    hooks["withdrawn"] = lambda sid: call_store.cancel_for_session(sid, "consent withdrawn")

    def call_loop():
        import time
        while True:
            try:
                calls.tick()
            except Exception:
                log.exception("call scheduler failed")
            time.sleep(60)

    if settings.background_jobs and settings.call_provider != "off":
        threading.Thread(target=call_loop, daemon=True, name="calls").start()

    def call_visible(p: Principal, c: dict) -> Optional[dict]:
        if p.can("calls_all") or (p.can("calls_own") and c["doctor_id"] == p.id):
            return full_view(c)
        if p.can("calls_basic"):
            return basic_view(c)
        return None

    def must_call(request: Request, cid: str) -> tuple[Principal, dict]:
        p = who(request)
        c = call_store.get(cid)
        if c is None or call_visible(p, c) is None:
            raise HTTPException(404, "No such call")
        return p, c

    @app.get("/api/calls")
    def list_calls(request: Request, attention: bool = False, limit: int = 200) -> list[dict]:
        p = who(request)
        limit = min(max(limit, 1), 1000)
        if p.can("calls_all") or p.can("calls_basic"):
            rows = call_store.list(attention=attention, limit=limit)
        elif p.can("calls_own"):
            rows = call_store.list(doctor_id=p.id, attention=attention, limit=limit)
        else:
            raise HTTPException(403, "Your role does not allow this")
        audit(request, "list_calls")
        return [call_visible(p, c) for c in rows]

    @app.get("/api/sessions/{sid}/calls")
    def visit_calls(sid: str, request: Request) -> list[dict]:
        readable(request, sid, "view_calls")
        return [full_view(c) for c in call_store.list(session_id=sid)]

    @app.post("/api/calls/{cid}/call-now")
    def call_now(cid: str, request: Request) -> dict:
        p, c = must_call(request, cid)
        if not (p.can("calls_all") or p.can("calls_basic") or p.can("calls_own")):
            raise HTTPException(403, "Your role does not allow this")
        if calls.provider is None:
            raise HTTPException(409, "Follow-up calls are switched off (SCRIBE_CALLS)")
        if not calls.call_now(cid):
            raise HTTPException(409, f"This call cannot be placed now (status: {c['status']})")
        audit(request, "call_now", c["session_id"], cid)
        calls.tick()
        return call_visible(p, call_store.get(cid))

    @app.post("/api/calls/{cid}/cancel")
    def cancel_call(cid: str, request: Request) -> dict:
        p, c = must_call(request, cid)
        if not call_store.update(cid, ("scheduled",), status="cancelled", error=f"cancelled by {p.name}"):
            raise HTTPException(409, f"Only a scheduled call can be cancelled (status: {c['status']})")
        audit(request, "call_cancel", c["session_id"], cid)
        return call_visible(p, call_store.get(cid))

    @app.post("/api/calls/{cid}/resolve")
    def resolve_call(cid: str, request: Request) -> dict:
        """Someone at the hospital has acted on a call that needed attention."""
        p, c = must_call(request, cid)
        if not c["needs_attention"]:
            raise HTTPException(409, "This call does not need attention")
        call_store.update(cid, resolved_at=now_iso(), resolved_by=p.name)
        audit(request, "call_resolved", c["session_id"], cid)
        return call_visible(p, call_store.get(cid))

    @app.post("/calls/twilio/status/{cid}")
    async def twilio_status(cid: str, request: Request):
        form = {k: str(v) for k, v in (await request.form()).items()}
        url = settings.public_url.rstrip("/") + request.url.path
        if not twilio_signature_ok(settings.twilio_token, url, form, request.headers.get("x-twilio-signature", "")):
            raise HTTPException(403, "Bad signature")
        status = form.get("CallStatus", "")
        if status in ("no-answer", "busy", "failed", "canceled"):
            calls.finish(cid, None, [], status="no_answer" if status in ("no-answer", "busy") else "failed")
        elif status == "completed" and cid not in live_calls:
            c = call_store.get(cid)
            if c and c["status"] == "calling":          # answered, but the audio never connected
                calls.finish(cid, None, [])
        return JSONResponse({"ok": True})

    @app.websocket("/calls/stream")
    async def call_stream(ws: WebSocket):
        """Twilio media stream for one call, bridged to the OpenAI Live voice API."""
        import json as _json

        import websockets
        await ws.accept()
        start = None
        try:
            while start is None:
                m = _json.loads(await ws.receive_text())
                if m.get("event") == "start":
                    start = m
        except WebSocketDisconnect:
            return
        params = (start.get("start") or {}).get("customParameters") or {}
        cid = params.get("callId", "")
        c = call_store.get(cid) if calls.stream_token_ok(cid, params.get("token", "")) else None
        if c is None or c["status"] != "calling":
            await ws.close(code=1008)
            return
        live_calls.add(cid)
        bridge = None
        try:
            async with websockets.connect(settings.openai_live_url, additional_headers={
                    "Authorization": f"Bearer {settings.openai_api_key}"}) as ai:
                async def to_twilio(msg: dict) -> None:
                    await ws.send_text(_json.dumps(msg))
                bridge = LiveBridge(settings, c, to_twilio, ai)
                await bridge.on_twilio(start)
                await bridge.start()

                async def from_ai():
                    async for raw in ai:
                        await bridge.on_openai(_json.loads(raw))
                    bridge.ended.set()

                async def from_twilio():
                    try:
                        while True:
                            await bridge.on_twilio(_json.loads(await ws.receive_text()))
                    except WebSocketDisconnect:
                        bridge.ended.set()

                tasks = [asyncio.create_task(x) for x in (from_ai(), from_twilio(), bridge.watchdog())]
                await bridge.ended.wait()
                for t in tasks:
                    t.cancel()
        except Exception:
            log.exception("call %s bridge failed", cid)
        finally:
            live_calls.discard(cid)
            ref = (call_store.get(cid) or {}).get("provider_ref")
            if ref and hasattr(calls.provider, "hangup") and bridge and bridge.end_reason != "caller_hung_up":
                await asyncio.to_thread(calls.provider.hangup, ref)
            calls.finish(cid, bridge.outcome if bridge else None, bridge.transcript if bridge else [])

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

    patients = patient_routes.register(app, store=store, auth=auth, need=need, audit=audit, users=users,
                                       ecg_models=settings.ecg_models)
    app.state.patients = patients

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
        medicines.refresh(note, settings.medicines_file)         # re-check names the doctor typed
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
            note = tidy.tidy(get("note_writer").revise(transcript, s.note, context_for(s)))
            medicines.refresh(note, settings.medicines_file)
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
            tr = get("transcriber")
            # one speaker: no need to split by voice
            one = "diarize" in inspect.signature(tr.transcribe).parameters
            text = (tr.transcribe(path, diarize=False) if one else tr.transcribe(path)).text.strip()
        finally:
            if os.path.exists(path):
                os.remove(path)
        return {"text": text}

    def save_clip(audio: UploadFile, name: str, max_mb: int) -> str:
        ctype = (audio.content_type or "").split(";")[0].strip()
        suffix = AUDIO_TYPES.get(ctype) or os.path.splitext(audio.filename or "")[1].lower()
        if suffix not in set(AUDIO_TYPES.values()):
            raise HTTPException(415, f"Unsupported audio type {ctype or audio.filename!r}")
        path = os.path.join(store.audio_dir, f"{name}-{os.urandom(4).hex()}{suffix}")
        size = 0
        try:
            with open(path, "wb") as f:
                while chunk := audio.file.read(1024 * 1024):
                    size += len(chunk)
                    if size > max_mb * 1024 * 1024:
                        raise HTTPException(413, f"The recording must be under {max_mb} MB")
                    f.write(chunk)
            if size == 0:
                raise HTTPException(400, "The recording is empty")
        except BaseException:
            if os.path.exists(path):
                os.remove(path)
            raise
        return path

    def my_voice(request: Request) -> tuple[Principal, str]:
        p = need(request, "record")
        name = request.query_params.get("doctor", "")
        if p.user is None and not name.strip():
            raise HTTPException(400, "Give the doctor's name (?doctor=)")
        return p, voice_owner(p.id if p.user else None, name)

    @app.get("/api/voiceprint")
    def voiceprint_status(request: Request) -> dict:
        _, owner = my_voice(request)
        vp = store.voiceprint(owner)
        return {"enrolled": vp is not None, "created_at": vp[1] if vp else None, "speaker_separation": settings.diarize}

    @app.post("/api/voiceprint")
    def enrol_voice(request: Request, audio: UploadFile = File(...)) -> dict:
        """The doctor reads a few sentences (15 to 30 seconds); their voiceprint lets the scribe label
        their lines 'Doctor' in every later recording. Only the voiceprint (numbers, encrypted) is kept."""
        _, owner = my_voice(request)
        if settings.diarize != "on":
            raise HTTPException(409, "Speaker separation is switched off on this scribe (SCRIBE_DIARIZE=on)")
        path = save_clip(audio, "voice", MAX_DICTATION_MB)
        try:
            vec = get("transcriber").voiceprint(path)
        except Exception as e:
            log.exception("voiceprint failed")
            raise HTTPException(422, f"Could not read a voice from this recording: {type(e).__name__}") from e
        finally:
            os.remove(path)
        store.set_voiceprint(owner, vec)
        audit(request, "voiceprint_enrol")
        return voiceprint_status(request)

    @app.delete("/api/voiceprint")
    def forget_voice(request: Request) -> dict:
        _, owner = my_voice(request)
        store.delete_voiceprint(owner)
        audit(request, "voiceprint_delete")
        return voiceprint_status(request)

    def bundle_for(s: SessionView, approved_at: str) -> dict:
        return build_bundle(patient=s.patient, doctor=s.doctor, department=s.department, note=s.note,
                            encounter_start=s.created_at, approved_at=approved_at,
                            mrn_system=settings.hospital_system, session_id=s.id, tz=settings.timezone,
                            consent=s.consent)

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
            if store.transition(sid, ("sending",), status="sent", erp_reference=ref, sent_at=now_iso()):
                hooks["sent"](sid)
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

    if settings.background_jobs:
        threading.Thread(target=retention_loop, daemon=True, name="retention").start()
    return app


app = create_app() if os.environ.get("SCRIBE_NO_APP") != "1" else None
