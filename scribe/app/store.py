"""
store.py - keeps consultation sessions in one SQLite file (data/scribe.db).

One row per consultation. Audio files live next to it in data/audio/ and are deleted after
transcription unless SCRIBE_KEEP_AUDIO is on.

Patient details, transcript, notes and the consent record are encrypted in the file (see crypto.py).
Callers never see that: raw() and rows() return decrypted values.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Optional

from .crypto import Cipher, is_encrypted, load_cipher
from .models import ConsultNote, Patient, SessionView

COLUMNS = ["id", "status", "patient", "doctor", "department", "created_at", "consent_at",
           "audio_path", "transcript", "transcript_confidence", "note", "approved_at",
           "erp_reference", "error",
           # added later; created by _migrate on older databases
           "draft_note", "edit_stats", "audio_at", "ready_at", "sent_at", "doctor_id",
           "mrn_index", "consent", "purged_at", "speakers"]
LATER_COLUMNS = {"draft_note": "TEXT", "edit_stats": "TEXT", "audio_at": "TEXT",
                 "ready_at": "TEXT", "sent_at": "TEXT",
                 "doctor_id": "TEXT",            # the doctor's account (None before accounts existed)
                 "mrn_index": "TEXT",            # keyed hash of the MR number, for history lookups
                 "consent": "TEXT",              # the consent record (JSON, encrypted)
                 "purged_at": "TEXT",            # when retention removed the patient data
                 "speakers": "TEXT"}             # how the transcript was split by voice (JSON)
ENCRYPTED = ("patient", "transcript", "note", "draft_note", "consent")
REMOVED_PATIENT = Patient(name="(removed after the retention period)", mrn="-")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, data_dir: str, cipher: Optional[Cipher] = None):
        self.data_dir = data_dir
        self.cipher = cipher or load_cipher(data_dir)
        self.audio_dir = os.path.join(data_dir, "audio")
        os.makedirs(self.audio_dir, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(os.path.join(data_dir, "scribe.db"), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, patient TEXT NOT NULL,
                doctor TEXT NOT NULL, department TEXT, created_at TEXT NOT NULL,
                consent_at TEXT NOT NULL, audio_path TEXT, transcript TEXT,
                transcript_confidence REAL, note TEXT, approved_at TEXT,
                erp_reference TEXT, error TEXT)""")
        have = {r["name"] for r in self._db.execute("PRAGMA table_info(sessions)")}
        for col, kind in LATER_COLUMNS.items():
            if col not in have:
                self._db.execute(f"ALTER TABLE sessions ADD COLUMN {col} {kind}")
        self._db.execute("CREATE INDEX IF NOT EXISTS sessions_mrn ON sessions (mrn_index)")
        self._db.commit()
        self._encrypt_old_rows()

    # ---------------- encryption ----------------
    def _enc(self, sid: str, fields: dict) -> dict:
        for k in ("note", "draft_note"):
            if isinstance(fields.get(k), ConsultNote):
                fields[k] = fields[k].model_dump_json()
        if isinstance(fields.get("patient"), Patient):
            fields["patient"] = fields["patient"].model_dump_json()
        for k in ("edit_stats", "consent", "speakers"):
            if isinstance(fields.get(k), dict):
                fields[k] = json.dumps(fields[k], ensure_ascii=False)
        return {k: self.cipher.encrypt(v, f"sessions.{k}.{sid}") if k in ENCRYPTED else v
                for k, v in fields.items()}

    def _dec(self, r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in ENCRYPTED:
            if k in d:
                d[k] = self.cipher.decrypt(d[k], f"sessions.{k}.{d['id']}")
        return d

    def _encrypt_old_rows(self) -> None:
        """Databases from before encryption: encrypt every row in place, once."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM sessions").fetchall()
            n = 0
            for r in rows:
                plain = {k: r[k] for k in ENCRYPTED if r[k] is not None and not is_encrypted(r[k])}
                if not plain and r["mrn_index"]:
                    continue
                fields = self._enc(r["id"], plain)
                if not r["mrn_index"]:
                    patient = Patient.model_validate_json(self.cipher.decrypt(r["patient"], f"sessions.patient.{r['id']}"))
                    fields["mrn_index"] = self.cipher.index(patient.mrn)
                cols = ", ".join(f"{k} = ?" for k in fields)
                self._db.execute(f"UPDATE sessions SET {cols} WHERE id = ?", (*fields.values(), r["id"]))
                n += 1
            self._db.commit()
        if n:
            import logging
            logging.getLogger("scribe").info("encrypted %d consultation(s) written before encryption", n)

    # ---------------- write ----------------
    def create(self, patient: Patient, doctor: str, department: Optional[str],
               doctor_id: Optional[str] = None, consent: Optional[dict] = None) -> str:
        sid = uuid.uuid4().hex[:12]
        f = self._enc(sid, {"patient": patient, "consent": consent})
        with self._lock:
            self._db.execute(
                "INSERT INTO sessions (id, status, patient, doctor, department, created_at, consent_at, doctor_id,"
                " mrn_index, consent) VALUES (?, 'waiting_for_audio', ?, ?, ?, ?, ?, ?, ?, ?)",
                (sid, f["patient"], doctor, department, now_iso(), now_iso(), doctor_id,
                 self.cipher.index(patient.mrn), f["consent"]))
            self._db.commit()
        return sid

    def update(self, sid: str, **fields) -> None:
        bad = set(fields) - set(COLUMNS)
        if bad:
            raise ValueError(f"unknown columns: {bad}")
        fields = self._enc(sid, fields)
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE sessions SET {cols} WHERE id = ?", (*fields.values(), sid))
            self._db.commit()

    def transition(self, sid: str, allowed_from: tuple[str, ...], **fields) -> bool:
        """Change a session only if its status is still one of allowed_from, in ONE statement.
        Returns False if another request got there first (double approve, upload race, ...)."""
        bad = set(fields) - set(COLUMNS)
        if bad:
            raise ValueError(f"unknown columns: {bad}")
        fields = self._enc(sid, fields)
        cols = ", ".join(f"{k} = ?" for k in fields)
        marks = ", ".join("?" for _ in allowed_from)
        with self._lock:
            n = self._db.execute(f"UPDATE sessions SET {cols} WHERE id = ? AND status IN ({marks})",
                                 (*fields.values(), sid, *allowed_from)).rowcount
            self._db.commit()
        return n == 1

    def recover_interrupted(self) -> int:
        """After a restart, work that was in progress is gone. Mark it so the doctor can retry.
        The recording is still on disk (it is deleted only after a transcript is saved)."""
        with self._lock:
            n = self._db.execute(
                "UPDATE sessions SET status = 'failed', error = 'Interrupted by a restart. Press Try again.'"
                " WHERE status IN ('transcribing', 'drafting')").rowcount
            n += self._db.execute(
                "UPDATE sessions SET status = 'send_failed',"
                " error = 'Interrupted while sending. Approve again to resend.' WHERE status = 'sending'").rowcount
            self._db.commit()
        return n

    def audio_path_for(self, sid: str, suffix: str) -> str:
        return os.path.join(self.audio_dir, f"{sid}{suffix}")

    # ---------------- read ----------------
    def raw(self, sid: str) -> Optional[dict]:
        with self._lock:
            r = self._db.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
        return None if r is None else self._dec(r)

    def get(self, sid: str) -> Optional[SessionView]:
        r = self.raw(sid)
        return None if r is None else _view(r)

    def list(self, limit: int = 50, mrn: Optional[str] = None,
             doctor_id: Optional[str] = None) -> list[SessionView]:
        sql, args, where = "SELECT * FROM sessions", [], []
        if mrn:
            where.append("mrn_index = ?"); args.append(self.cipher.index(mrn))
        if doctor_id:
            where.append("doctor_id = ?"); args.append(doctor_id)
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY created_at DESC, rowid DESC LIMIT ?",
                                    (*args, limit)).fetchall()
        return [_view(self._dec(r)) for r in rows]

    def rows(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM sessions").fetchall()
        return [self._dec(r) for r in rows]

    # ---------------- doctors' voiceprints ----------------
    def _voice_table(self) -> None:
        self._db.execute("CREATE TABLE IF NOT EXISTS voiceprints (owner TEXT PRIMARY KEY, print TEXT NOT NULL,"
                         " created_at TEXT NOT NULL)")

    def set_voiceprint(self, owner: str, vec: list[float]) -> None:
        enc = self.cipher.encrypt(json.dumps([round(x, 6) for x in vec]), f"voiceprints.{owner}")
        with self._lock:
            self._voice_table()
            self._db.execute("INSERT OR REPLACE INTO voiceprints (owner, print, created_at) VALUES (?, ?, ?)",
                             (owner, enc, now_iso()))
            self._db.commit()

    def voiceprint(self, owner: str) -> Optional[tuple[list[float], str]]:
        with self._lock:
            self._voice_table()
            r = self._db.execute("SELECT * FROM voiceprints WHERE owner = ?", (owner,)).fetchone()
        if r is None:
            return None
        return json.loads(self.cipher.decrypt(r["print"], f"voiceprints.{owner}")), r["created_at"]

    def delete_voiceprint(self, owner: str) -> bool:
        with self._lock:
            self._voice_table()
            n = self._db.execute("DELETE FROM voiceprints WHERE owner = ?", (owner,)).rowcount
            self._db.commit()
        return n == 1

    # ---------------- retention and withdrawal ----------------
    def wipe(self, sid: str, status: Optional[str] = None, *, purged: bool = False) -> None:
        """Remove what identifies the patient and what was said. Keeps dates, status and the edit
        statistics (no patient data in them), so quality figures still add up."""
        r = self.raw(sid)
        if r and r["audio_path"] and os.path.exists(r["audio_path"]):
            os.remove(r["audio_path"])
        fields = {"transcript": None, "note": None, "draft_note": None, "audio_path": None,
                  "error": None}
        if purged:
            fields |= {"patient": REMOVED_PATIENT, "mrn_index": None, "consent": None,
                       "purged_at": now_iso()}
        if status:
            fields["status"] = status
        self.update(sid, **fields)

    def due_for_purge(self, cutoff_iso: str) -> list[str]:
        """Visits whose data has done its job: sent to the hospital system, failed, withdrawn or never
        recorded, and older than the cutoff. Notes still waiting for the doctor are never removed."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id FROM sessions WHERE purged_at IS NULL AND ("
                " (status = 'sent' AND COALESCE(sent_at, approved_at, created_at) < ?)"
                " OR (status IN ('failed', 'waiting_for_audio', 'withdrawn') AND created_at < ?))",
                (cutoff_iso, cutoff_iso)).fetchall()
        return [r["id"] for r in rows]


def _view(r: dict) -> SessionView:
    return SessionView(
        id=r["id"], status=r["status"], patient=Patient.model_validate_json(r["patient"]),
        doctor=r["doctor"], department=r["department"], created_at=r["created_at"],
        transcript=r["transcript"], transcript_confidence=r["transcript_confidence"],
        note=ConsultNote.model_validate(json.loads(r["note"])) if r["note"] else None,
        approved_at=r["approved_at"], erp_reference=r["erp_reference"], error=r["error"],
        ready_at=r["ready_at"], sent_at=r["sent_at"], doctor_id=r["doctor_id"],
        consent=json.loads(r["consent"]) if r["consent"] else None, purged_at=r["purged_at"],
        speakers=json.loads(r["speakers"]) if r["speakers"] else None,
        edit_stats=json.loads(r["edit_stats"]) if r["edit_stats"] else None)
