"""
patients.py - the patient register kept by reception, and the checks staff take (heart rate from the
face, ECG photo).

Same protection as the visits: the patient's details and every result are encrypted (AES-256-GCM, tied to
their row), and the MR number is kept as a keyed hash so a doctor's visit and the registered patient are
matched without storing the number in clear. Photos and camera frames are never stored: only the result.
"""
from __future__ import annotations

import json
import secrets
from typing import Optional

from .models import Patient
from .store import Store, now_iso


class PatientError(ValueError):
    pass


class PatientStore:
    def __init__(self, store: Store):
        self.s = store
        with store._lock:
            store._db.execute("""CREATE TABLE IF NOT EXISTS patients (
                id TEXT PRIMARY KEY, mrn_index TEXT UNIQUE NOT NULL, details TEXT NOT NULL,
                created_by TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
            store._db.execute("""CREATE TABLE IF NOT EXISTS checks (
                id TEXT PRIMARY KEY, patient_id TEXT NOT NULL, kind TEXT NOT NULL, result TEXT NOT NULL,
                taken_by TEXT, taken_by_id TEXT, created_at TEXT NOT NULL)""")
            store._db.execute("CREATE INDEX IF NOT EXISTS checks_patient ON checks (patient_id, created_at)")
            store._db.commit()

    # ---------------- patients ----------------
    def _row(self, r) -> dict:
        d = json.loads(self.s.cipher.decrypt(r["details"], f"patients.details.{r['id']}"))
        return {"id": r["id"], **d, "created_by": r["created_by"], "created_at": r["created_at"],
                "updated_at": r["updated_at"]}

    def next_mrn(self) -> str:
        """A new MR number when the hospital has none for the patient yet: HS-<6 digits>, unused."""
        while True:
            mrn = f"HS-{secrets.randbelow(900000) + 100000}"
            if self.by_mrn(mrn) is None:
                return mrn

    def create(self, p: Patient, created_by: str) -> dict:
        if not p.mrn:
            p = p.model_copy(update={"mrn": self.next_mrn()})
        if self.by_mrn(p.mrn) is not None:
            raise PatientError(f"A patient with MR number {p.mrn} is already registered")
        pid, t = secrets.token_hex(8), now_iso()
        enc = self.s.cipher.encrypt(p.model_dump_json(), f"patients.details.{pid}")
        with self.s._lock:
            self.s._db.execute("INSERT INTO patients VALUES (?, ?, ?, ?, ?, ?)",
                               (pid, self.s.cipher.index(p.mrn), enc, created_by, t, t))
            self.s._db.commit()
        return self.get(pid)

    def update(self, pid: str, p: Patient) -> dict:
        old = self.get(pid)
        if old is None:
            raise PatientError("No such patient")
        if not p.mrn:
            p = p.model_copy(update={"mrn": old["mrn"]})
        other = self.by_mrn(p.mrn)
        if other is not None and other["id"] != pid:
            raise PatientError(f"MR number {p.mrn} belongs to another patient")
        enc = self.s.cipher.encrypt(p.model_dump_json(), f"patients.details.{pid}")
        with self.s._lock:
            self.s._db.execute("UPDATE patients SET mrn_index = ?, details = ?, updated_at = ? WHERE id = ?",
                               (self.s.cipher.index(p.mrn), enc, now_iso(), pid))
            self.s._db.commit()
        return self.get(pid)

    def get(self, pid: str) -> Optional[dict]:
        with self.s._lock:
            r = self.s._db.execute("SELECT * FROM patients WHERE id = ?", (pid,)).fetchone()
        return self._row(r) if r else None

    def by_mrn(self, mrn: str) -> Optional[dict]:
        if not mrn:
            return None
        with self.s._lock:
            r = self.s._db.execute("SELECT * FROM patients WHERE mrn_index = ?",
                                   (self.s.cipher.index(mrn),)).fetchone()
        return self._row(r) if r else None

    def list(self, q: str = "", limit: int = 200) -> list[dict]:
        """Newest first. The search runs after decryption (names are encrypted), fine for a clinic's register."""
        with self.s._lock:
            rows = self.s._db.execute("SELECT * FROM patients ORDER BY created_at DESC, rowid DESC").fetchall()
        out, q = [], q.strip().lower()
        for r in rows:
            p = self._row(r)
            if not q or q in p["name"].lower() or q in (p.get("mrn") or "").lower() or q in (p.get("phone") or ""):
                out.append(p)
                if len(out) >= limit:
                    break
        return out

    # ---------------- checks ----------------
    def add_check(self, pid: str, kind: str, result: dict, taken_by: str, taken_by_id: Optional[str]) -> dict:
        cid, t = secrets.token_hex(8), now_iso()
        enc = self.s.cipher.encrypt(json.dumps(result), f"checks.result.{cid}")
        with self.s._lock:
            self.s._db.execute("INSERT INTO checks VALUES (?, ?, ?, ?, ?, ?, ?)",
                               (cid, pid, kind, enc, taken_by, taken_by_id, t))
            self.s._db.commit()
        return {"id": cid, "patient_id": pid, "kind": kind, "result": result, "taken_by": taken_by, "created_at": t}

    def checks(self, pid: str, limit: int = 50) -> list[dict]:
        with self.s._lock:
            rows = self.s._db.execute("SELECT * FROM checks WHERE patient_id = ? ORDER BY created_at DESC, rowid DESC"
                                      " LIMIT ?", (pid, limit)).fetchall()
        return [{"id": r["id"], "patient_id": pid, "kind": r["kind"], "taken_by": r["taken_by"],
                 "created_at": r["created_at"],
                 "result": json.loads(self.s.cipher.decrypt(r["result"], f"checks.result.{r['id']}"))} for r in rows]
