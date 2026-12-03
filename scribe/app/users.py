"""
users.py - staff accounts (admin / doctor / staff) and the audit log.

Accounts
  * Passwords are stored only as scrypt hashes with a random salt.
  * 5 wrong passwords lock the account for 15 minutes.
  * Changing a password or deactivating a user ends all of that user's open logins.

Audit log
  * One row per action on patient data or accounts: who, role, what, which visit, when, from where.
  * There is no API to change or delete rows.
  * Each row stores the hash of the row before it, so editing or deleting a row in the database file
    breaks the chain, and verify() reports where.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

ROLES = ("admin", "doctor", "staff")
MAX_FAILED = 5
LOCK_MINUTES = 15
MIN_PASSWORD = 10
_SCRYPT = dict(n=2 ** 14, r=8, p=1)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(t: datetime) -> str:
    return t.isoformat(timespec="seconds")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **_SCRYPT)
    return f"scrypt${_SCRYPT['n']}${_SCRYPT['r']}${_SCRYPT['p']}${salt.hex()}${h.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, want = stored.split("$")
        if algo != "scrypt":
            return False
        got = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), dklen=32, n=int(n), r=int(r), p=int(p))
        return hmac.compare_digest(got.hex(), want)
    except (ValueError, TypeError):
        return False


class UserError(ValueError):
    """A request about accounts that cannot be done (shown to the admin as is)."""


@dataclass(frozen=True)
class User:
    id: str
    username: str
    name: str
    role: str
    active: bool
    created_at: str
    pw_changed_at: str
    locked_until: Optional[str] = None

    def public(self) -> dict:
        return {"id": self.id, "username": self.username, "name": self.name, "role": self.role,
                "active": self.active, "created_at": self.created_at, "locked_until": self.locked_until}


def _user(r: sqlite3.Row) -> User:
    return User(id=r["id"], username=r["username"], name=r["name"], role=r["role"], active=bool(r["active"]),
                created_at=r["created_at"], pw_changed_at=r["pw_changed_at"], locked_until=r["locked_until"])


class UserStore:
    def __init__(self, db: sqlite3.Connection, lock: threading.Lock):
        self._db, self._lock = db, lock
        with self._lock:
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE, name TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'doctor', 'staff')),
                    pw_hash TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL,
                    pw_changed_at TEXT NOT NULL, failed INTEGER NOT NULL DEFAULT 0, locked_until TEXT);
                CREATE TABLE IF NOT EXISTS audit (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, user_id TEXT, username TEXT,
                    role TEXT, action TEXT NOT NULL, session_id TEXT, detail TEXT, ip TEXT,
                    prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS audit_session ON audit (session_id);
                CREATE INDEX IF NOT EXISTS audit_user ON audit (user_id);""")
            self._db.commit()

    # ---------------- accounts ----------------
    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def get(self, uid: str) -> Optional[User]:
        with self._lock:
            r = self._db.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
        return _user(r) if r else None

    def list(self) -> list[User]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM users ORDER BY role, name").fetchall()
        return [_user(r) for r in rows]

    def create(self, username: str, name: str, role: str, password: str) -> User:
        username, name = username.strip().lower(), " ".join(name.split())
        if not username or not all(c.isalnum() or c in "._-" for c in username) or len(username) > 40:
            raise UserError("Username: letters, numbers, dot, dash or underscore, up to 40 characters")
        if not name:
            raise UserError("Name is required")
        if role not in ROLES:
            raise UserError(f"Role must be one of {', '.join(ROLES)}")
        _check_policy(password, username)
        now = _now().isoformat()          # microseconds: login cookies are compared against it
        uid = uuid.uuid4().hex[:12]
        try:
            with self._lock:
                self._db.execute("INSERT INTO users (id, username, name, role, pw_hash, created_at, pw_changed_at)"
                                 " VALUES (?, ?, ?, ?, ?, ?, ?)", (uid, username, name, role, hash_password(password),
                                                                   now, now))
                self._db.commit()
        except sqlite3.IntegrityError as e:
            raise UserError(f"Username {username!r} is already taken") from e
        return self.get(uid)

    def update(self, uid: str, *, name: Optional[str] = None, role: Optional[str] = None,
               active: Optional[bool] = None, password: Optional[str] = None) -> User:
        u = self.get(uid)
        if u is None:
            raise UserError("No such user")
        fields: dict = {}
        if name is not None:
            if not " ".join(name.split()):
                raise UserError("Name is required")
            fields["name"] = " ".join(name.split())
        if role is not None:
            if role not in ROLES:
                raise UserError(f"Role must be one of {', '.join(ROLES)}")
            fields["role"] = role
        if active is not None:
            fields["active"] = int(active)
        if password is not None:
            _check_policy(password, u.username)
            fields |= {"pw_hash": hash_password(password), "failed": 0, "locked_until": None}
        if password is not None or active is False or (role is not None and role != u.role):
            fields["pw_changed_at"] = _now().isoformat()   # ends the user's open logins
        if not fields:
            return u
        with self._lock:
            # never leave the hospital without an active admin
            if u.role == "admin" and u.active and (fields.get("role", "admin") != "admin" or fields.get("active") == 0):
                others = self._db.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1 AND id != ?",
                                          (uid,)).fetchone()[0]
                if others == 0:
                    raise UserError("This is the last active admin; create another admin first")
            cols = ", ".join(f"{k} = ?" for k in fields)
            self._db.execute(f"UPDATE users SET {cols} WHERE id = ?", (*fields.values(), uid))
            self._db.commit()
        return self.get(uid)

    def authenticate(self, username: str, password: str) -> tuple[Optional[User], str]:
        """Returns (user, "") or (None, reason). The reason is for the audit log only; the person
        logging in always sees the same message, so usernames cannot be probed."""
        with self._lock:
            r = self._db.execute("SELECT * FROM users WHERE username = ?", (username.strip().lower(),)).fetchone()
        if r is None:
            check_password(password, hash_password("timing-equaliser"))   # same work as a real check
            return None, "unknown user"
        u = _user(r)
        now = _now()
        if r["locked_until"] and datetime.fromisoformat(r["locked_until"]) > now:
            return None, "locked"
        if not check_password(password, r["pw_hash"]):
            failed = r["failed"] + 1
            locked = _iso(now + timedelta(minutes=LOCK_MINUTES)) if failed >= MAX_FAILED else None
            with self._lock:
                self._db.execute("UPDATE users SET failed = ?, locked_until = ? WHERE id = ?",
                                 (0 if locked else failed, locked, u.id))
                self._db.commit()
            return None, "locked after too many wrong passwords" if locked else "wrong password"
        if not u.active:
            return None, "inactive"
        with self._lock:
            self._db.execute("UPDATE users SET failed = 0, locked_until = NULL WHERE id = ?", (u.id,))
            self._db.commit()
        return u, ""

    # ---------------- audit ----------------
    def audit(self, action: str, user: Optional[User] = None, *, session_id: Optional[str] = None,
              detail: str = "", ip: str = "", username: Optional[str] = None, role: Optional[str] = None) -> None:
        row = {"ts": _iso(_now()), "user_id": user.id if user else None,
               "username": user.username if user else username, "role": user.role if user else role,
               "action": action, "session_id": session_id, "detail": detail[:500], "ip": ip}
        with self._lock:
            last = self._db.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
            prev = last["hash"] if last else "genesis"
            h = _chain(prev, row)
            self._db.execute("INSERT INTO audit (ts, user_id, username, role, action, session_id, detail, ip,"
                             " prev_hash, hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             (*row.values(), prev, h))
            self._db.commit()

    def audit_rows(self, limit: int = 200, session_id: Optional[str] = None,
                   user_id: Optional[str] = None) -> list[dict]:
        sql, args = "SELECT * FROM audit", []
        where = []
        if session_id:
            where.append("session_id = ?"); args.append(session_id)
        if user_id:
            where.append("user_id = ?"); args.append(user_id)
        if where:
            sql += " WHERE " + " AND ".join(where)
        with self._lock:
            rows = self._db.execute(sql + " ORDER BY seq DESC LIMIT ?", (*args, limit)).fetchall()
        return [{k: r[k] for k in ("seq", "ts", "username", "role", "action", "session_id", "detail", "ip")}
                for r in rows]

    def verify(self) -> dict:
        """Walk the chain from the start. Any edited, inserted or deleted row breaks it."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM audit ORDER BY seq").fetchall()
        prev = "genesis"
        for r in rows:
            row = {k: r[k] for k in ("ts", "user_id", "username", "role", "action", "session_id", "detail", "ip")}
            if r["prev_hash"] != prev or r["hash"] != _chain(prev, row):
                return {"ok": False, "rows": len(rows), "broken_at": r["seq"]}
            prev = r["hash"]
        return {"ok": True, "rows": len(rows), "broken_at": None}


def _chain(prev: str, row: dict) -> str:
    return hashlib.sha256((prev + json.dumps(row, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()


def _check_policy(password: str, username: str) -> None:
    if len(password) < MIN_PASSWORD:
        raise UserError(f"Password must be at least {MIN_PASSWORD} characters")
    if username and username.lower() in password.lower():
        raise UserError("Password must not contain the username")
