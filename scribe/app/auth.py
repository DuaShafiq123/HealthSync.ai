"""
auth.py - a simple access code in front of the scribe.

Set SCRIBE_ACCESS_CODE (in .env). Doctors type it once per browser; the browser then keeps a
signed cookie for 12 hours. Scripts can send the code as "Authorization: Bearer <code>".
Without SCRIBE_ACCESS_CODE the scribe is open (fine on a laptop, NOT on a hospital network).
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time
from typing import Optional

from fastapi import Request
from fastapi.responses import JSONResponse

COOKIE = "scribe_session"
MAX_AGE = 12 * 3600
OPEN_PATHS = {"/", "/healthz", "/api/login", "/api/logout", "/favicon.ico"}


class AccessGate:
    def __init__(self, code: Optional[str], machine_tokens: tuple[str, ...] = ()):
        self.code = (code or "").strip()
        # extra bearer tokens for other systems (e.g. the scribe posting to the ERP)
        self.machine_tokens = tuple(t.strip() for t in machine_tokens if t and t.strip())
        # a fresh key per start-up: restarting the scribe logs everyone out
        self.key = secrets.token_bytes(32)

    @property
    def enabled(self) -> bool:
        return bool(self.code or self.machine_tokens)

    def code_ok(self, given: str) -> bool:
        return bool(self.code) and hmac.compare_digest(given.strip().encode(), self.code.encode())

    def token_ok(self, given: str) -> bool:
        return self.code_ok(given) or any(hmac.compare_digest(given.strip().encode(), t.encode())
                                          for t in self.machine_tokens)

    def make_cookie(self) -> str:
        expires = str(int(time.time()) + MAX_AGE)
        sig = hmac.new(self.key, expires.encode(), hashlib.sha256).hexdigest()
        return f"{expires}.{sig}"

    def cookie_ok(self, value: Optional[str]) -> bool:
        if not value or "." not in value:
            return False
        expires, sig = value.split(".", 1)
        good = hmac.new(self.key, expires.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, good) and expires.isdigit() and int(expires) > time.time()

    def allowed(self, request: Request) -> bool:
        if not self.enabled or request.url.path in OPEN_PATHS:
            return True
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer ") and self.token_ok(auth[7:]):
            return True
        return self.cookie_ok(request.cookies.get(COOKIE))

    async def middleware(self, request: Request, call_next):
        if not self.allowed(request):
            return JSONResponse({"detail": "Enter the access code"}, status_code=401)
        return await call_next(request)


# ======================= staff accounts (admin / doctor / staff) =======================
# Once the first account exists, the scribe asks for a username and password and every request
# carries the user's role. Before that, it works as before: open on a laptop, or the shared code.
import os  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from datetime import datetime  # noqa: E402

from .users import User, UserStore  # noqa: E402

USER_COOKIE = "scribe_user"
OPEN_API = OPEN_PATHS | {"/api/me"}

# what each role may do (checked in main.py)
PERMISSIONS = {
    # patients: the register (see, add, change); checks: heart rate from the face and ECG photos;
    # visit_summary: what the doctor approved (complaint, diagnoses, medicines, tests, advice, follow-up), no transcript
    "doctor": {"record", "clinical_own", "history", "stats", "calls_own", "patients", "checks"},
    "staff": {"visits_basic", "calls_basic", "patients", "checks", "visit_summary"},
    "admin": {"clinical_all", "history", "stats", "visits_basic", "users", "audit", "compliance", "calls_all",
              "patients", "visit_summary"},
    # no accounts yet (laptop demo, or the shared access code): everything, as before
    "legacy": {"record", "clinical_all", "history", "stats", "visits_basic", "users", "audit", "edit_any",
               "compliance", "calls_all", "calls_basic", "patients", "checks", "visit_summary"},
}


@dataclass(frozen=True)
class Principal:
    role: str                      # admin | doctor | staff | legacy
    user: Optional[User] = None

    @property
    def id(self) -> Optional[str]:
        return self.user.id if self.user else None

    @property
    def name(self) -> str:
        return self.user.name if self.user else ""

    def can(self, perm: str) -> bool:
        return perm in PERMISSIONS.get(self.role, set())


LEGACY = Principal(role="legacy")


def _load_key(path: str) -> bytes:
    """A key kept on disk, so restarting the scribe in the middle of a clinic does not log doctors out."""
    if os.path.exists(path):
        with open(path, "rb") as f:
            key = f.read()
        if len(key) == 32:
            return key
    key = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    return key


class Auth:
    def __init__(self, users: UserStore, access_code: Optional[str], key_path: str):
        self.users = users
        self.gate = AccessGate(access_code)
        self.key = _load_key(key_path)

    def mode(self) -> str:
        if self.users.count():
            return "users"
        return "code" if self.gate.enabled else "open"

    def make_cookie(self, user: User) -> str:
        issued = f"{time.time():.6f}"
        body = f"{user.id}.{issued}"
        return f"{body}.{hmac.new(self.key, body.encode(), hashlib.sha256).hexdigest()}"

    def principal(self, request: Request) -> Optional[Principal]:
        mode = self.mode()
        if mode == "open":
            return LEGACY
        if mode == "code":
            return LEGACY if self.gate.allowed(request) else None
        value = request.cookies.get(USER_COOKIE) or ""
        parts = value.split(".")
        if len(parts) != 4:                    # id . seconds . micro . sig
            return None
        uid, sec, micro, sig = parts
        body = f"{uid}.{sec}.{micro}"
        good = hmac.new(self.key, body.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, good):
            return None
        try:
            issued = float(f"{sec}.{micro}")
        except ValueError:
            return None
        if issued + MAX_AGE < time.time():
            return None
        user = self.users.get(uid)
        if user is None or not user.active:
            return None
        if issued < datetime.fromisoformat(user.pw_changed_at).timestamp():
            return None                        # password, role or access changed since this login
        return Principal(role=user.role, user=user)

    async def middleware(self, request: Request, call_next):
        p = self.principal(request)
        # Twilio's call-status webhooks carry their own signature (checked in main.py)
        if p is None and request.url.path not in OPEN_API and not request.url.path.startswith("/calls/twilio/"):
            return JSONResponse({"detail": "Please log in"}, status_code=401)
        request.state.principal = p
        return await call_next(request)
