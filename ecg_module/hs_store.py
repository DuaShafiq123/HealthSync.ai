"""
HealthSync ECG module: small local database (SQLite) for users, patient profiles, ECG checks and doctor reviews.
Everything is kept on this computer in ecg_module/app_data/ (not uploaded to GitHub).
"""
import hashlib
import json
import os
import secrets
import sqlite3
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "app_data")
PHOTO_DIR = os.path.join(DATA_DIR, "photos")
DB_PATH = os.path.join(DATA_DIR, "healthsync.db")

# FAKE demo people, the same as demo_prep/demo_accounts.md (all made up, no real patient data)
DEMO_USERS = [
    # username (email), password, role, full name, age, sex, phone, notes
    ("dr.sara@healthsync.demo", "Demo@1234", "doctor", "Dr. Sara Ahmed", None, "Female", "", "Cardiologist"),
    ("dr.bilal@healthsync.demo", "Demo@1234", "doctor", "Dr. Bilal Khan", None, "Male", "", "General Physician"),
    ("ali.raza@healthsync.demo", "Demo@1234", "patient", "Ali Raza", 45, "Male", "0300-0000001",
     "Karachi. Known problems: none. Routine check-up."),
    ("fatima.noor@healthsync.demo", "Demo@1234", "patient", "Fatima Noor", 58, "Female", "0300-0000002",
     "Karachi. Known problems: high blood pressure. Chest pain for 2 days."),
    ("usman.tariq@healthsync.demo", "Demo@1234", "patient", "Usman Tariq", 62, "Male", "0300-0000003",
     "Hyderabad. Known problems: diabetes. Feels heart beating fast."),
    ("ayesha.malik@healthsync.demo", "Demo@1234", "patient", "Ayesha Malik", 51, "Female", "0300-0000004",
     "Lahore. Known problems: heart attack 3 years ago. Follow-up visit."),
]


def _conn():
    os.makedirs(PHOTO_DIR, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _hash(password, salt):
    return hashlib.sha256((salt + password).encode("utf-8")).hexdigest()


def init_db():
    with _conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, salt TEXT NOT NULL,
            pw_hash TEXT NOT NULL, role TEXT NOT NULL, full_name TEXT NOT NULL, created TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS profiles (
            user_id INTEGER PRIMARY KEY, age INTEGER, sex TEXT, phone TEXT, notes TEXT);
        CREATE TABLE IF NOT EXISTS checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, created TEXT NOT NULL,
            result TEXT NOT NULL, p_abnormal REAL, likely_group TEXT, groups_json TEXT, model TEXT,
            photo_path TEXT, crop_path TEXT, n_photos INTEGER, message TEXT);
        CREATE TABLE IF NOT EXISTS reviews (
            check_id INTEGER PRIMARY KEY, doctor_id INTEGER NOT NULL, decision TEXT NOT NULL,
            note TEXT, created TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS face_codes (
            user_id INTEGER PRIMARY KEY, code BLOB NOT NULL, created TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS hr_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL, created TEXT NOT NULL,
            bpm INTEGER, trust INTEGER, label TEXT, verdict TEXT, reason TEXT, band TEXT,
            readings INTEGER, trusted_share REAL);
        """)
        for username, password, role, name, age, sex, phone, notes in DEMO_USERS:
            if c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone() is None:
                salt = secrets.token_hex(8)
                c.execute("INSERT INTO users (username, salt, pw_hash, role, full_name, created) VALUES (?,?,?,?,?,?)",
                          (username, salt, _hash(password, salt), role, name, _now()))
                uid = c.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()["id"]
                c.execute("INSERT OR IGNORE INTO profiles (user_id, age, sex, phone, notes) VALUES (?,?,?,?,?)",
                          (uid, age, sex, phone, notes))


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def login(username, password):
    with _conn() as c:
        u = c.execute("SELECT * FROM users WHERE username=?", (username.strip().lower(),)).fetchone()
    if u is None or _hash(password, u["salt"]) != u["pw_hash"]:
        return None
    return dict(u)


def register_patient(username, password, full_name, age, sex, phone):
    username = username.strip().lower()
    if not username or not password or not full_name.strip():
        return None, "Please fill in name, username and password."
    with _conn() as c:
        if c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            return None, "This username is already taken."
        salt = secrets.token_hex(8)
        c.execute("INSERT INTO users (username, salt, pw_hash, role, full_name, created) VALUES (?,?,?,?,?,?)",
                  (username, salt, _hash(password, salt), "patient", full_name.strip(), _now()))
        uid = c.execute("SELECT id FROM users WHERE username=?", (username,)).fetchone()["id"]
        c.execute("INSERT INTO profiles (user_id, age, sex, phone, notes) VALUES (?,?,?,?,?)",
                  (uid, int(age) if age else None, sex, phone.strip(), ""))
    return login(username, password), ""


def get_profile(user_id):
    with _conn() as c:
        row = c.execute("""SELECT u.id, u.username, u.full_name, u.created, p.age, p.sex, p.phone, p.notes
                           FROM users u LEFT JOIN profiles p ON p.user_id=u.id WHERE u.id=?""", (user_id,)).fetchone()
    return dict(row) if row else None


def update_profile(user_id, full_name, age, sex, phone, notes=""):
    with _conn() as c:
        c.execute("UPDATE users SET full_name=? WHERE id=?", (full_name.strip(), user_id))
        c.execute("INSERT OR REPLACE INTO profiles (user_id, age, sex, phone, notes) VALUES (?,?,?,?,?)",
                  (user_id, int(age) if age else None, sex, phone.strip(), notes.strip()))


def save_check(user_id, decision, photo_rgb, crop_rgb, model_name):
    from PIL import Image
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    photo_path = os.path.join(PHOTO_DIR, f"u{user_id}_{stamp}_photo.jpg")
    crop_path = os.path.join(PHOTO_DIR, f"u{user_id}_{stamp}_crop.jpg")
    im = Image.fromarray(photo_rgb)
    im.thumbnail((1600, 1600))
    im.save(photo_path, quality=88)
    Image.fromarray(crop_rgb).save(crop_path, quality=90)
    with _conn() as c:
        cur = c.execute("""INSERT INTO checks (user_id, created, result, p_abnormal, likely_group, groups_json, model,
                           photo_path, crop_path, n_photos, message) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                        (user_id, _now(), decision["result"], decision.get("p_abnormal"), decision.get("likely_group"),
                         json.dumps(decision.get("groups") or {}), model_name, photo_path, crop_path,
                         decision.get("n_used", 0), decision.get("message", "")))
        return cur.lastrowid


def _check_rows(where="", args=()):
    with _conn() as c:
        rows = c.execute(f"""SELECT ch.*, u.full_name AS patient_name, u.username, p.age, p.sex, p.notes AS patient_notes,
                                    r.decision AS review_decision, r.note AS review_note, r.created AS review_time,
                                    d.full_name AS doctor_name
                             FROM checks ch JOIN users u ON u.id=ch.user_id
                             LEFT JOIN profiles p ON p.user_id=ch.user_id
                             LEFT JOIN reviews r ON r.check_id=ch.id
                             LEFT JOIN users d ON d.id=r.doctor_id {where} ORDER BY ch.id DESC""", args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["groups"] = json.loads(d.pop("groups_json") or "{}")
        out.append(d)
    return out


def checks_for_patient(user_id):
    return _check_rows("WHERE ch.user_id=?", (user_id,))


def all_checks():
    return _check_rows()


def get_check(check_id):
    rows = _check_rows("WHERE ch.id=?", (check_id,))
    return rows[0] if rows else None


def save_review(check_id, doctor_id, decision, note):
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO reviews (check_id, doctor_id, decision, note, created) VALUES (?,?,?,?,?)",
                  (check_id, doctor_id, decision, note.strip(), _now()))


def all_patients():
    with _conn() as c:
        rows = c.execute("""SELECT u.id, u.full_name, u.username, u.created, p.age, p.sex, p.phone, p.notes,
                                   (SELECT COUNT(*) FROM checks ch WHERE ch.user_id=u.id) AS n_checks,
                                   (SELECT result FROM checks ch WHERE ch.user_id=u.id ORDER BY ch.id DESC LIMIT 1) AS last_result,
                                   (SELECT bpm FROM hr_checks h WHERE h.user_id=u.id AND h.verdict='Reliable'
                                    ORDER BY h.id DESC LIMIT 1) AS last_bpm
                            FROM users u LEFT JOIN profiles p ON p.user_id=u.id
                            WHERE u.role='patient' ORDER BY u.full_name""").fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ heart-rate checks (webcam, hr_module)
def save_hr_check(user_id, report):
    """report = the dict from hr_module Measurement.final(). No video or face picture is kept."""
    with _conn() as c:
        cur = c.execute("""INSERT INTO hr_checks (user_id, created, bpm, trust, label, verdict, reason, band,
                           readings, trusted_share) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (user_id, _now(), report.get("bpm"), report.get("trust"), report.get("label"),
                         report.get("verdict"), report.get("reason"), report.get("band"),
                         report.get("readings"), report.get("trusted_share")))
        return cur.lastrowid


def hr_checks_for_patient(user_id):
    with _conn() as c:
        rows = c.execute("SELECT * FROM hr_checks WHERE user_id=? ORDER BY id DESC", (user_id,)).fetchall()
    return [dict(r) for r in rows]


def latest_hr(user_id, reliable_only=True):
    """The newest heart-rate check of a patient (by default only a reliable one), or None."""
    extra = " AND verdict='Reliable'" if reliable_only else ""
    with _conn() as c:
        row = c.execute(f"SELECT * FROM hr_checks WHERE user_id=?{extra} ORDER BY id DESC LIMIT 1",
                        (user_id,)).fetchone()
    return dict(row) if row else None


def all_hr_checks():
    """Every heart-rate check with the patient's name, newest first (for the doctor's live activity)."""
    with _conn() as c:
        rows = c.execute("""SELECT h.*, u.full_name AS patient_name FROM hr_checks h JOIN users u ON u.id=h.user_id
                            ORDER BY h.id DESC""").fetchall()
    return [dict(r) for r in rows]


# ------------------------------------------------------------------ face codes (hs_guard.py, added 6 Dec 2026)
# A face code is 128 numbers from the SFace model, not a picture. It is made at the first good heart-rate
# check of an account, and later checks only run when the face in front of the camera matches it.
def get_face_code(user_id):
    with _conn() as c:
        row = c.execute("SELECT code FROM face_codes WHERE user_id=?", (user_id,)).fetchone()
    return row["code"] if row else None


def face_code_date(user_id):
    with _conn() as c:
        row = c.execute("SELECT created FROM face_codes WHERE user_id=?", (user_id,)).fetchone()
    return row["created"] if row else None


def save_face_code(user_id, code_bytes):
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO face_codes (user_id, code, created) VALUES (?,?,?)",
                  (user_id, code_bytes, _now()))


def reset_face_code(user_id):
    """Doctor only: removes the face code, so the next heart-rate check saves a new one."""
    with _conn() as c:
        c.execute("DELETE FROM face_codes WHERE user_id=?", (user_id,))
