"""
HealthSync - ECG photo check (full app, Glass Teal style).

Run from the ecg_module folder:
    streamlit run healthsync_app.py
or double-click HealthSync.bat (opens it in its own window like a desktop app).

Demo accounts (FAKE people): see demo_prep/demo_accounts.md, e.g. dr.sara@healthsync.demo and
fatima.noor@healthsync.demo, password Demo@1234. New patients can sign up.
"""
import io
import os
import re
from datetime import datetime, timedelta
import sys
import time

import html
import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import hs_explain
import hs_llm
import hs_report
import hs_store
import hs_ui
from ecg_predict import ECGPredictor, load_photo, photo_check

# Heart-rate module (Abeera, hr_module/hr_engine.py) is used as it is: this app only calls it.
HR_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hr_module")
sys.path.insert(0, HR_DIR)
try:
    from hr_engine import HeartRateEngine, Measurement
    import hs_guard                    # face check + live-person checks around the heart-rate test (6 Dec 2026)
    HR_READY = True
except Exception as hr_error:          # hr_module missing: the ECG part still works
    HR_READY, HR_ERROR = False, str(hr_error)
HR_DURATION = 30                       # seconds of the guided check, after the first steady reading
HR_WAIT_LIMIT = 75                     # give up if no steady reading after this many seconds

APP_NAME = "HealthSync"
TAGLINE = "Check your heart from your phone. AI reads your ECG photo, and a doctor confirms the result."
MODEL_NAME = "Part H3 + TTA (D36)"

st.set_page_config(page_title=f"{APP_NAME} AI - heart screening", page_icon="🫀", layout="wide",
                   initial_sidebar_state="auto")   # auto: menu open on a laptop, closed on a phone (open it with »)

# ------------------------------------------------------------------ look (white and blue, live) - see hs_ui.py
st.markdown(hs_ui.THEME_CSS, unsafe_allow_html=True)

RESULT_STYLE = {   # icon, icon background, icon colour, bar colour, word, short text
    "NORMAL": ("✓", "#E1F5EC", "#0E7A55", "#12A37A", "Normal", "No clear sign of a problem was found"),
    "ABNORMAL": ("!", "#FDECEC", "#B4232A", "#E5484D", "Abnormal", "Signs of a possible heart problem"),
    "NOT SURE": ("?", "#FFF4DC", "#8A5300", "#F0A01E", "Not sure", "The AI is not sure about this ECG"),
    "RETAKE": ("↻", "#EEF4FF", "#0A56E8", "#9CC0FF", "Retake", "A new, clear photo of the ECG paper is needed"),
}
RESULT_LABEL = {"NORMAL": "✓ Normal", "ABNORMAL": "! Abnormal", "NOT SURE": "? Not sure", "RETAKE": "↻ Retake"}
REVIEW_CHOICES = ["Agree with AI", "Disagree - looks normal", "Disagree - looks abnormal", "Repeat the ECG", "Refer to cardiologist"]


@st.cache_resource
def get_predictor():
    hs_store.init_db()
    return ECGPredictor()


_card_count = {"n": 0}


def card(key=None):
    """A glass card (bordered container with a key, so the style below can find it)."""
    _card_count["n"] += 1
    return st.container(border=True, key=f"card_{key or _card_count['n']}")


def result_card(result, p_abnormal=None, when=None, likely_group=None):
    icon, bg, fg, bar, word, sub = RESULT_STYLE.get(result, RESULT_STYLE["RETAKE"])
    filled = 0 if p_abnormal is None else int(round((p_abnormal if result != "NORMAL" else 1 - p_abnormal) * 20))
    bars = "".join(f'<span style="background:{bar}"></span>' if i < filled else "<span></span>" for i in range(20))
    left = ("" if p_abnormal is None else
            (f"Chance of normal: {1 - p_abnormal:.0%}" if result == "NORMAL" else f"Chance of abnormal: {p_abnormal:.0%}"))
    right = likely_group or ""
    pill = f'<span class="hs-pill">{when}</span><br><br>' if when else ""
    # one HTML line per part and no empty lines: an empty line makes markdown show the rest as code
    parts = [pill,
             f'<div class="hs-result"><span class="hs-icon" style="background:{bg};color:{fg}">{icon}</span>'
             f'<div><div class="hs-big">{word}</div><div class="hs-sub">{sub}</div></div></div>']
    if p_abnormal is not None:
        parts.append(f'<div class="hs-bar">{bars}</div>')
    if left or right:
        parts.append(f'<div class="hs-row"><b>{left}</b><span>{right}</span></div>')
    st.markdown("".join(parts), unsafe_allow_html=True)


def group_chart(groups):
    """Vertical bars, fixed 0-100% axis, the percentage written above each bar."""
    df = pd.DataFrame({"Group": list(groups.keys()), "Chance": list(groups.values())})
    base = alt.Chart(df).encode(
        x=alt.X("Group:N", sort=None, title=None,
                axis=alt.Axis(labelColor="#33435E", labelFontSize=13, labelAngle=0, labelLimit=200,
                              labelExpr="length(datum.label) > 14 ? split(datum.label, ' ') : datum.label", ticks=False, domainColor="#DCE8FA")),
        y=alt.Y("Chance:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1], labelColor="#5A6B85",
                              gridColor="#EEF2F8", domain=False, ticks=False)))
    chart = (base.mark_bar(color="#1E6BFF", cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=46) +
             base.mark_text(baseline="bottom", dy=-6, color="#0F1E3D", fontWeight="bold", fontSize=13)
             .encode(text=alt.Text("Chance:Q", format=".0%")))
    st.altair_chart(chart.properties(height=260, background="transparent").configure_view(strokeWidth=0), width="stretch")


@st.cache_data(show_spinner="Finding where the AI looked...", max_entries=64)
def focus_picture(crop_path, result):
    """The ECG grid with a glow where the AI looked (Grad-CAM, see hs_explain.py), plus the reason in simple words
    (which heart line / lead, and a focus check). Kept in memory after the first time."""
    from PIL import Image
    crop = np.asarray(Image.open(crop_path).convert("RGB"))
    return hs_explain.explain_with_reason(get_predictor(), crop, result)


FOCUS_NOTE = ("The glow shows the parts of the ECG that mattered most for the AI's answer (Grad-CAM). "
              "It helps the doctor check the AI. It is not a diagnosis.")


def ai_focus(check, key, default_picture=None):
    """Switch + picture: the ECG as it is, or with the glow where the AI looked."""
    on = st.toggle("🔍  Show where the AI looked", key=key)
    if on:
        picture, why = focus_picture(check["crop_path"], check["result"])
        st.image(picture, width="stretch")
        if why.get("warning"):
            st.warning(why["warning"])
        st.markdown("**Why this part?**\n" + "\n".join(f"- {line}" for line in why["lines"]))
        st.caption(FOCUS_NOTE)
    elif default_picture is not None:
        default_picture()
    return on


def pdf_button(check, key):
    hr = hs_store.latest_hr(check["user_id"])
    st.download_button("⬇ Download PDF report", data=hs_report.check_report_pdf(check, check.get("model") or MODEL_NAME, hr),
                       file_name=f"HealthSync_ECG_report_{check['id']}.pdf", mime="application/pdf",
                       key=key, width="stretch")


def chance_text(check):
    """Short, clear chance for lists: a Normal result shows how normal, the others how abnormal."""
    p = check.get("p_abnormal")
    if p is None:
        return ""
    return f"{1 - p:.0%} normal" if check["result"] == "NORMAL" else f"{p:.0%} abnormal"


def next_step_box(check):
    """Patient view: the doctor's decision and note, what to do next, and the emergency line for abnormal results."""
    parts = ['<div class="hs-next"><div class="hs-next-t">What to do next</div>',
             f'<div class="hs-next-x">{html.escape(hs_report.next_step_text(check))}</div>']
    if check.get("review_decision"):
        doctor = html.escape(check.get("doctor_name") or "Your doctor")
        parts.append(f'<div class="hs-doc"><b>{doctor}:</b> {html.escape(check["review_decision"])}')
        if check.get("review_note"):
            parts.append(f'<div class="hs-doc-note">&ldquo;{html.escape(check["review_note"])}&rdquo;</div>')
        parts.append("</div>")
    else:
        parts.append('<div class="hs-doc">Waiting for a doctor to review this check.</div>')
    if hs_report.needs_emergency_note(check):
        parts.append(f'<div class="hs-emergency">{html.escape(hs_report.EMERGENCY_TEXT)}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def review_badge(check):
    if check.get("review_decision"):
        return f"🩺 {check['review_decision']} ({check.get('doctor_name') or 'doctor'})"
    return "⏳ Waiting for doctor review"


# ------------------------------------------------------------------ heart rate (webcam)
HR_COLOUR = {"Good": "#12A37A", "OK": "#F0A01E", "Poor": "#E5484D"}


def hr_card(hr, when=True):
    """One heart-rate result: big BPM, the range it falls in, and the trust score as a bar."""
    reliable = hr.get("verdict") == "Reliable" and hr.get("bpm") is not None
    colour = HR_COLOUR.get(hr.get("label"), "#FFFFFF")
    trust = int(hr.get("trust") or 0)
    bars = "".join(f'<span style="background:{colour}"></span>' if i < round(trust / 5) else "<span></span>"
                   for i in range(20))
    big = f'{hr["bpm"]} <span style="font-size:20px">BPM</span>' if reliable else "Retake"
    sub = hr.get("band") if reliable else (hr.get("reason") or "The reading was not reliable")
    pill = f'<span class="hs-pill">{html.escape(hr["created"])}</span><br><br>' if when and hr.get("created") else ""
    st.markdown(
        pill + f'<div class="hs-result"><span class="hs-icon" style="background:#FDECEC">{hs_ui.heart_svg(hr.get("bpm") if reliable else None, 30)}</span>'
        f'<div><div class="hs-big">{big}</div><div class="hs-sub">{html.escape(sub or "")}</div></div></div>'
        f'<div class="hs-bar">{bars}</div>'
        f'<div class="hs-row"><b>Trust score: {trust}/100 ({html.escape(hr.get("label") or "-")})</b>'
        f'<span>{html.escape(hr.get("verdict") or "")}</span></div>'
        f'<div class="hs-next"><div class="hs-next-t">What to do next</div>'
        f'<div class="hs-next-x">{html.escape(hs_report.hr_next_text(hr))}</div></div>', unsafe_allow_html=True)


def hr_status_html(res, meas, waited):
    """Live text under the camera picture while the check runs."""
    if meas is not None:
        left = max(0, int(HR_DURATION * (1 - meas.progress())))
        phase = f"Measuring - {left} s left. Keep still."
    elif res.face_box is None:
        phase = "Looking for your face..."
    elif res.warmup < 1.0:
        phase = f"Warming up {int(res.warmup * 100)}% - keep still and look at the camera"
    else:
        phase = "Settling - keep still"
    bpm = f"{res.bpm:.0f} BPM" if res.bpm is not None else "-- BPM"
    tip = f'<div class="hs-doc">{html.escape(res.status)}</div>' if res.status else ""
    colour = HR_COLOUR.get(res.label, "#FFFFFF")
    so_far = ""
    if meas is not None and meas.readings:
        now_result = meas.final()
        if now_result.get("bpm") is not None:
            so_far = (f'<div class="hs-doc" style="font-size:15px">Result so far: '
                      f'<b>{now_result["bpm"]} BPM</b> (middle of {now_result["readings"]} readings)</div>')
    return (f'<div class="hs-next" style="margin-top:0"><div class="hs-next-t">{html.escape(phase)}</div>'
            f'<div class="hs-big">{bpm}</div>{so_far}'
            f'<div class="hs-doc">Trust now: <b style="color:{colour}">{res.quality}/100 ({res.label})</b>'
            f' · {int(waited)} s</div>{tip}</div>')


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    return cap


def guard_status_html(guard):
    """Text next to the camera while the patient is checked (face + random head turns), before measuring."""
    arrow = {"left": "⬅", "right": "➡"}.get(guard.arrow, "")
    big = f'<div class="hs-big" style="font-size:56px">{arrow}</div>' if arrow else ""
    return (f'<div class="hs-next" style="margin-top:0"><div class="hs-next-t">Step 1 of 2 · Is it you, live?</div>'
            f'{big}<div class="hs-big" style="font-size:22px">{html.escape(guard.prompt)}</div>'
            f'<div class="hs-doc">We check that the person in front of the camera is the account owner and is live '
            f'(a random head turn). Then the heart rate is measured.</div>'
            + (f'<div class="hs-doc"><b>Test numbers:</b> {html.escape(guard.numbers_text())}</div>'
               if hs_guard.SHOW_NUMBERS and guard.numbers_text() else "") + '</div>')


def run_hr_check(cam_index, picture_slot, status_slot, bar_slot, guard):
    """Reads the laptop webcam, shows it live, and returns the final report (dict) or an error text.
    Step 1 (hs_guard): is it the account owner, one face only, and a live person (random head turns).
    Step 2 (hr_engine, unchanged): find the face, settle 3 s, warm up 20 s, then a 30 s guided check,
    while hs_guard keeps checking the face and the background. Any guard problem stops the check (nothing saved)."""
    cap = open_camera(cam_index)
    if not cap.isOpened():
        return None, "The camera could not be opened. Close other apps that use the camera and try again."
    engine, meas, start, shown = HeartRateEngine(), None, time.time(), 0.0
    checking = guard.ready                                  # step 1 first (skipped if the face models are missing)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if meas is not None and meas.readings:      # enough was measured: give the result anyway
                    report = meas.final()
                    return (None, problem) if (problem := guard.at_end(report)) else (report, "")
                return None, "The camera stopped sending pictures. Please try again."
            now = time.time()
            if checking:                                    # step 1: who is it, and is it live?
                done, problem = guard.before(frame, now)
                if problem:
                    return None, problem
                if done:
                    checking, start = False, now            # the wait limit counts from the start of step 2
                if now - shown >= 0.08:
                    shown = now
                    view = cv2.flip(frame, 1)               # mirror view, so "left" on screen is the patient's left
                    if guard.arrow:
                        h, w = view.shape[:2]
                        a, b = (int(0.62 * w), int(0.12 * h)), (int(0.38 * w), int(0.12 * h))
                        cv2.arrowedLine(view, *((a, b) if guard.arrow == "left" else (b, a)), (255, 107, 30), 8, tipLength=0.3)
                    picture_slot.image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), width="stretch")
                    status_slot.markdown(guard_status_html(guard), unsafe_allow_html=True)
                    bar_slot.progress(0.0)
                continue
            res = engine.process(frame, now)
            problem = guard.during(frame, res, now)         # same person? one face? background?
            if problem:
                return None, problem
            if meas is None and res.bpm is not None:
                meas = Measurement(duration=HR_DURATION, now=now)
            if meas is not None:
                meas.add(res, now)
                if meas.done:
                    report = meas.final()
                    problem = guard.at_end(report)          # did the skin really beat more than the background?
                    return (None, problem) if problem else (report, "")
            elif now - start > HR_WAIT_LIMIT:
                return dict(bpm=None, trust=res.quality, label="Poor", verdict="Retake",
                            reason="No steady heart rate found. Use good light in front of the face and keep still.",
                            readings=0, trusted_share=0.0, band=""), ""
            if now - shown >= 0.08:                  # about 12 pictures a second is enough for the screen
                shown = now
                view = frame.copy()
                if res.face_box is not None:
                    x, y, w, h = (int(v) for v in res.face_box)
                    cv2.rectangle(view, (x, y), (x + w, y + h), (255, 255, 255), 2)
                    for x1, y1, x2, y2 in res.regions:
                        cv2.rectangle(view, (x1, y1), (x2, y2), (128, 184, 242), 2)   # forehead and cheeks
                picture_slot.image(cv2.cvtColor(cv2.flip(view, 1), cv2.COLOR_BGR2RGB), width="stretch")
                status_slot.markdown(hr_status_html(res, meas, now - start), unsafe_allow_html=True)
                part = 0.4 * res.warmup if meas is None else 0.4 + 0.6 * meas.progress()
                bar_slot.progress(min(part, 1.0))
    finally:
        cap.release()


def page_hr_check():
    user = st.session_state.user
    st.markdown('<div class="hs-kicker">NEW CHECK</div><div class="hs-hero">Heart rate from the webcam</div>',
                unsafe_allow_html=True)
    if not HR_READY:
        st.error(f"The heart-rate module (hr_module) was not found next to ecg_module: {HR_ERROR}")
        return
    if on_phone():
        st.info("The heart-rate check uses the laptop's webcam. Please open HealthSync on the laptop for this check. "
                "ECG photo checks work on the phone.")
        return
    with st.expander("How it works and how to get a good reading", expanded=True):
        st.markdown("- Sit still, face the camera, with **light in front of your face** (no window behind you).\n"
                    "- The camera sees tiny colour changes in the skin of your forehead and cheeks with every heartbeat "
                    "(method: POS).\n"
                    "- First, a quick check that it is **you** and that you are **live**: look straight, then turn your "
                    "head left or right when the arrow asks (the order is random each time).\n"
                    "- About **20 seconds** to warm up, then a **30 second** check. You get one heart rate and a trust score.\n"
                    "- No video or face picture is saved. Only the result and a **face code** (128 numbers, not a picture) "
                    "are kept, so that only you can do heart-rate checks on your account.")
    saved_code = hs_store.get_face_code(user["id"])
    if saved_code is None:
        st.info("This is the first heart-rate check on this account. HealthSync will save your face code, so later "
                "checks only work for you. Only the account owner should do this first check.")
    cam = st.number_input("Camera number (0 = built-in webcam)", 0, 5, 0, key="hr_cam")
    go = st.session_state.pop("hr_go", False)
    if not go:
        def start():
            st.session_state.hr_go = True
            st.session_state.pop("hr_saved", None)
        st.button("💓  Start heart-rate check", type="primary", width="stretch", on_click=start)
        saved = st.session_state.get("hr_saved")
        if saved:
            with card():
                st.markdown("**Your heart-rate result**")
                hr_card(saved)
                st.success("Saved to your results. Your doctor can see it.")
                if hs_guard.SHOW_NUMBERS and st.session_state.get("hr_numbers"):
                    st.caption("Test numbers: " + st.session_state.hr_numbers)
        return
    st.button("■  Stop", width="stretch", key="hr_stop")       # any click restarts the page, which stops the camera
    with card():
        left, right = st.columns([1.5, 1], gap="large")
        picture_slot = left.empty()
        status_slot = right.empty()
        bar_slot = right.empty()
        picture_slot.info("Opening the camera...")
        guard = hs_guard.HRGuard(hs_guard.code_from_bytes(saved_code))
        if guard.skipped_note:
            st.caption(guard.skipped_note)
        report, error = run_hr_check(int(cam), picture_slot, status_slot, bar_slot, guard)
    st.session_state.hr_numbers = guard.numbers_text()
    if hs_guard.SHOW_NUMBERS and guard.numbers_text():
        st.caption("Test numbers: " + guard.numbers_text())
    if error:
        st.error(error)                                   # nothing is saved to the patient's history
        return
    hr_id = hs_store.save_hr_check(user["id"], report)
    if guard.new_code is not None and report.get("verdict") == "Reliable":
        hs_store.save_face_code(user["id"], hs_guard.code_to_bytes(guard.new_code))   # first good check: keep face code
    st.session_state.hr_saved = next(h for h in hs_store.hr_checks_for_patient(user["id"]) if h["id"] == hr_id)
    st.rerun()


def hr_line(user_id):
    """Short text of a patient's latest reliable heart rate, for doctor lists."""
    hr = hs_store.latest_hr(user_id)
    return f"💓 {hr['bpm']} BPM" if hr else ""


# ------------------------------------------------------------------ opening screen, login / sign up
def page_splash():
    """First screen: logo, name, one-line story of the project, and two ways in."""
    st.markdown(hs_ui.SPLASH_PAGE_CSS + hs_ui.splash_html(TAGLINE), unsafe_allow_html=True)
    _, a, b, _ = st.columns([1.2, 1, 1, 1.2])

    def go(role):
        st.session_state.splash_seen = True
        st.session_state.login_as = role
    a.button("👤  I'm a patient", type="primary", width="stretch", key="go_patient", on_click=go, args=("patient",))
    b.button("🩺  I'm a doctor", width="stretch", key="go_doctor", on_click=go, args=("doctor",))
    st.markdown('<p style="text-align:center;color:#5A6B85;font-size:13px;margin:4px 0 0">FAST NUCES Karachi · '
                'Final Year Project · Screening tool, not a diagnosis</p>', unsafe_allow_html=True)


STEP_CARDS = [("📷", "Step 1", "Photo of your ECG"), ("💓", "Step 2", "Heart rate from the webcam"),
              ("🤖", "Step 3", "AI reads it in seconds"), ("🩺", "Step 4", "A doctor reviews it")]


def login_steps():
    return ('<div class="hs-tiles" style="grid-template-columns:repeat(auto-fit,minmax(140px,1fr))">' + "".join(
        f'<div class="hs-tile" style="animation-delay:{0.15 * i + 0.2:.2f}s;align-items:center;text-align:center">'
        f'<span style="font-size:26px">{icon}</span><span class="hs-tile-l" style="color:#1E6BFF;font-size:12px">{n.upper()}</span>'
        f'<span style="font-weight:700;font-size:14px">{t}</span></div>' for i, (icon, n, t) in enumerate(STEP_CARDS)) + '</div>')


def page_login():
    if not st.session_state.get("splash_seen"):
        page_splash()
        return
    who = st.session_state.get("login_as")
    top_l, top_r = st.columns([12, 1], vertical_alignment="center")
    top_l.markdown(hs_ui.brand_html(), unsafe_allow_html=True)

    def back_home():
        st.session_state.splash_seen = False
        st.session_state.pop("login_msg", None)
    top_r.button("🏠", help="Back to home", on_click=back_home, key="back_home")
    st.markdown('<div class="hs-kicker" style="margin-top:10px">' + ("Doctor log in" if who == "doctor" else "Welcome")
                + '</div><div class="hs-hero">Your heart,<br>checked in minutes</div>', unsafe_allow_html=True)
    row = st.container(key="loginrow")      # the login box gets the same top and bottom as the left side (hs_ui.py)
    left, right = row.columns([1.1, 1], gap="large")
    with left:
        st.markdown(hs_ui.ecg_box("Live"), unsafe_allow_html=True)
        st.markdown(f'<p style="font-size:16px;color:#3A4B68;margin-top:14px">{html.escape(TAGLINE)} '
                    '<b>A screening aid, not a diagnosis.</b></p>', unsafe_allow_html=True)
        st.markdown(login_steps(), unsafe_allow_html=True)
    with right:
        with card("login"):
            st.markdown('<div style="display:flex;align-items:center;gap:12px;margin-bottom:4px">'
                        '<span style="width:46px;height:46px;border-radius:14px;background:#EAF2FF;display:flex;align-items:center;'
                        'justify-content:center;font-size:22px">' + ("🩺" if who == "doctor" else "👋") + '</span><div>'
                        '<div style="font-size:24px;font-weight:800;color:#0F1E3D">Welcome back</div>'
                        '<div style="font-size:14px;color:#5A6B85">' + ("Log in to see the checks waiting for you"
                        if who == "doctor" else "Log in to check your heart and see your results") + '</div></div></div>',
                        unsafe_allow_html=True)
            if who == "doctor":                 # doctors cannot sign up here, so only the log-in form
                tab_in, tab_up = st.container(), None
            else:
                tab_in, tab_up = st.tabs(["Log in", "New patient"])
            with tab_in:
                msg = st.session_state.get("login_msg")
                if msg:                          # shown at the top of the box, above the email field
                    st.markdown(f'<div style="display:flex;gap:10px;align-items:flex-start;padding:12px 14px;margin:6px 0 10px;'
                                f'border-radius:14px;background:#FDECEC;border:1px solid #F5B5B7;color:#7A1A1F;font-size:14px;'
                                f'font-weight:600;animation:hsUp .4s ease-out both"><span style="font-size:16px">⚠️</span>'
                                f'<span>{html.escape(msg)}</span></div>', unsafe_allow_html=True)
                with st.form("login"):
                    # autocomplete lets the browser offer to save and fill in the email and password
                    u = st.text_input("Email / username", autocomplete="username")
                    p = st.text_input("Password", type="password", autocomplete="current-password")
                    if st.form_submit_button("Log in", type="primary", width="stretch"):
                        user = hs_store.login(u, p)
                        want = "doctor" if who == "doctor" else "patient"   # the door the person came in by
                        if user and user["role"] != want:
                            st.session_state.login_msg = (f"This is a {user['role']} account. Go back to home and "
                                                          f"choose \"I'm a {user['role']}\" to log in.")
                        elif user:
                            st.session_state.pop("login_msg", None)
                            st.session_state.user = user
                        else:
                            st.session_state.login_msg = "Wrong email or password. Please try again."
                        st.rerun()
            if tab_up is not None:
                with tab_up:
                    with st.form("signup"):
                        name = st.text_input("Full name")
                        c1, c2 = st.columns(2)
                        age = c1.number_input("Age", 1, 120, 30)
                        sex = c2.selectbox("Sex", ["Female", "Male", "Other"])
                        phone = st.text_input("Phone (optional)")
                        u2 = st.text_input("Email / username to log in with", autocomplete="username")
                        p2 = st.text_input("Choose a password", type="password", autocomplete="new-password")
                        if st.form_submit_button("Create account", type="primary", width="stretch"):
                            user, err = hs_store.register_patient(u2, p2, name, age, sex, phone)
                            if user:
                                st.session_state.user = user
                                st.rerun()
                            st.error(err)


# ------------------------------------------------------------------ patient pages
# ------------------------------------------------------------------ AI helper (LLM, see hs_llm.py)
def type_out(text, delay=0.02):
    """Shows the answer word by word, like it is being written live."""
    for word in re.split(r"(\s+)", text):
        yield word
        time.sleep(delay)


SPARK = ('<svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" '
         'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.8 4.7L18.5 9.5 13.8 11.3 12 16l-1.8-4.7L5.5 9.5l4.7-1.8z"/>'
         '<path d="M19 15l.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8z"/></svg>')


def ai_header(title, subtitle, steps):
    chips = "".join(f'<span class="hs-badge" style="background:{"#E1F5EC" if ok else "#EAF2FF"};color:{"#0E7A55" if ok else "#0A56E8"}">'
                    f'{"✓ " if ok else ""}{html.escape(t)}</span>' for t, ok in steps)
    st.markdown(f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin-bottom:6px">'
                f'<span style="width:42px;height:42px;border-radius:12px;background:#1E6BFF;display:flex;align-items:center;'
                f'justify-content:center;animation:hsBeat 2.4s ease-in-out infinite">{SPARK}</span>'
                f'<div><div style="font-size:19px;font-weight:800">{html.escape(title)}</div>'
                f'<div class="hs-tile-f">{html.escape(subtitle)}</div></div>'
                f'<div style="margin-left:auto;display:flex;gap:6px;flex-wrap:wrap">{chips}</div></div>', unsafe_allow_html=True)


def thinking(slot, text):
    slot.markdown(f'<p class="hs-shimmer" style="font-weight:700;font-size:16px;margin:6px 0">{html.escape(text)}</p>',
                  unsafe_allow_html=True)


def ai_helper_card(user, checks, last_hr):
    """Patient home: the AI explains the latest results in simple words and answers short questions."""
    profile = hs_store.get_profile(user["id"]) or {}
    last = checks[0] if checks else None
    key = f"{user['id']}-{last['id'] if last else 0}-{last_hr['id'] if last_hr else 0}"
    with card("ai"):
        ai_header("Your AI helper", "Explains your ECG and heart rate in simple words · not a doctor",
                  [("Read ECG result", bool(last)), ("Read heart rate", bool(last_hr)),
                   ("Explained", st.session_state.get("ai_key") == key)])
        if st.session_state.get("ai_key") != key:
            slot = st.empty()
            thinking(slot, "Thinking about your results…")
            text, source = hs_llm.explain(profile, last, last_hr)
            slot.empty()
            st.write_stream(type_out(text))
            st.session_state.update(ai_key=key, ai_text=text, ai_source=source, ai_chat=[])
        else:
            st.markdown(st.session_state.ai_text)
        for m in st.session_state.get("ai_chat", []):
            with st.chat_message(m["role"], avatar="🙂" if m["role"] == "user" else "✨"):
                st.markdown(m["content"])
        question = None
        c1, c2, c3 = st.columns(3)
        for col, q in zip((c1, c2, c3), ("Is this serious?", "What should I do today?", "Explain in Urdu")):
            if col.button(q, key=f"ask_{q}", width="stretch"):
                question = q
        with st.form("ask_ai", clear_on_submit=True, border=False):
            a, b = st.columns([5, 1], vertical_alignment="bottom")
            typed = a.text_input("Ask the AI helper", placeholder="Ask anything about your result…", label_visibility="collapsed")
            if b.form_submit_button("Send", type="primary", width="stretch") and typed.strip():
                question = typed.strip()
        if question:
            history = [{"role": "assistant", "content": st.session_state.ai_text}] + st.session_state.get("ai_chat", [])
            with st.chat_message("user", avatar="🙂"):
                st.markdown(question)
            with st.chat_message("assistant", avatar="✨"):
                slot = st.empty()
                thinking(slot, "Writing…")
                reply, source = hs_llm.answer(profile, last, last_hr, history, question)
                slot.empty()
                st.write_stream(type_out(reply))
            st.session_state.ai_chat = st.session_state.get("ai_chat", []) + [
                {"role": "user", "content": question}, {"role": "assistant", "content": reply}]
            st.session_state.ai_source = source
        source = st.session_state.get('ai_source', hs_llm.helper_name())
        why = f" (LLM not used: {hs_llm.offline_reason()})" if source == "offline helper" and hs_llm.offline_reason() else ""
        st.caption(f"Answers by: {source}{why}. The AI helper can make mistakes. It does not replace your doctor.")


def greeting():
    hour = datetime.now().hour
    return "Good morning" if hour < 12 else ("Good afternoon" if hour < 17 else "Good evening")


def result_badge(result):
    icon, bg, fg, *_ = RESULT_STYLE.get(result, RESULT_STYLE["RETAKE"])
    return f'<span class="hs-badge" style="background:{bg};color:{fg}">{result.title()}</span>'


def page_patient_home():
    user = st.session_state.user
    checks = hs_store.checks_for_patient(user["id"])
    last_hr = hs_store.latest_hr(user["id"])
    st.markdown(f'<div class="hs-kicker">{datetime.now().strftime("%A, %d %B")}</div>'
                f'<div class="hs-hero">{greeting()}, {html.escape(user["full_name"].split()[0])}</div>', unsafe_allow_html=True)

    # big card: all checks shown as equal choices (more checks can be added as more cards later)
    with st.container(key="hero"):
        st.markdown('<span class="hs-pill" style="background:#E6F7F0;color:#0E7A55"><span class="hs-dot" '
                    'style="background:#0E9F6E;animation:hsLive 1.6s infinite"></span>AI ready</span>'
                    '<h2 style="margin:12px 0 4px;font-size:30px;font-weight:800">What would you like to check today?</h2>'
                    '<p style="margin:0 0 14px;font-size:16px;color:#3A4B68">Pick a check. The AI gives a first answer '
                    'in seconds, and a doctor can see your results.</p>', unsafe_allow_html=True)
        choices = [("📷", "ECG photo", "Take a clear photo of your paper ECG with your phone camera, held sideways. "
                    "A doctor reviews the AI result.", "📷  Start an ECG check", "new"),
                   ("💓", "Heart rate", "Sit still in front of the webcam with light on your face. "
                    "About 1 minute, no wires needed.", "💓  Check my heart rate", "hr")]
        for col, (icon, title, text, label, page) in zip(st.columns(len(choices), gap="medium"), choices):
            with col:
                st.markdown(f'<div style="border:1px solid #DCE7FF;border-radius:18px;padding:16px 18px;background:#F7FAFF;'
                            f'min-height:132px;margin-bottom:10px"><div style="font-size:30px">{icon}</div>'
                            f'<div style="font-size:20px;font-weight:800;color:#0F1E3D;margin:4px 0">{title}</div>'
                            f'<div style="font-size:15px;color:#3A4B68">{text}</div></div>', unsafe_allow_html=True)
                if st.button(label, type="primary", width="stretch", key=f"home_go_{page}"):
                    st.switch_page(PAGES[page])

    # four live tiles
    reviewed = sum(1 for c in checks if c.get("review_decision"))
    week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    this_week = sum(1 for c in checks if c["created"] >= week_ago)
    per_day = [sum(1 for c in checks if c["created"][:10] <= (datetime.now() - timedelta(days=d)).strftime("%Y-%m-%d"))
               for d in range(6, -1, -1)]
    tiles = [hs_ui.tile("ECG checks", len(checks), f"+{this_week} this week", hs_ui.spark(per_day), 0.1)]
    if checks:
        _, bg, fg, bar, word, _ = RESULT_STYLE[checks[0]["result"]] if checks[0]["result"] in RESULT_STYLE else RESULT_STYLE["RETAKE"]
        anim = "hsPulseRed" if checks[0]["result"] == "ABNORMAL" else "hsPulse"
        tiles.append(hs_ui.tile("Last ECG result", f'<span style="display:inline-flex;align-items:center;gap:10px;color:{fg};font-size:24px">'
                                f'<span class="hs-dot" style="width:11px;height:11px;background:{bar};animation:{anim} 1.6s infinite"></span>{word}</span>',
                                checks[0]["created"], "", 0.18))
    else:
        tiles.append(hs_ui.tile("Last ECG result", "-", "No checks yet", "", 0.18))
    if last_hr:
        bpm = last_hr["bpm"]
        heart = (f'<span style="position:relative;display:inline-flex;align-items:center;justify-content:center;width:44px;height:44px">'
                 f'<span style="position:absolute;inset:0;border-radius:50%;background:rgba(229,72,77,.18);'
                 f'animation:hsRipple {60 / bpm:.2f}s ease-out infinite"></span>{hs_ui.heart_svg(bpm, 26)}</span>')
        tiles.append(hs_ui.tile("Heart rate (webcam)", f'<span style="display:inline-flex;align-items:center;gap:10px">{heart}{bpm}'
                                f'<span style="font-size:15px;color:#5A6B85">BPM</span></span>',
                                f'Trust {last_hr["trust"]}/100 · {last_hr["label"]}', "", 0.26))
    else:
        tiles.append(hs_ui.tile("Heart rate (webcam)", f'<span style="display:inline-flex;align-items:center;gap:10px">'
                                f'{hs_ui.heart_svg(None, 26)}-</span>', "Not measured yet", "", 0.26))
    share = reviewed / len(checks) if checks else 0
    tiles.append(hs_ui.tile("Reviewed by doctor", f'{reviewed} <span style="font-size:17px;color:#5A6B85">of {len(checks)}</span>', "",
                            f'<div style="height:8px;border-radius:8px;background:#EEF4FF;overflow:hidden"><div style="width:{share:.0%};'
                            f'height:8px;border-radius:8px;background:#1E6BFF;animation:hsGrow 1.4s ease-out .5s both"></div></div>', 0.34))
    st.markdown('<div class="hs-tiles">' + "".join(tiles) + '</div>', unsafe_allow_html=True)
    ai_helper_card(user, checks, last_hr)

    if not checks:
        st.markdown('<div class="hs-kicker" style="margin-top:18px">How it works</div>' + login_steps(), unsafe_allow_html=True)
        return
    last = checks[0]
    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        with card():
            st.markdown("**Your last check**")
            ai_focus(last, "focus_home", lambda: st.markdown(hs_ui.scan_strip(last["crop_path"]), unsafe_allow_html=True))
            p = last.get("p_abnormal")
            icon, bg, fg, bar, word, sub = RESULT_STYLE.get(last["result"], RESULT_STYLE["RETAKE"])
            if p is not None:
                shown, label = (1 - p, "normal") if last["result"] == "NORMAL" else (p, "abnormal")
                ring = hs_ui.ring(shown, bar, bg, label)
            else:
                ring = ""
            group = (f'<span style="font-size:15px;color:#33435E">Most likely group: <b style="color:#0F1E3D">'
                     f'{html.escape(last["likely_group"])}</b></span>' if last.get("likely_group") and last["result"] == "ABNORMAL" else "")
            st.markdown(f'<div style="display:flex;flex-wrap:wrap;gap:20px;align-items:center">{ring}<div style="display:flex;'
                        f'flex-direction:column;gap:8px;flex:1 1 160px"><span class="hs-badge" style="align-self:flex-start;background:{bg};'
                        f'color:{fg};font-size:13px">{word.upper()}</span>{group}<span class="hs-tile-f">{last["created"]}</span></div></div>'
                        + hs_ui.steps_html(bool(last.get("review_decision")), last.get("doctor_name")), unsafe_allow_html=True)
            pdf_button(last, key="pdf_home")
    with right:
        with card():
            next_step_box(last)
            rows = "".join(f'<div class="hs-list-row" style="animation-delay:{0.1 * k:.1f}s"><span>{c["created"]}</span>'
                           f'{result_badge(c["result"])}<span style="color:{"#0E7A55" if c.get("review_decision") else "#0A56E8"};'
                           f'font-weight:600">{"Reviewed" if c.get("review_decision") else "In review"}</span></div>'
                           for k, c in enumerate(checks[:4]))
            st.markdown('<div style="font-weight:800;margin:16px 0 8px">Recent checks</div>' + rows, unsafe_allow_html=True)
    if last_hr:
        with card():
            st.markdown("**Your last heart rate**")
            hr_card(last_hr)


def on_phone():
    """True when the app is opened in a phone or tablet browser (from the browser's User-Agent)."""
    try:
        agent = (st.context.headers.get("User-Agent") or "").lower()
    except Exception:
        return False
    return any(k in agent for k in ("android", "iphone", "ipad", "mobile"))


def page_new_check():
    user = st.session_state.user
    predictor = get_predictor()
    st.markdown('<div class="hs-kicker">NEW CHECK</div><div class="hs-hero">Check an ECG photo</div>', unsafe_allow_html=True)
    with st.expander("How to take the photo"):
        st.markdown("- Put the ECG paper flat, in good light, no flash.\n"
                    "- Hold the phone **sideways** so the whole ECG grid is in the photo.\n"
                    "- 2 or 3 photos of the same ECG give a safer answer.\n"
                    "- Turn each photo until the writing on the paper reads normally.")
    phone = on_phone()
    if phone:
        st.markdown('<div class="hs-next" style="margin-top:0"><div class="hs-next-t">On a phone</div>'
                    '<div class="hs-next-x">Tap <b>Upload</b>, then choose <b>Camera</b> (or <b>Take photo</b>) '
                    'to take the photo with your phone camera. Hold the phone sideways.</div></div>',
                    unsafe_allow_html=True)
    files = st.file_uploader("Photos of ONE paper ECG (1 to 3)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    camera = None
    # the in-app camera needs a secure (https) link on phones, so phones use their own camera app via Upload
    if not phone and st.toggle("Switch to camera"):
        camera = st.camera_input("Take a photo of the ECG paper")
    sources = [(f.name, f.getvalue()) for f in (files or [])[:3]]
    if camera is not None:
        sources.append(("camera photo", camera.getvalue()))
    if not sources:
        st.info("Upload or take a photo of a paper ECG to start.")
        return
    images, crops = [], []
    for i, (name, data) in enumerate(sources):
        raw = load_photo(io.BytesIO(data))
        default = 1 if raw.shape[0] > raw.shape[1] else 0
        turn = st.radio(f"Turn photo {i + 1} ({name}) so the writing reads normally",
                        ["0°", "90° right", "180°", "90° left"], index=default, horizontal=True, key=f"turn{i}")
        img = load_photo(io.BytesIO(data), {"0°": 0, "90° right": 90, "180°": 180, "90° left": 270}[turn])
        crop, found, problem = photo_check(img)
        c1, c2 = st.columns(2)
        c1.image(img, caption="Your photo", width="stretch")
        c2.image(crop, caption="ECG grid the AI will read" if found else
                 ("ECG lines not clear (blurry photo)" if problem == "blurry" else "Not an ECG photo / grid not found"), width="stretch")
        images.append(img)
        crops.append(crop)
    if st.button("🫀  Check ECG", type="primary", width="stretch"):
        with st.spinner("Reading the ECG..."):
            results = [predictor.predict_photo(img) for img in images]
            decision = predictor.decide(results)
        st.session_state.last_decision = decision
        if decision["result"] != "RETAKE":
            best = int(np.argmax([r["grid_found"] for r in results]))
            st.session_state.last_check_id = hs_store.save_check(user["id"], decision, images[best], crops[best], MODEL_NAME)
        else:
            st.session_state.last_check_id = None
    decision = st.session_state.get("last_decision")
    if decision:
        with card():
            result_card(decision["result"], decision.get("p_abnormal"), None, decision.get("likely_group"))
            st.write(decision.get("message", ""))
            if "groups" in decision:
                group_chart(decision["groups"])
                st.caption("Groups learned from the Mendeley dataset: Normal, Myocardial Infarction (heart attack), "
                           "Abnormal Heartbeat, History of MI. A guide only, not a diagnosis.")
            if st.session_state.get("last_check_id"):
                saved = hs_store.get_check(st.session_state.last_check_id)
                ai_focus(saved, f"focus_new_{saved['id']}")
                next_step_box(saved)
                st.success("Saved to your results. A doctor can now review it.")
                pdf_button(saved, key="pdf_new")


def page_my_results():
    user = st.session_state.user
    st.markdown('<div class="hs-kicker">HISTORY</div><div class="hs-hero">My results</div>', unsafe_allow_html=True)
    checks = hs_store.checks_for_patient(user["id"])
    hrs = hs_store.hr_checks_for_patient(user["id"])
    tab_ecg, tab_hr = st.tabs([f"ECG checks ({len(checks)})", f"Heart-rate checks ({len(hrs)})"])
    with tab_ecg:
        if not checks:
            st.info("No ECG checks yet.")
        for ch in checks:
            with card():
                c1, c2 = st.columns([2, 1])
                with c1:
                    result_card(ch["result"], ch.get("p_abnormal"), ch["created"], ch.get("likely_group"))
                    next_step_box(ch)
                with c2:
                    st.image(ch["crop_path"], width="stretch")
                    pdf_button(ch, key=f"pdf_{ch['id']}")
    with tab_hr:
        if not hrs:
            st.info("No heart-rate checks yet.")
        for hr in hrs:
            with card():
                hr_card(hr)


def page_profile():
    user = st.session_state.user
    prof = hs_store.get_profile(user["id"]) or {}
    st.markdown('<div class="hs-kicker">PROFILE</div><div class="hs-hero">My profile</div>', unsafe_allow_html=True)
    with card():
        with st.form("profile"):
            name = st.text_input("Full name", prof.get("full_name") or "")
            c1, c2 = st.columns(2)
            age = c1.number_input("Age", 1, 120, int(prof.get("age") or 30))
            sexes = ["Female", "Male", "Other"]
            sex = c2.selectbox("Sex", sexes, index=sexes.index(prof["sex"]) if prof.get("sex") in sexes else 0)
            phone = st.text_input("Phone", prof.get("phone") or "")
            notes = st.text_area("City, known health problems, note for the doctor", prof.get("notes") or "")
            if st.form_submit_button("Save profile", type="primary", width="stretch"):
                hs_store.update_profile(user["id"], name, age, sex, phone, notes)
                st.session_state.user["full_name"] = name.strip()
                st.success("Profile saved.")
        st.caption(f"Login: {prof.get('username')} · member since {prof.get('created')}")
        face_date = hs_store.face_code_date(user["id"])
        st.caption(f"Face code for heart-rate checks: saved on {face_date} (only your doctor can reset it)" if face_date
                   else "Face code for heart-rate checks: not saved yet (it is saved at your first good heart-rate check)")


# ------------------------------------------------------------------ doctor pages
AVATAR = {"ABNORMAL": ("#FDECEC", "#B4232A"), "NOT SURE": ("#FFF4DC", "#8A5300"), "NORMAL": ("#E1F5EC", "#0E7A55")}


def initials(name):
    parts = [w for w in name.replace("Dr.", "").split() if w]
    return "".join(w[0] for w in parts[:2]).upper()


def daily_counts(checks, test=lambda c: True, days=7):
    out = []
    for d in range(days - 1, -1, -1):
        day = (datetime.now() - timedelta(days=d)).strftime("%Y-%m-%d")
        out.append(sum(1 for c in checks if c["created"][:10] == day and test(c)))
    return out


def page_doctor_dashboard():
    user = st.session_state.user
    checks = hs_store.all_checks()
    waiting = [c for c in checks if not c.get("review_decision")]
    order = {"ABNORMAL": 0, "NOT SURE": 1, "NORMAL": 2}
    queue = sorted(waiting, key=lambda c: (order.get(c["result"], 3), -c["id"]))

    # a short pop-up for a new abnormal check (once per log-in)
    if queue and queue[0]["result"] != "NORMAL" and st.session_state.get("toasted") != queue[0]["id"]:
        st.session_state.toasted = queue[0]["id"]
        st.toast(f"Check waiting: {queue[0]['patient_name']} · {queue[0]['result'].title()}", icon="🫀")

    with st.container(key="dochead"):
        a, b = st.columns([2, 1], vertical_alignment="center")
        a.markdown(hs_ui.live_pill("LIVE · updates as patients send checks")
                   + f'<div class="hs-hero" style="margin-top:6px">Hello, {html.escape(user["full_name"])} {hs_ui.STETHOSCOPE}</div>'
                   + f'<p style="margin:0;color:#4F6180;font-size:15px">{len(waiting)} check{"s" if len(waiting) != 1 else ""} '
                   f'waiting for you. Abnormal ones are at the top.</p>', unsafe_allow_html=True)
        b.markdown(hs_ui.live_line(), unsafe_allow_html=True)

    is_ab = lambda c: c["result"] == "ABNORMAL"
    is_ns = lambda c: c["result"] == "NOT SURE"
    tiles = [
        hs_ui.tile("All checks", len(checks), f"from {len({c['user_id'] for c in checks})} patients", hs_ui.spark(daily_counts(checks)), 0.05),
        hs_ui.tile('<span style="color:#E0ECFF">Waiting for review</span>', f'<span style="color:#fff">{len(waiting)}</span>',
                   "", hs_ui.spark(daily_counts(waiting), "#FFFFFF", 0.7), 0.1, beam=True, bg="#1E6BFF"),
        hs_ui.tile('<span style="display:inline-flex;align-items:center;gap:8px"><span class="hs-dot" style="background:#E5484D"></span>Abnormal</span>',
                   f'<span style="color:#C4282E">{sum(map(is_ab, checks))}</span>', "AI found signs of a problem",
                   hs_ui.spark(daily_counts(checks, is_ab), "#E5484D", 0.8), 0.15),
        hs_ui.tile('<span style="display:inline-flex;align-items:center;gap:8px"><span class="hs-dot" style="background:#F0A01E"></span>Not sure</span>',
                   f'<span style="color:#8A5300">{sum(map(is_ns, checks))}</span>', "AI asks for a doctor",
                   hs_ui.spark(daily_counts(checks, is_ns), "#F0A01E", 0.9), 0.2),
    ]
    st.markdown('<div class="hs-tiles">' + "".join(tiles) + '</div>', unsafe_allow_html=True)

    with card():
        st.markdown('<div style="font-size:19px;font-weight:800">Checks to review first</div>'
                    '<div class="hs-tile-f">Abnormal and not sure first, then the newest</div>', unsafe_allow_html=True)
        counts = {k: sum(1 for c in queue if c["result"] == k) for k in order}
        options = [f"All ({len(queue)})", f"Abnormal ({counts['ABNORMAL']})", f"Not sure ({counts['NOT SURE']})", f"Normal ({counts['NORMAL']})"]
        pick = st.pills("Filter", options, default=options[0], label_visibility="collapsed", key="doc_filter") or options[0]
        want = {1: "ABNORMAL", 2: "NOT SURE", 3: "NORMAL"}.get(options.index(pick))
        rows = [c for c in queue if want is None or c["result"] == want]
        if not rows:
            st.write("Nothing waiting here. 🎉")
        for k, ch in enumerate(rows[:10]):
            bg, fg = AVATAR.get(ch["result"], ("#EEF4FF", "#0A56E8"))
            hr = hs_store.latest_hr(ch["user_id"])
            beat = (f'<span style="display:inline-flex;align-items:center;gap:4px;font-size:12px;color:#5A6B85">'
                    f'{hs_ui.heart_svg(hr["bpm"], 12)}{hr["bpm"]} BPM</span>') if hr else ""
            a, b, c, d, e = st.columns([2.2, 1.4, 1.7, 1.3, 0.9], vertical_alignment="center")
            a.markdown(f'<div style="display:flex;align-items:center;gap:10px;animation:hsFeed .45s ease-out {0.06 * k:.2f}s both">'
                       f'<span class="hs-avatar" style="background:{bg};color:{fg}">{initials(ch["patient_name"])}</span>'
                       f'<span style="display:flex;flex-direction:column"><b>{html.escape(ch["patient_name"])}</b>{beat}</span></div>',
                       unsafe_allow_html=True)
            p = ch.get("p_abnormal")
            pct = "" if p is None else f" {(1 - p if ch['result'] == 'NORMAL' else p):.0%}"
            b.markdown(f'<span class="hs-badge" style="background:{bg};color:{fg}">{ch["result"].title()}{pct}</span>',
                       unsafe_allow_html=True)
            c.markdown(f'<span style="font-size:14px">{html.escape(ch.get("likely_group") or "—") if ch["result"] == "ABNORMAL" else "—"}</span>',
                       unsafe_allow_html=True)
            d.markdown(f'<span style="font-size:14px;color:#5A6B85">{ch["created"]}</span>', unsafe_allow_html=True)
            if e.button("Review", key=f"rev_{ch['id']}", type="primary" if k == 0 else "secondary", width="stretch"):
                st.session_state.review_id = ch["id"]
                st.switch_page(PAGES["review"])

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with card():
            st.markdown("**Checks this week**")
            days = [(datetime.now() - timedelta(days=d)) for d in range(6, -1, -1)]
            df = pd.DataFrame({"Day": [d.strftime("%a") for d in days], "Checks": daily_counts(checks),
                               "Today": [d == days[-1] for d in days]})
            chart = alt.Chart(df).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, size=26).encode(
                x=alt.X("Day:N", sort=None, title=None, axis=alt.Axis(labelColor="#5A6B85", ticks=False, domainColor="#E3ECF8", labelAngle=0)),
                y=alt.Y("Checks:Q", title=None, axis=alt.Axis(labelColor="#5A6B85", gridColor="#EEF2F8", domain=False, ticks=False, tickMinStep=1)),
                color=alt.condition("datum.Today", alt.value("#1E6BFF"), alt.value("#BFD6FF")))
            st.altair_chart(chart.properties(height=200, background="transparent").configure_view(strokeWidth=0), width="stretch")
    with c2:
        with card():
            st.markdown("**Results split**")
            st.markdown(hs_ui.split_bars([
                ("Normal", sum(c["result"] == "NORMAL" for c in checks), "#12A37A", "#E1F5EC"),
                ("Abnormal", sum(map(is_ab, checks)), "#E5484D", "#FDECEC"),
                ("Not sure", sum(map(is_ns, checks)), "#F0A01E", "#FFF4DC")]), unsafe_allow_html=True)
    with c3:
        with card():
            events = []
            for ch in checks[:8]:
                colour = RESULT_STYLE.get(ch["result"], RESULT_STYLE["RETAKE"])[3]
                events.append((ch["created"], colour, f'<b>{html.escape(ch["patient_name"])}</b> sent an ECG · {ch["result"].title()}'))
                if ch.get("review_time"):
                    events.append((ch["review_time"], "#1E6BFF", f'{html.escape(ch.get("doctor_name") or "A doctor")} reviewed '
                                                              f'<b>{html.escape(ch["patient_name"])}</b> · {html.escape(ch["review_decision"])}'))
            for h in hs_store.all_hr_checks()[:5]:
                events.append((h["created"], "#E5484D", f'<b>{html.escape(h["patient_name"])}</b> measured heart rate · '
                                                       f'{h["bpm"] if h["bpm"] else "retake"}{" BPM" if h["bpm"] else ""}'))
            events.sort(key=lambda e: e[0], reverse=True)
            feed = "".join(f'<li style="animation-delay:{0.9 + 0.25 * k:.2f}s"><span class="hs-dot" style="margin-top:5px;background:{c}"></span>'
                           f'<span>{t}<br><small>{w}</small></span></li>' for k, (w, c, t) in enumerate(events[:5]))
            st.markdown('<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px">'
                        '<b>Live activity</b>' + hs_ui.live_pill("LIVE") + '</div>'
                        + (f'<ul class="hs-feed">{feed}</ul>' if feed else '<span class="hs-tile-f">Nothing yet.</span>'),
                        unsafe_allow_html=True)


def page_doctor_review():
    user = st.session_state.user
    checks = hs_store.all_checks()
    st.markdown('<div class="hs-kicker">REVIEW</div><div class="hs-hero">Review an ECG check</div>', unsafe_allow_html=True)
    if not checks:
        st.info("No ECG checks yet.")
        return
    labels = {c["id"]: f"#{c['id']} · {c['patient_name']} · {c['created']} · {c['result'].title()}"
              + (" · reviewed" if c.get("review_decision") else "") for c in checks}
    ids = list(labels)
    start = ids.index(st.session_state.review_id) if st.session_state.get("review_id") in ids else 0
    cid = st.selectbox("ECG check", ids, index=start, format_func=lambda i: labels[i])
    ch = hs_store.get_check(cid)
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        with card():
            st.image(ch["photo_path"], caption="Patient's photo", width="stretch")
            ai_focus(ch, f"focus_rev_{cid}", lambda: st.image(ch["crop_path"], caption="ECG grid the AI read", width="stretch"))
    with c2:
        with card():
            st.markdown(f"**{ch['patient_name']}** · age {ch.get('age') or '-'} · {ch.get('sex') or '-'}")
            if ch.get("patient_notes"):
                st.caption(ch["patient_notes"])
            hr = hs_store.latest_hr(ch["user_id"])
            if hr:
                st.markdown(f"💓 **Latest heart rate:** {hr['bpm']} BPM · trust {hr['trust']}/100 ({hr['label']}) · "
                            f"{hr['band']} · {hr['created']}")
            result_card(ch["result"], ch.get("p_abnormal"), ch["created"], ch.get("likely_group"))
            if ch.get("groups"):
                group_chart(ch["groups"])
        with card(f"aisum_{cid}"):
            done = st.session_state.get(f"ai_sum_{cid}")
            ai_header(f"AI summary · {ch['patient_name']}", "Draft from the ECG result, heart rate and profile · you decide",
                      [("Ready", True)] if done else [])
            if done:
                st.markdown(done[0])
                st.caption(f"Written by: {done[1]}. Check it before you use it.")
            elif st.button("✨  Write AI summary", key=f"ai_sum_btn_{cid}", width="stretch"):
                slot = st.empty()
                thinking(slot, "Reading the check and writing a summary…")
                text, source = hs_llm.doctor_summary(ch, hs_store.latest_hr(ch["user_id"]))
                slot.empty()
                st.write_stream(type_out(text))
                st.session_state[f"ai_sum_{cid}"] = (text, source)
                st.caption(f"Written by: {source}. Check it before you use it.")
        with card():
            with st.form(f"review_{cid}"):
                current = ch.get("review_decision")
                decision = st.radio("Your decision", REVIEW_CHOICES,
                                    index=REVIEW_CHOICES.index(current) if current in REVIEW_CHOICES else 0)
                note = st.text_area("Note for the patient", ch.get("review_note") or "")
                if st.form_submit_button("Save review", type="primary", width="stretch"):
                    hs_store.save_review(cid, user["id"], decision, note)
                    st.session_state.review_saved = cid
                    st.rerun()
            if st.session_state.get("review_saved") == cid:
                st.success(f"Review saved for {ch['patient_name']}. The patient can see it now.")
            pdf_button(ch, key=f"pdf_doc_{cid}")


def page_doctor_patients():
    st.markdown('<div class="hs-kicker">PATIENTS</div><div class="hs-hero">Patient profiles</div>', unsafe_allow_html=True)
    patients = hs_store.all_patients()
    if not patients:
        st.info("No patients yet.")
        return
    df = pd.DataFrame(patients)[["full_name", "age", "sex", "phone", "notes", "n_checks", "last_result", "last_bpm"]]
    df.columns = ["Name", "Age", "Sex", "Phone", "Notes", "ECG checks", "Last result", "Last heart rate"]
    df["Last heart rate"] = df["Last heart rate"].map(lambda b: f"{int(b)} BPM" if pd.notna(b) else "-")
    df["Last result"] = df["Last result"].map(lambda r: RESULT_LABEL.get(r, "No checks yet"))
    colour = {v: RESULT_STYLE[k][3] for k, v in RESULT_LABEL.items()}
    styled = df.style.map(lambda v: f"color: {colour.get(v, '#5A6B85')}; font-weight: 700", subset=["Last result"])
    st.dataframe(styled, hide_index=True, width="stretch")
    pick = st.selectbox("Open a patient", [p["id"] for p in patients],
                        format_func=lambda i: next(p["full_name"] for p in patients if p["id"] == i))
    face_date = hs_store.face_code_date(pick)
    f1, f2 = st.columns([3, 1], vertical_alignment="center")
    f1.markdown(f"🙂 **Face code** (heart-rate checks only work for this patient): "
                + (f"saved on {face_date}" if face_date else "not saved yet"))
    if face_date and f2.button("Reset face code", key=f"reset_face_{pick}", width="stretch"):
        hs_store.reset_face_code(pick)
        st.success("Face code removed. The patient's next good heart-rate check will save a new one.")
        st.rerun()
    for hr in hs_store.hr_checks_for_patient(pick)[:3]:
        with card():
            hr_card(hr)
    for ch in hs_store.checks_for_patient(pick):
        with card():
            a, b = st.columns([2, 1])
            with a:
                result_card(ch["result"], ch.get("p_abnormal"), ch["created"], ch.get("likely_group"))
                st.caption(review_badge(ch))
            with b:
                st.image(ch["crop_path"], width="stretch")


def page_about():
    st.markdown('<div class="hs-kicker">ABOUT</div><div class="hs-hero">About the AI</div>', unsafe_allow_html=True)
    with card():
        st.markdown(
            f"- **Model:** {MODEL_NAME}. EfficientNet-B0, 5 models averaged, every photo checked 5 times (TTA).\n"
            "- **Trained on:** Mendeley ECG images (Pakistan), PTB-XL, ECG-Image-Database, PMcardio phone photos, "
            "and our own phone photos of 40 printed ECGs taken with 4 phones.\n"
            "- **Final test** on 80 of our own phone photos (20 printed ECGs x 4 phones) that the AI never saw: "
            "59 of 60 abnormal and 17 of 20 normal photos right (AUC 0.99); heart-problem group right for 57 of 60.\n"
            "- **Answers:** Normal, Abnormal, Not sure (the AI is close to its line: show a doctor), "
            "Retake (not an ECG photo, no grid found, or the ECG lines are not clear).\n"
            "- **Heart rate (webcam):** hr_module by our team. The camera reads tiny colour changes in the skin "
            "of the forehead and cheeks (POS method), 20 s warm-up then a 30 s check, with a trust score 0-100.\n"
            "- A screening aid made by a student team (FAST NUCES Karachi, CS-FYP-1074). **Not a diagnosis.**")


# ------------------------------------------------------------------ navigation
get_predictor()
if "user" not in st.session_state:
    st.markdown(hs_ui.NO_SIDEBAR_CSS, unsafe_allow_html=True)
    st.navigation([st.Page(page_login, title="Log in", icon="🫀")], position="hidden").run()
    st.stop()

user = st.session_state.user
if user["role"] == "doctor":
    PAGES = {"dash": st.Page(page_doctor_dashboard, title="Dashboard", icon="🩺", default=True),
             "review": st.Page(page_doctor_review, title="Review checks", icon="📝"),
             "patients": st.Page(page_doctor_patients, title="Patients", icon="👥"),
             "about": st.Page(page_about, title="About the AI", icon="ℹ️")}
else:
    PAGES = {"home": st.Page(page_patient_home, title="Home", icon="🏠", default=True),
             "new": st.Page(page_new_check, title="New ECG check", icon="📷"),
             "hr": st.Page(page_hr_check, title="Heart rate check", icon="💓"),
             "results": st.Page(page_my_results, title="My results", icon="📈"),
             "profile": st.Page(page_profile, title="My profile", icon="👤"),
             "about": st.Page(page_about, title="About the AI", icon="ℹ️")}
st.markdown(hs_ui.SIDEBAR_CSS.get(user["role"], hs_ui.SIDEBAR_CSS["patient"]) + hs_ui.SIDEBAR_COMMON, unsafe_allow_html=True)
with st.sidebar:
    with st.container(key="sidebrand"):          # placed at the top of the menu by the style in hs_ui.py
        st.markdown(hs_ui.brand_html(dark=True), unsafe_allow_html=True)
    st.markdown(f"**{user['full_name']}** · {user['role']}")
nav = st.navigation(list(PAGES.values()))


def log_out():
    for k in ["user", "last_decision", "last_check_id", "review_id", "review_saved", "hr_go", "hr_saved", "toasted", "doc_filter",
              "ai_key", "ai_text", "ai_source", "ai_chat"]:
        st.session_state.pop(k, None)


with st.sidebar:
    st.button("Log out", width="stretch", on_click=log_out, key="logout_side")
nav.run()
