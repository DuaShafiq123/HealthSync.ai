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
import sys
import time

import html
import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import hs_report
import hs_store
from ecg_predict import ECGPredictor, load_photo, photo_check

# Heart-rate module (Abeera, hr_module/hr_engine.py) is used as it is: this app only calls it.
HR_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hr_module")
sys.path.insert(0, HR_DIR)
try:
    from hr_engine import HeartRateEngine, Measurement
    HR_READY = True
except Exception as hr_error:          # hr_module missing: the ECG part still works
    HR_READY, HR_ERROR = False, str(hr_error)
HR_DURATION = 30                       # seconds of the guided check, after the first steady reading
HR_WAIT_LIMIT = 75                     # give up if no steady reading after this many seconds

APP_NAME = "HealthSync"
MODEL_NAME = "Part H3 + TTA (D36)"

st.set_page_config(page_title=f"{APP_NAME} - ECG photo check", page_icon="🫀", layout="wide",
                   initial_sidebar_state="auto")   # auto: menu open on a laptop, closed on a phone (open it with »)

# ------------------------------------------------------------------ Glass Teal style
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select { font-family: 'Figtree', system-ui, sans-serif !important; }
.stApp {
  background-color: #0F5257;
  background-image:
    linear-gradient(rgba(255,255,255,0.09) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.09) 1px, transparent 1px),
    linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px);
  background-size: 110px 110px, 110px 110px, 22px 22px, 22px 22px;
  background-attachment: fixed;
  color: #FFFFFF;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: rgba(10,40,44,0.72); backdrop-filter: blur(22px); border-right: 1px solid rgba(255,255,255,0.18); }
[data-testid="stSidebar"] * { color: #FFFFFF !important; }
h1, h2, h3, h4, p, label, span, li, .stMarkdown { color: #FFFFFF; }
.stCaption, [data-testid="stCaptionContainer"] { color: #E3FAF8 !important; }
[class*="st-key-card_"] {
  background: rgba(255,255,255,0.14) !important; border: 1px solid rgba(255,255,255,0.32) !important;
  border-radius: 26px !important; backdrop-filter: blur(22px); padding: 20px 22px !important;
}
[data-testid="stForm"] { border: none !important; padding: 0 !important; }
#MainMenu, [data-testid="stMainMenu"], [data-testid="stToolbarActions"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stToolbar"] { background: transparent !important; }  /* kept: it holds the button that opens the menu again */
[data-testid="InputInstructions"] { display: none !important; }
[data-testid="stPageLink"] a { background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.3);
  border-radius: 14px; padding: 8px 6px; justify-content: center; white-space: nowrap; }
[data-testid="stPageLink"] a p { font-size: 14px; font-weight: 700; }
.st-key-logout_top button { min-height: 42px; }
[data-testid="stPageLink"] a[aria-current="page"], [data-testid="stPageLink-NavLink"][aria-current="page"] { background: #FFFFFF; }
[data-testid="stPageLink"] a[aria-current="page"] p, [data-testid="stPageLink"] a[aria-current="page"] span { color: #0F5257 !important; font-weight: 800; }
[data-testid="stSidebar"][aria-expanded="true"] { min-width: 250px !important; max-width: 250px !important; }
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] * { visibility: visible !important; opacity: 1 !important; }
[data-testid="stSidebarCollapseButton"] button { background: rgba(255,255,255,0.16) !important; border-radius: 10px !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button {
  background: #FFFFFF !important; color: #0F5257 !important; border-radius: 12px !important;
  width: 44px !important; height: 44px !important; box-shadow: 0 4px 14px rgba(0,0,0,0.25) !important; }
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button * { color: #0F5257 !important; fill: #0F5257 !important; }
[data-testid="stSidebarNav"] a { border-radius: 14px; padding: 10px 12px; margin: 3px 0; }
[data-testid="stSidebarNav"] a:hover { background: rgba(255,255,255,0.14); }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #FFFFFF; }
[data-testid="stSidebarNav"] a[aria-current="page"] * { color: #0F5257 !important; font-weight: 800; }
[data-testid="stSidebarNav"] a span { font-size: 15px; font-weight: 700; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  background: #FFFFFF; color: #0F5257 !important; border: none; border-radius: 16px; font-weight: 800; min-height: 48px;
}
.stButton > button p, .stDownloadButton > button p, [data-testid="stFormSubmitButton"] > button p { color: #0F5257 !important; }
.stButton > button:hover, .stDownloadButton > button:hover { background: #E3FAF8; color: #0F5257; }
.stTextInput input, .stNumberInput input, .stTextArea textarea, [data-baseweb="select"] > div {
  background: rgba(255,255,255,0.92) !important; color: #0F5257 !important; border-radius: 12px !important;
}
[data-testid="stTextInputRootElement"] { background: rgba(255,255,255,0.92) !important; border-radius: 12px !important; border-color: transparent !important; }
[data-testid="stTextInputRootElement"] input, [data-testid="stTextInputRootElement"] > div { background: transparent !important; }
[data-testid="stTextInputRootElement"] button { background: transparent !important; }
[data-testid="stTextInputRootElement"] button, [data-testid="stTextInputRootElement"] button * { color: #0F5257 !important; fill: #0F5257 !important; opacity: 1 !important; }
input::-ms-reveal, input::-ms-clear { display: none !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: #0F5257 !important; font-weight: 700; }
@media (max-width: 640px) {   /* phones: room at the top for the white menu button */
  .block-container, [data-testid="stMainBlockContainer"] { padding-top: 4.2rem !important; }
}
[data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,0.12); border: 1px dashed rgba(255,255,255,0.5); border-radius: 20px; }
[data-testid="stMetric"] { background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.32); border-radius: 22px; padding: 14px 18px; }
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] p { color: #FFFFFF !important; }
.stTabs [data-baseweb="tab"] p { color: #E3FAF8; font-weight: 700; }
.stTabs [aria-selected="true"] p { color: #FFFFFF; }
.hs-hero { font-size: 44px; margin-bottom: 8px !important; color: #FFFFFF; font-weight: 800; line-height: 1.05; letter-spacing: -0.02em; margin: 0; }
.hs-kicker { margin-bottom: 6px; font-size: 13px; font-weight: 700; color: #E3FAF8; letter-spacing: 0.06em; }
.hs-pill { display: inline-block; padding: 4px 12px; border-radius: 999px; background: rgba(255,255,255,0.22); font-size: 12px; font-weight: 700; }
.hs-result { display: flex; align-items: center; gap: 16px; margin-bottom: 10px; }
.hs-icon { width: 58px; height: 58px; border-radius: 18px; display: flex; align-items: center; justify-content: center; font-size: 30px; font-weight: 800; flex-shrink: 0; }
.hs-big { font-size: 42px; font-weight: 800; line-height: 1; letter-spacing: -0.02em; }
.hs-sub { font-size: 15px; color: #E3FAF8; }
.hs-bar { display: flex; gap: 3px; margin: 14px 0 6px; }
.hs-bar span { flex: 1; height: 10px; border-radius: 3px; background: rgba(255,255,255,0.22); }
.hs-row { display: flex; justify-content: space-between; font-size: 13px; }
.hs-next { margin-top: 14px; padding: 14px 16px; border-radius: 16px; background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.28); }
.hs-next-t { font-size: 12px; font-weight: 800; letter-spacing: 0.06em; color: #E3FAF8; text-transform: uppercase; margin-bottom: 4px; }
.hs-next-x { font-size: 16px; font-weight: 700; color: #FFFFFF; line-height: 1.4; }
.hs-doc { margin-top: 8px; font-size: 14px; color: #E3FAF8; }
.hs-doc-note { margin-top: 4px; font-size: 15px; color: #FFFFFF; font-style: italic; }
.hs-emergency { margin-top: 10px; padding: 8px 12px; border-radius: 12px; background: rgba(229,72,77,0.38); border: 1px solid #E5484D; color: #FFFFFF; font-size: 14px; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

ECG_LINE = ('<svg width="100%" height="54" viewBox="0 0 306 56" preserveAspectRatio="none" fill="none">'
            '<path d="M0 34h34l6-9 6 9h9l5 7 7-37 7 45 6-15h40l6-9 6 9h9l5 7 7-37 7 45 6-15h40l6-9 6 9h9l5 7 7-37 7 45 6-15h4" '
            'stroke="#FFFFFF" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>')

RESULT_STYLE = {
    "NORMAL": ("✓", "rgba(74,222,128,0.18)", "#86EFAC", "#4ADE80", "Normal", "No clear sign of a problem was found"),
    "ABNORMAL": ("!", "rgba(229,72,77,0.22)", "#FECACA", "#E5484D", "Abnormal", "Signs of a possible heart problem"),
    "NOT SURE": ("?", "rgba(242,184,128,0.25)", "#FDE0C2", "#F2B880", "Not sure", "The AI is not sure about this ECG"),
    "RETAKE": ("↻", "rgba(255,255,255,0.18)", "#FFFFFF", "#FFFFFF", "Retake", "A new, clear photo of the ECG paper is needed"),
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
        parts.append(f'<div class="hs-row"><b>{left}</b><span style="color:#E3FAF8">{right}</span></div>')
    st.markdown("".join(parts), unsafe_allow_html=True)


def group_chart(groups):
    """Vertical bars, fixed 0-100% axis, the percentage written above each bar."""
    df = pd.DataFrame({"Group": list(groups.keys()), "Chance": list(groups.values())})
    base = alt.Chart(df).encode(
        x=alt.X("Group:N", sort=None, title=None,
                axis=alt.Axis(labelColor="#FFFFFF", labelFontSize=13, labelAngle=0, labelLimit=200,
                              labelExpr="length(datum.label) > 14 ? split(datum.label, ' ') : datum.label", ticks=False, domainColor="rgba(255,255,255,0.4)")),
        y=alt.Y("Chance:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1], labelColor="#E3FAF8",
                              gridColor="rgba(255,255,255,0.15)", domain=False, ticks=False)))
    chart = (base.mark_bar(color="#FFFFFF", cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=46) +
             base.mark_text(baseline="bottom", dy=-6, color="#FFFFFF", fontWeight="bold", fontSize=13)
             .encode(text=alt.Text("Chance:Q", format=".0%")))
    st.altair_chart(chart.properties(height=260, background="transparent").configure_view(strokeWidth=0), width="stretch")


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
HR_COLOUR = {"Good": "#4ADE80", "OK": "#F2B880", "Poor": "#E5484D"}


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
        pill + f'<div class="hs-result"><span class="hs-icon" style="background:rgba(229,72,77,0.22);color:#FECACA">♥</span>'
        f'<div><div class="hs-big">{big}</div><div class="hs-sub">{html.escape(sub or "")}</div></div></div>'
        f'<div class="hs-bar">{bars}</div>'
        f'<div class="hs-row"><b>Trust score: {trust}/100 ({html.escape(hr.get("label") or "-")})</b>'
        f'<span style="color:#E3FAF8">{html.escape(hr.get("verdict") or "")}</span></div>'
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
    return (f'<div class="hs-next" style="margin-top:0"><div class="hs-next-t">{html.escape(phase)}</div>'
            f'<div class="hs-big">{bpm}</div>'
            f'<div class="hs-doc">Trust now: <b style="color:{colour}">{res.quality}/100 ({res.label})</b>'
            f' · {int(waited)} s</div>{tip}</div>')


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    return cap


def run_hr_check(cam_index, picture_slot, status_slot, bar_slot):
    """Reads the laptop webcam, shows it live, and returns the final report (dict) or an error text.
    Steps (all from hr_engine): find the face, settle 3 s, warm up 20 s, then a 30 s guided check."""
    cap = open_camera(cam_index)
    if not cap.isOpened():
        return None, "The camera could not be opened. Close other apps that use the camera and try again."
    engine, meas, start, shown = HeartRateEngine(), None, time.time(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if meas is not None and meas.readings:      # enough was measured: give the result anyway
                    return meas.final(), ""
                return None, "The camera stopped sending pictures. Please try again."
            now = time.time()
            res = engine.process(frame, now)
            if meas is None and res.bpm is not None:
                meas = Measurement(duration=HR_DURATION, now=now)
            if meas is not None:
                meas.add(res, now)
                if meas.done:
                    return meas.final(), ""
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
                    "- About **20 seconds** to warm up, then a **30 second** check. You get one heart rate and a trust score.\n"
                    "- No video or face picture is saved, only the result.")
    cam = st.number_input("Camera number (0 = built-in webcam)", 0, 5, 0, key="hr_cam")
    go = st.session_state.pop("hr_go", False)
    if not go:
        def start():
            st.session_state.hr_go = True
            st.session_state.pop("hr_saved", None)
        st.button("💓  Start heart-rate check", width="stretch", on_click=start)
        saved = st.session_state.get("hr_saved")
        if saved:
            with card():
                st.markdown("**Your heart-rate result**")
                hr_card(saved)
                st.success("Saved to your results. Your doctor can see it.")
        return
    st.button("■  Stop", width="stretch", key="hr_stop")       # any click restarts the page, which stops the camera
    with card():
        left, right = st.columns([1.5, 1], gap="large")
        picture_slot = left.empty()
        status_slot = right.empty()
        bar_slot = right.empty()
        picture_slot.info("Opening the camera...")
        report, error = run_hr_check(int(cam), picture_slot, status_slot, bar_slot)
    if error:
        st.error(error)
        return
    hr_id = hs_store.save_hr_check(user["id"], report)
    st.session_state.hr_saved = next(h for h in hs_store.hr_checks_for_patient(user["id"]) if h["id"] == hr_id)
    st.rerun()


def hr_line(user_id):
    """Short text of a patient's latest reliable heart rate, for doctor lists."""
    hr = hs_store.latest_hr(user_id)
    return f"💓 {hr['bpm']} BPM" if hr else ""


# ------------------------------------------------------------------ login / sign up
# Look (option C): ECG paper grid on every page (in the main style), a peach heartbeat line, and the 3 steps.
STEPS_STYLE = """<style>
.hs-steps { display: flex; align-items: stretch; gap: 10px; margin: 22px 0 6px; }
.hs-step { flex: 1; background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.3); border-radius: 18px;
  padding: 14px 10px; text-align: center; backdrop-filter: blur(10px); }
.hs-step svg { width: 30px; height: 30px; }
.hs-step-n { font-size: 11px; font-weight: 800; letter-spacing: 0.06em; color: #F2B880; margin-top: 6px; }
.hs-step-t { font-size: 14px; font-weight: 700; color: #FFFFFF; line-height: 1.25; }
.hs-arrow { display: flex; align-items: center; color: #CFE7E6; font-size: 20px; }
</style>"""
ECG_LINE_PEACH = ECG_LINE.replace('stroke="#FFFFFF" stroke-width="2.2"', 'stroke="#F2B880" stroke-width="2.6"')
_ICON = ('<svg viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round" '
         'stroke-linejoin="round">{}</svg>')
STEP_ICONS = {
    "camera": _ICON.format('<path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/>'
                           '<circle cx="12" cy="13" r="3.5"/>'),
    "heart": _ICON.format('<path d="M19.5 12.6 12 20l-7.5-7.4A5 5 0 0 1 12 6a5 5 0 0 1 7.5 6.6z"/>'
                          '<path d="M3.5 12.5h4l1.5-2.5 2.5 5 1.5-2.5h7"/>'),
    "stethoscope": _ICON.format('<path d="M6 4H5a1 1 0 0 0-1 1v4a5 5 0 0 0 10 0V5a1 1 0 0 0-1-1h-1"/>'
                                '<path d="M9 14v1a5 5 0 0 0 10 0v-2"/><circle cx="19" cy="11" r="2"/>'),
}


def login_steps():
    steps = [("camera", "1", "Photo of your ECG"), ("heart", "2", "AI reads it in seconds"),
             ("stethoscope", "3", "A doctor reviews it")]
    parts = ['<div class="hs-steps">']
    for i, (icon, n, text) in enumerate(steps):
        if i:
            parts.append('<div class="hs-arrow">&rarr;</div>')
        parts.append(f'<div class="hs-step">{STEP_ICONS[icon]}<div class="hs-step-n">STEP {n}</div>'
                     f'<div class="hs-step-t">{text}</div></div>')
    parts.append("</div>")
    return "".join(parts)


def page_login():
    st.markdown(STEPS_STYLE, unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown(f'<div class="hs-kicker">{APP_NAME.upper()} · ECG PHOTO CHECK</div>'
                    '<div class="hs-hero">Your heart,<br>read in seconds</div>', unsafe_allow_html=True)
        st.markdown(ECG_LINE_PEACH, unsafe_allow_html=True)
        st.markdown("Take a photo of a paper ECG and get a screening result in seconds. "
                    "A doctor can then review it. **A screening aid, not a diagnosis.**")
        st.markdown(login_steps(), unsafe_allow_html=True)
    with right:
        with card():
            tab_in, tab_up = st.tabs(["Log in", "New patient"])
            with tab_in:
                with st.form("login"):
                    u = st.text_input("Email / username")
                    p = st.text_input("Password", type="password")
                    if st.form_submit_button("Log in", width="stretch"):
                        user = hs_store.login(u, p)
                        if user:
                            st.session_state.user = user
                            st.rerun()
                        st.error("Wrong username or password.")
            with tab_up:
                with st.form("signup"):
                    name = st.text_input("Full name")
                    c1, c2 = st.columns(2)
                    age = c1.number_input("Age", 1, 120, 30)
                    sex = c2.selectbox("Sex", ["Female", "Male", "Other"])
                    phone = st.text_input("Phone (optional)")
                    u2 = st.text_input("Email / username to log in with")
                    p2 = st.text_input("Choose a password", type="password")
                    if st.form_submit_button("Create account", width="stretch"):
                        user, err = hs_store.register_patient(u2, p2, name, age, sex, phone)
                        if user:
                            st.session_state.user = user
                            st.rerun()
                        st.error(err)


# ------------------------------------------------------------------ patient pages
def page_patient_home():
    user = st.session_state.user
    checks = hs_store.checks_for_patient(user["id"])
    st.markdown(f'<div class="hs-kicker">WELCOME</div><div class="hs-hero">Hi, {user["full_name"].split()[0]}</div>',
                unsafe_allow_html=True)
    st.write("")
    last_hr = hs_store.latest_hr(user["id"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ECG checks", len(checks))
    c2.metric("Last ECG result", checks[0]["result"].title() if checks else "-")
    c3.metric("Last heart rate", f"{last_hr['bpm']} BPM" if last_hr else "-")
    c4.metric("Reviewed by doctor", sum(1 for c in checks if c.get("review_decision")))
    st.write("")
    with card():
        st.markdown('<div class="hs-kicker">NEW CHECK</div>', unsafe_allow_html=True)
        st.markdown(ECG_LINE_PEACH, unsafe_allow_html=True)
        b1, b2 = st.columns(2)
        if b1.button("📷  Check a new ECG photo", width="stretch"):
            st.switch_page(PAGES["new"])
        if b2.button("💓  Check my heart rate", width="stretch"):
            st.switch_page(PAGES["hr"])
    if not checks:
        st.markdown(STEPS_STYLE + '<div class="hs-kicker" style="margin-top:18px">HOW IT WORKS</div>' + login_steps(),
                    unsafe_allow_html=True)
    if checks:
        last = checks[0]
        with card():
            st.markdown("**Your last check**")
            result_card(last["result"], last.get("p_abnormal"), last["created"], last.get("likely_group"))
            next_step_box(last)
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
    if not phone and st.toggle("Use this computer's camera instead"):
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
    if st.button("🫀  Check ECG", width="stretch"):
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
            if st.form_submit_button("Save profile", width="stretch"):
                hs_store.update_profile(user["id"], name, age, sex, phone, notes)
                st.session_state.user["full_name"] = name.strip()
                st.success("Profile saved.")
        st.caption(f"Login: {prof.get('username')} · member since {prof.get('created')}")


# ------------------------------------------------------------------ doctor pages
def page_doctor_dashboard():
    user = st.session_state.user
    checks = hs_store.all_checks()
    st.markdown(f'<div class="hs-kicker">DOCTOR DASHBOARD</div><div class="hs-hero">Hello, {user["full_name"]}</div>',
                unsafe_allow_html=True)
    st.write("")
    waiting = [c for c in checks if not c.get("review_decision")]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("All checks", len(checks))
    c2.metric("Waiting for review", len(waiting))
    c3.metric("Abnormal", sum(c["result"] == "ABNORMAL" for c in checks))
    c4.metric("Not sure", sum(c["result"] == "NOT SURE" for c in checks))
    st.write("")
    with card():
        st.markdown("**Checks to review first** (abnormal and not sure first, then the newest)")
        order = {"ABNORMAL": 0, "NOT SURE": 1, "NORMAL": 2}
        queue = sorted(waiting, key=lambda c: (order.get(c["result"], 3), -c["id"]))
        if not queue:
            st.write("Nothing waiting. 🎉")
        for ch in queue[:10]:
            a, b, c = st.columns([2.2, 1.2, 1])
            a.markdown(f"**{ch['patient_name']}** · {ch['created']} {hr_line(ch['user_id'])}")
            b.markdown(f"{RESULT_STYLE[ch['result']][0]} {ch['result'].title()} · {chance_text(ch)}")
            if c.button("Review", key=f"rev_{ch['id']}", width="stretch"):
                st.session_state.review_id = ch["id"]
                st.switch_page(PAGES["review"])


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
            st.image(ch["crop_path"], caption="ECG grid the AI read", width="stretch")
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
        with card():
            with st.form(f"review_{cid}"):
                current = ch.get("review_decision")
                decision = st.radio("Your decision", REVIEW_CHOICES,
                                    index=REVIEW_CHOICES.index(current) if current in REVIEW_CHOICES else 0)
                note = st.text_area("Note for the patient", ch.get("review_note") or "")
                if st.form_submit_button("Save review", width="stretch"):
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
    styled = df.style.map(lambda v: f"color: {colour.get(v, '#E3FAF8')}; font-weight: 700", subset=["Last result"])
    st.dataframe(styled, hide_index=True, width="stretch")
    pick = st.selectbox("Open a patient", [p["id"] for p in patients],
                        format_func=lambda i: next(p["full_name"] for p in patients if p["id"] == i))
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
with st.sidebar:
    st.markdown(f"## 🫀 {APP_NAME}")
    st.markdown(f"**{user['full_name']}** · {user['role']}")
nav = st.navigation(list(PAGES.values()))


def log_out():
    for k in ["user", "last_decision", "last_check_id", "review_id", "review_saved", "hr_go", "hr_saved"]:
        st.session_state.pop(k, None)


with st.sidebar:
    st.button("Log out", width="stretch", on_click=log_out, key="logout_side")
nav.run()
