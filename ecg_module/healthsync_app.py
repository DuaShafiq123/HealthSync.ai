"""
HealthSync - ECG photo check (full app, Glass Teal style).

Run from the ecg_module folder:
    streamlit run healthsync_app.py
or double-click HealthSync.bat (opens it in its own window like a desktop app).

Demo accounts (FAKE people): see demo_prep/demo_accounts.md, e.g. dr.sara@healthsync.demo and
fatima.noor@healthsync.demo, password Demo@1234. New patients can sign up.
"""
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import hs_report
import hs_store
from ecg_predict import ECGPredictor, load_photo, prepare

APP_NAME = "HealthSync"
MODEL_NAME = "Part H3 + TTA (D36)"

st.set_page_config(page_title=f"{APP_NAME} - ECG photo check", page_icon="🫀", layout="wide",
                   initial_sidebar_state="expanded")

# ------------------------------------------------------------------ Glass Teal style
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select { font-family: 'Figtree', system-ui, sans-serif !important; }
.stApp {
  background:
    radial-gradient(circle at 6% 4%, #1FA6A0 0, #1FA6A0 14%, transparent 14.2%),
    radial-gradient(circle at 98% 70%, #2C7DA0 0, #2C7DA0 11%, transparent 11.2%),
    radial-gradient(circle at 92% 6%, rgba(242,184,128,0.85) 0, rgba(242,184,128,0.85) 6%, transparent 6.2%),
    #0F5257;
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
#MainMenu, [data-testid="stToolbar"], [data-testid="stDecoration"], .stDeployButton { display: none !important; }
[data-testid="InputInstructions"] { display: none !important; }
[data-testid="stPageLink"] a { background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.3);
  border-radius: 14px; padding: 8px 6px; justify-content: center; white-space: nowrap; }
[data-testid="stPageLink"] a p { font-size: 14px; font-weight: 700; }
.st-key-logout_top button { min-height: 42px; }
[data-testid="stPageLink"] a[aria-current="page"], [data-testid="stPageLink-NavLink"][aria-current="page"] { background: #FFFFFF; }
[data-testid="stPageLink"] a[aria-current="page"] p, [data-testid="stPageLink"] a[aria-current="page"] span { color: #0F5257 !important; font-weight: 800; }
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none !important; }
[data-testid="stSidebar"] { min-width: 250px !important; max-width: 250px !important; transform: none !important; }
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
</style>
""", unsafe_allow_html=True)

ECG_LINE = ('<svg width="100%" height="54" viewBox="0 0 306 56" preserveAspectRatio="none" fill="none">'
            '<path d="M0 34h34l6-9 6 9h9l5 7 7-37 7 45 6-15h40l6-9 6 9h9l5 7 7-37 7 45 6-15h40l6-9 6 9h9l5 7 7-37 7 45 6-15h4" '
            'stroke="#FFFFFF" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>')

RESULT_STYLE = {
    "NORMAL": ("✓", "rgba(74,222,128,0.18)", "#86EFAC", "#4ADE80", "Normal", "No clear sign of a problem was found"),
    "ABNORMAL": ("!", "rgba(255,143,122,0.22)", "#FFD9D1", "#FF8F7A", "Abnormal", "Signs of a possible heart problem"),
    "NOT SURE": ("?", "rgba(242,184,128,0.25)", "#FDE0C2", "#F2B880", "Not sure", "The AI is not sure about this ECG"),
    "RETAKE": ("↻", "rgba(255,255,255,0.18)", "#FFFFFF", "#FFFFFF", "Retake", "Not an ECG photo, or the ECG grid was not found"),
}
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
    df = pd.DataFrame({"Group": list(groups.keys()), "Chance": list(groups.values())})
    base = alt.Chart(df).encode(
        y=alt.Y("Group:N", sort=None, title=None, axis=alt.Axis(labelColor="#FFFFFF", labelFontSize=13, labelLimit=260)),
        x=alt.X("Chance:Q", scale=alt.Scale(domain=[0, 1]), title=None,
                axis=alt.Axis(format="%", labelColor="#E3FAF8", gridColor="rgba(255,255,255,0.15)")))
    chart = (base.mark_bar(color="#FFFFFF", cornerRadiusEnd=6) +
             base.mark_text(align="left", dx=5, color="#FFFFFF", fontWeight="bold").encode(text=alt.Text("Chance:Q", format=".0%")))
    st.altair_chart(chart.properties(height=170, background="transparent").configure_view(strokeWidth=0), width="stretch")


def pdf_button(check, key):
    st.download_button("⬇ Download PDF report", data=hs_report.check_report_pdf(check, check.get("model") or MODEL_NAME),
                       file_name=f"HealthSync_ECG_report_{check['id']}.pdf", mime="application/pdf",
                       key=key, width="stretch")


def review_badge(check):
    if check.get("review_decision"):
        return f"🩺 {check['review_decision']} ({check.get('doctor_name') or 'doctor'})"
    return "⏳ Waiting for doctor review"


# ------------------------------------------------------------------ login / sign up
def page_login():
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.markdown(f'<div class="hs-kicker">{APP_NAME.upper()} · ECG PHOTO CHECK</div>'
                    '<div class="hs-hero">Your heart,<br>read in seconds</div>', unsafe_allow_html=True)
        st.markdown(ECG_LINE, unsafe_allow_html=True)
        st.markdown("Take a photo of a paper ECG and get a screening result in seconds. "
                    "A doctor can then review it. **A screening aid, not a diagnosis.**")
        st.caption("Demo (fake people): `dr.sara@healthsync.demo` · `fatima.noor@healthsync.demo` · "
                   "`ali.raza@healthsync.demo` · password `Demo@1234`")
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
    c1, c2, c3 = st.columns(3)
    c1.metric("ECG checks", len(checks))
    c2.metric("Last result", checks[0]["result"].title() if checks else "-")
    c3.metric("Reviewed by doctor", sum(1 for c in checks if c.get("review_decision")))
    st.write("")
    with card():
        st.markdown('<div class="hs-kicker">ECG PHOTO CHECK</div>', unsafe_allow_html=True)
        st.markdown(ECG_LINE, unsafe_allow_html=True)
        if st.button("📷  Check a new ECG photo", width="stretch"):
            st.switch_page(PAGES["new"])
    if checks:
        last = checks[0]
        with card():
            st.markdown("**Your last check**")
            result_card(last["result"], last.get("p_abnormal"), last["created"], last.get("likely_group"))
            st.caption(review_badge(last))
            if last.get("review_note"):
                st.markdown(f"> {last['review_note']}")


def page_new_check():
    user = st.session_state.user
    predictor = get_predictor()
    st.markdown('<div class="hs-kicker">NEW CHECK</div><div class="hs-hero">Check an ECG photo</div>', unsafe_allow_html=True)
    with st.expander("How to take the photo"):
        st.markdown("- Put the ECG paper flat, in good light, no flash.\n"
                    "- Hold the phone **sideways** so the whole ECG grid is in the photo.\n"
                    "- 2 or 3 photos of the same ECG give a safer answer.\n"
                    "- Turn each photo until the writing on the paper reads normally.")
    files = st.file_uploader("Photos of ONE paper ECG (1 to 3)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    camera = None
    if st.toggle("Use this computer's camera instead"):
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
        crop, found = prepare(img)
        c1, c2 = st.columns(2)
        c1.image(img, caption="Your photo", width="stretch")
        c2.image(crop, caption="ECG grid the AI will read" if found else "Not an ECG photo / grid not found", width="stretch")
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
                st.success("Saved to your results. A doctor can now review it.")
                pdf_button(hs_store.get_check(st.session_state.last_check_id), key="pdf_new")


def page_my_results():
    user = st.session_state.user
    st.markdown('<div class="hs-kicker">HISTORY</div><div class="hs-hero">My results</div>', unsafe_allow_html=True)
    checks = hs_store.checks_for_patient(user["id"])
    if not checks:
        st.info("No ECG checks yet.")
        return
    for ch in checks:
        with card():
            c1, c2 = st.columns([2, 1])
            with c1:
                result_card(ch["result"], ch.get("p_abnormal"), ch["created"], ch.get("likely_group"))
                st.caption(review_badge(ch))
                if ch.get("review_note"):
                    st.markdown(f"> {ch['review_note']}")
            with c2:
                st.image(ch["crop_path"], width="stretch")
                pdf_button(ch, key=f"pdf_{ch['id']}")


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
            a.markdown(f"**{ch['patient_name']}** · {ch['created']}")
            b.markdown(f"{RESULT_STYLE[ch['result']][0]} {ch['result'].title()}"
                       + (f" · {ch['p_abnormal']:.0%}" if ch.get("p_abnormal") is not None else ""))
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
                    st.success("Review saved. The patient can see it now.")
                    st.rerun()
            pdf_button(ch, key=f"pdf_doc_{cid}")


def page_doctor_patients():
    st.markdown('<div class="hs-kicker">PATIENTS</div><div class="hs-hero">Patient profiles</div>', unsafe_allow_html=True)
    patients = hs_store.all_patients()
    if not patients:
        st.info("No patients yet.")
        return
    df = pd.DataFrame(patients)[["full_name", "age", "sex", "phone", "notes", "n_checks", "last_result"]]
    df.columns = ["Name", "Age", "Sex", "Phone", "Notes", "ECG checks", "Last result"]
    st.dataframe(df, hide_index=True, width="stretch")
    pick = st.selectbox("Open a patient", [p["id"] for p in patients],
                        format_func=lambda i: next(p["full_name"] for p in patients if p["id"] == i))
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
            "Retake (not an ECG photo, or the grid was not found).\n"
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
             "results": st.Page(page_my_results, title="My results", icon="📈"),
             "profile": st.Page(page_profile, title="My profile", icon="👤"),
             "about": st.Page(page_about, title="About the AI", icon="ℹ️")}
with st.sidebar:
    st.markdown(f"## 🫀 {APP_NAME}")
    st.markdown(f"**{user['full_name']}** · {user['role']}")
nav = st.navigation(list(PAGES.values()))


def log_out():
    for k in ["user", "last_decision", "last_check_id", "review_id"]:
        st.session_state.pop(k, None)


with st.sidebar:
    st.button("Log out", width="stretch", on_click=log_out, key="logout_side")
nav.run()
