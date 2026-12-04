"""
HealthSync ECG photo demo (Streamlit).

Run from the project folder:
    pip install streamlit
    streamlit run ecg_module/app_demo.py

Open the "Local URL" on the laptop. To use a phone: phone and laptop on the same Wi-Fi,
open the "Network URL" in the phone's browser.
"""
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from ecg_predict import ECGPredictor, load_photo, prepare

st.set_page_config(page_title="HealthSync - ECG photo check", page_icon="🫀", layout="centered")


@st.cache_resource
def get_predictor():
    return ECGPredictor()          # Part H2 + TTA models + the cut-off chosen on validation (D30)


st.title("HealthSync: ECG photo check")
st.caption("Student project screening aid. It does NOT give a diagnosis. Always show your ECG to a doctor.")

with st.expander("How to take the photo", expanded=False):
    st.markdown(
        "- Put the ECG paper flat, in good light, no flash.\n"
        "- Hold the phone **sideways** so the whole ECG grid is in the photo.\n"
        "- Take **2 or 3 photos** of the same ECG for a safer answer.\n"
        "- After uploading, turn each photo until the writing on the paper reads normally."
    )

files = st.file_uploader("Photos of ONE ECG (1 to 3)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
camera = st.camera_input("...or take a photo now")
sources = [(f.name, f.getvalue()) for f in (files or [])[:3]]
if camera is not None:
    sources.append(("camera photo", camera.getvalue()))

if not sources:
    st.info("Upload or take a photo of a paper ECG to start.")
    st.stop()

predictor = get_predictor()
images = []
for i, (name, data) in enumerate(sources):
    raw = load_photo(io.BytesIO(data))
    default = 1 if raw.shape[0] > raw.shape[1] else 0          # standing photo: suggest a quarter turn
    turn = st.radio(f"Turn photo {i + 1} ({name}) so the writing reads normally",
                    ["0°", "90° right", "180°", "90° left"], index=default, horizontal=True, key=f"turn{i}")
    degrees = {"0°": 0, "90° right": 90, "180°": 180, "90° left": 270}[turn]
    img = load_photo(io.BytesIO(data), degrees)
    crop, found = prepare(img)
    c1, c2 = st.columns(2)
    c1.image(img, caption="Your photo", width="stretch")
    c2.image(crop, caption="ECG grid the model will read" if found else "Grid NOT found", width="stretch")
    images.append(img)

if st.button("Check ECG", type="primary"):
    with st.spinner("Reading the ECG..."):
        results = [predictor.predict_photo(img) for img in images]
        decision = predictor.decide(results)

    if decision["result"] == "RETAKE":
        st.warning(f"🔁 {decision['message']}")
    elif decision["result"] == "ABNORMAL":
        st.error(f"⚠️ ABNORMAL: {decision['message']}")
        st.write(f"Most likely group: **{decision['likely_group']}**")
    else:
        st.success(f"✅ NORMAL: {decision['message']}")

    if "p_abnormal" in decision:
        if predictor.zone is not None:
            rule = f"Normal below {predictor.zone[0]:.0%}, Abnormal from {predictor.zone[1]:.0%}, chosen on validation data"
        else:
            rule = f"cut-off {predictor.cutoff:.0%}, chosen on validation data"
        st.write(f"Chance of abnormal: **{decision['p_abnormal']:.0%}** ({rule}) | photos used: {decision['n_used']}")
    if "groups" in decision:
        # Fixed 0-100% axis so no bar is cut off or hidden; the number is written on each bar.
        groups = pd.DataFrame({"Group": list(decision["groups"].keys()),
                               "Chance": list(decision["groups"].values())})
        base = alt.Chart(groups).encode(
            y=alt.Y("Group:N", sort=None, title=None),
            x=alt.X("Chance:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"),
                    title="Chance of each group"),
        )
        bars = base.mark_bar()
        labels = base.mark_text(align="left", dx=4).encode(text=alt.Text("Chance:Q", format=".0%"))
        st.altair_chart(bars + labels, width="stretch")
    with st.expander("Details per photo"):
        for i, r in enumerate(results, 1):
            st.write(f"Photo {i}: abnormal {r['p_abnormal']:.0%}, grid found {r['grid_found']}"
                     + (f", retake: {r['reason']}" if r["retake"] else ""))
