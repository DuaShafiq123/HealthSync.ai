"""
HealthSync - look of the app (white and blue, live animations).

All styles and small HTML pieces live here, so healthsync_app.py keeps only the app logic.
Everything moves with CSS only (no JavaScript), because Streamlit removes scripts from st.markdown.
Rule for every HTML piece: one line, no empty lines (an empty line makes markdown show the rest as code).
"""
import base64
import html
import io

BLUE, BLUE_DARK, NAVY, MUTED, LINE = "#1E6BFF", "#0A56E8", "#0F1E3D", "#5A6B85", "#E3ECF8"
RED, RED_DARK, GREEN, GREEN_DARK, AMBER, AMBER_DARK = "#E5484D", "#B4232A", "#12A37A", "#0E7A55", "#F0A01E", "#8A5300"

HEART_PATH = "M12 21C6 16.5 3 13 3 9a4.5 4.5 0 0 1 9-1 4.5 4.5 0 0 1 9 1c0 4-3 7.5-9 12z"

THEME_CSS = """
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select { font-family: 'Plus Jakarta Sans', system-ui, sans-serif !important; }
.stApp { color: #0F1E3D; background-color: #F5F8FE; background-attachment: fixed;
  background-image: linear-gradient(rgba(30,107,255,.10) 1px, transparent 1px), linear-gradient(90deg, rgba(30,107,255,.10) 1px, transparent 1px),
    linear-gradient(rgba(30,107,255,.045) 1px, transparent 1px), linear-gradient(90deg, rgba(30,107,255,.045) 1px, transparent 1px);
  background-size: 40px 40px, 40px 40px, 8px 8px, 8px 8px; }
[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4, p, label, span, li, .stMarkdown { color: #0F1E3D; }
.stCaption, [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: #5A6B85 !important; }
#MainMenu, [data-testid="stMainMenu"], [data-testid="stToolbarActions"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], .stDeployButton, [data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stToolbar"] { background: transparent !important; }
[data-testid="InputInstructions"] { display: none !important; }
[data-testid="stForm"] { border: none !important; padding: 0 !important; }
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 1.6rem !important; }
@media (max-width: 640px) { .block-container, [data-testid="stMainBlockContainer"] { padding-top: 4.2rem !important; } }
@keyframes hsUp { from { transform: translateY(16px); opacity: 0 } to { transform: none; opacity: 1 } }
@keyframes hsPop { 0% { transform: scale(.6); opacity: 0 } 70% { transform: scale(1.06); opacity: 1 } 100% { transform: scale(1) } }
@keyframes hsBeat { 0%,100% { transform: scale(1) } 15% { transform: scale(1.15) } 30% { transform: scale(1) } 45% { transform: scale(1.08) } }
@keyframes hsRipple { 0% { transform: scale(.6); opacity: .55 } 100% { transform: scale(1.7); opacity: 0 } }
@keyframes hsRing { 0% { transform: scale(.85); opacity: .6 } 100% { transform: scale(2); opacity: 0 } }
@keyframes hsPulse { 0% { box-shadow: 0 0 0 0 rgba(30,107,255,.45) } 100% { box-shadow: 0 0 0 12px rgba(30,107,255,0) } }
@keyframes hsPulseRed { 0% { box-shadow: 0 0 0 0 rgba(229,72,77,.5) } 100% { box-shadow: 0 0 0 10px rgba(229,72,77,0) } }
@keyframes hsLive { 0% { box-shadow: 0 0 0 0 rgba(14,159,110,.5) } 100% { box-shadow: 0 0 0 10px rgba(14,159,110,0) } }
@keyframes hsDraw { 0% { stroke-dashoffset: 1600 } 70%,100% { stroke-dashoffset: 0 } }
@keyframes hsDrawLong { 0% { stroke-dashoffset: 3400 } 70%,100% { stroke-dashoffset: 0 } }
@keyframes hsDot { 0% { offset-distance: 0%; opacity: 1 } 70% { offset-distance: 100%; opacity: 1 } 71%,100% { opacity: 0 } }
@keyframes hsScroll { from { transform: translateX(0) } to { transform: translateX(-50%) } }
@keyframes hsSweep { from { transform: translateX(-220px) } to { transform: translateX(110vw) } }
@keyframes hsFloat { 0%,100% { transform: translateY(0) } 50% { transform: translateY(-12px) } }
@keyframes hsAurora { 0%,100% { transform: translate(0,0) scale(1) } 33% { transform: translate(60px,-40px) scale(1.15) } 66% { transform: translate(-50px,30px) scale(.9) } }
@keyframes hsBeam { to { transform: rotate(360deg) } }
@keyframes hsShimmerTxt { from { background-position: 200% 0 } to { background-position: -200% 0 } }
@keyframes hsFill { from { stroke-dashoffset: 314 } }
@keyframes hsSpark { from { stroke-dashoffset: 400 } to { stroke-dashoffset: 0 } }
@keyframes hsGrow { from { width: 0 } }
@keyframes hsScan { from { left: -40px } to { left: 100% } }
@keyframes hsSwing { 0%,100% { transform: rotate(-8deg) } 50% { transform: rotate(10deg) } }
@keyframes hsFeed { from { transform: translateX(-14px); opacity: 0 } to { transform: none; opacity: 1 } }
.hs-up { animation: hsUp .7s ease-out both; }
.hs-shimmer { background: linear-gradient(90deg, #0A56E8 0%, #0A56E8 40%, #8EC5FF 50%, #0A56E8 60%, #0A56E8 100%);
  background-size: 200% 100%; -webkit-background-clip: text; background-clip: text; color: transparent !important;
  animation: hsShimmerTxt 2.2s linear infinite; }
[class*="st-key-card_"] { background: #FFFFFF !important; border: 1px solid #E3ECF8 !important; border-radius: 22px !important;
  padding: 20px 22px !important; animation: hsUp .7s ease-out both; transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease; }
[class*="st-key-card_"]:hover { transform: translateY(-3px); border-color: #9CC0FF !important; box-shadow: 0 18px 38px rgba(30,107,255,.12); }
.hs-tile { background: #fff; border: 1px solid #E3ECF8; border-radius: 20px; padding: 18px 20px; display: flex; flex-direction: column; gap: 6px;
  height: 100%; box-sizing: border-box; animation: hsUp .7s ease-out both; transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease; }
.hs-tile:hover { transform: translateY(-4px) scale(1.01); border-color: #9CC0FF; box-shadow: 0 18px 38px rgba(30,107,255,.16); }
.hs-tile-l { font-size: 14px; font-weight: 600; color: #5A6B85; }
.hs-tile-v { font-size: 32px; font-weight: 800; color: #0F1E3D; line-height: 1.1; }
.hs-tile-f { font-size: 13px; font-weight: 600; color: #5A6B85; }
.hs-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin: 6px 0 10px; }
.hs-beam { position: relative; border-radius: 22px; padding: 2px; overflow: hidden; background: #BFD6FF; animation: hsUp .7s ease-out both; }
.hs-beam::before { content: ""; position: absolute; inset: -60%; background: conic-gradient(from 0deg, transparent 0 68%, #1E6BFF 80%, #8EC5FF 88%, transparent 96%);
  animation: hsBeam 4s linear infinite; }
.hs-beam > .hs-tile { position: relative; border: none; animation: none; }
.hs-hero { font-size: 40px; color: #0F1E3D; font-weight: 800; line-height: 1.08; letter-spacing: -0.02em; margin: 0 0 6px 0; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.hs-kicker { margin-bottom: 4px; font-size: 13px; font-weight: 700; color: #5A6B85; letter-spacing: 0.06em; text-transform: uppercase; }
.hs-pill { display: inline-flex; align-items: center; gap: 8px; padding: 4px 12px; border-radius: 999px; background: #EAF2FF; color: #0A56E8; font-size: 12px; font-weight: 700; }
.hs-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex: none; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  background: #FFFFFF; color: #0A56E8 !important; border: 1.5px solid #C9DBF7; border-radius: 14px; font-weight: 700; min-height: 46px;
  transition: transform .15s ease, box-shadow .2s ease, background .2s ease; }
.stButton > button p, .stDownloadButton > button p, [data-testid="stFormSubmitButton"] > button p { color: inherit !important; font-weight: 700; }
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  background: #EEF4FF; border-color: #9CC0FF; transform: translateY(-2px); box-shadow: 0 10px 22px rgba(30,107,255,.16); }
.stButton > button:active, .stDownloadButton > button:active { transform: scale(.97); }
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"], [data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"] {
  background: #1E6BFF !important; border-color: #1E6BFF !important; color: #FFFFFF !important; box-shadow: 0 10px 24px rgba(30,107,255,.25); }
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primaryFormSubmit"] p { color: #FFFFFF !important; }
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover { background: #0A56E8 !important; }
.stTextInput input, .stNumberInput input, .stTextArea textarea, [data-baseweb="select"] > div {
  background: #FFFFFF !important; color: #0F1E3D !important; border-radius: 12px !important; }
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"], .stTextArea [data-baseweb="textarea"] {
  background: #FFFFFF !important; border-radius: 12px !important; border: 1px solid #DCE8FA !important; }
[data-testid="stTextInputRootElement"] input, [data-testid="stTextInputRootElement"] > div { background: transparent !important; }
[data-testid="stTextInputRootElement"] button { background: transparent !important; }
[data-testid="stTextInputRootElement"] button * { color: #0A56E8 !important; fill: #0A56E8 !important; }
input::-ms-reveal, input::-ms-clear { display: none !important; }
[data-testid="stFileUploaderDropzone"] { background: #FFFFFF; border: 1.5px dashed #9CC0FF; border-radius: 18px; }
[data-testid="stExpander"] { background: #FFFFFF; border: 1px solid #E3ECF8 !important; border-radius: 16px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: #0F1E3D !important; font-weight: 700; }
.stTabs [data-baseweb="tab"] p { color: #5A6B85; font-weight: 700; }
.stTabs [aria-selected="true"] p { color: #1E6BFF; }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E3ECF8; border-radius: 20px; padding: 14px 18px; }
[data-testid="stProgress"] > div > div > div > div { background: #1E6BFF; }
[data-testid="stPills"] button { border-radius: 999px !important; }
[data-testid="stElementToolbar"] { display: none !important; }
.st-key-back_home { display: flex; justify-content: flex-end; width: 100% !important; }
.st-key-back_home button { width: 50px; height: 50px; min-height: 50px !important; padding: 0 !important; border-radius: 14px; font-size: 22px; }
.st-key-back_home button p { font-size: 22px !important; }
.st-key-loginrow [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
.st-key-loginrow [data-testid="stColumn"]:last-child > div, .st-key-loginrow [data-testid="stColumn"]:last-child [data-testid="stVerticalBlock"] { height: 100%; }
.st-key-loginrow [data-testid="stColumn"]:last-child [data-testid="stLayoutWrapper"] { height: 100%; }
.st-key-card_login { height: 100%; justify-content: center; padding: 30px 30px !important; }
[data-testid="stToastContainer"] { top: 2px !important; bottom: auto !important; right: 4px !important; }
[data-testid="stToast"] { width: auto !important; max-width: 520px !important; }
[data-testid="stToast"] * { white-space: nowrap; }
[data-testid="stToast"] { background: #FFFFFF !important; border: 1px solid #BFD6FF; box-shadow: 0 14px 34px rgba(15,50,120,.16) !important; }
[data-testid="stBaseButton-pillsActive"] { background: #0F1E3D !important; border-color: #0F1E3D !important; }
[data-testid="stBaseButton-pillsActive"] * { color: #FFFFFF !important; }
.hs-result { display: flex; align-items: center; gap: 16px; margin-bottom: 8px; }
.hs-icon { width: 58px; height: 58px; border-radius: 18px; display: flex; align-items: center; justify-content: center; font-size: 28px; font-weight: 800; flex-shrink: 0; }
.hs-big { font-size: 38px; font-weight: 800; line-height: 1; letter-spacing: -0.02em; color: #0F1E3D; }
.hs-sub { font-size: 15px; color: #5A6B85; }
.hs-bar { display: flex; gap: 3px; margin: 14px 0 6px; }
.hs-bar span { flex: 1; height: 10px; border-radius: 3px; background: #E3ECF8; }
.hs-row { display: flex; justify-content: space-between; gap: 10px; font-size: 13px; color: #33435E; }
.hs-next { margin-top: 14px; padding: 14px 16px; border-radius: 16px; background: #EEF4FF; border: 1px solid #DCE8FA; }
.hs-next-t { font-size: 12px; font-weight: 800; letter-spacing: 0.06em; color: #0A56E8; text-transform: uppercase; margin-bottom: 4px; }
.hs-next-x { font-size: 16px; font-weight: 600; color: #22324F; line-height: 1.45; }
.hs-doc { margin-top: 8px; font-size: 14px; color: #33435E; }
.hs-doc-note { margin-top: 4px; font-size: 15px; color: #0F1E3D; font-style: italic; }
.hs-emergency { margin-top: 10px; padding: 10px 12px; border-radius: 12px; background: #FDECEC; border: 1px solid #F5B5B7; color: #7A1A1F; font-size: 14px; font-weight: 700; }
.hs-steps-t { list-style: none; margin: 12px 0 0; padding: 0; display: flex; flex-direction: column; gap: 10px; }
.hs-steps-t li { display: flex; align-items: center; gap: 12px; font-size: 14px; color: #0F1E3D; }
.hs-step-ok { width: 26px; height: 26px; border-radius: 50%; background: #E1F5EC; color: #0E7A55; display: flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 800; flex: none; }
.hs-step-now { width: 26px; height: 26px; border-radius: 50%; background: #1E6BFF; display: flex; align-items: center; justify-content: center; animation: hsPulse 1.6s infinite; flex: none; }
.hs-step-now::after { content: ""; width: 8px; height: 8px; border-radius: 50%; background: #fff; }
.hs-step-todo { width: 26px; height: 26px; border-radius: 50%; border: 2px dashed #C6D6EE; box-sizing: border-box; flex: none; }
.hs-list-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 11px 14px; border-radius: 14px; border: 1px solid #E3ECF8;
  font-size: 14px; margin-bottom: 8px; animation: hsFeed .5s ease-out both; background: #fff; }
.hs-badge { padding: 4px 10px; border-radius: 99px; font-weight: 700; font-size: 12px; white-space: nowrap; }
.hs-feed { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 12px; font-size: 14px; }
.hs-feed li { display: flex; gap: 10px; align-items: flex-start; animation: hsFeed .6s ease-out both; }
.hs-feed small { color: #5A6B85; font-size: 12px; }
.hs-scanbox { position: relative; height: 92px; border-radius: 14px; border: 1px solid #DCE8FA; overflow: hidden; background: #fff; margin-bottom: 6px; }
.hs-scanbox img { width: 100%; height: 100%; object-fit: cover; }
.hs-scanbox .hs-scan { position: absolute; top: 0; width: 40px; height: 100%; background: linear-gradient(90deg, rgba(30,107,255,0), rgba(30,107,255,.38), rgba(30,107,255,0)); animation: hsScan 2.2s linear infinite; }
.hs-scanbox .hs-pill { position: absolute; right: 8px; top: 8px; }
.hs-avatar { width: 34px; height: 34px; border-radius: 10px; font-size: 12px; font-weight: 800; display: inline-flex; align-items: center; justify-content: center; flex: none; }
.hs-ecgbox { position: relative; height: 150px; border-radius: 20px; background: #fff; border: 1px solid #DCE8FA; box-shadow: 0 14px 30px rgba(15,50,120,.08); overflow: hidden; }
.hs-ecgbox svg { position: absolute; left: 0; top: 0; animation: hsScroll 3s linear infinite; }
.hs-ecgbox .hs-pill { position: absolute; right: 12px; bottom: 10px; }
.st-key-hero { position: relative; overflow: hidden; border-radius: 26px; padding: 30px 30px 22px !important; background: #BFD6FF; animation: hsUp .7s ease-out both; }
.st-key-hero::before { content: ""; position: absolute; inset: -60%; background: conic-gradient(from 0deg, transparent 0 68%, #1E6BFF 80%, #8EC5FF 88%, transparent 96%);
  animation: hsBeam 5s linear infinite; z-index: 0; }
.st-key-hero::after { content: ""; position: absolute; inset: 2px; border-radius: 24px; z-index: 0; background-color: #FFFFFF;
  background-image: linear-gradient(#DCE8FA 1px, transparent 1px), linear-gradient(90deg, #DCE8FA 1px, transparent 1px),
                    linear-gradient(#F0F5FD 1px, transparent 1px), linear-gradient(90deg, #F0F5FD 1px, transparent 1px);
  background-size: 40px 40px, 40px 40px, 8px 8px, 8px 8px; }
.st-key-hero > div { position: relative; z-index: 1; }
.st-key-dochead { background: #FFFFFF; border: 1px solid #E3ECF8; border-radius: 22px; padding: 22px 26px !important; animation: hsUp .7s ease-out both; }
.hs-steth { width: 48px; height: 48px; border-radius: 14px; background: #EAF2FF; display: inline-flex; align-items: center; justify-content: center; }
.hs-steth svg { transform-origin: 50% 10%; animation: hsSwing 2.6s ease-in-out infinite; }
.hs-splash { position: relative; overflow: visible; height: calc(100vh - 190px); min-height: 430px; max-height: 720px; color: #0F1E3D; margin: 0 -4vw; }
.hs-aurora { position: fixed; z-index: 0; border-radius: 50%; filter: blur(30px); animation: hsAurora 16s ease-in-out infinite; pointer-events: none; }
.hs-sweep { position: fixed; z-index: 0; top: 0; left: 0; width: 220px; height: 100vh; background: linear-gradient(90deg, rgba(30,107,255,0), rgba(30,107,255,.08), rgba(30,107,255,0));
  animation: hsSweep 5s linear infinite; pointer-events: none; }
.hs-splash-c { position: absolute; z-index: 1; left: 0; right: 0; top: 54px; display: flex; flex-direction: column; align-items: center; gap: 18px; text-align: center; padding: 0 16px; }
.hs-logo { position: relative; width: 104px; height: 104px; animation: hsPop .9s cubic-bezier(.2,.9,.3,1.2) both; }
.hs-logo-ring { position: absolute; inset: 0; border-radius: 30px; border: 2px solid #1E6BFF; animation: hsRing 2.4s ease-out infinite; }
.hs-logo-box { width: 104px; height: 104px; border-radius: 30px; background: linear-gradient(145deg, #2F7BFF, #0A56E8); display: flex; align-items: center; justify-content: center;
  box-shadow: 0 20px 44px rgba(30,107,255,.35); animation: hsBeat 1.6s ease-in-out 1s infinite; }
.hs-title { margin: 0; font-size: 68px; line-height: 1; font-weight: 800; letter-spacing: -2.5px; color: #0F1E3D; }
.hs-title span { display: inline-block; animation: hsUp .7s cubic-bezier(.2,.8,.3,1) both; }
.hs-tagline { margin: 0; font-size: 20px; line-height: 1.45; font-weight: 500; max-width: 640px; color: #3A4B68; animation: hsUp .8s ease-out .9s both; }
.hs-chip { position: absolute; z-index: 1; display: flex; align-items: center; gap: 12px; padding: 12px 16px; border-radius: 18px; text-align: left;
  background: rgba(255,255,255,0.62); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); border: 1px solid rgba(201,219,247,.9);
  box-shadow: 0 14px 34px rgba(15,50,120,.10); animation: hsFloat 6s ease-in-out infinite; }
.hs-chip b { font-size: 15px; display: block; color: #0F1E3D; }
.hs-chip small { font-size: 13px; color: #4F6180; }
.hs-chip i { width: 40px; height: 40px; border-radius: 12px; display: flex; align-items: center; justify-content: center; font-style: normal; flex: none; }
@media (max-width: 900px) { .hs-chip { display: none; } .hs-title { font-size: 46px; } .hs-splash { height: calc(100vh - 200px); margin: 0; } }
.st-key-go_patient button, .st-key-go_doctor button { min-height: 56px; font-size: 17px; }
.st-key-go_patient { position: relative; overflow: hidden; border-radius: 17px; padding: 2px; background: #6FA8FF; }
.st-key-go_doctor { position: relative; overflow: hidden; border-radius: 17px; padding: 2px; background: #C9DBF7; }
.st-key-go_patient button, .st-key-go_doctor button { border: none !important; }
.st-key-go_doctor button:hover { transform: none; }
.st-key-go_patient button, .st-key-go_patient button * { color: #FFFFFF !important; }
.st-key-go_patient::before { content: ""; position: absolute; inset: -150% -20%; background: conic-gradient(from 0deg, transparent 0 68%, #FFFFFF 80%, #BFE0FF 88%, transparent 96%);
  animation: hsBeam 3s linear infinite; }
.st-key-go_patient > div { position: relative; }
</style>"""

# side menu: white for patients, dark navy for doctors (so each dashboard feels different)
# side menu: dark navy for patients and doctors, with the logo at the top
SIDEBAR_DARK = """<style>
[data-testid="stSidebar"] { background: #0F1E3D; border-right: none; }
[data-testid="stSidebar"] * { color: #C9D6EC; }
[data-testid="stSidebar"] b, [data-testid="stSidebar"] strong { color: #FFFFFF; }
[data-testid="stSidebarContent"] { position: relative; }
[data-testid="stSidebarHeader"] { height: 76px; }
.st-key-sidebrand { position: absolute; top: 18px; left: 22px; z-index: 1; pointer-events: none; width: auto !important; }
[data-testid="stSidebarHeader"], [data-testid="stSidebarCollapseButton"] { position: relative; z-index: 10; }
[data-testid="stSidebarNav"] a { border-radius: 12px; padding: 10px 12px; margin: 3px 0; transition: background .2s; }
[data-testid="stSidebarNav"] a:hover { background: rgba(255,255,255,.08); }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #1E6BFF; box-shadow: 0 8px 18px rgba(30,107,255,.35); }
[data-testid="stSidebarNav"] a[aria-current="page"] * { color: #FFFFFF !important; font-weight: 800; }
[data-testid="stSidebarNav"] a span { font-size: 15px; font-weight: 600; }
[data-testid="stSidebar"] .stButton > button { background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.2); color: #FFFFFF !important; }
[data-testid="stSidebar"] .stButton > button:hover { background: rgba(255,255,255,.16); }
[data-testid="stSidebarCollapseButton"] button * { color: #FFFFFF !important; fill: #FFFFFF !important; }
</style>"""
SIDEBAR_CSS = {"patient": SIDEBAR_DARK, "doctor": SIDEBAR_DARK}
SIDEBAR_COMMON = """<style>
[data-testid="stSidebar"][aria-expanded="true"] { min-width: 250px !important; max-width: 250px !important; }
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapseButton"] * { visibility: visible !important; opacity: 1 !important; }
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] button {
  background: #1E6BFF !important; color: #FFFFFF !important; border-radius: 12px !important; width: 44px !important; height: 44px !important;
  box-shadow: 0 6px 16px rgba(30,107,255,.3) !important; }
[data-testid="stExpandSidebarButton"] *, [data-testid="stSidebarCollapsedControl"] button * { color: #FFFFFF !important; fill: #FFFFFF !important; }
</style>"""


def logo_svg(size=70, color="#fff", fill="rgba(255,255,255,.16)"):
    return (f'<svg role="img" aria-label="HealthSync AI logo" width="{size}" height="{size}" viewBox="0 0 84 84">'
            f'<path d="M42 72 C18 56 8 42 8 28 C8 18 16 10 26 10 C33 10 39 14 42 20 C45 14 51 10 58 10 C68 10 76 18 76 28 '
            f'C76 42 66 56 42 72 Z" fill="{fill}" stroke="{color}" stroke-width="5" stroke-linejoin="round"/>'
            f'<path d="M14 40 H30 L35 30 L41 52 L47 22 L52 40 H70" fill="none" stroke="{color}" stroke-width="5.5" '
            f'stroke-linecap="round" stroke-linejoin="round"/></svg>')


def brand_html(dark=False):
    name = "#FFFFFF" if dark else "#0F1E3D"
    return (f'<div style="display:flex;align-items:center;gap:10px;margin:4px 0 6px">'
            f'<div style="width:40px;height:40px;border-radius:12px;background:#1E6BFF;display:flex;align-items:center;'
            f'justify-content:center;animation:hsBeat 1.8s ease-in-out infinite">{logo_svg(26, "#fff", "none")}</div>'
            f'<div style="font-weight:800;font-size:19px;color:{name}">HealthSync <span style="color:#6FA8FF">AI</span></div></div>')


def heart_svg(bpm=None, size=18):
    """A red heart that beats at the given heart rate (or a calm 72 BPM)."""
    period = 60.0 / bpm if bpm else 0.83
    return (f'<svg aria-hidden="true" width="{size}" height="{size}" viewBox="0 0 24 24" fill="#E5484D" '
            f'style="flex:none;animation:hsBeat {period:.2f}s ease-in-out infinite"><path d="{HEART_PATH}"/></svg>')


def _ecg_path(width, base, beat_every=230, start=40):
    d, x = f"M0 {base} H{start}", start
    while x + 160 < width:
        pts = [(14, 0), (24, -28), (36, 36), (48, -54), (60, 20), (70, 0)]
        d += "".join(f" L{x + px} {base + py}" for px, py in pts)
        d += f" H{x + 130} L{x + 144} {base - 10} L{x + 158} {base}"
        x += beat_every
        d += f" H{x}"
    return d + f" H{width}"


def ecg_box(label="Live preview"):
    """A small white monitor with a heartbeat line that keeps moving."""
    path = _ecg_path(1200, 80, beat_every=300)
    return (f'<div class="hs-ecgbox" aria-hidden="true"><svg width="1200" height="150" viewBox="0 0 1200 150">'
            f'<path d="{path}" fill="none" stroke="#1E6BFF" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" '
            f'style="filter:drop-shadow(0 0 5px rgba(30,107,255,.5))"/></svg><span class="hs-pill">{html.escape(label)}</span></div>')


def splash_html(tagline):
    """The opening screen: aurora glow, ECG paper, scanning light, beating logo, floating cards and a heartbeat line."""
    line = _ecg_path(1600, 120, beat_every=480, start=260)
    chips = [
        ("left:4%;top:70px", "#EAF2FF", "#1E6BFF", "📷", "ECG photo check", "Phone camera, AI reads it", 0),
        ("right:4%;top:110px", "#FDECEC", "#E5484D", heart_svg(None, 22), "Heart rate", "From the webcam", .8),
        ("left:6%;top:330px", "#E6F7F0", "#0E7A55", "🎙", "Voice intake", "Tell us how you feel", 1.4),
        ("right:6%;top:350px", "#EAF2FF", "#1E6BFF", "🩺", "Doctor confirms", "Every result is reviewed", .4),
    ]
    chip_html = "".join(
        f'<div class="hs-chip" style="{pos};animation-delay:{delay}s"><i style="background:{bg};color:{fg}">{icon}</i>'
        f'<span><b>{t}</b><small>{s}</small></span></div>' for pos, bg, fg, icon, t, s, delay in chips)
    aurora = "".join(
        f'<div class="hs-aurora" style="{pos};width:{w}px;height:{w}px;background:radial-gradient(circle,{c},rgba(255,255,255,0) 68%);'
        f'animation-duration:{d}s"></div>'
        for pos, w, c, d in [("left:10%;top:-140px", 560, "rgba(30,107,255,0.22)", 14),
                             ("right:2%;top:20px", 480, "rgba(47,182,242,0.22)", 17),
                             ("left:35%;bottom:-240px", 620, "rgba(124,140,255,0.16)", 20)])
    return (f'<div class="hs-splash">{aurora}<div class="hs-sweep"></div>'
            f'<svg aria-hidden="true" width="100%" height="220" viewBox="0 0 1600 220" preserveAspectRatio="none" '
            f'style="position:absolute;left:0;bottom:10px;overflow:visible">'
            f'<path d="{line}" fill="none" stroke="#1E6BFF" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round" '
            f'style="stroke-dasharray:3400;animation:hsDrawLong 4.5s ease-in-out infinite;filter:drop-shadow(0 0 6px rgba(30,107,255,.55))"/></svg>'
            f'{chip_html}<div class="hs-splash-c"><div class="hs-logo"><div class="hs-logo-ring"></div>'
            f'<div class="hs-logo-box">{logo_svg(66)}</div></div>'
            f'<span class="hs-pill" style="animation:hsUp .8s ease-out .4s both"><span class="hs-dot" style="background:#0E9F6E"></span>'
            f'<span class="hs-shimmer">AI heart screening</span></span>'
            f'<h1 class="hs-title"><span style="animation-delay:.5s">HealthSync</span> '
            f'<span style="animation-delay:.75s;color:#1E6BFF">AI</span></h1>'
            f'<p class="hs-tagline">{html.escape(tagline)}</p></div></div>')


def tile(label, value, foot="", extra="", delay=0.0, beam=False, bg=None):
    colour = f"background:{bg};" if bg else ""
    inner = (f'<div class="hs-tile" style="{colour}animation-delay:{delay}s"><span class="hs-tile-l">{label}</span>'
             f'<span class="hs-tile-v">{value}</span>{f"<span class=hs-tile-f>{foot}</span>" if foot else ""}{extra}</div>')
    return f'<div class="hs-beam" style="animation-delay:{delay}s">{inner}</div>' if beam else inner


def spark(values, color="#1E6BFF", delay=0.6):
    """A small trend line that draws itself (values = numbers, oldest first)."""
    if not values or max(values) == min(values):
        values = [1, 1] if not values else values + [values[-1]]
        ys = [24 for _ in values]
    else:
        lo, hi = min(values), max(values)
        ys = [30 - 24 * (v - lo) / (hi - lo) for v in values]
    step = 158 / max(len(values) - 1, 1)
    d = "M" + " L".join(f"{2 + i * step:.1f} {y:.1f}" for i, y in enumerate(ys))
    return (f'<svg aria-hidden="true" width="100%" height="34" viewBox="0 0 160 34" preserveAspectRatio="none">'
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" '
            f'vector-effect="non-scaling-stroke" style="stroke-dasharray:400;animation:hsSpark 1.4s ease-out {delay}s both"/></svg>')


def ring(p, colour, track, label):
    """Score circle that fills up (p = 0..1)."""
    off = 314 * (1 - max(0.0, min(1.0, p)))
    return (f'<div style="position:relative;width:118px;height:118px;flex:none">'
            f'<svg role="img" aria-label="{p:.0%} {label}" width="118" height="118" viewBox="0 0 120 120">'
            f'<circle cx="60" cy="60" r="50" fill="none" stroke="{track}" stroke-width="12"/>'
            f'<circle cx="60" cy="60" r="50" fill="none" stroke="{colour}" stroke-width="12" stroke-linecap="round" stroke-dasharray="314" '
            f'stroke-dashoffset="{off:.0f}" transform="rotate(-90 60 60)" style="animation:hsFill 1.6s ease-out .3s both"/></svg>'
            f'<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center">'
            f'<span style="font-size:25px;font-weight:800;color:#0F1E3D">{p:.0%}</span>'
            f'<span style="font-size:12px;color:#5A6B85;font-weight:600">{label}</span></div></div>')


def scan_strip(img_rgb_or_path):
    """The ECG part the AI read, with a blue light scanning across it."""
    try:
        from PIL import Image
        im = Image.open(img_rgb_or_path) if isinstance(img_rgb_or_path, str) else Image.fromarray(img_rgb_or_path)
        im = im.convert("RGB")
        im.thumbnail((900, 300))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80)
        src = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""
    return (f'<div class="hs-scanbox"><img src="{src}" alt="The ECG part the AI read"><div class="hs-scan"></div>'
            f'<span class="hs-pill">AI checked this photo</span></div>')


def steps_html(reviewed, doctor_name=None):
    doc = (f'<li><span class="hs-step-ok">✓</span>Reviewed by {html.escape(doctor_name or "your doctor")}</li>' if reviewed else
           '<li style="font-weight:700"><span class="hs-step-now"></span><span class="hs-shimmer">Waiting for doctor review</span></li>')
    return ('<ol class="hs-steps-t"><li><span class="hs-step-ok">✓</span>Photo taken</li>'
            '<li><span class="hs-step-ok">✓</span>AI checked the ECG</li>' + doc + '</ol>')


STETHOSCOPE = ('<span class="hs-steth"><svg role="img" aria-label="Stethoscope" width="30" height="30" viewBox="0 0 24 24" fill="none" '
               'stroke="#1E6BFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 3H4v5a5 5 0 0 0 10 0V3h-1"/>'
               '<path d="M9 13v2a5 5 0 0 0 10 0v-3"/><circle cx="19" cy="10" r="2.2" fill="#EAF2FF"/></svg></span>')


def live_line(width=300, height=80):
    path = "M0 44 H60 L70 44 L78 34 L86 44 H104 L112 44 L118 14 L126 70 L134 6 L142 58 L150 44 H180 L190 38 L200 44 H300"
    return (f'<svg aria-hidden="true" width="{width}" height="{height}" viewBox="0 0 300 80" style="max-width:100%">'
            f'<path d="{path}" fill="none" stroke="#1E6BFF" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" '
            f'style="stroke-dasharray:700;animation:hsDraw 3s ease-in-out infinite;filter:drop-shadow(0 0 5px rgba(30,107,255,.5))"/></svg>')


def live_pill(text):
    return (f'<span style="display:inline-flex;align-items:center;gap:8px;font-size:13px;color:#0E7A55;font-weight:700">'
            f'<span class="hs-dot" style="background:#0E9F6E;animation:hsLive 1.6s infinite"></span>{html.escape(text)}</span>')


# 4: no side menu before log-in (opening screen and login page)
NO_SIDEBAR_CSS = """<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display: none !important; }
</style>"""

# opening screen only: less empty space at the top, so the whole screen fits without scrolling
SPLASH_PAGE_CSS = """<style>
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 1rem !important; padding-bottom: 0 !important; }
</style>"""


def split_bars(parts):
    """Results split as animated bars: parts = [(label, count, colour, light colour), ...]."""
    total = sum(n for _, n, _, _ in parts) or 1
    stack = "".join(f'<span style="width:{n / total:.1%};background:{c};animation:hsGrow 1.2s ease-out {0.3 + 0.2 * k:.1f}s both"></span>'
                    for k, (_, n, c, _) in enumerate(parts) if n)
    rows = "".join(
        f'<div style="display:flex;align-items:center;gap:12px;animation:hsFeed .5s ease-out {0.5 + 0.15 * k:.2f}s both">'
        f'<span style="width:38px;height:38px;border-radius:11px;background:{light};color:{c};display:flex;align-items:center;'
        f'justify-content:center;font-weight:800;font-size:15px;flex:none">{n}</span>'
        f'<div style="flex:1;display:flex;flex-direction:column;gap:5px"><div style="display:flex;justify-content:space-between;'
        f'font-size:14px"><b>{label}</b><span style="color:#5A6B85;font-weight:600">{n / total:.0%}</span></div>'
        f'<div style="height:7px;border-radius:7px;background:#EEF2F8;overflow:hidden"><div style="width:{n / total:.1%};height:7px;'
        f'border-radius:7px;background:{c};animation:hsGrow 1.2s ease-out {0.6 + 0.15 * k:.2f}s both"></div></div></div></div>'
        for k, (label, n, c, light) in enumerate(parts))
    return (f'<div style="display:flex;align-items:baseline;gap:8px;margin:2px 0 10px"><span style="font-size:34px;font-weight:800;'
            f'color:#0F1E3D">{sum(n for _, n, _, _ in parts)}</span><span style="color:#5A6B85;font-weight:600">checks in total</span></div>'
            f'<div style="display:flex;gap:3px;height:14px;border-radius:8px;overflow:hidden;background:#EEF2F8;margin-bottom:16px">{stack}</div>'
            f'<div style="display:flex;flex-direction:column;gap:12px">{rows}</div>')
