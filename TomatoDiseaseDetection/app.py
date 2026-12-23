# =========================================================
# =========================================================
#
#   🍅  T O M A T O   A I   D O C T O R
#       Professional Enterprise Edition
#
#   -------------------------------------------------------
#   Frontend / UI / UX layer ONLY.
#   All ML logic, model paths, classes, tabs, buttons,
#   graphs and reports remain 100% unchanged.
#
#   -------------------------------------------------------
#   BACKGROUND IMAGE SETUP
#   -------------------------------------------------------
#   1) Create a folder named  assets/  next to app.py
#   2) Save the provided background picture as
#         assets/background.jpg
#   3) Run:  python -m streamlit run app.py
#
#   The image is base64-embedded into the CSS at runtime
#   (Streamlit cannot serve raw local files to the browser).
#   If the file is missing, the app gracefully falls back
#   to a clean botanical gradient.
#
# =========================================================
# =========================================================


# =========================================================
# SECTION 01 — IMPORTS
# =========================================================

import os
import base64

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image


# =========================================================
# SECTION 02 — PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Tomato AI Doctor",
    page_icon="🍅",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# SECTION 03 — APPLICATION CONSTANTS
# =========================================================

# --- File system paths (DO NOT MODIFY) -------------------
MODEL_PATH = "models/tomato_disease_model.keras"

ACCURACY_GRAPH_PATH = "performance/accuracy.png"
LOSS_GRAPH_PATH = "performance/loss.png"
CONFUSION_MATRIX_PATH = "performance/confusion_matrix.png"
CLASSIFICATION_METRICS_PATH = "performance/classification_metrics.png"
CLASSIFICATION_REPORT_PATH = "performance/classification_report.csv"

# --- Background image (UI only) --------------------------
BACKGROUND_IMAGE_PATH = os.path.join("assets", "background.jpg")

# --- Brand constants (UI only) ---------------------------
APP_EMOJI = "🍅"
APP_NAME = "Tomato AI Doctor"
APP_TAGLINE = (
    "AI-powered tomato leaf disease detection "
    "using TensorFlow and MobileNetV2."
)


# =========================================================
# SECTION 04 — BACKGROUND IMAGE LOADER (UI ONLY)
# =========================================================

def load_background_data_uri(path=BACKGROUND_IMAGE_PATH):
    """
    Reads the local background image and returns a base64
    data-URI string that can be embedded directly into CSS.

    Returns an empty string when the file does not exist,
    allowing the CSS gradient fallback to take over.
    """

    if not os.path.exists(path):
        return ""

    extension = os.path.splitext(path)[1].lower()

    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }

    mime = mime_map.get(extension, "image/jpeg")

    with open(path, "rb") as file_handle:
        encoded = base64.b64encode(
            file_handle.read()
        ).decode("utf-8")

    return f"data:{mime};base64,{encoded}"


# =========================================================
# SECTION 05 — DESIGN SYSTEM CSS
# =========================================================

CUSTOM_CSS = """
<style>
/* =========================================================
   01 · DESIGN TOKENS
   ========================================================= */
:root{
--font-main:'Plus Jakarta Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
--ink-900:#0F172A;
--ink-700:#334155;
--ink-500:#64748B;
--ink-300:#CBD5E1;
--green-900:#064E3B;
--green-700:#15803D;
--green-600:#16A34A;
--green-500:#22C55E;
--green-400:#4ADE80;
--green-100:#DCFCE7;
--green-050:#F0FDF4;
--surface:#FFFFFF;
--surface-glass:rgba(255,255,255,0.82);
--border-soft:rgba(226,232,240,0.9);
--shadow-soft:0 10px 30px -12px rgba(2,44,34,0.14);
--shadow-lift:0 18px 44px -14px rgba(2,44,34,0.20);
--radius-lg:24px;
--radius-md:18px;
--radius-sm:14px;
--radius-pill:100px;
--ease-smooth:cubic-bezier(0.4,0,0.2,1);
}

/* =========================================================
   02 · GLOBAL RESET & TYPOGRAPHY
   ========================================================= */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
html{
scroll-behavior:smooth;
}
html,body,[class*="css"]{
font-family:var(--font-main);
}
body{
color:var(--ink-700);
-webkit-font-smoothing:antialiased;
-moz-osx-font-smoothing:grayscale;
}
#MainMenu{visibility:hidden;}
header{visibility:hidden;}
footer{visibility:hidden;}

/* =========================================================
   03 · APP BACKGROUND — IMAGE COVER + FROST OVERLAY
   ========================================================= */
.stApp{
background:
linear-gradient(rgba(246,250,247,0.90),rgba(246,250,247,0.95)),
url('__BACKGROUND_URL__')
center center / cover no-repeat fixed;
}
.main .block-container{
padding-top:2.6rem;
padding-bottom:4rem;
max-width:1220px;
margin:0 auto;
}

/* =========================================================
   04 · CUSTOM SCROLLBARS
   ========================================================= */
::-webkit-scrollbar{
width:10px;
height:10px;
}
::-webkit-scrollbar-track{
background:transparent;
}
::-webkit-scrollbar-thumb{
background:var(--ink-300);
border-radius:var(--radius-pill);
}
::-webkit-scrollbar-thumb:hover{
background:var(--ink-500);
}
*{
scrollbar-width:thin;
scrollbar-color:var(--ink-300) transparent;
}

/* =========================================================
   05 · HERO BANNER
   ========================================================= */
.hero{
position:relative;
overflow:hidden;
padding:3.2rem;
border-radius:var(--radius-lg);
background:linear-gradient(135deg,rgba(240,253,244,0.92),rgba(255,255,255,0.86));
backdrop-filter:blur(16px);
-webkit-backdrop-filter:blur(16px);
border:1px solid var(--border-soft);
box-shadow:var(--shadow-soft);
animation:rise 0.6s var(--ease-smooth) both;
}
.hero::before{
content:"";
position:absolute;
top:-140px;
right:-100px;
width:420px;
height:420px;
border-radius:50%;
background:radial-gradient(circle,rgba(34,197,94,0.16),transparent 70%);
pointer-events:none;
}
.hero::after{
content:"";
position:absolute;
bottom:-160px;
left:-80px;
width:360px;
height:360px;
border-radius:50%;
background:radial-gradient(circle,rgba(74,222,128,0.12),transparent 70%);
pointer-events:none;
}
.hero-eyebrow{
display:inline-flex;
align-items:center;
gap:8px;
background:var(--green-100);
color:var(--green-700);
padding:7px 16px;
border-radius:var(--radius-pill);
font-weight:700;
font-size:0.78rem;
letter-spacing:0.1em;
}
.hero-title{
font-size:3rem;
font-weight:800;
color:var(--green-900);
letter-spacing:-0.03em;
margin:0.7rem 0 0;
line-height:1.08;
}
.hero-sub{
font-size:1.12rem;
color:var(--ink-500);
margin-top:0.7rem;
max-width:760px;
line-height:1.65;
}
.hero-pills{
display:flex;
gap:10px;
flex-wrap:wrap;
margin-top:1.6rem;
}
.pill{
background:rgba(255,255,255,0.9);
border:1px solid #E2E8F0;
border-radius:var(--radius-pill);
padding:9px 18px;
font-size:0.86rem;
font-weight:600;
color:var(--ink-700);
box-shadow:0 1px 2px rgba(0,0,0,0.04);
transition:transform 0.25s var(--ease-smooth),box-shadow 0.25s var(--ease-smooth);
}
.pill:hover{
transform:translateY(-2px);
box-shadow:0 8px 18px -8px rgba(2,44,34,0.18);
}
.pill b{
color:var(--green-700);
}

/* =========================================================
   06 · TABS — PILL NAVIGATION
   ========================================================= */
.stTabs [data-baseweb="tab-list"]{
gap:10px;
border-bottom:none;
margin-bottom:2.2rem;
}
.stTabs [data-baseweb="tab"]{
background:var(--surface-glass);
backdrop-filter:blur(10px);
border-radius:var(--radius-pill);
padding:11px 26px;
color:var(--ink-500);
font-weight:600;
font-size:0.95rem;
border:1px solid #E2E8F0;
transition:all 0.25s var(--ease-smooth);
}
.stTabs [data-baseweb="tab"]:hover{
transform:translateY(-2px);
border-color:#86EFAC;
color:var(--green-700);
}
.stTabs [aria-selected="true"]{
background:linear-gradient(135deg,var(--green-500),var(--green-600)) !important;
color:#FFFFFF !important;
border-color:transparent !important;
box-shadow:0 10px 24px -8px rgba(34,197,94,0.5) !important;
transform:translateY(-2px);
}
.stTabs [data-baseweb="tab-highlight"]{
display:none;
}

/* =========================================================
   07 · SECTION HEADERS
   ========================================================= */
.sec{
display:flex;
align-items:center;
gap:14px;
margin:0 0 1.5rem;
}
.sec .ico{
width:46px;
height:46px;
display:flex;
align-items:center;
justify-content:center;
border-radius:var(--radius-sm);
background:linear-gradient(135deg,var(--green-100),#BBF7D0);
font-size:1.3rem;
box-shadow:inset 0 0 0 1px rgba(22,163,74,0.15);
flex-shrink:0;
}
.sec h2,.sec h3{
margin:0;
color:var(--ink-900);
font-weight:800;
letter-spacing:-0.01em;
}
.sec .sub{
display:block;
color:var(--ink-500);
font-size:0.9rem;
font-weight:500;
margin-top:2px;
}

/* =========================================================
   08 · FILE UPLOADER — PREMIUM DROPZONE
   ========================================================= */
[data-testid="stFileUploader"]{
background:var(--surface-glass);
backdrop-filter:blur(12px);
border:2px dashed var(--ink-300);
border-radius:20px;
padding:2.4rem;
transition:all 0.3s var(--ease-smooth);
}
[data-testid="stFileUploader"]:hover{
border-color:var(--green-500);
background:var(--green-050);
box-shadow:0 12px 28px -14px rgba(34,197,94,0.35);
}
[data-testid="stFileUploader"] label{
color:var(--ink-700);
font-weight:700;
font-size:1rem;
}
[data-testid="stFileUploader"] svg{
color:var(--green-600);
}

/* =========================================================
   09 · PRIMARY BUTTON — SHINE SWEEP
   ========================================================= */
.stButton > button{
position:relative;
overflow:hidden;
background:linear-gradient(135deg,var(--green-600),var(--green-700));
color:#FFFFFF;
border:none;
border-radius:var(--radius-sm);
padding:15px 28px;
font-weight:700;
font-size:1rem;
letter-spacing:0.02em;
box-shadow:0 12px 24px -10px rgba(22,163,74,0.55);
transition:all 0.3s var(--ease-smooth);
}
.stButton > button:hover{
transform:translateY(-3px);
box-shadow:0 18px 34px -10px rgba(22,163,74,0.6);
}
.stButton > button:active{
transform:translateY(-1px);
}
.stButton > button::after{
content:"";
position:absolute;
top:0;
left:-80%;
width:60%;
height:100%;
background:linear-gradient(120deg,transparent,rgba(255,255,255,0.35),transparent);
transform:skewX(-20deg);
transition:left 0.6s ease;
}
.stButton > button:hover::after{
left:120%;
}
.stButton > button:focus{
outline:3px solid rgba(34,197,94,0.35);
outline-offset:2px;
}

/* =========================================================
   10 · KPI METRIC CARDS
   ========================================================= */
[data-testid="stMetric"]{
background:var(--surface-glass);
backdrop-filter:blur(12px);
padding:1.5rem 1.7rem;
border-radius:var(--radius-md);
border:1px solid #E2E8F0;
box-shadow:var(--shadow-soft);
transition:transform 0.25s var(--ease-smooth),box-shadow 0.25s var(--ease-smooth);
}
[data-testid="stMetric"]:hover{
transform:translateY(-3px);
box-shadow:var(--shadow-lift);
}
[data-testid="stMetricLabel"]{
color:var(--ink-500);
font-weight:700;
text-transform:uppercase;
font-size:0.72rem;
letter-spacing:0.12em;
}
[data-testid="stMetricValue"]{
color:var(--green-900);
font-weight:800;
font-size:2.4rem;
letter-spacing:-0.02em;
}

/* =========================================================
   11 · PROGRESS BARS
   ========================================================= */
[role="progressbar"]{
height:12px !important;
background:#E2E8F0 !important;
border-radius:var(--radius-pill) !important;
overflow:hidden;
box-shadow:inset 0 1px 2px rgba(0,0,0,0.06);
}
[role="progressbar"] > div{
background:linear-gradient(90deg,var(--green-400),var(--green-600)) !important;
border-radius:var(--radius-pill) !important;
}
.bar{
height:12px;
background:#E2E8F0;
border-radius:var(--radius-pill);
overflow:hidden;
box-shadow:inset 0 1px 2px rgba(0,0,0,0.06);
}
.bar > div{
height:100%;
border-radius:var(--radius-pill);
}
.bar-g1 > div{
background:linear-gradient(90deg,var(--green-400),var(--green-600));
}
.bar-g2 > div{
background:linear-gradient(90deg,#60A5FA,#2563EB);
}
.bar-g3 > div{
background:linear-gradient(90deg,#94A3B8,#64748B);
}

/* =========================================================
   12 · IMAGES — FRAMED & LIFTED
   ========================================================= */
.stImage > div > div > img{
border-radius:var(--radius-md);
border:1px solid #E2E8F0;
box-shadow:0 16px 34px -16px rgba(2,44,34,0.22);
transition:transform 0.3s var(--ease-smooth),box-shadow 0.3s var(--ease-smooth);
}
.stImage > div > div > img:hover{
transform:scale(1.012);
box-shadow:0 22px 44px -16px rgba(2,44,34,0.28);
}

/* =========================================================
   13 · GLASS CARDS
   ========================================================= */
.glass-card{
background:var(--surface-glass);
backdrop-filter:blur(14px);
-webkit-backdrop-filter:blur(14px);
border:1px solid var(--border-soft);
border-radius:20px;
padding:2rem;
box-shadow:var(--shadow-soft);
animation:rise 0.5s var(--ease-smooth) both;
transition:transform 0.25s var(--ease-smooth),box-shadow 0.25s var(--ease-smooth);
}
.glass-card:hover{
transform:translateY(-2px);
box-shadow:var(--shadow-lift);
}

/* =========================================================
   14 · BADGES & LIVE DOT
   ========================================================= */
.badge{
display:inline-flex;
align-items:center;
gap:8px;
background:var(--green-100);
color:var(--green-700);
padding:7px 16px;
border-radius:var(--radius-pill);
font-weight:700;
font-size:0.82rem;
letter-spacing:0.06em;
}
.dot{
width:8px;
height:8px;
border-radius:50%;
background:var(--green-500);
animation:pulse 2s infinite;
}

/* =========================================================
   15 · CALLOUTS
   ========================================================= */
.callout{
background:rgba(248,250,252,0.92);
border-left:4px solid var(--green-500);
padding:1.15rem 1.5rem;
border-radius:0 var(--radius-sm) var(--radius-sm) 0;
margin-top:1.5rem;
color:var(--ink-700);
font-weight:500;
line-height:1.7;
}

/* =========================================================
   16 · STAT CHIPS
   ========================================================= */
.chipgrid{
display:flex;
gap:12px;
flex-wrap:wrap;
margin-top:1.5rem;
}
.chip{
flex:1;
min-width:150px;
background:rgba(255,255,255,0.92);
border:1px solid #E2E8F0;
border-radius:16px;
padding:1.1rem 1.3rem;
box-shadow:0 8px 18px -10px rgba(2,44,34,0.14);
transition:transform 0.25s var(--ease-smooth),box-shadow 0.25s var(--ease-smooth);
}
.chip:hover{
transform:translateY(-3px);
box-shadow:0 14px 26px -10px rgba(2,44,34,0.2);
}
.chip .k{
font-size:0.72rem;
font-weight:700;
letter-spacing:0.1em;
color:var(--ink-500);
text-transform:uppercase;
}
.chip .v{
font-size:1.55rem;
font-weight:800;
color:var(--green-900);
margin-top:0.25rem;
letter-spacing:-0.02em;
}

/* =========================================================
   17 · DATAFRAME
   ========================================================= */
.stDataFrame{
border-radius:var(--radius-md);
border:1px solid #E2E8F0 !important;
overflow:hidden;
box-shadow:var(--shadow-soft);
}

/* =========================================================
   18 · DIVIDERS & FOOTER
   ========================================================= */
hr{
border:none;
height:1px;
background:linear-gradient(90deg,transparent,var(--ink-300),transparent);
margin:2.4rem 0;
}
.footer{
text-align:center;
padding:3rem 0 1rem 0;
color:var(--ink-500);
font-size:0.85rem;
font-weight:600;
letter-spacing:0.08em;
}

/* =========================================================
   19 · KEYFRAME ANIMATIONS
   ========================================================= */
@keyframes rise{
from{
opacity:0;
transform:translateY(14px);
}
to{
opacity:1;
transform:translateY(0);
}
}
@keyframes pulse{
0%{
box-shadow:0 0 0 0 rgba(34,197,94,0.6);
}
70%{
box-shadow:0 0 0 10px rgba(34,197,94,0);
}
100%{
box-shadow:0 0 0 0 rgba(34,197,94,0);
}
}

/* =========================================================
   20 · RESPONSIVE RULES
   ========================================================= */
@media (max-width:900px){
.hero{
padding:2.2rem;
}
.hero-title{
font-size:2.2rem;
}
.main .block-container{
padding-top:1.6rem;
}
}
@media (max-width:600px){
.hero{
padding:1.6rem;
}
.hero-title{
font-size:1.8rem;
}
.hero-pills{
gap:8px;
}
.pill{
padding:7px 12px;
font-size:0.78rem;
}
}

/* =========================================================
   21 · ACCESSIBILITY — REDUCED MOTION
   ========================================================= */
@media (prefers-reduced-motion:reduce){
*,*::before,*::after{
animation-duration:0.01ms !important;
animation-iteration-count:1 !important;
transition-duration:0.01ms !important;
}
}
</style>
"""


# =========================================================
# SECTION 06 — THEME INJECTION
# =========================================================

def inject_theme():
    """
    Injects the design-system CSS into the page.
    The background image is embedded as a base64 data-URI.
    """

    background_uri = load_background_data_uri()

    st.markdown(
        CUSTOM_CSS.replace(
            "__BACKGROUND_URL__",
            background_uri
        ),
        unsafe_allow_html=True
    )


# =========================================================
# SECTION 07 — CLASS NAMES (DO NOT MODIFY)
# =========================================================

class_names = [
    "Bacterial_spot",
    "Early_blight",
    "Late_blight",
    "Leaf_Mold",
    "Septoria_leaf_spot",
    "Spider_mites Two-spotted_spider_mite",
    "Target_Spot",
    "Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato_mosaic_virus",
    "healthy",
    "powdery_mildew"
]


# =========================================================
# SECTION 08 — MODEL LOADING (DO NOT MODIFY)
# =========================================================

@st.cache_resource
def load_model():
    """
    Loads the pre-trained MobileNetV2 tomato disease model.
    Cached so it is loaded exactly once per session.
    """

    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


# =========================================================
# SECTION 09 — DISEASE INFORMATION (DO NOT MODIFY)
# =========================================================

disease_info = {

    "Bacterial_spot":
        "Bacterial Spot causes dark spots on tomato leaves and fruit.",

    "Early_blight":
        "Early Blight causes dark circular spots and yellowing of older leaves.",

    "Late_blight":
        "Late Blight can produce large dark lesions on tomato leaves.",

    "Leaf_Mold":
        "Leaf Mold commonly causes yellow areas on leaves.",

    "Septoria_leaf_spot":
        "Septoria Leaf Spot produces many small circular spots.",

    "Spider_mites Two-spotted_spider_mite":
        "Spider mites can cause yellowing and stippling of tomato leaves.",

    "Target_Spot":
        "Target Spot produces circular lesions with concentric rings.",

    "Tomato_Yellow_Leaf_Curl_Virus":
        "This virus can cause leaf curling, yellowing and stunted growth.",

    "Tomato_mosaic_virus":
        "Tomato Mosaic Virus can cause mottled or mosaic patterns.",

    "healthy":
        "The model considers this tomato leaf healthy.",

    "powdery_mildew":
        "Powdery Mildew produces white powder-like growth on leaves."
}


# =========================================================
# SECTION 10 — UI COMPONENT HELPERS (FRONTEND ONLY)
# =========================================================

def render_hero():
    """Renders the hero banner with brand pills."""

    st.markdown("""
<div class="hero">
<span class="hero-eyebrow">🌱 AGRIVISION · DEEP LEARNING PLATFORM</span>
<h1 class="hero-title">🍅 Tomato AI Doctor</h1>
<p class="hero-sub">AI-powered tomato leaf disease detection using TensorFlow and MobileNetV2.</p>
<div class="hero-pills">
<span class="pill">🧠 <b>MobileNetV2</b></span>
<span class="pill">🏷️ <b>11</b> Classes</span>
<span class="pill">🎯 <b>89.12%</b> Accuracy</span>
<span class="pill">🖼️ <b>32,534</b> Images</span>
</div>
</div>
""", unsafe_allow_html=True)


def render_section_header(icon, title, subtitle=None):
    """Renders a consistent section header with icon tile."""

    sub_html = ""

    if subtitle:
        sub_html = f'<span class="sub">{subtitle}</span>'

    st.markdown(
        f'<div class="sec"><div class="ico">{icon}</div>'
        f'<div><h2>{title}</h2>{sub_html}</div></div>',
        unsafe_allow_html=True
    )


def render_sub_header(icon, title):
    """Renders a smaller sub-section header."""

    st.markdown(
        f'<div class="sec"><div class="ico">{icon}</div>'
        f'<div><h3>{title}</h3></div></div>',
        unsafe_allow_html=True
    )


def render_stat_chip(label, value):
    """Renders a single KPI stat chip."""

    st.markdown(
        f'<div class="chip" style="height:100%;">'
        f'<div class="k">{label}</div>'
        f'<div class="v">{value}</div></div>',
        unsafe_allow_html=True
    )


def render_prediction_card(predicted_class, confidence, info_text):
    """Renders the main AI diagnosis result card."""

    display_name = predicted_class.replace("_", " ")

    bar_width = min(int(confidence), 100)

    st.markdown(f"""
<div class="glass-card">
<div class="badge"><span class="dot"></span>AI DIAGNOSIS COMPLETE</div>
<h1 style="margin:0.5rem 0 0;color:#064E3B;font-size:2.5rem;font-weight:800;letter-spacing:-0.02em;text-transform:capitalize;">{display_name}</h1>
<div style="margin-top:1.5rem;">
<div style="display:flex;justify-content:space-between;margin-bottom:8px;font-weight:700;color:#475569;">
<span>Model Confidence</span>
<span style="color:#16A34A;font-size:1.2rem;">{confidence:.2f}%</span>
</div>
<div class="bar bar-g1"><div style="width:{bar_width}%"></div></div>
</div>
<div class="callout"><b>💡 Clinical Details:</b><br>{info_text}</div>
</div>
""", unsafe_allow_html=True)


def render_top3_row(name, score, rank):
    """Renders one differential-diagnosis probability row."""

    bar_width = min(int(score), 100)

    bar_class = f"bar-g{rank}"

    st.markdown(f"""
<div class="glass-card" style="padding:1.3rem 1.5rem;margin-bottom:1rem;">
<div style="display:flex;justify-content:space-between;margin-bottom:10px;font-weight:700;color:#334155;">
<span>{name}</span>
<span style="color:#16A34A;">{score:.2f}%</span>
</div>
<div class="bar {bar_class}" style="height:10px;"><div style="width:{bar_width}%"></div></div>
</div>
""", unsafe_allow_html=True)


def render_graph_section(icon, title, path):
    """Renders a graph header and the graph image if present."""

    render_sub_header(icon, title)

    if os.path.exists(path):
        st.image(path, use_container_width=True)


def render_about_overview():
    """Renders the About overview glass card with stat chips."""

    st.markdown("""
<div class="glass-card">
<h2 style="margin:0;color:#064E3B;font-weight:800;">🍅 Tomato Disease Detection</h2>
<p style="margin:0.9rem 0 0;color:#475569;font-size:1.05rem;line-height:1.7;">This project uses deep learning to identify tomato leaf diseases from images. It is designed as a comprehensive agricultural assistant tool.</p>
<div class="chipgrid">
<div class="chip"><div class="k">Classes</div><div class="v">11</div></div>
<div class="chip"><div class="k">Training Images</div><div class="v">25,851</div></div>
<div class="chip"><div class="k">Validation Images</div><div class="v">6,683</div></div>
<div class="chip"><div class="k">Val Accuracy</div><div class="v">89.12%</div></div>
</div>
</div>
""", unsafe_allow_html=True)


def render_about_tech():
    """Renders the technology stack card."""

    st.markdown("""
<div class="glass-card" style="height:100%;">
<h3 style="margin:0 0 1rem;color:#16A34A;font-weight:800;">🛠 Technology Stack</h3>
<ul style="margin:0;padding-left:1.2rem;color:#334155;line-height:2.15;font-weight:500;">
<li>Python & Streamlit</li>
<li>TensorFlow & Keras</li>
<li>MobileNetV2 Architecture</li>
<li>NumPy, Pandas, Matplotlib, Scikit-learn</li>
</ul>
</div>
""", unsafe_allow_html=True)


def render_about_dataset():
    """Renders the dataset specification card."""

    st.markdown("""
<div class="glass-card" style="height:100%;">
<h3 style="margin:0 0 1rem;color:#16A34A;font-weight:800;">📊 Dataset Specifications</h3>
<ul style="margin:0;padding-left:1.2rem;color:#334155;line-height:2.15;font-weight:500;">
<li><strong>Classes:</strong> 11 Distinct Categories</li>
<li><strong>Training:</strong> 25,851 Images</li>
<li><strong>Validation:</strong> 6,683 Images</li>
<li><strong>Architecture:</strong> Transfer Learning</li>
</ul>
</div>
""", unsafe_allow_html=True)


def render_footer():
    """Renders the application footer."""

    st.markdown("""
<div class="footer">🍅 TOMATO AI DOCTOR &nbsp;•&nbsp; POWERED BY TENSORFLOW + MOBILENETV2 + STREAMLIT</div>
""", unsafe_allow_html=True)


# =========================================================
# SECTION 11 — APPLICATION BOOTSTRAP
# =========================================================

inject_theme()

render_hero()

st.divider()


# =========================================================
# SECTION 12 — TABS (STRUCTURE UNCHANGED)
# =========================================================

tab1, tab2, tab3 = st.tabs([
    "🔍 Disease Detection",
    "📊 Model Performance",
    "ℹ️ About Project"
])


# =========================================================
# SECTION 13 — TAB 1 · DISEASE DETECTION
# =========================================================

with tab1:

    render_section_header(
        "🍃",
        "Detect Tomato Leaf Disease",
        "Upload a clear leaf photo for the most accurate diagnosis."
    )

    uploaded_file = st.file_uploader(
        "Upload a tomato leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1.2])

        with col1:

            render_sub_header("📸", "Uploaded Image")

            st.image(image, use_container_width=True)

        with col2:

            render_sub_header("🧠", "AI Prediction")

            if st.button("🔍 Analyze Leaf", use_container_width=True):

                with st.spinner("Analyzing tomato leaf..."):

                    image_resized = image.resize((224, 224))

                    image_array = np.array(image_resized)

                    image_array = np.expand_dims(image_array, axis=0)

                    predictions = model.predict(image_array, verbose=0)[0]

                    predicted_index = np.argmax(predictions)

                    predicted_class = class_names[predicted_index]

                    confidence = predictions[predicted_index] * 100

                render_prediction_card(
                    predicted_class,
                    confidence,
                    disease_info[predicted_class]
                )

                render_sub_header("📊", "Differential Diagnosis (Top 3)")

                top_indices = np.argsort(predictions)[-3:][::-1]

                for rank, index in enumerate(top_indices, start=1):

                    name = class_names[index].replace("_", " ").title()

                    score = predictions[index] * 100

                    render_top3_row(name, score, rank)


# =========================================================
# SECTION 14 — TAB 2 · MODEL PERFORMANCE
# =========================================================

with tab2:

    render_section_header(
        "📊",
        "Model Performance",
        "Training and evaluation analytics for the MobileNetV2 model."
    )

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric("Validation Accuracy", "89.12%")

    with m2:
        render_stat_chip("Training Images", "25,851")

    with m3:
        render_stat_chip("Validation Images", "6,683")

    st.write("The model was trained using MobileNetV2 transfer learning.")

    st.divider()

    render_graph_section("📈", "Training vs Validation Accuracy", ACCURACY_GRAPH_PATH)

    render_graph_section("📉", "Training vs Validation Loss", LOSS_GRAPH_PATH)

    render_graph_section("🔥", "Confusion Matrix", CONFUSION_MATRIX_PATH)

    render_graph_section("📊", "Precision, Recall and F1-Score", CLASSIFICATION_METRICS_PATH)

    render_sub_header("📋", "Classification Report")

    if os.path.exists(CLASSIFICATION_REPORT_PATH):

        report_df = pd.read_csv(CLASSIFICATION_REPORT_PATH, index_col=0)

        st.dataframe(report_df, use_container_width=True)


# =========================================================
# SECTION 15 — TAB 3 · ABOUT PROJECT
# =========================================================

with tab3:

    render_section_header(
        "ℹ️",
        "About This Project",
        "Architecture, dataset and technology overview."
    )

    render_about_overview()

    about_col1, about_col2 = st.columns(2)

    with about_col1:
        render_about_tech()

    with about_col2:
        render_about_dataset()


# =========================================================
# SECTION 16 — FOOTER
# =========================================================

render_footer()


# =========================================================
# END OF APPLICATION
# =========================================================