"""
NaviSense AI — v5 · Premium multi-view interface (Arabic / English · Dark / Light)
Run:  streamlit run app.py

Pages : Overview · Live Assistant · Analytics & Log · Model & Safety
Self-contained: no dependency on navisense.ui_components.

Engineering fixes vs earlier drafts
  • Graph + models cached (st.cache_resource) — no reload per question.
  • All user/model text is HTML-escaped (XSS-safe).
  • Spoken answer autoplays once per answer, not on every rerun.
  • Pipeline wrapped in try/except; voice auto-run no longer "burns" a recording.
  • Settings survive page switches (widget-key keep-alive).
  • Image EXIF-fix + downscale, capped history, quick questions, exports (TXT/JSON/CSV).
  • Accessibility: aria-live answers, focus rings, reduced motion, lang/dir.
"""
from __future__ import annotations

import base64
import html
import inspect
import io
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st

st.set_page_config(
    page_title="NaviSense AI — Assistive Vision & Voice",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("navisense.ui")

PROJECT_ROOT = Path(__file__).resolve().parent
MAX_HISTORY = 20
MAX_IMAGE_SIDE = 1280
PAGES = ["Overview", "Live Assistant", "Analytics & Log", "Model & Safety"]

# ---------------------------------------------------------------------------
# Backend import (friendly error instead of a traceback)
# ---------------------------------------------------------------------------
try:
    from navisense.agent.graph import build_navisense_graph
    from navisense.components.live_cam_mic import live_cam_mic
    from navisense.config import get_settings

    settings = get_settings()
    BACKEND_ERROR: str | None = None
except Exception as exc:  # noqa: BLE001
    settings, BACKEND_ERROR = None, str(exc)


def cfg(name: str, default: Any = "") -> Any:
    return getattr(settings, name, default) if settings is not None else default


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
def _default_api_key() -> str:
    if cfg("has_gemini_key", False):
        return str(cfg("google_api_key", ""))
    try:
        return str(st.secrets.get("GOOGLE_API_KEY", "")).strip()
    except Exception:
        return ""


DEFAULTS: dict[str, Any] = {
    "ui_lang": "ar",
    "dark_mode": True,
    "active_page": "Live Assistant",
    "history": [],
    "last_result": None,
    "last_error": None,
    "run_logs": [],
    "last_voice_hash": None,
    "played_rid": None,
    "api_key": _default_api_key(),
    "lang_pref": "Auto",
    "yolo_conf": float(cfg("yolo_confidence_threshold", 0.35) or 0.35),
    "use_vlm": True,
    "enable_tts": True,
    "autoplay": True,
    "auto_run_voice": True,
    "show_boxes": True,
    "downscale": True,
    "tts_rate_pct": 0,
    "demo_image_bytes": None,
    "last_image": None,
    "text_q": "",
    "auto_ask": False,
    "last_live_event": None,
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

# Streamlit drops widget-bound keys on pages where the widget isn't drawn.
# Re-assigning them each run keeps the settings alive across page switches.
PERSIST = ["api_key", "lang_pref", "yolo_conf", "use_vlm", "enable_tts", "autoplay",
           "auto_run_voice", "show_boxes", "downscale", "tts_rate_pct"]
for _k in PERSIST:
    st.session_state[_k] = st.session_state[_k]

IS_AR = st.session_state["ui_lang"] == "ar"
DARK = st.session_state["dark_mode"]


def t(ar: str, en: str) -> str:
    return ar if IS_AR else en


def esc(text: Any) -> str:
    return html.escape(str(text if text is not None else "")).replace("\n", "<br>")


def wide(fn) -> dict[str, Any]:
    try:
        if "width" in inspect.signature(fn).parameters:
            return {"width": "stretch"}
    except (TypeError, ValueError):
        pass
    return {"use_container_width": True}


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
def cb_lang() -> None:
    st.session_state["ui_lang"] = "en" if st.session_state["ui_lang"] == "ar" else "ar"


def cb_theme() -> None:
    st.session_state["dark_mode"] = not st.session_state["dark_mode"]


def cb_go(page: str) -> None:
    st.session_state["active_page"] = page


def cb_clear() -> None:
    st.session_state.update(history=[], last_result=None, last_error=None, text_q="")


def cb_quick(question: str) -> None:
    st.session_state["text_q"] = question.split(" ", 1)[-1]
    st.session_state["auto_ask"] = True


# ===========================================================================
# THEME
# ===========================================================================
LIGHT_T = {
    "text": "#131a33", "soft": "#3b4566", "muted": "#66708f",
    "bg": "#f4f6fb", "g1": "rgba(224,80,127,.08)", "g2": "rgba(59,130,246,.08)", "dot": "rgba(19,26,51,.035)",
    "surface": "rgba(255,255,255,.86)", "solid": "#ffffff", "input": "rgba(255,255,255,.80)",
    "border": "rgba(19,26,51,.09)", "border2": "rgba(19,26,51,.17)",
    "sh-sm": "0 2px 8px rgba(19,26,51,.06)", "sh": "0 8px 30px rgba(19,26,51,.08)", "sh-lg": "0 24px 64px rgba(19,26,51,.15)",
    "nav": "rgba(255,255,255,.90)", "hud": "linear-gradient(160deg,#ffffff,#eef1fa)",
    "stage": "#f1f4fb", "tile": "rgba(19,26,51,.035)",
    "ans-bg": "linear-gradient(135deg,rgba(224,80,127,.08),rgba(59,130,246,.04))", "ans-bd": "rgba(224,80,127,.38)",
    "blue-bg": "#e8f0ff", "blue-fg": "#1d4ed8", "blue-bd": "rgba(59,130,246,.28)",
    "rose-bg": "#fdecf3", "rose-fg": "#be2d5f", "rose-bd": "rgba(224,80,127,.30)",
    "green-bg": "#ecfdf5", "green-fg": "#065f46", "green-bd": "rgba(16,185,129,.28)",
    "amber-bg": "#fffbeb", "amber-fg": "#92400e", "amber-bd": "rgba(245,158,11,.34)",
    "red-bg": "#fef2f2", "red-fg": "#991b1b", "red-bd": "rgba(239,68,68,.26)",
    "skel-a": "rgba(148,163,184,.14)", "skel-b": "rgba(148,163,184,.30)", "gold": "#b8892b",
}
DARK_T = {
    "text": "#eef1fb", "soft": "#c3cae0", "muted": "#8b95b3",
    "bg": "#0a1022", "g1": "rgba(224,80,127,.11)", "g2": "rgba(59,130,246,.11)", "dot": "rgba(255,255,255,.03)",
    "surface": "rgba(22,30,56,.78)", "solid": "#182140", "input": "rgba(30,40,72,.62)",
    "border": "rgba(255,255,255,.08)", "border2": "rgba(255,255,255,.17)",
    "sh-sm": "0 2px 8px rgba(0,0,0,.35)", "sh": "0 8px 30px rgba(0,0,0,.45)", "sh-lg": "0 24px 64px rgba(0,0,0,.60)",
    "nav": "rgba(16,23,46,.90)", "hud": "linear-gradient(160deg,#1b2445,#141b36)",
    "stage": "#11182f", "tile": "rgba(255,255,255,.045)",
    "ans-bg": "linear-gradient(135deg,rgba(224,80,127,.15),rgba(59,130,246,.07))", "ans-bd": "rgba(224,80,127,.48)",
    "blue-bg": "rgba(59,130,246,.16)", "blue-fg": "#9cc2ff", "blue-bd": "rgba(59,130,246,.38)",
    "rose-bg": "rgba(224,80,127,.16)", "rose-fg": "#f58aae", "rose-bd": "rgba(224,80,127,.40)",
    "green-bg": "rgba(16,185,129,.15)", "green-fg": "#6ee7b7", "green-bd": "rgba(16,185,129,.36)",
    "amber-bg": "rgba(245,158,11,.14)", "amber-fg": "#fcd34d", "amber-bd": "rgba(245,158,11,.38)",
    "red-bg": "rgba(239,68,68,.15)", "red-fg": "#fca5a5", "red-bd": "rgba(239,68,68,.38)",
    "skel-a": "rgba(148,163,184,.10)", "skel-b": "rgba(148,163,184,.24)", "gold": "#e6c26a",
}

STATIC = ("--ns-primary:#e0507f;--ns-primary-2:#c23a69;--ns-glow:rgba(224,80,127,.38);"
          "--ns-soft:rgba(224,80,127,.16);--ns-blue:#3b82f6;--ns-amber:#f59e0b;"
          "--ns-r:20px;--ns-r-sm:12px;--ns-ease:cubic-bezier(.4,0,.2,1);")

FONT_IMPORT = ("@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@300;400;600;700;900"
               "&family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');")

CSS = r"""
html, body, [class*="css"] { font-family:"Cairo","Inter",system-ui,sans-serif !important; -webkit-font-smoothing:antialiased; }
[data-testid="stAppViewContainer"] {
  background: radial-gradient(circle at 12% 8%, var(--ns-g1) 0%, transparent 42%),
              radial-gradient(circle at 88% 92%, var(--ns-g2) 0%, transparent 42%), var(--ns-bg);
  background-attachment: fixed;
}
[data-testid="stAppViewContainer"]::before { content:""; position:fixed; inset:0; pointer-events:none; z-index:0;
  background-image:radial-gradient(circle at 1px 1px, var(--ns-dot) 1px, transparent 0); background-size:30px 30px; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; }
[data-testid="stDecoration"] { display:none; }
[data-testid="stMainBlockContainer"], .block-container { padding-top:.8rem; max-width:1280px; }
[data-testid="stMarkdownContainer"], .stTextInput input { unicode-bidi:plaintext; }
h1,h2,h3,h4 { letter-spacing:-.02em; color:var(--ns-text) !important; }
p, label, li, [data-testid="stCaptionContainer"] { color:var(--ns-soft); }
:focus-visible { outline:3px solid var(--ns-primary) !important; outline-offset:2px !important; }
hr { border-color:var(--ns-border) !important; }
@keyframes up { from{opacity:0;transform:translateY(12px)} to{opacity:1;transform:none} }
@keyframes pop { from{opacity:0;transform:scale(.97) translateY(8px)} to{opacity:1;transform:none} }
@keyframes shimmer { to{background-position:200% 0} }
@keyframes float { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-7px)} }
@keyframes pulse { 0%{box-shadow:0 0 0 0 var(--ns-glow)} 70%{box-shadow:0 0 0 12px transparent} 100%{box-shadow:0 0 0 0 transparent} }
@keyframes skel { 0%{background-position:200% 0} 100%{background-position:-200% 0} }

/* ---------- NAVBAR ---------- */
.st-key-navbar { position:sticky; top:.4rem; z-index:999; background:var(--ns-nav); border:1px solid var(--ns-border);
  border-radius:18px; padding:.5rem .9rem; margin-bottom:1.1rem; box-shadow:var(--ns-sh);
  backdrop-filter:blur(18px) saturate(160%); -webkit-backdrop-filter:blur(18px) saturate(160%); }
.st-key-navbar [data-testid="stHorizontalBlock"] { align-items:center; gap:.6rem; }
.st-key-navbar .stButton > button { padding:.45rem .7rem !important; font-size:.9rem !important; min-height:0 !important; }
.st-key-navbar [data-testid="stRadio"] [role="radiogroup"] { gap:.25rem; justify-content:center; flex-wrap:wrap; }
.st-key-navbar [data-testid="stRadio"] label { padding:.4rem .9rem; border-radius:10px; margin:0; cursor:pointer; transition:all .2s var(--ns-ease); }
.st-key-navbar [data-testid="stRadio"] label > div:first-child { display:none; }
.st-key-navbar [data-testid="stRadio"] label p { font-weight:600; font-size:.92rem; margin:0; }
.st-key-navbar [data-testid="stRadio"] label:hover { background:var(--ns-tile); }
.st-key-navbar [data-testid="stRadio"] label:has(input:checked) { background:var(--ns-soft); box-shadow:inset 0 0 0 1px var(--ns-rose-bd); }
.st-key-navbar [data-testid="stRadio"] label:has(input:checked) * { color:var(--ns-rose-fg) !important; }
.ns-brand { display:flex; align-items:center; gap:.6rem; font-weight:800; font-size:1.1rem; color:var(--ns-text); white-space:nowrap; }
.ns-logo { width:36px; height:36px; border-radius:11px; display:grid; place-items:center; font-size:1.15rem;
  background:linear-gradient(135deg,#0b1224,#1b2445); border:1px solid var(--ns-border2); box-shadow:0 0 18px var(--ns-glow); }

/* ---------- TYPE ---------- */
.ns-eyebrow { font-family:"JetBrains Mono",ui-monospace,monospace; font-size:.74rem; letter-spacing:.17em;
  text-transform:uppercase; color:var(--ns-muted); margin:0 0 .7rem; }
.ns-h1 { font-size:clamp(2rem,4.4vw,3.4rem); line-height:1.15; font-weight:800; letter-spacing:-.03em; color:var(--ns-text); margin:0 0 1rem; }
.ns-h1 em { font-style:normal; background:linear-gradient(135deg,var(--ns-primary),#8b5cf6 80%); -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; }
.ns-h2 { font-size:1.45rem; font-weight:800; margin:0 0 .3rem; color:var(--ns-text); }
.ns-lead { font-size:1.06rem; line-height:1.9; color:var(--ns-muted); max-width:36rem; margin:0 0 1.4rem; }
.ns-section { margin:2.2rem 0 1rem; }
.ns-muted { color:var(--ns-muted); font-size:.9rem; }
.ns-mono { font-family:"JetBrains Mono",ui-monospace,monospace; }
.ns-rule { width:90px; height:3px; border-radius:99px; background:linear-gradient(90deg,var(--ns-gold),transparent); margin:.6rem 0 0; }

/* ---------- BUTTONS ---------- */
.stButton > button, .stDownloadButton > button { font-weight:600 !important; font-size:.98rem !important; padding:.62rem 1.1rem !important;
  border-radius:var(--ns-r-sm) !important; border:1px solid var(--ns-border2) !important; background:var(--ns-solid) !important;
  color:var(--ns-text) !important; transition:all .25s var(--ns-ease) !important; }
.stButton > button p, .stDownloadButton > button p { color:inherit !important; }
.stButton > button:hover, .stDownloadButton > button:hover { transform:translateY(-2px); box-shadow:var(--ns-sh); border-color:var(--ns-primary) !important; }
.stButton > button:active { transform:none; }
.stButton > button:disabled { opacity:.45; transform:none; box-shadow:none; }
.stButton > button[kind="primary"] { background:linear-gradient(135deg,var(--ns-primary),var(--ns-primary-2)) !important;
  color:#fff !important; border:none !important; box-shadow:0 5px 18px var(--ns-glow); font-weight:700 !important; }
.stButton > button[kind="primary"] p { color:#fff !important; }
.stButton > button[kind="primary"]:hover { box-shadow:0 9px 28px var(--ns-glow); }
.ns-chips .stButton > button { padding:.4rem .85rem !important; font-size:.88rem !important; border-radius:999px !important;
  background:var(--ns-blue-bg) !important; color:var(--ns-blue-fg) !important; border:1px solid var(--ns-blue-bd) !important; }

/* ---------- CARDS ---------- */
.ns-card, [data-testid="stVerticalBlockBorderWrapper"] { background:var(--ns-surface) !important; border:1px solid var(--ns-border) !important;
  border-radius:var(--ns-r) !important; box-shadow:var(--ns-sh) !important; backdrop-filter:blur(18px) saturate(170%);
  -webkit-backdrop-filter:blur(18px) saturate(170%); transition:box-shadow .3s var(--ns-ease), transform .3s var(--ns-ease); animation:up .45s var(--ns-ease); }
.ns-card { padding:1.1rem 1.25rem; margin-bottom:.9rem; height:calc(100% - .9rem); }
.ns-card:hover, [data-testid="stVerticalBlockBorderWrapper"]:hover { box-shadow:var(--ns-sh-lg) !important; }
.ns-card.lift:hover { transform:translateY(-3px); }
.ns-step { font-family:"JetBrains Mono",monospace; font-size:.72rem; letter-spacing:.14em; color:var(--ns-rose-fg); font-weight:600; margin-bottom:.5rem; text-transform:uppercase; }
.ns-ct { font-size:1.08rem; font-weight:700; margin:0 0 .4rem; color:var(--ns-text); }
.ns-cb { font-size:.92rem; line-height:1.8; color:var(--ns-muted); margin:0; }
.ns-inset { background:var(--ns-tile); border:1px solid var(--ns-border); border-radius:var(--ns-r-sm); padding:.7rem .9rem; color:var(--ns-text); }
.ns-row { display:flex; justify-content:space-between; align-items:center; gap:.6rem; flex-wrap:wrap; margin-bottom:.6rem; }
.ns-card-head { display:flex; align-items:center; gap:.5rem; font-weight:700; margin-bottom:.8rem; padding-bottom:.6rem; border-bottom:1px solid var(--ns-border); }

/* ---------- PILLS ---------- */
.ns-pills { display:flex; gap:.5rem; flex-wrap:wrap; }
.ns-pill { display:inline-flex; align-items:center; gap:.3rem; font-size:.76rem; font-weight:600; padding:.3rem .72rem; border-radius:999px;
  background:var(--ns-tile); color:var(--ns-soft); border:1px solid var(--ns-border2); }
.ns-pill.rose { background:var(--ns-rose-bg); color:var(--ns-rose-fg); border-color:var(--ns-rose-bd); }
.ns-pill.blue { background:var(--ns-blue-bg); color:var(--ns-blue-fg); border-color:var(--ns-blue-bd); }
.ns-pill.green { background:var(--ns-green-bg); color:var(--ns-green-fg); border-color:var(--ns-green-bd); }
.ns-pill.amber { background:var(--ns-amber-bg); color:var(--ns-amber-fg); border-color:var(--ns-amber-bd); }
.ns-pill.red { background:var(--ns-red-bg); color:var(--ns-red-fg); border-color:var(--ns-red-bd); }

/* ---------- HERO / HUD ---------- */
.ns-btnlink { display:inline-flex; align-items:center; gap:.5rem; padding:.7rem 1.3rem; border-radius:12px; font-weight:700; text-decoration:none !important; }
.ns-hud { background:var(--ns-hud); border:1px solid var(--ns-border2); border-radius:28px; padding:1.1rem; box-shadow:var(--ns-sh-lg); animation:pop .6s var(--ns-ease); }
.ns-stage { border:1px solid var(--ns-border); border-radius:18px; background:var(--ns-stage); padding:.5rem .6rem; }
.ns-stage svg { width:100%; height:auto; display:block; }
.ns-tiles { display:grid; grid-template-columns:1fr 1fr; gap:.7rem; margin-top:.8rem; }
.ns-tile { border:1px solid var(--ns-border); border-radius:14px; background:var(--ns-tile); padding:.65rem .9rem; }
.ns-tile small { display:block; font-family:"JetBrains Mono",monospace; font-size:.64rem; letter-spacing:.12em; text-transform:uppercase; color:var(--ns-muted); margin-bottom:.15rem; }
.ns-tile b { font-size:.98rem; color:var(--ns-text); line-height:1.5; }
.ns-tile.big b { font-size:2rem; color:var(--ns-primary); }

/* ---------- FLOW ---------- */
.ns-flow { display:flex; align-items:stretch; gap:.5rem; flex-wrap:wrap; justify-content:center; }
.ns-node { flex:1 1 130px; min-width:130px; text-align:center; padding:.8rem .6rem; border-radius:14px; background:var(--ns-surface);
  border:1px solid var(--ns-border2); font-weight:700; font-size:.88rem; color:var(--ns-text); }
.ns-node small { display:block; font-weight:400; color:var(--ns-muted); font-size:.74rem; margin-top:.2rem; }
.ns-node.hot { border-color:var(--ns-rose-bd); background:var(--ns-rose-bg); }
.ns-arrow { align-self:center; color:var(--ns-muted); font-size:1.1rem; }

/* ---------- ANSWER ---------- */
.ns-answer { position:relative; overflow:hidden; font-size:1.35rem; line-height:2.05rem; padding:1.3rem 1.5rem; border-radius:var(--ns-r);
  background:var(--ns-ans-bg); border:1.5px solid var(--ns-ans-bd); color:var(--ns-text); animation:pop .45s var(--ns-ease); }
.ns-answer::before { content:""; position:absolute; top:0; left:0; right:0; height:3px; background:linear-gradient(90deg,var(--ns-primary),#8b5cf6,var(--ns-primary));
  background-size:200% 100%; animation:shimmer 3s linear infinite; }
.ns-q { display:inline-flex; gap:.4rem; background:var(--ns-blue-bg); color:var(--ns-blue-fg); border:1px solid var(--ns-blue-bd);
  padding:.45rem .95rem; border-radius:999px; font-weight:600; margin-bottom:.7rem; }

/* ---------- DETECTIONS ---------- */
.ns-det { display:grid; grid-template-columns:1.2fr 1fr 1.1fr; gap:.6rem; align-items:center; padding:.5rem 0; border-bottom:1px dashed var(--ns-border); }
.ns-det:last-child { border-bottom:none; }
.ns-det b { color:var(--ns-text); }
.ns-bar { height:7px; border-radius:99px; background:var(--ns-tile); overflow:hidden; border:1px solid var(--ns-border); }
.ns-bar > i { display:block; height:100%; background:linear-gradient(90deg,var(--ns-primary),#8b5cf6); border-radius:99px; }

/* ---------- KPI ---------- */
.ns-kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.8rem; margin-bottom:1.2rem; }
.ns-kpi { background:var(--ns-surface); border:1px solid var(--ns-border); border-radius:16px; padding:.9rem 1.1rem; box-shadow:var(--ns-sh-sm); animation:up .45s var(--ns-ease); }
.ns-kpi small { font-family:"JetBrains Mono",monospace; font-size:.68rem; letter-spacing:.1em; color:var(--ns-muted); text-transform:uppercase; }
.ns-kpi div { font-size:1.9rem; font-weight:800; color:var(--ns-text); line-height:1.3; }
.ns-kpi div span { color:var(--ns-primary); }

/* ---------- INPUTS / NATIVE ---------- */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div { font-size:1rem !important; border-radius:var(--ns-r-sm) !important;
  border:1.5px solid var(--ns-border2) !important; background:var(--ns-input) !important; color:var(--ns-text) !important; }
.stTextInput input::placeholder { color:var(--ns-muted) !important; opacity:.85; }
.stTextInput input:focus { border-color:var(--ns-primary) !important; box-shadow:0 0 0 4px var(--ns-glow) !important; }
[data-testid="stFileUploaderDropzone"], [data-testid="stCameraInput"] > div, [data-testid="stAudioInput"] > div {
  background:var(--ns-input) !important; border:1.5px dashed var(--ns-border2) !important; border-radius:var(--ns-r-sm) !important; }
[data-testid="stFileUploaderDropzone"] *, [data-testid="stWidgetLabel"] *, [data-testid="stToggle"] *, [data-testid="stCheckbox"] *,
[data-testid="stRadio"] label * { color:var(--ns-soft) !important; }
.stTabs [data-baseweb="tab-list"] { gap:.4rem; background:var(--ns-tile); padding:.35rem; border-radius:var(--ns-r-sm); }
.stTabs [data-baseweb="tab"] { font-weight:600 !important; border-radius:10px !important; padding:.5rem 1rem !important; color:var(--ns-soft); }
.stTabs [aria-selected="true"] { background:linear-gradient(135deg,var(--ns-primary),var(--ns-primary-2)) !important; box-shadow:0 4px 12px var(--ns-glow); }
.stTabs [aria-selected="true"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
[data-testid="stExpander"] { border:1px solid var(--ns-border) !important; border-radius:var(--ns-r-sm) !important; background:var(--ns-surface) !important; overflow:hidden; }
[data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span { color:var(--ns-text) !important; font-weight:600; }
.stAlert { border-radius:var(--ns-r-sm) !important; }
[data-testid="stImage"] img { border-radius:var(--ns-r-sm); box-shadow:var(--ns-sh); }
audio { width:100%; border-radius:var(--ns-r-sm); }
::-webkit-scrollbar { width:10px; height:10px; } ::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:linear-gradient(180deg,var(--ns-primary),#8b5cf6); border-radius:999px; border:2px solid transparent; background-clip:padding-box; }

/* ---------- EMPTY / SKELETON / FOOTER ---------- */
.ns-empty { text-align:center; padding:2.4rem 1rem; color:var(--ns-muted); }
.ns-empty .ico { font-size:3rem; display:block; margin-bottom:.6rem; animation:float 3s ease-in-out infinite; }
.ns-skel { padding:.8rem 0; }
.ns-skel i { display:block; height:14px; border-radius:8px; margin-bottom:12px; background:linear-gradient(90deg,var(--ns-skel-a),var(--ns-skel-b),var(--ns-skel-a)); background-size:200% 100%; animation:skel 1.4s ease-in-out infinite; }
.ns-footer { display:flex; justify-content:space-between; gap:1rem; flex-wrap:wrap; margin-top:2.5rem; padding:1rem .2rem; border-top:1px solid var(--ns-border); font-size:.8rem; color:var(--ns-muted); }

@media (max-width:768px) { .ns-answer { font-size:1.15rem; line-height:1.9rem; padding:1rem; } .ns-det { grid-template-columns:1fr 1fr; } }
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important; } }
"""


def build_css() -> str:
    tok = DARK_T if DARK else LIGHT_T
    root = ":root{" + STATIC + "".join(f"--ns-{k}:{v};" for k, v in tok.items()) + f"color-scheme:{'dark' if DARK else 'light'};}}"
    d = "rtl" if IS_AR else "ltr"
    extra = f'[data-testid="stMain"], [data-testid="stSidebar"] {{ direction:{d}; }}'
    if IS_AR:
        extra += ".ns-eyebrow,.ns-tile small,.ns-kpi small,.ns-step{letter-spacing:0 !important;text-transform:none !important;}"
    else:
        extra += ('html, body, [class*="css"], .stButton > button, .stTextInput input '
                  '{ font-family:"Inter","Cairo",system-ui,sans-serif !important; }')
    return f"<style>{FONT_IMPORT}{root}{CSS}{extra}</style>"


st.markdown(build_css(), unsafe_allow_html=True)


# ===========================================================================
# Helpers
# ===========================================================================
def pill(text: str, tone: str = "") -> str:
    return f'<span class="ns-pill {tone}">{esc(text)}</span>'


def _g(obj: Any, names: tuple[str, ...], default: Any = None) -> Any:
    for n in names:
        v = obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)
        if v not in (None, ""):
            return v
    return default


def prepare_image(data: bytes) -> bytes:
    if not st.session_state["downscale"]:
        return data
    try:
        from PIL import Image, ImageOps

        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        if max(img.size) <= MAX_IMAGE_SIDE and (img.format or "").upper() == "JPEG":
            return data
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        out = io.BytesIO()
        img.convert("RGB").save(out, "JPEG", quality=88)
        return out.getvalue()
    except Exception as exc:  # noqa: BLE001
        log.warning("Image prep skipped: %s", exc)
        return data


@st.cache_resource(show_spinner=False)
def get_graph(api_key: str, yolo_conf: float, tts_rate: str):
    """Built once per distinct config — models are not reloaded for every question."""
    rt = settings.model_copy(update={
        "google_api_key": api_key, "yolo_confidence_threshold": yolo_conf, "tts_rate": tts_rate,
    })
    return build_navisense_graph(settings=rt)


def detection_rows(dets: list[Any]) -> str:
    if not dets:
        return f'<div class="ns-muted">{t("مفيش أجسام مرصودة.", "No objects detected.")}</div>'
    rows = []
    for d in dets[:12]:
        label = esc(_g(d, ("label", "class_name", "name", "cls"), "object"))
        zone = _g(d, ("zone", "position", "direction", "region"), "")
        dist = _g(d, ("distance_label", "distance", "distance_m", "proximity"), "")
        conf = _g(d, ("confidence", "conf", "score"), None)
        try:
            pct = max(0, min(100, int(float(conf) * 100)))
        except (TypeError, ValueError):
            pct = None
        tags = "".join(pill(str(x), "blue") for x in (zone, dist) if x)
        bar = (f'<div title="{pct}%"><div class="ns-bar"><i style="width:{pct}%"></i></div>'
               f'<span class="ns-muted ns-mono" style="font-size:.7rem">{pct}%</span></div>') if pct is not None else "<div></div>"
        rows.append(f'<div class="ns-det"><b>{label}</b><div class="ns-pills">{tags}</div>{bar}</div>')
    return "".join(rows)


def export_txt(logs: list[dict]) -> str:
    out = []
    for i, r in enumerate(logs, 1):
        out += [f"[{i}] {r['timestamp']}  {t('سؤال', 'Q')}: {r['question']}",
                f"     {t('إجابة', 'A')}: {r['answer']}",
                f"     ({r['intent'] or '—'} · {r['latency_s']}s · {r['safety_flags']})", ""]
    return "\n".join(out)


HUD_SVG = """<svg viewBox="0 0 600 270" role="img" aria-label="Detection illustration">
<line x1="24" y1="236" x2="576" y2="236" stroke="var(--ns-border2)" stroke-width="2"/>
<rect x="70" y="56" width="104" height="180" rx="6" fill="var(--ns-border)"/><circle cx="158" cy="150" r="5" fill="var(--ns-muted)"/>
<rect x="60" y="46" width="124" height="192" rx="8" fill="none" stroke="#3b82f6" stroke-width="2.5"/>
<text x="62" y="36" font-family="JetBrains Mono,monospace" font-size="13" fill="#3b82f6">door 0.91</text>
<circle cx="336" cy="96" r="17" fill="var(--ns-muted)"/>
<path d="M336 113 L336 175 M336 128 L308 160 M336 128 L364 160 M336 175 L316 232 M336 175 L358 232" stroke="var(--ns-muted)" stroke-width="9" stroke-linecap="round" fill="none"/>
<rect x="296" y="72" width="82" height="166" rx="8" fill="none" stroke="#e0507f" stroke-width="2.5"/>
<text x="298" y="62" font-family="JetBrains Mono,monospace" font-size="13" fill="#e0507f">person 0.88</text>
<rect x="456" y="172" width="64" height="64" rx="6" fill="var(--ns-border)"/>
<rect x="448" y="164" width="80" height="74" rx="8" fill="none" stroke="#f59e0b" stroke-width="2.5"/>
<text x="450" y="154" font-family="JetBrains Mono,monospace" font-size="13" fill="#f59e0b">chair 0.82</text></svg>"""


def hud_card() -> str:
    return f"""
<div class="ns-hud" aria-hidden="true">
  <div class="ns-pills" style="margin-bottom:.9rem">{pill(t('عرض مباشر','Live HUD'),'rose')}{pill(t('أجسام مكتشفة','Detected'))}{pill('YOLO')}{pill('VLM','blue')}</div>
  <div class="ns-stage">{HUD_SVG}<div class="ns-muted" style="padding:.2rem .5rem">{t('منظر أمامي · توضيحي','front view · illustration')}</div></div>
  <div class="ns-tiles">
    <div class="ns-tile big"><small>{t('الثقة','Confidence')}</small><b>0.91</b></div>
    <div class="ns-tile"><small>{t('الإجابة','Answer')}</small><b>{t('باب قدامك، ناحية الشمال','Door ahead, to your left')}</b></div>
    <div class="ns-tile"><small>{t('الزمن','Latency')}</small><b>{t('مثال توضيحي','sample only')}</b></div>
    <div class="ns-tile"><small>{t('النية','Intent')}</small><b>{t('وصف المشهد','Scene description')}</b></div>
  </div>
</div>"""


# ===========================================================================
# NAVBAR
# ===========================================================================
try:
    _nav = st.container(key="navbar")
except TypeError:  # Streamlit < 1.39
    _nav = st.container()

with _nav:
    c = st.columns([1.5, 4.2, 0.7, 0.55, 1.35])
    c[0].markdown('<div class="ns-brand"><span class="ns-logo" aria-hidden="true">🧭</span>NaviSense AI</div>', unsafe_allow_html=True)
    labels = {"Overview": t("نظرة عامة", "Overview"), "Live Assistant": t("المساعد الحي", "Live Assistant"),
              "Analytics & Log": t("التحليلات", "Analytics"), "Model & Safety": t("الموديل والأمان", "Model & Safety")}
    c[1].radio("Navigation", PAGES, key="active_page", format_func=lambda p: labels[p],
               horizontal=True, label_visibility="collapsed")
    c[2].button("EN" if IS_AR else "AR", key="b_lang", on_click=cb_lang, help="العربية / English", **wide(st.button))
    c[3].button("☀️" if DARK else "🌙", key="b_theme", on_click=cb_theme, help=t("تبديل المظهر", "Toggle theme"), **wide(st.button))
    c[4].button(t("ابدأ المساعد", "Start live"), key="b_cta", type="primary", on_click=cb_go, args=("Live Assistant",), **wide(st.button))

if BACKEND_ERROR:
    st.error(t(f"❌ مش قادر أحمّل مكتبة navisense: {BACKEND_ERROR}", f"❌ Could not load the navisense package: {BACKEND_ERROR}"))

active = st.session_state["active_page"]

# ===========================================================================
# VIEW 1 · OVERVIEW
# ===========================================================================
if active == "Overview":
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown(
            f'<div class="ns-eyebrow" style="margin-top:1.6rem">LANGGRAPH · YOLO · WHISPER · GEMINI VLM · EDGE-TTS</div>'
            f'<h1 class="ns-h1">{t("اسأل الكاميرا،<br><em>واسمع الإجابة</em>", "Ask your camera,<br><em>hear the answer</em>")}</h1>'
            f'<p class="ns-lead">{t("ارفع صورة أو افتح الكاميرا واسأل بصوتك. وكيل ذكي بيدمج رصد الأجسام وتحليل المشهد وفحص الأمان، ويرد عليك بجملة واضحة وصوت طبيعي بالعربي والإنجليزي.", "Capture a scene and ask aloud. A LangGraph agent fuses object detection, scene reasoning and a safety layer, then answers in one clear sentence and natural speech — Arabic or English.")}</p>',
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2)
        b1.button(t("افتح المساعد الحي", "Open Live Assistant"), type="primary", key="o1", on_click=cb_go, args=("Live Assistant",), **wide(st.button))
        b2.button(t("الموديل والأمان", "Model & Safety"), key="o2", on_click=cb_go, args=("Model & Safety",), **wide(st.button))
        st.markdown(
            f'<div class="ns-pills" style="margin-top:1.1rem">{pill("🎙️ " + t("صوت أولًا","Voice-first"),"rose")}'
            f'{pill("🔒 " + t("بدون تخزين دائم","No permanent upload"),"rose")}{pill("⚠️ " + t("مسافات تقريبية فقط","Rough 2D distance"),"amber")}</div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(hud_card(), unsafe_allow_html=True)

    # pipeline
    st.markdown(f'<div class="ns-section"><div class="ns-eyebrow">{t("مسار السؤال","HOW A TURN WORKS")}</div>'
                f'<div class="ns-h2">{t("من الصوت والصورة إلى إجابة آمنة","From voice and pixels to safe guidance")}</div></div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="ns-flow">'
        f'<div class="ns-node">🎙️ STT<small>Faster-Whisper</small></div><span class="ns-arrow">＋</span>'
        f'<div class="ns-node">📦 YOLO<small>{t("رصد الأجسام","object boxes")}</small></div><span class="ns-arrow">→</span>'
        f'<div class="ns-node hot">🧠 {t("المنسّق","Orchestrator")}<small>LangGraph</small></div><span class="ns-arrow">→</span>'
        f'<div class="ns-node">👁️ VLM<small>{t("عند الحاجة","when needed")}</small></div><span class="ns-arrow">→</span>'
        f'<div class="ns-node">🛡️ {t("الأمان","Safety")}<small>{t("بدون ضمانات كاذبة","no false guarantees")}</small></div><span class="ns-arrow">→</span>'
        f'<div class="ns-node">🔊 TTS<small>Edge-TTS</small></div></div>', unsafe_allow_html=True)

    s = st.columns(3, gap="medium")
    steps = [
        ("📷 01", t("إدخال متوازي", "Parallel capture"),
         t("الصوت يتحول لنص بينما YOLO يرصد الأجسام في نفس الوقت.", "Speech-to-text and YOLO detection run in parallel before converging.")),
        ("🧠 02", t("تنسيق ذكي", "Smart routing"),
         t("المنسّق يقرر هل YOLO كافي، أم السؤال محتاج VLM للألوان واللافتات.", "The orchestrator decides if YOLO is enough or if colours, signs and full scenes need the VLM.")),
        ("🛡️ 03", t("أمان ونطق", "Safety & speech"),
         t("طبقة أمان تمنع الادعاءات الخطرة وتوضح عدم اليقين، وبعدها الصوت.", "A deterministic layer blocks unsafe claims and states uncertainty, then the answer is spoken.")),
    ]
    for col, (st_, ti, bo) in zip(s, steps):
        col.markdown(f'<div class="ns-card lift"><div class="ns-step">{st_}</div><h3 class="ns-ct">{ti}</h3><p class="ns-cb">{bo}</p></div>', unsafe_allow_html=True)

    # capabilities
    st.markdown(f'<div class="ns-section"><div class="ns-eyebrow">{t("القدرات","CAPABILITIES")}</div>'
                f'<div class="ns-h2">{t("ست سيناريوهات مصمم لدعمها","Six assistive scenarios")}</div></div>', unsafe_allow_html=True)
    caps = [
        ("🏠", t("فهم الغرفة", "Understanding a room"), t("“إيه الموجود في الأوضة؟”", "“What is in this room?”"), "YOLO + VLM"),
        ("🔎", t("البحث عن غرض", "Finding an object"), t("“في كوباية أو كرسي قريب؟”", "“Is there a cup or chair nearby?”"), "bbox · zone"),
        ("📖", t("قراءة النصوص", "Reading text"), t("“اللافتة دي مكتوب عليها إيه؟”", "“What does this sign say?”"), "VLM OCR"),
        ("🎨", t("الألوان والتفاصيل", "Colours & details"), t("“لون الأتوبيس إيه؟”", "“What colour is the bus?”"), "VLM + memory"),
        ("🧭", t("الاتجاه التقريبي", "Spatial awareness"), t("“على يميني ولا شمالي؟”", "“Is it on my left or right?”"), "L / C / R"),
        ("🛡️", t("صراحة عن عدم اليقين", "Honest uncertainty"), t("“الطريق آمن؟”", "“Is the path safe?”"), "safety layer"),
    ]
    for r in (0, 3):
        for col, (ic, ti, ex, tag) in zip(st.columns(3, gap="medium"), caps[r:r + 3]):
            col.markdown(f'<div class="ns-card lift"><div style="font-size:1.6rem">{ic}</div><h4 class="ns-ct">{ti}</h4>'
                         f'<div class="ns-inset" style="margin:.5rem 0">{ex}</div><div class="ns-mono ns-muted" style="font-size:.72rem">{tag}</div></div>', unsafe_allow_html=True)

    # FAQ
    st.markdown(f'<div class="ns-section"><div class="ns-eyebrow">FAQ</div><div class="ns-h2">{t("أسئلة شائعة","Common questions")}</div></div>', unsafe_allow_html=True)
    faqs = [
        (t("هل صوري بتتبعت لمكان؟", "Are my images uploaded anywhere?"),
         t("الرصد والتحويل الصوتي محليين. لو فعّلت Gemini VLM، الصورة ممكن تتبعت لخدمة Google لما السؤال يحتاج وصف أدق. تقدر توقفه من الإعدادات.",
           "Detection and speech-to-text run locally. If Gemini VLM is enabled, an image may be sent to Google when a question needs richer description. You can turn it off in settings.")),
        (t("هل أعتمد عليه في المشي؟", "Can I rely on it for walking?"),
         t("لا. هو مساعد معلومات فقط ومش بديل للعصا البيضاء أو الكلب المرشد أو التدريب على التنقل.",
           "No. It is an information assistant only — not a replacement for a white cane, guide dog or mobility training.")),
        (t("ليه المسافات تقريبية؟", "Why are distances approximate?"),
         t("بتتحسب من حجم المربع في صورة واحدة، مش من حساسات عمق.", "They are estimated from bounding-box size in a single image, not from depth sensors.")),
        (t("أشغّله من غير ضغط أزرار؟", "Hands-free without clicking?"),
         t("استخدم الأمر: python -m navisense.live", "Run: python -m navisense.live")),
    ]
    for q, a in faqs:
        with st.expander(q):
            st.write(a)

# ===========================================================================
# VIEW 2 · LIVE ASSISTANT
# ===========================================================================
elif active == "Live Assistant":
    key_ok = bool(str(st.session_state["api_key"]).strip() and st.session_state["api_key"] != "your_google_api_key_here")
    h1, h2 = st.columns([3, 1.4])
    h1.markdown(f'<div class="ns-eyebrow">{t("مساحة العمل الحية · LANGGRAPH","LIVE WORKSPACE · LANGGRAPH")}</div>'
                f'<div class="ns-h2" style="font-size:1.8rem">{t("المساعد البصري والصوتي","Live Vision & Voice Assistant")}</div><div class="ns-rule"></div>', unsafe_allow_html=True)
    h2.markdown(f'<div class="ns-pills" style="justify-content:flex-end;padding-top:1rem">'
                f'{pill("● " + (t("Gemini VLM مفعّل","Gemini VLM active") if key_ok else t("وضع محلي","Local fallback")), "green" if key_ok else "amber")}'
                f'{pill("TTS " + (t("شغال","on") if st.session_state["enable_tts"] else t("مقفول","off")), "blue")}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="ns-banner ns-card" style="padding:.7rem 1rem;margin:.9rem 0;border-inline-start:5px solid var(--ns-amber)!important">'
                f'⚠️ <b>{t("مساعد معلومات فقط.","Information assistant only.")}</b> '
                f'<span class="ns-muted">{t("مش بديل للعصا أو الكلب المرشد. المسافات تقريبية.","Not a replacement for a cane or guide dog. Distances are approximate.")}</span></div>', unsafe_allow_html=True)

    left_col, right_col = st.columns([1.1, 0.9], gap="large")

    # ------------------------------ LEFT -----------------------------------
    with left_col:
        with st.container(border=True):
            st.markdown(f'<div class="ns-card-head">📷 {t("منصة الصورة","VISUAL STAGE")}'
                        f'<span class="ns-mono ns-muted" style="margin-inline-start:auto;font-size:.72rem">YOLO ≥ {st.session_state["yolo_conf"]:.2f}</span></div>', unsafe_allow_html=True)
            mode = st.radio(
                "Input",
                ["Live", "Upload", "Snapshot"],
                horizontal=True,
                label_visibility="collapsed",
                key="img_mode",
                format_func=lambda m: (
                    t("🎥 كاميرا حية + صوت", "🎥 Live Camera + Voice")
                    if m == "Live"
                    else t("🖼️ رفع صورة", "🖼️ Upload")
                    if m == "Upload"
                    else t("📸 لقطة كاميرا", "📸 Snapshot")
                ),
            )
            fresh = None
            live_payload = None
            if mode == "Live":
                live_payload = live_cam_mic(
                    is_ar=IS_AR,
                    dark_mode=DARK,
                    auto_listen=True,
                    key="live_cam_widget",
                )
            elif mode == "Upload":
                u1, u2 = st.columns([3, 1.3])
                up = u1.file_uploader(t("اختر صورة", "Choose an image"), type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
                sample = PROJECT_ROOT / "test_assets" / "street_bus.jpg"
                if sample.exists():
                    if u2.button(t("صورة تجريبية", "Load sample"), **wide(st.button)):
                        st.session_state["demo_image_bytes"] = sample.read_bytes()
                if up is not None:
                    fresh = up.getvalue()
                    st.session_state["demo_image_bytes"] = None
            else:
                cam = st.camera_input(t("التقط صورة", "Capture"), label_visibility="collapsed")
                if cam is not None:
                    fresh = cam.getvalue()
                    st.session_state["demo_image_bytes"] = None

            image_bytes = fresh or st.session_state["demo_image_bytes"] or st.session_state["last_image"]
            if mode != "Live" and image_bytes and not fresh and st.session_state["last_image"] and not st.session_state["demo_image_bytes"]:
                st.caption(t("📌 باستخدم آخر صورة اتاخدت.", "📌 Using the last captured image."))

            res = st.session_state["last_result"]
            perc = res.get("perception") if res else None
            annotated = getattr(perc, "annotated_image_bytes", None) if perc else None
            if mode == "Live":
                if annotated and st.session_state["show_boxes"]:
                    with st.expander(t("🖼️ آخر فريم مُعلَّم بـ YOLO", "🖼️ Latest YOLO-annotated frame"), expanded=False):
                        st.image(annotated, **wide(st.image))
            elif annotated and st.session_state["show_boxes"]:
                view = st.radio("View", ["YOLO", "Original"], horizontal=True, label_visibility="collapsed", key="stage_view",
                                format_func=lambda v: t("عرض YOLO", "YOLO view") if v == "YOLO" else t("الأصلية", "Original"))
                st.image(annotated if view == "YOLO" else (image_bytes or annotated), **wide(st.image))
            elif image_bytes:
                st.image(image_bytes, caption=t("جاهزة للتحليل", "Ready for analysis"), **wide(st.image))
            else:
                st.markdown(f'<div class="ns-empty"><span class="ico">📷</span><b style="color:var(--ns-text)">{t("لسه مفيش صورة","No image yet")}</b>'
                            f'<div style="margin-top:.3rem">{t("ارفع صورة أو التقط لقطة للبدء.","Upload or capture an image to begin.")}</div></div>', unsafe_allow_html=True)

        # ---- Check if Live Camera + Mic widget sent a new question + frame
        live_triggered = False
        live_audio_bytes, live_audio_suffix, live_text_q = None, ".webm", ""
        if isinstance(live_payload, dict) and live_payload.get("event_id"):
            ev_id = live_payload["event_id"]
            if ev_id != st.session_state["last_live_event"]:
                st.session_state["last_live_event"] = ev_id
                img_b64 = live_payload.get("image_b64") or ""
                aud_b64 = live_payload.get("audio_b64") or ""
                live_text_q = str(live_payload.get("text") or "").strip()
                if img_b64:
                    image_bytes = base64.b64decode(img_b64)
                if aud_b64:
                    live_audio_bytes = base64.b64decode(aud_b64)
                    live_audio_suffix = str(live_payload.get("audio_ext") or ".webm")
                if image_bytes and (live_audio_bytes or live_text_q):
                    live_triggered = True

        with st.container(border=True):
            st.markdown(f'<div class="ns-card-head">🎙️ {t("السؤال","QUESTION")}</div>', unsafe_allow_html=True)
            q1, q2 = st.columns(2)
            rec = q1.audio_input(t("سجّل سؤالك", "Record your question")) if hasattr(st, "audio_input") else None
            aup = q2.file_uploader(t("أو ملف صوت", "Or audio file"), type=["wav", "mp3", "m4a", "ogg", "webm"])
            has_audio = bool(rec or aup)
            text_q = st.text_input(t("أو اكتب سؤالك", "Or type your question"), key="text_q", disabled=has_audio,
                                   placeholder=t("إيه الموجود قدامي؟", "What is in front of me?"))

            st.caption(t("⚡ أسئلة سريعة", "⚡ Quick questions"))
            quick = [
                t("🚧 إيه اللي قدامي وأقرب عائق؟", "🚧 What's closest ahead?"),
                t("💊 اقرأ العلبة أو اللافتة دي", "💊 Read label or sign"),
                t("🚪 فين الباب أو المخرج؟", "🚪 Where is the door?"),
                t("🧭 أوصفلي المكان حواليا", "🧭 Describe surroundings"),
            ]
            st.markdown('<div class="ns-chips">', unsafe_allow_html=True)
            qc = st.columns(2)
            for i, q in enumerate(quick):
                qc[i % 2].button(q, key=f"qk{i}", on_click=cb_quick, args=(q,), disabled=has_audio or not image_bytes, **wide(st.button))
            st.markdown("</div>", unsafe_allow_html=True)

            a1, a2, a3 = st.columns(3)
            use_vlm = a1.toggle(t("VLM سحابي", "Cloud VLM"), key="use_vlm")
            tts_on = a2.toggle(t("رد صوتي", "Spoken reply"), key="enable_tts")
            boxes = a3.toggle(t("المربعات", "Boxes"), key="show_boxes")

            b1, b2 = st.columns([2, 1])
            run_clicked = b1.button(t("🔍 حلّل وجاوب", "🔍 Analyze & Answer"), type="primary", disabled=not image_bytes, **wide(st.button))
            b2.button(t("🗑️ مسح", "🗑️ Clear"), on_click=cb_clear, **wide(st.button))

        # ---- decide whether to run
        audio_bytes, audio_suffix, rec_hash = None, ".wav", None
        if live_triggered:
            audio_bytes = live_audio_bytes
            audio_suffix = live_audio_suffix
            text_q = live_text_q
        elif rec is not None:
            audio_bytes = rec.getvalue()
            rec_hash = hash(audio_bytes)
        elif aup is not None:
            audio_bytes = aup.getvalue()
            audio_suffix = Path(aup.name).suffix or ".wav"
        new_rec = rec_hash is not None and rec_hash != st.session_state["last_voice_hash"]
        auto_voice = bool(st.session_state["auto_run_voice"] and new_rec and image_bytes)
        should_run = live_triggered or run_clicked or auto_voice or st.session_state.pop("auto_ask", False)

        if should_run:
            if not image_bytes:
                st.session_state["last_error"] = t("محتاج صورة الأول.", "Please load or capture an image first.")
            elif not audio_bytes and not (text_q or "").strip():
                st.session_state["last_error"] = t("اسأل بصوتك أو اكتب سؤال.", "Record audio or type a question.")
            elif BACKEND_ERROR:
                st.session_state["last_error"] = BACKEND_ERROR
            else:
                if rec_hash is not None:
                    st.session_state["last_voice_hash"] = rec_hash  # consume only when we really run
                lang_map = {"Auto": None, "Arabic (ar)": "ar", "English (en)": "en"}
                rate = f"{int(st.session_state['tts_rate_pct']):+d}%"
                payload = {
                    "image_bytes": prepare_image(image_bytes),
                    "audio_bytes": audio_bytes, "audio_suffix": audio_suffix,
                    "user_text": "" if audio_bytes else (text_q or "").strip(),
                    "language_hint": lang_map.get(st.session_state["lang_pref"]),
                    "ui_lang": st.session_state["ui_lang"],
                    "enable_tts": st.session_state["enable_tts"],
                    "use_vlm_when_needed": st.session_state["use_vlm"],
                    "tts_rate": rate,
                    "history": st.session_state["history"][-MAX_HISTORY:],
                }
                try:
                    with st.spinner(t("جاري التحليل…", "Running the pipeline…")):
                        graph = get_graph(str(st.session_state["api_key"]).strip(), float(st.session_state["yolo_conf"]), rate)
                        t0 = time.perf_counter()
                        result = graph.invoke(payload)
                        elapsed = round(time.perf_counter() - t0, 2)
                    p = result.get("perception")
                    rid = len(st.session_state["run_logs"]) + 1
                    result["_rid"] = rid
                    st.session_state["run_logs"].append({
                        "timestamp": time.strftime("%H:%M:%S"), "question": result.get("user_text", ""),
                        "intent": result.get("intent", ""), "used_vlm": bool(result.get("needs_vlm")),
                        "detections_count": len(getattr(p, "detections", []) or []) if p else 0,
                        "safety_flags": ", ".join(result.get("safety_flags") or ["clean"]),
                        "latency_s": elapsed, "answer": result.get("final_response", ""),
                    })
                    st.session_state.update(last_result=result, last_error=None, last_image=image_bytes,
                                            history=(result.get("history") or st.session_state["history"])[-MAX_HISTORY:])
                    st.rerun()
                except Exception as exc:  # noqa: BLE001  (st.rerun() is not caught here)
                    log.exception("Pipeline error")
                    st.session_state["last_error"] = t(f"حصل خطأ أثناء المعالجة: {exc}", f"Processing error: {exc}")

    # ------------------------------ RIGHT ----------------------------------
    with right_col:
        if st.session_state["last_error"]:
            st.error(st.session_state["last_error"])

        res = st.session_state["last_result"]
        if res:
            logs = st.session_state["run_logs"]
            last = logs[-1] if logs else {}
            vlm_pill = pill("VLM", "blue") if res.get("needs_vlm") else pill("YOLO only")
            st.markdown(
                f'<div class="ns-card"><div class="ns-row"><span class="ns-step" style="margin:0">🔊 {t("الإجابة","LIVE ANSWER")}</span>'
                f'<div class="ns-pills">{pill("🎯 " + str(res.get("intent") or "—"), "rose")}{vlm_pill}{pill("⏱️ " + str(last.get("latency_s", "—")) + "s")}</div></div>'
                f'<div class="ns-q" dir="auto">❓ {esc(res.get("user_text"))}</div>'
                f'<div class="ns-answer" role="status" aria-live="polite" dir="auto">{esc(res.get("final_response") or t("مفيش إجابة.", "No answer."))}</div></div>',
                unsafe_allow_html=True)
            audio = res.get("output_audio_bytes")
            if audio:
                first_time = st.session_state["played_rid"] != res.get("_rid")
                try:
                    st.audio(audio, format="audio/mp3", autoplay=bool(st.session_state["autoplay"] and first_time))
                except TypeError:
                    st.audio(audio, format="audio/mp3")
                st.session_state["played_rid"] = res.get("_rid")
            if res.get("errors"):
                st.warning(" | ".join(map(str, res["errors"])))
        else:
            st.markdown(f'<div class="ns-card"><div class="ns-step">🔊 {t("الإجابة","LIVE ANSWER")}</div>'
                        f'<div class="ns-empty"><span class="ico">🧭</span>{t("لسه مفيش أسئلة. الإجابة والصوت هيظهروا هنا.","No questions yet. The answer and audio will appear here.")}</div></div>', unsafe_allow_html=True)

        p = res.get("perception") if res else None
        dets = list(getattr(p, "detections", []) or []) if p else []
        st.markdown(f'<div class="ns-card"><div class="ns-row"><span class="ns-step" style="margin:0">📦 {t("الأجسام والمسافات","DETECTIONS & PROXIMITY")}</span>'
                    f'<span class="ns-mono ns-muted" style="font-size:.74rem">{len(dets)} {t("جسم","items")}</span></div>{detection_rows(dets)}'
                    f'<div class="ns-muted" style="font-size:.74rem;margin-top:.5rem">{t("* تقديرات بصرية تقريبية، مش حساسات عمق.","* Rough visual estimates, not depth sensors.")}</div></div>', unsafe_allow_html=True)

        if res:
            flags = res.get("safety_flags") or ["clean"]
            clean = list(flags) == ["clean"]
            vlm_obs = res.get("vlm_observation")
            vlm_block = (f'<div class="ns-mono ns-muted" style="font-size:.68rem;margin-top:.6rem">VLM OBSERVATION</div>'
                         f'<div class="ns-inset" style="margin-top:.25rem;font-size:.88rem" dir="auto">{esc(vlm_obs)}</div>') if vlm_obs else ""
            trace = esc(" → ".join(map(str, res.get("trace") or [])))
            st.markdown(f'<div class="ns-card"><div class="ns-row"><span class="ns-step" style="margin:0">🛡️ {t("الأمان والمسار","SAFETY & TRACE")}</span>'
                        f'{pill(", ".join(map(str, flags)), "green" if clean else "amber")}</div>{vlm_block}'
                        f'<div class="ns-mono ns-muted" style="font-size:.72rem;margin-top:.6rem">{trace}</div></div>', unsafe_allow_html=True)

        logs = st.session_state["run_logs"]
        if len(logs) > 1:
            with st.expander(t(f"📜 السجل ({len(logs) - 1} سابق)", f"📜 History ({len(logs) - 1} earlier)")):
                for r in reversed(logs[:-1]):
                    st.markdown(f'<div class="ns-q" dir="auto">❓ {esc(r["question"])}</div><div dir="auto">{esc(r["answer"])}</div>', unsafe_allow_html=True)
                    st.divider()
        if logs:
            st.download_button(t("📥 تصدير المحادثة (TXT)", "📥 Export conversation (TXT)"), data=export_txt(logs).encode("utf-8"),
                               file_name="navisense_chat.txt", mime="text/plain", **wide(st.download_button))

# ===========================================================================
# VIEW 3 · ANALYTICS
# ===========================================================================
elif active == "Analytics & Log":
    logs = st.session_state["run_logs"]
    st.markdown(f'<div class="ns-eyebrow">{t("تحليلات الجلسة","SESSION ANALYTICS")}</div>'
                f'<div class="ns-h2" style="font-size:1.8rem;margin-bottom:1rem">{t("الزمن والأمان وسجل التشغيل","Telemetry & run log")}</div>', unsafe_allow_html=True)
    n = len(logs)
    avg = round(sum(r["latency_s"] for r in logs) / n, 2) if n else 0.0
    vlm_pct = round(100 * sum(r["used_vlm"] for r in logs) / n) if n else 0
    kpis = [(t("إجمالي الأسئلة", "Total queries"), n), (t("أجسام مرصودة", "Objects detected"), sum(r["detections_count"] for r in logs)),
            (t("متوسط الزمن", "Avg latency"), f"{avg}<span>s</span>"), (t("استخدام VLM", "VLM usage"), f"{vlm_pct}<span>%</span>"),
            (t("تدخلات الأمان", "Safety flags"), sum(1 for r in logs if r["safety_flags"] != "clean"))]
    st.markdown('<div class="ns-kpis">' + "".join(f'<div class="ns-kpi"><small>{k}</small><div>{v}</div></div>' for k, v in kpis) + "</div>", unsafe_allow_html=True)

    if logs:
        import pandas as pd

        df = pd.DataFrame(logs)
        g1, g2 = st.columns(2, gap="large")
        with g1:
            with st.container(border=True):
                st.markdown(f'<div class="ns-card-head">⏱️ {t("زمن كل سؤال (ث)","Latency per query (s)")}</div>', unsafe_allow_html=True)
                st.area_chart(df[["latency_s"]], color="#e0507f")
        with g2:
            with st.container(border=True):
                st.markdown(f'<div class="ns-card-head">🎯 {t("توزيع النوايا","Intent distribution")}</div>', unsafe_allow_html=True)
                cnt = Counter(r["intent"] or "—" for r in logs)
                st.bar_chart(pd.DataFrame({"count": cnt}), color="#3b82f6")
        st.dataframe(df, **wide(st.dataframe), hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button(t("⬇️ JSON", "⬇️ JSON"), data=json.dumps(logs, ensure_ascii=False, indent=2).encode("utf-8"),
                           file_name="navisense_session_log.json", mime="application/json", **wide(st.download_button))
        d2.download_button("⬇️ CSV", data=df.to_csv(index=False).encode("utf-8-sig"), file_name="navisense_session_log.csv", mime="text/csv", **wide(st.download_button))
    else:
        st.markdown(f'<div class="ns-card"><div class="ns-empty"><span class="ico">📊</span>{t("مفيش استعلامات لسه. جرّب أول سؤال من المساعد الحي.","No queries yet. Run your first question in the Live Assistant.")}</div></div>', unsafe_allow_html=True)
        st.button(t("افتح المساعد الحي", "Open Live Assistant"), type="primary", on_click=cb_go, args=("Live Assistant",))

# ===========================================================================
# VIEW 4 · MODEL & SAFETY
# ===========================================================================
else:
    st.markdown(f'<div class="ns-eyebrow">{t("المعمارية والإعدادات","ARCHITECTURE & SETTINGS")}</div>'
                f'<div class="ns-h2" style="font-size:1.8rem;margin-bottom:1rem">{t("الموديلات والأمان وضبط التشغيل","Models, safety & runtime config")}</div>', unsafe_allow_html=True)
    tab_cfg, tab_stack, tab_safe, tab_diag = st.tabs([t("الإعدادات", "Runtime"), t("المكوّنات", "Stack"), t("الأمان والخصوصية", "Safety & privacy"), t("تشخيص", "Diagnostics")])

    with tab_cfg:
        with st.container(border=True):
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.text_input("Google Gemini API Key", key="api_key", type="password", help=t("بتتحمّل من .env تلقائيًا.", "Loaded from .env by default."))
                opts = ["Auto", "Arabic (ar)", "English (en)"]
                st.selectbox(t("لغة الرد", "Response language"), opts, key="lang_pref")
                st.slider(t("حد ثقة YOLO", "YOLO confidence"), 0.15, 0.85, step=0.05, key="yolo_conf")
                st.slider(t("سرعة الصوت (%)", "Speech rate (%)"), -30, 40, step=5, key="tts_rate_pct")
            with c2:
                st.checkbox(t("تفعيل Gemini VLM عند الحاجة", "Enable Gemini VLM when needed"), key="use_vlm")
                st.checkbox(t("نطق الإجابة (Edge-TTS)", "Spoken output (Edge-TTS)"), key="enable_tts")
                st.checkbox(t("تشغيل الصوت تلقائيًا", "Autoplay the spoken answer"), key="autoplay")
                st.checkbox(t("تشغيل التحليل فور انتهاء التسجيل", "Auto-run after voice recording"), key="auto_run_voice")
                st.checkbox(t("عرض مربعات الرصد", "Show detection boxes"), key="show_boxes")
                st.checkbox(t("تصغير الصورة (أسرع)", "Downscale image (faster)"), key="downscale", help=f"{MAX_IMAGE_SIDE}px")
        st.caption(t("🔒 مع تفعيل VLM، الصورة ممكن تتبعت لـ Gemini. بدونه المعالجة محلية.", "🔒 With VLM on, the image may be sent to Gemini. Without it, processing stays local."))

    with tab_stack:
        cards = [("YOLO", str(cfg("yolo_model_path", "—")), t("مربعات 2D + تقدير الاتجاه والمسافة", "2D boxes + zone/distance estimate")),
                 ("Speech-to-Text", f"faster-whisper ({cfg('whisper_model_size', '—')})", t("تفريغ محلي عربي/إنجليزي", "Local AR/EN transcription")),
                 ("Orchestrator & VLM", str(cfg("gemini_model", "—")), "LangGraph + Gemini Vision"),
                 ("Text-to-Speech", "Edge-TTS", f"{cfg('tts_voice_ar', '—')} / {cfg('tts_voice_en', '—')}")]
        for col, (ti, val, de) in zip(st.columns(4, gap="medium"), cards):
            col.markdown(f'<div class="ns-card lift"><div class="ns-step">{ti}</div><div style="font-weight:700;margin:.2rem 0;word-break:break-all">{esc(val)}</div>'
                         f'<p class="ns-cb" style="font-size:.84rem">{de}</p></div>', unsafe_allow_html=True)

    with tab_safe:
        pts_ar = ["هذا النظام مساعد معلومات فقط، وليس جهازًا طبيًا ولا بديلًا عن العصا البيضاء أو الكلب المرشد.",
                  "تقديرات المسافة مبنية على حجم المربع ثنائي الأبعاد ولا تساوي دقة حساسات العمق.",
                  "طبقة الأمان تمنع أي عبارة تعطي ثقة زائفة بأن الطريق آمن، وتضيف تنبيه عدم اليقين عند ضعف الأدلة.",
                  "الرصد والتحويل الصوتي محليان؛ الصورة تُرسل لـ Gemini فقط عند تفعيل VLM وحاجة السؤال له."]
        pts_en = ["Informational assistant only — not a medical device or certified mobility aid.",
                  "Distances come from 2D bounding-box size and are not depth-sensor accurate.",
                  "The safety layer blocks false path-safety guarantees and hedges when evidence is weak.",
                  "Detection and speech-to-text are local; an image reaches Gemini only if VLM is on and needed."]
        items = "".join(f"<li style='margin-bottom:.5rem'>{x}</li>" for x in (pts_ar if IS_AR else pts_en))
        st.markdown(f'<div class="ns-card"><h3 class="ns-ct">🛡️ {t("مبادئ السلامة والخصوصية","Safety & privacy principles")}</h3><ul class="ns-cb" style="padding-inline-start:1.2rem">{items}</ul></div>', unsafe_allow_html=True)

    with tab_diag:
        import platform

        key_ok = bool(str(st.session_state["api_key"]).strip())
        rows = [("Backend", "OK" if not BACKEND_ERROR else "ERROR", "green" if not BACKEND_ERROR else "red"),
                ("Gemini key", t("موجود", "present") if key_ok else t("مفقود", "missing"), "green" if key_ok else "amber"),
                ("Streamlit", st.__version__, ""), ("Python", platform.python_version(), ""),
                ("autoplay API", "yes" if "autoplay" in inspect.signature(st.audio).parameters else "no", ""),
                ("audio_input", "yes" if hasattr(st, "audio_input") else "no", "")]
        st.markdown('<div class="ns-card"><div class="ns-pills">' + "".join(pill(f"{k}: {v}", tone) for k, v, tone in rows) + "</div></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    f'<div class="ns-footer"><span>NaviSense AI · LangGraph + YOLO + Faster-Whisper + Gemini + Edge-TTS</span>'
    f'<span>{t("نموذج أولي مساعد — لا يغني عن العصا البيضاء أو التقدير البشري.", "Assistive prototype — not a certified mobility aid.")}</span></div>',
    unsafe_allow_html=True,
)