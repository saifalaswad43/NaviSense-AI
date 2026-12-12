"""Glassmorphic Midnight-Navy UI theme and HTML card components for Streamlit."""

from __future__ import annotations

import html
from typing import Any


def get_theme_css(dark_mode: bool = True, rtl: bool = False) -> str:
    """Return custom CSS inspired by the dark glassmorphic Form Corrector UI."""
    if dark_mode:
        bg = "#0b1020"
        bg_radial = (
            "radial-gradient(900px 500px at 15% -10%, rgba(56, 189, 248, 0.10), transparent 60%), "
            "radial-gradient(800px 450px at 88% 0%, rgba(244, 63, 94, 0.10), transparent 55%)"
        )
        card_bg = "rgba(17, 25, 51, 0.78)"
        inset_bg = "#080d1b"
        border = "rgba(148, 163, 184, 0.16)"
        text_main = "#f1f5f9"
        text_dim = "#94a3b8"
        text_muted = "#64748b"
        input_bg = "#0f172e"
    else:
        bg = "#f8fafc"
        bg_radial = (
            "radial-gradient(900px 500px at 15% -10%, rgba(56, 189, 248, 0.10), transparent 60%), "
            "radial-gradient(800px 450px at 88% 0%, rgba(244, 63, 94, 0.08), transparent 55%)"
        )
        card_bg = "rgba(255, 255, 255, 0.88)"
        inset_bg = "#f1f5f9"
        border = "rgba(15, 23, 42, 0.12)"
        text_main = "#0f172a"
        text_dim = "#475569"
        text_muted = "#64748b"
        input_bg = "#ffffff"

    direction = "rtl" if rtl else "ltr"
    text_align = "right" if rtl else "left"

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {{
  --ns-bg: {bg};
  --ns-card: {card_bg};
  --ns-inset: {inset_bg};
  --ns-border: {border};
  --ns-text: {text_main};
  --ns-dim: {text_dim};
  --ns-muted: {text_muted};
  --ns-pink: #f43f5e;
  --ns-pink-2: #ec4899;
  --ns-green: #10b981;
  --ns-blue: #38bdf8;
  --ns-amber: #f59e0b;
}}

html, body, [data-testid="stAppViewContainer"], .stApp {{
  background-color: var(--ns-bg) !important;
  background-image: {bg_radial} !important;
  color: var(--ns-text) !important;
  font-family: 'Inter', 'IBM Plex Sans Arabic', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

[data-testid="stHeader"] {{
  background: transparent !important;
  pointer-events: none !important;
}}

[data-testid="stSidebar"] {{
  background: var(--ns-card) !important;
  border-right: 1px solid var(--ns-border) !important;
  backdrop-filter: blur(14px);
}}

.block-container {{
  max-width: 1220px !important;
  padding-top: 3.2rem !important;
  padding-bottom: 3rem !important;
}}

.ns-rtl {{
  direction: {direction};
  text-align: {text_align};
}}

.ns-eyebrow {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: var(--ns-dim);
  margin-bottom: 0.45rem;
}}

.ns-hero-title {{
  font-size: clamp(1.75rem, 3.1vw, 2.55rem);
  font-weight: 700;
  line-height: 1.15;
  letter-spacing: -0.02em;
  color: var(--ns-text);
  margin: 0 0 0.75rem 0;
}}

.ns-subtitle {{
  font-size: 0.98rem;
  line-height: 1.55;
  color: var(--ns-dim);
  margin-bottom: 1rem;
}}

.ns-card {{
  background: var(--ns-card);
  border: 1px solid var(--ns-border);
  border-radius: 16px;
  padding: 1.15rem 1.25rem;
  backdrop-filter: blur(14px);
  margin-bottom: 0.9rem;
  min-height: 100%;
}}

.ns-inset {{
  background: var(--ns-inset);
  border: 1px solid var(--ns-border);
  border-radius: 12px;
  padding: 0.9rem;
}}

.ns-card-step {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  font-weight: 600;
  color: var(--ns-blue);
  margin-bottom: 0.55rem;
  display: flex;
  align-items: center;
  gap: 0.45rem;
}}

.ns-card-title {{
  font-size: 1.05rem;
  font-weight: 600;
  color: var(--ns-text);
  margin: 0 0 0.35rem 0;
}}

.ns-card-body {{
  font-size: 0.88rem;
  line-height: 1.55;
  color: var(--ns-dim);
  margin: 0;
}}

.ns-pills-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin: 0.65rem 0 0.25rem 0;
}}

.ns-pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.28rem 0.7rem;
  border-radius: 9999px;
  font-size: 12px;
  font-weight: 500;
  border: 1px solid var(--ns-border);
  background: rgba(148, 163, 184, 0.08);
  color: var(--ns-dim);
}}

.ns-pill-green {{
  border-color: rgba(16, 185, 129, 0.35);
  background: rgba(16, 185, 129, 0.10);
  color: #34d399;
}}

.ns-pill-blue {{
  border-color: rgba(56, 189, 248, 0.35);
  background: rgba(56, 189, 248, 0.12);
  color: #38bdf8;
}}

.ns-pill-pink {{
  border-color: rgba(244, 63, 94, 0.40);
  background: rgba(244, 63, 94, 0.14);
  color: #fb7185;
}}

.ns-pill-amber {{
  border-color: rgba(245, 158, 11, 0.38);
  background: rgba(245, 158, 11, 0.12);
  color: #fbbf24;
}}

.ns-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.75rem;
  margin-bottom: 1rem;
}}

.ns-kpi {{
  background: var(--ns-card);
  border: 1px solid var(--ns-border);
  border-radius: 14px;
  padding: 0.85rem 1rem;
}}

.ns-kpi-label {{
  font-size: 11px;
  font-family: 'JetBrains Mono', monospace;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--ns-muted);
  margin-bottom: 0.3rem;
}}

.ns-kpi-val {{
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.45rem;
  font-weight: 700;
  color: var(--ns-text);
}}

.ns-det-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  padding: 0.55rem 0.75rem;
  border-radius: 10px;
  background: var(--ns-inset);
  border: 1px solid var(--ns-border);
  margin-bottom: 0.45rem;
}}

.ns-mono {{
  font-family: 'JetBrains Mono', monospace;
}}

/* Streamlit widget styling */
.stButton > button[kind="primary"] {{
  background: linear-gradient(135deg, #f43f5e, #ec4899) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 9999px !important;
  font-weight: 600 !important;
  padding: 0.55rem 1.25rem !important;
  box-shadow: 0 6px 20px rgba(244, 63, 94, 0.25) !important;
  transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}}

.stButton > button[kind="primary"]:hover {{
  transform: translateY(-1px);
  box-shadow: 0 10px 26px rgba(244, 63, 94, 0.36) !important;
}}

.stButton > button[kind="secondary"] {{
  background: var(--ns-card) !important;
  color: var(--ns-text) !important;
  border: 1px solid var(--ns-border) !important;
  border-radius: 9999px !important;
  font-weight: 500 !important;
}}

[data-testid="stTextInput"] input,
[data-testid="stSelectbox"] > div > div,
[data-testid="stFileUploader"] section {{
  background: {input_bg} !important;
  border: 1px solid var(--ns-border) !important;
  border-radius: 12px !important;
  color: var(--ns-text) !important;
}}

[data-testid="stExpander"] {{
  background: var(--ns-card) !important;
  border: 1px solid var(--ns-border) !important;
  border-radius: 14px !important;
}}

.ns-footer {{
  margin-top: 2rem;
  padding-top: 1rem;
  border-top: 1px solid var(--ns-border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.5rem;
  font-size: 12px;
  color: var(--ns-muted);
}}
</style>
"""


def render_hud_preview_card(is_ar: bool) -> str:
    """Render the hero right-side Live HUD mockup card inspired by Form Corrector."""
    title = "المرآة الحية — Live HUD" if is_ar else "Live HUD"
    tag_mode = "YOLO + VLM"
    tag_lang = "AR / EN"
    caption = (
        "تم رصد كرسي في المنتصف على بُعد تقريبي 1.8م"
        if is_ar
        else "CUE: Chair ahead in center (~1.8m rough)"
    )
    footer_left = "4 bounding boxes · monocular est." if not is_ar else "4 أجسام مرصودة · تقدير بصري"
    footer_right = "Safety: clean" if not is_ar else "الأمان: سليم"

    raw_html = f"""
<div class="ns-card">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.7rem;">
<div style="display:flex; gap:0.4rem; align-items:center;">
<span class="ns-pill ns-pill-blue">● {html.escape(title)}</span>
<span class="ns-pill">{html.escape(tag_mode)}</span>
</div>
<span class="ns-pill ns-pill-green">{html.escape(tag_lang)}</span>
</div>
<div class="ns-inset" style="padding:0.75rem;">
<svg viewBox="0 0 420 210" width="100%" style="display:block; border-radius:8px; background:#060a16;">
<line x1="210" y1="210" x2="40" y2="95" stroke="#1e293b" stroke-width="1"/>
<line x1="210" y1="210" x2="380" y2="95" stroke="#1e293b" stroke-width="1"/>
<line x1="20" y1="145" x2="400" y2="145" stroke="#162038" stroke-width="1" stroke-dasharray="4 4"/>
<line x1="55" y1="115" x2="365" y2="115" stroke="#162038" stroke-width="1" stroke-dasharray="4 4"/>
<rect x="46" y="48" width="92" height="132" rx="6" fill="rgba(56,189,248,0.06)" stroke="#38bdf8" stroke-width="2"/>
<rect x="46" y="30" width="118" height="18" rx="4" fill="#38bdf8"/>
<text x="52" y="43" fill="#060a16" font-size="10" font-family="JetBrains Mono, monospace" font-weight="700">person 91% · ~2.4m</text>
<circle cx="92" cy="76" r="11" fill="none" stroke="#38bdf8" stroke-width="2"/>
<line x1="92" y1="87" x2="92" y2="132" stroke="#f43f5e" stroke-width="2.5"/>
<line x1="72" y1="104" x2="112" y2="104" stroke="#f43f5e" stroke-width="2"/>
<line x1="92" y1="132" x2="78" y2="168" stroke="#f43f5e" stroke-width="2.5"/>
<line x1="92" y1="132" x2="106" y2="168" stroke="#f43f5e" stroke-width="2.5"/>
<rect x="176" y="88" width="96" height="96" rx="6" fill="rgba(244,63,94,0.08)" stroke="#f43f5e" stroke-width="2"/>
<rect x="176" y="70" width="114" height="18" rx="4" fill="#f43f5e"/>
<text x="182" y="83" fill="#ffffff" font-size="10" font-family="JetBrains Mono, monospace" font-weight="700">chair 88% · ~1.8m</text>
<path d="M204 114 L204 148 L244 148 M204 168 L204 148 M244 148 L244 168" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-linecap="round"/>
<path d="M 192 184 Q 224 166 256 184" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="3 3"/>
<text x="278" y="168" fill="#f59e0b" font-size="11" font-family="JetBrains Mono, monospace" font-weight="600">~1.8m</text>
<rect x="308" y="42" width="76" height="122" rx="6" fill="rgba(16,185,129,0.06)" stroke="#10b981" stroke-width="1.8" stroke-dasharray="5 3"/>
<text x="314" y="58" fill="#34d399" font-size="10" font-family="JetBrains Mono, monospace" font-weight="600">VLM: EXIT</text>
<rect x="325" y="76" width="42" height="18" rx="3" fill="rgba(16,185,129,0.22)" stroke="#10b981" stroke-width="1"/>
<text x="334" y="89" fill="#34d399" font-size="9" font-family="JetBrains Mono, monospace">DOOR</text>
</svg>
</div>
<div style="margin-top:0.75rem; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
<span class="ns-pill ns-pill-pink" style="font-size:12px;">{html.escape(caption)}</span>
</div>
<div style="margin-top:0.65rem; display:flex; justify-content:space-between; font-size:11.5px; color:var(--ns-muted);" class="ns-mono">
<span>{html.escape(footer_left)}</span>
<span style="color:#34d399;">{html.escape(footer_right)}</span>
</div>
</div>
"""
    return raw_html.strip()


def render_detection_rows(detections: list[Any], is_ar: bool) -> str:
    """Render structured YOLO detections as sleek glassmorphic cards."""
    if not detections:
        msg = (
            "لم يتم رصد أجسام واضحة بواسطة YOLO في هذه الصورة."
            if is_ar
            else "No objects detected by YOLO above confidence threshold."
        )
        return f'<div class="ns-inset ns-card-body">{html.escape(msg)}</div>'

    band_pill = {
        "very_close": ("ns-pill-pink", "قريب جداً" if is_ar else "very close"),
        "near": ("ns-pill-amber", "قريب" if is_ar else "near"),
        "medium": ("ns-pill-blue", "متوسط" if is_ar else "medium"),
        "far": ("ns-pill-green", "بعيد" if is_ar else "far"),
    }
    zone_ar = {
        "left": "يسار",
        "center": "منتصف",
        "right": "يمين",
        "upper": "أعلى",
        "middle": "وسط",
        "lower": "أسفل",
    }

    rows_html = []
    for det in detections[:8]:
        pill_cls, band_txt = band_pill.get(det.proximity_band, ("ns-pill-blue", det.proximity_band))
        if is_ar:
            pos_txt = f"{zone_ar.get(det.vertical_zone, det.vertical_zone)} · {zone_ar.get(det.horizontal_zone, det.horizontal_zone)}"
        else:
            pos_txt = f"{det.vertical_zone}-{det.horizontal_zone}"
        dist_txt = f"~{det.approx_distance_m:.1f}m" if det.approx_distance_m is not None else "—"
        rows_html.append(
            f"""
<div class="ns-det-row">
  <div>
    <span style="font-weight:600; color:var(--ns-text);">{html.escape(det.label)}</span>
    <span style="font-size:12px; color:var(--ns-dim); margin-inline-start:0.45rem;">{html.escape(pos_txt)}</span>
  </div>
  <div style="display:flex; align-items:center; gap:0.4rem;">
    <span class="ns-pill ns-mono" style="font-size:11px;">{det.confidence:.0%}</span>
    <span class="ns-pill {pill_cls} ns-mono" style="font-size:11px;">{html.escape(band_txt)} · {html.escape(dist_txt)}</span>
  </div>
</div>
"""
        )
    return "".join(rows_html)
