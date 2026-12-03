"""Dark purple energy-dashboard styling and small HTML helpers (no data lives here)."""
import streamlit as st

PURPLE, GREEN, AMBER, RED, MUTED = "#7c5cff", "#2ee59d", "#ffb84d", "#ff4d6d", "#9a94c4"

CSS = """
<style>
.stApp { background: radial-gradient(1200px 600px at 80% -10%, #2a1d5e 0%, #0d0a1a 55%); }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
section[data-testid="stSidebar"] { background: #120e26; border-right: 1px solid #231c47; }
.block-container { padding-top: 1.4rem; max-width: 1400px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.brand { display:flex; align-items:center; gap:10px; margin-bottom:6px; }
.brand .logo { width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  background: linear-gradient(135deg,#7c5cff,#b05cff); font-size:18px; }
.brand .name { font-weight:700; font-size:1.05rem; }
.brand .tag { color:#9a94c4; font-size:.72rem; margin-top:-2px; }
.kpi-grid { display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin: 6px 0 18px; }
@media (max-width: 900px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
.kpi { border-radius:16px; padding:16px 18px; background: linear-gradient(160deg,#1b1540,#14102e);
  border:1px solid #2a2255; box-shadow: 0 8px 24px rgba(0,0,0,.25); }
.kpi.accent { background: linear-gradient(135deg,#7c5cff,#5b3fd6); border-color:#8d72ff; }
.kpi .label { color:#b9b3e0; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; }
.kpi.accent .label { color:#e6defe; }
.kpi .value { font-size:1.75rem; font-weight:700; margin-top:4px; }
.kpi .sub { font-size:.8rem; margin-top:2px; color:#9a94c4; }
.kpi .sub.good { color:#2ee59d; } .kpi .sub.bad { color:#ff4d6d; }
.kpi.accent .sub { color:#efe9ff; }
.panel { border-radius:16px; padding:14px 16px; background:#14102e; border:1px solid #2a2255; margin-bottom:12px; }
.banner-bad { border-radius:12px; padding:10px 14px; background:#3a1020; border:1px solid #ff4d6d; color:#ffd5dd;
  margin-bottom:12px; font-size:.92rem; }
.chip { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; background:#241c4d; color:#cfc8f5; }
.note { color:#9a94c4; font-size:.82rem; }
div[data-testid="stDataFrame"] { border-radius:12px; overflow:hidden; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def brand():
    st.markdown('<div class="brand"><div class="logo">⚡</div><div><div class="name">Smart Electricity</div>'
                '<div class="tag">Forecast &amp; schedule optimizer</div></div></div>', unsafe_allow_html=True)


def kpi_row(cards):
    """cards: list of (label, value, sub, tone) where tone in {'', 'good', 'bad', 'accent'}."""
    html = '<div class="kpi-grid">'
    for label, value, sub, tone in cards:
        cls = "accent" if tone == "accent" else ""
        subcls = tone if tone in ("good", "bad") else ""
        html += (f'<div class="kpi {cls}"><div class="label">{label}</div><div class="value">{value}</div>'
                 f'<div class="sub {subcls}">{sub}</div></div>')
    st.markdown(html + "</div>", unsafe_allow_html=True)


def banner_bad(text):
    st.markdown(f'<div class="banner-bad">{text}</div>', unsafe_allow_html=True)


def tier_of(rate, rates):
    lo, hi = min(rates), max(rates)
    if hi - lo < 1e-9:
        return "Flat"
    return "Off-peak" if rate <= lo + 1e-9 else ("Peak" if rate >= hi - 1e-9 else "Standard")


TIER_COLORS = {"Off-peak": GREEN, "Standard": AMBER, "Peak": RED, "Flat": PURPLE}
