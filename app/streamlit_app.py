from pathlib import Path
import html
import sys
import time

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "src").exists():
    ROOT = Path.home() / "Desktop/Virtual Page Replacement"
sys.path.insert(0, str(ROOT))

from src.phase2.model import load_model
from src.phase4.model import load_candidate
from src.walkthrough import PlaybackController, WalkthroughSimulator
from agents.progress_tracker import AGENTS, ProgressTracker, progress_by_agent
from agents.workflow_dashboard import (
    filter_messages, graph_data, launch_workflow, select_workflows,
    status_color, workflow_snapshot,
)

st.set_page_config(page_title="Virtual Memory Research Lab", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
:root{--bg:#FFF1E6;--surface:#FFFAF5;--orange:#FF8A50;--orange2:#F4773F;--yellow:#F5DC80;--green:#A8D5BA;--greenText:#39765A;--red:#F28B82;--redText:#A23D36;--blue:#A8CBE8;--blueText:#345E7E;--text:#333333;--muted:#766A63;--line:#EACDBB;--shadow:0 9px 0 rgba(184,116,77,.11),0 14px 28px rgba(128,75,44,.10)}
*{box-sizing:border-box}.stApp{background:linear-gradient(135deg,#FFF1E6 0%,#FFF8F0 55%,#FFF0DC 100%);color:var(--text)}[data-testid="stSidebar"]{background:#FFF8EF;border-right:1px solid #EBCFBD;box-shadow:5px 0 18px rgba(151,92,56,.07)}[data-testid="stHeader"]{background:rgba(255,241,230,.88)}
.block-container{max-width:1400px;padding-top:4.25rem;padding-bottom:2.7rem}h1,h2,h3{color:var(--text)!important;letter-spacing:-.025em}h1{font-size:clamp(1.8rem,3vw,2.7rem)!important}p,li{color:#514944}.hero{position:relative;overflow:hidden;padding:1.25rem 1.45rem;border:1px solid #F1C6A9;border-radius:24px;background:linear-gradient(145deg,#FFFAF5,#FFE5D2);margin:0 0 1.1rem;box-shadow:var(--shadow);animation:rise .3s ease-out}.hero:after{content:"";position:absolute;width:150px;height:150px;border-radius:34px;background:#F5DC80;opacity:.35;right:-55px;top:-72px;transform:rotate(24deg)}.hero p{margin:.35rem 0 0;color:var(--muted);max-width:900px}.eyebrow,.sidebar-label{color:#C95C2C;font-size:.74rem;font-weight:850;letter-spacing:.13em;text-transform:uppercase}.section-note{color:var(--muted);margin-top:-.45rem;margin-bottom:1rem;max-width:900px}
.sim-illustration{display:grid;grid-template-columns:repeat(9,auto);align-items:center;justify-content:center;gap:.45rem;margin:1rem 0 1.25rem;padding:1.15rem;background:#FFFAF5;border:1px solid #F0D3C0;border-radius:22px;box-shadow:var(--shadow)}.sim-object{min-width:96px;text-align:center;padding:.8rem .7rem;border-radius:15px;background:#FDE0CC;border:1px solid #F5B98F;box-shadow:0 7px 0 #E9B392;color:#493A32;font-weight:800}.sim-object.cpu{background:#FFB487}.sim-object.address{background:#F7E59D;border-color:#D9C56A;box-shadow:0 7px 0 #DCCB80}.sim-object.page{background:#CFE8D9;border-color:#8CC1A3;box-shadow:0 7px 0 #9ECBB0}.sim-object.ram{background:#BCD9EF;border-color:#8DB9D8;box-shadow:0 7px 0 #95BBD5}.sim-object.policy{background:#FFC29F}.sim-arrow{color:#E56C35;font-size:1.35rem;font-weight:900}
.metric-grid,.concept-grid,.model-grid,.event-grid,.ram-grid{display:grid;gap:.8rem}.metric-grid{grid-template-columns:repeat(auto-fit,minmax(150px,1fr));margin:.8rem 0 1.15rem}.concept-grid{grid-template-columns:repeat(auto-fit,minmax(205px,1fr))}.model-grid{grid-template-columns:repeat(auto-fit,minmax(250px,1fr))}.event-grid{grid-template-columns:repeat(auto-fit,minmax(145px,1fr));margin:.8rem 0}.ram-grid{grid-template-columns:repeat(auto-fit,minmax(82px,1fr));margin:1rem 0;max-height:320px;overflow-y:auto;padding:.35rem}
.metric-card,.card,.event-card{min-width:0;background:var(--surface);border:1px solid var(--line);padding:1rem;border-radius:17px;box-shadow:var(--shadow);transition:transform .18s ease,box-shadow .18s ease}.metric-card:hover,.card:hover{transform:translateY(-2px)}.metric-card small,.card small,.event-card small{display:block;color:var(--muted);font-size:.78rem;line-height:1.25;margin-bottom:.32rem}.metric-card strong{display:block;color:var(--text);font-size:clamp(1.05rem,1.75vw,1.55rem);line-height:1.15;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}.card strong,.event-card strong{color:var(--text)}.card p{margin:.45rem 0 0;font-size:.91rem}.positive{color:var(--greenText)!important}.negative,.victim{color:var(--redText)!important}.warning{color:#957316!important}.accepted{border-left:5px solid #83BE9A;background:#F3FBF6}.rejected{border-left:5px solid var(--red);background:#FFF5F3}.oracle{border-left:5px solid #E2C75A;background:#FFFBEA}
.ram-frame{position:relative;min-height:78px;padding:.78rem .45rem;border:1px dashed #D7BBAA;border-radius:14px;background:#FFF9F2;text-align:center;overflow:hidden;box-shadow:0 6px 0 rgba(174,120,87,.12);transition:transform .22s ease,box-shadow .22s ease,background .22s ease}.ram-frame:before{content:"";position:absolute;left:8%;right:8%;top:6px;height:5px;border-radius:8px;background:rgba(255,255,255,.72)}.ram-frame .label{color:var(--muted);font-size:.64rem;text-transform:uppercase;letter-spacing:.06em}.ram-frame .page{font-size:1rem;font-weight:850;color:var(--text);margin-top:.28rem;overflow-wrap:anywhere}.ram-frame.loaded{background:#EAF4FB;border:1px solid #91BEDD;box-shadow:0 7px 0 #BED9EB}.ram-frame.current{background:#E8F5ED;border:2px solid #78B891;box-shadow:0 8px 0 #B3D8C1;transform:translateY(-2px)}.ram-frame.selected{background:#FFE0CC;border-color:var(--orange);box-shadow:0 8px 0 #EFB28E}
.transition-grid{display:grid;grid-template-columns:1fr auto 1fr;gap:.8rem;align-items:center;margin:.9rem 0}.transition-panel{min-width:0;background:var(--surface);border:1px solid var(--line);border-radius:17px;padding:1rem;box-shadow:var(--shadow)}.transition-panel h4{margin:0 0 .7rem;color:var(--muted);font-size:.8rem;text-transform:uppercase;letter-spacing:.08em}.transition-pages{display:flex;gap:.5rem;flex-wrap:wrap}.page-chip{padding:.5rem .7rem;border:1px solid #8DB9D8;background:#EAF4FB;border-radius:10px;color:var(--blueText);font-weight:800;box-shadow:0 4px 0 #C5DCEB}.page-chip.evicted{border-color:#D56861;background:#FFE5E2;color:var(--redText);box-shadow:0 4px 0 #EFB6B0}.page-chip.loaded-new{border-color:#75AD8B;background:#E6F4EB;color:var(--greenText);box-shadow:0 4px 0 #B9DCC6}.transition-arrow{color:var(--orange2);font-size:1.6rem;font-weight:900}
.badge{display:inline-block;padding:.34rem .68rem;border-radius:999px;font-weight:850;font-size:.78rem}.hit-badge{background:#E2F3E8;color:var(--greenText);border:1px solid #7AB391}.fault-badge{background:#FFE5E2;color:var(--redText);border:1px solid #D66C65}.flow{display:flex;gap:.5rem;align-items:center;flex-wrap:wrap;margin:.7rem 0}.flow span{background:#FFF9F2;border:1px solid #E7C8B5;border-radius:12px;padding:.62rem .78rem;color:#493D36;font-weight:700;box-shadow:0 4px 0 rgba(185,121,84,.12)}.flow b{color:var(--orange2)}.scope{border:1px solid #E8C7B1;border-radius:14px;padding:.78rem .9rem;background:#FFF8EF;color:var(--muted);font-size:.88rem}.legend{display:flex;gap:.9rem;flex-wrap:wrap;color:var(--muted);font-size:.8rem}.dot{display:inline-block;width:.58rem;height:.58rem;border-radius:50%;margin-right:.3rem}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden;box-shadow:0 6px 20px rgba(139,86,52,.08)}.stButton>button{border-radius:13px;border:1px solid #E57943;background:#FF9D69;color:#3E2C23;font-weight:800;width:100%;box-shadow:0 5px 0 #DD7442;transition:transform .12s ease,box-shadow .12s ease}.stButton>button:hover{border-color:#CB5B28;color:#2E211B;background:#FFAE7F;transform:translateY(-1px);box-shadow:0 6px 0 #D96E3B}.stButton>button:active{transform:translateY(3px);box-shadow:0 2px 0 #D96E3B}.sidebar-label{margin-top:.3rem}div[role="radiogroup"] label{border-radius:12px;padding:.25rem .42rem;color:var(--text)}div[role="radiogroup"] label:has(input:checked){background:#FFE0CC;border:1px solid #F2B38C}.stTabs [data-baseweb="tab-list"]{gap:.35rem}.stTabs [data-baseweb="tab"]{background:#FFF8EF;border:1px solid #EBD0BE;border-radius:12px;padding:.5rem .8rem;color:var(--text)}[data-testid="stAlert"]{border-radius:14px;color:var(--text)}[data-baseweb="select"]>div,[data-baseweb="input"]>div{background:#FFFAF5!important;border-color:#E5C5B0!important;color:var(--text)!important}
@keyframes rise{from{opacity:.5;transform:translateY(6px)}to{opacity:1;transform:none}}@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media(max-width:900px){.sim-illustration{grid-template-columns:1fr}.sim-arrow{text-align:center;transform:rotate(90deg)}}
@media(max-width:760px){.block-container{padding-top:4.5rem;padding-left:.8rem;padding-right:.8rem}.hero{padding:1rem}.event-grid,.metric-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.ram-grid{grid-template-columns:repeat(auto-fit,minmax(68px,1fr))}.stHorizontalBlock{flex-wrap:wrap!important}.transition-grid{grid-template-columns:1fr}.transition-arrow{text-align:center;transform:rotate(90deg)}}
@media(max-width:480px){.event-grid,.metric-grid,.concept-grid,.model-grid{grid-template-columns:1fr}.ram-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
""", unsafe_allow_html=True)

# Presentation-only dark research theme. Scientific state, policies, models, and
# benchmark data remain owned by their existing backend modules.
st.markdown("""
<style>
:root{
  --bg:#080A0F;--sidebar:#11151D;--surface:#171C26;--surface-2:#1D2430;
  --orange:#4F8CFF;--orange2:#35D6E8;--yellow:#FFBE55;--green:#35C98A;
  --greenText:#55E0A6;--red:#FF6678;--redText:#FF8493;--blue:#4F8CFF;
  --blueText:#87B3FF;--warning:#FFBE55;--text:#F5F7FA;--muted:#A5ADBA;--line:#293141;
  --shadow:0 14px 34px rgba(0,0,0,.30),0 1px 0 rgba(255,255,255,.025)
}
html,body,[class*="css"]{color-scheme:dark}
*{box-sizing:border-box}
.stApp{background:#080A0F;color:var(--text)}
[data-testid="stHeader"]{background:rgba(8,10,15,.88);border-bottom:1px solid rgba(41,49,65,.72);backdrop-filter:blur(12px)}
[data-testid="stSidebar"]{background:#11151D;border-right:1px solid #293141;box-shadow:8px 0 28px rgba(0,0,0,.28)}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,[data-testid="stSidebar"] label{color:#D8DEE8}
.block-container{max-width:1400px;padding-top:4.25rem;padding-bottom:3rem}
h1,h2,h3,h4{color:var(--text)!important;letter-spacing:-.025em}
h1{font-size:clamp(1.85rem,3vw,2.75rem)!important}
p,li{color:#D8DEE8}.section-note{color:var(--muted)}
.eyebrow,.sidebar-label{color:var(--secondary);font-size:.73rem;font-weight:850;letter-spacing:.14em;text-transform:uppercase}
.hero{position:relative;overflow:hidden;padding:1.35rem 1.5rem;border:1px solid #303A4D;border-radius:22px;background:#171C26;margin:0 0 1.1rem;box-shadow:var(--shadow);animation:none}
.hero:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;background:#4F8CFF}
.hero:after{content:"";position:absolute;width:120px;height:120px;border-radius:32px;background:#4F8CFF;opacity:.07;right:-45px;top:-62px;transform:rotate(24deg)}
.hero p{margin:.35rem 0 0;color:var(--muted);max-width:900px}
.metric-card,.card,.event-card,.transition-panel{min-width:0;background:#171C26;border:1px solid #293141;border-radius:16px;box-shadow:var(--shadow);transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease}
.metric-card:hover,.card:hover{transform:translateY(-2px);border-color:#3B4B66;box-shadow:0 18px 40px rgba(0,0,0,.36)}
.metric-card small,.card small,.event-card small{color:var(--muted)}
.metric-card strong,.card strong,.event-card strong{color:var(--text)}
.card p{color:#C7CFDB}.positive{color:var(--greenText)!important}.negative,.victim{color:var(--redText)!important}.warning{color:var(--warning,#FFBE55)!important}
.accepted{border-left:4px solid #35C98A;background:#151F20}.rejected{border-left:4px solid #FF6678;background:#21191F}.oracle{border-left:4px solid #FFBE55;background:#211F18}
.sim-illustration{background:#11151D;border:1px solid #293141;box-shadow:var(--shadow)}
.sim-object{background:#1D2430;border:1px solid #3A465B;box-shadow:0 7px 0 #090C12;color:#E8ECF3}
.sim-object.cpu,.sim-object.policy{background:#192847;border-color:#4F8CFF;box-shadow:0 7px 0 #0D1830}
.sim-object.address{background:#292517;border-color:#6D5927;box-shadow:0 7px 0 #121005}
.sim-object.page{background:#142A27;border-color:#35C98A;box-shadow:0 7px 0 #071411}
.sim-object.ram{background:#1C2A3A;border-color:#486685;box-shadow:0 7px 0 #0B121B}.sim-arrow{color:#35D6E8}
.ram-grid{scrollbar-color:#3A465B #11151D;scrollbar-width:thin}
.ram-frame{background:#12161E;border:1px dashed #343D4D;box-shadow:0 7px 0 #05070A;color:#F5F7FA}
.ram-frame:before{background:rgba(255,255,255,.055)}.ram-frame .label{color:#8993A3}.ram-frame .page{color:#F5F7FA}
.ram-frame.loaded{background:#202B3A;border:1px solid #415574;box-shadow:0 7px 0 #0B121B}
.ram-frame.current{background:#142B25;border:2px solid #35C98A;box-shadow:0 8px 0 #082019;transform:translateY(-2px)}
.ram-frame.selected{background:#192847;border:2px solid #4F8CFF;box-shadow:0 8px 0 #0D1830}
.transition-panel h4{color:var(--muted)}.page-chip{border:1px solid #496180;background:#1F2B3A;color:#BBD4FF;box-shadow:0 4px 0 #0D131D}
.page-chip.evicted{border-color:#FF6678;background:#341B23;color:#FFAFB9;box-shadow:0 4px 0 #17080D}
.page-chip.loaded-new{border-color:#35C98A;background:#142B25;color:#6EE6B1;box-shadow:0 4px 0 #081813}.transition-arrow{color:#35D6E8}
.badge{font-weight:850}.hit-badge{background:#142B25;color:#6EE6B1;border:1px solid #35C98A}.fault-badge{background:#341B23;color:#FFAFB9;border:1px solid #FF6678}
.flow span{background:#171C26;border:1px solid #293141;color:#E8ECF3;box-shadow:0 4px 0 #090C12}.flow b{color:#35D6E8}
.scope{border:1px solid #293141;background:#11151D;color:var(--muted)}.legend{color:var(--muted)}
div[data-testid="stDataFrame"],div[data-testid="stTable"]{background:#171C26;border:1px solid #293141;border-radius:14px;overflow:hidden;box-shadow:0 8px 24px rgba(0,0,0,.25)}
.stButton>button,.stDownloadButton>button{border-radius:12px;border:1px solid #4F8CFF;background:#192847;color:#F5F7FA;font-weight:800;box-shadow:0 5px 0 #0D1830;transition:transform .12s ease,background .18s ease,border-color .18s ease,box-shadow .12s ease}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#78AAFF;color:#FFF;background:#22365E;transform:translateY(-1px);box-shadow:0 6px 0 #0D1830}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(3px);box-shadow:0 2px 0 #0D1830}
div[role="radiogroup"] label{border-radius:11px;padding:.3rem .48rem;color:#D8DEE8;border:1px solid transparent;transition:background .15s ease,border-color .15s ease}
div[role="radiogroup"] label:hover{background:#171C26;border-color:#293141}
div[role="radiogroup"] label:has(input:checked){background:rgba(79,140,255,.14);border:1px solid rgba(79,140,255,.55);box-shadow:inset 3px 0 #4F8CFF;color:#F5F7FA}
.stTabs [data-baseweb="tab-list"]{gap:.35rem;border-bottom-color:#293141}.stTabs [data-baseweb="tab"]{background:#11151D;border:1px solid #293141;border-radius:11px;color:#C7CFDB}.stTabs [aria-selected="true"]{background:#192847!important;color:#FFF!important;border-color:#4F8CFF!important}
[data-testid="stAlert"]{border-radius:14px;color:var(--text);background:#171C26;border-color:#293141}
[data-baseweb="select"]>div,[data-baseweb="input"]>div,[data-baseweb="base-input"]{background:#171C26!important;border-color:#344055!important;color:#F5F7FA!important}
[data-baseweb="select"] svg,[data-baseweb="input"] svg{fill:#A5ADBA}.stSlider [data-baseweb="slider"] div[role="slider"]{background:#4F8CFF;border-color:#87B3FF}
[data-testid="stMetric"]{background:#171C26;border:1px solid #293141;border-radius:15px;padding:.85rem 1rem;box-shadow:var(--shadow)}
[data-testid="stMetricLabel"]{color:#A5ADBA}[data-testid="stMetricValue"]{color:#F5F7FA}
hr{border-color:#293141!important}.dot{box-shadow:0 0 0 2px rgba(255,255,255,.04)}
code{color:#87B3FF;background:#11151D;border:1px solid #293141;border-radius:6px;padding:.1rem .28rem}
a{color:#75A8FF}a:hover{color:#35D6E8}
@media(max-width:760px){.block-container{padding-top:4.25rem;padding-left:.72rem;padding-right:.72rem}.metric-grid,.event-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.metric-card,.card,.event-card{padding:.82rem}.metric-card strong{font-size:clamp(1rem,5vw,1.35rem)}.ram-grid{grid-template-columns:repeat(auto-fit,minmax(70px,1fr))}}
@media(max-width:480px){.metric-grid,.event-grid,.concept-grid,.model-grid{grid-template-columns:1fr}.ram-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.hero{border-radius:17px}.stButton>button,.stDownloadButton>button{min-height:2.65rem}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
""", unsafe_allow_html=True)


@alt.theme.register("research_dark", enable=True)
def research_dark_theme():
    """Shared accessible dark styling for every Altair chart in the app."""
    return alt.theme.ThemeConfig({
        "config": {
            "background": "#171C26",
            "view": {"fill": "#171C26", "stroke": "#293141"},
            "axis": {
                "labelColor": "#A5ADBA", "titleColor": "#F5F7FA",
                "gridColor": "#293141", "gridOpacity": 0.65,
                "domainColor": "#3A4558", "tickColor": "#3A4558",
                "labelFontSize": 12, "titleFontSize": 13,
            },
            "legend": {"labelColor": "#A5ADBA", "titleColor": "#F5F7FA", "labelFontSize": 12},
            "title": {"color": "#F5F7FA", "fontSize": 16, "anchor": "start"},
            "header": {"labelColor": "#A5ADBA", "titleColor": "#F5F7FA"},
            "range": {"category": ["#4F8CFF", "#35D6E8", "#35C98A", "#FFBE55", "#FF6678", "#9B8CFF", "#D0D6E0"]},
        }
    })


@st.cache_data
def _read_csv(path, required):
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        st.error(f"Could not read {path.name}: {exc}")
        st.stop()
    missing = [name for name in required if name not in frame.columns]
    if missing:
        st.error(f"{path.name} is missing required columns: {', '.join(missing)}")
        st.stop()
    return frame


@st.cache_data
def load_stats():
    return _read_csv(ROOT / "results/trace_statistics.csv", ["trace", "total_memory_accesses", "read_accesses", "write_accesses", "unique_pages", "page_size_bytes"])


@st.cache_data
def load_results():
    return _read_csv(ROOT / "results/phase2/ai_comparison.csv", ["trace", "algorithm", "frames", "total_memory_accesses", "page_hits", "page_faults", "hit_rate", "page_fault_rate"])


@st.cache_data
def load_latency():
    return _read_csv(ROOT / "results/phase2/ai_improvement_latency.csv", ["trace", "frames", "improvement_vs_fifo_percent", "improvement_vs_lru_percent", "improvement_vs_lfu_percent", "gap_to_opt_faults", "inference_mean_us"])


@st.cache_data
def load_research_results():
    return _read_csv(ROOT / "results_hybrid/controlled_confidence_gate_2026-10-12/all_algorithm_comparison.csv", ["dataset", "frames", "algorithm", "total_accesses", "page_hits", "page_faults", "hit_rate", "page_fault_rate", "inference_mean_us"])


@st.cache_data
def load_pages(name):
    return _read_csv(ROOT / f"dataset/processed/{name.lower()}_pages.csv", ["page_number", "operation"])


@st.cache_resource
def load_original_gru():
    return load_model(ROOT / "models/gru_reuse.pt")


@st.cache_resource
def load_enhanced_gru():
    model, metadata = load_candidate(ROOT / "models/phase4/gru_e3.pt", "E3")
    return model, metadata


@st.cache_data
def load_phase4_validation():
    return _read_csv(ROOT / "results/phase4/validation_comparison.csv", [
        "dataset", "split", "frames", "configuration", "total_memory_accesses",
        "page_hits", "page_faults", "hit_rate", "page_fault_rate",
    ])


@st.cache_data
def load_phase4_heldout():
    return _read_csv(ROOT / "results/phase4/heldout_selected_comparison.csv", [
        "dataset", "split", "algorithm", "frames", "total_memory_accesses",
        "page_hits", "page_faults", "hit_rate", "page_fault_rate",
    ])


ALGORITHM_LABELS = {
    "GRU-AI": "Original GRU",
    "GRU-E3": "Enhanced GRU (E3 — Experimental)",
}


def algorithm_label(identifier):
    return ALGORITHM_LABELS.get(identifier, identifier)


def metric_grid(items):
    cards = [f'<div class="metric-card"><small>{html.escape(str(label))}</small><strong class="{tone}">{html.escape(str(value))}</strong></div>' for label, value, tone in items]
    st.markdown('<div class="metric-grid">' + ''.join(cards) + '</div>', unsafe_allow_html=True)


def cards(items):
    body = []
    for title, text, css in items:
        body.append(f'<div class="card {css}"><strong>{html.escape(title)}</strong><p>{html.escape(text)}</p></div>')
    st.markdown('<div class="concept-grid">' + ''.join(body) + '</div>', unsafe_allow_html=True)


def section_header(title, note):
    st.markdown(f"## {title}")
    st.markdown(f'<p class="section-note">{html.escape(note)}</p>', unsafe_allow_html=True)


def frame_html(event, capacity):
    cells = []
    for index in range(capacity):
        value = event.frames[index] if index < len(event.frames) else "EMPTY"
        classes = ["ram-frame"]
        if value != "EMPTY": classes.append("loaded")
        if value == event.current_page:
            classes.append("current" if event.status == "PAGE FAULT" else "selected")
        cells.append(f'<div class="{" ".join(classes)}"><div class="label">Frame {index + 1}</div><div class="page">{html.escape(str(value))}</div></div>')
    return '<div class="ram-grid">' + ''.join(cells) + '</div>'


def event_panel(event, capacity):
    status_class = "hit-badge" if event.status == "HIT" else "fault-badge"
    victim = str(event.victim) if event.victim is not None else "—"
    st.markdown(f'''<div class="event-grid"><div class="event-card"><small>Current request</small><strong>Page {event.current_page}</strong><br><span style="color:var(--muted)">{html.escape(str(event.operation))}</span></div><div class="event-card"><small>Result</small><span class="badge {status_class}">{event.status}</span></div><div class="event-card"><small>Evicted page</small><strong class="{'victim' if event.victim is not None else ''}">{victim}</strong></div><div class="event-card"><small>Progress</small><strong>{event.step:,} / {event.total_steps:,}</strong></div><div class="event-card"><small>Cumulative hits</small><strong>{event.hits:,}</strong><br><span class="positive">{event.hit_rate:.2%}</span></div><div class="event-card"><small>Cumulative faults</small><strong>{event.faults:,}</strong><br><span class="negative">{event.page_fault_rate:.2%}</span></div></div>''', unsafe_allow_html=True)
    st.markdown(frame_html(event, capacity), unsafe_allow_html=True)
    st.markdown('<div class="legend"><span><i class="dot" style="background:#35C98A"></i>newly loaded</span><span><i class="dot" style="background:#FF6678"></i>evicted / fault</span><span><i class="dot" style="background:#52667F"></i>resident</span><span><i class="dot" style="background:#4F8CFF"></i>selected hit</span></div>', unsafe_allow_html=True)


def gru_rows(simulator, event):
    history = simulator.gru_policy.history
    pages = list(event.predicted_next_use) if event.predicted_next_use else list(event.frames)
    return [{"resident_page": p, "predicted_next_use_distance": event.predicted_next_use.get(p), "selected_victim": p == event.victim, "recency": history.current_step - history.last[p], "cumulative_frequency": history.frequency[p], "recent_window_frequency": history.window_count[p], "previous_reuse_interval": history.previous_gap[p], "last_operation": history.last_operation[p]} for p in pages]


def resident_pages(simulator):
    """Return current residents without consulting future references."""
    if simulator.algorithm in ("GRU-AI", "GRU-E3"):
        return tuple(simulator.gru_policy.resident)
    return tuple(simulator.resident)


def record_step(controller):
    """Process one real backend event and preserve exact pre-eviction RAM."""
    before = resident_pages(controller.simulator)
    event = controller.step()
    if event is not None and event.victim is not None:
        st.session_state.last_eviction_before = before
        st.session_state.last_eviction_key = st.session_state.get("walk_key")
    return event


def next_eviction(controller):
    """Advance through real events and stop on the first reported victim."""
    controller.pause()
    event = None
    while not controller.simulator.done:
        event = record_step(controller)
        if event is not None and event.victim is not None:
            break
    return event


def transition_html(before, event):
    before_chips = []
    for page in before:
        css = "page-chip evicted" if page == event.victim else "page-chip"
        before_chips.append(f'<span class="{css}">Page {html.escape(str(page))}</span>')
    after_chips = []
    for page in event.frames:
        css = "page-chip loaded-new" if page == event.current_page else "page-chip"
        after_chips.append(f'<span class="{css}">Page {html.escape(str(page))}</span>')
    return f'''<div class="transition-grid"><div class="transition-panel"><h4>RAM before replacement</h4><div class="transition-pages">{''.join(before_chips)}</div></div><div class="transition-arrow">→</div><div class="transition-panel"><h4>RAM after replacement</h4><div class="transition-pages">{''.join(after_chips)}</div></div></div>'''


def render_eviction_explanation(algorithm, controller, event):
    if event is None or event.victim is None:
        return
    before = st.session_state.get("last_eviction_before", ())
    if st.session_state.get("last_eviction_key") != st.session_state.get("walk_key"):
        before = ()
    st.markdown("### Eviction decision")
    if before:
        st.markdown(transition_html(before, event), unsafe_allow_html=True)
    if algorithm in ("GRU-AI", "GRU-E3") and event.predicted_next_use:
        model_name = algorithm_label(algorithm)
        score_rows = [{
            "Resident Page": page,
            "Predicted Reuse Score": score,
            "Decision": "EVICTED — highest score" if page == event.victim else "Retained",
        } for page, score in event.predicted_next_use.items()]
        st.dataframe(
            pd.DataFrame(score_rows).style.apply(
                lambda row: ["background-color: #341B23; color: #FFAFB9; font-weight: 700" if row["Resident Page"] == event.victim else "" for _ in row],
                axis=1,
            ).format({"Predicted Reuse Score": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )
        st.success(
            f"RAM was full and page {event.current_page} caused a page fault. {model_name} evaluated "
            f"{len(event.predicted_next_use)} resident pages from historical access patterns. Page "
            f"{event.victim} received the highest predicted reuse-distance score "
            f"({event.predicted_next_use[event.victim]:.4f}), so it was evicted and page "
            f"{event.current_page} was loaded. These are model predictions from past information, "
            "not actual future references or OPT oracle values."
        )
    else:
        st.info(decision_text(algorithm, event))


def selected_metrics(dataset, algorithm, frames):
    if algorithm == "GRU-E3":
        rows = PHASE4_HELDOUT[(PHASE4_HELDOUT.dataset == dataset) &
                              (PHASE4_HELDOUT.algorithm == "E3") &
                              (PHASE4_HELDOUT.frames == frames)]
    else:
        rows = RESULTS[(RESULTS.trace == dataset) & (RESULTS.algorithm == algorithm) &
                       (RESULTS.frames == frames)]
    if rows.empty:
        st.error(f"No verified result exists for {dataset}, {algorithm}, {frames} frames.")
        st.stop()
    return rows.iloc[0]


def decision_text(algorithm, event):
    if event.victim is None:
        return "No victim was required: the request was a hit or an empty frame was available."
    messages = {
        "FIFO": f"FIFO evicted page {event.victim}, the page that entered RAM earliest.",
        "LRU": f"LRU evicted page {event.victim}, the resident page unused for the longest time.",
        "LFU": f"LFU evicted page {event.victim}, the least frequently used resident page (with deterministic recency tie-breaking).",
        "OPT": f"OPT evicted page {event.victim}, whose actual next use is farthest away. This is an offline oracle decision.",
    }
    if algorithm in ("GRU-AI", "GRU-E3") and event.predicted_next_use:
        return f"{algorithm_label(algorithm)} evicted page {event.victim}; its predicted next-use distance ({event.predicted_next_use[event.victim]:.3f}) was the largest resident score. Predictions are estimates from history, not actual future values."
    return messages.get(algorithm, "The selected policy chose the displayed victim.")


def render_overview(dataset, algorithm, frames):
    section_header("Overview", f"Verified frozen-test scorecard for {dataset} · {algorithm_label(algorithm)} · {frames} frames.")
    trace = STATS[STATS.trace.str.upper() == dataset].iloc[0]
    row = selected_metrics(dataset, algorithm, frames)
    st.markdown('''<div class="sim-illustration" aria-label="CPU to RAM virtual-memory flow"><div class="sim-object cpu">CPU</div><div class="sim-arrow">→</div><div class="sim-object address">Virtual Address</div><div class="sim-arrow">→</div><div class="sim-object page">4 KB Page</div><div class="sim-arrow">→</div><div class="sim-object ram">RAM Frames</div><div class="sim-arrow">→</div><div class="sim-object policy">Replacement</div></div>''', unsafe_allow_html=True)
    metric_grid([("Frozen-test accesses", f"{int(row.total_memory_accesses):,}", ""), ("Page hits", f"{int(row.page_hits):,}", "positive"), ("Page faults", f"{int(row.page_faults):,}", "negative"), ("Hit rate", f"{row.hit_rate:.2%}", "positive"), ("Fault rate", f"{row.page_fault_rate:.2%}", "negative")])
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("### System flow")
        st.markdown('<div class="flow"><span>CPU address</span><b>→</b><span>4 KB page</span><b>→</b><span>RAM lookup</span><b>→</b><span>Hit / fault</span><b>→</b><span>Replacement policy</span></div>', unsafe_allow_html=True)
        st.info("A hit finds the requested page in RAM. A fault loads it; when every frame is occupied, the selected policy chooses a victim.")
    with right:
        st.markdown("### Workload profile")
        metric_grid([("Full trace", f"{int(trace.total_memory_accesses):,}", ""), ("Reads / writes", f"{int(trace.read_accesses):,} / {int(trace.write_accesses):,}", ""), ("Unique pages", f"{int(trace.unique_pages):,}", "")])
    st.markdown("### Research status")
    cards([("Original GRU · Accepted default", "Frozen causal checkpoint remains the selected production policy.", "accepted"), ("Enhanced GRU E3 · Experimental", "Validation-selected Stage 4 candidate; available for controlled demonstration without replacing the accepted model.", "oracle"), ("Eight-agent orchestration", "Dependency-aware deterministic task agents with evidence handoffs and persistent workflow history.", ""), ("OPT · Oracle", "Offline theoretical lower bound; it alone sees future references.", "oracle")])


def get_walkthrough(dataset, algorithm, frames):
    pages = load_pages(dataset)
    limit = min(len(pages), 5000)
    key = (dataset, algorithm, frames, limit)
    if st.session_state.get("walk_key") != key:
        model = load_original_gru() if algorithm == "GRU-AI" else None
        enhanced_model = load_enhanced_gru()[0] if algorithm == "GRU-E3" else None
        demo = pages.iloc[:limit]
        st.session_state.walk_controller = PlaybackController(WalkthroughSimulator(
            demo.page_number.tolist(), demo.operation.tolist(), frames, algorithm,
            model=model, enhanced_model=enhanced_model,
        ))
        st.session_state.walk_key = key
    return st.session_state.walk_controller, limit


def render_live(dataset, algorithm, frames):
    section_header("Live Simulator", f"Actual backend state for {dataset} · {algorithm_label(algorithm)} · {frames} frames. Settings and progress persist across sections.")
    st.markdown('<div class="scope"><b>Demonstration scope:</b> first 5,000 accesses of the processed trace. Frozen benchmark charts use the separate final 150,000-access test partition.</div>', unsafe_allow_html=True)
    try:
        controller, limit = get_walkthrough(dataset, algorithm, frames)
    except Exception as exc:
        st.error(f"Cannot start walkthrough: {exc}")
        return
    speed = st.slider("Playback delay (seconds)", .05, 2.0, .40, .05, help="Delay between references while RUN is active.")
    b1, b2, b3, b4, b5 = st.columns(5)
    if b1.button("↺ RESET", width="stretch", help="Clear RAM and return to step zero."):
        controller.reset()
        st.session_state.pop("last_eviction_before", None)
        st.session_state.pop("last_eviction_key", None)
    if b2.button("STEP", width="stretch", help="Process exactly one reference."):
        record_step(controller)
    if b3.button("NEXT EVICTION", width="stretch", help="Process real accesses until this policy performs its next replacement."):
        event = next_eviction(controller)
        if event is None or event.victim is None:
            st.toast("The trace ended before another eviction occurred.")
    if b4.button("▶ RUN", width="stretch", help="Advance automatically."): controller.run()
    if b5.button("Ⅱ PAUSE", width="stretch", help="Stop playback without clearing state."): controller.pause()
    event = controller.simulator.last_event
    if event:
        event_panel(event, frames)
        if event.victim is not None:
            render_eviction_explanation(algorithm, controller, event)
        else:
            st.info(decision_text(algorithm, event))
    else:
        st.info(f"Ready at step 0 / {limit:,}. Select STEP or RUN.")
    with st.expander("Custom classical-policy demonstration", expanded=False):
        st.caption("GRU-AI is excluded here because arbitrary page strings do not provide the verified trace feature context required by its checkpoint.")
        raw = st.text_input("Page sequence", "7, 0, 1, 2, 0, 3, 0, 4", help="Comma-separated non-negative integer page IDs.")
        c1, c2 = st.columns(2)
        demo_algorithm = c1.selectbox("Custom algorithm", ["FIFO", "LRU", "LFU", "OPT"])
        demo_frames = c2.number_input("Custom frames", 1, 16, 3)
        try:
            sequence = [int(v.strip()) for v in raw.split(",") if v.strip()]
            if not sequence or any(p < 0 for p in sequence): raise ValueError("use non-negative integer pages")
            custom_key = (tuple(sequence), demo_algorithm, int(demo_frames))
            if st.session_state.get("custom_key") != custom_key:
                st.session_state.custom_controller = PlaybackController(WalkthroughSimulator(sequence, frames=int(demo_frames), algorithm=demo_algorithm))
                st.session_state.custom_key = custom_key
            custom = st.session_state.custom_controller
            r1, r2 = st.columns(2)
            if r1.button("Reset custom demo", width="stretch"): custom.reset()
            if r2.button("Next custom step", width="stretch"): custom.step()
            if custom.simulator.last_event:
                event_panel(custom.simulator.last_event, int(demo_frames))
                st.info(decision_text(demo_algorithm, custom.simulator.last_event))
            else: st.info(f"Ready at step 0 / {len(sequence)}.")
        except Exception as exc:
            st.warning(f"Invalid page sequence: {exc}")
    if controller.running and not controller.simulator.done:
        time.sleep(speed)
        before = resident_pages(controller.simulator)
        tick_event = controller.tick()
        if tick_event is not None and tick_event.victim is not None:
            st.session_state.last_eviction_before = before
            st.session_state.last_eviction_key = st.session_state.get("walk_key")
        st.rerun()
    elif controller.simulator.done:
        controller.pause()


PRIMARY_ORDER = ["FIFO", "LRU", "LFU", "OPT", "GRU-AI", "GRU-E3"]
PRIMARY_COLORS = ["#4F8CFF", "#35D6E8", "#9B8CFF", "#FFBE55", "#35C98A", "#FF8493"]


def phase5_comparison(dataset):
    """Combine like-for-like frozen test rows without changing source results."""
    accepted = RESULTS[RESULTS.trace == dataset].copy()
    accepted["display_algorithm"] = accepted.algorithm.map(algorithm_label)
    enhanced = PHASE4_HELDOUT[(PHASE4_HELDOUT.dataset == dataset) &
                              (PHASE4_HELDOUT.algorithm == "E3")].copy()
    enhanced = enhanced.rename(columns={"dataset": "trace"})
    enhanced["algorithm"] = "GRU-E3"
    enhanced["display_algorithm"] = algorithm_label("GRU-E3")
    columns = ["trace", "algorithm", "display_algorithm", "frames", "total_memory_accesses",
               "page_hits", "page_faults", "hit_rate", "page_fault_rate"]
    return pd.concat([accepted[columns], enhanced[columns]], ignore_index=True)


def render_comparison(dataset, algorithm, frames):
    section_header("Algorithm Comparison", "Six-policy comparison on the identical frozen chronological test split; E3 is explicitly experimental and Original GRU remains accepted.")
    chart = phase5_comparison(dataset)
    subset = chart[chart.frames == frames].copy()
    display = subset[["display_algorithm", "page_hits", "page_faults", "hit_rate", "page_fault_rate"]].copy()
    display = display.rename(columns={"display_algorithm": "algorithm"})
    display["hit_rate"] = display.hit_rate.map(lambda v: f"{v:.3%}")
    display["page_fault_rate"] = display.page_fault_rate.map(lambda v: f"{v:.3%}")
    st.dataframe(display, width="stretch", hide_index=True)
    scale = alt.Scale(domain=PRIMARY_ORDER, range=PRIMARY_COLORS)
    left, right = st.columns(2)
    with left:
        st.markdown(f"### Page Faults — {dataset} — {frames} Frames")
        st.altair_chart(alt.Chart(subset).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(x=alt.X("algorithm:N", title=None, sort=PRIMARY_ORDER), y=alt.Y("page_faults:Q", title="Page faults", scale=alt.Scale(zero=True)), color=alt.Color("algorithm:N", scale=scale, legend=None), tooltip=["algorithm", alt.Tooltip("page_faults:Q", format=",")]).properties(height=320), use_container_width=True)
    with right:
        st.markdown(f"### Hit Rate — {dataset} — {frames} Frames")
        st.altair_chart(alt.Chart(subset).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(x=alt.X("algorithm:N", title=None, sort=PRIMARY_ORDER), y=alt.Y("hit_rate:Q", title="Hit rate", axis=alt.Axis(format="%"), scale=alt.Scale(zero=True)), color=alt.Color("algorithm:N", scale=scale, legend=None), tooltip=["algorithm", alt.Tooltip("hit_rate:Q", format=".3%")]).properties(height=320), use_container_width=True)
    st.markdown(f"### Page Faults Across Frame Counts — {dataset}")
    st.altair_chart(alt.Chart(chart).mark_line(point=True, strokeWidth=2.3).encode(x=alt.X("frames:O", title="RAM frames", sort=[4, 8, 16, 32, 64]), y=alt.Y("page_faults:Q", title="Page faults", scale=alt.Scale(zero=False)), color=alt.Color("algorithm:N", scale=scale, sort=PRIMARY_ORDER), tooltip=["algorithm", "frames", alt.Tooltip("page_faults:Q", format=",")]).properties(height=360), use_container_width=True)
    improvement = LATENCY[(LATENCY.trace == dataset) & (LATENCY.frames == frames)].iloc[0]
    original_faults = int(subset[subset.algorithm == "GRU-AI"].page_faults.iloc[0])
    e3_faults = int(subset[subset.algorithm == "GRU-E3"].page_faults.iloc[0])
    e3_change = (original_faults - e3_faults) / original_faults * 100
    metric_grid([("Original GRU vs FIFO", f"{improvement.improvement_vs_fifo_percent:+.2f}%", "positive" if improvement.improvement_vs_fifo_percent >= 0 else "negative"), ("Original GRU vs LRU", f"{improvement.improvement_vs_lru_percent:+.2f}%", "positive" if improvement.improvement_vs_lru_percent >= 0 else "negative"), ("E3 vs Original GRU", f"{e3_change:+.2f}%", "positive" if e3_change >= 0 else "negative"), ("Original gap to OPT", f"{int(improvement.gap_to_opt_faults):,} faults", "warning")])
    st.caption("All rows use the same 150,000-access frozen test partition and frame count. E3 is a validation-selected experimental policy, not the accepted default. Positive improvement means fewer faults. OPT is an offline oracle because it uses future references.")


def render_ai_lab(dataset, frames):
    section_header("AI Model Lab", "Accepted Original GRU and validation-selected feature ablations; E3 remains experimental.")
    _, e3_metadata = load_enhanced_gru()
    metric_grid([("Accepted default", "Original GRU", "positive"), ("Experimental option", "Enhanced GRU E3", "warning"), ("E3 parameters", f"{int(e3_metadata['parameter_count']):,}", ""), ("Sequence length", "16 accesses", ""), ("Runtime", "PyTorch · CPU", "")])
    st.markdown("### Stage 4 feature configurations")
    cards([("E0 · Original schema", "Original historical features and accepted architecture; reference configuration.", "accepted"), ("E1", "Original features plus mean historical completed reuse interval.", ""), ("E2", "Original features plus 64-reference working-set membership.", ""), ("E3 · Selected experimentally", "Combines E1 and E2; selected by aggregate validation results before held-out evaluation.", "oracle")])
    st.markdown("### What the model learns")
    st.write("A gated recurrent unit (GRU) summarizes ordered access history. It predicts a page's next-use distance; on a full-cache fault, the resident page with the largest predicted distance is evicted.")
    st.markdown('<div class="flow"><span>Past page references</span><b>→</b><span>Historical features</span><b>→</b><span>16-step GRU</span><b>→</b><span>Predicted reuse distance</span><b>→</b><span>Rank residents</span><b>→</b><span>Evict maximum</span></div>', unsafe_allow_html=True)
    tabs = st.tabs(["Inputs", "Architecture", "Target & safeguards", "Live evidence"])
    with tabs[0]:
        cards([("Page identity", "Hashed page token embedding." ,""), ("Recency", "Accesses elapsed since last observation.", ""), ("Frequency", "Cumulative and recent-window counts.", ""), ("Reuse history", "Previous completed reuse interval.", ""), ("Operation", "Historical read/write state.", ""), ("Residency", "Whether the candidate is currently resident.", "")])
    with tabs[1]:
        st.markdown("**Input projection → GRU hidden state → regression head → predicted next-use distance**")
        st.caption("The frozen checkpoint and its victim-selection implementation are unchanged by this dashboard redesign.")
    with tabs[2]:
        st.warning("next_use_distance is the training target only. It is never an inference input. The test split is chronological, and OPT alone may inspect future references.")
    with tabs[3]:
        controller, key = st.session_state.get("walk_controller"), st.session_state.get("walk_key")
        if key and key[0] == dataset and key[1] in ("GRU-AI", "GRU-E3") and key[2] == frames and controller and controller.simulator.last_event:
            event = controller.simulator.last_event
            event_panel(event, frames)
            if event.predicted_next_use:
                st.dataframe(pd.DataFrame(gru_rows(controller.simulator, event)), width="stretch", hide_index=True)
                st.success(decision_text(key[1], event))
            else: st.info("The latest access required no full-cache eviction, so no resident scoring call was needed.")
        else:
            st.info("Choose Original GRU or Enhanced GRU E3, open Live Simulator, and STEP until a full-cache fault. The actual causal decision will remain available here.")
    st.markdown("### Known limitations")
    st.write("The model uses a 16-access context and hashed page identities, was evaluated on two workloads with 4 KB pages, and adds CPU inference overhead. Prediction error and ranking ambiguity grow in some larger-frame cases.")


def render_experiments(dataset):
    section_header("Research Experiments", "Controlled follow-up studies are shown separately from the accepted baseline.")
    cards([("Original GRU · Accepted", "Primary causal AI model and default policy.", "accepted"), ("Enhanced GRU E3 · Experimental", "Selected using validation only; held-out evidence is reported separately.", "oracle"), ("GRU-V2 · Rejected", "4 wins and 6 losses versus Original GRU across ten cases.", "rejected"), ("GRU-LRU Hybrid · Rejected", "8 wins and 2 losses, but failed the pre-registered SWIM regression guardrail.", "rejected")])
    validation = PHASE4_VALIDATION[PHASE4_VALIDATION.dataset == dataset].copy()
    validation["configuration"] = validation.configuration.fillna("E0")
    st.markdown(f"### Stage 4 validation results — {dataset}")
    st.caption("Candidate selection evidence only; these rows are not held-out test results.")
    st.dataframe(validation.pivot(index="frames", columns="configuration", values="page_faults").reset_index(), width="stretch", hide_index=True)
    aggregates = PHASE4_VALIDATION.groupby("configuration", as_index=False).page_faults.sum()
    baseline = int(aggregates[aggregates.configuration == "E0"].page_faults.iloc[0])
    aggregates["improvement_vs_e0_percent"] = (baseline - aggregates.page_faults) / baseline * 100
    st.dataframe(aggregates.rename(columns={"page_faults": "aggregate_validation_faults"}), width="stretch", hide_index=True)
    st.success("Validation-only selection: E3 had 198,334 aggregate faults (6.68% fewer than E0's 212,528), narrowly ahead of E1. This decision was frozen before the held-out test was inspected.")
    research = RESEARCH[RESEARCH.dataset == dataset].copy()
    focus = research[research.algorithm.isin(["Original GRU", "GRU-V2", "GRU-LRU Hybrid"])]
    st.markdown(f"### Controlled experiment results — {dataset}")
    table = focus.pivot(index="frames", columns="algorithm", values="page_faults").reset_index()
    st.dataframe(table, width="stretch", hide_index=True)
    st.altair_chart(alt.Chart(focus).mark_line(point=True, strokeWidth=2.5).encode(x=alt.X("frames:O", sort=[4,8,16,32,64], title="RAM frames"), y=alt.Y("page_faults:Q", title="Page faults", scale=alt.Scale(zero=False)), color=alt.Color("algorithm:N", title="Experimental policy"), tooltip=["algorithm", "frames", alt.Tooltip("page_faults:Q", format=",")]).properties(height=360), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.markdown("### GRU-V2 finding")
        st.error("Rejected. Improvements at selected GCC configurations did not generalize; six of ten frozen-test configurations degraded.")
    with right:
        st.markdown("### Hybrid finding")
        st.error("Rejected under its pre-registered rule. Despite eight improvements and a 5.27% aggregate fault reduction, SWIM 4/8-frame regressions exceeded the allowed guardrail.")
    st.caption("V2 and Hybrid are earlier completed experiments. Stage 4 validation and held-out results remain separated. The dashboard continues to default to Original GRU.")


def render_analytics(dataset, frames):
    section_header("Performance Analytics", "Frozen evidence with accepted, experimental, and oracle status kept explicit.")
    original_total = int(PHASE4_HELDOUT[PHASE4_HELDOUT.algorithm == "GRU-AI"].page_faults.sum())
    e3_total = int(PHASE4_HELDOUT[PHASE4_HELDOUT.algorithm == "E3"].page_faults.sum())
    research = RESEARCH[RESEARCH.dataset == dataset].copy()
    current = research[research.frames == frames].copy()
    causal = current[current.algorithm != "OPT"]
    winner = causal.loc[causal.page_faults.idxmin()]
    opt = current[current.algorithm == "OPT"].iloc[0]
    metric_grid([("Best causal policy", winner.algorithm, "positive"), ("Best causal faults", f"{int(winner.page_faults):,}", ""), ("OPT oracle faults", f"{int(opt.page_faults):,}", "warning"), ("Winner gap to OPT", f"{int(winner.page_faults-opt.page_faults):,}", "warning")])
    e3_pairs = PHASE4_HELDOUT[PHASE4_HELDOUT.algorithm.isin(["GRU-AI", "E3"])].pivot(
        index=["dataset", "frames"], columns="algorithm", values="page_faults")
    e3_wins = int((e3_pairs["E3"] < e3_pairs["GRU-AI"]).sum())
    metric_grid([("Original GRU held-out faults", f"{original_total:,}", ""), ("E3 held-out faults", f"{e3_total:,}", "positive"), ("Measured reduction", f"{original_total-e3_total:,} · {(original_total-e3_total)/original_total:.2%}", "positive"), ("E3 configuration wins", f"{e3_wins} / {len(e3_pairs)}", "")])
    st.warning("E3 is experimental: SWIM at 4 frames regressed by 123 faults, mean inference latency increased approximately 14.23%, and OPT remained better in every configuration.")
    tabs = st.tabs(["Configuration", "Across frames", "Dataset comparison", "Aggregate ranking"])
    with tabs[0]:
        show = current[["algorithm", "page_hits", "page_faults", "hit_rate", "page_fault_rate", "inference_mean_us"]].copy()
        st.dataframe(show, width="stretch", hide_index=True)
        st.altair_chart(alt.Chart(current).mark_bar().encode(x=alt.X("algorithm:N", sort="-y", title=None), y=alt.Y("page_faults:Q", title="Page faults"), color=alt.condition(alt.datum.algorithm == "OPT", alt.value("#FFBE55"), alt.value("#4F8CFF")), tooltip=["algorithm", "page_faults", alt.Tooltip("hit_rate:Q", format=".3%")]).properties(height=340), use_container_width=True)
    with tabs[1]:
        st.altair_chart(alt.Chart(research).mark_line(point=True).encode(x=alt.X("frames:O", sort=[4,8,16,32,64], title="RAM frames"), y=alt.Y("page_faults:Q", title="Page faults", scale=alt.Scale(zero=False)), color="algorithm:N", tooltip=["algorithm", "frames", "page_faults"]).properties(height=390), use_container_width=True)
    with tabs[2]:
        both = RESEARCH[RESEARCH.frames == frames]
        st.altair_chart(alt.Chart(both).mark_bar().encode(x=alt.X("algorithm:N", title=None), xOffset="dataset:N", y=alt.Y("page_faults:Q", title="Page faults"), color=alt.Color("dataset:N", scale=alt.Scale(range=["#4F8CFF", "#35D6E8"])), tooltip=["dataset", "algorithm", "page_faults"]).properties(height=390), use_container_width=True)
    with tabs[3]:
        aggregate = RESEARCH.groupby("algorithm", as_index=False).agg(total_faults=("page_faults", "sum"), mean_hit_rate=("hit_rate", "mean"))
        aggregate["rank_by_faults"] = aggregate.total_faults.rank(method="min").astype(int)
        aggregate = aggregate.sort_values("total_faults")
        st.dataframe(aggregate, width="stretch", hide_index=True)
        st.caption("Aggregate totals sum both workloads and all five frame counts. OPT remains an oracle and should not be interpreted as a deployable causal policy.")


def render_methodology():
    section_header("Methodology", "Reproducible trace processing, chronological learning, frozen evaluation, and explicit leakage controls.")
    st.markdown("### Data and preprocessing")
    cards([("GCC and SWIM", "Real hexadecimal address traces with read/write operations.", ""), ("Page conversion", "virtual_page = address // 4096; originals remain unchanged.", ""), ("Historical features", "Page ID, recency, frequency, recent frequency, prior reuse, operation, and residency.", "")])
    st.markdown("### Chronological research protocol")
    st.markdown('<div class="flow"><span>Train 70%</span><b>→</b><span>Validation 15%</span><b>→</b><span>Freeze choices</span><b>→</b><span>Test 15%</span><b>→</b><span>Report all cases</span></div>', unsafe_allow_html=True)
    st.write("The frozen test partition covers source steps 850,001–1,000,000 for each workload. Adjacent accesses are never randomly shuffled across splits.")
    st.markdown("### Stage 4 controlled feature experiment")
    st.write("E1 added mean historical completed reuse interval, E2 added 64-reference working-set membership, and E3 combined both. E3 was selected using only chronological validation results; the held-out partition was evaluated once after selection.")
    st.markdown("### Leakage prevention")
    st.success("GRU inference receives only features available at the current step. next_use_distance is target-only. OPT is kept separate because it uses the future trace as an offline theoretical oracle.")
    st.markdown("### Evaluation metrics")
    st.write("Primary metric: page faults. Secondary metrics: hits, hit/fault rates, improvement against practical baselines, gap to OPT, and GRU inference latency. Every policy receives the identical trace partition and frame count.")


@st.cache_data(ttl=5, show_spinner=False)
def load_agent_progress(db_mtime):
    tracker = ProgressTracker(ROOT)
    return tracker.records(), tracker.summary()


@st.cache_data(ttl=3, show_spinner=False)
def load_workflow_progress(db_path_text, db_mtime):
    return workflow_snapshot(Path(db_path_text))


def _workflow_dot(graph):
    """Build a DOT diagram from recorded nodes and dependency edges."""
    lines = ["digraph workflow {", "rankdir=LR;", 'bgcolor="transparent";',
             'node [shape=box style="rounded,filled" fontcolor="#F5F7FA" color="#3A4558" fontname="Arial"];',
             'edge [color="#667085" fontcolor="#A5ADBA" fontname="Arial" fontsize=9];']
    for node in graph["nodes"]:
        label = f"{node['agent_name']}\\n{node['status']} · {node['attempt_count']} attempt(s)"
        if node["duration_seconds"] is not None:
            label += f" · {node['duration_seconds']:.2f}s"
        safe_label = label.replace('"', "'")
        lines.append(f'"{node["task_id"]}" [label="{safe_label}" fillcolor="{node["color"]}33" color="{node["color"]}"];')
    for edge in graph["edges"]:
        style = "solid" if edge["required"] else "dashed"
        label = "required" if edge["required"] else "optional"
        color = "#35D6E8" if edge["handoff_recorded"] else "#667085"
        if edge["handoff_recorded"]:
            label += " · handoff recorded"
        lines.append(f'"{edge["source"]}" -> "{edge["target"]}" [style={style} color="{color}" label="{label}"];')
    lines.append("}")
    return "\n".join(lines)


def render_automatic_workflows(db_path):
    snapshot = load_workflow_progress(str(db_path), db_path.stat().st_mtime_ns)
    summary = snapshot["summary"]
    st.markdown("### Automatic Multi-Agent Workflow")
    st.caption("Dependency-aware deterministic Python agents. Blue arrows indicate an actual recorded handoff; gray arrows show declared dependencies only.")
    metric_grid([
        ("Total workflows", summary["total_workflows"], ""),
        ("Successful workflows", summary["successful_workflows"], "positive"),
        ("Failed workflows", summary["failed_workflows"], "negative"),
        ("Active workflows", summary["active_workflows"], "warning"),
        ("Total messages", summary["total_messages"], ""),
        ("Automatic handoffs", summary["automatic_handoffs"], ""),
        ("Agent executions", summary["agent_executions"], ""),
        ("Retry attempts", summary["retry_attempts"], "warning"),
    ])
    st.caption(f"Execution provenance: {summary['workflow_executions']} workflow-engine records · {summary['historical_executions']} reconstructed historical records · remaining records are direct deterministic-agent runs.")

    with st.expander("Launch a verified workflow", expanded=False):
        launch_kind = st.selectbox("Workflow", ["Demo (five agents)", "Full validation (eight agents)"], key="workflow_launch_kind")
        requested = "demo" if launch_kind.startswith("Demo") else "full"
        confirmed = st.checkbox("I confirm that I want to run this deterministic validation workflow now.", key="workflow_launch_confirm")
        active = summary["active_workflows"] > 0
        if active:
            st.warning("Launch disabled because a workflow is currently active.")
        if st.button("Run workflow", disabled=active or not confirmed or st.session_state.get("workflow_launching", False), key="run_workflow_button"):
            st.session_state.workflow_launching = True
            try:
                with st.spinner("Running the allowlisted workflow synchronously…"):
                    result = launch_workflow(ROOT, requested)
                st.session_state.last_launched_workflow = result["workflow_id"]
                st.success(f"Workflow completed with {result['status']}: {result['workflow_id']}")
                load_workflow_progress.clear()
            except Exception as exc:
                st.error(f"Workflow launch failed: {type(exc).__name__}: {exc}")
            finally:
                st.session_state.workflow_launching = False
        if st.session_state.get("last_launched_workflow"):
            st.code(st.session_state.last_launched_workflow)
        st.caption("The launcher calls the existing Python API with a fixed allowlist. It never builds a shell command from user input.")

    workflows = snapshot["workflows"]
    if not workflows:
        st.info("No workflow history has been recorded yet.")
        return
    mode = st.selectbox("Workflow selection", ["Latest workflow", "Successful workflows", "Failed workflows", "All workflows"], key="workflow_filter")
    candidates = select_workflows(workflows, mode)
    if not candidates:
        st.info(f"No records match {mode.lower()}.")
        return
    labels = {f"{w['created_at']} · {w['status']} · {w['workflow_type']} · {w['workflow_id']}": w for w in candidates}
    selected = labels[st.selectbox("Recorded workflow", list(labels), key="workflow_selected_id")]
    metric_grid([
        ("Workflow status", selected["status"], "positive" if selected["status"] == "PASS" else "negative"),
        ("Duration", f"{selected['duration_seconds']:.2f}s" if selected["duration_seconds"] is not None else "In progress", ""),
        ("Messages", len(selected["messages"]), ""),
        ("Handoffs", selected["handoff_count"], ""),
        ("Evidence artifacts", selected["evidence_count"], ""),
        ("Retries", selected["retry_count"], "warning"),
    ])
    st.json({"workflow_id": selected["workflow_id"], "workflow_type": selected["workflow_type"],
             "started_at": selected["started_at"], "completed_at": selected["completed_at"],
             "decision": selected["decision"], "decision_reason": selected["decision_reason"]}, expanded=False)

    st.markdown("#### Recorded dependency graph")
    st.graphviz_chart(_workflow_dot(graph_data(selected)), width="stretch")
    st.caption("Solid edges are required dependencies; dashed edges are optional. An edge is marked as a handoff only when SQLite contains TASK_HANDOFF evidence.")

    st.markdown("#### Agent communication timeline")
    message_types = sorted({m["message_type"] for m in selected["messages"]})
    participating = sorted({value for m in selected["messages"] for value in (m["sender_agent_id"], m["receiver_agent_id"])})
    c1, c2 = st.columns(2)
    agent_filter = c1.selectbox("Agent filter", ["All", *participating], key="message_agent_filter")
    type_filter = c2.selectbox("Message type", ["All", *message_types], key="message_type_filter")
    messages = filter_messages(selected["messages"], agent_filter, type_filter)
    timeline = [{"Timestamp": m["timestamp"], "Sender": m["sender_agent_id"], "Receiver": m["receiver_agent_id"],
                 "Type": m["message_type"], "Task": m["task_id"], "Status": m["status"],
                 "Artifacts": ", ".join(str(a.get("path", a)) if isinstance(a, dict) else str(a) for a in m["artifact_references"])}
                for m in messages]
    if timeline:
        st.dataframe(pd.DataFrame(timeline), width="stretch", hide_index=True)
    else:
        st.info("No messages match the selected filters.")

    st.markdown("#### Agent execution details")
    task_rows = []
    for task in selected["tasks"]:
        deps = [d["dependency_task_key"] + (" (optional)" if not d["required"] else "") for d in task["dependencies"]]
        outputs = task["output_summary"].get("output_paths", []) if isinstance(task["output_summary"], dict) else []
        error = task["error_information"].get("reason", "") if isinstance(task["error_information"], dict) else ""
        task_rows.append({"Agent": AGENTS.get(task["agent_id"], task["agent_id"]), "Task": task["task_key"],
                          "Status": task["status"], "Attempts": task["attempt_count"],
                          "Duration": task["duration_seconds"], "Dependencies": ", ".join(deps) or "None",
                          "Evidence": ", ".join(outputs), "Error": error})
    st.dataframe(pd.DataFrame(task_rows), width="stretch", hide_index=True)
    for task in selected["tasks"]:
        name = AGENTS.get(task["agent_id"], task["agent_id"])
        with st.expander(f"{name} · {task['task_key']} · {task['status']}"):
            related = [m for m in selected["messages"] if m.get("task_id") == task["task_id"]]
            st.json({"inputs": task["input_configuration"], "outputs": task["output_summary"],
                     "execution_id": task["latest_execution_id"], "attempts": task["attempt_count"],
                     "duration_seconds": task["duration_seconds"], "errors": task["error_information"],
                     "related_messages": related})

    if selected["status"] == "FAIL":
        st.error("FAILED means an agent executed unsuccessfully. SKIPPED means a required predecessor failed, so the task was not run. RETRY_REQUEST records a scheduled new attempt; none of these states are rewritten.")


def render_agent_monitoring():
    section_header("Agent Monitoring & Progress", "Persistent, evidence-based execution history for all eight deterministic task agents.")
    db_path = ROOT / "reports/agent_progress/agent_progress.sqlite3"
    if not db_path.exists():
        st.warning("No execution history exists yet. Run: python3 agents/coordinator.py all")
        return
    render_automatic_workflows(db_path)
    st.markdown("---")
    st.markdown("### Agent-specific execution history")
    records, summary = load_agent_progress(db_path.stat().st_mtime_ns)
    metric_grid([("Total agents", f"{summary['total_agents']}", ""),
                 ("Recorded executions", f"{summary['total_executions']}", ""),
                 ("Successful", f"{summary['successful']}", "positive"),
                 ("Failed", f"{summary['failed']}", "negative"),
                 ("Partial / skipped", f"{summary['partial'] + summary['skipped']}", "warning")])
    if not records:
        st.info("The tracker is initialized, but no verified execution has been recorded.")
        return
    progress = progress_by_agent(records)
    latest_rows = []
    for agent_id, name in AGENTS.items():
        item = progress[agent_id]; latest = item["latest"]
        latest_rows.append({"Agent": name, "Recorded executions": item["recorded_executions"],
                            "Latest status": latest["status"] if latest else "Unavailable",
                            "Latest timestamp": latest["event_timestamp"] if latest else "Unavailable",
                            "Latest tests passed": latest["tests_passed"] if latest else None,
                            "Latest errors": len(latest["errors"]) if latest else None})
    st.markdown("### Latest status by agent")
    st.dataframe(pd.DataFrame(latest_rows), width="stretch", hide_index=True)

    frame = pd.DataFrame(records)
    frame["timestamp"] = pd.to_datetime(frame.event_timestamp, errors="coerce", format="mixed", utc=True)
    frame["result"] = frame.status.map({"PASS": 1, "PARTIAL": .5, "SKIPPED": 0, "FAIL": -1, "RUNNING": .25})
    left, right = st.columns(2)
    with left:
        st.markdown("### Execution timeline")
        st.altair_chart(alt.Chart(frame).mark_circle(size=95).encode(
            x=alt.X("timestamp:T", title="Execution time"), y=alt.Y("agent_name:N", title=None),
            color=alt.Color("status:N", scale=alt.Scale(domain=["PASS","FAIL","PARTIAL","SKIPPED","RUNNING"],
                                                          range=["#35C98A","#FF6678","#FFBE55","#A5ADBA","#4F8CFF"])),
            tooltip=["execution_id", "agent_name", "status", "event_timestamp", "scope_key", "source"]
        ).properties(height=330), use_container_width=True)
    with right:
        st.markdown("### Validation and test evidence")
        metric_rows = []
        for record in records:
            metric_rows.append({"Agent": record["agent_name"], "Timestamp": record["event_timestamp"],
                                "Tests passed": record["tests_passed"], "Tests failed": record["tests_failed"],
                                "Errors": len(record["errors"]), "Duration": record["duration_seconds"]})
        metrics_df = pd.DataFrame(metric_rows)
        metrics_df["Timestamp"] = pd.to_datetime(metrics_df["Timestamp"], errors="coerce", format="mixed", utc=True)
        st.altair_chart(alt.Chart(metrics_df.dropna(subset=["Duration"])).mark_line(point=True).encode(
            x=alt.X("Timestamp:T", title="Execution time"), y=alt.Y("Duration:Q", title="Duration (seconds)"),
            color=alt.Color("Agent:N"), tooltip=["Agent", "Tests passed", "Tests failed", "Errors", "Duration"]
        ).properties(height=330), use_container_width=True)

    st.markdown("### Improvements and regressions")
    changes = []
    for agent_id, name in AGENTS.items():
        comparison = progress[agent_id]["comparison"]
        if comparison:
            for change in comparison["changes"]:
                changes.append({"Agent": name, **change})
    if changes: st.dataframe(pd.DataFrame(changes), width="stretch", hide_index=True)
    else: st.info("No two executions with matching agent and scope have comparable numeric metrics yet.")

    st.markdown("### Error history")
    errors = [{"Timestamp": r["event_timestamp"], "Agent": r["agent_name"], "Execution": r["execution_id"], "Error": error}
              for r in records for error in r["errors"]]
    if errors: st.dataframe(pd.DataFrame(errors), width="stretch", hide_index=True)
    else: st.success("No recorded execution errors.")

    st.markdown("### Individual execution details")
    labels = {f"{r['event_timestamp']} · {r['agent_name']} · {r['status']} · {r['execution_id'][-8:]}": r for r in reversed(records)}
    selected = labels[st.selectbox("Execution", list(labels))]
    detail_tabs = st.tabs(["Task & metrics", "Actions & outputs", "Errors & warnings", "Evidence & checksums"])
    with detail_tabs[0]:
        st.write(selected["task_description"]); st.json({"status": selected["status"], "scope": selected["scope_key"],
            "source": selected["source"], "duration_seconds": selected["duration_seconds"],
            "tests_passed": selected["tests_passed"], "tests_failed": selected["tests_failed"],
            "validation_metrics": selected["validation_metrics"], "historical": bool(selected["historical"])})
    with detail_tabs[1]: st.json({"actions": selected["actions_performed"], "outputs": selected["output_paths"]})
    with detail_tabs[2]: st.json({"errors": selected["errors"], "warnings": selected["warnings"]})
    with detail_tabs[3]: st.json({"evidence": selected["evidence_links"], "artifact_checksums": selected["artifact_checksums"], "git_commit": selected["git_commit"]})

    st.markdown("### Faculty report downloads")
    report_dir = ROOT / "reports/agent_progress"
    downloads = [("Consolidated progress report", report_dir / "consolidated_agent_progress.md", "text/markdown"),
                 ("Execution history CSV", report_dir / "execution_history.csv", "text/csv"),
                 ("Improvement/regression summary", report_dir / "improvement_regression_summary.md", "text/markdown"),
                 ("Evidence index", report_dir / "evidence_index.md", "text/markdown")]
    columns = st.columns(2)
    for index, (label, path, mime) in enumerate(downloads):
        if path.exists():
            columns[index % 2].download_button(label, path.read_bytes(), file_name=path.name, mime=mime, width="stretch")
    pdf = report_dir / "consolidated_agent_progress.pdf"
    if pdf.exists(): st.download_button("PDF report", pdf.read_bytes(), file_name=pdf.name, mime="application/pdf")
    else: st.caption("PDF export is unavailable because the optional ReportLab dependency is not installed. Markdown and CSV exports are verified.")
    st.caption("PASS describes the recorded task and validations only. The dashboard never invents project-completion percentages.")


def render_about():
    section_header("About Project", "A Computer Organization and Architecture research demonstrator connecting virtual-memory policy with causal sequence learning.")
    st.markdown("### Project objective")
    st.write("This simulator explains page replacement step by step, compares classical and causal GRU policies on real GCC and SWIM traces, and records evidence from eight automatically orchestrated deterministic task agents.")
    st.markdown("### Technology stack")
    cards([("Frontend", "Streamlit, native components, minimal responsive CSS, Altair charts.", ""), ("Backend", "Python, pandas, deterministic page-replacement simulators.", ""), ("AI", "PyTorch GRU inference on CPU with a frozen checkpoint.", ""), ("Quality", "unittest regression, leakage, integrity, playback, and policy tests.", "")])
    st.markdown("### Project architecture")
    st.markdown('<div class="flow"><span>GCC / SWIM traces</span><b>→</b><span>Preprocessing</span><b>→</b><span>Page sequence</span><b>→</b><span>FIFO · LRU · LFU · OPT · Original GRU · E3</span><b>→</b><span>Evaluation</span><b>→</b><span>Dashboard</span></div>', unsafe_allow_html=True)
    st.markdown("### Scope and limitations")
    st.write("Results cover two traces, 4 KB pages, five tested frame counts, one accepted Original GRU, and one optional validation-selected E3 experiment. The simulator does not model dirty-page writeback cost, storage latency, multiprocess scheduling, or hardware TLB behavior. E3, V2, and hybrid results never silently replace the accepted default.")
    st.info("For reproducibility, launch from the project root with: python3 -m streamlit run app/streamlit_app.py --server.port 8502")


STATS, RESULTS, LATENCY, RESEARCH = load_stats(), load_results(), load_latency(), load_research_results()
PHASE4_VALIDATION, PHASE4_HELDOUT = load_phase4_validation(), load_phase4_heldout()
st.markdown('<div class="hero"><div class="eyebrow">Computer Organization · Interactive Learning Studio</div><h1>Virtual Memory & AI Page Replacement</h1><p><strong>An Interactive Computer Organization Simulator</strong></p><p>Explore real memory traces, visualize RAM transitions, and inspect causal GRU decisions through a warm, hands-on learning environment.</p></div>', unsafe_allow_html=True)

NAV = ["Overview", "Live Simulator", "Algorithm Comparison", "AI Model Lab", "Research Experiments", "Performance Analytics", "Methodology", "Agent Monitoring & Progress", "About Project"]
with st.sidebar:
    st.markdown('<div class="sidebar-label">Research workspace</div>', unsafe_allow_html=True)
    section = st.radio("Navigation", NAV, key="active_section", label_visibility="collapsed")
    st.divider()
    st.markdown('<div class="sidebar-label">Active configuration</div>', unsafe_allow_html=True)
    dataset = st.selectbox("Dataset", ["GCC", "SWIM"], help="Verified real memory-reference workload.")
    algorithm = st.selectbox("Algorithm", PRIMARY_ORDER, format_func=algorithm_label,
                             help="OPT is an offline oracle; Original GRU is accepted; E3 is experimental.")
    frames = st.selectbox("RAM frames", [4, 8, 16, 32, 64], index=1)
    st.caption("These controls drive Overview, Live Simulator, comparisons, AI evidence, and analytics.")
    st.divider()
    st.success("Selected AI: Original GRU")
    st.warning("Optional experiment: Enhanced GRU E3")
    st.error("Rejected experiments: V2 & Hybrid")

if section == "Overview": render_overview(dataset, algorithm, frames)
elif section == "Live Simulator": render_live(dataset, algorithm, frames)
elif section == "Algorithm Comparison": render_comparison(dataset, algorithm, frames)
elif section == "AI Model Lab": render_ai_lab(dataset, frames)
elif section == "Research Experiments": render_experiments(dataset)
elif section == "Performance Analytics": render_analytics(dataset, frames)
elif section == "Methodology": render_methodology()
elif section == "Agent Monitoring & Progress": render_agent_monitoring()
else: render_about()

st.caption("Verified GCC/SWIM research · 4 KB pages · Original GRU accepted default · E3 experimental · no training occurs in this dashboard · OPT is oracle-only")
