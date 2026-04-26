"""
╔═══════════════════════════════════════════════════════════╗
║   AXIOM — Automated Intelligence Platform                ║
║   Upload your data. We do the rest.                      ║
╚═══════════════════════════════════════════════════════════╝
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import io, warnings, time
from datetime import datetime
from anthropic import Anthropic

from demo_data import DEMO_DATASETS
from ml_engine import (
    detect_problem, auto_detect_target, auto_prepare_features,
    train_classification, train_regression, run_clustering, compute_shap_importance
)

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AXIOM Analytics",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════════════
# DESIGN — Light editorial + dark accents (Power BI inspired)
# ═══════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@300;400;500&display=swap');

:root {
  --cream:      #faf8f5;
  --white:      #ffffff;
  --ink:        #0d1117;
  --ink-soft:   #1e2530;
  --ink-mid:    #3a4455;
  --ink-light:  #6b7a8d;
  --ink-faint:  #a8b3c0;
  --line:       #e4e8ed;
  --line-soft:  #f0f2f5;
  --azure:      #0066ff;
  --azure-dim:  #0052cc;
  --azure-pale: #e8f0fe;
  --emerald:    #00875a;
  --emer-pale:  #e3f5ef;
  --ruby:       #de3618;
  --ruby-pale:  #fce9e7;
  --gold:       #b85c00;
  --gold-pale:  #fdf0e0;
  --violet:     #6200ea;
  --viol-pale:  #ede7f6;
  --shadow-sm:  0 1px 4px rgba(0,0,0,0.06);
  --shadow-md:  0 4px 16px rgba(0,0,0,0.08);
  --shadow-lg:  0 12px 40px rgba(0,0,0,0.12);
  --radius:     10px;
}

*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"], .main {
  background: var(--cream) !important;
  color: var(--ink) !important;
  font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stSidebar"] {
  background: var(--ink) !important;
  border-right: none !important;
}
[data-testid="stSidebar"] * { color: #c8d0d8 !important; }
[data-testid="stSidebar"] > div { padding: 0 !important; }

#MainMenu, footer, header,
[data-testid="stDecoration"],
[data-testid="stToolbar"] { display: none !important; }

/* ── Sidebar ── */
.axiom-brand {
  padding: 28px 20px 20px;
  border-bottom: 1px solid #1e2530;
}
.axiom-logo {
  font-family: 'Playfair Display', serif;
  font-size: 1.7rem;
  font-weight: 900;
  color: #ffffff !important;
  letter-spacing: -0.5px;
}
.axiom-logo span { color: #0066ff !important; }
.axiom-tagline {
  font-family: 'DM Sans', sans-serif;
  font-size: 0.72rem;
  color: #4a5568 !important;
  margin-top: 4px;
  letter-spacing: 0.5px;
}

.nav-label {
  padding: 18px 20px 6px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.58rem;
  color: #3a4455 !important;
  letter-spacing: 3px;
  text-transform: uppercase;
}

[data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: 0 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.85rem !important;
  color: #8892a0 !important;
  padding: 10px 20px !important;
  cursor: pointer !important;
  border-left: 3px solid transparent !important;
  transition: all 0.15s !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
  color: #e2e8f0 !important;
  background: rgba(255,255,255,0.04) !important;
}

/* ── Cards ── */
.kpi-row { display: grid; gap: 14px; margin-bottom: 24px; }
.kpi-card {
  background: var(--white);
  border-radius: var(--radius);
  padding: 20px 22px;
  box-shadow: var(--shadow-sm);
  border: 1px solid var(--line);
  position: relative;
  overflow: hidden;
}
.kpi-card::after {
  content: '';
  position: absolute;
  bottom: 0; left: 0; right: 0;
  height: 3px;
  background: var(--kpi-color, var(--azure));
}
.kpi-value {
  font-family: 'Playfair Display', serif;
  font-size: 2rem;
  font-weight: 700;
  color: var(--kpi-color, var(--azure));
  line-height: 1;
}
.kpi-label {
  font-size: 0.72rem;
  color: var(--ink-light);
  font-weight: 500;
  text-transform: uppercase;
  letter-spacing: 1.5px;
  margin-top: 6px;
}
.kpi-delta {
  font-size: 0.78rem;
  color: var(--ink-faint);
  margin-top: 4px;
}

/* ── Section headers ── */
.section-title {
  font-family: 'Playfair Display', serif;
  font-size: 1.3rem;
  font-weight: 700;
  color: var(--ink);
  margin: 28px 0 16px 0;
}
.section-sub {
  font-size: 0.82rem;
  color: var(--ink-light);
  margin-top: -10px;
  margin-bottom: 16px;
}

/* ── Chart container ── */
.chart-card {
  background: var(--white);
  border-radius: var(--radius);
  padding: 20px;
  box-shadow: var(--shadow-sm);
  border: 1px solid var(--line);
  margin-bottom: 16px;
}
.chart-title {
  font-family: 'DM Sans', sans-serif;
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--ink-mid);
  text-transform: uppercase;
  letter-spacing: 1.5px;
  margin-bottom: 12px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--line-soft);
}

/* ── Model cards ── */
.model-card {
  background: var(--white);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 18px;
  margin-bottom: 12px;
  box-shadow: var(--shadow-sm);
  transition: box-shadow 0.2s;
}
.model-card:hover { box-shadow: var(--shadow-md); }
.model-card.best {
  border-color: var(--azure);
  background: linear-gradient(135deg, var(--white) 0%, var(--azure-pale) 100%);
}
.model-name {
  font-family: 'DM Sans', sans-serif;
  font-weight: 600;
  font-size: 0.95rem;
  color: var(--ink);
}
.model-badge {
  display: inline-block;
  padding: 2px 10px;
  border-radius: 20px;
  font-size: 0.65rem;
  font-weight: 600;
  letter-spacing: 1px;
  text-transform: uppercase;
  margin-left: 8px;
}
.badge-best { background: var(--azure-pale); color: var(--azure-dim); }
.badge-good { background: var(--emer-pale); color: var(--emerald); }
.badge-avg  { background: var(--gold-pale); color: var(--gold); }

/* ── AI explanation box ── */
.ai-explain {
  background: linear-gradient(135deg, #f8faff 0%, var(--azure-pale) 100%);
  border: 1px solid #c7d9fd;
  border-left: 4px solid var(--azure);
  border-radius: var(--radius);
  padding: 20px 24px;
  margin: 16px 0;
  font-size: 0.88rem;
  line-height: 1.7;
  color: var(--ink-soft);
}
.ai-explain .ai-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.62rem;
  color: var(--azure-dim);
  text-transform: uppercase;
  letter-spacing: 2px;
  margin-bottom: 10px;
  font-weight: 500;
}
.ai-critical {
  background: linear-gradient(135deg, #fff8f7 0%, var(--ruby-pale) 100%);
  border-left-color: var(--ruby);
  border-color: #f5c6c0;
}
.ai-critical .ai-label { color: var(--ruby); }
.ai-success {
  background: linear-gradient(135deg, #f5fbf8 0%, var(--emer-pale) 100%);
  border-left-color: var(--emerald);
  border-color: #a8dcc8;
}
.ai-success .ai-label { color: var(--emerald); }

/* ── Insight pill ── */
.insight-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 14px;
  border-radius: 20px;
  font-size: 0.78rem;
  font-weight: 500;
  margin: 4px;
}
.pill-blue   { background: var(--azure-pale); color: var(--azure-dim); }
.pill-green  { background: var(--emer-pale);  color: var(--emerald); }
.pill-red    { background: var(--ruby-pale);  color: var(--ruby); }
.pill-gold   { background: var(--gold-pale);  color: var(--gold); }
.pill-violet { background: var(--viol-pale);  color: var(--violet); }

/* ── Upload zone ── */
.upload-hero {
  background: linear-gradient(135deg, #0d1117 0%, #1a2235 100%);
  border-radius: 16px;
  padding: 60px 40px;
  text-align: center;
  margin: 20px 0;
}
.upload-title {
  font-family: 'Playfair Display', serif;
  font-size: 2.2rem;
  font-weight: 900;
  color: white;
  line-height: 1.2;
  margin-bottom: 12px;
}
.upload-title span { color: #4d94ff; }
.upload-sub {
  font-size: 0.92rem;
  color: #6b7a8d;
  margin-bottom: 32px;
  line-height: 1.6;
}

/* ── Progress steps ── */
.step-row {
  display: flex;
  gap: 0;
  margin: 20px 0;
  background: var(--white);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  overflow: hidden;
}
.step {
  flex: 1;
  padding: 14px 16px;
  text-align: center;
  font-size: 0.75rem;
  font-weight: 500;
  color: var(--ink-faint);
  border-right: 1px solid var(--line);
  background: var(--white);
  position: relative;
}
.step:last-child { border-right: none; }
.step.done {
  background: var(--azure-pale);
  color: var(--azure-dim);
}
.step.active {
  background: var(--azure);
  color: white;
  font-weight: 600;
}
.step-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  display: block;
  margin-bottom: 3px;
  opacity: 0.7;
}

/* ── Streamlit overrides ── */
.stButton > button {
  background: var(--azure) !important;
  color: white !important;
  border: none !important;
  border-radius: 8px !important;
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  padding: 10px 22px !important;
  transition: all 0.2s !important;
}
.stButton > button:hover {
  background: var(--azure-dim) !important;
  box-shadow: 0 4px 12px rgba(0,102,255,0.3) !important;
  transform: translateY(-1px) !important;
}
.stButton > button[kind="secondary"] {
  background: var(--white) !important;
  color: var(--azure) !important;
  border: 1px solid var(--azure) !important;
}

.stSelectbox > div > div,
.stMultiSelect > div > div {
  background: var(--white) !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  color: var(--ink) !important;
  font-family: 'DM Sans', sans-serif !important;
}

.stTextInput > div > div > input {
  background: var(--white) !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  color: var(--ink) !important;
  font-family: 'DM Sans', sans-serif !important;
}
.stTextArea textarea {
  background: var(--white) !important;
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stTabs"] [data-baseweb="tab-list"] {
  background: transparent !important;
  border-bottom: 2px solid var(--line) !important;
  gap: 0 !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
  font-family: 'DM Sans', sans-serif !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
  color: var(--ink-light) !important;
  padding: 12px 22px !important;
  border-bottom: 2px solid transparent !important;
  margin-bottom: -2px !important;
  background: transparent !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
  color: var(--azure) !important;
  border-bottom-color: var(--azure) !important;
}

[data-testid="stDataFrame"] {
  background: var(--white) !important;
  border: 1px solid var(--line) !important;
  border-radius: var(--radius) !important;
}

[data-testid="stAlert"] {
  border-radius: var(--radius) !important;
  font-family: 'DM Sans', sans-serif !important;
}

.stDownloadButton > button {
  background: var(--white) !important;
  color: var(--emerald) !important;
  border: 1px solid var(--emerald) !important;
  border-radius: 8px !important;
  font-family: 'DM Sans', sans-serif !important;
  font-weight: 500 !important;
  font-size: 0.82rem !important;
}

[data-testid="stProgress"] > div > div {
  background: var(--azure) !important;
}

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--line-soft); }
::-webkit-scrollbar-thumb { background: var(--ink-faint); border-radius: 3px; }

.stSlider [role="slider"] { background: var(--azure) !important; }

/* ── Separator ── */
.section-sep {
  border: none;
  border-top: 1px solid var(--line);
  margin: 28px 0;
}

/* ── Report ── */
.report-header {
  background: linear-gradient(135deg, var(--ink) 0%, var(--ink-soft) 100%);
  border-radius: var(--radius);
  padding: 32px;
  color: white;
  margin-bottom: 24px;
}
.report-title {
  font-family: 'Playfair Display', serif;
  font-size: 1.8rem;
  font-weight: 900;
  color: white;
  margin-bottom: 8px;
}
.report-meta {
  font-size: 0.78rem;
  color: #6b7a8d;
  letter-spacing: 0.5px;
}

/* ── Chat ── */
.chat-box {
  background: var(--white);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: 16px;
  max-height: 420px;
  overflow-y: auto;
  margin-bottom: 12px;
  box-shadow: var(--shadow-sm);
}
.chat-user {
  background: var(--azure-pale);
  border-radius: 10px 10px 2px 10px;
  padding: 10px 14px;
  margin: 8px 0;
  font-size: 0.85rem;
  color: var(--ink-soft);
  max-width: 85%;
  margin-left: auto;
}
.chat-ai {
  background: var(--line-soft);
  border-radius: 2px 10px 10px 10px;
  padding: 10px 14px;
  margin: 8px 0;
  font-size: 0.85rem;
  color: var(--ink-soft);
  max-width: 92%;
  line-height: 1.65;
}
.chat-label {
  font-size: 0.6rem;
  text-transform: uppercase;
  letter-spacing: 2px;
  font-weight: 600;
  margin-bottom: 5px;
  font-family: 'JetBrains Mono', monospace;
}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# PLOTLY THEME
# ═══════════════════════════════════════════════════════════
COLORS = ["#0066ff","#00875a","#de3618","#b85c00","#6200ea","#0891b2","#be185d","#15803d"]
PLOTLY = dict(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#3a4455", size=11),
    xaxis=dict(gridcolor="#f0f2f5", linecolor="#e4e8ed", zeroline=False),
    yaxis=dict(gridcolor="#f0f2f5", linecolor="#e4e8ed", zeroline=False),
    colorway=COLORS,
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
)

def PT(fig, h=360):
    fig.update_layout(**PLOTLY, height=h)
    return fig

# ═══════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════
for k, v in {
    "df": None, "df_name": None, "target": None, "problem": None,
    "features": None, "y": None, "results": None, "best": None,
    "cluster_results": None, "cluster_coords": None, "cluster_var": None,
    "chat_history": [], "collective_report": "", "individual_reports": {},
    "analysis_done": False, "step": 0,
}.items():
    if k not in st.session_state: st.session_state[k] = v

client = Anthropic()

# ═══════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="axiom-brand">
      <div class="axiom-logo">AX<span>I</span>OM</div>
      <div class="axiom-tagline">Intelligence automatique · Zéro friction</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-label">Navigation</div>', unsafe_allow_html=True)
    pages = ["◆ Accueil", "📊 Dashboard", "🧠 Modèles ML", "🔍 Analyse",
             "🎯 Prédire", "📦 Scoring Batch", "📅 Temporel",
             "🔎 Monitoring", "💬 IA Explicatif", "📄 Rapport"]
    page = st.radio("", pages, label_visibility="collapsed")

    if st.session_state.df is not None:
        df = st.session_state.df
        st.markdown(f"""
        <div style="padding: 16px 20px; border-top: 1px solid #1e2530; margin-top: 12px;">
          <div style="font-family:'JetBrains Mono';font-size:0.58rem;color:#3a4455;letter-spacing:2px;text-transform:uppercase;margin-bottom:10px;">Dataset actif</div>
          <div style="font-size:0.8rem;color:#8892a0;margin-bottom:6px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{st.session_state.df_name or '—'}</div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-family:'JetBrains Mono';font-size:0.68rem;">
            <div style="color:#3a4455;">LIGNES<br><span style="color:#4d94ff;">{df.shape[0]:,}</span></div>
            <div style="color:#3a4455;">COLS<br><span style="color:#4d94ff;">{df.shape[1]}</span></div>
            <div style="color:#3a4455;">CIBLE<br><span style="color:#00875a;overflow:hidden;text-overflow:ellipsis;">{(st.session_state.target or '—')[:14]}</span></div>
            <div style="color:#3a4455;">TYPE<br><span style="color:#b85c00;">{("Classif." if st.session_state.problem=="binary_classification" else "Multiclass" if st.session_state.problem=="multiclass_classification" else "Régress." if st.session_state.problem=="regression" else "Cluster")}</span></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.analysis_done:
        st.markdown("""
        <div style="padding: 10px 20px; margin-top: 4px;">
          <span style="display:inline-flex;align-items:center;gap:6px;background:rgba(0,135,90,0.15);color:#00875a;padding:5px 12px;border-radius:20px;font-size:0.72rem;font-weight:600;">
            ✓ Analyse complète
          </span>
        </div>
        """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════
def ai_explain(prompt, max_tokens=900, cache_key=None):
    """Call Claude for human-language explanations"""
    if cache_key and cache_key in st.session_state.individual_reports:
        return st.session_state.individual_reports[cache_key]
    try:
        resp = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}]
        )
        result = resp.content[0].text
        if cache_key:
            st.session_state.individual_reports[cache_key] = result
        return result
    except Exception as e:
        return f"Explication temporairement indisponible : {e}"

def fmt_metric(v, decimals=3):
    if isinstance(v, float): return f"{v:.{decimals}f}"
    return str(v)

def pct(v): return f"{v*100:.1f}%"

def run_full_analysis():
    """Master pipeline: detect → prepare → train → explain"""
    df = st.session_state.df
    target = st.session_state.target
    problem = st.session_state.problem

    progress = st.progress(0)
    status   = st.empty()

    status.markdown("**Étape 1/4 — Préparation des données...**")
    X, y, cat_cols, le_map, le_target = auto_prepare_features(df, target)
    st.session_state.features = X
    st.session_state.y = y
    progress.progress(25)

    status.markdown("**Étape 2/4 — Entraînement des modèles...**")
    if problem in ("binary_classification", "multiclass_classification"):
        results, best, X_te, y_te, scaler = train_classification(X, y, problem)
    elif problem == "regression":
        results, best, X_te, y_te, scaler = train_regression(X, y)
    else:
        results, best = {}, None

    st.session_state.results = results
    st.session_state.best = best
    progress.progress(60)

    status.markdown("**Étape 3/4 — Clustering & segmentation...**")
    try:
        cl_results, cl_best, cl_coords, cl_var, cl_k, _ = run_clustering(X)
        st.session_state.cluster_results = cl_results
        st.session_state.cluster_best    = cl_best
        st.session_state.cluster_coords  = cl_coords
        st.session_state.cluster_var     = cl_var
        st.session_state.cluster_k       = cl_k
    except Exception as e:
        st.session_state.cluster_results = None

    progress.progress(80)

    status.markdown("**Étape 4/4 — Génération du rapport IA...**")
    _generate_collective_report()
    progress.progress(100)
    status.empty()
    progress.empty()
    st.session_state.analysis_done = True


def _generate_collective_report():
    df = st.session_state.df
    results = st.session_state.results
    best = st.session_state.best
    problem = st.session_state.problem
    target = st.session_state.target

    # Build context
    best_res = results.get(best, {}) if results else {}
    n_rows, n_cols = df.shape
    miss_pct = df.isnull().sum().sum() / df.size * 100
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    if problem in ("binary_classification","multiclass_classification"):
        perf_line = f"Meilleur modèle: {best} — Accuracy: {best_res.get('accuracy',0):.1%}, F1: {best_res.get('f1',0):.3f}, CV: {best_res.get('cv_mean',0):.3f} ± {best_res.get('cv_std',0):.3f}"
    elif problem == "regression":
        perf_line = f"Meilleur modèle: {best} — R²: {best_res.get('r2',0):.3f}, RMSE: {best_res.get('rmse',0):.2f}, MAPE: {best_res.get('mape',0):.1f}%"
    else:
        perf_line = "Analyse descriptive + clustering"

    prompt = f"""
Tu es un expert en data science et analytics business. Génère un rapport collectif en français, clair et professionnel, dans un langage humain compréhensible (sans jargon excessif), pour un public non-technique.

DONNÉES ANALYSÉES :
- Dataset : {n_rows} lignes × {n_cols} colonnes
- Variable cible : '{target}'
- Type de problème : {problem}
- Qualité des données : {miss_pct:.1f}% de valeurs manquantes
- Colonnes numériques : {', '.join(num_cols[:8])}
- Colonnes catégorielles : {', '.join(cat_cols[:5])}

PERFORMANCE ML :
{perf_line}
Tous les modèles testés : {', '.join(results.keys()) if results else '—'}

STRUCTURE DU RAPPORT (utilise ces sections) :
1. **Vue d'ensemble** — Que représentent ces données ? Quel problème cherche-t-on à résoudre ?
2. **Qualité des données** — Les données sont-elles exploitables ? Que faut-il surveiller ?
3. **Ce que les algorithmes ont découvert** — Explique simplement ce que le meilleur modèle a appris, sans termes techniques
4. **Variables les plus importantes** — Quels facteurs influencent le plus le résultat ?
5. **Fiabilité des prédictions** — Peut-on faire confiance à ce modèle ? Dans quels cas peut-il se tromper ?
6. **Recommandations concrètes** — 3 à 5 actions business à prendre immédiatement

Sois précis, chaleureux, et utile. Maximum 400 mots. Pas de markdown excessif.
"""
    st.session_state.collective_report = ai_explain(prompt, max_tokens=1000, cache_key="collective")


# ═══════════════════════════════════════════════════════════
# PAGE: ACCUEIL
# ═══════════════════════════════════════════════════════════
if page == "◆ Accueil":

    # Hero
    st.markdown("""
    <div class="upload-hero">
      <div class="upload-title">Vos données.<br><span>Notre intelligence.</span></div>
      <div class="upload-sub">
        Uploadez n'importe quel dataset — AXIOM détecte automatiquement<br>
        le type de problème, entraîne les meilleurs modèles et vous explique tout.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Steps
    step = st.session_state.step
    st.markdown(f"""
    <div class="step-row">
      <div class="step {'done' if step>0 else 'active' if step==0 else ''}">
        <span class="step-num">01</span>Upload
      </div>
      <div class="step {'done' if step>1 else 'active' if step==1 else ''}">
        <span class="step-num">02</span>Détection auto
      </div>
      <div class="step {'done' if step>2 else 'active' if step==2 else ''}">
        <span class="step-num">03</span>Entraînement
      </div>
      <div class="step {'active' if step==3 else 'done' if step>3 else ''}">
        <span class="step-num">04</span>Résultats
      </div>
    </div>
    """, unsafe_allow_html=True)

    col_up, col_demo = st.columns([3, 2])

    with col_up:
        st.markdown("### 📁 Charger vos données")
        uploaded = st.file_uploader(
            "CSV, Excel ou JSON",
            type=["csv","xlsx","xls","json"],
            label_visibility="collapsed"
        )
        if uploaded:
            ext = uploaded.name.rsplit(".", 1)[-1].lower()
            try:
                if ext == "csv":   df_new = pd.read_csv(io.BytesIO(uploaded.read()))
                elif ext in ("xlsx","xls"): df_new = pd.read_excel(io.BytesIO(uploaded.read()))
                elif ext == "json": df_new = pd.read_json(io.BytesIO(uploaded.read()))

                st.session_state.df      = df_new
                st.session_state.df_name = uploaded.name
                st.session_state.step    = 1
                st.session_state.analysis_done = False
                st.session_state.results = None
                st.session_state.chat_history = []
                st.session_state.individual_reports = {}
                st.session_state.collective_report = ""

                # Auto detect
                target, problem = auto_detect_target(df_new)
                st.session_state.target  = target
                st.session_state.problem = problem
                st.success(f"✓ {uploaded.name} — {df_new.shape[0]:,} lignes · {df_new.shape[1]} colonnes")
            except Exception as e:
                st.error(f"Erreur de lecture : {e}")

    with col_demo:
        st.markdown("### 🗂 Datasets de démonstration")
        for name, meta in DEMO_DATASETS.items():
            with st.expander(name):
                st.caption(meta["desc"])
                if st.button(f"Charger ce dataset", key=f"demo_{name}"):
                    df_demo = meta["fn"]()
                    st.session_state.df      = df_demo
                    st.session_state.df_name = f"Demo — {name}"
                    st.session_state.target  = meta["target_hint"]
                    st.session_state.problem = detect_problem(df_demo, meta["target_hint"])
                    st.session_state.step    = 1
                    st.session_state.analysis_done = False
                    st.session_state.results = None
                    st.session_state.chat_history = []
                    st.session_state.individual_reports = {}
                    st.session_state.collective_report = ""
                    st.success(f"✓ {name} chargé")
                    st.rerun()

    # Configuration if data loaded
    if st.session_state.df is not None and not st.session_state.analysis_done:
        st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
        df = st.session_state.df

        cfg_col, prev_col = st.columns([1, 2])
        with cfg_col:
            st.markdown("### ⚙ Configuration automatique")
            st.markdown(f"""
            <div class="ai-explain ai-success">
              <div class="ai-label">✓ Détection automatique</div>
              AXIOM a analysé vos données et détecté automatiquement la configuration optimale.
              Vous pouvez modifier si nécessaire.
            </div>
            """, unsafe_allow_html=True)

            all_cols = df.columns.tolist()
            target = st.selectbox(
                "Variable cible (à prédire)",
                all_cols,
                index=all_cols.index(st.session_state.target) if st.session_state.target in all_cols else 0
            )
            problem_map = {
                "binary_classification": "Classification binaire (Oui/Non)",
                "multiclass_classification": "Classification multiple",
                "regression": "Régression (valeur numérique)",
            }
            problem = st.selectbox(
                "Type de problème",
                list(problem_map.keys()),
                format_func=lambda x: problem_map[x],
                index=list(problem_map.keys()).index(st.session_state.problem) if st.session_state.problem in problem_map else 0
            )
            st.session_state.target  = target
            st.session_state.problem = problem

            if st.button("🚀 Lancer l'analyse complète", type="primary"):
                st.session_state.step = 2
                with st.spinner(""):
                    run_full_analysis()
                st.session_state.step = 3
                st.rerun()

        with prev_col:
            st.markdown("### 👁 Aperçu des données")
            st.dataframe(df.head(8), use_container_width=True, hide_index=True)

            prob_labels = {"binary_classification": "pill-blue", "multiclass_classification": "pill-violet",
                           "regression": "pill-gold", "clustering": "pill-green"}
            ptype = st.session_state.problem or "—"
            plbl  = prob_labels.get(ptype, "pill-blue")
            n_num = len(df.select_dtypes(include=np.number).columns)
            n_cat = len(df.select_dtypes(include="object").columns)
            miss  = df.isnull().sum().sum()

            st.markdown(f"""
            <div style="margin-top:12px;display:flex;flex-wrap:wrap;gap:6px;">
              <span class="insight-pill {plbl}">{problem_map.get(ptype, ptype)}</span>
              <span class="insight-pill pill-blue">{df.shape[0]:,} lignes</span>
              <span class="insight-pill pill-green">{n_num} colonnes numériques</span>
              <span class="insight-pill pill-gold">{n_cat} colonnes catégorielles</span>
              <span class="insight-pill {'pill-red' if miss>0 else 'pill-green'}">{miss} valeurs manquantes</span>
            </div>
            """, unsafe_allow_html=True)

    elif st.session_state.analysis_done:
        st.markdown("""
        <div class="ai-explain ai-success" style="margin-top:20px;">
          <div class="ai-label">✓ Analyse terminée</div>
          Votre analyse est complète. Naviguez dans les onglets ci-dessus pour explorer les résultats,
          visualisations, modèles et rapports explicatifs.
        </div>
        """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# GUARD: need analysis
# ═══════════════════════════════════════════════════════════
if page != "◆ Accueil" and not st.session_state.analysis_done:
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:55vh;text-align:center;gap:16px;">
      <div style="font-family:'Playfair Display',serif;font-size:3rem;font-weight:900;color:#e4e8ed;">◆</div>
      <div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:#3a4455;">Aucune analyse disponible</div>
      <div style="font-size:0.88rem;color:#6b7a8d;">Chargez un dataset depuis l'onglet Accueil pour commencer.</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

if page != "◆ Accueil":
    df      = st.session_state.df
    target  = st.session_state.target
    problem = st.session_state.problem
    results = st.session_state.results or {}
    best    = st.session_state.best
    X       = st.session_state.features
    y       = st.session_state.y

# ═══════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════
elif page == "📊 Dashboard":
    st.markdown(f'<div style="font-family:\'Playfair Display\',serif;font-size:2rem;font-weight:900;color:#0d1117;margin-bottom:4px;">{st.session_state.df_name}</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:0.82rem;color:#6b7a8d;margin-bottom:24px;">Tableau de bord automatique · {df.shape[0]:,} enregistrements · Variable cible : <strong>{target}</strong></div>', unsafe_allow_html=True)

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    miss_pct = df.isnull().sum().sum() / df.size * 100

    # ── KPI Row ──
    best_res  = results.get(best, {}) if results else {}
    problem_map_short = {"binary_classification":"Classif.", "multiclass_classification":"Multiclass","regression":"Régression"}
    score_val = best_res.get("accuracy", best_res.get("r2", 0))
    score_lbl = "Accuracy" if problem in ("binary_classification","multiclass_classification") else "R²"

    c1,c2,c3,c4,c5 = st.columns(5)
    kpis = [
        (c1, f"{df.shape[0]:,}", "Enregistrements", "", "#0066ff"),
        (c2, str(df.shape[1]), "Variables", f"{len(num_cols)} num · {len(cat_cols)} cat", "#00875a"),
        (c3, f"{miss_pct:.1f}%", "Données manquantes", "de la table", "#de3618" if miss_pct>5 else "#00875a"),
        (c4, f"{score_val:.1%}" if problem in ("binary_classification","multiclass_classification") else f"{score_val:.3f}", score_lbl + " meilleur modèle", best or "—", "#0066ff"),
        (c5, best or "—", "Meilleur algorithme", f"CV: {best_res.get('cv_mean',0):.3f}", "#6200ea"),
    ]
    for col, val, lbl, sub, clr in kpis:
        with col:
            st.markdown(f'<div class="kpi-card" style="--kpi-color:{clr}"><div class="kpi-value">{val}</div><div class="kpi-label">{lbl}</div><div class="kpi-delta">{sub}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 1: Distribution cible + Corrélations ──
    col_l, col_r = st.columns([1, 2])

    with col_l:
        st.markdown('<div class="chart-title">Distribution de la variable cible</div>', unsafe_allow_html=True)
        y_orig = df[target]
        if y_orig.nunique() <= 20:
            vc = y_orig.value_counts().reset_index()
            vc.columns = [target, "count"]
            vc["pct"] = vc["count"] / vc["count"].sum() * 100
            fig = go.Figure(go.Bar(
                x=vc[target].astype(str), y=vc["count"],
                marker_color=COLORS[:len(vc)],
                text=[f"{p:.1f}%" for p in vc["pct"]],
                textposition="outside",
            ))
            PT(fig, 300)
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Effectif")
        else:
            fig = go.Figure(go.Histogram(x=y_orig, nbinsx=40, marker_color="#0066ff", opacity=0.8))
            PT(fig, 300)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        if len(num_cols) >= 3:
            st.markdown('<div class="chart-title">Matrice de corrélations</div>', unsafe_allow_html=True)
            corr = df[num_cols[:10]].corr()
            fig_c = px.imshow(corr, color_continuous_scale=["#de3618","#faf8f5","#0066ff"],
                               color_continuous_midpoint=0, text_auto=".2f", aspect="auto")
            PT(fig_c, 300)
            fig_c.update_traces(textfont_size=9)
            st.plotly_chart(fig_c, use_container_width=True)

    # ── Row 2: Distributions numériques ──
    if num_cols:
        st.markdown('<div class="section-title">Distributions des variables numériques</div>', unsafe_allow_html=True)
        show_cols = num_cols[:6]
        ncols_show = min(3, len(show_cols))
        cols_row = st.columns(ncols_show)
        for i, col_name in enumerate(show_cols):
            with cols_row[i % ncols_show]:
                st.markdown(f'<div class="chart-title">{col_name}</div>', unsafe_allow_html=True)
                if df[col_name].nunique() > 20:
                    if target and target in df.columns and df[target].nunique() <= 10:
                        fig_d = px.histogram(df, x=col_name, color=target,
                                              nbins=30, opacity=0.75,
                                              color_discrete_sequence=COLORS,
                                              barmode="overlay")
                    else:
                        fig_d = go.Figure(go.Histogram(x=df[col_name], nbinsx=30,
                                                        marker_color="#0066ff", opacity=0.75))
                    PT(fig_d, 200)
                    fig_d.update_layout(showlegend=False, margin=dict(l=0,r=0,t=8,b=0))
                    st.plotly_chart(fig_d, use_container_width=True)
                else:
                    vc2 = df[col_name].value_counts().head(10)
                    fig_d = go.Figure(go.Bar(x=vc2.index.astype(str), y=vc2.values, marker_color="#0066ff", opacity=0.8))
                    PT(fig_d, 200)
                    fig_d.update_layout(margin=dict(l=0,r=0,t=8,b=0))
                    st.plotly_chart(fig_d, use_container_width=True)

    # ── Row 3: Catégorielles ──
    if cat_cols:
        st.markdown('<div class="section-title">Variables catégorielles</div>', unsafe_allow_html=True)
        show_cat = [c for c in cat_cols if c != target][:4]
        cat_row_cols = st.columns(min(4, len(show_cat)))
        for i, col_name in enumerate(show_cat):
            with cat_row_cols[i % len(cat_row_cols)]:
                st.markdown(f'<div class="chart-title">{col_name}</div>', unsafe_allow_html=True)
                vc3 = df[col_name].value_counts().head(8)
                fig_cat = go.Figure(go.Bar(
                    x=vc3.values, y=vc3.index.astype(str),
                    orientation="h",
                    marker_color=COLORS[:len(vc3)],
                    opacity=0.85,
                ))
                PT(fig_cat, 220)
                fig_cat.update_layout(margin=dict(l=0,r=0,t=8,b=0), yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_cat, use_container_width=True)

    # ── Row 4: Cible vs top variables ──
    if num_cols and target in df.columns and df[target].nunique() <= 15:
        st.markdown('<div class="section-title">Relation : Variable cible × Variables clés</div>', unsafe_allow_html=True)
        top_vars = [c for c in num_cols if c != target][:3]
        box_cols = st.columns(len(top_vars)) if top_vars else []
        for i, var in enumerate(top_vars):
            with box_cols[i]:
                fig_bx = px.box(df, x=target.astype(str) if hasattr(target, "astype") else target,
                                 y=var, color=df[target].astype(str),
                                 color_discrete_sequence=COLORS,
                                 title=f"{var} par {target}")
                PT(fig_bx, 260)
                fig_bx.update_layout(showlegend=False)
                st.plotly_chart(fig_bx, use_container_width=True)

    # ── Summary pills ──
    st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
    n_num = len(num_cols)
    n_cat_v = len(cat_cols)
    miss_cols = df.isnull().sum()
    n_miss = (miss_cols > 0).sum()
    dup = df.duplicated().sum()
    st.markdown(f"""
    <div style="display:flex;flex-wrap:wrap;gap:8px;margin:8px 0;">
      <span class="insight-pill pill-blue">◆ {problem_map_short.get(problem,'—')}</span>
      <span class="insight-pill pill-green">✓ {n_num} variables numériques</span>
      <span class="insight-pill pill-gold">◎ {n_cat_v} variables catégorielles</span>
      <span class="insight-pill {'pill-red' if n_miss>0 else 'pill-green'}">{'⚠' if n_miss>0 else '✓'} {n_miss} colonnes avec nulls</span>
      <span class="insight-pill {'pill-red' if dup>0 else 'pill-green'}">{'⚠' if dup>0 else '✓'} {dup} doublons</span>
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# PAGE: MODÈLES ML
# ═══════════════════════════════════════════════════════════
elif page == "🧠 Modèles ML":
    st.markdown('<div style="font-family:\'Playfair Display\',serif;font-size:2rem;font-weight:900;color:#0d1117;margin-bottom:4px;">Modèles Machine Learning</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:0.82rem;color:#6b7a8d;margin-bottom:24px;">{len(results)} algorithmes entraînés et évalués automatiquement · Meilleur : <strong>{best}</strong></div>', unsafe_allow_html=True)

    if not results:
        st.info("Aucun modèle disponible. Relancez l'analyse.")
        st.stop()

    # ── Model comparison cards ──
    st.markdown('<div class="section-title">Comparaison des algorithmes</div>', unsafe_allow_html=True)

    is_cls = problem in ("binary_classification","multiclass_classification")
    is_reg = problem == "regression"

    # Sorted results
    sort_key = "cv_mean"
    sorted_results = sorted(results.items(), key=lambda x: x[1].get(sort_key, 0), reverse=True)

    for rank, (name, res) in enumerate(sorted_results):
        is_best = name == best
        card_cls = "model-card best" if is_best else "model-card"
        badge    = '<span class="model-badge badge-best">★ MEILLEUR</span>' if is_best else \
                   '<span class="model-badge badge-good">Bon</span>' if rank == 1 else \
                   '<span class="model-badge badge-avg">Moyen</span>'

        if is_cls:
            metrics_html = f"""
            <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:12px;">
              <div style="text-align:center;"><div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:{'#0066ff' if is_best else '#3a4455'};">{res.get('accuracy',0):.1%}</div><div style="font-size:0.65rem;color:#6b7a8d;text-transform:uppercase;letter-spacing:1px;">Accuracy</div></div>
              <div style="text-align:center;"><div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:{'#0066ff' if is_best else '#3a4455'};">{res.get('f1',0):.3f}</div><div style="font-size:0.65rem;color:#6b7a8d;text-transform:uppercase;letter-spacing:1px;">F1-Score</div></div>
              <div style="text-align:center;"><div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:{'#0066ff' if is_best else '#3a4455'};">{res.get('auc',0):.3f if res.get('auc') else '—'}</div><div style="font-size:0.65rem;color:#6b7a8d;text-transform:uppercase;letter-spacing:1px;">ROC AUC</div></div>
              <div style="text-align:center;"><div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:{'#0066ff' if is_best else '#3a4455'};">{res.get('cv_mean',0):.3f}</div><div style="font-size:0.65rem;color:#6b7a8d;text-transform:uppercase;letter-spacing:1px;">CV Score</div></div>
            </div>"""
        else:
            metrics_html = f"""
            <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:12px;">
              <div style="text-align:center;"><div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:{'#0066ff' if is_best else '#3a4455'};">{res.get('r2',0):.3f}</div><div style="font-size:0.65rem;color:#6b7a8d;text-transform:uppercase;letter-spacing:1px;">R²</div></div>
              <div style="text-align:center;"><div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:{'#0066ff' if is_best else '#3a4455'};">{res.get('rmse',0):.2f}</div><div style="font-size:0.65rem;color:#6b7a8d;text-transform:uppercase;letter-spacing:1px;">RMSE</div></div>
              <div style="text-align:center;"><div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:{'#0066ff' if is_best else '#3a4455'};">{res.get('mape',0):.1f}%</div><div style="font-size:0.65rem;color:#6b7a8d;text-transform:uppercase;letter-spacing:1px;">MAPE</div></div>
              <div style="text-align:center;"><div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:{'#0066ff' if is_best else '#3a4455'};">{res.get('cv_mean',0):.3f}</div><div style="font-size:0.65rem;color:#6b7a8d;text-transform:uppercase;letter-spacing:1px;">CV R²</div></div>
            </div>"""

        st.markdown(f"""
        <div class="{card_cls}">
          <div style="display:flex;align-items:center;justify-content:space-between;">
            <div class="model-name">{name}{badge}</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#a8b3c0;">Temps: {res.get('time',0)}s</div>
          </div>
          {metrics_html}
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Analyse du meilleur modèle : ' + (best or '') + '</div>', unsafe_allow_html=True)

    best_res = results[best]
    left_col, right_col = st.columns(2)

    with left_col:
        # Feature importance
        if best_res.get("importances") is not None:
            imp = pd.DataFrame({
                "Variable": X.columns,
                "Importance": best_res["importances"]
            }).sort_values("Importance", ascending=True).tail(15)

            fig_imp = go.Figure(go.Bar(
                x=imp["Importance"], y=imp["Variable"],
                orientation="h",
                marker=dict(
                    color=imp["Importance"],
                    colorscale=[[0,"#e4e8ed"],[0.5,"#4d94ff"],[1,"#0052cc"]],
                ),
                text=[f"{v:.3f}" for v in imp["Importance"]],
                textposition="outside",
            ))
            PT(fig_imp, 400)
            fig_imp.update_layout(
                title="Importance des variables",
                xaxis_title="Score d'importance",
                yaxis_title="",
                showlegend=False,
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    with right_col:
        if is_cls:
            # Confusion matrix
            cm = np.array(best_res["cm"])
            labels = [str(i) for i in range(cm.shape[0])]
            fig_cm = px.imshow(cm, x=labels, y=labels,
                                color_continuous_scale=["#faf8f5","#0066ff"],
                                text_auto=True, title="Matrice de confusion",
                                labels=dict(x="Prédit", y="Réel"))
            PT(fig_cm, 400)
            st.plotly_chart(fig_cm, use_container_width=True)

            # ROC if binary
            if problem == "binary_classification" and best_res.get("proba") is not None:
                from sklearn.metrics import roc_curve, auc as sk_auc
                try:
                    fpr, tpr, _ = roc_curve(best_res["y_test"], best_res["proba"])
                    roc_auc = sk_auc(fpr, tpr)
                    fig_roc = go.Figure()
                    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, fill="tozeroy",
                                                  fillcolor="rgba(0,102,255,0.08)",
                                                  line=dict(color="#0066ff", width=2.5),
                                                  name=f"AUC = {roc_auc:.3f}"))
                    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], line=dict(color="#a8b3c0", dash="dot"), name="Aléatoire"))
                    PT(fig_roc, 300)
                    fig_roc.update_layout(title="Courbe ROC", xaxis_title="Faux positifs", yaxis_title="Vrais positifs")
                    st.plotly_chart(fig_roc, use_container_width=True)
                except: pass
        else:
            # Réel vs Prédit
            y_te, y_pr = best_res["y_test"], best_res["y_pred"]
            fig_rv = go.Figure()
            fig_rv.add_trace(go.Scatter(x=y_te, y=y_pr, mode="markers",
                                         marker=dict(color="#0066ff", size=5, opacity=0.5), name="Observations"))
            mn, mx = min(y_te.min(), y_pr.min()), max(y_te.max(), y_pr.max())
            fig_rv.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], line=dict(color="#de3618", dash="dot", width=1.5), name="Parfait"))
            PT(fig_rv, 380)
            fig_rv.update_layout(title=f"Réel vs Prédit (R²={best_res.get('r2',0):.3f})",
                                   xaxis_title="Valeur réelle", yaxis_title="Valeur prédite")
            st.plotly_chart(fig_rv, use_container_width=True)

            # Résidus
            residuals = y_te - y_pr
            fig_res = go.Figure(go.Histogram(x=residuals, nbinsx=40,
                                              marker_color="#0066ff", opacity=0.75))
            PT(fig_res, 240)
            fig_res.update_layout(title="Distribution des résidus", xaxis_title="Erreur")
            st.plotly_chart(fig_res, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# PAGE: ANALYSE
# ═══════════════════════════════════════════════════════════
elif page == "🔍 Analyse":
    st.markdown('<div style="font-family:\'Playfair Display\',serif;font-size:2rem;font-weight:900;color:#0d1117;margin-bottom:4px;">Analyse approfondie</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:0.82rem;color:#6b7a8d;margin-bottom:24px;">Segmentation, relations et patterns cachés dans vos données</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(["Clustering & Segments", "Analyse bivariée", "Profil statistique", "Qualité données"])

    with tab1:
        if st.session_state.cluster_results:
            cl_res = st.session_state.cluster_results
            cl_best = st.session_state.cluster_best
            coords  = st.session_state.cluster_coords
            var_exp = st.session_state.cluster_var
            k       = st.session_state.cluster_k

            # Cluster metrics
            cr = cl_res[cl_best]
            c1, c2, c3, c4 = st.columns(4)
            for col_m, val, lbl, clr in [
                (c1, str(cr["n_clusters"]), "Segments détectés", "#0066ff"),
                (c2, f"{cr['silhouette']:.3f}", "Score silhouette", "#00875a" if cr["silhouette"]>0.4 else "#b85c00"),
                (c3, f"{cr['davies_bouldin']:.3f}", "Davies-Bouldin (↓)", "#00875a" if cr["davies_bouldin"]<1 else "#b85c00"),
                (c4, f"{sum(var_exp)*100:.1f}%", "Variance expliquée PCA", "#6200ea"),
            ]:
                with col_m:
                    st.markdown(f'<div class="kpi-card" style="--kpi-color:{clr}"><div class="kpi-value" style="font-size:1.5rem;">{val}</div><div class="kpi-label">{lbl}</div></div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Scatter 2D
            labels_best = cr["labels"].astype(str)
            cl_left, cl_right = st.columns(2)

            with cl_left:
                fig_cl = px.scatter(
                    x=coords[:,0], y=coords[:,1],
                    color=labels_best,
                    color_discrete_sequence=COLORS,
                    title=f"Segmentation {cl_best} — projection PCA 2D",
                    labels={"x":f"Composante 1 ({var_exp[0]*100:.1f}%)",
                            "y":f"Composante 2 ({var_exp[1]*100:.1f}%)"},
                    opacity=0.7,
                )
                PT(fig_cl, 380)
                fig_cl.update_traces(marker=dict(size=5))
                st.plotly_chart(fig_cl, use_container_width=True)

            with cl_right:
                # 3D if available
                if coords.shape[1] >= 3:
                    fig_3d = px.scatter_3d(
                        x=coords[:,0], y=coords[:,1], z=coords[:,2],
                        color=labels_best,
                        color_discrete_sequence=COLORS,
                        title="Segmentation 3D",
                        opacity=0.7,
                    )
                    fig_3d.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_3d, use_container_width=True)
                else:
                    # Silhouette comparison
                    sil_data = pd.DataFrame([
                        {"Algorithme": name, "Silhouette": res["silhouette"], "Clusters": res["n_clusters"]}
                        for name, res in cl_res.items()
                    ])
                    fig_sil = px.bar(sil_data, x="Algorithme", y="Silhouette",
                                     color="Silhouette", color_continuous_scale=["#e4e8ed","#0066ff"],
                                     title="Comparaison des algorithmes de clustering")
                    PT(fig_sil, 380)
                    st.plotly_chart(fig_sil, use_container_width=True)

            # Cluster profile
            num_X = X.copy()
            num_X["Segment"] = labels_best
            cluster_profile = num_X.groupby("Segment").mean().round(3)
            st.markdown('<div class="section-title" style="font-size:1.1rem;">Profil moyen par segment</div>', unsafe_allow_html=True)
            st.dataframe(cluster_profile.T, use_container_width=True)

            # Radar chart for segments
            if len(X.columns) >= 3:
                num_X_norm = (num_X.drop(columns="Segment") - num_X.drop(columns="Segment").mean()) / (num_X.drop(columns="Segment").std() + 1e-9)
                num_X_norm["Segment"] = labels_best
                radar_data = num_X_norm.groupby("Segment").mean()
                top_feats = radar_data.abs().mean().nlargest(6).index.tolist()

                fig_radar = go.Figure()
                for i, seg in enumerate(radar_data.index):
                    vals = radar_data.loc[seg, top_feats].tolist()
                    fig_radar.add_trace(go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=top_feats + [top_feats[0]],
                        fill="toself",
                        name=f"Segment {seg}",
                        line=dict(color=COLORS[i % len(COLORS)]),
                        fillcolor=COLORS[i % len(COLORS)],
                        opacity=0.25,
                    ))
                fig_radar.update_layout(**PLOTLY, height=380, polar=dict(
                    radialaxis=dict(visible=True, gridcolor="#e4e8ed"),
                    angularaxis=dict(gridcolor="#e4e8ed"),
                    bgcolor="rgba(0,0,0,0)"
                ), title="Radar — Profil des segments")
                st.plotly_chart(fig_radar, use_container_width=True)

    with tab2:
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(include="object").columns.tolist()

        c1, c2, c3 = st.columns(3)
        with c1: var_x = st.selectbox("Variable X", num_cols)
        with c2: var_y = st.selectbox("Variable Y", [c for c in num_cols if c != var_x])
        with c3: var_c = st.selectbox("Couleur", ["—"] + cat_cols + [target] if target in df.columns else ["—"] + cat_cols)

        fig_biv = px.scatter(
            df.sample(min(1500, len(df))), x=var_x, y=var_y,
            color=None if var_c == "—" else df.sample(min(1500, len(df)))[var_c].astype(str),
            trendline="ols",
            color_discrete_sequence=COLORS,
            opacity=0.65,
            title=f"Relation {var_x} × {var_y}",
        )
        PT(fig_biv, 420)
        st.plotly_chart(fig_biv, use_container_width=True)

        # Scatter matrix
        if len(num_cols) >= 3:
            sm_cols = st.multiselect("Variables pour scatter matrix", num_cols, default=num_cols[:4])
            if len(sm_cols) >= 2:
                fig_sm = px.scatter_matrix(
                    df[sm_cols + ([target] if target in df.columns else [])].dropna(),
                    dimensions=sm_cols,
                    color=df[target].astype(str) if target in df.columns else None,
                    color_discrete_sequence=COLORS,
                    opacity=0.5,
                    title="Scatter matrix"
                )
                PT(fig_sm, 500)
                st.plotly_chart(fig_sm, use_container_width=True)

    with tab3:
        st.markdown("**Statistiques descriptives complètes**")
        desc = df.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
        desc.loc["skewness"] = df.select_dtypes(include=np.number).skew()
        desc.loc["kurtosis"] = df.select_dtypes(include=np.number).kurtosis()
        st.dataframe(desc.round(3), use_container_width=True)

        # Violin plots
        num_cols_v = df.select_dtypes(include=np.number).columns.tolist()[:6]
        if len(num_cols_v) >= 2:
            st.markdown("**Distribution (Violin plots)**")
            fig_vln = go.Figure()
            for i, c in enumerate(num_cols_v):
                s = df[c].dropna()
                s_norm = (s - s.min()) / (s.max() - s.min() + 1e-9)
                fig_vln.add_trace(go.Violin(y=s_norm, name=c, fillcolor=COLORS[i%len(COLORS)],
                                              line_color=COLORS[i%len(COLORS)], opacity=0.7, box_visible=True))
            PT(fig_vln, 360)
            fig_vln.update_layout(title="Distributions normalisées (violin + boxplot)")
            st.plotly_chart(fig_vln, use_container_width=True)

    with tab4:
        miss = df.isnull().sum()
        miss_pct = (miss / len(df) * 100).round(2)
        miss_df = pd.DataFrame({"Colonne": miss.index, "Manquants": miss.values, "%": miss_pct.values})
        miss_df = miss_df[miss_df["Manquants"] > 0].sort_values("%", ascending=False)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Valeurs manquantes**")
            if miss_df.empty:
                st.markdown('<div class="ai-explain ai-success"><div class="ai-label">✓ Excellent</div>Aucune valeur manquante. Vos données sont complètes.</div>', unsafe_allow_html=True)
            else:
                fig_miss = px.bar(miss_df, x="%", y="Colonne", orientation="h",
                                   color="%", color_continuous_scale=["#e3f5ef","#b85c00","#de3618"],
                                   title="% valeurs manquantes par colonne")
                PT(fig_miss, 320)
                st.plotly_chart(fig_miss, use_container_width=True)

        with c2:
            st.markdown("**Outliers (IQR)**")
            outlier_data = []
            for c in df.select_dtypes(include=np.number).columns[:10]:
                s = df[c].dropna()
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                n_out = ((s < q1-1.5*iqr) | (s > q3+1.5*iqr)).sum()
                if n_out > 0:
                    outlier_data.append({"Variable": c, "Outliers": n_out, "%": round(n_out/len(s)*100,1)})
            if outlier_data:
                fig_out = px.bar(pd.DataFrame(outlier_data), x="Variable", y="%",
                                  color="%", color_continuous_scale=["#e3f5ef","#de3618"],
                                  title="Outliers par variable (%)")
                PT(fig_out, 320)
                st.plotly_chart(fig_out, use_container_width=True)
            else:
                st.markdown('<div class="ai-explain ai-success"><div class="ai-label">✓ Bon</div>Peu ou pas d\'outliers significatifs détectés.</div>', unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# PAGE: IA EXPLICATIF
# ═══════════════════════════════════════════════════════════
elif page == "💬 IA Explicatif":
    st.markdown('<div style="font-family:\'Playfair Display\',serif;font-size:2rem;font-weight:900;color:#0d1117;margin-bottom:4px;">Intelligence Artificielle Explicative</div>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:0.82rem;color:#6b7a8d;margin-bottom:24px;">Chaque résultat expliqué en langage clair · Posez vos questions sur vos données</div>', unsafe_allow_html=True)

    tab_col, tab_ind, tab_chat = st.tabs(["Rapport collectif", "Explications par variable", "Chat avec vos données"])

    with tab_col:
        st.markdown('<div class="section-title">Rapport d\'analyse global</div>', unsafe_allow_html=True)
        if st.session_state.collective_report:
            st.markdown(f"""
            <div class="ai-explain">
              <div class="ai-label">◆ AXIOM · Rapport automatique</div>
              {st.session_state.collective_report.replace(chr(10), '<br>')}
            </div>
            """, unsafe_allow_html=True)
        if st.button("↻ Régénérer le rapport"):
            st.session_state.individual_reports.pop("collective", None)
            _generate_collective_report()
            st.rerun()

        # Model explanation
        st.markdown('<div class="section-title" style="font-size:1.1rem;margin-top:24px;">Pourquoi ce modèle a-t-il été choisi ?</div>', unsafe_allow_html=True)
        best_res = results.get(best, {})
        with st.spinner("Génération de l'explication..."):
            model_expl = ai_explain(f"""
Explique en français clair, en 120 mots maximum, pourquoi l'algorithme "{best}" a été sélectionné comme meilleur modèle
pour résoudre un problème de {problem} sur un dataset de {df.shape[0]} lignes.
Score obtenu : {best_res.get('accuracy', best_res.get('r2', '—'))}.
Explique simplement ses forces (sans jargon). Commence directement par l'explication, pas de titre.
""", cache_key=f"model_choice_{best}")
        st.markdown(f'<div class="ai-explain"><div class="ai-label">◆ Pourquoi {best} ?</div>{model_expl}</div>', unsafe_allow_html=True)

    with tab_ind:
        st.markdown('<div class="section-title">Analyse individuelle de chaque variable</div>', unsafe_allow_html=True)

        best_res = results.get(best, {})
        if best_res.get("importances") is not None:
            imp_series = pd.Series(best_res["importances"], index=X.columns).sort_values(ascending=False)
            top_vars   = imp_series.head(8).index.tolist()

            selected_var = st.selectbox("Choisir une variable à analyser", top_vars)

            col_stat, col_expl = st.columns([1, 1])
            with col_stat:
                s = df[selected_var]
                if s.dtype in ["float64","float32","int64","int32"]:
                    fig_v = go.Figure()
                    if target in df.columns and df[target].nunique() <= 15:
                        for i, val in enumerate(df[target].unique()):
                            mask = df[target] == val
                            fig_v.add_trace(go.Histogram(x=df.loc[mask, selected_var], name=str(val),
                                                          opacity=0.7, nbinsx=25, marker_color=COLORS[i%len(COLORS)]))
                        fig_v.update_layout(barmode="overlay")
                    else:
                        fig_v.add_trace(go.Histogram(x=s, nbinsx=30, marker_color="#0066ff", opacity=0.8))
                    PT(fig_v, 280)
                    fig_v.update_layout(title=f"Distribution — {selected_var}", showlegend=True if df[target].nunique()<=15 else False)
                    st.plotly_chart(fig_v, use_container_width=True)

                    # Box by target
                    if target in df.columns and df[target].nunique() <= 10:
                        fig_bx = px.box(df, x=df[target].astype(str), y=selected_var,
                                         color=df[target].astype(str),
                                         color_discrete_sequence=COLORS,
                                         title=f"{selected_var} selon {target}")
                        PT(fig_bx, 240)
                        fig_bx.update_layout(showlegend=False)
                        st.plotly_chart(fig_bx, use_container_width=True)

            with col_expl:
                rank = list(imp_series.index).index(selected_var) + 1
                importance_score = imp_series[selected_var]
                mean_val = df[selected_var].mean()
                std_val  = df[selected_var].std()
                miss_v   = df[selected_var].isnull().sum()

                with st.spinner(""):
                    var_expl = ai_explain(f"""
Tu es un expert en data science. Explique en français, en 150 mots, la variable "{selected_var}" dans le contexte de ce dataset.

Faits :
- Rang d'importance : {rank} sur {len(imp_series)} variables
- Score d'importance : {importance_score:.4f} ({importance_score/imp_series.max()*100:.1f}% du max)
- Valeur moyenne : {mean_val:.2f} | Écart-type : {std_val:.2f}
- Valeurs manquantes : {miss_v}
- Variable cible : {target}
- Type de problème : {problem}

Explique :
1. Ce que mesure probablement cette variable
2. Pourquoi elle est importante pour prédire {target}
3. Ce que son niveau actuel signifie concrètement
4. Une recommandation pratique basée sur cette variable

Langage simple, pas de jargon statistique. Commence directement.
""", cache_key=f"var_{selected_var}")

                st.markdown(f"""
                <div class="ai-explain">
                  <div class="ai-label">◆ Analyse — {selected_var}</div>
                  <div style="margin-bottom:10px;">
                    <span class="insight-pill pill-blue">Rang #{rank}</span>
                    <span class="insight-pill {'pill-green' if importance_score > 0.1 else 'pill-gold' if importance_score > 0.02 else 'pill-violet'}">
                      Importance : {importance_score:.4f}
                    </span>
                    {'<span class="insight-pill pill-red">⚠ ' + str(miss_v) + ' nulls</span>' if miss_v > 0 else ''}
                  </div>
                  {var_expl.replace(chr(10), '<br>')}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Les explications par variable sont disponibles pour les modèles avec feature importance (Random Forest, Gradient Boosting).")

    with tab_chat:
        st.markdown('<div class="section-title">Posez vos questions</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-sub">Interrogez vos données en français — AXIOM vous répondra avec précision et en langage clair.</div>', unsafe_allow_html=True)

        # Build system prompt
        best_res = results.get(best, {}) if results else {}
        num_c = df.select_dtypes(include=np.number).columns.tolist()
        cat_c = df.select_dtypes(include="object").columns.tolist()

        SYSTEM_CHAT = f"""Tu es AXIOM, un assistant expert en data science et analytics business.
Tu analyses le dataset "{st.session_state.df_name}" avec ces caractéristiques :
- {df.shape[0]} lignes × {df.shape[1]} colonnes
- Variable cible : '{target}'
- Type de problème : {problem}
- Variables numériques : {', '.join(num_c[:10])}
- Variables catégorielles : {', '.join(cat_c[:5])}
- Meilleur modèle : {best} — Score: {best_res.get('accuracy', best_res.get('r2', '—'))}

Réponds TOUJOURS en français, en langage simple et chaleureux.
Sois concis, précis, et donne des recommandations concrètes et actionnables.
Utilise des emojis avec parcimonie pour structurer les réponses.
"""
        # Display history
        if st.session_state.chat_history:
            html = '<div class="chat-box">'
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    html += f'<div style="text-align:right;margin:8px 0;"><div class="chat-user"><div class="chat-label" style="color:#0052cc;text-align:left;">Vous</div>{msg["content"]}</div></div>'
                else:
                    html += f'<div class="chat-ai"><div class="chat-label" style="color:#00875a;">◆ AXIOM</div>{msg["content"]}</div>'
            html += '</div>'
            st.markdown(html, unsafe_allow_html=True)

        # Quick questions
        st.markdown('<div style="font-size:0.72rem;color:#a8b3c0;text-transform:uppercase;letter-spacing:2px;margin-bottom:8px;font-family:JetBrains Mono;">Questions rapides</div>', unsafe_allow_html=True)
        quick = [
            "Quelles sont les principales conclusions de cette analyse ?",
            f"Quel profil d'individu a le plus de risque de '{target}' ?",
            "Quelles variables dois-je surveiller en priorité ?",
            "Les résultats sont-ils fiables ? Quelles sont les limites ?",
            "Donne-moi 3 actions concrètes à prendre maintenant.",
            "Y a-t-il des anomalies ou surprises dans ces données ?",
        ]
        q_cols = st.columns(3)
        for i, q in enumerate(quick):
            with q_cols[i % 3]:
                if st.button(q[:40] + "…" if len(q) > 40 else q, key=f"qchat_{i}"):
                    st.session_state.chat_history.append({"role": "user", "content": q})
                    with st.spinner(""):
                        r = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=700,
                                                    system=SYSTEM_CHAT, messages=st.session_state.chat_history)
                    st.session_state.chat_history.append({"role": "assistant", "content": r.content[0].text})
                    st.rerun()

        user_q = st.text_area("", height=70, label_visibility="collapsed",
                               placeholder="Posez n'importe quelle question sur vos données...")
        sc1, sc2 = st.columns([3, 1])
        with sc1:
            if st.button("Envoyer →", type="primary") and user_q.strip():
                st.session_state.chat_history.append({"role": "user", "content": user_q})
                with st.spinner(""):
                    r = client.messages.create(model="claude-sonnet-4-20250514", max_tokens=700,
                                                system=SYSTEM_CHAT, messages=st.session_state.chat_history)
                st.session_state.chat_history.append({"role": "assistant", "content": r.content[0].text})
                st.rerun()
        with sc2:
            if st.button("Effacer", type="secondary"):
                st.session_state.chat_history = []; st.rerun()

# ═══════════════════════════════════════════════════════════
# PAGE: RAPPORT
# ═══════════════════════════════════════════════════════════
elif page == "📄 Rapport":
    now = datetime.now().strftime("%d %B %Y à %H:%M")
    best_res = results.get(best, {}) if results else {}

    st.markdown(f"""
    <div class="report-header">
      <div class="report-title">Rapport d'analyse complet</div>
      <div class="report-meta">{st.session_state.df_name} · Généré le {now} · AXIOM Analytics</div>
    </div>
    """, unsafe_allow_html=True)

    # Executive summary
    col1, col2, col3 = st.columns(3)
    num_cols_r = df.select_dtypes(include=np.number).columns.tolist()
    is_cls = problem in ("binary_classification","multiclass_classification")
    score  = best_res.get("accuracy", best_res.get("r2", 0))
    score_label = "Accuracy" if is_cls else "R²"

    with col1:
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-color:#0066ff">
          <div class="kpi-label">Dataset</div>
          <div style="font-size:0.85rem;color:#3a4455;margin-top:6px;line-height:1.6;">
            <strong>{df.shape[0]:,}</strong> enregistrements<br>
            <strong>{df.shape[1]}</strong> variables<br>
            <strong>{df.isnull().sum().sum()}</strong> valeurs manquantes<br>
            <strong>{df.duplicated().sum()}</strong> doublons
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-color:#00875a">
          <div class="kpi-label">Meilleur modèle</div>
          <div style="font-size:0.85rem;color:#3a4455;margin-top:6px;line-height:1.6;">
            <strong>{best}</strong><br>
            {score_label}: <strong>{score:.3f}</strong><br>
            CV: <strong>{best_res.get('cv_mean',0):.3f} ± {best_res.get('cv_std',0):.3f}</strong><br>
            Entraînement: <strong>{best_res.get('time',0)}s</strong>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        cl_sil = st.session_state.cluster_results.get(st.session_state.cluster_best, {}).get("silhouette", 0) if st.session_state.cluster_results else 0
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-color:#6200ea">
          <div class="kpi-label">Clustering</div>
          <div style="font-size:0.85rem;color:#3a4455;margin-top:6px;line-height:1.6;">
            <strong>{st.session_state.cluster_k if hasattr(st.session_state, 'cluster_k') else '—'}</strong> segments détectés<br>
            Silhouette: <strong>{cl_sil:.3f}</strong><br>
            Problème: <strong>{problem}</strong><br>
            Variable cible: <strong>{target}</strong>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="section-sep">', unsafe_allow_html=True)

    # Collective report
    st.markdown('<div class="section-title">Rapport narratif global</div>', unsafe_allow_html=True)
    if st.session_state.collective_report:
        st.markdown(f"""
        <div class="ai-explain" style="font-size:0.9rem;">
          <div class="ai-label">◆ AXIOM · Rapport IA complet</div>
          {st.session_state.collective_report.replace(chr(10), '<br>')}
        </div>
        """, unsafe_allow_html=True)

    # All models table
    st.markdown('<div class="section-title">Comparaison de tous les modèles</div>', unsafe_allow_html=True)
    if is_cls:
        models_df = pd.DataFrame([
            {"Algorithme": n, "Accuracy": f"{r.get('accuracy',0):.4f}",
             "F1-Score": f"{r.get('f1',0):.4f}",
             "ROC AUC": f"{r.get('auc',0):.4f}" if r.get('auc') else "—",
             "CV Score": f"{r.get('cv_mean',0):.4f} ± {r.get('cv_std',0):.4f}",
             "Temps (s)": r.get("time",0),
             "★": "★ MEILLEUR" if n == best else ""}
            for n, r in results.items()
        ])
    else:
        models_df = pd.DataFrame([
            {"Algorithme": n, "R²": f"{r.get('r2',0):.4f}",
             "RMSE": f"{r.get('rmse',0):.2f}",
             "MAE": f"{r.get('mae',0):.2f}",
             "MAPE (%)": f"{r.get('mape',0):.2f}",
             "CV R²": f"{r.get('cv_mean',0):.4f} ± {r.get('cv_std',0):.4f}",
             "★": "★ MEILLEUR" if n == best else ""}
            for n, r in results.items()
        ])
    st.dataframe(models_df, use_container_width=True, hide_index=True)

    # Feature importance
    if best_res.get("importances") is not None:
        st.markdown('<div class="section-title">Variables les plus importantes</div>', unsafe_allow_html=True)
        imp_df = pd.DataFrame({"Variable": X.columns, "Importance": best_res["importances"]}).sort_values("Importance", ascending=False)
        fig_imp_r = px.bar(imp_df.head(12), x="Importance", y="Variable", orientation="h",
                           color="Importance", color_continuous_scale=["#e4e8ed","#0066ff"],
                           title=f"Feature Importance — {best}")
        PT(fig_imp_r, 360)
        st.plotly_chart(fig_imp_r, use_container_width=True)

    # Downloads
    st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
    st.markdown('<div class="section-title" style="font-size:1.1rem;">Télécharger les résultats</div>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns(3)

    with d1:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as w:
            df.to_excel(w, sheet_name="Données brutes", index=False)
            models_df.to_excel(w, sheet_name="Comparaison modèles", index=False)
            imp_df.to_excel(w, sheet_name="Feature Importance", index=False)
            if st.session_state.collective_report:
                pd.DataFrame({"Rapport": [st.session_state.collective_report]}).to_excel(w, sheet_name="Rapport IA", index=False)
        st.download_button("⬇ Rapport Excel complet", buf.getvalue(),
                           f"axiom_{st.session_state.df_name or 'rapport'}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    with d2:
        csv_data = df.to_csv(index=False).encode()
        st.download_button("⬇ Dataset (.csv)", csv_data,
                           f"axiom_dataset.csv", "text/csv")

    with d3:
        report_full = f"""AXIOM ANALYTICS — RAPPORT COMPLET
===================================
Dataset : {st.session_state.df_name}
Date : {now}
Lignes : {df.shape[0]:,} | Colonnes : {df.shape[1]}
Variable cible : {target}
Type de problème : {problem}

MEILLEUR MODÈLE
---------------
Algorithme : {best}
{score_label} : {score:.4f}
CV Score : {best_res.get('cv_mean',0):.4f} ± {best_res.get('cv_std',0):.4f}

RAPPORT IA
----------
{st.session_state.collective_report}

TOUS LES MODÈLES
----------------
{models_df.to_string(index=False)}

VARIABLES IMPORTANTES
---------------------
{imp_df.head(10).to_string(index=False) if best_res.get('importances') is not None else '—'}

CHAT HISTORY
------------
{chr(10).join([f"[{m['role'].upper()}] {m['content']}" for m in st.session_state.chat_history])}

---
⚠ Rapport généré automatiquement par AXIOM Analytics v1.0
   Ce rapport est à usage analytique uniquement.
"""
        st.download_button("⬇ Rapport texte (.txt)", report_full.encode(),
                           f"axiom_rapport.txt", "text/plain")


# ═══════════════════════════════════════════════════════════
# ADDITIONAL PAGES (appended)
# ═══════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════
# EXTRA PAGES INJECTION
# ═══════════════════════════════════════════════════════════
if page in ("🎯 Prédire", "📦 Scoring Batch", "📅 Temporel", "🔎 Monitoring"):
    if not st.session_state.analysis_done:
        st.markdown("""
        <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:55vh;text-align:center;gap:16px;">
          <div style="font-family:'Playfair Display',serif;font-size:3rem;font-weight:900;color:#e4e8ed;">◆</div>
          <div style="font-family:'Playfair Display',serif;font-size:1.4rem;font-weight:700;color:#3a4455;">Analyse requise</div>
          <div style="font-size:0.88rem;color:#6b7a8d;">Chargez un dataset et lancez l'analyse depuis l'onglet Accueil.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        from extra_pages import EXTRA_PAGES_CODE
        exec(EXTRA_PAGES_CODE, {**globals(), **locals()})
