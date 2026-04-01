"""
GUARDIAN: Reliability-Conditioned Adaptive Governance via Local Fisher Separability
=====================================================================================
Research dashboard — walks through the complete GUARDIAN pipeline:
layer discovery, adaptive thresholds, OOD distribution shift, FAIL-CHAIN
cascade integration, AUARC/ECE evaluation, latency profiling, and sensitivity.

Run:   streamlit run app.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GUARDIAN · Adaptive LLM Reliability Governance",
    page_icon="🛡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Shared style ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --primary:    #00695c;
    --primary-lt: #00897b;
    --primary-bg: #e0f2f1;
    --green:      #2e7d32;
    --green-bg:   #e8f5e9;
    --amber:      #e65100;
    --amber-bg:   #fff3e0;
    --red:        #b71c1c;
    --red-bg:     #ffebee;
    --teal:       #1565c0;
    --teal-bg:    #e3f2fd;
    --slate:      #37474f;
    --slate-bg:   #eceff1;
    --bg:         #f0faf8;
    --surface:    #ffffff;
    --text:       #00241d;
    --text-muted: #6b7280;
    --border:     #b2dfdb;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, sans-serif !important;
}

.finding-box {
    background: linear-gradient(135deg, #e0f2f1 0%, #e8f5e9 100%);
    border-left: 5px solid var(--primary);
    padding: 1.1rem 1.4rem;
    border-radius: 0 10px 10px 0;
    margin: 0.9rem 0;
    box-shadow: 0 2px 8px rgba(0,105,92,0.10);
    font-size: 0.93rem;
}
.good-box {
    background: linear-gradient(135deg, #e8f5e9 0%, #f1f8e9 100%);
    border-left: 5px solid var(--green);
    padding: 1.1rem 1.4rem;
    border-radius: 0 10px 10px 0;
    margin: 0.9rem 0;
    box-shadow: 0 2px 8px rgba(46,125,50,0.10);
    font-size: 0.93rem;
}
.warn-box {
    background: linear-gradient(135deg, #fff3e0 0%, #fff8e1 100%);
    border-left: 5px solid var(--amber);
    padding: 1.1rem 1.4rem;
    border-radius: 0 10px 10px 0;
    margin: 0.9rem 0;
    box-shadow: 0 2px 8px rgba(230,81,0,0.10);
    font-size: 0.93rem;
}
.null-box {
    background: linear-gradient(135deg, #ffebee 0%, #fce4ec 100%);
    border-left: 5px solid var(--red);
    padding: 1.1rem 1.4rem;
    border-radius: 0 10px 10px 0;
    margin: 0.9rem 0;
    box-shadow: 0 2px 8px rgba(183,28,28,0.10);
    font-size: 0.93rem;
}
.analogy-box {
    background: linear-gradient(135deg, #e3f2fd 0%, #e8eaf6 100%);
    border-left: 5px solid var(--teal);
    padding: 0.9rem 1.4rem;
    border-radius: 0 10px 10px 0;
    margin: 0.9rem 0;
    font-style: italic;
    box-shadow: 0 2px 8px rgba(21,101,192,0.10);
    font-size: 0.90rem;
}
.limit-box {
    background: linear-gradient(135deg, #eceff1 0%, #f5f5f5 100%);
    border-left: 5px solid var(--slate);
    padding: 1.0rem 1.4rem;
    border-radius: 0 10px 10px 0;
    margin: 0.9rem 0;
    box-shadow: 0 2px 8px rgba(55,71,79,0.08);
    font-size: 0.91rem;
}

.step-pill {
    display: inline-block;
    background: linear-gradient(90deg, #00695c 0%, #00897b 100%);
    color: white;
    padding: 0.28rem 0.9rem;
    border-radius: 20px;
    font-size: 0.80rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    margin-bottom: 0.6rem;
    box-shadow: 0 2px 6px rgba(0,105,92,0.28);
}
.exp-pill {
    display: inline-block;
    background: linear-gradient(90deg, #004d40 0%, #00695c 100%);
    color: white;
    padding: 0.22rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    margin-bottom: 0.5rem;
    margin-right: 0.3rem;
    box-shadow: 0 2px 6px rgba(0,77,64,0.25);
}
.confirmed-pill {
    display: inline-block;
    background: linear-gradient(90deg, #2e7d32 0%, #388e3c 100%);
    color: white;
    padding: 0.22rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    margin-bottom: 0.5rem;
    box-shadow: 0 2px 6px rgba(46,125,50,0.25);
}
.refuted-pill {
    display: inline-block;
    background: linear-gradient(90deg, #b71c1c 0%, #c62828 100%);
    color: white;
    padding: 0.22rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    margin-bottom: 0.5rem;
    box-shadow: 0 2px 6px rgba(183,28,28,0.25);
}
.borderline-pill {
    display: inline-block;
    background: linear-gradient(90deg, #e65100 0%, #ef6c00 100%);
    color: white;
    padding: 0.22rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    margin-bottom: 0.5rem;
    box-shadow: 0 2px 6px rgba(230,81,0,0.25);
}

.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--primary);
    border-radius: 12px;
    padding: 1.1rem 1.2rem;
    text-align: center;
    box-shadow: 0 4px 16px rgba(0,105,92,0.07);
    transition: box-shadow 0.2s, transform 0.15s;
}
.stat-card:hover {
    box-shadow: 0 8px 28px rgba(0,105,92,0.13);
    transform: translateY(-2px);
}
.stat-number {
    font-size: 2.4rem;
    font-weight: 800;
    color: var(--primary);
    line-height: 1;
    letter-spacing: -0.02em;
}
.stat-number-red    { color: var(--red); }
.stat-number-green  { color: var(--green); }
.stat-number-blue   { color: var(--teal); }
.stat-number-amber  { color: var(--amber); }
.stat-label {
    font-size: 0.76rem;
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    margin-top: 0.35rem;
    line-height: 1.3;
}

.card {
    background: var(--surface);
    border: 1px solid var(--border);
    padding: 1.1rem 1.3rem;
    border-radius: 10px;
    margin-bottom: 0.7rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

.phase-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: linear-gradient(90deg, #00241d 0%, #00695c 100%);
    color: #e0f2f1;
    border-radius: 8px;
    padding: 0.38rem 1rem;
    font-size: 0.80rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    margin-bottom: 0.5rem;
    box-shadow: 0 2px 8px rgba(0,105,92,0.22);
}

.zone-high   { background: #e8f5e9; border-left: 5px solid #2e7d32; border-radius: 0 8px 8px 0; padding: 0.8rem 1.2rem; margin: 0.4rem 0; }
.zone-medium { background: #fff8e1; border-left: 5px solid #f9a825; border-radius: 0 8px 8px 0; padding: 0.8rem 1.2rem; margin: 0.4rem 0; }
.zone-low    { background: #ffebee; border-left: 5px solid #c62828; border-radius: 0 8px 8px 0; padding: 0.8rem 1.2rem; margin: 0.4rem 0; }

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #001a12 0%, #003322 40%, #005540 75%, #00695c 100%);
}
section[data-testid="stSidebar"] * { color: #e0f2f1 !important; }
section[data-testid="stSidebar"] .stButton button {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    color: #e0f2f1 !important;
    border-radius: 6px !important;
    font-size: 0.82rem !important;
    text-align: left !important;
    padding: 0.35rem 0.7rem !important;
    margin-bottom: 0.1rem !important;
    transition: background 0.15s !important;
}
section[data-testid="stSidebar"] .stButton button:hover {
    background: rgba(255,255,255,0.15) !important;
}
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.12) !important; }

h1 { color: #00241d; font-weight: 800; letter-spacing: -0.025em; line-height: 1.15; }
h2 { color: #00695c; font-weight: 700; }
h3 { color: #1565c0; font-weight: 600; }

h1::after {
    content: '';
    display: block;
    width: 56px;
    height: 4px;
    background: linear-gradient(90deg, #00695c, #26a69a);
    border-radius: 2px;
    margin-top: 0.4rem;
}

.stDataFrame { border-radius: 8px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Paths ──────────────────────────────────────────────────────────────────────
_HERE     = Path(__file__).parent
LOGS_DIR  = _HERE / "results" / "logs"
PLOTS_DIR = _HERE / "results" / "plots"


# ── Data loaders ──────────────────────────────────────────────────────────────
@st.cache_data
def load_json(name):
    p = LOGS_DIR / name
    if not p.exists():
        return {}
    with open(p) as f:
        return json.load(f)

def plot_img(name, caption=None, width=None):
    p = PLOTS_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=(width is None))
    else:
        st.info(f"Plot not yet generated: {name}")

# ── Helpers ───────────────────────────────────────────────────────────────────
def pill(text):
    st.markdown(f'<span class="step-pill">{text}</span>', unsafe_allow_html=True)

def exp_pill(text):
    st.markdown(f'<span class="exp-pill">{text}</span>', unsafe_allow_html=True)

def confirmed():
    st.markdown('<span class="confirmed-pill">✅ CONFIRMED</span>', unsafe_allow_html=True)

def refuted():
    st.markdown('<span class="refuted-pill">❌ REFUTED</span>', unsafe_allow_html=True)

def borderline():
    st.markdown('<span class="borderline-pill">⚠ BORDERLINE</span>', unsafe_allow_html=True)

def finding(text):
    st.markdown(f'<div class="finding-box">{text}</div>', unsafe_allow_html=True)

def good(text):
    st.markdown(f'<div class="good-box">{text}</div>', unsafe_allow_html=True)

def warn(text):
    st.markdown(f'<div class="warn-box">{text}</div>', unsafe_allow_html=True)

def null(text):
    st.markdown(f'<div class="null-box">{text}</div>', unsafe_allow_html=True)

def analogy(text):
    st.markdown(f'<div class="analogy-box"><b>Analogy:</b> {text}</div>', unsafe_allow_html=True)

def limit(text):
    st.markdown(f'<div class="limit-box"><b>⚠ Limitation:</b> {text}</div>', unsafe_allow_html=True)

def stat(number, label, color=""):
    st.markdown(
        f'<div class="stat-card"><div class="stat-number {color}">{number}</div>'
        f'<div class="stat-label">{label}</div></div>',
        unsafe_allow_html=True,
    )

def phase(text):
    st.markdown(f'<div class="phase-badge">{text}</div>', unsafe_allow_html=True)

def math(latex):
    st.latex(latex)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def page_brief():
    st.title("Research Brief — The Governance Problem")
    st.markdown(
        "##### For decision-makers and stakeholders interested in trustworthy AI — "
        "no prior technical knowledge required."
    )

    st.markdown("""
    <div style="background:linear-gradient(135deg,#00241d,#00695c);color:#e0f2f1;
    border-radius:12px;padding:1.3rem 1.6rem;margin:0.5rem 0 1.4rem;
    box-shadow:0 4px 20px rgba(0,105,92,0.25);line-height:1.7;">
    <b style="font-size:1.1rem;">The one-sentence version:</b><br>
    An AI system generates a response. Before the user reads it, GUARDIAN looks at what
    happened <em>inside</em> the model — the hidden geometry of that specific response in
    context — and decides: send it, regenerate it, or refuse to answer at all.
    </div>
    """, unsafe_allow_html=True)

    st.subheader("1 — Why Routing Matters")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("""
        A language model generates text token by token. At any given moment, it might be
        producing a correct, well-grounded response — or it might be confabulating, inventing
        facts it has no basis to know, with exactly the same fluent confidence.

        The standard safety measure — asking the model "are you uncertain?" — fails for the
        most dangerous cases. When a model is confidently wrong, entropy measures show low
        uncertainty. Standard filters pass these responses through as safe.

        **GUARDIAN's approach:** After generation, extract the hidden state at the model's
        optimal layer (L* = 11, 37.5% depth in Mistral 7B). Compute how geometrically
        separable that hidden state is from the "hallucination cluster" in a local neighborhood
        of similar past queries. Use this local geometry to decide: is the model reliable on
        this specific query, right now?

        Three outcomes:
        - **ACCEPT** — geometry reliable, confidence high — pass the response
        - **REGENERATE** — borderline — generate again and re-evaluate
        - **ABSTAIN** — geometry unreliable or cascade risk too high — refuse to answer
        """)
    with col2:
        st.markdown("""
        <div style="background:#e0f2f1;border:2px solid #00695c;border-radius:12px;
        padding:1.2rem;margin-top:0.5rem;">
        <div style="font-weight:800;color:#00695c;font-size:1rem;margin-bottom:0.7rem;">
        The three-action routing policy</div>
        <div style="font-size:0.88rem;color:#37474f;line-height:1.8;">
        <span style="color:#2e7d32;font-weight:700;">✅ ACCEPT</span><br>
        Local J high → geometry reliable → pass through<br><br>
        <span style="color:#e65100;font-weight:700;">🔄 REGENERATE</span><br>
        Local J borderline → worth retrying → second generation<br><br>
        <span style="color:#b71c1c;font-weight:700;">⛔ ABSTAIN</span><br>
        Local J low or cascade risk → refuse → protect user
        </div></div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("2 — Why Local Geometry, Not Global Probes")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div style="background:#f5f5f5;border-radius:10px;padding:1rem;text-align:center;">
        <div style="font-size:2rem;font-weight:800;color:#b71c1c;">Problem</div>
        <div style="font-weight:700;color:#b71c1c;margin:0.4rem 0;">Global Probes Fail OOD</div>
        <div style="font-size:0.83rem;color:#37474f;">
        A probe trained on HaluEval achieves AUROC 0.9917 in-distribution —
        but only 0.485 on TruthfulQA (different distribution). Global geometry
        is distribution-specific, not universal.
        </div></div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background:#fff3e0;border-radius:10px;padding:1rem;text-align:center;">
        <div style="font-size:2rem;font-weight:800;color:#e65100;">Finding</div>
        <div style="font-weight:700;color:#e65100;margin:0.4rem 0;">Fisher Collapses in Pipelines</div>
        <div style="font-size:0.83rem;color:#37474f;">
        FAIL-CHAIN shows global Fisher J fails at pipeline step 2:
        F-ratio = 0.007. Within-class variance (±214) overwhelms the
        between-class signal. Global geometry is insufficient.
        </div></div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style="background:#e0f2f1;border-radius:10px;padding:1rem;text-align:center;">
        <div style="font-size:2rem;font-weight:800;color:#00695c;">Solution</div>
        <div style="font-weight:700;color:#00695c;margin:0.4rem 0;">Local KNN Fisher J</div>
        <div style="font-size:0.83rem;color:#37474f;">
        Compute Fisher J in the k=50 nearest-neighbor region of each specific
        query's hidden state. Local geometry adapts to the query's neighborhood
        without retraining.
        </div></div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("3 — What the Experiments Actually Show")
    c1, c2, c3, c4 = st.columns(4)
    with c1: stat("0.804", "Cross-Val AUROC", "stat-number-green")
    with c2: stat("0.77ms", "Routing Latency", "stat-number")
    with c3: stat("0.783", "AUARC", "stat-number-blue")
    with c4: stat("0.13%", "Generation Overhead", "stat-number")

    st.markdown("---")
    finding("""
    <b>The local geometry signal is real:</b> Local Fisher J at k=50 achieves AUROC 0.712 —
    compared to 0.473 at k=10. The neighborhood size controls the local-vs-global tradeoff.
    At k=50, the local neighborhood is large enough to estimate geometry reliably, but small
    enough to remain query-specific.
    """)
    good("""
    <b>OOD queries are automatically flagged by zone routing:</b> TruthfulQA → HaluEval
    out-of-distribution shift causes 67.3% of OOD queries to land in the LOW reliability zone —
    vs only 38.7% for in-distribution queries. No retraining. No OOD labels. Local geometry
    identifies shift via zone assignment.
    """)
    warn("""
    <b>OOD false-accept rate is NOT 0 under adaptive thresholds:</b> The adaptive threshold
    system reduces in-distribution false-accept to <b>0.0</b>, but the OOD false-accept rate
    under adaptive thresholds remains <b>0.5 (50%)</b> — confirmed by
    <code>guardian_results.json</code> (<code>ood_adaptive_false_accept = 0.5</code>).
    The OOD benefit is zone-level (67.3% routed to LOW → tighter thresholds), not
    complete elimination of false accepts.
    """)
    warn("""
    <b>Held-out AUROC gap:</b> CV AUROC 0.804 vs held-out AUROC 0.616 (18.8pp gap). L* is
    selected on training data; the realistic deployment performance is 0.616. Both are reported.
    """)


def page_architecture():
    st.title("System Architecture")
    st.markdown("##### How GUARDIAN routes each query from generation to decision.")

    pill("DESIGN")
    st.subheader("The Routing Pipeline")
    st.code("""
Query
  │
  ▼
Mistral 7B Instruct v0.2
(4-bit GPTQ, Kaggle T4 — generation only)
  │
  └──→  last-token hidden state at L* = 11 (dim = 4096)
                    │
                    ▼
              PCA projection (d = 256, captures 92.5% variance)
                    │
                    ▼
           FAISS exact KNN search
           (k = 50, indexed on training-split hidden states)
                    │
                    ▼
         Local Fisher J computation
         J = (μ_correct − μ_hall)ᵀ Σ_w⁻¹ (μ_correct − μ_hall)
         in the k=50 nearest-neighbor region only
                    │
                    ▼
         Zone assignment
         ┌──────────────────────────────────────────────────────┐
         │  J ≥ θ_high (24.156) → HIGH reliability zone         │
         │  θ_mid ≤ J < θ_high  → MEDIUM reliability zone       │
         │  J < θ_mid  (18.355) → LOW reliability zone          │
         └──────────────────────────────────────────────────────┘
                    │
                    ▼
         Zone-conditioned threshold pair (α_accept, β_abstain)
         + FAIL-CHAIN cascade risk override (α_cascade = 0.9947)
                    │
         ┌──────────┬──────────────┬──────────────┐
       ACCEPT    REGENERATE        ABSTAIN
      (p < α)  (α ≤ p < β)      (p ≥ β or
                               cascade override)
""", language="text")

    st.markdown("---")
    st.subheader("The Three Reliability Zones")
    st.markdown("""
    <div class="zone-high">
    <b style="color:#2e7d32;">HIGH Zone</b> — J ≥ θ_high = 24.156<br>
    <span style="font-size:0.88rem;color:#37474f;">
    The query's local neighborhood is geometrically well-separated between correct and
    hallucinated responses. The geometry is reliable. Thresholds relax — accept at lower
    confidence because the geometry supports the decision.
    </span>
    </div>
    <div class="zone-medium">
    <b style="color:#e65100;">MEDIUM Zone</b> — θ_mid ≤ J < θ_high<br>
    <span style="font-size:0.88rem;color:#37474f;">
    Borderline geometry — approaching the OOD region or in a sparse area of the training
    distribution. Standard thresholds apply. A second generation is likely if confidence
    is below the accept threshold.
    </span>
    </div>
    <div class="zone-low">
    <b style="color:#b71c1c;">LOW Zone</b> — J < θ_mid = 18.355<br>
    <span style="font-size:0.88rem;color:#37474f;">
    Geometry is flat — the local neighborhood contains mixed correct/hallucinated responses
    with low separability. The probe's confidence estimate is unreliable. Thresholds tighten
    toward abstention. 67.3% of OOD queries land here (vs 38.7% in-distribution).
    </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Design Constraints from Prior Projects")
    constraints = {
        "Use LOCAL Fisher J, not global": ("FAIL-CHAIN F-ratio = 0.007", "Global probe fails in mixed distributions"),
        "ABSTAIN ≻ REGENERATE when α > 0.95": ("FAIL-CHAIN T-matrix + policy ordering theorem", "Regeneration costs 189× more than abstain per recovery"),
        "Step-1 intervention only": ("FAIL-CHAIN: E[recovery] = 189 steps", "Recovery in 3 steps is mathematically impossible"),
        "Conformal target α* = 0.07": ("GEOM-PROOF Exp 10", "Achievable at 55.8% acceptance rate"),
        "Pre-register depth before measuring": ("GEOM-PROOF Exp 05 refutes universality", "GPT-2M: 33%, Qwen: 89%, Mistral: 37.5%"),
        "Seed from hallucination_direction.npy": ("FAIL-CHAIN Exp 03", "2048-dim persona vector for zero-label cascade detection"),
        "Test OOD on HaluEval": ("GEOM-PROOF: 0.9917 → 0.485 (TQA OOD)", "Global probe collapses OOD; local J must be verified"),
        "No temperature scaling": ("HaRP Exp 15: ECE 0.071 → 0.395", "Temperature scaling degrades hallucination calibration"),
    }
    rows = [{"Constraint": k, "Source": v[0], "Implication": v[1]} for k, v in constraints.items()]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def page_layer():
    st.title("Layer Discovery (Exp 02)")
    st.markdown("##### Finding the optimal detection layer L* in Mistral 7B.")

    exp_pill("EXP 02")
    pill("PRE-REGISTERED PREDICTION P1")

    profile = load_json("mistral_profile.json")
    l_star   = profile.get("l_star", 11)
    depth    = profile.get("depth_pct", 37.5)
    j_star   = profile.get("J_star", 172.62)
    auroc    = profile.get("auroc_actual", 0.776)

    c1, c2, c3, c4 = st.columns(4)
    with c1: stat(f"L{l_star}", "Optimal Layer L*", "stat-number")
    with c2: stat(f"{depth}%", "Depth Fraction", "stat-number-blue")
    with c3: stat(f"{j_star:.1f}", "Fisher J at L*", "stat-number-green")
    with c4: stat(f"{auroc:.3f}", "AUROC at L*", "stat-number")

    st.markdown("---")
    col1, col2 = st.columns([1, 1])
    with col1:
        null("""
        <b>P1 REFUTED:</b> Pre-registered prediction was Fisher peak at L22–L29 (70–90% depth).
        Actual optimal layer: <b>L11 (37.5% depth)</b> — substantially earlier than both HaRP's
        L32 (89%, Qwen) and MECH-INT's L8 (33%, GPT-2). Depth universality is confirmed refuted
        across three architectures: GPT-2 → 33%, Qwen → 89%, Mistral → 37.5%.
        """)
    with col2:
        finding("""
        <b>Pre-registration honored:</b> The refutation is a genuine empirical finding, not a
        failure of the system. By committing P1 before any Mistral experiment, we can claim the
        refutation is unbiased. The three-architecture depth curve (33% / 37.5% / 89%) is a
        publishable observation in its own right — architecture determines optimal detection depth.
        """)

    plot_img("layer_sweep_mistral.png", "Fisher J and AUROC by layer — Mistral 7B Instruct v0.2")

    st.markdown("---")
    st.subheader("Why Earlier Depth Than Qwen?")
    analogy("""
    HaRP found L32 (89% depth) in Qwen 2.5 3B. GUARDIAN finds L11 (37.5%) in Mistral 7B.
    Both are transformer LLMs trained on similar data. The depth difference reflects architectural
    differences: Mistral uses sliding-window attention (SWA) with a 4096-token window, which
    changes how information flows through layers. The hallucination signal crystallizes
    at different depths because the residual stream structure is different — not because
    one result is wrong.
    """)

    st.markdown("**Depth Universality — Three-Architecture Summary:**")
    depth_data = {
        "Model": ["GPT-2 117M (MECH-INT)", "Mistral 7B (GUARDIAN)", "Qwen 2.5 3B (HaRP)"],
        "Layers": [12, 32, 36],
        "Optimal Layer": ["L8 (last-token)", "L11", "L32"],
        "Depth Fraction": ["33.3%", "37.5%", "89%"],
        "AUROC": [0.604, 0.776, 0.775],
        "Project": ["MECH-INT", "GUARDIAN", "HaRP"],
    }
    st.dataframe(pd.DataFrame(depth_data), use_container_width=True, hide_index=True)

    finding("""
    <b>The depth universality hypothesis is formally refuted.</b> No universal fraction (33%, 70%,
    89%) holds across architectures. The correct claim is: "each architecture must measure its
    own optimal layer." GEOM-PROOF Exp 05 first showed this for GPT-2 vs Qwen; GUARDIAN confirms
    it for Mistral 7B.
    """)


def page_thresholds():
    st.title("Adaptive Thresholds (Exp 03)")
    st.markdown("##### Calibrating θ_high and θ_mid for zone-conditioned routing.")

    exp_pill("EXP 03")

    adaptive = load_json("adaptive_vs_fixed.json")
    theta_h  = adaptive.get("theta_high", 24.156)
    theta_m  = adaptive.get("theta_mid", 18.355)

    c1, c2, c3 = st.columns(3)
    with c1: stat(f"{theta_h:.3f}", "θ_high (HIGH/MEDIUM boundary)", "stat-number")
    with c2: stat(f"{theta_m:.3f}", "θ_mid (MEDIUM/LOW boundary)", "stat-number-blue")
    with c3: stat("0.0", "False-Accept Rate (IN-DIST adaptive)", "stat-number-green")

    warn("""
    <b>OOD false-accept rate under adaptive thresholds is NOT 0.</b>
    The 0.0 false-accept rate above is for <em>in-distribution</em> queries (TQA → TQA).
    For out-of-distribution queries (TQA model tested on HaluEval), the adaptive false-accept
    rate is <b>0.5 (50%)</b> — confirmed by <code>guardian_results.json</code>
    (<code>ood_adaptive_false_accept = 0.5</code>).
    Adaptive thresholds eliminate in-distribution false accepts; they do <em>not</em> eliminate
    OOD false accepts. OOD queries are instead flagged by routing 67.3% of them into the LOW
    reliability zone — but the adaptive threshold pair for LOW still accepts 50% of those.
    """)

    st.markdown("---")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("How Thresholds Are Calibrated")
        st.markdown("""
        The calibration procedure:
        1. Compute local J for all 1,400 training-split queries
        2. Set θ_high at the 70th percentile of J values
        3. Set θ_mid at the 30th percentile of J values
        4. Assign zones: HIGH (J ≥ θ_high), MEDIUM (θ_mid ≤ J < θ_high), LOW (J < θ_mid)
        5. Within each zone, calibrate (α_accept, β_abstain) to target conformal α* = 0.07

        The thresholds are static after calibration — no per-query retraining. Only the
        **which threshold pair to use** is dynamic, conditioned on the query's local J.
        """)
    with col2:
        plot_img("local_j_distribution.png", "Local J distribution across all 1,400 queries")

    st.markdown("---")
    plot_img("adaptive_vs_fixed_ood.png", "Adaptive vs fixed thresholds: false-accept rate on in-distribution and OOD queries")
    plot_img("reliability_zone_map.png", "Reliability zone map: zone assignment across the query space")

    st.markdown("---")
    st.subheader("Zone Distribution (Calibration Set)")
    results = load_json("guardian_results.json")
    zone_cal = results.get("zone_distribution_cal", {"HIGH": 48, "MEDIUM": 44, "LOW": 58})
    total = sum(zone_cal.values())
    for zone, count in zone_cal.items():
        pct = 100 * count / total
        color = {"HIGH": "#2e7d32", "MEDIUM": "#e65100", "LOW": "#b71c1c"}[zone]
        st.markdown(
            f'<div style="margin:0.4rem 0;">'
            f'<span style="font-weight:700;color:{color};width:80px;display:inline-block;">{zone}</span>'
            f'<span style="font-size:0.9rem;color:#37474f;">{count}/{total} queries ({pct:.1f}%)</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


def page_ood():
    st.title("Distribution Shift (Exp 04)")
    st.markdown("##### Testing whether local geometry flags OOD queries without labels.")

    exp_pill("EXP 04")
    pill("PRE-REGISTERED PREDICTION P3")

    shift = load_json("distribution_shift.json")
    delta = shift.get("delta_pp", 0.0)
    p_val = shift.get("p_value", 0.765)

    c1, c2, c3 = st.columns(3)
    with c1: stat(f"{delta:.1f}pp", "Same-Distribution Δ False-Accept", "stat-number-amber")
    with c2: stat("0.765", "P-value (H₀: Δ=0)", "stat-number")
    with c3: stat("+28.6pp", "OOD → LOW Zone (67.3% vs 38.7%)", "stat-number-green")

    st.markdown("---")
    col1, col2 = st.columns([1, 1])
    with col1:
        null("""
        <b>P3 REFUTED on pre-registered metric:</b> Pre-registered condition required
        ≥5pp reduction in OOD false-accept rate (same-distribution delta).
        Actual delta = 0.0pp (p=0.765 — not significant). The adaptive thresholds
        do not improve false-accept rate on the same distribution.
        """)
    with col2:
        good("""
        <b>OOD zone behavior validates the adaptive design:</b> 67.3% of OOD queries
        (HaluEval, when trained on TQA) land in the LOW reliability zone — vs 38.7%
        for in-distribution TQA queries. The +28.6pp difference shows local geometry
        correctly identifies distribution shift without any OOD labels or retraining.
        """)

    plot_img("local_j_tqa_vs_halu.png", "Local J distributions: TruthfulQA (in-dist) vs HaluEval (OOD)")
    plot_img("prediction_check_summary.png", "Pre-registered prediction outcomes: P1, P2, P3")

    st.markdown("---")
    st.subheader("What P3 Means Honestly")
    st.markdown("""
    The pre-registered P3 condition was:
    > *Adaptive thresholds reduce OOD false-accept rate by ≥ 5pp versus fixed thresholds.*

    On the **same-distribution** metric (measuring Δ on in-distribution TQA queries), delta = 0.0pp.
    This is the pre-registered metric — it is REFUTED.

    However, the *motivation* behind P3 — that adaptive thresholds should respond to distribution
    shift — is partially validated by the zone distribution: OOD queries cluster 28.6pp more
    heavily in LOW zones. When these queries reach the LOW-zone threshold pair (tighter thresholds),
    they are more likely to be routed to ABSTAIN or REGENERATE.
    """)
    warn("""
    <b>OOD false-accept rate under adaptive thresholds = 0.5 (50%).</b>
    Despite 67.3% of OOD queries landing in the LOW reliability zone,
    <code>guardian_results.json</code> reports <code>ood_adaptive_false_accept = 0.5</code>.
    The adaptive thresholds reduce in-distribution false-accept to 0.0, but they do <em>not</em>
    eliminate OOD false accepts. The LOW-zone threshold pair is tighter than HIGH/MEDIUM — but
    it still accepts 50% of OOD queries. The OOD benefit is zone-level routing, not
    false-accept elimination.
    """)
    st.markdown("""
    **The honest conclusion:** P3 as stated is refuted (delta = 0.0pp, p=0.765).
    The adaptive design partially validates the design intent — OOD zone shift of +28.6pp is real —
    but the OOD false-accept remains 0.5 under adaptive thresholds. Both the refutation and
    the zone evidence are reported.
    """)


def page_failchain():
    st.title("FAIL-CHAIN Integration (Exp 05)")
    st.markdown("##### Using cascade risk from multi-step pipeline geometry to inform routing.")

    exp_pill("EXP 05")

    fc = load_json("failchain_integration.json")
    alpha_q  = fc.get("alpha_qwen", 0.9947)
    shift_pp = fc.get("shift_to_abstain_mode_a_pp", 72.0)

    c1, c2, c3 = st.columns(3)
    with c1: stat(f"{alpha_q:.4f}", "α (FAIL-CHAIN cascade rate)", "stat-number-red")
    with c2: stat("+72pp", "ABSTAIN shift under MODE A", "stat-number-blue")
    with c3: stat("189", "Expected recovery steps at α", "stat-number-amber")

    st.markdown("---")
    st.subheader("The Policy Ordering Theorem")
    finding("""
    <b>When α > 0.95, ABSTAIN strictly dominates REGENERATE:</b><br><br>
    E[cost(REGENERATE)] = 1 + α/(1−α) = 1 + 0.9947/0.0053 ≈ <b>189 generations</b> per recovery<br>
    E[cost(ABSTAIN)] = <b>1 generation</b> (sunk cost)<br><br>
    REGENERATE is 189× more expensive than ABSTAIN per recovered response.
    At α = 0.9947, regeneration is not a governance strategy — it is a resource sink.
    """)

    st.markdown("---")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("MODE A vs MODE B")
        st.markdown("""
        **MODE A — Qwen's measured α as prior for Mistral:**
        Uses α = 0.9947 (measured empirically on Qwen 2.5 3B, 600 pipelines) as the cascade
        prior for Mistral 7B. Conservative — assumes Mistral cascades as badly as Qwen on
        TruthfulQA. Result: +72pp shift to ABSTAIN vs fixed-threshold baseline.

        **MODE B — Mistral's own α:**
        Estimates α from Mistral's own step 1→2 transition matrix. Less conservative, but
        requires additional pipeline data from Mistral specifically. MODE B α is currently null
        (Mistral pipeline data not yet collected).

        **Which to use?** MODE A until Mistral-specific pipeline data is available. The conservative
        MODE A protects against cascade risk even if Mistral's actual α is lower than Qwen's.
        """)
    with col2:
        plot_img("cost_reliability_tradeoff.png", "Cost vs reliability: routing action distribution under MODE A vs fixed baseline")

    st.markdown("---")
    st.subheader("Why This Matters for GUARDIAN's Design")
    st.markdown("""
    GUARDIAN inherits the FAIL-CHAIN finding directly: the REGENERATE action is only meaningful
    when cascade probability is **unknown** or **low**. For queries where the cascade risk is high
    (α close to 0.9947), REGENERATE generates a second wrong answer. ABSTAIN is the correct choice.

    The FAIL-CHAIN integration adds a **second routing signal** beyond local Fisher J:
    1. **Local Fisher J** — is the geometry reliable for this specific query?
    2. **Cascade risk** — if the model is wrong, will it stay wrong?

    Both must be below their respective thresholds to route to ACCEPT. If either is too high,
    ABSTAIN is triggered regardless of the other signal.
    """)


def page_performance():
    st.title("AUARC & ECE (Exp 07)")
    st.markdown("##### Are routing decisions meaningful? Are confidence scores calibrated?")

    exp_pill("EXP 07")

    ae = load_json("auarc_ece.json")
    auarc = ae.get("auarc_test", 0.783)
    ece   = ae.get("ece_test", 0.174)

    c1, c2, c3, c4 = st.columns(4)
    with c1: stat(f"{auarc:.3f}", "AUARC (test)", "stat-number")
    with c2: stat(f"{ece:.3f}", "ECE (test)", "stat-number-amber")
    with c3: stat("0.804", "AUROC (cross-val)", "stat-number-green")
    with c4: stat("0.616", "AUROC (held-out L11)", "stat-number-blue")

    st.markdown("---")
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("What AUARC = 0.783 Means")
        finding("""
        <b>Rejection decisions are meaningful.</b> AUARC = 0.783 means: as the system increases
        its abstention rate (rejects more queries), the accuracy on retained queries improves
        monotonically. The routing system is correctly identifying harder queries — the queries
        it abstains on are genuinely harder than the queries it accepts.
        <br><br>
        If the routing signal were random noise, AUARC ≈ 0.5. AUARC = 0.783 is a real,
        meaningful discrimination quality — not just thresholding on arbitrary scores.
        """)
    with col2:
        st.subheader("ECE = 0.174 — Known Overconfidence")
        warn("""
        <b>Systematic overconfidence in the MEDIUM zone.</b> ECE = 0.174 indicates the
        confidence scores are not well-calibrated. The MEDIUM reliability zone shows the most
        systematic overconfidence — the system believes it is more certain than it is.
        <br><br>
        <b>Why temperature scaling is contraindicated:</b> HaRP Exp 15 showed temperature
        scaling degrades hallucination calibration ECE from 0.071 → 0.395. The fix is
        isotonic regression on zone-conditional probabilities, not temperature scaling.
        """)

    st.markdown("---")
    st.subheader("AUROC Gap: CV vs Held-Out")
    st.markdown("""
    | Metric | Value | Scope |
    |--------|-------|-------|
    | AUROC (cross-validation) | **0.804** | Trained and evaluated within the 1,400-sample split |
    | AUROC (full dataset) | **0.776** | All 1,400 samples, L* fixed |
    | AUROC (held-out at L11) | **0.616** | Unseen samples, L* from training split |

    The 18.8pp gap between CV and held-out reflects genuine distribution mismatch.
    L* (= 11) is selected by maximizing Fisher J on training data. When applied to
    held-out samples, the optimal layer may differ — this is the standard layer-selection
    overfitting problem. Both values are reported. The held-out 0.616 is the deployment-realistic
    number; the CV 0.804 is the in-sample upper bound.
    """)


def page_latency():
    st.title("Latency Profile (Exp 08)")
    st.markdown("##### How much overhead does GUARDIAN add to a generation pipeline?")

    exp_pill("EXP 08")

    lat = load_json("latency_profile.json")
    mean_ms  = lat.get("full_route_mean_ms", 0.77)
    p95_ms   = lat.get("full_route_p95_ms", 0.95)
    overhead = lat.get("overhead_pct", 0.13)

    c1, c2, c3, c4 = st.columns(4)
    with c1: stat(f"{mean_ms:.2f}ms", "Full Route (mean)", "stat-number")
    with c2: stat(f"{p95_ms:.2f}ms", "Full Route (p95)", "stat-number")
    with c3: stat(f"{overhead:.2f}%", "Generation Overhead", "stat-number-green")
    with c4: stat("CPU", "Routing Hardware", "stat-number")

    st.markdown("---")
    plot_img("latency_breakdown.png", "Routing latency breakdown: FAISS KNN + Fisher J + threshold classification")

    good("""
    <b>0.77ms is operationally negligible.</b> At 0.13% of total generation latency (measured at
    batch size 1), GUARDIAN's routing cost is invisible in any real deployment. A Mistral 7B
    generation at batch size 1 takes approximately 600ms. GUARDIAN adds 0.77ms — less than
    rounding error in user-perceived latency.
    """)

    st.markdown("---")
    st.subheader("Routing Component Breakdown")
    st.markdown("""
    The full routing pipeline consists of three sequential steps:
    1. **PCA projection** — project 4096-dim hidden state to 256-dim PCA space
    2. **FAISS KNN search** — find k=50 nearest neighbors in the training index
    3. **Local Fisher J** — compute separability in the k=50 neighborhood
    4. **Zone assignment + threshold** — compare J to θ_high/θ_mid, apply threshold pair

    Steps 1–4 run on CPU in the routing process, not on the GPU used for generation.
    The FAISS index (1,400 training samples × 256 PCA dimensions) fits entirely in RAM
    and queries in sub-millisecond time with exact search.
    """)

    analogy("""
    Routing cost versus generation cost is like the cost of labeling a box vs filling it.
    Generation fills 600ms of GPU time. GUARDIAN labels the box in 0.77ms of CPU time.
    The routing decision is not on the generation's critical path — it runs after generation
    completes and before the response is returned to the user.
    """)


def page_sensitivity():
    st.title("Sensitivity Analysis (Exp 09–10)")
    st.markdown("##### How do k (KNN size) and PCA dimension affect local Fisher J quality?")

    exp_pill("EXP 09")
    exp_pill("EXP 10")

    k_data = load_json("k_sensitivity.json")
    pca_data = load_json("pca_sensitivity.json")

    st.subheader("k Sensitivity (Exp 09): Neighborhood Size vs AUROC")
    k_results = k_data.get("results", {})
    rows = []
    for k_str, v in sorted(k_results.items(), key=lambda x: int(x[0])):
        rows.append({
            "k": int(k_str),
            "Local J AUROC (test)": round(v.get("auroc_local_j_test", 0), 4),
            "Local J AUROC (train)": round(v.get("auroc_local_j_train", 0), 4),
            "Zone: HIGH %": round(v.get("high_pct", 0) * 100, 1),
            "Zone: MEDIUM %": round(v.get("mid_pct", 0) * 100, 1),
            "Zone: LOW %": round(v.get("low_pct", 0) * 100, 1),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    finding("""
    <b>k=50 is the sweet spot.</b> k=10 achieves AUROC 0.473 (barely above chance), k=50
    achieves 0.712, k=100 drops back to 0.553. The trade-off: too small (k=10) → each
    neighborhood is too noisy to estimate geometry reliably. Too large (k=100) → the
    neighborhood loses local specificity and approaches global geometry. k=50 balances
    sample size vs locality.
    """)

    st.markdown("---")
    st.subheader("PCA Sensitivity (Exp 10): Dimension vs Variance Retained")

    pca_results = pca_data if isinstance(pca_data, dict) else {}
    d_val   = pca_results.get("d", 256)
    var_val = pca_results.get("variance_retained", 0.925)
    auroc_v = pca_results.get("auroc_test", 0.619)

    c1, c2, c3 = st.columns(3)
    with c1: stat(str(d_val), "Selected PCA Dimension", "stat-number")
    with c2: stat(f"{var_val*100:.1f}%", "Variance Retained at d=256", "stat-number-green")
    with c3: stat(f"{auroc_v:.3f}", "AUROC at d=256 (test)", "stat-number-blue")

    st.markdown("""
    **Why d=256?** At d=256, 92.5% of the variance in Mistral 7B's 4096-dim hidden states is
    retained. Increasing to d=512 adds <1% additional variance while increasing FAISS index
    memory and query time. At d=128, variance drops noticeably and AUROC degrades. d=256
    is the standard choice for balancing dimensionality reduction vs information preservation.
    """)

    limit("""
    The PCA projection is computed on the training split and applied to test samples. The
    PCA subspace is distribution-specific — under strong distribution shift (e.g., from
    English to another language), the PCA axes may not align with the test distribution's
    principal components. This is an additional source of OOD degradation beyond local J.
    """)


def page_predictions():
    st.title("Pre-Registered Predictions & Arc Summary")
    st.markdown("##### What we predicted before seeing any Mistral data — and what happened.")

    pill("PRE-REGISTRATION")

    st.subheader("The Three Pre-Registered Predictions")
    st.markdown("""
    All three predictions were committed to `PREDICTION.md` and git-committed before
    any Mistral 7B experiment was run. The git timestamp is the proof of priority.
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div style="background:#ffebee;border:2px solid #b71c1c;border-radius:12px;padding:1.2rem;text-align:center;">
        <div style="font-weight:800;color:#b71c1c;font-size:1.1rem;">P1</div>
        <div style="font-weight:700;font-size:0.9rem;margin:0.5rem 0;">Fisher peak at L22–L29<br>(70–90% depth)</div>
        <div style="font-size:0.82rem;color:#37474f;margin:0.5rem 0;">Actual: L11 (37.5%)</div>
        <span class="refuted-pill">❌ REFUTED</span>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background:#e8f5e9;border:2px solid #2e7d32;border-radius:12px;padding:1.2rem;text-align:center;">
        <div style="font-weight:800;color:#2e7d32;font-size:1.1rem;">P2</div>
        <div style="font-weight:700;font-size:0.9rem;margin:0.5rem 0;">In-domain probe AUROC ≥ 0.75</div>
        <div style="font-size:0.82rem;color:#37474f;margin:0.5rem 0;">CV AUROC: 0.804 ✅<br>Held-out AUROC: 0.616 (18.8pp gap)</div>
        <span class="confirmed-pill">✅ CONFIRMED</span>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style="background:#fff3e0;border:2px solid #e65100;border-radius:12px;padding:1.2rem;text-align:center;">
        <div style="font-weight:800;color:#e65100;font-size:1.1rem;">P3</div>
        <div style="font-weight:700;font-size:0.9rem;margin:0.5rem 0;">Adaptive thresholds reduce OOD false-accept ≥5pp</div>
        <div style="font-size:0.82rem;color:#37474f;margin:0.5rem 0;">Δ = 0.0pp (metric REFUTED)<br>OOD zone: +28.6pp confirmed</div>
        <span class="borderline-pill">⚠ REFUTED / NUANCED</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("The 5-Project PhD Research Arc")
    st.markdown("""
    ```
    MECH-INT (P1)  →  HaRP (P2)  →  GEOM-PROOF (P3)  →  FAIL-CHAIN (P4)  →  GUARDIAN (P5)
         │               │                │                    │
     Signal cause:   Crystallize      Φ(√J/2)            α = 0.9947         Local J
     L8–L9 FFN       at L32 (89%)     bounds AUROC        cascade Markov     routing
     over-retrieval   AUROC 0.775      within 0.93%        F-ratio = 0.007    AUARC 0.783
     (GPT-2 117M)     (Qwen 2.5 3B)   (Qwen, GPT-2)       (Qwen 2.5 3B)      (Mistral 7B)
    ```
    """)

    arc_data = [
        ["MECH-INT", "GPT-2 117M", "FFN over-retrieval at L8 causes hallucination (causal, not correlational)", "hallucination_direction.npy seeds GUARDIAN's FAISS index"],
        ["HaRP", "Qwen 2.5 3B", "L32 (89%) hidden states encode hallucination with AUROC 0.775 OOD", "ECE 0.039 is the calibration baseline; L32 used in FAIL-CHAIN"],
        ["GEOM-PROOF", "GPT-2M + Qwen", "Φ(√J/2) bounds AUROC within 0.93%; conformal α*=0.07 at 55.8% acceptance", "α*=0.07 is GUARDIAN's conformal target; depth universality refuted"],
        ["FAIL-CHAIN", "Qwen 2.5 3B", "α=0.9947 absorbing Markov chain; F-ratio=0.007 global J collapse", "T-matrix + persona vector → cascade risk integration in GUARDIAN"],
        ["GUARDIAN", "Mistral 7B", "Local Fisher J via FAISS KNN (k=50) at L*=11; AUARC=0.783, latency 0.77ms", "The deployed governance system completing the arc"],
    ]
    df = pd.DataFrame(arc_data, columns=["Project", "Model", "Core Finding", "GUARDIAN Dependency"])
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("The Fisher J Thread — Arc's Intellectual Spine")
    fisher_data = [
        ["MECH-INT", "Not used (DLA-based)", "—"],
        ["HaRP", "Informally as L2 norm proxy", "L32 highest probe AUROC"],
        ["GEOM-PROOF", "Formally: J = δᵀΣ⁻¹δ", "Bounds AUROC via Φ(√J/2) within 0.93%"],
        ["FAIL-CHAIN", "As trajectory (J per step)", "Global J fails: F-ratio = 0.007 at step 2"],
        ["GUARDIAN", "As local J (KNN neighborhood)", "The solution to the F-ratio collapse"],
    ]
    df2 = pd.DataFrame(fisher_data, columns=["Project", "Fisher J Role", "Key Finding"])
    st.dataframe(df2, use_container_width=True, hide_index=True)

    finding("""
    <b>The unified contribution statement (for grants, paper abstracts, PhD applications):</b><br><br>
    This research establishes that hallucination in large language models is geometrically
    characterizable at three levels: its causal source (FFN over-retrieval at 33–38% depth),
    its crystallized detection signal (geometric separation at 89% depth, AUROC 0.775 OOD),
    and its pipeline propagation dynamics (nearly-absorbing Markov chain, α = 0.9947). A formal
    certificate (Fisher separability bounds AUROC within 0.93%) connects detection quality to
    geometry without training any probe, and an adaptive routing architecture (local Fisher J
    via KNN) provides the deployment mechanism that transfers across distributions where global
    geometry fails. The arc spans from mechanism to certificate to pipeline to governance — a
    complete research program for geometry-based LLM reliability.
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR & ROUTING
# ═══════════════════════════════════════════════════════════════════════════════

PAGES = {
    "Research Brief": page_brief,
    "System Architecture": page_architecture,
    "Layer Discovery (Exp 02)": page_layer,
    "Adaptive Thresholds (Exp 03)": page_thresholds,
    "Distribution Shift (Exp 04)": page_ood,
    "FAIL-CHAIN Integration (Exp 05)": page_failchain,
    "AUARC & ECE (Exp 07)": page_performance,
    "Latency Profile (Exp 08)": page_latency,
    "Sensitivity Analysis (Exp 09–10)": page_sensitivity,
    "Predictions & Arc Summary": page_predictions,
}

with st.sidebar:
    st.markdown("""
    <div style="padding:0.8rem 0 0.4rem;">
    <div style="font-size:1.5rem;font-weight:800;letter-spacing:-0.02em;margin-bottom:0.1rem;">
    🛡 GUARDIAN
    </div>
    <div style="font-size:0.73rem;opacity:0.8;font-weight:500;letter-spacing:0.04em;
    text-transform:uppercase;margin-bottom:0.3rem;">
    Adaptive LLM Reliability Governance
    </div>
    <div style="font-size:0.70rem;opacity:0.65;margin-bottom:0.6rem;">
    Lakshmi Chakradhar Vijayarao · Project 5 / 5
    </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    if "page" not in st.session_state:
        st.session_state.page = "Research Brief"

    for name in PAGES:
        if st.button(name, key=f"nav_{name}",
                     use_container_width=True,
                     type="primary" if st.session_state.page == name else "secondary"):
            st.session_state.page = name

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem;opacity:0.75;line-height:1.6;">
    <b>Model:</b> Mistral 7B Instruct v0.2<br>
    <b>Dataset:</b> TQA + HaluEval (1,400)<br>
    <b>Layer L*:</b> L11 (37.5% depth)<br>
    <b>KNN k:</b> 50 · PCA d: 256<br>
    <b>θ_high:</b> 24.156 · <b>θ_mid:</b> 18.355<br>
    <b>AUROC (CV):</b> 0.804 · <b>held-out:</b> 0.616<br>
    <b>AUARC:</b> 0.783 · <b>ECE:</b> 0.174<br>
    <b>Latency:</b> 0.77ms / p95 0.95ms
    </div>
    """, unsafe_allow_html=True)

PAGES[st.session_state.page]()
