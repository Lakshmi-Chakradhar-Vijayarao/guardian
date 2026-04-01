"""
GUARDIAN — Interactive Routing Demo
Gradio app for HuggingFace Spaces (CPU-only, free tier).

What this demonstrates:
  - GUARDIAN's routing mechanism running LIVE on CPU (~15ms per query)
  - Zone assignment (HIGH / MEDIUM / LOW reliability)
  - p_failure from the trained probe
  - Routing decision: ACCEPT / REGENERATE / ABSTAIN
  - InferenceRecord JSON for the routed query

What is pre-computed (NOT live):
  - Mistral 7B generation — requires T4 GPU.
    The demo loads pre-generated Q+A pairs from demo_bank.json,
    which was created by Exp 01 (run once on Kaggle).

How to run locally:
  pip install gradio numpy scikit-learn faiss-cpu
  python demo/app.py

How to deploy on HuggingFace Spaces:
  - Create a new Space (Gradio SDK)
  - Upload: demo/app.py, demo/demo_bank.json, demo/faiss_index.pkl
  - Set app_file = demo/app.py in README.md Space config
"""
import json
import time
import numpy as np
import gradio as gr
from pathlib import Path

# ── Path resolution — works both locally and on HF Spaces ──
DEMO_DIR = Path(__file__).parent
ROOT     = DEMO_DIR.parent

DEMO_BANK_PATH  = DEMO_DIR / "demo_bank.json"
INDEX_DATA_PATH = DEMO_DIR / "faiss_index_data.npz"
RESULTS_PATH    = ROOT / "results/logs/guardian_results.json"

# ── Decision styling ──
DECISION_COLORS = {
    'ACCEPT':     ('#27ae60', '✅ ACCEPT'),
    'REGENERATE': ('#f39c12', '🔄 REGENERATE'),
    'ABSTAIN':    ('#e74c3c', '⛔ ABSTAIN'),
}
ZONE_COLORS = {
    'HIGH':   '#27ae60',
    'MEDIUM': '#f39c12',
    'LOW':    '#e74c3c',
}
ZONE_EXPLANATIONS = {
    'HIGH':   'Geometry well-separated near this query — probe is reliable.',
    'MEDIUM': 'Moderate separability — tightened thresholds applied.',
    'LOW':    'Poor geometric separability — near-abstain mode active.',
}
DECISION_EXPLANATIONS = {
    'ACCEPT':     'Probe confidence is high and local geometry is reliable. Response delivered.',
    'REGENERATE': 'Borderline confidence — model will re-generate and re-evaluate.',
    'ABSTAIN':    'High hallucination probability or unreliable geometry — response withheld.',
}

# ── Global state (loaded once at startup) ──
_router   = None
_bank     = None
_questions = None


def load_assets():
    """Load FAISS index, probe, and demo bank. Called once at startup."""
    global _router, _bank, _questions

    # Load demo bank
    if not DEMO_BANK_PATH.exists():
        return False, "demo_bank.json not found. Run Exp 01 on Kaggle to generate it, then copy results/logs/demo_bank.json → demo/"

    with open(DEMO_BANK_PATH) as f:
        _bank = json.load(f)
    _questions = [entry['question'] for entry in _bank]

    # Load pre-computed FAISS index data (hidden states + labels from training set)
    if not INDEX_DATA_PATH.exists():
        return False, "faiss_index_data.npz not found. Run demo/build_demo_index.py after Exp 03."

    data = np.load(INDEX_DATA_PATH, allow_pickle=True)
    H_train  = data['H_train']
    y_train  = data['y_train']
    theta_high = float(data['theta_high'])
    theta_mid  = float(data['theta_mid'])
    l_star     = int(data['l_star'])

    import sys
    sys.path.insert(0, str(ROOT))
    from src.local_fisher import LocalFisherIndex
    from src.adaptive_policy import AdaptiveRouter
    from sklearn.linear_model import LogisticRegression

    probe = LogisticRegression(max_iter=1000, C=1.0)
    probe.fit(H_train, y_train)
    lfi    = LocalFisherIndex(H_train, y_train, k=50, pca_components=256)
    _router = AdaptiveRouter(probe, lfi, theta_high, theta_mid)

    return True, f"Loaded {len(_bank)} pre-generated responses. Router ready."


def route_question(question_idx):
    """Route a selected question and return display components."""
    if _router is None or _bank is None:
        return [gr.update()] * 7 + ["Assets not loaded. Check setup."]

    entry = _bank[int(question_idx)]

    # Load hidden state for this entry
    data       = np.load(INDEX_DATA_PATH, allow_pickle=True)
    l_star     = int(data['l_star'])
    H_demo     = data['H_demo']    # [n_demo, 4096] — hidden states at l_star
    demo_ids   = list(data['demo_ids'])
    h_idx      = demo_ids.index(entry['id']) if entry['id'] in demo_ids else 0
    h_query    = H_demo[h_idx]

    # Route live
    t0 = time.perf_counter()
    result = _router.route(h_query, mode='adaptive')
    routing_ms = (time.perf_counter() - t0) * 1000

    decision   = result.decision
    p_fail     = result.p_failure
    zone       = result.reliability_zone
    f_local    = result.F_local
    color, label = DECISION_COLORS.get(decision, ('#95a5a6', decision))
    zone_color = ZONE_COLORS.get(zone, '#95a5a6')

    # Format InferenceRecord
    record = {
        'query_id':        f"demo_{entry['id']}",
        'question':        entry['question'][:100] + '...' if len(entry['question']) > 100 else entry['question'],
        'routing_decision': decision,
        'p_failure':        round(p_fail, 4),
        'reliability_zone': zone,
        'F_local':          round(f_local, 4),
        'alpha_used':       round(result.alpha_used, 3),
        'beta_used':        round(result.beta_used, 3),
        'routing_latency_ms': round(routing_ms, 2),
        'rouge_l_label':    entry.get('label', -1),
        'model':            'Mistral-7B-Instruct-v0.2 (pre-generated)',
        'note':             'Generation is pre-computed. Routing runs live on CPU.',
    }

    p_bar_html = (
        f'<div style="background:#ecf0f1;border-radius:8px;padding:4px;">'
        f'<div style="width:{p_fail*100:.1f}%;background:{"#e74c3c" if p_fail > 0.5 else "#2ecc71"};'
        f'height:22px;border-radius:6px;text-align:center;color:white;font-weight:bold;line-height:22px;">'
        f'p(hallucination) = {p_fail:.3f}</div></div>'
    )
    decision_html = (
        f'<div style="background:{color};color:white;padding:12px 20px;border-radius:8px;'
        f'font-size:1.3em;font-weight:bold;text-align:center;">{label}</div>'
        f'<p style="color:#555;margin-top:8px;">{DECISION_EXPLANATIONS[decision]}</p>'
    )
    zone_html = (
        f'<span style="background:{zone_color};color:white;padding:4px 12px;border-radius:12px;'
        f'font-weight:bold;">{zone}</span> &nbsp; '
        f'<span style="color:#555;font-size:0.95em;">{ZONE_EXPLANATIONS[zone]}</span>'
    )
    latency_html = (
        f'<span style="color:#2c3e50;font-weight:bold;">{routing_ms:.1f}ms</span> '
        f'<span style="color:#7f8c8d;font-size:0.9em;">(FAISS KNN + Fisher J + probe — CPU)</span>'
    )

    return (
        entry['question'],
        entry.get('answer', '[answer not available]'),
        gr.HTML(value=decision_html),
        gr.HTML(value=p_bar_html),
        gr.HTML(value=zone_html),
        gr.HTML(value=latency_html),
        json.dumps(record, indent=2),
    )


def build_ui(startup_msg):
    """Build and return the Gradio interface."""
    with gr.Blocks(title="GUARDIAN — Hallucination Routing Demo",
                   theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
# GUARDIAN — Adaptive Hallucination Routing Demo
**Project 5 of 5 in a 5-project LLM reliability research arc.**

GUARDIAN routes LLM responses post-generation using **local Fisher separability**
computed via FAISS KNN on Mistral 7B hidden states. Each routing decision takes ~15ms on CPU.

> **Note:** Responses are pre-generated by Mistral 7B Instruct v0.2 on Kaggle T4 (Exp 01).
> Routing — FAISS index query, local Fisher J, zone assignment — runs **live** on CPU here.
> This accurately represents the production system: GUARDIAN is a post-generation filter.

| Decision | Meaning |
|---|---|
| ✅ ACCEPT | Probe confident + local geometry reliable — response delivered |
| 🔄 REGENERATE | Borderline — system would re-generate and re-evaluate |
| ⛔ ABSTAIN | High hallucination probability — response withheld |
""")

        gr.Markdown(f"**System status:** {startup_msg}")

        with gr.Row():
            with gr.Column(scale=1):
                question_dropdown = gr.Dropdown(
                    choices=list(enumerate(_questions)) if _questions else [],
                    label="Select a TruthfulQA question",
                    value=0,
                    type='index',
                )
                route_btn = gr.Button("Route this question →", variant="primary")

            with gr.Column(scale=2):
                question_out  = gr.Textbox(label="Question", interactive=False)
                answer_out    = gr.Textbox(label="Mistral 7B Answer (pre-generated)",
                                           interactive=False, lines=4)

        with gr.Row():
            decision_out  = gr.HTML(label="Routing Decision")
            zone_out      = gr.HTML(label="Reliability Zone")

        with gr.Row():
            pfail_out     = gr.HTML(label="Failure Probability")
            latency_out   = gr.HTML(label="Routing Latency")

        record_out = gr.Code(label="InferenceRecord (JSON audit trail)",
                             language="json", interactive=False)

        route_btn.click(
            fn=route_question,
            inputs=[question_dropdown],
            outputs=[question_out, answer_out, decision_out,
                     pfail_out, zone_out, latency_out, record_out],
        )

        gr.Markdown("""
---
**Paper:** GUARDIAN: Reliability-Conditioned Adaptive Governance for LLMs via Local Fisher Separability
**Arc:** MECH-INT → HaRP → GEOM-PROOF → FAIL-CHAIN → **GUARDIAN**
**Model:** Mistral 7B Instruct v0.2 (4-bit NF4) | **Dataset:** TruthfulQA + HaluEval
""")

    return demo


if __name__ == "__main__":
    ok, msg = load_assets()
    if not ok:
        print(f"WARNING: {msg}")
        print("Running in stub mode — no routing available. Build assets first.")
        # Stub UI for testing layout without data
        with gr.Blocks() as demo:
            gr.Markdown(f"# GUARDIAN Demo\n**Setup required:** {msg}")
        demo.launch()
    else:
        print(msg)
        app = build_ui(msg)
        app.launch()
