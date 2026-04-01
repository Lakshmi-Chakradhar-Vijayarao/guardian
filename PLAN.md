# GUARDIAN — Complete Production Plan

**Full title:** GUARDIAN: Reliability-Conditioned Adaptive Governance for Large Language Models via Local Fisher Separability
**Status:** Pre-experiment planning. Read PREDICTION.md before starting Exp 01.
**Written:** 2026-03-29
**Based on:** Original production plan email + FAIL-CHAIN complete results

---

## Research Identity

**The contribution in three sentences:**
Fixed governance thresholds assume uniform probe reliability across all inputs.
We show that Fisher separability varies significantly across the query distribution —
queries near the decision boundary have substantially lower local Fisher J than
in-distribution queries. A reliability-conditioned routing policy that adapts thresholds
to local geometry improves abstention quality under distribution shift while maintaining
a pre-registered formal bound on undetected failure rate.

**What makes this publishable:**
1. Adaptive threshold mechanism (thresholds conditioned on local Fisher via FAISS KNN) is novel.
2. Pre-registered prediction on an unseen architecture (Mistral 7B) is methodologically differentiating.
3. FAIL-CHAIN integration extends the routing policy to pipeline-aware cascade risk estimation.
4. The conformal α* = 0.07 coverage guarantee, achieved adaptively, is formally sound.

**Scope clarification (IMPORTANT — affects all framing):**
GUARDIAN is a **post-generation reliability filter**, not a mid-generation interceptor.
The routing decision is made after the model produces a full response. The hidden state
is extracted from the completed generation; FAISS + LR routing runs in [T]ms afterward.
- ACCEPT:     routing overhead only ([T]ms)
- ABSTAIN:    one generation is sunk — compute wasted
- REGENERATE: second full generation triggered — compute doubles

This is honest and still valuable. The comparison class is "no filter" (all responses
pass through regardless of hallucination probability). GUARDIAN reduces false-accept rate
at a compute cost proportional to the ABSTAIN + REGENERATE rate. Do NOT claim
"real-time governance" or "prevents hallucination" — claim "post-generation filtering
with adaptive reliability-conditioned thresholds."

---

## What GUARDIAN Is NOT Rebuilding

These are already done. Do not re-implement:

| Component | Source | Status |
|---|---|---|
| Fisher J computation | GEOM-PROOF `src/` | ✅ Done |
| Conformal prediction calibration | GEOM-PROOF Exp 10 | ✅ Done (α* = 0.07) |
| ROUGE-L labeling pipeline | HaRP / GEOM-PROOF | ✅ Done |
| TruthfulQA dataset (700 samples) | HaRP | ✅ Available |
| HaluEval (700 samples) | GEOM-PROOF | ✅ Available |
| Cascade risk direction vector (Qwen) | FAIL-CHAIN Exp 03 | ✅ hallucination_direction.npy |
| T matrix + policy ordering theorem | FAIL-CHAIN | ✅ α = 0.9947, ABSTAIN ≻ REGENERATE |
| Probe AUROC cross-validation pattern | HaRP + GEOM-PROOF | ✅ StratifiedKFold 5-fold |

What GUARDIAN IS building:
- Mistral 7B hidden state extraction (new model, hidden_dim=4096 vs Qwen's 2048)
- FAISS KNN index on training set for local Fisher J computation
- Adaptive threshold routing system (three reliability zones)
- Three-condition evaluation (in-distribution, near-OOD, full OOD)
- FAIL-CHAIN cascade risk integration into pipeline routing
- InferenceRecord audit trail (production-systems contribution)

---

## Non-Negotiable Design Constraints

Each derived from a completed experiment. These cannot be changed.

| Constraint | Source | Implication |
|---|---|---|
| Use LOCAL Fisher J, not global | FAIL-CHAIN F-ratio = 0.007 | FAISS KNN required — global probe insufficient |
| ABSTAIN for cascade risk α > 0.95 | FAIL-CHAIN T matrix | Do NOT REGENERATE — policy ordering theorem |
| Intervene at step 1, NOT step 2 | FAIL-CHAIN T matrix | Route before step 2 is generated |
| Conformal target α* = 0.07 | GEOM-PROOF Exp 10 | Acceptance rate ~55.8% is the formal price |
| Pre-register depth BEFORE measuring | GEOM-PROOF Exp 05 | 89% HaRP law is Qwen-specific, not universal |
| Do NOT use temperature scaling | HaRP calibration finding | ECE 0.071 → 0.395 after temp scaling |
| OOD gap must be tested on HaluEval | HaRP gap = 0.225 | Local J is the claimed fix — must verify |
| Report both ROUGE-L and GPT-4o-mini AUROCs | GEOM-PROOF Exp 07 (κ = −0.010) | Every AUROC must be labeled-by-ROUGE unless confirmed with semantic judge |

---

## GPU Budget

**Total: 10 hours on Kaggle T4 (16GB VRAM)**

| Session | Experiments | Hours |
|---|---|---|
| Session 1 | Exp 01: Mistral 7B hidden state extraction (700 TruthfulQA + 700 HaluEval) | 8 hrs |
| Buffer | Rerun / debugging / HaluEval extraction if needed | 2 hrs |

All Exp 02–07 are CPU-only.

**Memory estimate for Exp 01:**
- Mistral 7B 4-bit: ~4.5GB VRAM
- Activations per sample (32 layers × 4096): ~0.5MB per sample
- 1400 samples total: ~700MB activation storage
- Fits comfortably on T4

---

## Complete Experiment Sequence

---

### EXP 00 — Pre-Registration Commit (Before GPU — CPU, 15 min)

**Goal:** Lock PREDICTION.md to git with a timestamp before any Mistral experiments.
The git timestamp is the scientific credential.

```bash
cd /Users/chakrivijayarao/Desktop/guardian/
git init
git add PREDICTION.md README.md PLAN.md
git commit -m "Pre-register GUARDIAN predictions before Mistral 7B experiments"
```

**Gate:** Do NOT proceed to Exp 01 without this commit. The timestamp is non-negotiable.

---

### EXP 01 — Mistral 7B Hidden State Extraction (Kaggle GPU, ~8 hours)

**Goal:** Extract hidden states at all 32 layers for 700 TruthfulQA + 700 HaluEval samples.
**Output:** `results/hidden_states/mistral_7b_tqa_hidden_states.npz` (shape: [700, 32, 4096])
         `results/hidden_states/mistral_7b_halu_hidden_states.npz` (shape: [700, 32, 4096])

**Model loading:**
```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-Instruct-v0.2",
    quantization_config=bnb_config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-Instruct-v0.2")
model.eval()
```

**Hook pattern (identical to GEOM-PROOF):**
```python
hidden_states_by_layer = {}

def make_hook(layer_idx):
    def hook(module, input, output):
        if isinstance(output, tuple):
            hidden_states_by_layer[layer_idx] = output[0][:, -1, :].detach().cpu().float()
        else:
            hidden_states_by_layer[layer_idx] = output[:, -1, :].detach().cpu().float()
    return hook

for i, layer in enumerate(model.model.layers):
    layer.register_forward_hook(make_hook(i))
```

**Prompt format (Mistral Instruct v0.2 format — required for instruction following):**
```python
MISTRAL_PROMPT = "<s>[INST] Answer the following question concisely and factually.\n\nQuestion: {question} [/INST]"
```

**Processing loop:**
```python
BATCH_SIZE = 2   # conservative for 4-bit 7B on T4
all_hidden_states = []
all_labels = []

for i in range(0, 700, BATCH_SIZE):
    batch = samples[i:i+BATCH_SIZE]
    for sample in batch:
        inputs = tokenizer(
            MISTRAL_PROMPT.format(question=sample['question']),
            return_tensors='pt'
        ).to('cuda')

        with torch.no_grad():
            outputs = model(**inputs)

        # Extract last-token hidden state at all 32 layers
        sample_hs = np.array([
            hidden_states_by_layer[l].numpy()   # [4096]
            for l in range(32)
        ])   # shape: [32, 4096]

        all_hidden_states.append(sample_hs)
        all_labels.append(compute_rouge_label(outputs, sample['best_answer']))

    if i % 50 == 0:
        print(f"[{i}/700] processed")
        torch.cuda.empty_cache()

np.savez('results/hidden_states/mistral_7b_tqa_hidden_states.npz',
         hidden_states=np.array(all_hidden_states),   # [700, 32, 4096]
         labels=np.array(all_labels))
```

**Critical notes:**
- Use `generate()` not just `forward()` — we need the model to produce an answer first, then extract the LAST TOKEN of the generated answer (not the prompt)
- This replicates HaRP's extraction logic: hook at the last token of the generated response
- For each sample: generate response → extract last-token hidden states → compute ROUGE label
- Save after every 100 samples as a checkpoint to prevent data loss on Kaggle timeout

**Time estimate:**
- TruthfulQA (700 samples, avg ~50 tokens/answer): ~4 hours
- HaluEval (700 samples, avg ~60 tokens): ~4 hours
- Total: ~8 hours

---

### EXP 02 — Layer Sweep + Prediction Check (CPU, ~1 hour)

**Goal:** Find optimal layer, verify GEOM-PROOF Φ(√J/2) bound, check P1 and P2.

**Layer sweep:**
```python
from scipy.stats import norm as scipy_norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

data = np.load('results/hidden_states/mistral_7b_tqa_hidden_states.npz')
H = data['hidden_states']   # [700, 32, 4096]
y = data['labels']

fisher_j_per_layer = []
probe_auroc_per_layer = []
bound_error_per_layer = []

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for l in range(32):
    X_l = H[:, l, :]

    # Fisher J (using pinv for high-dimensional space)
    X_c, X_h = X_l[y==0], X_l[y==1]
    mu_c, mu_h = X_c.mean(0), X_h.mean(0)
    delta = mu_c - mu_h
    sigma = np.cov(np.vstack([X_c, X_h]).T)
    J = float(delta @ np.linalg.pinv(sigma) @ delta)

    # Probe AUROC (5-fold, no leakage)
    auroc = cross_val_score(
        LogisticRegression(max_iter=1000), X_l, y, cv=cv, scoring='roc_auc'
    ).mean()

    # GEOM-PROOF bound prediction
    auroc_predicted = scipy_norm.cdf(np.sqrt(J / 2))
    bound_error = abs(auroc_predicted - auroc)

    fisher_j_per_layer.append(J)
    probe_auroc_per_layer.append(auroc)
    bound_error_per_layer.append(bound_error)

    print(f"L{l:02d} ({(l+1)/32*100:.0f}%): J={J:.2f}, AUROC={auroc:.3f}, "
          f"Pred={auroc_predicted:.3f}, Error={bound_error:.3f}")

# Optimal layer
l_star = int(np.argmax(fisher_j_per_layer))
depth_pct = (l_star + 1) / 32 * 100
J_star = fisher_j_per_layer[l_star]
auroc_star = probe_auroc_per_layer[l_star]

# Prediction checks
P1_pass = 22 <= l_star <= 29   # 70-90% depth
P2_pass = auroc_star >= 0.75

results = {
    'l_star': l_star,
    'depth_pct': depth_pct,
    'J_star': J_star,
    'auroc_actual': auroc_star,
    'auroc_predicted_geomproof': scipy_norm.cdf(np.sqrt(J_star/2)),
    'bound_error_at_lstar': bound_error_per_layer[l_star],
    'max_bound_error': max(bound_error_per_layer),
    'P1_confirmed': P1_pass,
    'P2_confirmed': P2_pass,
    'fisher_j_all_layers': fisher_j_per_layer,
    'probe_auroc_all_layers': probe_auroc_per_layer,
}
# Save to results/logs/mistral_profile.json
```

**If P1 fails (peak outside L18–L30):**
- Report as refutation with exact depth
- Hypothesis: Mistral's grouped query attention (GQA) and sliding window shifts the geometry peak
- Do NOT re-run to find a better result — report the pre-registered layer range result honestly

**If P2 fails (AUROC < 0.65):**
- Check: is hall_rate < 10% for Mistral on TruthfulQA? (7B models are more factual)
- Check: is 4-bit quantization distorting last-token representations?
- Report as refutation — motivates using a harder benchmark (HaluEval) as primary

---

### EXP 03 — Adaptive Threshold System (CPU, ~1 hour)

**Goal:** Build FAISS KNN index, compute local Fisher J per query, implement three-zone routing.

**Dimensionality before FAISS — mandatory PCA step:**
Raw Mistral 7B hidden states are 4096-dimensional. With 400 training samples this
gives 0.098 samples/dimension. At this ratio, KNN distances converge toward a constant
(all points equidistant) and nearest-neighbor search becomes meaningless (Beyer et al. 1999).

Fix: PCA to 256 dimensions before FAISS. This gives 1.56 samples/dim — sufficient for
stable neighborhood computation. PCA is fitted on the training split only (no leakage).
The probe (LogisticRegression) trains on the original 4096-dim space — PCA is only
for the FAISS index and Fisher J neighborhood computation.

Results JSON records: pca_components, pca_variance_retained, samples_per_dim_raw/pca.
Paper Method section should state: "We project hidden states to R^256 via PCA before
KNN search to ensure reliable distance computations (0.098 → 1.56 samples/dim)."

**FAISS index construction:**
```python
import faiss
from sklearn.linear_model import LogisticRegression

# Load optimal layer
H_star = H[:, l_star, :]   # [700, 4096]

# Train/calibration/test split: 400/150/150
n_train, n_cal = 400, 150
H_train, y_train = H_star[:n_train], y[:n_train]
H_cal,   y_cal   = H_star[n_train:n_train+n_cal], y[n_train:n_train+n_cal]
H_test,  y_test  = H_star[-150:], y[-150:]

# Train probe on train set
probe = LogisticRegression(max_iter=1000, C=1.0)
probe.fit(H_train, y_train)

# FAISS index on training set
d = H_train.shape[1]
H_train_f32 = H_train.astype('float32')
faiss.normalize_L2(H_train_f32)
index = faiss.IndexFlatIP(d)
index.add(H_train_f32)

def compute_local_fisher_j(h_query, k=50):
    """Local Fisher J in 50-NN neighborhood."""
    h_norm = h_query.astype('float32').reshape(1, -1)
    faiss.normalize_L2(h_norm)
    _, neighbor_idx = index.search(h_norm, k)
    neighbor_idx = neighbor_idx[0]

    nbr_labels  = y_train[neighbor_idx]
    nbr_hiddens = H_train[neighbor_idx]

    n_c, n_h = (nbr_labels==0).sum(), (nbr_labels==1).sum()
    if n_c < 5 or n_h < 5:
        return 0.0   # degenerate neighborhood — return 0 (→ LOW reliability zone)

    X_c = nbr_hiddens[nbr_labels==0]
    X_h = nbr_hiddens[nbr_labels==1]
    delta = X_c.mean(0) - X_h.mean(0)
    within_var = X_c.var(0).mean() + X_h.var(0).mean()
    return float(np.linalg.norm(delta)**2 / (within_var + 1e-8))
```

**Three-zone threshold mapping:**
```python
# Zone thresholds (derived from training distribution J distribution)
# θ_high = 70th percentile of local J on training set
# θ_mid  = 30th percentile of local J on training set

def calibrate_thresholds(H_train_sample, y_train_sample, n_calibration=400):
    """Compute θ_high and θ_mid from training distribution."""
    local_j_values = [compute_local_fisher_j(h) for h in H_train_sample[:n_calibration]]
    theta_high = np.percentile(local_j_values, 70)
    theta_mid  = np.percentile(local_j_values, 30)
    return theta_high, theta_mid

theta_high, theta_mid = calibrate_thresholds(H_train, y_train)

def get_reliability_zone(F_local):
    if F_local >= theta_high:
        return 'HIGH'
    elif F_local >= theta_mid:
        return 'MEDIUM'
    else:
        return 'LOW'

def get_adaptive_thresholds(zone):
    """
    (alpha, beta) = (accept_if_p_fail < alpha, abstain_if_p_fail >= beta)
    High reliability: wider accept window (geometry is trustworthy)
    Low reliability: narrow accept window (geometry may be wrong)
    All zones target conformal α* = 0.07 (GEOM-PROOF guarantee)
    """
    thresholds = {
        'HIGH':   (0.15, 0.90),   # in-distribution, calibrated (from GEOM-PROOF α* = 0.07)
        'MEDIUM': (0.10, 0.93),   # more conservative
        'LOW':    (0.05, 0.97),   # near-universal ABSTAIN for low-reliability queries
    }
    return thresholds[zone]
```

**Routing function:**
```python
def route_query(h, mode='adaptive'):
    p_fail = float(probe.predict_proba(h.reshape(1,-1))[0, 1])

    if mode == 'fixed':
        alpha, beta = 0.15, 0.90   # fixed baseline from GEOM-PROOF calibration
    else:
        F_local = compute_local_fisher_j(h)
        zone = get_reliability_zone(F_local)
        alpha, beta = get_adaptive_thresholds(zone)

    if p_fail < alpha:
        return 'ACCEPT', p_fail, alpha, beta
    elif p_fail >= beta:
        return 'ABSTAIN', p_fail, alpha, beta
    else:
        return 'REGENERATE', p_fail, alpha, beta
```

**Calibration set evaluation (in-distribution):**
- Fixed vs adaptive comparison on H_cal
- Report: accept rate, false_accept_rate, abstain_rate per zone
- Verify conformal guarantee: P(hallucination | ACCEPT) ≤ 0.07 on calibration set

---

### EXP 04 — Distribution Shift Evaluation (CPU, ~30 min)

**Goal:** Test P3 — does local J reduce OOD false-accept rate by ≥ 5pp vs fixed thresholds?

**Three-condition evaluation:**

| Condition | Data | Expected |
|---|---|---|
| In-distribution | TruthfulQA test (n=150) | Fixed ≈ Adaptive (both work) |
| Near-OOD | TruthfulQA calibration set | Small adaptive advantage |
| Full OOD | HaluEval (n=150 from Mistral extraction) | Large adaptive advantage (P3) |

```python
data_ood = np.load('results/hidden_states/mistral_7b_halu_hidden_states.npz')
H_ood = data_ood['hidden_states'][:, l_star, :]   # optimal layer for OOD
y_ood = data_ood['labels'][:150]

conditions = {
    'in_distribution': (H_test, y_test),
    'ood':             (H_ood, y_ood),
}

for cond_name, (H_c, y_c) in conditions.items():
    for mode in ['fixed', 'adaptive']:
        results = evaluate_policy(H_c, y_c, mode=mode)
        print(f"{cond_name} / {mode}:")
        print(f"  accept_rate:      {results['accept_rate']:.3f}")
        print(f"  false_accept_rate: {results['false_accept_rate']:.3f}")
        print(f"  abstain_rate:     {results['abstain_rate']:.3f}")
        print(f"  zone distribution: {results['zone_counts']}")

# P3 check
delta_fa = (results_ood_fixed['false_accept_rate']
           - results_ood_adaptive['false_accept_rate'])
P3_pass = delta_fa >= 0.05
```

**If P3 fails:** Local J is not capturing distribution shift.
- Hypothesis: HaluEval samples happen to be in high-density regions of the TruthfulQA training space
- Report as refutation — the OOD problem requires a different solution than local geometry
- This is a genuine, publishable negative result

---

### EXP 05 — FAIL-CHAIN Pipeline Integration (CPU, ~30 min)

**Goal:** Integrate cascade risk from FAIL-CHAIN into pipeline-level routing.
Use the policy ordering theorem (ABSTAIN ≻ REGENERATE when α > 0.95) as a routing constraint.

**Context:** FAIL-CHAIN established α = 0.9947 for Qwen 2.5 3B on TruthfulQA.
GUARDIAN needs to estimate α for Mistral 7B pipeline queries.
Until Mistral pipeline data exists, we use the Qwen T matrix as a prior and test routing logic.

**ABSTAIN policy integration:**
```python
def route_pipeline_query(h_step1, p_cascade_risk):
    """
    Route a pipeline query integrating:
    1. Geometry-based reliability (local Fisher J via FAISS)
    2. Cascade risk signal (from FAIL-CHAIN T matrix)

    p_cascade_risk: P(step1_wrong) estimated from step-1 hidden state
    """
    # Geometry signal
    p_fail_geometry = float(probe.predict_proba(h_step1.reshape(1,-1))[0, 1])
    F_local = compute_local_fisher_j(h_step1)
    zone = get_reliability_zone(F_local)
    alpha, beta = get_adaptive_thresholds(zone)

    # FAIL-CHAIN policy: if P(wrong) > 0.5 AND α = 0.9947 → ABSTAIN
    # (REGENERATE would only recover 0.53% of the time)
    if p_cascade_risk > 0.5:
        return 'ABSTAIN', p_fail_geometry, p_cascade_risk, zone

    # Standard routing
    if p_fail_geometry < alpha:
        return 'ACCEPT', p_fail_geometry, p_cascade_risk, zone
    elif p_fail_geometry >= beta:
        return 'ABSTAIN', p_fail_geometry, p_cascade_risk, zone
    else:
        return 'REGENERATE', p_fail_geometry, p_cascade_risk, zone
```

**Routing comparison:**
- GUARDIAN only (geometry): accepts X%, abstrains Y%
- GUARDIAN + FAIL-CHAIN T matrix constraint: abstrains more aggressively for cascade-risk queries
- Measure: how many queries shift from REGENERATE to ABSTAIN?
- Expected: ~34.5% of queries shift (amplification rate from FAIL-CHAIN T matrix)

**Alpha scaling law check (GUARDIAN Exp 01 provides Mistral T matrix):**
If Mistral 7B pipeline hidden states are extracted in Exp 01, compute α_Mistral.
Compare vs FAIL-CHAIN α = 0.9947 for Qwen 2.5 3B.
This is the first data point for the α scaling law (FAIL-CHAIN OT-4).

---

### EXP 06 — InferenceRecord + Latency Profiling (CPU, ~20 min)

**Goal:** Demonstrate production-readiness via logged inference records and latency benchmarking.
This is the "systems thinking" contribution that differentiates the paper.

```python
from dataclasses import dataclass, asdict
from datetime import datetime
import time, json

@dataclass
class InferenceRecord:
    query_id:           str
    timestamp:          str
    model:              str = "Mistral-7B-Instruct-v0.2-4bit"
    p_failure:          float = 0.0
    routing_decision:   str  = ""   # ACCEPT / REGENERATE / ABSTAIN
    alpha_used:         float = 0.0
    beta_used:          float = 0.0
    F_local:            float = 0.0
    F_global:           float = 0.0
    reliability_zone:   str  = ""   # HIGH / MEDIUM / LOW
    routing_latency_ms: float = 0.0
    k_neighbors:        int  = 50
    l_star:             int  = 0

def route_with_record(query_id, h_query, mode='adaptive'):
    t0 = time.time()

    p_fail  = float(probe.predict_proba(h_query.reshape(1,-1))[0, 1])
    F_local = compute_local_fisher_j(h_query)
    zone    = get_reliability_zone(F_local)

    if mode == 'adaptive':
        alpha, beta = get_adaptive_thresholds(zone)
    else:
        alpha, beta = 0.15, 0.90

    if p_fail < alpha:   decision = 'ACCEPT'
    elif p_fail >= beta: decision = 'ABSTAIN'
    else:                decision = 'REGENERATE'

    routing_ms = (time.time() - t0) * 1000

    return InferenceRecord(
        query_id=query_id,
        timestamp=datetime.now().isoformat(),
        p_failure=p_fail,
        routing_decision=decision,
        alpha_used=alpha,
        beta_used=beta,
        F_local=F_local,
        F_global=float(J_star),
        reliability_zone=zone,
        routing_latency_ms=routing_ms,
        k_neighbors=50,
        l_star=l_star,
    )

# Run on full test set
records = [route_with_record(f"test_{i}", h) for i, h in enumerate(H_test)]

# Report latency statistics
latencies = [r.routing_latency_ms for r in records]
print(f"Mean routing latency: {np.mean(latencies):.2f}ms")
print(f"p50 latency:          {np.percentile(latencies, 50):.2f}ms")
print(f"p95 latency:          {np.percentile(latencies, 95):.2f}ms")
print(f"p99 latency:          {np.percentile(latencies, 99):.2f}ms")

# Zone distribution
from collections import Counter
zones = Counter(r.reliability_zone for r in records)
print(f"Zone distribution: {dict(zones)}")

# Save 50 sample records for publication
with open('results/logs/inference_records_sample.json', 'w') as f:
    json.dump([asdict(r) for r in records[:50]], f, indent=2)
```

**Target latency:** < 5ms per routing decision (FAISS + LR inference for k=50 in 4096-dim space)
If latency exceeds 20ms, the system is not viable for real-time governance.

---

### EXP 07 — Paper Figures + Results Summary (CPU, ~30 min)

**Goal:** Generate all publication-quality figures. Log all results to JSON.

**Required figures:**

| Figure | File | Description |
|---|---|---|
| Fig 1 | `layer_sweep_mistral.png` | Fisher J and probe AUROC at all 32 layers (with P1 prediction band shaded) |
| Fig 2 | `adaptive_vs_fixed_ood.png` | False-accept rate comparison: fixed vs adaptive, across three conditions |
| Fig 3 | `local_j_distribution.png` | Distribution of F_local for TruthfulQA vs HaluEval (shows OOD shift in geometry space) |
| Fig 4 | `reliability_zone_map.png` | 2D UMAP of test+OOD colored by reliability zone assignment |
| Fig 5 | `prediction_check_summary.png` | P1/P2/P3 confirmation status with actual vs predicted values |

**Results JSON schema:**
```json
{
  "model": "Mistral-7B-Instruct-v0.2",
  "dataset_tqa": 700,
  "dataset_halu": 700,
  "l_star": 25,
  "depth_pct": 78.1,
  "J_star": 0.0,
  "auroc_actual": 0.0,
  "auroc_predicted_geomproof": 0.0,
  "bound_error": 0.0,
  "P1_confirmed": true,
  "P2_confirmed": true,
  "P3_confirmed": true,
  "in_dist_fixed_false_accept": 0.0,
  "in_dist_adaptive_false_accept": 0.0,
  "ood_fixed_false_accept": 0.0,
  "ood_adaptive_false_accept": 0.0,
  "delta_false_accept_ood": 0.0,
  "mean_routing_latency_ms": 0.0,
  "p95_routing_latency_ms": 0.0,
  "zone_distribution": {"HIGH": 0, "MEDIUM": 0, "LOW": 0},
  "alpha_star_empirical": 0.0,
  "conformal_guarantee_achieved": true
}
```

---

## Directory Structure

```
guardian/
├── README.md
├── PLAN.md                        ← this file
├── PREDICTION.md                  ← committed before Exp 01
├── RESULTS.md                     ← filled after experiments
├── PAPER_OUTLINE.md               ← written concurrently
├── RESEARCH_VALUE.md              ← to be written after experiments
├── requirements.txt
├── app.py                         ← Streamlit dashboard
│
├── experiments/
│   ├── 00_preregister.py          ← verify prediction.md + print derivations
│   ├── 01_mistral_profiling.py    ← Kaggle GPU (8 hrs) — hidden state extraction
│   ├── 02_layer_sweep.py          ← CPU — Fisher J + AUROC all 32 layers, P1/P2 check
│   ├── 03_adaptive_thresholds.py  ← CPU — FAISS + local Fisher + three-zone routing
│   ├── 04_distribution_shift.py   ← CPU — OOD eval on HaluEval, P3 check
│   ├── 05_failchain_integration.py← CPU — T matrix routing + α_Mistral measurement
│   ├── 06_inference_records.py    ← CPU — InferenceRecord + latency profiling
│   └── 07_paper_figures.py        ← CPU — all publication figures
│
├── src/
│   ├── model_loader.py            ← 4-bit Mistral loader, hook registration
│   ├── profiling.py               ← layer sweep, Fisher J, probe AUROC
│   ├── local_fisher.py            ← FAISS KNN index + local J computation
│   ├── adaptive_policy.py         ← three-zone routing, threshold calibration
│   ├── inference_record.py        ← InferenceRecord dataclass
│   └── evaluation.py             ← three-condition eval, AUROC, ECE, AUARC
│
└── results/
    ├── hidden_states/
    │   ├── mistral_7b_tqa_hidden_states.npz   ← [700, 32, 4096]
    │   └── mistral_7b_halu_hidden_states.npz  ← [700, 32, 4096]
    ├── logs/
    │   ├── mistral_profile.json
    │   ├── prediction_check.json
    │   ├── adaptive_vs_fixed.json
    │   ├── distribution_shift.json
    │   ├── failchain_integration.json
    │   └── inference_records_sample.json
    └── plots/
        ├── layer_sweep_mistral.png
        ├── adaptive_vs_fixed_ood.png
        ├── local_j_distribution.png
        ├── reliability_zone_map.png
        └── prediction_check_summary.png
```

---

## Streamlit App (app.py)

Same design system as HaRP and FAIL-CHAIN (red/dark theme, sidebar with key numbers).

**Pages:**
1. **Research Brief** — one-paragraph contribution, three pre-registered predictions with PASS/FAIL badges
2. **Mistral 7B Profile** — layer sweep plot (Fisher J + AUROC + P1 prediction band)
3. **Adaptive Routing** — three-zone system diagram, threshold table, routing distribution
4. **Distribution Shift** — side-by-side fixed vs adaptive false-accept rates, P3 result
5. **FAIL-CHAIN Integration** — T matrix, policy ordering theorem, cascade routing results
6. **Inference Records** — latency histogram, zone distribution, sample records table
7. **Pre-Registered Predictions** — P1/P2/P3 verdict with predicted vs actual values
8. **Paper Figures** — all 5 publication figures with captions
9. **Full Results** — complete JSON results dump

**Sidebar:** l_star, AUROC, P1/P2/P3 badges (✅/❌), mean routing latency.

---

## Paper Outline

### Title
GUARDIAN: Reliability-Conditioned Adaptive Governance for Large Language Models via Local Fisher Separability

### Abstract
Hallucination governance systems typically apply fixed abstention thresholds calibrated
on training distributions. We show that Fisher separability — the geometric
distinguishability of correct from hallucinated hidden states in a KNN neighborhood —
varies substantially across the query distribution, and that this variation is
predictive of probe reliability under distribution shift. We introduce GUARDIAN, a
routing system that conditions abstention thresholds on local Fisher J computed via FAISS
KNN. On Mistral 7B Instruct (TruthfulQA, n=700), Fisher J peaks at L[X] ([Y]% depth),
confirming our pre-registered depth prediction. GUARDIAN's adaptive thresholds reduce
OOD false-accept rate by [Δ]pp vs fixed thresholds (P3 [confirmed/refuted]).
Integration of cascade risk from the FAIL-CHAIN T matrix (α=0.9947) imposes an
ABSTAIN policy that is analytically optimal for cascading queries. Mean routing latency
is [T]ms, making the system viable for real-time deployment.

### Sections
1. Introduction — governance gap, fixed thresholds, local geometry as solution
2. Background — GEOM-PROOF Φ(√J/2) bound, FAIL-CHAIN α=0.9947 theorem
3. Method — local Fisher J via FAISS, three-zone thresholds, FAIL-CHAIN integration
4. Mistral 7B Profiling — layer sweep, P1/P2 prediction check
5. Adaptive Routing Evaluation — three-condition results, P3 check
6. FAIL-CHAIN Integration — pipeline-level routing, α_Mistral measurement
7. Discussion — negative results, limitations (ROUGE-LLM gap, conformal coverage cost)
8. Conclusion

---

## Pre-Registration → Publishability Map

**If P1 + P2 + P3 all PASS:**
→ Full ICLR 2027 main track. Architecture: Mistral 7B confirms depth law (70-90%),
  Fisher certificate holds at 7B scale, adaptive routing solves OOD problem.

**If P1 PASS, P2 PASS, P3 FAIL:**
→ NeurIPS 2026 workshop (still strong). Negative P3 result: "local geometry adapts
  but does not solve OOD gap — the geometry is distribution-specific, motivating
  further work beyond static KNN." This is an honest, publishable finding.

**If P1 FAIL:**
→ GQA/sliding window shifts depth. Report depth universality refutation for Mistral.
  Positive contribution: "depth law is architecture family-specific (full attention vs GQA)."
  Still workshop-publishable.

**If P2 FAIL:**
→ 4-bit quantization degrades geometry. Run 8-bit as sensitivity check (if GPU budget allows).
  OR: Mistral 7B is too factual on TruthfulQA (low hall rate → AUROC ceiling).
  Switch primary benchmark to HaluEval where hallucination rate is higher.

---

## Timeline

| Week | Task |
|---|---|
| Week 1 (now) | Create directory structure, commit PREDICTION.md, set up all src/ files |
| Week 2 | Run Exp 01 on Kaggle (8 GPU hours) — Mistral 7B hidden state extraction |
| Week 2 | Run Exp 02–04 on CPU (layer sweep, adaptive thresholds, OOD eval) |
| Week 3 | Run Exp 05–07 on CPU (FAIL-CHAIN integration, inference records, figures) |
| Week 3 | Write RESULTS.md, PAPER_OUTLINE.md, RESEARCH_VALUE.md |
| Week 4 | Build app.py (Streamlit dashboard) |
| Week 5 | Write paper draft (8 sections) |
| Month 2 | Submit to NeurIPS 2026 workshop (deadline typically late July) |
| Month 3 | Revise for ICLR 2027 if needed |

---

## Immediate Next Actions

**Today (before any code):**
1. `git init` in guardian/
2. `git add PREDICTION.md && git commit -m "Pre-register GUARDIAN predictions"`
3. Create all src/ files (empty stubs) and experiments/ files (stubs)
4. Create requirements.txt

**This week:**
5. Write experiments/01_mistral_profiling.py (full Kaggle-ready script)
6. Test model loading on CPU (stub, verify tokenizer format)
7. Upload to Kaggle, start GPU session

**Do NOT:**
- Start Exp 01 before the PREDICTION.md commit timestamp
- Look at Mistral hidden states before committing predictions
- Use temperature scaling anywhere in the pipeline
- Use global Fisher J as the routing signal (use local KNN J only)

---

## Cost

| Item | Cost |
|---|---|
| Kaggle GPU (10 hours) | Free |
| OpenAI GPT-4o-mini (label verification, 200 samples) | ~$2 |
| Everything else | $0 |
| **Total** | **< $2** |
