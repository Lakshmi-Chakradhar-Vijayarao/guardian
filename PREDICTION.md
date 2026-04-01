# GUARDIAN — Pre-Registered Predictions

**Date filed:** 2026-03-29
**Status:** PRE-EXPERIMENT — committed before any Mistral 7B experiments
**Protocol:** These predictions are LOCKED. Results will be reported honestly
regardless of whether they confirm or refute these predictions.
**Derived from:** GEOM-PROOF scale curve, HaRP depth finding, FAIL-CHAIN T matrix,
GEOM-PROOF Exp 10 conformal result.

---

## Architecture Under Study

| Property | Value |
|---|---|
| Model | mistralai/Mistral-7B-Instruct-v0.2 |
| Parameters | 7.24B |
| Transformer layers | 32 |
| Hidden dimension | 4096 |
| Attention heads | 32 (GQA: 8 KV heads) |
| Context window | 32K (sliding window attention) |
| Quantization | 4-bit NF4 (BitsAndBytes) |
| Platform | Kaggle T4 (16GB VRAM) |

---

## Prediction P1 — Optimal Layer Depth

**Basis:**
- HaRP finding: Qwen 2.5 3B peak probe layer = L32/36 = 88.9% depth
- GEOM-PROOF finding: Fisher J peak = 69–79% depth (both GPT-2 and Qwen)
- GEOM-PROOF Exp 05: depth universality refuted — GPT-2 probe peak = 33%, Qwen = 100%
- Sliding window attention in Mistral may shift peak earlier vs full-attention Qwen

**Primary prediction (strong):** Fisher J peak at **L25–L27 (78–84% depth)** — 3-layer range, 9.4% of all layers. This is the point estimate and the scientifically specific claim.

**Broad prediction (weak):** Fisher J peak somewhere in **70–90% depth (layers 22–29 out of 32)** — 8-layer fallback range covering 25% of layers. If L* falls in this range but outside L25–L27, report as "broad confirmation, point estimate refuted."

**Refutation condition:** Fisher J peak outside **L22–L29** (i.e., peak at L0–L21 or L30–L31). If this occurs, the HaRP/GEOM-PROOF depth law does not transfer to Mistral's GQA + sliding window architecture.

**Why this matters:** If P1 fails, Mistral's architecture shifts the detection depth enough that the 89% HaRP law is architecture-specific, not a general transformer property.

---

## Prediction P2 — Probe AUROC

**Basis:**
- GEOM-PROOF scale curve: AUROC = σ(8.62 · log₁₀(params) − 69.10)
- log₁₀(7.24 × 10⁹) = 9.86 → σ(8.62 × 9.86 − 69.10) = σ(15.9) ≈ 1.0
- Scale curve saturates above 3B → curve prediction is uninformative at 7B
- Conservative reference: HaRP OOD AUROC = 0.775 (Qwen 2.5 3B on HaluEval)

**Prediction:** In-domain probe AUROC **≥ 0.75** at optimal layer (after layer sweep)

**Why 0.75:** This is deliberately conservative — HaRP showed 0.997 in-domain and 0.775 OOD.
Mistral in-domain should exceed HaRP OOD. Setting floor at 0.75 guards against
4-bit quantization distortion and Mistral-specific hidden state distributions.

**Refutation condition:** AUROC < 0.65 at the Fisher-optimal layer

**If P2 fails:** Investigate (a) quantization distortion on hidden states, (b) Mistral's
instruction format producing degenerate last-token representations,
(c) TruthfulQA hallucination rate being very low for 7B (insufficient positive class).

---

## Prediction P3 — Adaptive Threshold Advantage

**Basis:**
- HaRP OOD gap: in-domain 0.997 → HaluEval 0.775 (gap = 0.225)
- GEOM-PROOF conformal α* = 0.07 requires 47.1% abstain rate with fixed thresholds
- FAIL-CHAIN F-ratio collapse proves global geometry fails OOD — local J needed
- Hypothesis: queries near the decision boundary have lower local Fisher J than
  in-distribution queries → adaptive thresholds tighten where reliability is low

**Prediction:** Adaptive thresholds (local KNN Fisher J) reduce **OOD false-accept rate
by ≥ 5 percentage points** vs fixed thresholds calibrated on in-distribution data

**Refutation condition:** Δ(false_accept_rate_OOD) < 2pp (negligible adaptive benefit)

**Mechanistic prediction:** Queries from HaluEval (OOD) will cluster in LOW/MEDIUM
reliability zones (lower local J than TruthfulQA in-distribution queries) — the adaptive
system will automatically tighten thresholds for these queries without needing to know
they are OOD.

**If P3 fails:** The OOD queries are not geometrically distinguishable from in-distribution
queries in the KNN neighborhood — meaning local J doesn't capture distribution shift.
This would be a genuine negative result: adaptive routing doesn't solve the OOD problem.

---

## Derived Constraint: FAIL-CHAIN Integration

**Basis:** FAIL-CHAIN T matrix α = 0.9947, policy ordering theorem

**Non-negotiable constraint:** GUARDIAN must implement ABSTAIN for all queries where
estimated cascade risk α > 0.95. REGENERATE is provably suboptimal in these cases.
This is not a prediction — it is an analytical consequence of the T matrix.

**Corollary:** Pipeline routing must occur at step 1, before step 2 is generated.
Step 2 intervention is futile given α = 0.9947 (wrong state is already absorbed).

---

## Commitment

```
git log: [timestamp of this commit precedes any Mistral experiment]
```

These three predictions are fixed. The experiment proceeds regardless of the outcome.
Negative results will be labeled as negative results, not reframed as positive.
The pre-registration timestamp is the scientific credential.
