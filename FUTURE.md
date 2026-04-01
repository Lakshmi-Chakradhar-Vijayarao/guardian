# GUARDIAN — Future Work

**Status:** Documented research directions. Not in scope for the current paper.
Each item is a standalone publishable contribution or a well-defined extension.
Filed here so they are citable and reproducible if pursued.

---

## Near-Term (no new GPU required beyond current infrastructure)

### F1 — α Scaling Law (FAIL-CHAIN OT-4)

**What:** Measure α (cascade absorption rate) for a third model — LLaMA-3 8B — using
the same Kaggle T4 extraction pipeline. Plot α vs. log₁₀(params) for three models:
Qwen 2.5 3B (α=0.9947), Mistral 7B (measured in Exp 05), LLaMA-3 8B (new run).

**Why it matters:** First empirical scaling law on cascade absorption. If α decreases
with scale, larger models are better at pipeline error recovery. If α does NOT decrease,
that is a critical safety finding: no amount of scaling solves cascade reliability.

**Cost:** 1 Kaggle GPU run (~$15), 1 week analysis. Analysis code reuses FAIL-CHAIN pipeline.

**Venue:** EMNLP/ACL Findings standalone paper, or Section 6.2 extension in GUARDIAN main track.

---

### F2 — Formal OOD Coverage via Weighted Conformal Prediction

**What:** Apply Tibshirani et al. (2019) "Conformal Prediction Under Covariate Shift"
using local Fisher J as the covariate-shift weight function. Queries with high local J
(close to training distribution) get weight ≈ 1 (standard conformal guarantee). Queries
with low local J (OOD) get upweighted nonconformity scores. This extends the α*=0.07
coverage guarantee from TruthfulQA to HaluEval (OOD).

**Why it matters:** GUARDIAN's biggest theoretical gap. Transforms the OOD claim from
empirical observation to formal guarantee. No new experiments needed — purely theoretical
derivation + validation on existing results.

**Key reference:** Tibshirani, Barber, Candès, Ramdas. "Conformal Prediction Under
Covariate Shift." NeurIPS 2019.

**Venue:** Theoretical extension section in GUARDIAN ICLR main track version.

---

### F3 — Per-Zone Conformal Calibration (Already Implemented in Exp 03)

**What:** Exp 03 already measures whether hand-tuned zone thresholds achieve α*=0.07
in each zone. If any zone fails, replace hand-tuned values with conformal-calibrated
thresholds from `per_zone_calibration` in `adaptive_vs_fixed.json`.

**Action required:** After Exp 03 runs, check `any_zone_threshold_invalid`. If true,
update `ZONE_THRESHOLDS` in `src/adaptive_policy.py` with calibrated values and re-run
Exp 04/05/06 with updated thresholds.

---

## Medium-Term (one additional experiment or model)

### F4 — Token-Level Local Fisher J (Hallucination Localization)

**What:** GUARDIAN currently classifies whole responses. Modify the hook in
`src/model_loader.py` to capture hidden states at every generated token position
(not just the last). At each token, compute local Fisher J using the layer-l* FAISS index.
Token positions with low local J are hallucination sites — produce a per-span
reliability heatmap rather than a binary response-level decision.

**Why it matters:** The entire probe/detection literature is sequence-level. Token-level
localization with local Fisher J has no prior work. Actionable output: "this specific
phrase is the hallucinated part."

**What you need:** Modify `generate_and_extract()` to retain all-token hidden states
(current: last-token only). Storage increases from [32, 4096] to [32, T, 4096] per sample
where T = generation length. On T4 with 100-token max, this is ~13× more storage.

**Venue:** Standalone ACL/EMNLP paper on hallucination localization.

---

### F5 — RLHF vs. Base Model T-Matrix Comparison

**What:** Measure the T-matrix for Mistral 7B Base (non-instruction-tuned) and compare
α_base vs. α_instruct. Hypothesis: RLHF fine-tuning increases α because reward training
reinforces confident, fluent, coherent output — making the model more resistant to
correcting errors in pipeline steps.

**Why it matters:** If confirmed (α_RLHF > α_base), this is a direct empirical finding
that alignment training may worsen cascade reliability — a safety-relevant result that
no existing alignment paper has studied through a T-matrix lens.

**Cost:** 1 Kaggle GPU run (Mistral 7B Base, same extraction pipeline).

**Venue:** Safety-focused workshop (SaTML, TrustNLP) or as Section 6.2 in a FAIL-CHAIN
extended paper.

---

### F6 — Local Fisher J for RAG Retrieval Quality

**What:** In retrieval-augmented generation (RAG), use local Fisher J at l* to signal
whether retrieved documents actually grounded the model. Hypothesis: when retrieval
provides relevant context, the model's hidden states at answer-generation layers fall
into high-J regions (near the "correct" training cluster). Poor retrieval pushes
hidden states into low-J regions.

**Why it matters:** All RAG quality signals currently use output-level metrics (ROUGE,
faithfulness scores) or retrieval-level metrics (BM25, cosine similarity). Local Fisher J
from hidden states is a novel internal signal orthogonal to both.

**Dataset:** Natural Questions + Wikipedia (standard RAG benchmark, freely available).

**Venue:** EMNLP RAG workshop, or EMNLP main track.

---

## Long-Term (significant compute or collaboration required)

### F7 — Cross-Layer Fisher Trajectory as Hallucination Type Classifier

**What:** Track how local Fisher J evolves across all 32 layers for each query.
The trajectory shape encodes hallucination type:
- Monotonic rise then collapse → committed factual error (model built a wrong claim)
- Uniformly low → reasoning failure (no factual anchor at any layer)
- Late plateau at wrong value → overconfident hallucination (RLHF reward captured)

This is a hallucination *type* classifier, not just a detector — different types
warrant different interventions (retrieval, CoT, calibration recalibration).

**Venue:** NeurIPS main track (novel mechanistic + practical contribution).

---

### F8 — Cascade-Aware Fine-Tuning: Minimizing α as Training Objective

**What:** Add a regularization term to fine-tuning that penalizes the model when a
step-1 error is absorbed at step-2 (wrong_s1 → wrong_s2 transitions). Push the model
toward error-recovery trajectories. Direct training-time intervention motivated by the
T-matrix.

**Why it matters:** GUARDIAN currently governs at inference time. If α could be reduced
at training time, the cascade failure problem is addressed at its root.

**Cost:** Requires A100 or H100. Not feasible on Kaggle free tier.

**Venue:** ICLR or NeurIPS main track (safety + training dynamics).

---

### F9 — Dynamic FAISS Index: Online Reliability Adaptation

**What:** Current GUARDIAN uses a static FAISS index. In production, queries drift
over time. When ACCEPT decisions accumulate with high confidence (high local J), add
them to the index (semi-supervised expansion). Trigger a reliability alert when a
cluster of low-J queries appears — distribution shift is detectable before hallucinations
show up in outputs.

**Why it matters:** Transforms GUARDIAN from a static filter into an adaptive monitoring
system. Runtime index updates are ~1ms per entry with FAISS's add() method.

**Venue:** Production engineering + MLSys paper, or a SysML workshop.

---

## Citation Priority if Pursued

If any of these directions are pursued, the following papers must be read first:

| Direction | Essential reading |
|---|---|
| F1 (α scaling) | Kaplan et al. 2020 (scaling laws), Hoffmann et al. 2022 (Chinchilla) |
| F2 (weighted conformal) | Tibshirani et al. 2019 (covariate shift conformal) |
| F4 (token-level) | ITI (Li et al. NeurIPS 2023), token attribution methods |
| F5 (RLHF vs base) | Ouyang et al. 2022 (InstructGPT), Bai et al. 2022 (RLHF) |
| F6 (RAG quality) | Lewis et al. 2020 (RAG paper), Es et al. 2023 (RAGAS) |
| F8 (cascade fine-tuning) | Ziegler et al. 2019 (RLHF), contrastive decoding literature |
