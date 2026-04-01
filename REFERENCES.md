# References — GUARDIAN

*Papers cited or directly compared against in this project.*

---

## Direct Competitors (Hidden-State Hallucination Detection)

**[1] Azaria & Mitchell — The Internal State of an LLM Knows When It's Lying (SAPLMA)**
Amos Azaria, Tom Mitchell.
*EMNLP Findings*, 2023.
> Global linear probe baseline. Our local Fisher J (AUROC 0.804) vs. SAPLMA global probe — we improve via locality, not model change.

**[2] Chen et al. — INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection (INSIDE)**
Chao Chen, Kai Liu, Ze Chen, Yi Gu, et al.
*ICLR*, 2024.
> Global eigenvalue-based detector. Most-cited direct competitor. INSIDE uses global covariance; we use per-query KNN neighborhoods.

**[3] Kossen, Farquhar et al. — Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs (SEPs)**
Jannik Kossen, Jiatong Han, Muhammed Razzak, Lisa Schut, et al.
*ICML*, 2024.
> Probes trained to predict semantic entropy from single-pass hidden states with OOD robustness. Best current uncertainty method — our primary OOD comparison target.

**[4] Sriramanan et al. — LLM-Check: Investigating Detection of Hallucinations in Large Language Models (LLM-Check)**
Gaurav Sriramanan, Darshan Patil, Ravi Ghosh, et al.
*NeurIPS*, 2024.
> Attention-map eigenstructures post-generation. Post-generation (output required); our method routes before output.

**[5] Du et al. — HaloScope: Probing for Hallucinations in Large Vision-Language Models (HaloScope)**
Yijun Du, Jingyi Zhang, et al.
*NeurIPS 2024 Spotlight*.
> SVD hallucination subspace projection with unlabeled training. Scale-dependent (works at 7B+, fails at GPT-2 — shown in MECH-INT).

**[6] Manakul et al. — SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection**
Potsawee Manakul, Amos Azaria, Mark Gales.
*EMNLP*, 2023.
> Multi-sample output consistency. Output-level baseline — requires multiple generations, no hidden states.

**[7] Li et al. — Inference-Time Intervention: Eliciting Truthful Answers from a Language Model (ITI)**
Kenneth Li, Oam Patel, Fernanda Viégas, Hanspeter Pfister, Martin Wattenberg.
*NeurIPS*, 2023.
> Head-sweep method for truthfulness. Closest to our Fisher layer search — we generalize via separability, not head importance.

---

## KNN & Local Geometry Methods

**[8] Sun et al. — Out-of-Distribution Detection with Deep Nearest Neighbors**
Yiyou Sun, Yifei Ming, Xiaojin Zhu, Yixuan Li.
*ICML*, 2022.
> KNN distance (k-th neighbor distance) for OOD detection in image models. Methodological ancestor — we use Fisher J over the neighborhood, not raw distance.

**[9] Papernot & McDaniel — Deep k-Nearest Neighbors: Towards Confident, Interpretable and Robust Deep Learning (DkNN)**
Nicolas Papernot, Patrick McDaniel.
*arXiv:1803.04765*, 2018.
> KNN label agreement across DNN layers for confidence in image classification. Conceptual precursor to our per-query reliability estimation.

**[10] Yoo et al. — kNN-UE: k-Nearest Neighbors Uncertainty Estimation for NLP**
*arXiv*, 2024.
> Neighbor label ratios for NLP uncertainty. Does not use Fisher separability — our key distinction.

---

## Selective Prediction & Abstention

**[11] Geifman & El-Yaniv — Selective Prediction in Deep Neural Networks**
Yonatan Geifman, Ran El-Yaniv.
*NeurIPS*, 2017.
> AUARC metric and abstention theory. Theoretical foundation for our 3-zone routing policy.

**[12] Geifman & El-Yaniv — SelectiveNet: A Deep Neural Network with an Integrated Reject Option**
Yonatan Geifman, Ran El-Yaniv.
*ICML*, 2019.
> Fixed global threshold selective prediction integrated into training. We generalize to adaptive, geometry-conditioned thresholds at inference.

**[13] Abbasi-Yadkori et al. — Conformal Abstention for LLMs**
*NeurIPS*, 2024.
> Single globally-calibrated conformal threshold requiring multiple generation samples. We use a single forward pass + local geometry.

**[14] Wen et al. — Know Your Limits: A Survey of Abstention in Large Language Models**
*TACL*, 2025.
> Comprehensive survey confirming geometry-conditioned abstention with local Fisher J is novel in the literature.

---

## Conformal Prediction

**[15] Tibshirani et al. — Conformal Prediction Under Covariate Shift**
Ryan J. Tibshirani, Rina Foygel Barber, Emmanuel Candes, Aaditya Ramdas.
*NeurIPS*, 2019.
> Conformal under distribution shift. Our α* = 0.07 guarantee is in-distribution only — this paper is the future-work anchor for OOD coverage extension.

**[16] Angelopoulos & Bates — A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification**
Anastasios N. Angelopoulos, Stephen Bates.
*arXiv:2107.07511*, 2022.
> Conformal prediction theory underpinning our α* guarantee derivation.

---

## OOD Failure of Representation Detectors

**[17] Yin et al. — Representation-Based Hallucination Detectors Fail Under Distribution Shift**
*arXiv:2509.19372*, 2025.
> Shows global representation-based detectors degrade OOD. Primary motivation for local Fisher J as the solution.

---

## Local Fisher Discriminant Analysis

**[18] Sugiyama — Local Fisher Discriminant Analysis for Supervised Dimensionality Reduction (LFDA)**
Masashi Sugiyama.
*ICML*, 2006 / *JMLR*, 2007.
> Training-time local Fisher. Our inference-time local J uses KNN neighborhoods without any training — key distinction.

---

## Cascade Failure Background

**[19] Zhang et al. — How Language Models Hallucinate, and Why: The Snowball Effect**
Muru Zhang, Ofir Press, William Merrill, Alisa Liu, Noah A. Smith.
*arXiv:2305.13534*, 2023.
> Hallucination snowball: models double down on initial errors. GUARDIAN's ABSTAIN policy for α > 0.95 queries is the governance response.

**[20] Lanham et al. — Measuring Faithfulness in Chain-of-Thought Reasoning**
Tamera Lanham, Amanda Chen, et al.
*arXiv*, 2023.
> CoT can be unfaithful — motivates geometry check independent of reasoning trace.

---

## Calibration

**[21] Guo et al. — On Calibration of Modern Neural Networks**
Chuan Guo, Geoff Pleiss, Yu Sun, Kilian Q. Weinberger.
*ICML*, 2017.
> ECE metric definition and calibration methods. Used for our ECE reporting across routing zones.

---

## Infrastructure

**[22] Johnson et al. — Billion-Scale Similarity Search with GPUs (FAISS)**
Jeff Johnson, Matthijs Douze, Hervé Jégou.
*IEEE TPAMI*, 2019.
> FAISS library used for k=50 KNN neighborhoods. Our 0.77 ms routing latency is enabled by FAISS IVF indexing.

---

## Datasets

**[23] Lin et al. — TruthfulQA: Measuring How Models Mimic Human Falsehoods**
Stephanie Lin, Jacob Hilton, Owain Evans.
*ACL*, 2022.
> Primary dataset. 700 samples used for training, calibration, and in-distribution evaluation.

**[24] Li et al. — HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models**
Junyi Li, Xiaoxue Cheng, Wayne Xin Zhao, Jian-Yun Nie, Ji-Rong Wen.
*EMNLP*, 2023.
> OOD evaluation dataset. 700 samples. GUARDIAN routes 67.3% of HaluEval queries into LOW reliability zone vs. 38.7% in-distribution.

**[25] Kadavath et al. — Language Models (Mostly) Know What They Know**
Saurav Kadavath, Tom Conerly, Amanda Askell, et al. (Anthropic)
*arXiv*, 2022.
> "Models know what they know" — geometric basis for internal reliability signals. Motivates hidden-state approach over output-only confidence.

---

*Total: 25 references*
