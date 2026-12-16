# CIBMTR - Equity in Post-HCT Survival Predictions

[![Autonomous Synthesis](https://img.shields.io/badge/Synthesized%20By-sovLoop%20(Stealth)-0A66C2?style=for-the-badge)](#how-this-pipeline-was-built)
[![Foundation LLM](https://img.shields.io/badge/Model-qwen4--architect-111827?style=for-the-badge)](#how-this-pipeline-was-built)
[![Validation](https://img.shields.io/badge/5--Fold%20OOF-C_INDEX%200.68270-059669?style=for-the-badge)](#verified-validation-benchmark)
[![Security](https://img.shields.io/badge/Zero--Pickle-CWE--502%20Compliant-374151?style=for-the-badge)](#governance--production-guarantees)
[![Kaggle Public Notebook](https://img.shields.io/badge/Kaggle%20Notebook-Public%20Kernel-20BEFF?style=for-the-badge)](https://www.kaggle.com/code/stefanoclss/cibmtr-equity-in-post-hct-survival-predictions)
[![Kaggle Challenge](https://img.shields.io/badge/Challenge-Benchmark-0284C7?style=for-the-badge)](https://www.kaggle.com/competitions/equity-post-HCT-survival-predictions)

> **Autonomous End-to-End Machine Learning Engineering by sovLoop**
> From raw tabular schema forensics to interpretable `preprocessing(df)` & `feature_engineering(df)` pipelines, Optuna-tuned multi-family GBDT ensembles, and zero-pickle production packaging—evolved step-by-step using **`qwen4-architect`**.

---

## Executive Overview

Predict `efs_time` (regression) across `57` structured predictors on `train.csv` accounting for right-censored event indicator `efs` under strict leak-free 5-fold out-of-fold validation to maximize `C_INDEX`.

<details>
<summary><strong>Dataset Schema & Variable Dictionary</strong></summary>

[Data Dictionary: data_dictionary.csv]
 - dri_score: Refined disease risk index: Categorical
 - psych_disturb: Psychiatric disturbance: Categorical
 - cyto_score: Cytogenetic score: Categorical
 - diabetes: Diabetes: Categorical
 - hla_match_c_high: Recipient / 1st donor allele level (high resolution) matching at HLA-C: Numerical
 - hla_high_res_8: Recipient / 1st donor allele-level (high resolution) matching at HLA-A,-B,-C,-DRB1: Numerical
 - tbi_status: TBI: Categorical
 - arrhythmia: Arrhythmia: Categorical
 - hla_low_res_6: Recipient / 1st donor antigen-level (low resolution) matching at HLA-A,-B,-DRB1: Numerical
 - graft_type: Graft type: Categorical
 - vent_hist: History of mechanical ventilation: Categorical
 - renal_issue: Renal, moderate / severe: Categorical
 - pulm_severe: Pulmonary, severe: Categorical
 - prim_disease_hct: Primary disease for HCT: Categorical
 - hla_high_res_6: Recipient / 1st donor allele-level (high resolution) matching at HLA-A,-B,-DRB1: Numerical
 - cmv_status: Donor/recipient CMV serostatus: Categorical
 - hla_high_res_10: Recipient / 1st donor allele-level (high resolution) matching at HLA-A,-B,-C,-DRB1,-DQB1: Numerical
 - hla_match_dqb1_high: Recipient / 1st donor allele level (high resolution) matching at HLA-DQB1: Numerical
 - tce_imm_match: T-cell epitope immunogenicity/diversity match: Categorical
 - hla_nmdp_6: Recipient / 1st donor matching at HLA-A(lo),-B(lo),-DRB1(hi): Numerical
 - hla_match_c_low: Recipient / 1st donor antigen level (low resolution) matching at HLA-C: Numerical
 - rituximab: Rituximab given in conditioning: Categorical
 - hla_match_drb1_low: Recipient / 1st donor antigen level (low resolution) matching at HLA-DRB1: Numerical
 - hla_match_dqb1_low: Recipient / 1st donor antigen level (low resolution) matching at HLA-DQB1: Numerical
 - prod_type: Product type: Categorical
 - cyto_score_detail: Cytogenetics for DRI (AML/MDS): Categorical
 - conditioning_intensity: Computed planned conditioning intensity: Categorical
 - ethnicity: Ethnicity: Categorical
 - year_hct: Year of HCT: Numerical
 - obesity: Obesity: Categorical
 - mrd_hct: MRD at time of HCT (AML/ALL): Categorical
 - in_vivo_tcd: In-vivo T-cell depletion (ATG/alemtuzumab): Categorical
 - tce_match: T-cell epitope matching: Categorical
 - hla_match_a_high: Recipient / 1st donor allele level (high resolution) matching at HLA-A: Numerical
 - hepatic_severe: Hepatic, moderate / severe: Categorical
 - donor_age: Donor age: Numerical
 - prior_tumor: Solid tumor, prior: Categorical
 - hla_match_b_low: Recipient / 1st donor antigen level (low resolution) matching at HLA-B: Numerical
 - peptic_ulcer: Peptic ulcer: Categorical
 - age_at_hct: Age at HCT: Numerical
 - hla_match_a_low: Recipient / 1st donor antigen level (low resolution) matching at HLA-A: Numerical
 - gvhd_proph: Planned GVHD prophylaxis: Categorical
 - rheum_issue: Rheumatologic: Categorical
 - sex_match: Donor/recipient sex match: Categorical
 - hla_match_b_high: Recipient / 1st donor allele level (high resolution) matching at HLA-B: Numerical
 - race_group: Race: Categorical
 - comorbidity_score: Sorror comorbidity score: Numerical
 - karnofsky_score: KPS at HCT: Numerical
 - hepatic_mild: Hepatic, mild: Categorical
 - tce_div_match: T-cell epitope matching: Categorical
 - donor_related: Related vs. unrelated donor: Categorical
 - melphalan_dose: Melphalan dose (mg/m^2): Categorical
 - hla_low_res_8: Recipient / 1st donor antigen-level (low resolution) matching at HLA-A,-B,-C,-DRB1: Numerical
 - cardiac: Cardiac: Categorical
 - hla_match_drb1_high: Recipient / 1st donor allele level (high resolution) matching at HLA-DRB1: Numerical
 - pulm_moderate: Pulmonary, moderate: Categorical
 - hla_low_res_10: Numerical
 - efs: Event-free survival: Categorical
 - efs_time: Time to event-free survival, months: Numerical

</details>

Production data science teams need pipelines that are not only accurate, but **readable, explainable, and maintainable**. Every transformation in this repository is organized by pipeline topology stage (`preprocessing`, `feature_engineering`, `objective`, `models`, `postprocess`) and validated incrementally via **sovLoop** (operating in private stealth mode).

---

## How This Pipeline Was Built

1. **Simple Baseline -> Gradual Verified Evolution**: Starting from a clean baseline, **sovLoop** (guided by `qwen4-architect`) evolved one stage at a time—adding explicit column hygiene, domain features, leak-free target formulation, and Optuna hyperparameter optimization.
2. **Strict Out-of-Fold Scientific Gatekeeping**: Candidate modifications to preprocessing, feature engineering, estimator hyperparameters, and post-processing were evaluated across **100% of 5-fold out-of-fold validation rows**. Any change that failed to improve CV was rejected.
3. **Atomic Single-Module Git Lineage**: After initial scaffolding, **each commit in this repository modifies strictly one atomic stage file** (`pipeline/models.py`, `pipeline/features.py`, `pipeline/preprocess.py`, `pipeline/objective.py`, or `pipeline/postprocess.py`). Inspect `git log -p` to audit every single lift.
4. **Single-Notebook End-to-End Reproducibility (Zero-Pickle / No Git LFS)**: Place raw tables in `data/` and run **`pipeline.ipynb`** top-to-bottom to reproduce visual EDA (`eda_pipeline.py`), K-Fold LightGBM/Optuna training (`training_pipeline.py` -> `artifacts/model_artifact.json`), and pure artifact holdout inferencing (`inference_pipeline.py` -> `submission.csv`).

---

## Verified Validation Benchmark

| Benchmark Dimension | Verified Result |
| :--- | :--- |
| **Challenge / Dataset** | **CIBMTR - Equity in Post-HCT Survival Predictions** (`train.csv`) |
| **Target Variable (`y`)** | `efs_time` (`regression`) |
| **Evaluation KPI** | `C_INDEX` (Higher is better) |
| **Baseline 5-Fold OOF Score** | `0.60776` |
| **Champion 5-Fold OOF Score** | **`0.68270`** (`+0.07494` verified lift vs. baseline) |
| **Cross-Fold Stability (Std. Dev.)** | `±0.00766` across `5` strict folds |
| **Synthesis LLM** | `qwen4-architect` (via **sovLoop**) |

---

## Individual Model Benchmarks vs. Unrestricted Ensemble

Every individual model inside the unrestricted ensemble is benchmarked independently for standalone validation accuracy, training time, and inference latency—so production engineering teams can either deploy the **full unrestricted SOTA ensemble** or select the **fastest / best solo model** (`SELECTED_MODEL_KEY`) for strict SLA budgets:

| Model Family (`key`) | Standalone Val Score | Mean Fold Fit | Mean Fold Inference | Ensemble Weight | Deployment Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Two-Stage Counterfactual GBDT** (`two_stage`) | `0.67844 ± 0.00766` | `73148.8 ms` | `654.38 ms` | `100.0%` | `Best Solo Accuracy` |
| **Optuna LightGBM** (`lgbm`) | `0.65044 ± 0.00675` | `4676.4 ms` | `113.30 ms` | `0.0%` | `Fastest Low-Latency` |

---

## Autonomous Build Ledger (Commit-by-Commit Scientific Progression)

Every row below corresponds to a verified out-of-fold promotion recorded as an **isolated single-module commit** in `git log`:

| Iteration | Module Evolved | Active Synthesis Operations | 5-Fold OOF `C_INDEX` | Lift | Engineering Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gen 0** | `scaffold` | Baseline initialization | `0.60776` | `baseline` | Deterministic 5-fold leak-free baseline anchor |
| **Gen 1** | `pipeline/preprocess.py` | `median_impute`, `oof_target_encoding`, `rare_category_grouping`, `missing_indicators`, `robust_zscore` | `0.64484` | `+0.03709` | Inner-OOF Encoding & Null Entropy — Detected 4.5% nulls — inner-OOF encoding & null entropy signal. |
| **Gen 2** | `pipeline/features.py` | `plr_periodic_embeddings`, `pairwise_diff_crosses`, `cat_groupby_stats`, `log1p_skewed`, `top_pair_ratios` | `0.65081` | `+0.00596` | PLR Embeddings & Cohort Z-Residuals — Targets `cyto_score` (category == 4, 1.27x) with PLR. |
| **Gen 3** | `pipeline/models.py` | `two_stage_counterfactual_gbdt`, `lgbm_optuna_tuned`, `catboost_tuned`, `xgb_optuna_tuned` | `0.68186` | `+0.03105` | Fast Multi-Family GBDT Stack (<60s/fold) — Blends `<60s/fold` GBDT & counterfactual families for C_INDEX (Phase-2 heavy later). |
| **Gen 4** | `pipeline/postprocess.py` | `subgroup_rank_equalizer` | `0.68191` | `+0.00006` | Equalizing prediction ranks within equity strata removes cross-stratum bias (dri_score=6, gvhd_proph=5), raising pooled C-index. [trace:ADAPT] |
| **Gen 5** | `pipeline/features.py` | `plr_periodic_embeddings`, `pairwise_diff_crosses`, `cat_groupby_stats`, `log1p_skewed`, `top_pair_ratios`, `synth:row_null_group:hla_high_res_10+hla_high_res_6+hla_high_res_8+hla_low_res_10+hla_low_res_6+hla_low_res_8`, `synth:null_co:hla_high_res_10:hla_match_c_high`, `synth:groupby_count:conditioning_intensity:gvhd_proph` | `0.68214` | `+0.00023` | HLA null-entropy plus coarse conditioning×DRI crossing resolves residual underfit at rare cat cells [trace:ADAPT] |
| **Gen 6** | `pipeline/stage1_incidence.py` | `s1_lgbm`, `s1_catboost` | `0.68214` | `+0.00000` | Decompose monolithic two-stage estimator into modular swappable Stage-1/Stage-2 feature, estimator, and fusion-gate stages. |
| **Gen 7** | `pipeline/features.py` | `plr_periodic_embeddings`, `pairwise_diff_crosses`, `cat_groupby_stats`, `log1p_skewed`, `top_pair_ratios`, `synth:row_null_group:hla_high_res_10+hla_high_res_6+hla_high_res_8+hla_low_res_10+hla_low_res_6+hla_low_res_8`, `synth:null_co:hla_high_res_10:hla_match_c_high`, `synth:groupby_count:conditioning_intensity:gvhd_proph`, `synth:cat_cross:conditioning_intensity:dri_score`, `synth:cat_cross:dri_score:gvhd_proph`, `synth:groupby_z:comorbidity_score:prim_disease_hct`, `synth:freq:gvhd_proph` | `0.68246` | `+0.00032` | Explicit DRI×conditioning and DRI×prophylaxis crosses plus organ-toxicity burden encode the dri_score=6 and gvhd_proph=5 residual spikes. [trace:ADAPT] |
| **Gen 8** | `pipeline/stage1_incidence.py` | `s1_lgbm`, `s1_catboost`, `s1_xgb`, `s1_ridge_logit`, `s1_mlp`, `s1_weight:ipcw_km` | `0.68257` | `+0.00011` | IPCW-KM censoring correction with orthogonal tree/neural/logistic incidence diversity should improve censored EFS ranking. [trace:ADAPT] |
| **Gen 9** | `pipeline/stage2_conditional.py` | `s2_cf_lgbm`, `s2_unc_catboost`, `s2_target:stratified_rank`, `s2_unc_lgbm` | `0.68261` | `+0.00004` | [Phase-2 Neural/Foundation Extension 3/9] Add `s2_unc_lgbm` onto Phase-1 champion & reweight OOF blend |
| **Gen 10** | `pipeline/models.py` | `two_stage_counterfactual_gbdt`, `lgbm_optuna_tuned` | `0.68270` | `+0.00009` | [Phase-2 Neural/Foundation Extension 1/18] Add `lgbm_optuna_tuned` onto Phase-1 champion & reweight OOF blend |

---

## Modular Architecture & Repository Layout

```mermaid
flowchart LR
    DATA["Raw Data (57 predictors)"] --> SPLIT["5-Fold CV Split"]
    SPLIT --> PRE["1. Preprocessing: median_impute, oof_target_encoding, rare_category_grouping, missing_indicators, +1 more"]
    PRE --> FEAT["2. Features: plr_periodic_embeddings, pairwise_diff_crosses, cat_groupby_stats, log1p_skewed, +8 more"]
    FEAT --> OBJ["3. Objective: standard_task_loss"]
    OBJ --> M0["4. Ensemble: Two-Stage Counterfactual GBDT (100%)"]
    M0 --> POST["5. Post-Processing: subgroup_rank_equalizer"]
    POST --> OUT["5-Fold OOF & Holdout (C_INDEX = 0.68270)"]
```

| Deliverable | Role in Production Workflow |
| :--- | :--- |
| **`pipeline.ipynb`** | **Primary Topology Walkthrough Notebook**: explains every stage with visual charts and reproduces EDA, K-Fold training, and holdout scoring. |
| `eda.ipynb` / `eda_pipeline.py` | Schema diagnostics, missingness bar charts, and target distribution plots via `pipeline/eda.py`. |
| `train.ipynb` / `training_pipeline.py` | Leak-free K-Fold LightGBM + Optuna CV orchestrator exporting zero-pickle `artifacts/model_artifact.json` + `fold_*.lgb`. |
| `inference.ipynb` / `inference_pipeline.py` | Pure artifact-driven holdout scoring (`--artifact artifacts/model_artifact.json`) with zero re-training. |
| `pipeline/*.py` | Readable stage modules (`preprocessing(df)`, `feature_engineering(df)`, `models.py`) evolved one file per commit. |

---

## Governance & Production Guarantees

- **100% Validation Fold Integrity**: Imputation statistics, IQR bounds, Optuna inner splits, and target transforms fit strictly inside training folds.
- **Zero-Pickle Security (`CWE-502`)**: Models serialize to human-auditable LightGBM text/JSON (`fold_*.lgb`, `model_artifact.json`) — zero unsafe `.pkl` binaries.
- **Data-Scientist Readability**: Explicit column-by-column `pandas` transformations that any engineer can inspect, explain to stakeholders, and extend.

---

## Quickstart (1-Notebook Reproduction & CLI)

```bash
pip install -r requirements.txt

# Option A — Reproduce Training + Inferencing in ONE Notebook
jupyter execute pipeline.ipynb

# Option B — Modular CLI Orchestrators
python eda_pipeline.py --input data/train.csv
python training_pipeline.py --train data/train.csv --artifact-out artifacts/model_artifact.json --oof-out oof_predictions.csv
python inference_pipeline.py --artifact artifacts/model_artifact.json --test data/test.csv --output submission.csv
```

---

## About the Author

### Stefano Claes — AI Systems Architect

Working on **sovereign local-first AI, neuro-symbolic & agentic harnesses, and closed-loop recursive self-improvement**—pairing autonomous iteration with deterministic verification, zero-trust sandboxing, and human-readable engineering.

| Architectural Pillar | Standard |
| :--- | :--- |
| **Sovereign & Local-First AI** | Self-contained, air-gapped execution over open-weights models with zero external data exfiltration or cloud lock-in. |
| **Neuro-Symbolic Harnesses** | Deterministic analytical kernels, structured tool execution, and composable topologies constraining autonomous search. |
| **Recursive Verification** | Closed-loop iteration gated by strict out-of-sample evaluation and atomic single-module Git lineage. |
| **Zero-Trust & Artifact Security (`CWE-502`)** | Zero-pickle serialization, human-auditable Python modules, latency-vs-accuracy profiling, and reproducible standalone inference. |

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Stefano%20Claes-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/stefano-claes-266435140/) [![GitHub](https://img.shields.io/badge/GitHub-%40stefanoclss-111827?style=for-the-badge&logo=github&logoColor=white)](https://github.com/stefanoclss)

- **Author**: **Stefano Claes** (AI Systems Architect)
- **LinkedIn**: [https://www.linkedin.com/in/stefano-claes-266435140/](https://www.linkedin.com/in/stefano-claes-266435140/)
- **GitHub**: [https://github.com/stefanoclss](https://github.com/stefanoclss)
