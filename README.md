# MedPhishGuard: Explainable and Lightweight Multimodal Phishing Detection for Healthcare IoT

Reproducible implementation, synthetic multimodal dataset generators (`STANDARD` and `HARD_REALISTIC`), GPU-accelerated Colab/Kaggle notebooks (`v3`, `v4`, and `v5`), real-world **PhiUSIIL** validation, automated leakage auditing, learning-curve diagnostics, and isolated ONNX edge deployment profiling for **MedPhishGuard** (see [`MedPhishGuard.pdf`](MedPhishGuard.pdf) and [`main.typ`](main.typ)).

---

## Overview

Healthcare Internet of Things (IoT) ecosystems—including wearable monitors, remote-monitoring gateways, and patient portals—are frequent targets of phishing via fraudulent SMS messages, emails, and cloned login pages. **MedPhishGuard** screens suspicious healthcare notifications and destination pages by fusing three complementary evidence streams:

1. **URL & Notification Text ($U$)**: Encoded via `TextEncoder` (`huawei-noah/TinyBERT_General_4L_312D`, projected to 128-d).
2. **Webpage Screenshot ($V$)**: 224×224 RGB capture encoded via `VisualEncoder` (`MobileNetV2`, projected to 128-d).
3. **Domain-Security Metadata ($M$)**: 14-dimensional feature vector (domain age, HTTPS status, certificate age, free DV flag, redirect count, DNS TTL, SPF/DMARC, reputation score, brand-domain similarity, URL length, subdomain depth, special-character count, raw IP flag, and explicit missingness indicator) encoded via `MetadataEncoder` (MLP: `14 -> 64 -> 128`), with train-only median imputation, `log1p` compression on heavy-tailed columns (`domain_age_days`, `cert_age_days`, `dns_ttl`), and `StandardScaler`.

An **Adaptive Attention-Based Fusion** module (`MedPhishGuard` in [`src/models.py`](src/models.py)) computes per-modality attention scores $e_i = w_i^\top \tanh(W_i F_i + b_i)$ and softmax weights $\alpha_i$, with explicit binary masking (`modality_mask`) so missing modalities are masked out and weights renormalize over available inputs.

For analyst review, MedPhishGuard outputs:
- **Modality attention weights** ($\alpha_U, \alpha_V, \alpha_M$)
- **SHAP attributions** (`shap.TreeExplainer` over engineered URL + metadata features, with native XGBoost `pred_contribs=True` fallback)
- **Grad-CAM visual saliency** over the final convolutional layer of `MobileNetV2`

### System Architecture (Fig. 1)

![MedPhishGuard Multimodal Architecture](figures/fig1_architecture.svg)

*Fig. 1 — Classic IEEE-style architecture diagram ([`figures/fig1_architecture.svg`](figures/fig1_architecture.svg)) generated directly from `results_v5/table10_alert.json` via [`src/generate_figures.py`](src/generate_figures.py). Shows `TinyBERT`, `MobileNetV2`, and the mask-aware `Metadata MLP` feeding adaptive attention fusion (`MPG_02221` weights `[0.30, 0.40, 0.30]`), calibrated scoring (`tau = 0.76`), `Attention` / `SHAP` / `Grad-CAM` explanations, and tiered edge deployment (`x86_64` ONNX Runtime simulation).*

---

## Repository Structure

```text
MedPhishGuard/
├── MedPhishGuard.pdf                        # Compiled 11-page IEEE manuscript PDF (4 full-width figures)
├── main.typ                                 # Typst manuscript synced to v5 (+ Figs. 1–4 & v1->v5 diagnostics)
├── references.bib                           # BibTeX references (IEEE style)
├── README.md                                # Project documentation, visual results & v1 -> v5 history
├── .gitignore                               # Excludes large local archives (e.g., *.zip > 100 MB)
├── MedPhishGuard_GPU_Kaggle_Colab.ipynb     # v3 GPU notebook (STANDARD 2,800)
├── MedPhishGuard_v4_GPU_Kaggle_Colab.ipynb  # v4 GPU notebook (HARD_REALISTIC + PhiUSIIL)
├── MedPhishGuard_v5_GPU_Kaggle_Colab.ipynb  # v5 GPU notebook (latest: dedup + audit + crops + early stop)
├── figures/                                 # Publication-ready vector SVG figures embedded in main.typ & README
│   ├── fig1_architecture.svg                # Classic IEEE TikZ-style architecture diagram (Fig. 1)
│   ├── fig2_learning_curves_v5.svg          # v5 train vs. val BCE & F1 curves, seed 42 (Fig. 2)
│   ├── fig3_attention_weights.svg           # v1 vs. v4/v5 MPG_02221 + v5 dynamic reweighting (Fig. 3)
│   └── fig4_robustness_comparison.svg       # v1 vs. v4 vs. v5 robustness F1 across 6 conditions (Fig. 4)
├── src/                                     # Local Python modules & reproducible figure script
│   ├── generate_figures.py                  # Stdlib SVG generator reading results_v5/, results_v4/ & v1 git data
│   ├── build_dataset.py / config.py         # Dataset generation & centralized training config
│   ├── features.py / models.py              # Preprocessing, augmentation & MedPhishGuard PyTorch modules
│   ├── eval_utils.py / eval_robustness.py   # Threshold selection, BCE, robustness & statistical evaluation
│   ├── run_experiments.py                   # Local multi-seed training & ablation runner
│   ├── profile_edge.py / generate_alert.py  # ONNX Runtime profiling & Table X alert/Grad-CAM generator
├── data/                                    # 2,800 STANDARD samples + screenshots (data_v4/, data_v5/ local)
├── checkpoints/ & results/                  # Saved v3 STANDARD artifacts (incl. tinybert_local/)
├── checkpoints_v4/ & results_v4/            # Saved v4 HARD_REALISTIC artifacts
├── checkpoints_v5/                          # Active v5 HARD_REALISTIC checkpoints (Colab T4)
│   ├── medphishguard_seed42.pt              # Seed-42 v5 MedPhishGuard checkpoint & scaler stats (64.4 MB)
│   ├── xgb_seed42.json                      # Seed-42 v5 XGBoost checkpoint (for SHAP attributions)
│   ├── medphishguard_fp32.onnx              # Exported FP32 ONNX graph (63.88 MB)
│   └── medphishguard_int8.onnx              # Dynamically quantized INT8 ONNX graph (16.42 MB)
└── results_v5/                              # Active v5 HARD_REALISTIC results & diagnostic plots
    ├── tables_6_to_11.md                    # Exported Markdown Tables VI–XI + audit & gap tables
    ├── leakage_audit.json                   # Automated leakage check (0 dup URLs, 0 disallowed hosts)
    ├── overfitting_gap_summary.json         # Best/stopped epoch & train/val F1/BCE gaps (seed 42)
    ├── training_history_seed42.csv          # Per-epoch train vs. val loss/F1 curves
    ├── learning_curves_seed42.png           # Raw Colab BCE & F1 plot (MedPhishGuard vs. Static fusion)
    ├── hparam_tuning_val.csv                # 24-config validation-only hyperparameter tuning log
    ├── table6_per_seed.csv / summary.csv    # Per-seed & mean ± std for Table VI (N = 360)
    ├── table7_per_seed.csv / summary.csv    # Per-seed & mean ± std for Table VII
    ├── statistical_validation.json          # 95% bootstrap CIs, Holm-Bonferroni McNemar & low-FPR tau
    ├── table8_edge_profiling.json           # Isolated subprocess ONNX FP32 & INT8 metrics (Table VIII)
    ├── table9_robustness.csv / .json        # Robustness, chronological shift & Static fusion comparison
    ├── missing_modality_comparison.json     # Missing-modality stress test (MedPhishGuard vs. Static fusion)
    ├── table10_alert.json / gradcam.png     # Measured alert & Grad-CAM overlay for MPG_02221 (Table X)
    └── table11_phiusiil.json                # Real-world PhiUSIIL check (UCI #967, domain-separated N = 602)
```

---

## Setup & Reproduction

### Option 1: Fast GPU Run — `v5` (Latest, Recommended)
1. Upload [`MedPhishGuard_v5_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_v5_GPU_Kaggle_Colab.ipynb) to **Google Colab** (*Runtime → Change runtime type → T4 GPU*) or **Kaggle Notebooks** (*Accelerator → GPU T4 x2*, *Internet → On*).
2. Click **Run All** — automatically enforces URL deduplication & leakage assertions, caches embeddings with crop/affine/blur/JPEG + lexical URL augmentations, logs train-vs-val curves with patience early stopping, runs PhiUSIIL real-world validation, profiles ONNX in an isolated subprocess, and bundles `medphishguard_outputs_v5_hard.zip`.

### Option 2: Regenerate Figures, Rebuild Manuscript PDF, or Run Local Scripts

```powershell
# Regenerate all 4 vector SVG figures from results_v5/, results_v4/, and v1 commit 33ee6f3
.venv\Scripts\python.exe src\generate_figures.py

# Rebuild MedPhishGuard.pdf (11 pages; requires network once to fetch @preview/charged-ieee:0.1.4)
typst compile main.typ MedPhishGuard.pdf

# Local CPU pipeline (Python 3.12 via uv)
.venv\Scripts\python.exe src\build_dataset.py
.venv\Scripts\python.exe src\run_experiments.py
.venv\Scripts\python.exe src\profile_edge.py
.venv\Scripts\python.exe src\eval_robustness.py
.venv\Scripts\python.exe src\generate_alert.py
```

> **Build & Git notes:** On Windows, `typst compile` may emit harmless fallback warnings for `TeX Gyre Termes` and `TeX Gyre Cursor` (not installed by default; PDF compiles cleanly with zero errors). Large export archives (`medphishguard_outputs_v5_hard.zip`, 130.4 MB) exceed GitHub's 100 MB per-file limit and should remain ignored via `.gitignore` (store `.zip` bundles or extra `.onnx`/`.pt` weights in GitHub Releases or Google Drive).

---

## Version History & Changelog

| Version | Date | Environment & Benchmark | Key Changes & Headline Result |
| :--- | :---: | :--- | :--- |
| **`v1` (Baseline)** | 2026-12-19 | Local CPU · `STANDARD` (`2,800`, `N_test=360`) | 3-epoch end-to-end baseline (single `lr=3.5e-4`, unaugmented PNGs, no modality dropout, strict `>` threshold scan from `0.20`). **Failures:** attention collapsed to screenshots (`[0.010, 0.954, 0.036]`), sharpness shortcut dropped `Screenshot manipulation` F1 to `0.6667` (`-30.62 pp`), `URL/text only` dropped to `0.755` F1, `tau` clipped to `0.20`. Trailed `XGBoost` (`0.997`) & `Static fusion` (`0.998`). |
| **`v1.5` (Local Refactor)** | 2026-12-19 | Local CPU · `STANDARD` (`2,800`, `N_test=360`) | Added `src/config.py`, `log1p` metadata compression, capture augmentation, frozen BN stats, differential LRs, cosine schedule. Without aux/entropy anti-collapse losses, attention still collapsed (`[0.022, 0.920, 0.059]`; `0.976 ± 0.008` F1). |
| **`v2` (GPU Anti-Collapse)** | 2026-12-19 | Colab T4 · Compact (`1,920`, `N_test=240`) | First GPU notebook with embedding caching, per-sample modality dropout, shared-classifier aux loss, entropy bonus, `float32`-safe masking, plateau-midpoint `tau`, val tuning. Hit `1.000` clean/screenshot/chrono F1 (`URL/text only` → `0.979`); remaining `-7.34 pp` `URL obfuscation` FP dip & shared Colab RAM (`~2.99 GB`). |
| **`v3` (`STANDARD` Full `2,800`)** | 2026-12-19 | Colab T4 · `STANDARD` (`2,800`, `N_test=360`) | Restored `2,800` split, added class-agnostic lexical URL augmentation + `val_url_obf` tuning and isolated subprocess ONNX profiling. Hit **`1.000 ± 0.000`** across Table VI and **6/6 Table IX conditions** (`Peak RAM: 696.2 / 646.3 MB`). Saved in `checkpoints/` & `results/`. |
| **`v4` (`HARD_REALISTIC` + PhiUSIIL)** | 2026-12-19 | Colab T4 · `HARD_REALISTIC` (`2,800`) + PhiUSIIL (`N=602`) | Added shared ambiguous notification wording, `~20%` benign shorteners, shared SaaS portals, `~90%` HTTPS phishing, `25–30%` missing metadata, compromised older domains, `50%` visual clones, missing-modality stress benchmark, and PhiUSIIL check. `MedPhishGuard` **`0.983 ± 0.007`** F1 beat all baselines (significant vs. RF, TinyBERT, MobileNetV2; `XGBoost` `p_holm=0.0618`, `Static fusion` `p_holm=0.3438`). Saved in `checkpoints_v4/` & `results_v4/`. |
| **`v5` (Current — Audited, Cropped & Early-Stopped)** | 2026-12-20 | Colab T4 · `HARD_REALISTIC` (`2,800`, deduped) + PhiUSIIL (`N=602`) | Added **within-split exact-URL deduplication** (`0` dup URLs), **automated leakage assertions** (`0` brand/domain/url/exact-text/disallowed-host leaks), **random crop + affine shift augmentation** (`N_AUG_VIEWS=4`), **train-vs-val loss/F1 gap curves + patience early stopping**, and **low-FPR precision-constrained `tau` check**. **Result:** **`0.988 ± 0.003`** F1 (`0.993 ± 0.003` Prec, `0.999 ± 0.000` AUC), **beats 5/5 baselines with `p_holm < 0.05`**, `gap_f1 = -0.0022`, `gap_bce = +0.0129`, wins **6/6** Table IX perturbations (up to **`+3.84 pp`**) & **4/4** missing-modality tests (up to **`+7.01 pp`**). Saved in `checkpoints_v5/` & `results_v5/`. |

---

## Headline Results (`v5` `HARD_REALISTIC`, `0` Duplicate URLs)

### Table VI — Overall Detection Performance (Mean ± Std over 3 Seeds, `test N = 360`)

| Model | `v1` F1 | `v4` F1 | `v5` Acc | `v5` Prec | `v5` Rec | **`v5` F1-Score** | **`v5` ROC-AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.948 ± 0.003 | 0.931 ± 0.002 | 0.931 ± 0.002 | 0.905 ± 0.020 | 0.965 ± 0.026 | 0.934 ± 0.002 | 0.990 ± 0.000 |
| XGBoost | 0.997 ± 0.000 | 0.952 ± 0.004 | 0.967 ± 0.003 | 0.960 ± 0.012 | 0.974 ± 0.008 | 0.967 ± 0.002 | 0.996 ± 0.000 |
| TinyBERT | 0.978 ± 0.016 | 0.929 ± 0.003 | 0.923 ± 0.008 | 0.956 ± 0.029 | 0.889 ± 0.039 | 0.920 ± 0.011 | 0.985 ± 0.001 |
| MobileNetV2 | 0.948 ± 0.037 | 0.764 ± 0.008 | 0.750 ± 0.038 | 0.701 ± 0.064 | 0.893 ± 0.063 | 0.782 ± 0.014 | 0.895 ± 0.018 |
| Static fusion | 0.998 ± 0.002 | 0.960 ± 0.007 | 0.965 ± 0.004 | 0.953 ± 0.006 | 0.978 ± 0.006 | 0.965 ± 0.004 | 0.997 ± 0.001 |
| **MedPhishGuard** | **0.989 ± 0.014** | **0.983 ± 0.007** | **0.988 ± 0.003** | **0.993 ± 0.003** | **0.983 ± 0.006** | **0.988 ± 0.003** | **0.999 ± 0.000** |

### Table VII — Ablation Study (`v5`, Mean ± Std over 3 Seeds)

| Configuration | `v1` F1 | `v4` F1 | `v5` Accuracy | `v5` Recall | **`v5` F1-Score** | $\Delta$ vs. Full (`v5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full model | 0.989 ± 0.014 | 0.983 ± 0.007 | **0.988 ± 0.003** | **0.983 ± 0.006** | **0.988 ± 0.003** | Reference |
| Without URL/text | 0.988 ± 0.016 | 0.950 ± 0.003 | 0.931 ± 0.007 | 0.919 ± 0.017 | 0.930 ± 0.008 | `-5.8 pp` |
| Without screenshot | 0.967 ± 0.025 | 0.962 ± 0.005 | 0.968 ± 0.003 | 0.959 ± 0.017 | 0.967 ± 0.004 | `-2.1 pp` |
| Without metadata | 0.978 ± 0.009 | 0.964 ± 0.003 | 0.981 ± 0.003 | 0.972 ± 0.006 | 0.980 ± 0.003 | `-0.8 pp` |
| URL/text only | 0.755 ± 0.076 | 0.905 ± 0.014 | 0.912 ± 0.004 | 0.893 ± 0.055 | 0.910 ± 0.004 | `-7.8 pp` |

### Table VIII — Edge Deployment Profiling (`v5`, Isolated Subprocess ONNX Runtime)

| Measurement | Edge Gateway (FP32, 4t) | Android Device (INT8, 2t) |
| :--- | :---: | :---: |
| Model size (MB) | 63.88 | 16.42 |
| Peak RAM (MB) | **696.1** | **645.9** |
| Model inference latency (ms) | 84.02 | 227.74 |
| End-to-end latency (ms) | 94.23 | 231.92 |
| CPU utilization (%) | 55.5 | 70.9 |
| Energy per inference (J) | 0.4240 *(est.)* | 0.5102 *(est.)* |

### Table IX — Robustness Results & Static Fusion Comparison (`v5`, Seed 42, `tau = 0.76`)

| Test Condition | `v5` Recall | **`v5` MedPhishGuard F1** | `v5` Static Fusion F1 | Gain vs. Static | **`v5` Attention `[U, V, M]`** | `v5` Change vs. Clean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean test samples | 0.9778 | **0.9860** | 0.9617 | `+2.43 pp` | `[0.390, 0.237, 0.373]` | Reference |
| URL obfuscation | 0.9722 | **0.9777** | 0.9393 | **`+3.84 pp`** | `[0.379, 0.239, 0.382]` | `-0.56 pp Rec / -0.83 pp F1` |
| Text modification | 0.9778 | **0.9860** | 0.9617 | `+2.43 pp` | `[0.388, 0.237, 0.374]` | `+0.00 pp Rec / +0.00 pp F1` |
| Screenshot manipulation | 0.9500 | **0.9716** | 0.9646 | `+0.70 pp` | `[0.428, 0.157, 0.415]` | `-2.78 pp Rec / -1.44 pp F1` |
| Combined multimodal attack | 0.9389 | **0.9602** | 0.9299 | **`+3.03 pp`** | `[0.415, 0.160, 0.425]` | `-3.89 pp Rec / -2.58 pp F1` |
| Chronological unseen campaigns | 0.9350 | **0.9517** | 0.9366 | `+1.51 pp` | `[0.401, 0.238, 0.361]` | `-4.28 pp Rec / -3.43 pp F1` |

*Adaptive visual downweighting: under **Screenshot manipulation** and **Combined multimodal attack**, `alpha_V` dropped automatically from `0.237` to `0.157` / `0.160`, lifting `Screenshot manipulation` F1 from `0.6667` (`v1`) and `0.9496` (`v4`) to **`0.9716`** (`v5`).*

#### Modality Attention & Robustness Recovery Charts (Figs. 3 & 4)

![Modality Attention Weights: v1 vs v4/v5 and v5 Dynamic Reweighting](figures/fig3_attention_weights.svg)

*Fig. 3 — (a) `MPG_02221` attention weights before (`v1`: `[0.010, 0.954, 0.036]`) and after anti-collapse training (`v4`/`v5`). (b) `v5` test-set means (`N = 360`, seed 42) under clean, screenshot-attack, and missing-metadata inputs.*

![Robustness F1-Score Across Attack and Shift Conditions: v1 vs v4 vs v5](figures/fig4_robustness_comparison.svg)

*Fig. 4 — Seed-42 F1-score across all six Table IX conditions (`v1` `STANDARD` at `tau = 0.20` vs. `v4` `HARD_REALISTIC` at `tau = 0.23` vs. deduplicated `v5` `HARD_REALISTIC` at `tau = 0.76`).*

### Missing-Modality Stress Comparison (`v5`, Locked Clean `tau`, Zero-Filled for Static Fusion)

| Condition | **MedPhishGuard F1 (AUC)** | Static Fusion F1 (AUC) | **Gain (pp F1)** | Attention `[U, V, M]` |
| :--- | :---: | :---: | :---: | :---: |
| Missing URL/text | **0.9096 (0.9829)** | 0.8724 (0.9626) | **`+3.72 pp`** | `[0.000, 0.366, 0.634]` |
| Missing screenshot | **0.9570 (0.9964)** | 0.9493 (0.9936) | **`+0.77 pp`** | `[0.508, 0.000, 0.492]` |
| Missing metadata | **0.9775 (0.9979)** | 0.9075 (0.9778) | **`+7.01 pp`** | `[0.637, 0.363, 0.000]` |
| URL/text only (offline) | **0.8976 (0.9815)** | 0.8424 (0.9519) | **`+5.52 pp`** | `[1.000, 0.000, 0.000]` |

### Overfitting Gap & Early Stopping Summary (`v5`, Seed 42, Clean Train vs. Val)

| Model | Best / Stopped Ep | Train F1 | Val F1 | **Gap F1** | Train BCE | Val BCE | **Gap BCE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TinyBERT | 14 / 20 | 0.9319 | 0.9118 | `+0.0201` | 0.1496 | 0.2233 | `+0.0736` |
| MobileNetV2 | 3 / 9 | 0.7873 | 0.8323 | `-0.0450` | 0.4839 | 0.4555 | `-0.0283` |
| Static fusion | 12 / 18 | 0.9947 | 0.9889 | `+0.0058` | 0.0374 | 0.0627 | `+0.0253` |
| **MedPhishGuard** | 29 / 32 | 0.9922 | **0.9944** | **`-0.0022`** | 0.0300 | **0.0430** | **`+0.0129`** |

*Curves regenerated as vector SVG in [`figures/fig2_learning_curves_v5.svg`](figures/fig2_learning_curves_v5.svg) (raw Colab export: [`results_v5/learning_curves_seed42.png`](results_v5/learning_curves_seed42.png), data: [`results_v5/training_history_seed42.csv`](results_v5/training_history_seed42.csv)).*

![v5 Training vs Validation Loss and F1 Curves](figures/fig2_learning_curves_v5.svg)

*Fig. 2 — Clean training vs. validation BCE loss and F1-score across epochs (`v5`, seed 42, `patience = 6`). MedPhishGuard converges smoothly to its best checkpoint at epoch 29/32 (`gap_BCE = +0.0129`, `gap_F1 = -0.0022`), whereas Static fusion stops at epoch 18 (best epoch 12, `gap_BCE = +0.0253`).*

### Table X — Measured Example Alert (`v5`, `MPG_02221`)

- **Classification:** Potential phishing detected (`p = 0.995`, `tau = 0.76`)
- **Context:** Suspected `diagnostic_lab` lure impersonating **Quest Diagnostics** (`MPG_02221`)
- **Evidence:** Attention **`[URL/text=0.300, Screenshot=0.396, Metadata=0.304]`**; SHAP drivers `host_len (+2.677)`, `domain_age_days (+2.147)`, `domain_brand_similarity (+0.999)`; Grad-CAM focus: **credential / sensitive-input form & CTA button (`55–100%`)**; Target URL: `https://questdiagnostics.telemed-gateway.com/auth/portal/confirm`.

![Grad-CAM Visual Saliency Overlay for Test Sample MPG_02221](results_v5/table10_gradcam.png)

*Grad-CAM saliency overlay for `MPG_02221` ([`results_v5/table10_gradcam.png`](results_v5/table10_gradcam.png)), highlighting the lower credential form and `"Continue / Verify"` CTA button.*

> *Table-numbering note:* This README keeps the exported notebook headers (`Table X` = Example Alert, `Table XI` = PhiUSIIL) to match [`results_v5/tables_6_to_11.md`](results_v5/tables_6_to_11.md). In the compiled 11-page [`MedPhishGuard.pdf`](MedPhishGuard.pdf), Typst auto-numbers PhiUSIIL as **Table X**, Diagnostic Evolution as **Table XI**, and Example Alert as **Table XII**.

### Table XI — Real-World Public Dataset Check: PhiUSIIL (UCI #967, Domain-Separated `test N = 602`, `URLSimilarityIndex` Excluded)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (URL only) | 0.9967 | 1.0000 | 0.9932 | 0.9966 | 0.9999 |
| XGBoost (URL + tab) | 0.9967 | 0.9966 | 0.9966 | 0.9966 | 0.9999 |
| TinyBERT (real URL only) | 0.9917 | 0.9966 | 0.9863 | 0.9914 | 0.9994 |

### Statistical Validation & Leakage Audit (`v5`, Seed 42, `N = 360`)

- **Bootstrap 95% CI:** F1 `[0.9731, 0.9972]`, ROC-AUC `[0.9979, 1.0000]`
- **Low-FPR Operating Point (`val prec >= 0.95`):** `tau = 0.72` → Test Prec `0.9888`, Rec `0.9833`, F1 `0.9861`
- **Leakage Audit ([`results_v5/leakage_audit.json`](results_v5/leakage_audit.json)):** `0` duplicate exact URLs (within & across splits), `0` brand / `domain_group` / `exact_text` / disallowed-host overlap across all 6 split pairs (only the 5 shorteners + 6 shared SaaS portals appear across splits).
- **Best Val-Tuned Config:** `{"lr": 0.0025, "aux_weight": 0.6, "ent_weight": 0.01, "dropout": 0.15, "label_smoothing": 0.03}`

| Baseline vs. MedPhishGuard | A-only / B-only | **F1 Diff (MPG − B)** | Raw p | **Holm p** | **Cohen's g** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 24 / 4 | **+0.0541** | 0.0002 | **0.0005** | **+0.357** |
| XGBoost | 10 / 2 | **+0.0214** | 0.0386 | **0.0449** | **+0.333** |
| TinyBERT | 29 / 3 | **+0.0780** | `<0.0001` | **`<0.0001`** (`1.0e-5`) | **+0.406** |
| MobileNetV2 | 74 / 3 | **+0.1903** | `<0.0001` | **`<0.0001`** (`5.0e-18`) | **+0.461** |
| Static fusion | 11 / 2 | **+0.0242** | 0.0225 | **0.0449** | **+0.346** |

*All 5/5 baseline comparisons are statistically significant after Holm-Bonferroni correction (`p_holm < 0.05`).*

---

## Limitations & Safety Considerations

- **Synthetic Multimodal Benchmark:** Although `v5` eliminates duplicate URLs, proves zero cross-split leakage, eliminates clean-set saturation, and shows near-zero overfitting (`gap_bce = +0.0129`), its screenshots and notifications are still programmatically synthesized; live multimodal healthcare captures remain future work.
- **Small Held-Out Splits & Recall Trade-Off:** Test (`N = 360`) and chronological (`N = 400`) splits remain modest in size. At `v5`'s high-precision operating point (`tau = 0.76`), chronological Recall was `0.9350` (`F1 = 0.9517`), reflecting a precision-vs-recall trade-off relative to `v4`'s lower `tau = 0.23` (`Recall 0.9900`, `F1 0.9659`).
- **PhiUSIIL Scope:** Table XI validates URL and tabular/HTML features on real domains (no screenshots exist in PhiUSIIL); `URLSimilarityIndex` was excluded to avoid a near-deterministic proxy.
- **Simulated Edge Hardware:** Table VIII profiles ONNX Runtime CPU execution on Colab `x86_64` in an isolated subprocess; physical Raspberry Pi and Android SoC power-meter measurements remain future work.
- **Decision Support Only:** MedPhishGuard is an analyst and user decision-support layer; unflagged pages should never be presented as guaranteed safe, and alerts must not block emergency clinical workflows.
