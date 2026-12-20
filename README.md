# MedPhishGuard: Explainable and Lightweight Multimodal Phishing Detection for Healthcare IoT

Reproducible implementation, synthetic multimodal dataset generators (`STANDARD` and `HARD_REALISTIC`), GPU-accelerated Colab/Kaggle notebooks (`v3`–`v6`), real-world **PhiUSIIL** validation, automated leakage auditing, 5-seed 10-condition adversarial evaluation, imbalanced `1:10` prevalence testing, XAI faithfulness & failure-case reporting, and isolated ONNX edge deployment profiling for **MedPhishGuard** (see [`MedPhishGuard.pdf`](MedPhishGuard.pdf) and [`main.typ`](main.typ)).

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

*Fig. 1 — Classic IEEE TikZ-style architecture diagram ([`figures/fig1_architecture.svg`](figures/fig1_architecture.svg)) generated directly from `results_v6/` via [`src/generate_figures.py`](src/generate_figures.py). Shows `TinyBERT`, `MobileNetV2`, and the mask-aware `Metadata MLP` feeding adaptive attention fusion (`MPG_07876` weights `[0.45, 0.36, 0.19]`), calibrated scoring (`tau = 0.53`, `p = 0.966`), `Attention` / `SHAP` / `Grad-CAM` explanations, and tiered edge deployment (`x86_64` ONNX Runtime simulation).*

---

## Repository Structure

```text
MedPhishGuard/
├── MedPhishGuard.pdf                        # Compiled IEEE manuscript PDF (rebuild via typst compile)
├── main.typ                                 # Typst manuscript synced to v6 (+ Figs. 1–4 & v1->v6 diagnostics)
├── references.bib                           # BibTeX references (IEEE style)
├── README.md                                # Project documentation, visual results & v1 -> v6 history
├── .gitignore                               # Excludes large local archives (e.g., *.zip > 100 MB)
├── MedPhishGuard_GPU_Kaggle_Colab.ipynb     # v3 GPU notebook (STANDARD 2,800)
├── MedPhishGuard_v4_GPU_Kaggle_Colab.ipynb  # v4 GPU notebook (HARD_REALISTIC + PhiUSIIL)
├── MedPhishGuard_v5_GPU_Kaggle_Colab.ipynb  # v5 GPU notebook (dedup + audit + crops + early stop)
├── MedPhishGuard_v6_GPU_Kaggle_Colab.ipynb  # v6 GPU notebook (latest: 10k, 5 seeds, 10 attacks, XAI, CUDA-patched)
├── figures/                                 # Publication-ready unified IEEE vector SVGs (main.typ & README)
│   ├── fig1_architecture.svg                # Classic IEEE TikZ-style architecture diagram (Fig. 1, v6)
│   ├── fig2_learning_curves_v6.svg          # v6 train vs. val BCE & F1 curves, seed 42 (Fig. 2)
│   ├── fig2_learning_curves_v5.svg          # Preserved v5 learning curve SVG
│   ├── fig3_attention_weights.svg           # v1 vs. v5/v6 example + v6 5-seed reweighting (Fig. 3)
│   └── fig4_robustness_comparison.svg       # v1 vs. v5 vs. v6 5-seed robustness F1 (Fig. 4)
├── src/                                     # Local Python modules & reproducible figure script
│   ├── generate_figures.py                  # Stdlib SVG generator reading results_v6/, results_v5/ & v1 git data
│   └── build_dataset.py, config.py, features.py, models.py, eval_utils.py, eval_robustness.py, run_experiments.py, profile_edge.py, generate_alert.py
├── data/                                    # 2,800 STANDARD samples + screenshots (data_v4..v6 generated in Colab)
├── checkpoints/ & results/                  # Saved v3 STANDARD artifacts (incl. tinybert_local/)
├── checkpoints_v4/ & results_v4/            # Saved v4 HARD_REALISTIC artifacts
├── checkpoints_v5/ & results_v5/            # Saved v5 HARD_REALISTIC artifacts
├── checkpoints_v6/                          # Active v6 HARD_REALISTIC checkpoints (Colab T4, 10,000 samples)
│   ├── medphishguard_seed42.pt              # Seed-42 v6 MedPhishGuard checkpoint & scaler stats (64.4 MB)
│   ├── xgb_seed42.json                      # Seed-42 v6 XGBoost checkpoint (for SHAP attributions)
│   ├── medphishguard_fp32.onnx              # Exported FP32 ONNX graph (63.88 MB)
│   └── medphishguard_int8.onnx              # Dynamically quantized INT8 ONNX graph (16.42 MB)
└── results_v6/                              # Active v6 HARD_REALISTIC results & diagnostic plots
    ├── tables_6_to_11.md                    # Exported Markdown Tables VI–XI + triage/XAI/audit summaries
    ├── leakage_audit.json                   # 10,000-sample audit (0 dup URLs, 0 disallowed hosts)
    ├── overfitting_gap_summary.json         # Best/stopped epoch & train/val F1/BCE gaps (seed 42)
    ├── training_history_seed42.csv          # Per-epoch train vs. val loss/F1 curves
    ├── learning_curves_seed42.png           # Raw Colab BCE & F1 plot
    ├── roc_pr_curves_seed42.png             # ROC + Precision-Recall curves (tau_low, tau_f1, tau_high)
    ├── two_tier_triage.json                 # Three-way triage metrics (test & chrono)
    ├── imbalanced_1to10_summary.json        # 500-draw 1:10 phishing:benign PR-AUC evaluation
    ├── cascaded_edge_gate.json              # URL/metadata-first fast gate ([1,0,1]) savings
    ├── table6_per_seed.csv / summary.csv    # Per-seed & 5-seed mean ± std for Table VI (N = 1,250)
    ├── table7_per_seed.csv / summary.csv    # Per-seed & 5-seed mean ± std for Table VII
    ├── table8_edge_profiling.json           # Isolated subprocess ONNX FP32 & INT8 metrics (Table VIII)
    ├── table9_per_seed.csv / multiseed_robustness.json # 5-seed 10-condition robustness (Table IX)
    ├── missing_modality_per_seed.csv / multiseed.json  # 5-seed missing-modality stress test
    ├── table10_alert.json / gradcam.png     # Measured alert & Grad-CAM overlay for MPG_07876 (Table X)
    ├── xai_faithfulness.json                # Grad-CAM top-25% deletion & SHAP top-1 deletion metrics
    ├── failure_cases_seed42.json / .png     # Hardest FN (MPG_08044) & FP (MPG_07256) analysis
    ├── across_seed_wins.json                # 5-seed paired win count vs. every baseline
    ├── statistical_validation.json          # 95% bootstrap CIs & seed-42 Holm-Bonferroni McNemar
    └── table11_phiusiil.json                # Real-world PhiUSIIL check (UCI #967, N = 602, incl. PR-AUC)
```

---

## Setup & Reproduction

### Option 1: Fast GPU Run — `v6` (Latest, Recommended)
1. Upload [`MedPhishGuard_v6_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_v6_GPU_Kaggle_Colab.ipynb) to **Google Colab** (*Runtime → Change runtime type → T4 GPU*) or **Kaggle Notebooks** (*Accelerator → GPU T4 x2*, *Internet → On*).
2. Click **Run All** — the current notebook includes the **CUDA + `207.6×` vectorized-threshold patch** (`TRAIN_BATCH_SIZE=128` on CUDA, GPU XGBoost, GPU Grad-CAM deletion, `track_train=False` during tuning). Output bundle: `medphishguard_outputs_v6_hard.zip`.
   *(Note: archived `results_v6/` metrics below come from the full before-patch Colab T4 run—same algorithm and config, only slower CPU-bound threshold scanning.)*

### Option 2: Regenerate Figures, Rebuild Manuscript PDF, or Run Local Scripts

```powershell
# Regenerate all 4 unified classic-IEEE vector SVG figures
.venv\Scripts\python.exe src\generate_figures.py

# Rebuild MedPhishGuard.pdf (requires network once to fetch @preview/charged-ieee:0.1.4)
typst compile main.typ MedPhishGuard.pdf
```

> **Build & Git notes:** On Windows, `typst compile` may emit harmless fallback warnings for `TeX Gyre Termes` and `TeX Gyre Cursor` (not installed by default; PDF compiles with zero errors). Large export archives (`*.zip`, ~130 MB) exceed GitHub's 100 MB per-file limit and are excluded via `.gitignore` (store `.zip` bundles or extra `.onnx`/`.pt` weights in GitHub Releases or Google Drive).

---

## Version History & Changelog

| Version | Date | Environment & Benchmark | Key Changes & Headline Result |
| :--- | :---: | :--- | :--- |
| **`v1` (Baseline)** | 2026-12-19 | Local CPU · `STANDARD` (`2,800`, `N_test=360`) | 3-epoch baseline (unaugmented PNGs, no modality dropout, strict `>` threshold scan from `0.20`). **Failures:** attention collapsed to screenshots (`[0.010, 0.954, 0.036]`), sharpness shortcut dropped `Screenshot manipulation` F1 to `0.6667` (`-30.62 pp`), `URL/text only` dropped to `0.755` F1, `tau` clipped to `0.20`. |
| **`v1.5` (Local Refactor)** | 2026-12-19 | Local CPU · `STANDARD` (`2,800`, `N_test=360`) | Added `src/config.py`, `log1p` metadata compression, capture aug, frozen BN, differential LRs, cosine schedule. Without aux/entropy losses, attention still collapsed (`[0.022, 0.920, 0.059]`; `0.976 ± 0.008` F1). |
| **`v2` (GPU Anti-Collapse)** | 2026-12-19 | Colab T4 · Compact (`1,920`, `N_test=240`) | First GPU notebook with cached embeddings, modality dropout, shared aux BCE, entropy bonus, plateau-midpoint `tau`, val tuning. Hit `1.000` clean/screenshot/chrono F1 (`URL/text only` → `0.979`); remaining `-7.34 pp` URL-obf dip & shared RAM (`~2.99 GB`). |
| **`v3` (`STANDARD` Full `2,800`)** | 2026-12-19 | Colab T4 · `STANDARD` (`2,800`, `N_test=360`) | Restored `2,800` split, added lexical URL aug, `val_url_obf` tuning, isolated subprocess ONNX profiling. Hit **`1.000 ± 0.000`** across Table VI & 6/6 Table IX conditions (`Peak RAM: 696.2 / 646.3 MB`). |
| **`v4` (`HARD_REALISTIC` + PhiUSIIL)** | 2026-12-19 | Colab T4 · `HARD_REALISTIC` (`2,800`) + PhiUSIIL (`N=602`) | Added shared ambiguous wording, `~20%` benign shorteners, shared SaaS portals, `~90%` HTTPS phishing, `25–30%` missing metadata, compromised older domains, `50%` clones, missing-modality benchmark, PhiUSIIL check. `0.983 ± 0.007` F1 (3/5 baselines `p_holm < 0.05`). |
| **`v5` (Audited, Cropped & Early-Stopped)** | 2026-12-20 | Colab T4 · `HARD_REALISTIC` (`2,800`, dedup) + PhiUSIIL (`N=602`) | Added within-split exact-URL dedup (`0` dup URLs), pairwise leakage assertions, crop/affine aug (`N_AUG_VIEWS=4`), train-vs-val curves + patience early stop, low-FPR `tau` check. **`0.988 ± 0.003`** F1, `gap_bce = +0.0129`, 5/5 baselines `p_holm < 0.05`. |
| **`v6` (Current — Scaled 10k, 5 Seeds, 10 Attacks & XAI)** | 2026-12-20 | Colab T4 · `HARD_REALISTIC` (`10,000`, dedup, `41+12` brands) + PhiUSIIL (`N=602`) | Scaled 3.5–4× (`N_test=1,250`, `N_chrono=1,500`), **5 seeds**, **5-seed Table IX across 10 conditions** (+ IDN/homoglyph, dark-mode, mobile crop, QR/banner), two-tier triage, **1:10 imbalanced PR-AUC**, **cascaded URL+meta gate**, **Grad-CAM/SHAP deletion faithfulness**, and **hardest FN/FP analysis**. **`0.989 ± 0.003`** F1 (`gap_bce = +0.0061`), 4/5 baselines `p_holm < 0.05` (**virtual clean tie vs. Static fusion `0.990`**, decisively beating it on **4/4 missing modalities up to `+6.49 pp`** & **chrono `+0.67 pp`**), skips **`97.28%`** screenshots in cascaded mode! |

---

## Headline Results (`v6` `HARD_REALISTIC`, `10,000` Samples, `5` Seeds, `0` Duplicate URLs)

### Table VI — Overall Detection Performance (Mean ± Std over 5 Seeds, `test N = 1,250`)

| Model | `v1` F1 | `v5` F1 | `v6` Acc | `v6` Prec | `v6` Rec | **`v6` F1-Score** | **`v6` ROC-AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.948 ± 0.003 | 0.934 ± 0.002 | 0.896 ± 0.001 | 0.858 ± 0.004 | 0.950 ± 0.003 | 0.902 ± 0.001 | 0.981 ± 0.000 |
| XGBoost | 0.997 ± 0.000 | 0.967 ± 0.002 | 0.980 ± 0.001 | 0.977 ± 0.003 | 0.982 ± 0.005 | 0.980 ± 0.001 | 0.998 ± 0.000 |
| TinyBERT | 0.978 ± 0.016 | 0.920 ± 0.011 | 0.935 ± 0.005 | 0.972 ± 0.017 | 0.896 ± 0.009 | 0.932 ± 0.004 | 0.990 ± 0.001 |
| MobileNetV2 | 0.948 ± 0.037 | 0.782 ± 0.014 | 0.803 ± 0.046 | 0.910 ± 0.137 | 0.710 ± 0.095 | 0.785 ± 0.015 | 0.886 ± 0.010 |
| Static fusion | 0.998 ± 0.002 | 0.965 ± 0.004 | **0.990 ± 0.003** | **0.996 ± 0.002** | 0.984 ± 0.004 | **0.990 ± 0.003** | **1.000 ± 0.000** |
| **MedPhishGuard** | 0.989 ± 0.014 | **0.988 ± 0.003** | 0.989 ± 0.003 | 0.990 ± 0.004 | **0.988 ± 0.006** | 0.989 ± 0.003 | 0.999 ± 0.000 |

### Table VII — Ablation Study (`v6`, Mean ± Std over 5 Seeds)

| Configuration | `v1` F1 | `v5` F1 | `v6` Accuracy | `v6` Recall | **`v6` F1-Score** | $\Delta$ vs. Full (`v6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full model | 0.989 ± 0.014 | 0.988 ± 0.003 | **0.989 ± 0.003** | **0.988 ± 0.006** | **0.989 ± 0.003** | Reference |
| Without URL/text | 0.988 ± 0.016 | 0.930 ± 0.008 | 0.947 ± 0.005 | 0.934 ± 0.008 | 0.947 ± 0.004 | `-4.2 pp` |
| Without screenshot | 0.967 ± 0.025 | 0.967 ± 0.004 | 0.979 ± 0.002 | 0.981 ± 0.008 | 0.979 ± 0.002 | `-1.0 pp` |
| Without metadata | 0.978 ± 0.009 | 0.980 ± 0.003 | 0.955 ± 0.010 | 0.930 ± 0.015 | 0.954 ± 0.010 | `-3.5 pp` |
| URL/text only | 0.755 ± 0.076 | 0.910 ± 0.004 | 0.895 ± 0.017 | 0.922 ± 0.024 | 0.897 ± 0.017 | `-9.2 pp` |

### Table VIII — Edge Deployment Profiling (`v6`, Isolated Subprocess ONNX Runtime)

| Measurement | Edge Gateway (FP32, 4t) | Android Device (INT8, 2t) |
| :--- | :---: | :---: |
| Model size (MB) | 63.88 | 16.42 |
| Peak RAM (MB) | **695.5** | **644.2** |
| Model inference latency (ms) | 57.57 | 222.96 |
| End-to-end latency (ms) | 65.53 | 227.96 |
| CPU utilization (%) | 88.7 | 80.0 |
| Energy per inference (J) | 0.2949 *(est.)* | 0.5015 *(est.)* |

### Table IX — Multi-Seed Robustness (`v6`, 5 Seeds, 10 Conditions, `N = 1,250` / `chrono N = 1,500`)

| Test Condition | `v6` Recall (mean ± std) | **`v6` MedPhishGuard F1** | Static Fusion F1 | Gain (pp) | Attention `[U, V, M]` | Change vs. Clean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean test samples | 0.9878 ± 0.0056 | 0.9888 ± 0.0027 | 0.9900 | `-0.12` | `[0.374, 0.285, 0.341]` | Reference |
| URL obfuscation | 0.9808 ± 0.0083 | 0.9791 ± 0.0042 | 0.9813 | `-0.23` | `[0.360, 0.289, 0.351]` | `-0.70 pp Rec / -0.97 pp F1` |
| **IDN / homoglyph URL** *(new)* | 0.9798 ± 0.0083 | 0.9549 ± 0.0115 | 0.9685 | `-1.36` | `[0.342, 0.292, 0.365]` | `-0.80 pp Rec / -3.39 pp F1` |
| Text modification | 0.9878 ± 0.0056 | 0.9885 ± 0.0028 | 0.9900 | `-0.16` | `[0.370, 0.286, 0.344]` | `+0.00 pp Rec / -0.03 pp F1` |
| Screenshot manipulation | 0.9738 ± 0.0062 | 0.9803 ± 0.0031 | 0.9829 | `-0.25` | `[0.412, 0.206, 0.382]` | `-1.41 pp Rec / -0.84 pp F1` |
| **Dark-mode screenshot** *(new)* | 0.9622 ± 0.0168 | 0.9746 ± 0.0059 | 0.9792 | `-0.46` | `[0.362, 0.307, 0.331]` | `-2.56 pp Rec / -1.42 pp F1` |
| **Mobile crop / viewport** *(new)* | 0.9872 ± 0.0066 | **0.9858 ± 0.0018** | 0.9832 | **`+0.26`** | `[0.412, 0.211, 0.377]` | `-0.06 pp Rec / -0.30 pp F1` |
| **QR / banner overlay** *(new)* | **0.9901 ± 0.0112** | 0.9861 ± 0.0044 | 0.9862 | `-0.00` | `[0.385, 0.262, 0.353]` | `+0.22 pp Rec / -0.27 pp F1` |
| Combined multimodal attack | 0.9629 ± 0.0096 | 0.9667 ± 0.0037 | 0.9700 | `-0.32` | `[0.395, 0.211, 0.394]` | `-2.50 pp Rec / -2.20 pp F1` |
| **Chronological unseen campaigns** | 0.9453 ± 0.0113 | **0.9641 ± 0.0034** | 0.9574 | **`+0.67`** | `[0.426, 0.252, 0.322]` | `-4.25 pp Rec / -2.47 pp F1` |

#### Modality Attention & Robustness Recovery Charts (Figs. 3 & 4)

![Modality Attention Weights: v1 vs v5/v6 and v6 5-Seed Reweighting](figures/fig3_attention_weights.svg)

*Fig. 3 — (a) Example-alert attention weights before (`v1`: `[0.010, 0.954, 0.036]`) and after anti-collapse training (`v5`, `v6`). (b) `v6` 5-seed test-set means (`N = 1,250`) downweighting manipulated screenshots (`V: 0.285 → 0.206`) and masking missing metadata (`M: 0.000`).*

![Robustness F1-Score Across Attack and Shift Conditions: v1 vs v5 vs v6](figures/fig4_robustness_comparison.svg)

*Fig. 4 — F1-score comparison across the six shared conditions (`v1` `STANDARD` `N = 360` vs. `v5` `N = 360` vs. `v6` 5-seed mean `N = 1,250 / 1,500`), with the four new `v6` stress tests listed in the footnote.*

### Missing-Modality Stress Comparison (`v6`, 5 Seeds, Zero-Filled for Static Fusion)

| Condition | **MedPhishGuard F1 (mean ± std, AUC)** | Static Fusion F1 (AUC) | **Gain (pp F1)** | Attention `[U, V, M]` |
| :--- | :---: | :---: | :---: | :---: |
| Missing URL/text | **0.9490 ± 0.0063 (0.9907)** | 0.9104 (0.9766) | **`+3.86 pp`** | `[0.000, 0.421, 0.579]` |
| Missing screenshot | **0.9784 ± 0.0030 (0.9981)** | 0.9676 (0.9978) | **`+1.09 pp`** | `[0.516, 0.000, 0.484]` |
| Missing metadata | **0.9505 ± 0.0059 (0.9937)** | 0.8856 (0.9886) | **`+6.49 pp`** | `[0.587, 0.413, 0.000]` |
| URL/text only (offline) | **0.8869 ± 0.0223 (0.9749)** | 0.8290 (0.9435) | **`+5.78 pp`** | `[1.000, 0.000, 0.000]` |

### Two-Tier Triage, Imbalanced `1:10` Prevalence & Cascaded Edge Gate (`v6`, Seed 42)

- **Two-tier test (`tau_low = 0.53`, `tau_high = 0.59`):** auto-pass `49.92%`, gray-zone review `0.32%`, auto-alert `49.76%`, missed phishing `0.64%`, false auto-alert `0.48%` *(note: raw validation `tau_low = 0.59` exceeded `tau_high = 0.53` due to tight separation and was ordered cleanly as `[0.53, 0.59]`)*.
- **Two-tier chrono (`N = 1,500`):** missed phishing `4.93%`, gray-zone review `0.80%`, false auto-alert `0.67%`.
- **Imbalanced `1:10` prevalence test (500 draws):** **PR-AUC `0.9973 ± 0.0016`**, Precision `0.9255`, Recall `0.9935`, **FPR `0.800%`**.
- **Cascaded URL + metadata gate (`[1, 0, 1]`):** **skips `97.28%` of screenshots**, retaining **F1 `0.9856`** (vs. full `0.9928`).

![ROC and Precision-Recall Curves for v6 Seed 42](results_v6/roc_pr_curves_seed42.png)

*ROC and Precision-Recall curves on `test N = 1,250` ([`results_v6/roc_pr_curves_seed42.png`](results_v6/roc_pr_curves_seed42.png)).*

### Overfitting Gap & Early Stopping Summary (`v6`, Seed 42, Clean Train vs. Val)

| Model | Best / Stopped Ep | Train F1 | Val F1 | **Gap F1** | Train BCE | Val BCE | **Gap BCE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TinyBERT | 21 / 27 | 0.9481 | 0.9511 | `-0.0030` | 0.0884 | 0.1122 | `+0.0238` |
| MobileNetV2 | 14 / 20 | 0.8096 | 0.8229 | `-0.0133` | 0.3255 | 0.3311 | `+0.0056` |
| Static fusion | 10 / 16 | 0.9886 | 0.9888 | `-0.0002` | 0.0494 | 0.0497 | `+0.0003` |
| **MedPhishGuard** | 10 / 16 | 0.9915 | **0.9904** | **`+0.0011`** | 0.0423 | **0.0484** | **`+0.0061`** |

![v6 Training vs Validation Loss and F1 Curves](figures/fig2_learning_curves_v6.svg)

*Fig. 2 — Clean training vs. validation BCE loss and F1-score (`v6`, seed 42, `patience = 6`), regenerated as vector SVG ([`figures/fig2_learning_curves_v6.svg`](figures/fig2_learning_curves_v6.svg); raw Colab plot: [`results_v6/learning_curves_seed42.png`](results_v6/learning_curves_seed42.png)). `gap_BCE = +0.0061` is half of `v5`'s `+0.0129`.*

### Table X — Example Alert (`v6`, `MPG_07876`), XAI Faithfulness & Failure Cases

- **Classification:** Potential phishing detected (`p = 0.966`, `tau = 0.53`)
- **Context:** Suspected `diagnostic_lab` lure impersonating **Dr Lal PathLabs** (`MPG_07876`)
- **Evidence:** Attention **`[URL/text=0.453, Screenshot=0.360, Metadata=0.187]`**; SHAP drivers `domain_age_days (+1.809)`, `slash_count (+1.400)`, `cert_age_days (+1.114)`; Grad-CAM focus: **credential / sensitive-input form & CTA button (`55–100%`)**; Target URL: `https://lalpathlbas-portal.site/signin?ref=lalpathlabs`.
- **Grad-CAM deletion faithfulness (`N = 16`):** top-25% salient drop **`+0.0254`** vs. random-25% drop **`-0.0384`** (`+0.0638` margin).
- **SHAP top-1 deletion (`N = 30`):** mean prob drop **`+0.0124`**; top-3 counts: `slash_count (18)`, `hyphen_count (17)`, `host_len (12)`, `domain_age_days (10)`, `url_len (9)`, `cert_age_days (6)`.
- **Hardest error cases (`seed 42, tau = 0.53`):** FN **`MPG_08044`** (`https://t.co/cK44wsH`, neutral lab text, `p = 0.2805`) and FP **`MPG_07256`** (`https://bit.ly/YmwQbms`, urgent pairing alert, `p = 0.9546`) — both URL shorteners with clean high-fidelity layouts.

![Grad-CAM Visual Saliency Overlay for Test Sample MPG_07876](results_v6/table10_gradcam.png)

![True Positive Alert vs Hardest Phishing and Benign Errors](results_v6/failure_cases_seed42.png)

*Top: Grad-CAM overlay for `MPG_07876` ([`results_v6/table10_gradcam.png`](results_v6/table10_gradcam.png)). Bottom: TP alert vs. hardest FN (`MPG_08044`) and FP (`MPG_07256`) ([`results_v6/failure_cases_seed42.png`](results_v6/failure_cases_seed42.png)).*

### Table XI — Real-World Public Dataset Check: PhiUSIIL (UCI #967, Domain-Separated `test N = 602`, `URLSimilarityIndex` Excluded)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (URL only) | 0.9967 | 1.0000 | 0.9932 | 0.9966 | 0.9999 | 0.9999 |
| XGBoost (URL + tab) | 0.9934 | 0.9898 | 0.9966 | 0.9932 | 0.9999 | 0.9999 |
| TinyBERT (real URL only) | 0.9917 | 0.9966 | 0.9863 | 0.9914 | 0.9997 | 0.9997 |

### Leakage Audit & Statistical Validation (`v6`, `N = 1,250`, 5 Seeds)

- **Leakage Audit ([`results_v6/leakage_audit.json`](results_v6/leakage_audit.json)):** `0` duplicate exact URLs across all `10,000` samples; `0` brand / `domain_group` / `url` / `exact_text` / disallowed-host overlap across all 6 split pairs (only 5 shorteners + 6 shared SaaS portals appear across splits).
- **Bootstrap 95% CI (seed 42):** F1 `[0.9874, 0.9969]`, ROC-AUC `[0.9993, 1.0000]`
- **Best Val-Tuned Config:** `{"lr": 0.0025, "aux_weight": 0.6, "ent_weight": 0.01, "dropout": 0.25, "label_smoothing": 0.03}`

| Baseline vs. MedPhishGuard | A-only / B-only | Seed-42 F1 Diff | Raw p | **Holm p** | Cohen's g | **5-Seed Wins** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 128 / 7 | `+0.0916` | `<0.0001` | **`<0.0001`** | `+0.448` | **5/5** (`+0.0871 ± 0.0033`) |
| XGBoost | 24 / 9 | `+0.0119` | `0.0135` | **`0.0271`** | `+0.227` | **5/5** (`+0.0091 ± 0.0018`) |
| TinyBERT | 77 / 5 | `+0.0609` | `<0.0001` | **`<0.0001`** | `+0.439` | **5/5** (`+0.0568 ± 0.0053`) |
| MobileNetV2 | 210 / 5 | `+0.1994` | `<0.0001` | **`<0.0001`** | `+0.477` | **5/5** (`+0.2040 ± 0.0146`) |
| Static fusion | 8 / 4 | `+0.0032` | `0.3877` | `0.3877` | `+0.167` | 2/5 (`-0.0012 ± 0.0041`) |

*4/5 baselines significantly beaten (`p_holm < 0.05`, `5/5` seeds). Static fusion ties MedPhishGuard on clean fully-observed data (`p_holm = 0.3877`), while MedPhishGuard decisively wins all 4/4 missing-modality tests (`+1.09` to `+6.49 pp`), chronological unseen campaigns (`+0.67 pp`), and mobile viewport crop (`+0.26 pp`).*

---

## Limitations & Safety Considerations

- **Synthetic Multimodal Benchmark:** Although `v6` scales to `10,000` deduplicated samples (`41 + 12` brands), proves zero cross-split leakage, and tests `10` perturbations at `5` seeds, its screenshots and notifications remain programmatically synthesized; live multimodal healthcare captures remain future work.
- **Clean-Data Tie vs. Static Fusion & IDN Drop:** At `N_train = 6,000` with all three modalities present, `Static fusion` matches MedPhishGuard (`0.990` vs. `0.989` F1); MedPhishGuard's practical advantage is **missing-modality robustness**, **temporal drift**, and **cascaded efficiency** (`97.28%` screenshots skipped). **`IDN / homoglyph URL`** produced the largest drop (`0.9549 ± 0.0115`, `-3.39 pp`)—character-level / punycode-normalized tokenization is the clearest next code improvement.
- **URL-Shortener Ambiguity & Grad-CAM Locality:** Both hardest seed-42 errors (`MPG_08044`, `MPG_07256`) involved URL shorteners paired with clean layouts and ambiguous phrasing, and `MPG_07876`'s Grad-CAM peaked partly toward the bottom-right footer (consistent with the modest `+0.0254` deletion drop).
- **PhiUSIIL Scope:** Table XI validates real-world URL/tabular features only (no screenshots); `URLSimilarityIndex` was excluded to avoid a near-deterministic proxy.
- **Simulated Edge Hardware & Decision Support Only:** Table VIII profiles ONNX Runtime CPU execution on Colab `x86_64` in an isolated subprocess; physical Raspberry Pi / Android power-meter profiling and human-centred analyst studies remain future work. Unflagged pages must never be presented as guaranteed safe.
