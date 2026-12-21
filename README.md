# MedPhishGuard: Explainable and Lightweight Multimodal Phishing Detection for Healthcare IoT

Reproducible implementation, synthetic multimodal dataset generators (`STANDARD` and `HARD_REALISTIC`), IDN/homoglyph/punycode URL security normalization, sandboxed Playwright real-world collector, GPU-accelerated Colab/Kaggle notebooks (`v3`–`v7`), real-world **PhiUSIIL** validation, automated leakage auditing, 5-seed 11-condition adversarial evaluation, imbalanced `1:10` prevalence testing, XAI faithfulness & failure-case reporting, and isolated ONNX edge deployment profiling for **MedPhishGuard** (see [`MedPhishGuard.pdf`](MedPhishGuard.pdf) and [`main.typ`](main.typ)).

---

## Overview

Healthcare Internet of Things (IoT) ecosystems—including wearable monitors, remote-monitoring gateways, and patient portals—are frequent targets of phishing via fraudulent SMS messages, emails, and cloned login pages. **MedPhishGuard** screens suspicious healthcare notifications and destination pages by fusing three complementary evidence streams:

1. **URL & Notification Text ($U$)**: Preprocessed via [`src/url_security.py`](src/url_security.py) (Unicode NFKC normalization, safe `xn--` punycode decoding, Cyrillic/Greek visual confusable folding, residual ASCII filtering, and redirect-chain tagging) and encoded via `TextEncoder` (`huawei-noah/TinyBERT_General_4L_312D`, projected to 128-d).
2. **Webpage Screenshot ($V$)**: 224×224 RGB capture encoded via `VisualEncoder` (`MobileNetV2`, projected to 128-d).
3. **Domain-Security Metadata ($M$)**: **17-dimensional** feature vector (domain age, HTTPS status, certificate age, free DV flag, redirect count, DNS TTL, SPF/DMARC, reputation score, brand-domain similarity, URL length, subdomain depth, special-character count, raw IP flag, explicit missingness indicator, plus `v7`'s **`has_punycode`**, **`has_non_ascii_host`**, and **`redirect_chain_flag`**) encoded via `MetadataEncoder` (MLP: `17 -> 64 -> 128`), with train-only median imputation, `log1p` compression on heavy-tailed columns (`domain_age_days`, `cert_age_days`, `dns_ttl`), and `StandardScaler`.

An **Adaptive Attention-Based Fusion** module (`MedPhishGuard` in [`src/models.py`](src/models.py)) computes per-modality attention scores $e_i = w_i^\top \tanh(W_i F_i + b_i)$ and softmax weights $\alpha_i$, with explicit binary masking (`modality_mask`) so missing modalities are masked out and weights renormalize over available inputs.

For analyst review, MedPhishGuard outputs:
- **Modality attention weights** ($\alpha_U, \alpha_V, \alpha_M$)
- **SHAP attributions** (`shap.TreeExplainer` over 17 engineered URL + metadata features, with native XGBoost `pred_contribs=True` fallback)
- **Grad-CAM visual saliency** over the final convolutional layer of `MobileNetV2`

### System Architecture (Fig. 1)

![MedPhishGuard Multimodal Architecture](figures/fig1_architecture.svg)

*Fig. 1 — Classic IEEE TikZ-style architecture diagram ([`figures/fig1_architecture.svg`](figures/fig1_architecture.svg)) generated directly from `results_v7/` via [`src/generate_figures.py`](src/generate_figures.py). Shows NFKC/punycode/confusable-normalized `TinyBERT`, `MobileNetV2`, and the mask-aware `17-d` `Metadata MLP` feeding adaptive attention fusion (`MPG_07876` weights `[0.36, 0.37, 0.27]`), calibrated scoring (`tau = 0.42`, `p = 0.913`), `Attention` / `SHAP` / `Grad-CAM` explanations, and tiered edge deployment (`x86_64` ONNX Runtime simulation).*

---

## Repository Structure

```text
MedPhishGuard/
├── MedPhishGuard.pdf                        # Compiled IEEE manuscript PDF (rebuild via typst compile — currently reflects v5)
├── main.typ                                 # Typst manuscript synced to v7 (+ Figs. 1–4 & v1->v7 diagnostics)
├── references.bib                           # BibTeX references (IEEE style)
├── README.md                                # Project documentation, visual results & v1 -> v7 history
├── .gitignore                               # Excludes large local archives (e.g., *.zip > 100 MB)
├── MedPhishGuard_GPU_Kaggle_Colab.ipynb     # v3 GPU notebook (STANDARD 2,800)
├── MedPhishGuard_v4_GPU_Kaggle_Colab.ipynb  # v4 GPU notebook (HARD_REALISTIC + PhiUSIIL)
├── MedPhishGuard_v5_GPU_Kaggle_Colab.ipynb  # v5 GPU notebook (dedup + audit + crops + early stop)
├── MedPhishGuard_v6_GPU_Kaggle_Colab.ipynb  # v6 GPU notebook (10k, 5 seeds, 10 attacks, XAI, CUDA-patched)
├── MedPhishGuard_v7_GPU_Kaggle_Colab.ipynb  # v7 GPU notebook (latest: 17-d IDN/punycode defense + subprocess Cell 12b)
├── figures/                                 # Publication-ready unified IEEE vector SVGs (main.typ & README)
│   ├── fig1_architecture.svg                # Classic IEEE TikZ-style architecture diagram (Fig. 1, v7)
│   ├── fig2_learning_curves_v7.svg          # v7 train vs. val BCE & F1 curves, seed 42 (Fig. 2)
│   ├── fig2_learning_curves_v6.svg          # Preserved v6 learning curve SVG
│   ├── fig2_learning_curves_v5.svg          # Preserved v5 learning curve SVG
│   ├── fig3_attention_weights.svg           # v1 vs. v5/v7 example + v7 5-seed reweighting (Fig. 3)
│   └── fig4_robustness_comparison.svg       # v1 vs. v6 vs. v7 5-seed robustness F1 + IDN recovery (Fig. 4)
├── src/                                     # Local Python modules & reproducible figure script
│   ├── url_security.py                      # Pure stdlib NFKC, punycode, confusable folding, redirect & SSRF guard
│   ├── collect_real_multimodal.py           # Sandboxed Playwright Chromium + TLS/DNS/WHOIS collector (Table XII)
│   ├── generate_figures.py                  # Stdlib SVG generator reading results_v7/, results_v6/, results_v5/ & v1 git data
│   └── build_dataset.py, config.py, features.py, models.py, eval_utils.py, eval_robustness.py, run_experiments.py, profile_edge.py, generate_alert.py
├── data/                                    # 2,800 STANDARD samples + screenshots (data_v4..v7 generated in Colab)
├── checkpoints/ & results/                  # Saved v3 STANDARD artifacts (incl. tinybert_local/)
├── checkpoints_v4/ & results_v4/            # Saved v4 HARD_REALISTIC artifacts
├── checkpoints_v5/ & results_v5/            # Saved v5 HARD_REALISTIC artifacts
├── checkpoints_v6/ & results_v6/            # Saved v6 HARD_REALISTIC artifacts (10k, 5 seeds, 14-d meta)
├── checkpoints_v7/                          # Active v7 HARD_REALISTIC checkpoints (Colab T4, 10,000 samples)
│   ├── medphishguard_seed42.pt              # Seed-42 v7 MedPhishGuard checkpoint & scaler stats (64.4 MB)
│   ├── xgb_seed42.json                      # Seed-42 v7 XGBoost checkpoint (for SHAP attributions)
│   ├── medphishguard_fp32.onnx              # Exported FP32 ONNX graph (63.88 MB)
│   └── medphishguard_int8.onnx              # Dynamically quantized INT8 ONNX graph (16.42 MB)
└── results_v7/                              # Active v7 HARD_REALISTIC results & diagnostic plots
    ├── tables_6_to_12.md                    # Exported Markdown Tables VI–XI + triage/XAI/audit summaries (Table XII pending)
    ├── hparam_tuning_val.csv                # Validation-only hyperparameter search table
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
    ├── table9_per_seed.csv / multiseed_robustness.json # 5-seed 11-condition robustness (Table IX)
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

### Option 1: Fast GPU Run — `v7` (Latest, Recommended)
1. Upload [`MedPhishGuard_v7_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_v7_GPU_Kaggle_Colab.ipynb) to **Google Colab** (*Runtime → Change runtime type → T4 GPU*) or **Kaggle Notebooks** (*Accelerator → GPU T4 x2*, *Internet → On*).
2. Click **Run All** — includes the CUDA + `207.6×` vectorized-threshold patches, `17-d` IDN/punycode/redirect defenses (`N_TEXT_AUG_VIEWS = 3`, ~25% class-agnostic aug), and the **patched Cell 12b** running Playwright Chromium in an isolated subprocess (fixing Colab's `asyncio` event-loop error). Output bundle: `medphishguard_outputs_v7_hard.zip`.
   *(Note: in this post-`asyncio`-fix Colab T4 run, Cell 12b launched the isolated subprocess—evidenced by `results_v7/_real_capture_scripts/` remaining in the archive—but `subprocess.check_call(...)` exited non-zero and was caught before cleanup, so **Table XII** was skipped and `results_v7/table12_real_transfer.json` does not exist yet. Check the Cell 12b stderr or run `playwright install-deps chromium` before `collect_real_multimodal.py`.)*

### Option 2: Regenerate Figures, Rebuild Manuscript PDF, or Run Local Scripts

```powershell
# Regenerate all 4 unified classic-IEEE vector SVG figures
.venv\Scripts\python.exe src\generate_figures.py

# Rebuild MedPhishGuard.pdf (requires network once to fetch @preview/charged-ieee:0.1.4)
typst compile main.typ MedPhishGuard.pdf
```

> **Build & Git notes:** On Windows, `typst compile` may emit harmless fallback warnings for `TeX Gyre Termes` and `TeX Gyre Cursor` (not installed by default; PDF compiles with zero errors). Note that the checked-in `MedPhishGuard.pdf` predates the `v6`/`v7` edits to `main.typ`—recompile locally to refresh it. Large export archives (`*.zip`, ~130 MB) exceed GitHub's 100 MB per-file limit and are excluded via `.gitignore`.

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
| **`v6` (Scaled 10k, 5 Seeds, 10 Attacks & XAI)** | 2026-12-20 | Colab T4 · `HARD_REALISTIC` (`10,000`, `14-d` meta) + PhiUSIIL (`N=602`) | Scaled to `10k` (`41+12` brands), **5 seeds**, **10-condition Table IX**, two-tier triage, `1:10` PR-AUC (`0.9973`), cascaded gate (`97.28%` skipped), XAI faithfulness & failure cases. `0.989 ± 0.003` F1 (`gap_bce = +0.0061`, 4/5 baselines `p_holm < 0.05`), but **`IDN / homoglyph` dropped to `0.9549` (`-3.39 pp`)**. |
| **`v7` (Current — IDN/Punycode Hardened, `17-d` + Subprocess Cell 12b)** | 2026-12-21 | Colab T4 · `HARD_REALISTIC` (`10,000`, `17-d` meta/URL) + PhiUSIIL (`N=602`) | Added NFKC + `xn--` punycode + Cyrillic/Greek confusable folding, **3 new features** (`has_punycode`, `has_non_ascii_host`, `redirect_chain_flag`), class-agnostic IDN/homoglyph aug (`N_TEXT_AUG_VIEWS=3`, ~25%), and isolated-subprocess Playwright collector (`Table XII` subprocess exited non-zero; pending debug). **Recovered `IDN / homoglyph` by `+2.52 pp` (`0.9549 → 0.9801`, phish-only `0.9823`)**, hit **`0.986 ± 0.003` F1 / `1.000 ± 0.000` ROC-AUC** (`ent_weight=0.03`, `dropout=0.25`, `gap_bce = +0.0053`, `gap_f1 = +0.0006` — tightest gap across `v1–v7`!), **`URL/text only (offline)` `+7.96 pp` vs. Static**, **`Chrono` `+0.18 pp`**, **`0.479%` `1:10` FPR**, and **`212.83 ms` INT8 e2e**. *(Prior `v7` run kept in `medphishguard_outputs_v7_hard.zip`: `ent_weight=0.01`, `dropout=0.15`, `0.988` F1, `IDN 0.9813`, `chrono +1.45 pp`, `offline +10.27 pp`.)* |

---

## Headline Results (`v7` `HARD_REALISTIC`, `10,000` Samples, `5` Seeds, `17-d`, `0` Duplicate URLs)

### Table VI — Overall Detection Performance (Mean ± Std over 5 Seeds, `test N = 1,250`)

| Model | `v1` F1 | `v6` F1 | `v7` Acc | `v7` Prec | `v7` Rec | **`v7` F1-Score** | **`v7` ROC-AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.948 ± 0.003 | 0.902 ± 0.001 | 0.896 ± 0.001 | 0.855 ± 0.004 | 0.953 ± 0.004 | 0.901 ± 0.001 | 0.981 ± 0.000 |
| XGBoost | 0.997 ± 0.000 | 0.980 ± 0.001 | 0.979 ± 0.002 | 0.977 ± 0.001 | 0.981 ± 0.003 | 0.979 ± 0.002 | 0.998 ± 0.000 |
| TinyBERT | 0.978 ± 0.016 | 0.932 ± 0.004 | 0.934 ± 0.007 | 0.968 ± 0.023 | 0.898 ± 0.010 | 0.931 ± 0.006 | 0.990 ± 0.001 |
| MobileNetV2 | 0.948 ± 0.037 | 0.785 ± 0.015 | 0.815 ± 0.022 | 0.923 ± 0.092 | 0.698 ± 0.042 | 0.790 ± 0.010 | 0.888 ± 0.009 |
| Static fusion | 0.998 ± 0.002 | **0.990 ± 0.003** | **0.991 ± 0.002** | **0.996 ± 0.003** | **0.986 ± 0.004** | **0.991 ± 0.002** | **1.000 ± 0.000** |
| **MedPhishGuard** | 0.989 ± 0.014 | 0.989 ± 0.003 | 0.986 ± 0.003 | **0.996 ± 0.001** | 0.977 ± 0.007 | 0.986 ± 0.003 | **1.000 ± 0.000** |

### Table VII — Ablation Study (`v7`, Mean ± Std over 5 Seeds)

| Configuration | `v1` F1 | `v6` F1 | `v7` Accuracy | `v7` Recall | **`v7` F1-Score** | $\Delta$ vs. Full (`v7`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full model | 0.989 ± 0.014 | 0.989 ± 0.003 | **0.986 ± 0.003** | **0.977 ± 0.007** | **0.986 ± 0.003** | Reference |
| Without URL/text | 0.988 ± 0.016 | 0.947 ± 0.004 | 0.947 ± 0.002 | 0.930 ± 0.013 | 0.946 ± 0.003 | `-4.0 pp` |
| Without screenshot | 0.967 ± 0.025 | 0.979 ± 0.002 | 0.979 ± 0.005 | 0.969 ± 0.012 | 0.979 ± 0.005 | `-0.7 pp` |
| Without metadata | 0.978 ± 0.009 | 0.954 ± 0.010 | 0.961 ± 0.004 | 0.928 ± 0.013 | 0.960 ± 0.005 | `-2.6 pp` |
| URL/text only | 0.755 ± 0.076 | 0.897 ± 0.017 | 0.917 ± 0.008 | 0.908 ± 0.017 | **0.916 ± 0.008** | `-7.0 pp` |

### Table VIII — Edge Deployment Profiling (`v7`, Isolated Subprocess ONNX Runtime)

| Measurement | Edge Gateway (FP32, 4t) | Android Device (INT8, 2t) |
| :--- | :---: | :---: |
| Model size (MB) | 63.88 | 16.42 |
| Peak RAM (MB) | **694.9** | **643.7** |
| Model inference latency (ms) | 83.34 | **208.65** |
| End-to-end latency (ms) | 94.72 | **212.83** |
| CPU utilization (%) | 61.0 | 79.5 |
| Energy per inference (J) | 0.4262 *(est.)* | **0.4682 *(est.)*** |

*Note: Model sizes match `v6` (`63.88 / 16.42 MB`); Peak RAM (`694.9 / 643.7 MB`) and Android INT8 end-to-end latency (`212.83 ms`, `0.4682 J est.`) are the lowest recorded across `v3–v7` (previous `v7` run saw shared-VM contention at `127.40 / 433.46 ms`).*

### Table IX — Multi-Seed Robustness (`v7`, 5 Seeds, 11 Conditions, `N = 1,250` / `chrono N = 1,500`)

| Test Condition | `v7` Recall (mean ± std) | **`v7` MedPhishGuard F1** | Static Fusion F1 | Gain (pp) | Attention `[U, V, M]` | Change vs. Clean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean test samples | 0.9766 ± 0.0072 | 0.9861 ± 0.0035 | 0.9908 | `-0.47` | `[0.353, 0.300, 0.347]` | Reference |
| URL obfuscation | 0.9750 ± 0.0092 | 0.9804 ± 0.0034 | 0.9829 | `-0.26` | `[0.349, 0.301, 0.350]` | `-0.16 pp Rec / -0.57 pp F1` |
| **IDN / homoglyph URL (both cls)** | 0.9693 ± 0.0098 | **0.9801 ± 0.0050** *(+2.52 pp vs `v6`)* | 0.9863 | `-0.63` | `[0.330, 0.309, 0.361]` | `-0.74 pp Rec / -0.60 pp F1` |
| **IDN / homoglyph (phish-only)** *(new)* | 0.9693 ± 0.0098 | **0.9823 ± 0.0049** | 0.9887 | `-0.64` | `[0.338, 0.306, 0.356]` | `-0.74 pp Rec / -0.38 pp F1` |
| Text modification | 0.9763 ± 0.0069 | 0.9859 ± 0.0033 | 0.9902 | `-0.43` | `[0.350, 0.301, 0.348]` | `-0.03 pp Rec / -0.02 pp F1` |
| Screenshot manipulation | 0.9533 ± 0.0211 | 0.9736 ± 0.0108 | 0.9837 | `-1.01` | `[0.376, 0.252, 0.372]` | `-2.34 pp Rec / -1.25 pp F1` |
| Dark-mode screenshot | 0.9424 ± 0.0213 | 0.9688 ± 0.0109 | 0.9824 | `-1.36` | `[0.340, 0.326, 0.334]` | `-3.42 pp Rec / -1.73 pp F1` |
| Mobile crop / viewport | 0.9766 ± 0.0094 | 0.9851 ± 0.0043 | 0.9855 | `-0.03` | `[0.377, 0.251, 0.372]` | `+0.00 pp Rec / -0.10 pp F1` |
| QR / banner overlay | 0.9750 ± 0.0190 | 0.9839 ± 0.0086 | 0.9862 | `-0.23` | `[0.355, 0.295, 0.350]` | `-0.16 pp Rec / -0.22 pp F1` |
| Combined multimodal attack | 0.9469 ± 0.0272 | 0.9638 ± 0.0132 | 0.9743 | `-1.04` | `[0.371, 0.253, 0.375]` | `-2.98 pp Rec / -2.23 pp F1` |
| **Chronological unseen campaigns** | 0.9323 ± 0.0181 | **0.9625 ± 0.0079** | 0.9607 | **`+0.18`** | `[0.388, 0.276, 0.336]` | `-4.44 pp Rec / -2.36 pp F1` |

#### Modality Attention & Robustness Recovery Charts (Figs. 3 & 4)

![Modality Attention Weights: v1 vs v5/v7 and v7 5-Seed Reweighting](figures/fig3_attention_weights.svg)

*Fig. 3 — (a) Example-alert attention weights before (`v1`: `[0.010, 0.954, 0.036]`) and after anti-collapse training (`v5`, `v7`). (b) `v7` 5-seed test-set means (`N = 1,250`) downweighting manipulated screenshots (`V: 0.300 → 0.252`) and masking missing metadata (`M: 0.000`).*

![Robustness F1-Score Across Attack and Shift Conditions: v1 vs v6 vs v7](figures/fig4_robustness_comparison.svg)

*Fig. 4 — F1-score comparison across the seven shared conditions (`v1` `STANDARD` `N = 360` vs. `v6` 5-seed `14-d` vs. `v7` 5-seed `17-d` IDN-hardened), highlighting the **`+2.52 pp` recovery on `IDN / Homoglyph` (`0.955 → 0.980`)** and extra `v7` stress scores in the footnote.*

### Missing-Modality Stress Comparison (`v7`, 5 Seeds, Zero-Filled for Static Fusion)

| Condition | **MedPhishGuard F1 (mean ± std, AUC)** | Static Fusion F1 (AUC) | **Gain (pp F1)** | Attention `[U, V, M]` |
| :--- | :---: | :---: | :---: | :---: |
| Missing URL/text | **0.9425 ± 0.0074 (0.9915)** | 0.9163 (0.9769) | **`+2.62 pp`** | `[0.000, 0.451, 0.549]` |
| Missing screenshot | **0.9765 ± 0.0053 (0.9986)** | 0.9757 (0.9980) | **`+0.08 pp`** | `[0.502, 0.000, 0.498]` |
| Missing metadata | **0.9643 ± 0.0050 (0.9956)** | 0.9209 (0.9896) | **`+4.34 pp`** | `[0.550, 0.450, 0.000]` |
| **URL/text only (offline)** | **0.9195 ± 0.0099 (0.9846)** | 0.8399 (0.9475) | **`+7.96 pp`** | `[1.000, 0.000, 0.000]` |

### Two-Tier Triage, Imbalanced `1:10` Prevalence & Cascaded Edge Gate (`v7`, Seed 42)

- **Two-tier test (`tau_low = 0.42`, `tau_high = 0.42`):** auto-pass `50.56%`, gray-zone review **`0.00%`**, auto-alert `49.44%`, missed phishing `1.60%`, false auto-alert `0.48%` *(validation recall/precision targets converged to the same threshold, collapsing the gray-zone band)*.
- **Two-tier chrono (`N = 1,500`):** missed phishing `5.47%`, gray-zone review `0.00%`, false auto-alert `1.07%`.
- **Imbalanced `1:10` prevalence test (500 draws, `tau_f1` & `tau_high`):** **PR-AUC `0.9957 ± 0.0030`**, Precision **`0.9536`**, Recall **`0.9848`**, **FPR `0.479%`** *(nearly halved from `v6`'s `0.800%`)*.
- **Cascaded URL + metadata gate (`[1, 0, 1]`):** **skips `97.52%` of screenshots**, retaining **F1 `0.9815`** (vs. full `0.9895`).

![ROC and Precision-Recall Curves for v7 Seed 42](results_v7/roc_pr_curves_seed42.png)

*ROC and Precision-Recall curves on `test N = 1,250` ([`results_v7/roc_pr_curves_seed42.png`](results_v7/roc_pr_curves_seed42.png)).*

### Overfitting Gap & Early Stopping Summary (`v7`, Seed 42, Clean Train vs. Val)

| Model | Best / Stopped Ep | Train F1 | Val F1 | **Gap F1** | Train BCE | Val BCE | **Gap BCE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TinyBERT | 17 / 23 | 0.9442 | 0.9501 | `-0.0059` | 0.1022 | 0.1396 | `+0.0374` |
| MobileNetV2 | 12 / 18 | 0.8026 | 0.8260 | `-0.0234` | 0.3313 | 0.3326 | `+0.0014` |
| Static fusion | 26 / 32 | 0.9948 | 0.9895 | `+0.0053` | 0.0223 | 0.0409 | `+0.0185` |
| **MedPhishGuard** | 12 / 18 | 0.9918 | **0.9912** | **`+0.0006`** | 0.0426 | **0.0479** | **`+0.0053`** |

![v7 Training vs Validation Loss and F1 Curves](figures/fig2_learning_curves_v7.svg)

*Fig. 2 — Clean training vs. validation BCE loss and F1-score (`v7`, seed 42, `patience = 6`), regenerated as vector SVG ([`figures/fig2_learning_curves_v7.svg`](figures/fig2_learning_curves_v7.svg); raw Colab plot: [`results_v7/learning_curves_seed42.png`](results_v7/learning_curves_seed42.png)). `gap_BCE = +0.0053` and `gap_F1 = +0.0006` are the tightest generalization gaps across `v1–v7`.*

### Table X — Example Alert (`v7`, `MPG_07876`), XAI Faithfulness & Failure Cases

- **Classification:** Potential phishing detected (`p = 0.913`, `tau = 0.42`)
- **Context:** Suspected `diagnostic_lab` lure impersonating **Dr Lal PathLabs** (`MPG_07876`)
- **Evidence:** Attention **`[URL/text=0.364, Screenshot=0.367, Metadata=0.269]`**; SHAP drivers `domain_age_days (+1.802)`, `slash_count (+1.299)`, `cert_age_days (+1.179)`; Grad-CAM focus: **credential / sensitive-input form & CTA button (`55–100%`)**; Target URL: `https://lalpathlbas-portal.site/signin?ref=lalpathlabs`.
- **Grad-CAM deletion faithfulness (`N = 16`):** top-25% salient drop **`+0.0249`** vs. random-25% drop **`-0.0669`** (**`+0.0918` margin** — strongest faithfulness separation across `v6–v7`).
- **SHAP top-1 deletion (`N = 30`):** mean prob drop **`+0.0270`** *(>2× `v6`'s `+0.0124`)*; top-3 counts: `slash_count (19)`, `hyphen_count (14)`, `host_len (12)`, `url_len (10)`, `domain_age_days (10)`, `cert_age_days (6)`.
- **Hardest error cases (`seed 42, tau = 0.42`):** FN **`MPG_08044`** (`https://t.co/cK44wsH`, neutral lab text, `p = 0.0544`) and FP **`MPG_07256`** (`https://bit.ly/YmwQbms`, urgent pairing alert, `p = 0.9233`) — both URL shorteners with clean high-fidelity layouts.

![Grad-CAM Visual Saliency Overlay for Test Sample MPG_07876](results_v7/table10_gradcam.png)

![True Positive Alert vs Hardest Phishing and Benign Errors](results_v7/failure_cases_seed42.png)

*Top: Grad-CAM overlay for `MPG_07876` ([`results_v7/table10_gradcam.png`](results_v7/table10_gradcam.png)). Bottom: TP alert vs. hardest FN (`MPG_08044`) and FP (`MPG_07256`) ([`results_v7/failure_cases_seed42.png`](results_v7/failure_cases_seed42.png)).*

### Table XI — Real-World Public Dataset Check: PhiUSIIL (UCI #967, Domain-Separated `test N = 602`, `URLSimilarityIndex` Excluded)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (URL only) | 0.9967 | 1.0000 | 0.9932 | 0.9966 | 0.9998 | 0.9998 |
| XGBoost (URL + tab) | 0.9950 | 0.9932 | 0.9966 | 0.9949 | 0.9999 | 0.9999 |
| TinyBERT (real URL only) | 0.9934 | 1.0000 | 0.9863 | **0.9931** | 0.9996 | 0.9996 |

*Note on **Table XII** (Real-World Multimodal Cross-Dataset Transfer): in this post-`asyncio`-fix Colab run, Cell 12b launched the isolated subprocess (`results_v7/_real_capture_scripts/` remained in the archive rather than being removed after success), indicating `subprocess.check_call(...)` exited non-zero and was caught before writing `results_v7/table12_real_transfer.json`. Inspecting stderr (and installing `playwright install-deps chromium` if system libs are missing) is the remaining step to populate `Table XII`.*

### Leakage Audit & Statistical Validation (`v7`, `N = 1,250`, 5 Seeds)

- **Leakage Audit ([`results_v7/leakage_audit.json`](results_v7/leakage_audit.json)):** `0` duplicate exact URLs across all `10,000` samples; `0` brand / `domain_group` / `url` / `exact_text` / disallowed-host overlap across all 6 split pairs (only 5 shorteners + 6 shared SaaS portals appear across splits).
- **Bootstrap 95% CI (seed 42):** F1 `[0.9835, 0.9945]`, ROC-AUC `[0.9989, 0.9999]`
- **Best Val-Tuned Config:** `{"lr": 0.0025, "aux_weight": 0.6, "ent_weight": 0.03, "dropout": 0.25, "label_smoothing": 0.03}`

| Baseline vs. MedPhishGuard | A-only / B-only | Seed-42 F1 Diff | Raw p | **Holm p** | Cohen's g | **5-Seed Wins** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 127 / 10 | `+0.0883` | `<0.0001` | **`<0.0001`** | `+0.427` | **5/5** (`+0.0849 ± 0.0037`) |
| XGBoost | 24 / 12 | `+0.0095` | `0.0652` | `0.1305` | `+0.167` | **5/5** (`+0.0069 ± 0.0037`) |
| TinyBERT | 65 / 6 | `+0.0505` | `<0.0001` | **`<0.0001`** | `+0.415` | **5/5** (`+0.0547 ± 0.0068`) |
| MobileNetV2 | 243 / 4 | `+0.2017` | `<0.0001` | **`<0.0001`** | `+0.484` | **5/5** (`+0.1956 ± 0.0124`) |
| Static fusion | 2 / 5 | `-0.0024` | `0.4531` | `0.4531` | `-0.214` | 0/5 (`-0.0047 ± 0.0023`) |

*`3/5` baselines pass single-seed McNemar (`p_holm < 0.05` on seed 42), while **`4/5` lose to MedPhishGuard across all `5/5` seeds** (incl. XGBoost `+0.0069 ± 0.0037`). On clean fully-observed data, `Static fusion` edges MedPhishGuard slightly (`0.991` vs. `0.986`, `0/5` wins, `p_holm = 0.4531` on seed 42), whereas MedPhishGuard wins **4/4 missing-modality tests (`+0.08` to `+7.96 pp` offline URL/text)** and **chronological unseen campaigns (`+0.18 pp`)**.*

---

## Limitations & Safety Considerations

- **Synthetic Multimodal Benchmark & Pending `Table XII`:** `v7` scales to `10,000` deduplicated samples (`41 + 12` brands), hardens IDN/homoglyph handling, and verifies zero cross-split leakage, yet its screenshots and notifications remain programmatically synthesized. Live multimodal cross-dataset transfer (**Table XII**, Cell 12b) is implemented via [`src/collect_real_multimodal.py`](src/collect_real_multimodal.py), but its isolated subprocess exited non-zero on Colab (`_real_capture_scripts/` left behind; no `table12_real_transfer.json` written).
- **Clean-Data Edge to Static Fusion & Collapsed Gray-Zone Band:** With all three modalities cleanly observed at `N_train = 6,000`, `Static fusion` holds a modest clean edge (`0.991` vs. `0.986` F1, `0/5` wins, `p_holm = 0.4531` seed 42); MedPhishGuard's advantage is **missing-modality resilience (`+7.96 pp` offline URL/text)**, **temporal shift (`+0.18 pp`)**, **tighter generalization (`gap_bce = +0.0053` vs. `+0.0185`)**, and **cascaded efficiency (`97.52%` screenshots skipped)**. Note also that two-tier thresholds converged to `tau_low = tau_high = 0.42`, yielding a `0.00%` gray-zone review band.
- **URL-Shortener Ambiguity & Grad-CAM Locality:** Both hardest seed-42 errors (`MPG_08044`, `MPG_07256`) involved URL shorteners with clean layouts and ambiguous phrasing. Although `N = 16` Grad-CAM deletion faithfulness improved (`+0.0249` salient vs. `-0.0669` random, `+0.0918` margin), the `MPG_07876` heatmap still partially activated the bottom-right footer alongside the `Continue / Verify` CTA button.
- **PhiUSIIL Scope:** Table XI validates real-world URL/tabular features only (no screenshots); `URLSimilarityIndex` was excluded to avoid a near-deterministic proxy.
- **Simulated Edge Hardware & Decision Support Only:** Table VIII profiles ONNX Runtime CPU execution on Colab `x86_64` in an isolated subprocess (`94.72 / 212.83 ms`, `694.9 / 643.7 MB` Peak RAM). Physical Raspberry Pi / Android power-meter profiling and human-centred analyst studies remain future work. Unflagged pages must never be presented as guaranteed safe.
