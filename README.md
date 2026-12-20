# MedPhishGuard: Explainable and Lightweight Multimodal Phishing Detection for Healthcare IoT

Reproducible implementation, synthetic multimodal dataset generators (`STANDARD` and `HARD_REALISTIC`), GPU-accelerated Colab/Kaggle notebooks (`v3` and `v4`), real-world **PhiUSIIL** validation, experimental evaluation suite, and isolated edge deployment profiler for **MedPhishGuard** (see [`MedPhishGuard.pdf`](MedPhishGuard.pdf) and [`main.typ`](main.typ)).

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

---

## Repository Structure

```text
MedPhishGuard/
├── MedPhishGuard.pdf                        # Research manuscript PDF (rebuild via typst compile)
├── main.typ                                 # Typst manuscript (v4 + PhiUSIIL + v1->v4 diagnostic analysis)
├── README.md                                # Full documentation & v1 -> v2 -> v3 -> v4 history
├── MedPhishGuard_GPU_Kaggle_Colab.ipynb     # v3 GPU notebook (STANDARD 2,800 + optional HARD_MODE)
├── MedPhishGuard_v4_GPU_Kaggle_Colab.ipynb  # v4 GPU notebook (HARD_REALISTIC + PhiUSIIL UCI #967)
├── src/                                     # Local Python modules (config, build_dataset, features, models, etc.)
├── data/                                    # 2,800 STANDARD samples + 2,800 screenshots
├── checkpoints/ & results/                  # Saved v3 STANDARD artifacts (incl. tinybert_local/)
├── checkpoints_v4/                          # Active v4 HARD_REALISTIC checkpoints (Colab T4)
│   ├── medphishguard_seed42.pt              # Seed-42 v4 MedPhishGuard checkpoint & scaler stats
│   ├── xgb_seed42.json                      # Seed-42 v4 XGBoost checkpoint (for SHAP attributions)
│   ├── medphishguard_fp32.onnx              # Exported FP32 ONNX graph (63.88 MB)
│   └── medphishguard_int8.onnx              # Dynamically quantized INT8 ONNX graph (16.42 MB)
└── results_v4/                              # Active v4 HARD_REALISTIC results & PhiUSIIL check
    ├── tables_6_to_11.md                    # Exported Markdown Tables VI–XI + comparison tables
    ├── hparam_tuning_val.csv                # 24-config validation-only hyperparameter tuning log
    ├── table6_per_seed.csv / summary.csv    # Per-seed & mean ± std for Table VI (N = 360)
    ├── table7_per_seed.csv / summary.csv    # Per-seed & mean ± std for Table VII
    ├── statistical_validation.json          # 95% bootstrap CIs, Holm-Bonferroni McNemar & attention summary
    ├── table8_edge_profiling.json           # Isolated subprocess ONNX FP32 & INT8 metrics (Table VIII)
    ├── table9_robustness.csv / .json        # Robustness, chronological shift & Static fusion comparison
    ├── missing_modality_comparison.json     # Missing-modality stress test (MedPhishGuard vs Static fusion)
    ├── table10_alert.json / gradcam.png     # Measured alert & Grad-CAM overlay for MPG_02221 (Table X)
    └── table11_phiusiil.json                # Real-world PhiUSIIL check (UCI #967, domain-separated N = 602)
```

---

## Setup & Reproduction

### Option 1: Fast GPU Run — `v4` (`HARD_REALISTIC` + PhiUSIIL, Recommended)
1. Upload [`MedPhishGuard_v4_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_v4_GPU_Kaggle_Colab.ipynb) to **Google Colab** (*Runtime → Change runtime type → T4 GPU*) or **Kaggle Notebooks** (*Accelerator → GPU T4 x2*, *Internet → On*).
2. Click **Run All** (outputs saved separately to `results_v4/`, `checkpoints_v4/`, and `medphishguard_outputs_v4_hard.zip`).
   - For the `STANDARD` `2,800`-sample run, use [`MedPhishGuard_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_GPU_Kaggle_Colab.ipynb) (`v3`).

### Option 2: Rebuild Manuscript PDF / Local Scripts

```powershell
# Rebuild MedPhishGuard.pdf from synced v4 main.typ
typst compile main.typ MedPhishGuard.pdf

# Local CPU pipeline (Python 3.12 via uv)
.venv\Scripts\python.exe src\build_dataset.py
.venv\Scripts\python.exe src\run_experiments.py
.venv\Scripts\python.exe src\profile_edge.py
.venv\Scripts\python.exe src\eval_robustness.py
.venv\Scripts\python.exe src\generate_alert.py
```

---

## Version History & Changelog

| Version | Date | Environment & Benchmark | Key Changes & Headline Result |
| :--- | :---: | :--- | :--- |
| **`v1` (Baseline)** | 2026-12-19 | Local CPU · `STANDARD` (`2,800`, `N_test=360`) | Initial 3-epoch end-to-end baseline (single `lr=3.5e-4`, unaugmented PNGs, no modality dropout, strict `>` scan from `0.20`). **Failures:** attention collapsed to screenshots (`[0.010, 0.954, 0.036]`), sharpness shortcut crushed `Screenshot manipulation` F1 to `0.6667`, `URL/text only` dropped to `0.755` F1, `tau` clipped to `0.20`. `MedPhishGuard` (`0.989 ± 0.014`) lost to `XGBoost` (`0.997`) and `Static fusion` (`0.998`). |
| **`v1.5` (Local Refactor)** | 2026-12-19 | Local CPU · `STANDARD` (`2,800`, `N_test=360`) | Added `src/config.py`, `log1p` metadata compression, capture augmentation, frozen BN stats, differential LRs, cosine schedule. Without auxiliary/entropy anti-collapse losses, attention still collapsed (`[0.022, 0.920, 0.059]`; `0.976 ± 0.008` F1; `Screenshot manipulation` F1 `0.6667` / AUC `0.9725`). |
| **`v2` (GPU Anti-Collapse)** | 2026-12-19 | Colab T4 (`fp16` AMP) · Compact (`1,920`, `N_test=240`) | First GPU notebook with embedding caching, per-sample modality dropout, shared-classifier auxiliary loss, attention entropy regularization, `float32`-safe masking, plateau-midpoint `tau`, and val-only tuning. **Result:** `1.000 ± 0.000` clean/screenshot/chrono F1, `URL/text only` → `0.979` F1, balanced `[0.210, 0.300, 0.490]` attention. **Gaps:** `-7.34 pp` F1 FP dip on `URL obfuscation`, `~2.99 GB` shared Colab RAM, `N_test=240`. |
| **`v3` (`STANDARD` Full `2,800`)** | 2026-12-19 | Colab T4 (`fp16` AMP) · `STANDARD` (`2,800`, `N_test=360`) | Restored full `2,800` split, added class-agnostic lexical URL augmentation (`1+2` views) + `val_url_obf` in 24-config val tuning, and isolated subprocess ONNX profiling. **Result:** **`1.000 ± 0.000`** across Table VI and **all 6/6 Table IX conditions** (`URL obfuscation` recovered `+7.34 pp`), Peak RAM dropped to **`696.2 / 646.3 MB`**, `URL/text only` → **`0.993` F1**. Saved in `checkpoints/` & `results/`. |
| **`v4` (Current — `HARD_REALISTIC` + PhiUSIIL)** | 2026-12-19 | Colab T4 (`fp16` AMP) · `HARD_REALISTIC` (`2,800`, `N_test=360`) + PhiUSIIL (`N_test=602`) | New [`MedPhishGuard_v4_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_v4_GPU_Kaggle_Colab.ipynb) with shared ambiguous notification wording (`~55%` main / `~70%` chrono), `~20%` benign shorteners, shared third-party SaaS portals, `~90%` HTTPS phishing, `25–30%` missing metadata, `28–30%` compromised older phishing domains, `50%` high-fidelity visual clones, missing-modality stress benchmark vs. zero-filled `Static fusion`, and real-world **PhiUSIIL** check. **Result:** **Breaks synthetic ceiling & beats every baseline:** `MedPhishGuard` **`0.983 ± 0.007`** F1 (`+2.3 pp` over `Static fusion`, `+3.1 pp` over `XGBoost`, `+5.2 pp` over `RF`, `+5.4 pp` over `TinyBERT`, `+21.9 pp` over `MobileNetV2`), wins **6/6** Table IX perturbations and **4/4** missing-modality tests (up to **`+9.67 pp` F1** over `Static fusion`). Saved in `checkpoints_v4/` & `results_v4/`. |

---

## Headline Results Summary (`v1` → `v3` → `v4`)

### Table VI — Overall Detection Performance (F1-Score, Mean ± Std over 3 Seeds, `test N = 360`)

| Model | `v1` `STANDARD` F1 | `v3` `STANDARD` F1 | `v4` Acc | `v4` Prec | `v4` Rec | **`v4` `HARD_REALISTIC` F1** | **`v4` ROC-AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.948 ± 0.003 | 0.948 ± 0.003 | 0.929 ± 0.002 | 0.905 ± 0.000 | 0.957 ± 0.003 | 0.931 ± 0.002 | 0.989 ± 0.001 |
| XGBoost | 0.997 ± 0.000 | 0.997 ± 0.000 | 0.951 ± 0.004 | 0.924 ± 0.014 | 0.983 ± 0.010 | 0.952 ± 0.004 | 0.995 ± 0.000 |
| TinyBERT | 0.978 ± 0.016 | 1.000 ± 0.000 | 0.930 ± 0.004 | 0.943 ± 0.023 | 0.915 ± 0.017 | 0.929 ± 0.003 | 0.988 ± 0.000 |
| MobileNetV2 | 0.948 ± 0.037 | 0.973 ± 0.002 | 0.730 ± 0.032 | 0.685 ± 0.058 | 0.874 ± 0.076 | 0.764 ± 0.008 | 0.883 ± 0.004 |
| Static fusion | 0.998 ± 0.002 | 0.997 ± 0.003 | 0.958 ± 0.007 | 0.928 ± 0.010 | 0.994 ± 0.006 | 0.960 ± 0.007 | 0.997 ± 0.001 |
| **MedPhishGuard** | **0.989 ± 0.014** | **1.000 ± 0.000** | **0.983 ± 0.007** | **0.978 ± 0.014** | **0.989 ± 0.000** | **0.983 ± 0.007** | **0.999 ± 0.001** |

### Table VII — Ablation Study (`v4` `HARD_REALISTIC`, Mean ± Std over 3 Seeds)

| Configuration | `v1` `STANDARD` F1 | `v3` `STANDARD` F1 | `v4` Accuracy | `v4` Recall | **`v4` F1-Score** | $\Delta$ vs. Full (`v4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full model | 0.989 ± 0.014 | 1.000 ± 0.000 | **0.983 ± 0.007** | **0.989 ± 0.000** | **0.983 ± 0.007** | Reference |
| Without URL/text | 0.988 ± 0.016 | 0.999 ± 0.002 | 0.950 ± 0.003 | 0.956 ± 0.015 | 0.950 ± 0.003 | `-3.3 pp` |
| Without screenshot | 0.967 ± 0.025 | 1.000 ± 0.000 | 0.961 ± 0.006 | 0.972 ± 0.010 | 0.962 ± 0.005 | `-2.1 pp` |
| Without metadata | 0.978 ± 0.009 | 0.993 ± 0.013 | 0.964 ± 0.003 | 0.974 ± 0.008 | 0.964 ± 0.003 | `-1.9 pp` |
| URL/text only | 0.755 ± 0.076 | 0.993 ± 0.010 | 0.903 ± 0.019 | 0.926 ± 0.062 | 0.905 ± 0.014 | `-7.8 pp` |

### Table VIII — Edge Deployment Profiling (`v4`, Isolated Subprocess ONNX Runtime)

| Measurement | `v1` Gateway (local) | `v3` Gateway (isolated) | **`v4` Gateway (isolated)** | `v1` Android (local) | `v3` Android (isolated) | **`v4` Android (isolated)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Model size (MB) | 63.85 | 63.88 | **63.88** | 16.40 | 16.42 | **16.42** |
| Peak RAM (MB) | 819.9 | 696.2 | **696.1** | 779.5 | 646.3 | **647.0** |
| Model latency (ms) | 13.09 | 62.17 | **56.11** | 182.47 | 216.97 | **233.18** |
| End-to-end latency (ms) | 19.74 | 70.44 | **62.78** | 188.53 | 221.12 | **237.20** |
| CPU utilization (%) | 81.2 | 80.7 | **97.8** | 86.9 | 78.8 | **83.5** |
| Energy / inference (J) | 0.0888 *(est.)* | 0.3170 *(est.)* | **0.2825 *(est.)*** | 0.4148 *(est.)* | 0.4865 *(est.)* | **0.5218 *(est.)*** |

### Table IX — Robustness Results & Static Fusion Comparison (`v4` `HARD_REALISTIC`, Seed 42, `tau = 0.23`)

| Test Condition | `v4` Recall | **`v4` MedPhishGuard F1** | `v4` Static Fusion F1 | Gain vs. Static | **`v4` Attention `[U, V, M]`** | `v4` Change vs. Clean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean test samples | 0.9889 | **0.9780** | 0.9677 | `+1.03 pp` | `[0.362, 0.272, 0.366]` | Reference |
| URL obfuscation | 1.0000 | **0.9704** | 0.9424 | **`+2.80 pp`** | `[0.340, 0.276, 0.384]` | `+1.11 pp Rec / -0.77 pp F1` |
| Text modification | 0.9889 | **0.9753** | 0.9677 | `+0.76 pp` | `[0.357, 0.274, 0.369]` | `+0.00 pp Rec / -0.27 pp F1` |
| Screenshot manipulation | 0.9944 | **0.9496** | 0.9302 | **`+1.94 pp`** | `[0.368, 0.256, 0.376]` | `+0.56 pp Rec / -2.84 pp F1` |
| Combined multimodal attack | 1.0000 | **0.9302** | 0.8867 | **`+4.35 pp`** | `[0.343, 0.263, 0.394]` | `+1.11 pp Rec / -4.78 pp F1` |
| Chronological unseen campaigns | 0.9900 | **0.9659** | 0.9448 | **`+2.11 pp`** | `[0.369, 0.281, 0.350]` | `+0.11 pp Rec / -1.22 pp F1` |

### Missing-Modality Stress Comparison (`v4`, Locked Clean `tau`, Zero-Filled for Static Fusion)

| Condition | **MedPhishGuard F1 (AUC)** | Static Fusion F1 (AUC) | **Gain (pp F1)** | Attention `[U, V, M]` |
| :--- | :---: | :---: | :---: | :---: |
| Missing URL/text | **0.9344 (0.9916)** | 0.8376 (0.9649) | **`+9.67 pp`** | `[0.000, 0.385, 0.615]` |
| Missing screenshot | **0.9669 (0.9929)** | 0.9415 (0.9930) | **`+2.54 pp`** | `[0.479, 0.000, 0.521]` |
| Missing metadata | **0.9542 (0.9968)** | 0.9304 (0.9836) | **`+2.38 pp`** | `[0.591, 0.409, 0.000]` |
| URL/text only (offline) | **0.9293 (0.9822)** | 0.8393 (0.9438) | **`+9.01 pp`** | `[1.000, 0.000, 0.000]` |

### Table X — Measured Example Alert (`v4`, `MPG_02221`)

- **Classification:** Potential phishing detected (`p = 0.986`, `tau = 0.23`)
- **Context:** Suspected `diagnostic_lab` lure impersonating **Quest Diagnostics** (`MPG_02221`)
- **Evidence:** Attention `[URL/text=0.358, Screenshot=0.306, Metadata=0.336]`; SHAP drivers `domain_age_days (+1.849)`, `host_len (+1.637)`, `query_param_count (+1.554)`; Grad-CAM focus: **credential / sensitive-input form & CTA button (`55–100%`)** ([`results_v4/table10_gradcam.png`](results_v4/table10_gradcam.png)); Target URL: `https://questdiagnostics-report-view.org/login?session=11108&verify=1`.

### Table XI — Real-World Public Dataset Check: PhiUSIIL (UCI #967, Domain-Separated `test N = 602`, `URLSimilarityIndex` Excluded)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (URL only) | 0.9967 | 1.0000 | 0.9932 | 0.9966 | 0.9999 |
| XGBoost (URL + tab) | 0.9967 | 0.9966 | 0.9966 | 0.9966 | 0.9999 |
| TinyBERT (real URL only) | 0.9934 | 1.0000 | 0.9863 | 0.9931 | 0.9995 |

### Statistical Validation (`v4`, Seed 42, `N = 360`, Holm-Bonferroni Paired McNemar)

- **Bootstrap 95% CI:** F1 `[0.9614, 0.9916]`, ROC-AUC `[0.9973, 0.9998]`
- **Best Val-Tuned Config:** `{"lr": 0.0025, "aux_weight": 0.6, "ent_weight": 0.01, "dropout": 0.15, "label_smoothing": 0.03}` (logged in [`results_v4/hparam_tuning_val.csv`](results_v4/hparam_tuning_val.csv)).

| Baseline vs. MedPhishGuard | A-only / B-only | **F1 Diff (MPG − B)** | Raw p | **Holm p** | **Cohen's g** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 24 / 6 | **+0.0483** | 0.0014 | **0.0043** | **+0.300** |
| XGBoost | 14 / 4 | **+0.0267** | 0.0309 | 0.0618 | **+0.278** |
| TinyBERT | 23 / 4 | **+0.0524** | 0.0003 | **0.0012** | **+0.352** |
| MobileNetV2 | 105 / 4 | **+0.2230** | `<0.0001` | **`<0.0001`** (`8.9e-26`) | **+0.463** |
| Static fusion | 7 / 3 | +0.0103 | 0.3438 | 0.3438 | +0.200 |

---

## Leakage & Duplicate Audit (`data/dataset.csv`, `N = 2,800`)

Automated cross-split checks on the local `STANDARD` dataset confirmed:
- **Zero cross-split leakage:** `0` overlap in `brand`, `domain_group`, exact `url`, and exact `notification_text` across `train`/`val`/`test`/`chrono_test`.
- **Shared hostnames (`11`):** Strictly the 5 URL shorteners (`bit.ly`, `tinyurl.com`, `t.co`, `rb.gy`, `is.gd`) and 6 third-party SaaS portal domains used by both classes.
- **Within-split duplicates (`423`):** Repeated exact benign portal URLs appear *within* individual splits (not across splits). Future revisions should deduplicate within-split URLs; `data_v4/dataset.csv` was generated on Colab and should be audited locally if downloaded.

---

## Limitations & Safety Considerations

- **Synthetic Data & Clean-Set Ceiling Risk:** High `STANDARD` scores (`v1` XGBoost `1.000` Precision/ROC-AUC with `0.000` std; `v3` MedPhishGuard/TinyBERT `1.000 ± 0.000` F1) reflect synthetic separability and shortcut cues. While `v4` `HARD_REALISTIC` removes the ceiling and forces every modality to contribute, its screenshots and notifications are still programmatically synthesized; live multimodal captures remain future work.
- **Small Held-Out Splits & Threshold Sensitivity:** Held-out `test` (`N = 360`) and `chrono_test` (`N = 400`) splits leave wider uncertainty on small discordant counts (e.g., `v4` Static fusion `7 vs 3`, `p = 0.3438`; XGBoost `14 vs 4`, `p_holm = 0.0618`). As `v1` showed at `tau = 0.20`, low thresholds amplify false positives under distribution shift; `v4` val-tuning selected `tau = 0.23` (favoring Recall `0.9889`), so lower-FPR deployments should apply cost-sensitive calibration.
- **Planned `v5` Diagnostics:** Random-crop/affine screenshot augmentations, train-vs-val F1/loss gap logging, patience-based early stopping, and within-split exact-URL deduplication are queued for `v5`.
- **PhiUSIIL Scope:** Table XI validates URL and tabular/HTML features on real domains (no screenshots exist in PhiUSIIL); `URLSimilarityIndex` was excluded to avoid a near-deterministic proxy.
- **Simulated Edge Hardware:** Table VIII profiles ONNX Runtime CPU execution on Colab `x86_64` in an isolated subprocess; physical Raspberry Pi and Android SoC power-meter measurements remain future work.
- **Decision Support Only:** MedPhishGuard is an analyst and user decision-support layer; unflagged pages should never be presented as guaranteed safe, and alerts must not block emergency clinical workflows.
