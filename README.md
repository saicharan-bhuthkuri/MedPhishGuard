# MedPhishGuard: Explainable and Lightweight Multimodal Phishing Detection for Healthcare IoT

Reproducible implementation, synthetic multimodal dataset generator, GPU-accelerated Colab/Kaggle notebook, experimental evaluation suite, and isolated edge deployment profiler for **MedPhishGuard** (see [`MedPhishGuard.pdf`](MedPhishGuard.pdf) and [`main.typ`](main.typ)).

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
├── MedPhishGuard.pdf                     # Research manuscript PDF (rebuild via typst compile)
├── main.typ                              # Typst manuscript synced to v3 STANDARD results
├── README.md                             # Project documentation & full v1 -> v2 -> v3 history
├── MedPhishGuard_GPU_Kaggle_Colab.ipynb  # Self-contained v3 GPU notebook (Colab T4 / Kaggle dual T4)
├── src/
│   ├── config.py                         # Centralized paths, seeds, features, and hyperparameters
│   ├── build_dataset.py                  # Multimodal dataset generator & domain-separated splitter
│   ├── features.py                       # URL features, log1p MetadataPreprocessor, capture augmentation
│   ├── models.py                         # TinyBERT, MobileNetV2, StaticFusion, MedPhishGuard (+ feature hook)
│   ├── eval_utils.py                     # Plateau-midpoint threshold selection, BCE, bootstrap CIs, McNemar
│   ├── run_experiments.py                # Local multi-seed training & evaluation (Tables VI & VII)
│   ├── profile_edge.py                   # Standalone ONNX FP32/INT8 export & CPU profiling (Table VIII)
│   ├── eval_robustness.py                # Adversarial & chronological campaign evaluation (Table IX)
│   └── generate_alert.py                 # End-to-end alert + SHAP + Grad-CAM generation (Table X)
├── data/
│   ├── dataset.csv                       # 2,800 multimodal samples (domain-separated splits)
│   ├── dataset_summary.json              # Class balance & category counts
│   └── screenshots/                      # 2,800 rendered 224×224 PNG webpage screenshots
├── checkpoints/                          # Active v3 STANDARD checkpoints (extracted from Colab T4 zip)
│   ├── tinybert_local/                   # Offline safetensors cache of TinyBERT_General_4L_312D
│   ├── medphishguard_seed42.pt           # Seed-42 v3 MedPhishGuard checkpoint & scaler stats
│   ├── xgb_seed42.json                   # Seed-42 v3 XGBoost checkpoint (for SHAP attributions)
│   ├── medphishguard_fp32.onnx           # Exported FP32 ONNX graph (63.88 MB)
│   └── medphishguard_int8.onnx           # Dynamically quantized INT8 ONNX graph (16.42 MB)
└── results/                              # Active v3 STANDARD results & artifacts
    ├── tables_6_to_10.md                 # Exported Markdown Tables VI–X + comparison tables
    ├── hparam_tuning_val.csv             # 24-config validation-only hyperparameter tuning log
    ├── table6_per_seed.csv / summary.csv # Per-seed & mean ± std for Table VI (N = 360)
    ├── table7_per_seed.csv / summary.csv # Per-seed & mean ± std for Table VII
    ├── statistical_validation.json       # 95% bootstrap CIs, Holm-Bonferroni McNemar & attention summary
    ├── table8_edge_profiling.json        # Isolated subprocess ONNX FP32 & INT8 metrics (Table VIII)
    ├── table9_robustness.csv / .json     # Robustness, chronological shift & Static fusion comparison
    ├── table10_alert.json                # Measured security alert output for MPG_02221 (Table X)
    └── table10_gradcam.png               # Grad-CAM overlay visualization for MPG_02221
```

---

## Dataset & Leakage Control

Generated by [`src/build_dataset.py`](src/build_dataset.py) (or inline inside [`MedPhishGuard_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_GPU_Kaggle_Colab.ipynb)), the dataset covers 4 balanced healthcare categories (`hospital_portal`, `diagnostic_lab`, `wearable_sync`, `insurance_rx`) with **zero brand overlap** across splits:

| Split | `v1` & `v3` (`2,800` total) | `v2` Compact (`1,920` total) | Class Balance | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `train` | 1,680 | 1,120 | 50 / 50 | Domain-group & campaign separated |
| `val` | 360 | 240 | 50 / 50 | Unseen brands; tuning, checkpoint & $\tau$ selection only |
| `test` | 360 | 240 | 50 / 50 | Held-out evaluation set |
| `chrono_test` | 400 | 320 | 50 / 50 | Later timestamps (Oct–Dec 2026), unseen brands & shifted templates |

> **Provenance Note:** Because live patient notifications and medical-portal captures cannot be distributed safely, URLs, notification texts, 224×224 screenshots, and metadata are programmatically synthesized with cross-modal overlap (benign SMS shorteners/third-party portals, HTTPS adoption on phishing sites, high-fidelity visual clones, and ~8–10% explicit missing metadata).

---

## Setup & Reproduction

### Option 1: Fast GPU Run — Colab T4 / Kaggle Dual T4 (`v3`, Recommended)
1. Upload [`MedPhishGuard_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_GPU_Kaggle_Colab.ipynb) to **Google Colab** (*Runtime → Change runtime type → T4 GPU*) or **Kaggle Notebooks** (*Accelerator → GPU T4 x2*, *Internet → On*).
2. Click **Run All** (optionally toggle `HARD_MODE = True` in Cell 2 for the harder overlapping stress benchmark).
   - Automatically detects CUDA, enables `fp16` mixed precision (`torch.amp.autocast` / `GradScaler`), and uses `nn.DataParallel` on dual-T4 runtimes.
   - Extracts and caches TinyBERT (`312-d`, clean + 2 lexical URL-augmented views) and MobileNetV2 (`1280-d`, clean + 3 capture-degraded views) embeddings once to `cache/`.
   - Runs 24-config validation-only tuning, 3-seed evaluation, Tables VI–X, isolated subprocess ONNX profiling, and bundles `medphishguard_outputs_v3_standard.zip`.
3. Download the zip via the Colab Files panel (or `files.download("medphishguard_outputs_v3_standard.zip")`) and extract `results/` and `checkpoints/` into this repo.

### Option 2: Rebuild Manuscript PDF / Local CPU Pipeline

```powershell
# Rebuild MedPhishGuard.pdf from synced v3 main.typ
typst compile main.typ MedPhishGuard.pdf

# Or run the local CPU pipeline (Python 3.12 via uv)
.venv\Scripts\python.exe src\build_dataset.py
.venv\Scripts\python.exe src\run_experiments.py
.venv\Scripts\python.exe src\profile_edge.py
.venv\Scripts\python.exe src\eval_robustness.py
.venv\Scripts\python.exe src\generate_alert.py
```

---

## Version History & Changelog

| Version | Date | Environment & Data | Summary of Changes & Outcome |
| :--- | :---: | :--- | :--- |
| **`v1` (Baseline)** | 2026-12-19 | Local CPU · `2,800` samples (`test N = 360`) | Initial end-to-end training (3 epochs, single `lr = 3.5e-4`, unaugmented PNGs, no modality dropout, strict `>` threshold scan from `0.20`). **Issues found:** attention collapsed to screenshots (`[0.010, 0.954, 0.036]`), MobileNetV2 learned a sharpness shortcut (degraded benign screenshots scored `p ≈ 0.98`, `-30.62 pp` F1 drop), `URL/text only` collapsed (`0.669` Acc), and `tau` clipped to `0.20`. |
| **`v1.5` (Local Refactor)** | 2026-12-19 | Local CPU · `2,800` samples (`test N = 360`) | Intermediate local refactor (`src/config.py`, `log1p` metadata compression, capture augmentation, frozen BN stats, differential LRs, cosine schedule). Without the anti-collapse auxiliary loss/entropy terms, `MedPhishGuard` remained collapsed (`0.976 ± 0.008` F1, `tau = 0.26`, attention `[0.022, 0.920, 0.059]`, `Screenshot manipulation` F1 `0.6667` / AUC `0.9725`). |
| **`v2` (GPU Anti-Collapse)** | 2026-12-19 | Google Colab T4 (`fp16` AMP) · `1,920` samples (`test N = 240`) | Self-contained GPU notebook with embedding caching, per-sample modality dropout, shared-classifier auxiliary loss, attention entropy regularization, `float32`-safe masking, plateau-midpoint `tau`, and val-only tuning (`lr=0.0015, aux_weight=0.3, ent_weight=0.01, dropout=0.15, label_smoothing=0.03`). **Gains:** `1.000 ± 0.000` clean/screenshot/chrono F1, `URL/text only` → `0.979`, balanced attention `[0.210, 0.300, 0.490]`. **Remaining gaps:** `-7.34 pp` F1 FP dip on `URL obfuscation`, `~2.99 GB` shared Colab RAM in Table VIII, compact `N = 240` split. |
| **`v3` (Current — Full `2,800` + URL Aug + Isolated RAM)** | 2026-12-19 | Google Colab T4 (`fp16` AMP) · `2,800` samples (`test N = 360`) | Restored full `2,800`-sample split matching `v1`, added class-agnostic lexical URL augmentation (`1+2` views) + `val_url_obf` in 24-config val-only tuning (`lr=0.0015, aux_weight=0.6, ent_weight=0.01, dropout=0.25, label_smoothing=0.03`), isolated subprocess ONNX profiling, and optional `HARD_MODE` stress toggle. **Gains:** **`1.000 ± 0.000`** across **all 6 Table IX conditions** (`URL obfuscation` recovered **`+7.34 pp`** vs `v2`), Peak RAM dropped to **`696.2 / 646.3 MB`**, `URL/text only` reached **`0.993` F1**, and attention dynamically downweighted attacked modalities. Checkpoints & results extracted locally. |
| **`v4` (Planned)** | — | Colab/Kaggle T4 | Run `HARD_MODE = True` stress benchmark + evaluate on real public datasets (PhiUSIIL, PhishTank, OpenPhish, Tranco) and physical Raspberry Pi / Android hardware to move past synthetic ceiling saturation. |

---

## Side-by-Side Evolution (`v1` → `v2` → `v3`)

> **Split Note:** `v1` and `v3` share the exact `2,800`-sample split (`test N = 360`, `chrono N = 400`). `v2` used the compact `1,920`-sample split (`test N = 240`, `chrono N = 320`).

### Table VI — Overall Detection Performance (F1-Score & ROC-AUC, Mean ± Std over 3 Seeds)

| Model | `v1` F1 (`N=360`) | `v2` F1 (`N=240`) | `v3` Acc (`N=360`) | `v3` Prec | `v3` Rec | **`v3` F1** | **`v3` ROC-AUC** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.948 ± 0.003 | 0.934 ± 0.000 | 0.948 ± 0.003 | 0.943 ± 0.011 | 0.954 ± 0.006 | 0.948 ± 0.003 | 0.994 ± 0.000 |
| XGBoost | 0.997 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.000 | 1.000 ± 0.000 | 0.994 ± 0.000 | 0.997 ± 0.000 | 1.000 ± 0.000 |
| TinyBERT | 0.978 ± 0.016 | 0.994 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| MobileNetV2 | 0.948 ± 0.037 | 0.950 ± 0.046 | 0.974 ± 0.002 | 1.000 ± 0.000 | 0.948 ± 0.003 | 0.973 ± 0.002 | 0.979 ± 0.001 |
| Static fusion | 0.998 ± 0.002 | 1.000 ± 0.000 | 0.997 ± 0.003 | 1.000 ± 0.000 | 0.994 ± 0.006 | 0.997 ± 0.003 | 1.000 ± 0.000 |
| **MedPhishGuard** | **0.989 ± 0.014** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** |

### Table VII — Ablation Study (Mean ± Std over 3 Seeds)

| Configuration | `v1` F1 | `v2` F1 | `v3` Accuracy | `v3` Recall | **`v3` F1-Score** | $\Delta$ F1 (`v3 - v1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full model | 0.989 ± 0.014 | 1.000 ± 0.000 | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | **+1.1 pp** |
| Without URL/text | 0.988 ± 0.016 | 1.000 ± 0.000 | **0.999 ± 0.002** | **0.998 ± 0.003** | **0.999 ± 0.002** | **+1.1 pp** |
| Without screenshot | 0.967 ± 0.025 | 1.000 ± 0.000 | **1.000 ± 0.000** | **1.000 ± 0.000** | **1.000 ± 0.000** | **+3.3 pp** |
| Without metadata | 0.978 ± 0.009 | 0.996 ± 0.000 | **0.993 ± 0.013** | **1.000 ± 0.000** | **0.993 ± 0.013** | **+1.5 pp** |
| URL/text only | 0.755 ± 0.076 | 0.979 ± 0.004 | **0.993 ± 0.011** | **1.000 ± 0.000** | **0.993 ± 0.010** | **+23.8 pp** |

### Table VIII — Edge Deployment Profiling (ONNX Runtime FP32 & INT8)

| Measurement | `v1` Gateway (local) | `v2` Gateway (Colab shared) | **`v3` Gateway (isolated)** | `v1` Android (local) | `v2` Android (Colab shared) | **`v3` Android (isolated)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Model size (MB) | 63.85 | 63.88 | **63.88** | 16.40 | 16.42 | **16.42** |
| Peak RAM (MB) | 819.9 | 2996.9\* | **696.2** | 779.5 | 2962.5\* | **646.3** |
| Model latency (ms) | 13.09 | 54.72 | **62.17** | 182.47 | 199.72 | **216.97** |
| End-to-end latency (ms) | 19.74 | 69.77 | **70.44** | 188.53 | 208.44 | **221.12** |
| CPU utilization (%) | 81.2 | 96.1 | **80.7** | 86.9 | 93.0 | **78.8** |
| Energy / inference (J) | 0.0888 *(est.)* | 0.3140 *(est.)* | **0.3170 *(est.)*** | 0.4148 *(est.)* | 0.4586 *(est.)* | **0.4865 *(est.)*** |

> \* `v2` Peak RAM was inflated by the shared Colab PyTorch/CUDA notebook process; `v3` uses an isolated subprocess worker (no PyTorch/CUDA imported). Energy is estimated from end-to-end latency × typical platform power envelope (4.5 W Gateway, 2.2 W Android SoC).

### Table IX — Robustness Evaluation & Adaptive Attention (`v1` → `v2` → `v3`, Seed 42)

| Test Condition | `v1` F1 (`tau=0.20`) | `v2` F1 (`tau=0.50`) | **`v3` Recall** | **`v3` F1** | `v3` Static Fusion F1 | **`v3` Attention `[U, V, M]`** | $\Delta$ F1 (`v3 - v1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean test samples | 0.9728 | 1.0000 | **1.0000** | **1.0000** | 0.9972 | `[0.385, 0.165, 0.450]` | **+2.72 pp** |
| URL obfuscation | 0.9728 | 0.9266 | **1.0000** | **1.0000** | 0.9972 | `[0.358, 0.173, 0.470]` | **+2.72 pp** |
| Text modification | 0.9728 | 1.0000 | **1.0000** | **1.0000** | 0.9972 | `[0.385, 0.165, 0.450]` | **+2.72 pp** |
| Screenshot manipulation | 0.6667 | 1.0000 | **1.0000** | **1.0000** | 0.9972 | `[0.411, 0.110, 0.479]` | **+33.33 pp** |
| Combined multimodal attack | 0.6667 | 0.9266 | **1.0000** | **1.0000** | 0.9972 | `[0.381, 0.116, 0.503]` | **+33.33 pp** |
| Chronological unseen campaigns | 0.8516 | 1.0000 | **1.0000** | **1.0000** | 0.9975 | `[0.350, 0.174, 0.477]` | **+14.84 pp** |

*Notice the adaptive attention behavior in `v3`: under **URL obfuscation**, `alpha_U` shifts down (`0.385 → 0.358`) and `alpha_M` rises (`0.450 → 0.470`); under **Screenshot manipulation**, `alpha_V` drops (`0.165 → 0.110`) while `alpha_U` and `alpha_M` rise (`0.411, 0.479`).*

### Table X — Measured Example Alert (Same Sample `MPG_02221` in `v1` & `v3`)

| Field | `v1` (`MPG_02221`) | `v2` (`MPG_01481`) | **`v3` (`MPG_02221`)** |
| :--- | :--- | :--- | :--- |
| Classification | Potential phishing (`p = 0.984, tau = 0.20`) | Potential phishing (`p = 0.985, tau = 0.50`) | **Potential phishing (`p = 0.974, tau = 0.50`)** |
| Target URL | `http://193.57.94.178:8080/bioreference/login.php` | `http://64.89.201.250:8080/bioreference/login.php` | `http://193.57.94.178:8080/bioreference/login.php` |
| Attention `[U, V, M]` | `[0.010, 0.954, 0.036]` *(collapsed to clone)* | `[0.210, 0.300, 0.490]` | **`[0.423, 0.064, 0.513]`** *(ignores deceptive clone!)* |
| Top SHAP Drivers | `reputation_score (+3.644)`, `domain_brand_similarity (+2.788)`, `domain_age_days (+0.668)` | `reputation_score (+3.221)`, `domain_brand_similarity (+2.717)`, `domain_age_days (+0.645)` | `reputation_score (+3.866)`, `domain_brand_similarity (+2.707)`, `domain_age_days (+0.584)` |
| Grad-CAM Focus | Address bar / header (`top 0–30%`) | Credential form & CTA (`55–100%`) | Address bar / header (`top 0–30%`, saved in [`results/table10_gradcam.png`](results/table10_gradcam.png)) |

### Statistical Validation (`v3`, Seed 42, `N = 360`, Holm-Bonferroni Paired McNemar)

| Baseline vs. MedPhishGuard | `v1` Holm p | `v1` F1 Diff | `v3` A-only / B-only | **`v3` F1 Diff** | `v3` Raw p | **`v3` Holm p** | **`v3` Cohen's g** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.2962 | +0.0275 | 20 / 0 | **+0.0546** | `<0.0001` | **`<0.0001`** (`9.5e-6`) | **+0.500** |
| XGBoost | 0.0195 | -0.0244 | 1 / 0 | +0.0028 | 1.0000 | 1.0000 | +0.500 |
| TinyBERT | 0.4545 | -0.0103 | 0 / 0 | +0.0000 | 1.0000 | 1.0000 | +0.000 |
| MobileNetV2 | 0.3373 | +0.0220 | 10 / 0 | **+0.0286** | 0.0020 | **0.0078** | **+0.500** |
| Static fusion | 0.0195 | -0.0244 | 1 / 0 | +0.0028 | 1.0000 | 1.0000 | +0.500 |

- **`v3` MedPhishGuard Bootstrap 95% CI:** F1 `[1.0000, 1.0000]`, ROC-AUC `[1.0000, 1.0000]` (vs. `v1` F1 `[0.9544, 0.9879]`, ROC-AUC `[0.9953, 0.9998]`).
- **`v3` Best Val-Tuned Config:** `{"lr": 0.0015, "aux_weight": 0.6, "ent_weight": 0.01, "dropout": 0.25, "label_smoothing": 0.03}` (all 24 configs logged in [`results/hparam_tuning_val.csv`](results/hparam_tuning_val.csv); `val_bce = 0.0131`, `val_mask_f1_mean = 1.0000`).

---

## Limitations & Safety Considerations

- **Synthetic Data Ceiling:** On the `STANDARD` synthetic benchmark (`2,800` samples), `MedPhishGuard` (`1.000 ± 0.000`) and `TinyBERT` (`1.000 ± 0.000`) reached ceiling performance, while `XGBoost` and `Static fusion` reached `0.997`. Run `HARD_MODE = True` (or real datasets such as PhiUSIIL, PhishTank, OpenPhish, and Tranco) before claiming operational superiority over simpler baselines.
- **Simulated Edge Hardware:** Table VIII profiles ONNX Runtime CPU execution on Colab `x86_64` using an isolated subprocess; physical Raspberry Pi and Android SoC measurements with real power meters remain future work.
- **Decision Support Only:** MedPhishGuard is designed as an analyst and user decision-support layer; unflagged pages should never be presented as guaranteed safe, and alerts must not block emergency clinical workflows.
