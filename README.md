# MedPhishGuard: Explainable and Lightweight Multimodal Phishing Detection for Healthcare IoT

Reproducible implementation, synthetic multimodal dataset generator, GPU-accelerated Colab/Kaggle notebook, experimental evaluation suite, and edge deployment profiler for **MedPhishGuard** (see [`MedPhishGuard.pdf`](MedPhishGuard.pdf) and [`main.typ`](main.typ)).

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
├── MedPhishGuard.pdf                     # Research manuscript draft
├── main.typ                              # Typst source with Tables VI–X
├── README.md                             # Project documentation & version history (v1 -> v2)
├── MedPhishGuard_GPU_Kaggle_Colab.ipynb  # Self-contained v2 GPU notebook (Colab T4 / Kaggle dual T4)
├── src/
│   ├── config.py                         # Centralized paths, seeds, features, and v2 hyperparameters
│   ├── build_dataset.py                  # Multimodal dataset generator & domain-separated splitter
│   ├── features.py                       # URL features, log1p MetadataPreprocessor, capture augmentation
│   ├── models.py                         # TinyBERT, MobileNetV2, StaticFusion, MedPhishGuard (+ feature hook)
│   ├── eval_utils.py                     # Plateau-midpoint threshold selection, BCE, bootstrap CIs, McNemar
│   ├── run_experiments.py                # Local multi-seed training & evaluation (Tables VI & VII)
│   ├── profile_edge.py                   # Standalone ONNX FP32/INT8 export & CPU profiling (Table VIII)
│   ├── eval_robustness.py                # Adversarial & chronological campaign evaluation (Table IX)
│   └── generate_alert.py                 # End-to-end alert + SHAP + Grad-CAM generation (Table X)
├── data/
│   ├── dataset.csv                       # 2,800 multimodal samples (v1 local dataset)
│   ├── dataset_summary.json              # Class balance & category counts
│   └── screenshots/                      # 2,800 rendered 224×224 PNG webpage screenshots
├── checkpoints/
│   ├── tinybert_local/                   # Offline safetensors cache of TinyBERT_General_4L_312D
│   ├── medphishguard_seed42.pt           # Seed-42 MedPhishGuard checkpoint & scaler stats
│   ├── xgb_seed42.json                   # Seed-42 XGBoost checkpoint (for SHAP feature attributions)
│   ├── medphishguard_fp32.onnx           # Exported FP32 ONNX graph
│   └── medphishguard_int8.onnx           # Dynamically quantized INT8 ONNX graph
└── results/
    ├── table6_per_seed.csv / summary.csv # Per-seed & mean ± std for Table VI
    ├── table7_per_seed.csv / summary.csv # Per-seed & mean ± std for Table VII
    ├── statistical_validation.json       # 95% bootstrap CIs & Holm-Bonferroni paired McNemar tests
    ├── table8_edge_profiling.json        # ONNX FP32 & INT8 profiling metrics (Table VIII)
    ├── table9_robustness.csv / .json     # Robustness & chronological shift results (Table IX)
    └── table10_alert.json                # Measured user-facing security alert output (Table X)
```

> **Artifact Status Note:** The local `results/` and `checkpoints/` directories currently store the **`v1` baseline** outputs until `medphishguard_outputs.zip` from the **`v2` Colab T4** run is extracted here (and standalone `src/profile_edge.py` is re-run for clean RAM figures).

---

## Dataset & Leakage Control

Generated by [`src/build_dataset.py`](src/build_dataset.py) (or inline inside [`MedPhishGuard_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_GPU_Kaggle_Colab.ipynb)), the dataset covers 4 balanced healthcare categories (`hospital_portal`, `diagnostic_lab`, `wearable_sync`, `insurance_rx`) with **zero brand overlap** across splits:

| Split | `v1` Local (`2,800` total) | `v2` Colab Compact (`1,920` total) | Class Balance | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `train` | 1,680 | 1,120 | 50 / 50 | Domain-group & campaign separated |
| `val` | 360 | 240 | 50 / 50 | Unseen brands; checkpoint, tuning & $\tau$ selection only |
| `test` | 360 | 240 | 50 / 50 | Held-out evaluation set |
| `chrono_test` | 400 | 320 | 50 / 50 | Later timestamps (Oct–Dec 2026), unseen brands & shifted templates |

> **Provenance Note:** Because live patient notifications and medical-portal captures cannot be distributed safely, URLs, notification texts, 224×224 screenshots, and metadata are programmatically synthesized with cross-modal overlap (benign SMS shorteners/third-party portals, HTTPS adoption on phishing sites, high-fidelity visual clones, and ~8–10% explicit missing metadata).

---

## Setup & Reproduction

### Option 1: Fast GPU Run — Colab T4 / Kaggle Dual T4 (`v2`, Recommended)
1. Upload [`MedPhishGuard_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_GPU_Kaggle_Colab.ipynb) to **Google Colab** (*Runtime → Change runtime type → T4 GPU*) or **Kaggle Notebooks** (*Accelerator → GPU T4 x2*, *Internet → On*).
2. Click **Run All**.
   - Automatically detects CUDA, enables `fp16` mixed precision (`torch.amp.autocast` / `GradScaler`), and uses `nn.DataParallel` on dual-T4 runtimes.
   - Extracts and caches TinyBERT (`312-d`) and MobileNetV2 (`1280-d`, clean + 3 augmented views) embeddings once to `cache/` (`.pt` + `.npy`).
   - Runs validation-only hyperparameter tuning, 3-seed evaluation, Tables VI–X, statistical tests, and bundles `medphishguard_outputs.zip` (including `results/tables_6_to_10.md`).
3. Download `medphishguard_outputs.zip` and extract `results/` and `checkpoints/` into this repo, then optionally run `src/profile_edge.py` locally for clean standalone RAM measurements.

### Option 2: Local CPU Pipeline (Python 3.12 via `uv`)

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision transformers scikit-learn xgboost scipy numpy pandas pillow onnx onnxruntime psutil shap

# 1. Generate the 2,800-sample multimodal dataset and screenshots
.venv\Scripts\python.exe src\build_dataset.py

# 2. Train & evaluate all 6 models (Table VI), ablations (Table VII), and statistical tests across seeds [42, 101, 202]
.venv\Scripts\python.exe src\run_experiments.py

# 3. Export ONNX FP32/INT8 models and run standalone edge profiling (Table VIII)
.venv\Scripts\python.exe src\profile_edge.py

# 4. Run adversarial & chronological unseen-campaign evaluation (Table IX)
.venv\Scripts\python.exe src\eval_robustness.py

# 5. Generate measured alert output with attention weights, SHAP, and Grad-CAM (Table X)
.venv\Scripts\python.exe src\generate_alert.py
```

---

## Version History & Changelog

| Version | Date | Environment & Data | Summary of Changes |
| :--- | :---: | :--- | :--- |
| **`v1` (Baseline)** | 2026-12-19 | Local CPU · `2,800` samples (`test N = 360`) | Initial end-to-end training (3 epochs, single `lr = 3.5e-4`, unaugmented PNGs, no modality dropout, strict `>` threshold scan starting at `0.20`). **Issues found via validation diagnostic:** attention collapsed onto screenshots (`alpha_V ≈ 0.90–0.95`), MobileNetV2 learned a sharpness shortcut (degraded benign screenshots scored `p ≈ 0.98`, `-30.62 pp` F1 drop), `URL/text only` collapsed (`0.669` Acc), and `tau` clipped to `0.20` on tied max-F1 plateaus. |
| **`v1.5` (Local Refactor)** | 2026-12-19 | Local CPU (code prepared in `src/`) | Added [`src/config.py`](src/config.py), `log1p` metadata tail compression, on-the-fly screenshot capture augmentations (brightness, contrast, saturation, Gaussian blur, JPEG compression), frozen BN stats on frozen blocks, differential AdamW LRs with warmup + cosine decay, label smoothing (`0.03`), mild metadata noise (`0.04`), per-sample modality dropout, shared-classifier auxiliary loss, attention entropy regularization, `(val_f1, -val_bce)` checkpointing, plateau-midpoint `tau` selection, and frozen `MobileNetV2[:14]` stem caching. Local validation pilot (`seed 42`) hit `1.0000` clean & degraded F1 with balanced attention (`[0.334, 0.319, 0.347]`, shifting `alpha_V` down to `0.266` on degraded images). Full local CPU run was paused in favor of the GPU notebook. |
| **`v2` (Current — GPU Tuned)** | 2026-12-19 | Google Colab T4 (`fp16` AMP) · `1,920` samples (`test N = 240`) | Built self-contained [`MedPhishGuard_GPU_Kaggle_Colab.ipynb`](MedPhishGuard_GPU_Kaggle_Colab.ipynb) with one-time TinyBERT/MobileNetV2 embedding caching, `float32`-safe attention masking (preventing `fp16` `-1e9` NaNs), native XGBoost TreeSHAP fallback, and 12-config validation-only tuning (**best config:** `lr=0.0015, aux_weight=0.3, ent_weight=0.01, dropout=0.15, label_smoothing=0.03`). **Results:** `MedPhishGuard` improved to **`1.000 ± 0.000`** F1/AUC across all 3 seeds, `URL/text only` jumped **`+31.0 pp` Acc**, `Screenshot manipulation` jumped **`+33.33 pp` F1**, `Chronological unseen` jumped **`+14.84 pp` F1**, `tau` centered at **`0.50`**, attention balanced to **`[0.210, 0.300, 0.490]`**, and Grad-CAM shifted to the credential form & CTA button (`55–100%`). |
| **`v3` (Planned)** | — | Colab/Kaggle T4 + Local CPU | (1) Extract `v2` checkpoints and run standalone `src/profile_edge.py` for clean Peak RAM; (2) add mild URL-obfuscation augmentation to close the `-7.34 pp` F1 false-positive dip on `URL obfuscation` / `Combined multimodal attack`; (3) re-run `v2` at full `2,800` samples (`test N = 360`) to match `v1` split size; (4) benchmark on harder/real public datasets (e.g., PhiUSIIL, PhishTank, OpenPhish, Tranco) to move past synthetic ceiling saturation. |

---

## Side-by-Side Results Comparison (`v1` vs. `v2`)

> **Comparison Note:** `v1` was evaluated on `test N = 360` (`2,800` total) and `v2` on `test N = 240` (`1,920` total) with the same domain-separated synthetic generator protocol.

### Table VI — Overall Detection Performance (Mean ± Std over 3 Seeds)

| Model | `v1` Acc (`N=360`) | `v2` Acc (`N=240`) | `v1` Prec | `v2` Prec | `v1` Rec | `v2` Rec | `v1` F1 | `v2` F1 | `v1` ROC-AUC | `v2` ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.948 ± 0.003 | 0.933 ± 0.000 | 0.943 ± 0.011 | 0.929 ± 0.004 | 0.954 ± 0.006 | 0.939 ± 0.005 | 0.948 ± 0.003 | 0.934 ± 0.000 | 0.994 ± 0.000 | 0.988 ± 0.000 |
| XGBoost | 0.997 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.994 ± 0.000 | 1.000 ± 0.000 | 0.997 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| TinyBERT | 0.979 ± 0.016 | 0.994 ± 0.002 | 0.991 ± 0.003 | 0.992 ± 0.000 | 0.967 ± 0.031 | 0.997 ± 0.005 | 0.978 ± 0.016 | 0.994 ± 0.002 | 0.999 ± 0.001 | 1.000 ± 0.000 |
| MobileNetV2 | 0.945 ± 0.040 | 0.949 ± 0.049 | 0.927 ± 0.077 | 0.950 ± 0.086 | 0.972 ± 0.010 | 0.953 ± 0.005 | 0.948 ± 0.037 | 0.950 ± 0.046 | 0.992 ± 0.002 | 0.981 ± 0.002 |
| Static fusion | 0.998 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.996 ± 0.003 | 1.000 ± 0.000 | 0.998 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| **MedPhishGuard** | **0.989 ± 0.014** | **1.000 ± 0.000** | **0.984 ± 0.028** | **1.000 ± 0.000** | **0.994 ± 0.000** | **1.000 ± 0.000** | **0.989 ± 0.014** | **1.000 ± 0.000** | **0.999 ± 0.001** | **1.000 ± 0.000** |

### Table VII — Ablation Study (Mean ± Std over 3 Seeds)

| Configuration | `v1` Accuracy | `v2` Accuracy | `v1` Recall | `v2` Recall | `v1` F1-Score | `v2` F1-Score | $\Delta$ F1 (`v2 - v1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full model | 0.989 ± 0.014 | **1.000 ± 0.000** | 0.994 ± 0.000 | **1.000 ± 0.000** | 0.989 ± 0.014 | **1.000 ± 0.000** | **+1.1 pp** |
| Without URL/text | 0.988 ± 0.016 | **1.000 ± 0.000** | 0.993 ± 0.003 | **1.000 ± 0.000** | 0.988 ± 0.016 | **1.000 ± 0.000** | **+1.2 pp** |
| Without screenshot | 0.967 ± 0.025 | **1.000 ± 0.000** | 0.965 ± 0.023 | **1.000 ± 0.000** | 0.967 ± 0.025 | **1.000 ± 0.000** | **+3.3 pp** |
| Without metadata | 0.978 ± 0.010 | **0.996 ± 0.000** | 0.972 ± 0.010 | **0.992 ± 0.000** | 0.978 ± 0.009 | **0.996 ± 0.000** | **+1.8 pp** |
| URL/text only | 0.669 ± 0.147 | **0.979 ± 0.004** | 0.983 ± 0.020 | 0.967 ± 0.008 | 0.755 ± 0.076 | **0.979 ± 0.004** | **+22.4 pp** |

### Table VIII — Edge Deployment Profiling (ONNX Runtime FP32 & INT8)

| Measurement | `v1` Edge Gateway (FP32, 4t) | `v2` Edge Gateway (FP32, 4t)\* | `v1` Android (INT8, 2t) | `v2` Android (INT8, 2t)\* |
| :--- | :---: | :---: | :---: | :---: |
| Host CPU | Intel64 F6 M186 S3 (standalone) | Colab `x86_64` (in-notebook) | Intel64 F6 M186 S3 (standalone) | Colab `x86_64` (in-notebook) |
| Model size (MB) | 63.85 | 63.88 | 16.40 | 16.42 |
| Peak RAM (MB) | 819.9 | 2996.9\* | 779.5 | 2962.5\* |
| Model inference latency (ms) | 13.09 | 54.72 | 182.47 | 199.72 |
| End-to-end latency (ms) | 19.74 | 69.77 | 188.53 | 208.44 |
| CPU utilization (%) | 81.2 | 96.1 | 86.9 | 93.0 |
| Energy per inference (J) | 0.0888 *(est.)* | 0.3140 *(est.)* | 0.4148 *(est.)* | 0.4586 *(est.)* |

> \* **`v2` Peak RAM note:** Measured inside the shared Colab notebook process (which already held PyTorch, CUDA context, and cached embeddings). Run `src/profile_edge.py` in a clean standalone process after extracting `v2` checkpoints for true ONNX Runtime RAM (~800 MB). Energy is estimated as `end-to-end latency × platform power envelope` (4.5 W Gateway, 2.2 W Android SoC).

### Table IX — Robustness Evaluation (Seed 42)

| Test Condition | `v1` Recall (`tau=0.20`) | `v2` Recall (`tau=0.50`) | `v1` F1-Score | `v2` F1-Score | `v2` Change vs. Clean | $\Delta$ F1 (`v2 - v1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean test samples | 0.9944 | **1.0000** | 0.9728 | **1.0000** | Reference | **+2.72 pp** |
| URL obfuscation | 0.9944 | **1.0000** | 0.9728 | 0.9266 | +0.00 pp Recall / -7.34 pp F1 | -4.62 pp |
| Text modification | 0.9944 | **1.0000** | 0.9728 | **1.0000** | +0.00 pp Recall / +0.00 pp F1 | **+2.72 pp** |
| Screenshot manipulation | 1.0000 | **1.0000** | 0.6667 | **1.0000** | +0.00 pp Recall / +0.00 pp F1 | **+33.33 pp** |
| Combined multimodal attack | 1.0000 | **1.0000** | 0.6667 | **0.9266** | +0.00 pp Recall / -7.34 pp F1 | **+25.99 pp** |
| Chronological unseen campaigns | 0.9900 | **1.0000** | 0.8516 | **1.0000** | +0.00 pp Recall / +0.00 pp F1 | **+14.84 pp** |

### Table X — Measured Example Alert (Seed 42)

| Field | `v1` (`MPG_02221`) | `v2` (`MPG_01481`) |
| :--- | :--- | :--- |
| Classification | Potential phishing (`p = 0.984, tau = 0.20`) | Potential phishing (`p = 0.985, tau = 0.50`) |
| Target URL | `http://193.57.94.178:8080/bioreference/login.php` | `http://64.89.201.250:8080/bioreference/login.php` |
| Attention `[U, V, M]` | `[0.010, 0.954, 0.036]` *(collapsed to screenshot)* | **`[0.210, 0.300, 0.490]`** *(balanced)* |
| Top SHAP Drivers | `reputation_score (+3.644)`, `domain_brand_similarity (+2.788)`, `domain_age_days (+0.668)` | `reputation_score (+3.221)`, `domain_brand_similarity (+2.717)`, `domain_age_days (+0.645)` |
| Grad-CAM Focus | Address bar / header banner (`top 0–30%`) | **Credential / sensitive-input form & CTA button (`55–100%`)** |

### Statistical Validation (Seed 42, Paired McNemar + Holm-Bonferroni)

| Baseline vs. MedPhishGuard | `v1` F1 Diff | `v1` Holm p | `v1` Cohen's g | `v2` A-only / B-only | `v2` F1 Diff | `v2` Raw p | `v2` Holm p | `v2` Cohen's g |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | +0.0275 | 0.2962 | +0.167 | 16 / 0 | **+0.0661** | 0.0000 | **0.0002** | **+0.500** |
| XGBoost | -0.0244 | 0.0195 | -0.500 | 0 / 0 | +0.0000 | 1.0000 | 1.0000 | +0.000 |
| TinyBERT | -0.0103 | 0.4545 | -0.125 | 1 / 0 | +0.0041 | 1.0000 | 1.0000 | +0.500 |
| MobileNetV2 | +0.0220 | 0.3373 | +0.154 | 6 / 0 | +0.0256 | 0.0312 | 0.1250 | +0.500 |
| Static fusion | -0.0244 | 0.0195 | -0.500 | 0 / 0 | +0.0000 | 1.0000 | 1.0000 | +0.000 |

- **`v2` MedPhishGuard Bootstrap 95% CI:** F1 `[1.0000, 1.0000]`, ROC-AUC `[1.0000, 1.0000]` (vs. `v1` F1 `[0.9544, 0.9879]`, ROC-AUC `[0.9953, 0.9998]`).

---

## Limitations & Safety Considerations

- **Synthetic Data Ceiling:** `XGBoost`, `Static fusion`, and `MedPhishGuard` all reached `1.000` on the clean synthetic test split (`v2`, `N = 240`). Real-world hospital traffic and live HTML renders will be harder and are required before claiming deployment superiority over simpler baselines.
- **URL Obfuscation False Positives (`v2`):** Under synthetic URL obfuscation (`cdn.auth-v2.`, query padding, homoglyphs), Recall stays `1.0000` while F1 drops by `7.34 pp` (`0.9266`) due to false positives on obfuscated benign URLs. Mild URL augmentation during training is queued for `v3`.
- **In-Notebook RAM Measurement (`v2`):** Colab Peak RAM (`~2.99 GB`) reflects the shared notebook process; standalone ONNX Runtime profiling via `src/profile_edge.py` should be used for Table VIII memory claims.
- **Decision Support Only:** MedPhishGuard is designed as an analyst and user decision-support layer; unflagged pages should never be presented as guaranteed safe, and alerts must not block emergency clinical workflows.
