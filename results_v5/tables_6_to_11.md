## MedPhishGuard `v5` Results (HARD_REALISTIC mode, test N = 360, chrono N = 400)

### Table VI — Overall Detection Performance (mean ± std over 3 seeds; test N = 360)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.931 ± 0.002 | 0.905 ± 0.020 | 0.965 ± 0.026 | 0.934 ± 0.002 | 0.990 ± 0.000 |
| XGBoost | 0.967 ± 0.003 | 0.960 ± 0.012 | 0.974 ± 0.008 | 0.967 ± 0.002 | 0.996 ± 0.000 |
| TinyBERT | 0.923 ± 0.008 | 0.956 ± 0.029 | 0.889 ± 0.039 | 0.920 ± 0.011 | 0.985 ± 0.001 |
| MobileNetV2 | 0.750 ± 0.038 | 0.701 ± 0.064 | 0.893 ± 0.063 | 0.782 ± 0.014 | 0.895 ± 0.018 |
| Static fusion | 0.965 ± 0.004 | 0.953 ± 0.006 | 0.978 ± 0.006 | 0.965 ± 0.004 | 0.997 ± 0.001 |
| **MedPhishGuard** | 0.988 ± 0.003 | 0.993 ± 0.003 | 0.983 ± 0.006 | 0.988 ± 0.003 | 0.999 ± 0.000 |

### Table VII — Ablation Study (mean ± std over 3 seeds)

| Configuration | Accuracy | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| Full model | 0.988 ± 0.003 | 0.983 ± 0.006 | 0.988 ± 0.003 |
| Without URL/text | 0.931 ± 0.007 | 0.919 ± 0.017 | 0.930 ± 0.008 |
| Without screenshot | 0.968 ± 0.003 | 0.959 ± 0.017 | 0.967 ± 0.004 |
| Without metadata | 0.981 ± 0.003 | 0.972 ± 0.006 | 0.980 ± 0.003 |
| URL/text only | 0.912 ± 0.004 | 0.893 ± 0.055 | 0.910 ± 0.004 |

### Table VIII — Edge Deployment Results (Isolated Subprocess ONNX Runtime FP32 & INT8)

| Measurement | Edge Gateway | Android Device |
| :--- | :---: | :---: |
| Exact device and configuration | ONNX Runtime FP32 (4 threads, isolated subprocess) on x86_64 (simulating Edge Gateway; energy scaled at 4.5 W) | ONNX Runtime INT8 (2 threads, isolated subprocess) on x86_64 (simulating Android SoC; energy scaled at 2.2 W) |
| Model size (MB) | 63.88 | 16.42 |
| Peak RAM (MB) | 696.1 | 645.9 |
| Model inference latency (ms) | 84.02 | 227.74 |
| End-to-end latency (ms) | 94.23 | 231.92 |
| CPU utilization (%) | 55.5 | 70.9 |
| Energy per inference (J) | 0.4240 (est.) | 0.5102 (est.) |

### Table IX — Robustness Results (seed 42, tau = 0.76)

| Test Condition | Recall | F1-Score | Change vs. Clean |
| :--- | :---: | :---: | :---: |
| Clean test samples | 0.9778 | 0.9860 | Reference |
| URL obfuscation | 0.9722 | 0.9777 | -0.56 pp Recall / -0.83 pp F1 |
| Text modification | 0.9778 | 0.9860 | +0.00 pp Recall / +0.00 pp F1 |
| Screenshot manipulation | 0.9500 | 0.9716 | -2.78 pp Recall / -1.44 pp F1 |
| Combined multimodal attack | 0.9389 | 0.9602 | -3.89 pp Recall / -2.58 pp F1 |
| Chronological unseen campaigns | 0.9350 | 0.9517 | -4.28 pp Recall / -3.43 pp F1 |

### Robustness Comparison: MedPhishGuard vs. Static Fusion (seed 42 F1)

| Test Condition | MedPhishGuard F1 | Static Fusion F1 | Attention [U, V, M] |
| :--- | :---: | :---: | :---: |
| Clean test samples | 0.9860 | 0.9617 | `[0.39, 0.237, 0.373]` |
| URL obfuscation | 0.9777 | 0.9393 | `[0.379, 0.239, 0.382]` |
| Text modification | 0.9860 | 0.9617 | `[0.388, 0.237, 0.374]` |
| Screenshot manipulation | 0.9716 | 0.9646 | `[0.428, 0.157, 0.415]` |
| Combined multimodal attack | 0.9602 | 0.9299 | `[0.415, 0.16, 0.425]` |
| Chronological unseen campaigns | 0.9517 | 0.9366 | `[0.401, 0.238, 0.361]` |

### Missing-Modality Stress Comparison (locked clean tau, zero-filled for Static Fusion)

| Condition | MedPhishGuard F1 (AUC) | Static Fusion F1 (AUC) | Gain (pp F1) | Attention [U, V, M] |
| :--- | :---: | :---: | :---: | :---: |
| Missing URL/text | 0.9096 (0.9829) | 0.8724 (0.9626) | +3.72 | `[0.0, 0.366, 0.634]` |
| Missing screenshot | 0.9570 (0.9964) | 0.9493 (0.9936) | +0.77 | `[0.508, 0.0, 0.492]` |
| Missing metadata | 0.9775 (0.9979) | 0.9075 (0.9778) | +7.01 | `[0.637, 0.363, 0.0]` |
| URL/text only (offline) | 0.8976 (0.9815) | 0.8424 (0.9519) | +5.52 | `[1.0, 0.0, 0.0]` |

### Table X — Example Alert (`MPG_02221`)

| Field | Measured Output |
| :--- | :--- |
| Classification | Potential phishing detected (p = 0.995, threshold tau = 0.76) |
| Context | Suspected diagnostic_lab lure impersonating Quest Diagnostics (`MPG_02221`) |
| Evidence | Attention weights [URL/text=0.300, Screenshot=0.396, Metadata=0.304]; Top SHAP drivers: host_len (+2.677), domain_age_days (+2.147), domain_brand_similarity (+0.999); Grad-CAM focus: credential / sensitive-input form & CTA button (55-100%); Target URL: `https://questdiagnostics.telemed-gateway.com/auth/portal/confirm` |
| User guidance | Do not enter credentials or personal health details; verify directly via Quest Diagnostics's independently verified patient app or official contact channel. |

### Table XI — Real-World Public Dataset Check: PhiUSIIL (UCI #967, domain-separated test N = 602)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (URL only) | 0.9967 | 1.0000 | 0.9932 | 0.9966 | 0.9999 |
| XGBoost (URL + tab) | 0.9967 | 0.9966 | 0.9966 | 0.9966 | 0.9999 |
| TinyBERT (real URL only) | 0.9917 | 0.9966 | 0.9863 | 0.9914 | 0.9994 |

### Overfitting Gap & Early Stopping Summary (Seed 42, Clean Train vs. Val)

| Model | Best / Stopped Ep | Train F1 | Val F1 | Gap F1 | Train BCE | Val BCE | Gap BCE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TinyBERT | 14 / 20 | 0.9319 | 0.9118 | +0.0201 | 0.1496 | 0.2233 | +0.0736 |
| MobileNetV2 | 3 / 9 | 0.7873 | 0.8323 | -0.0450 | 0.4839 | 0.4555 | -0.0283 |
| Static fusion | 12 / 18 | 0.9947 | 0.9889 | +0.0058 | 0.0374 | 0.0627 | +0.0253 |
| MedPhishGuard | 29 / 32 | 0.9922 | 0.9944 | -0.0022 | 0.0300 | 0.0430 | +0.0129 |

### Leakage Audit & Precision-Constrained Operating Point

- **Duplicate exact URLs (within & across splits):** `0` (assertions passed)
- **Low-FPR check (`val prec >= 0.95`):** `tau = 0.72` → Test Prec `0.9888`, Rec `0.9833`, F1 `0.9861`

### Statistical Validation (Seed 42, 95% Bootstrap CIs & Holm-Bonferroni McNemar)

- **MedPhishGuard F1 95% CI:** [0.9731, 0.9972] | **ROC-AUC 95% CI:** [0.9979, 1.0000]
- **Best Val-Tuned Config:** `{"lr": 0.0025, "aux_weight": 0.6, "ent_weight": 0.01, "dropout": 0.15, "label_smoothing": 0.03}`

| Baseline | A-only | B-only | F1 Diff (MPG - B) | Raw p | Holm p | Cohen's g |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 24 | 4 | +0.0541 | 0.0002 | 0.0005 | +0.357 |
| XGBoost | 10 | 2 | +0.0214 | 0.0386 | 0.0449 | +0.333 |
| TinyBERT | 29 | 3 | +0.0780 | 0.0000 | 0.0000 | +0.406 |
| MobileNetV2 | 74 | 3 | +0.1903 | 0.0000 | 0.0000 | +0.461 |
| Static fusion | 11 | 2 | +0.0242 | 0.0225 | 0.0449 | +0.346 |