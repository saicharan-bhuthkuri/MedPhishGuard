## MedPhishGuard `v3` Results (STANDARD mode, test N = 360, chrono N = 400)

### Table VI — Overall Detection Performance (mean ± std over 3 seeds; test N = 360)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.948 ± 0.003 | 0.943 ± 0.011 | 0.954 ± 0.006 | 0.948 ± 0.003 | 0.994 ± 0.000 |
| XGBoost | 0.997 ± 0.000 | 1.000 ± 0.000 | 0.994 ± 0.000 | 0.997 ± 0.000 | 1.000 ± 0.000 |
| TinyBERT | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| MobileNetV2 | 0.974 ± 0.002 | 1.000 ± 0.000 | 0.948 ± 0.003 | 0.973 ± 0.002 | 0.979 ± 0.001 |
| Static fusion | 0.997 ± 0.003 | 1.000 ± 0.000 | 0.994 ± 0.006 | 0.997 ± 0.003 | 1.000 ± 0.000 |
| **MedPhishGuard** | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

### Table VII — Ablation Study (mean ± std over 3 seeds)

| Configuration | Accuracy | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| Full model | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Without URL/text | 0.999 ± 0.002 | 0.998 ± 0.003 | 0.999 ± 0.002 |
| Without screenshot | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Without metadata | 0.993 ± 0.013 | 1.000 ± 0.000 | 0.993 ± 0.013 |
| URL/text only | 0.993 ± 0.011 | 1.000 ± 0.000 | 0.993 ± 0.010 |

### Table VIII — Edge Deployment Results (Isolated Subprocess ONNX Runtime FP32 & INT8)

| Measurement | Edge Gateway | Android Device |
| :--- | :---: | :---: |
| Exact device and configuration | ONNX Runtime FP32 (4 threads, isolated subprocess) on x86_64 (simulating Edge Gateway; energy scaled at 4.5 W) | ONNX Runtime INT8 (2 threads, isolated subprocess) on x86_64 (simulating Android SoC; energy scaled at 2.2 W) |
| Model size (MB) | 63.88 | 16.42 |
| Peak RAM (MB) | 696.2 | 646.3 |
| Model inference latency (ms) | 62.17 | 216.97 |
| End-to-end latency (ms) | 70.44 | 221.12 |
| CPU utilization (%) | 80.7 | 78.8 |
| Energy per inference (J) | 0.3170 (est.) | 0.4865 (est.) |

### Table IX — Robustness Results (seed 42, tau = 0.50)

| Test Condition | Recall | F1-Score | Change vs. Clean |
| :--- | :---: | :---: | :---: |
| Clean test samples | 1.0000 | 1.0000 | Reference |
| URL obfuscation | 1.0000 | 1.0000 | +0.00 pp Recall / +0.00 pp F1 |
| Text modification | 1.0000 | 1.0000 | +0.00 pp Recall / +0.00 pp F1 |
| Screenshot manipulation | 1.0000 | 1.0000 | +0.00 pp Recall / +0.00 pp F1 |
| Combined multimodal attack | 1.0000 | 1.0000 | +0.00 pp Recall / +0.00 pp F1 |
| Chronological unseen campaigns | 1.0000 | 1.0000 | +0.00 pp Recall / +0.00 pp F1 |

### Robustness Comparison: MedPhishGuard vs. Static Fusion (seed 42 F1)

| Test Condition | MedPhishGuard F1 | Static Fusion F1 | Attention [U, V, M] |
| :--- | :---: | :---: | :---: |
| Clean test samples | 1.0000 | 0.9972 | `[0.385, 0.165, 0.45]` |
| URL obfuscation | 1.0000 | 0.9972 | `[0.358, 0.173, 0.47]` |
| Text modification | 1.0000 | 0.9972 | `[0.385, 0.165, 0.45]` |
| Screenshot manipulation | 1.0000 | 0.9972 | `[0.411, 0.11, 0.479]` |
| Combined multimodal attack | 1.0000 | 0.9972 | `[0.381, 0.116, 0.503]` |
| Chronological unseen campaigns | 1.0000 | 0.9975 | `[0.35, 0.174, 0.477]` |

### Table X — Example Alert (`MPG_02221`)

| Field | Measured Output |
| :--- | :--- |
| Classification | Potential phishing detected (p = 0.974, threshold tau = 0.50) |
| Context | Fake medical-report notification impersonating BioReference (`MPG_02221`) |
| Evidence | Attention weights [URL/text=0.423, Screenshot=0.064, Metadata=0.513]; Top SHAP drivers: reputation_score (+3.866), domain_brand_similarity (+2.707), domain_age_days (+0.584); Grad-CAM focus: address bar / header banner (top 0-30%); Target URL: `http://193.57.94.178:8080/bioreference/login.php` |
| User guidance | Do not enter credentials or personal health details; verify directly via BioReference's independently verified patient app or official contact channel. |

### Statistical Validation (Seed 42, 95% Bootstrap CIs & Holm-Bonferroni McNemar)

- **MedPhishGuard F1 95% CI:** [1.0000, 1.0000] | **ROC-AUC 95% CI:** [1.0000, 1.0000]
- **Best Val-Tuned Config:** `{"lr": 0.0015, "aux_weight": 0.6, "ent_weight": 0.01, "dropout": 0.25, "label_smoothing": 0.03}`

| Baseline | A-only | B-only | F1 Diff (MPG - B) | Raw p | Holm p | Cohen's g |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 20 | 0 | +0.0546 | 0.0000 | 0.0000 | +0.500 |
| XGBoost | 1 | 0 | +0.0028 | 1.0000 | 1.0000 | +0.500 |
| TinyBERT | 0 | 0 | +0.0000 | 1.0000 | 1.0000 | +0.000 |
| MobileNetV2 | 10 | 0 | +0.0286 | 0.0020 | 0.0078 | +0.500 |
| Static fusion | 1 | 0 | +0.0028 | 1.0000 | 1.0000 | +0.500 |