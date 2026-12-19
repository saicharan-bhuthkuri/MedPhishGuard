## MedPhishGuard `v4` Results (HARD_REALISTIC mode, test N = 360, chrono N = 400)

### Table VI — Overall Detection Performance (mean ± std over 3 seeds; test N = 360)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.929 ± 0.002 | 0.905 ± 0.000 | 0.957 ± 0.003 | 0.931 ± 0.002 | 0.989 ± 0.001 |
| XGBoost | 0.951 ± 0.004 | 0.924 ± 0.014 | 0.983 ± 0.010 | 0.952 ± 0.004 | 0.995 ± 0.000 |
| TinyBERT | 0.930 ± 0.004 | 0.943 ± 0.023 | 0.915 ± 0.017 | 0.929 ± 0.003 | 0.988 ± 0.000 |
| MobileNetV2 | 0.730 ± 0.032 | 0.685 ± 0.058 | 0.874 ± 0.076 | 0.764 ± 0.008 | 0.883 ± 0.004 |
| Static fusion | 0.958 ± 0.007 | 0.928 ± 0.010 | 0.994 ± 0.006 | 0.960 ± 0.007 | 0.997 ± 0.001 |
| **MedPhishGuard** | 0.983 ± 0.007 | 0.978 ± 0.014 | 0.989 ± 0.000 | 0.983 ± 0.007 | 0.999 ± 0.001 |

### Table VII — Ablation Study (mean ± std over 3 seeds)

| Configuration | Accuracy | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| Full model | 0.983 ± 0.007 | 0.989 ± 0.000 | 0.983 ± 0.007 |
| Without URL/text | 0.950 ± 0.003 | 0.956 ± 0.015 | 0.950 ± 0.003 |
| Without screenshot | 0.961 ± 0.006 | 0.972 ± 0.010 | 0.962 ± 0.005 |
| Without metadata | 0.964 ± 0.003 | 0.974 ± 0.008 | 0.964 ± 0.003 |
| URL/text only | 0.903 ± 0.019 | 0.926 ± 0.062 | 0.905 ± 0.014 |

### Table VIII — Edge Deployment Results (Isolated Subprocess ONNX Runtime FP32 & INT8)

| Measurement | Edge Gateway | Android Device |
| :--- | :---: | :---: |
| Exact device and configuration | ONNX Runtime FP32 (4 threads, isolated subprocess) on x86_64 (simulating Edge Gateway; energy scaled at 4.5 W) | ONNX Runtime INT8 (2 threads, isolated subprocess) on x86_64 (simulating Android SoC; energy scaled at 2.2 W) |
| Model size (MB) | 63.88 | 16.42 |
| Peak RAM (MB) | 696.1 | 647.0 |
| Model inference latency (ms) | 56.11 | 233.18 |
| End-to-end latency (ms) | 62.78 | 237.20 |
| CPU utilization (%) | 97.8 | 83.5 |
| Energy per inference (J) | 0.2825 (est.) | 0.5218 (est.) |

### Table IX — Robustness Results (seed 42, tau = 0.23)

| Test Condition | Recall | F1-Score | Change vs. Clean |
| :--- | :---: | :---: | :---: |
| Clean test samples | 0.9889 | 0.9780 | Reference |
| URL obfuscation | 1.0000 | 0.9704 | +1.11 pp Recall / -0.77 pp F1 |
| Text modification | 0.9889 | 0.9753 | +0.00 pp Recall / -0.27 pp F1 |
| Screenshot manipulation | 0.9944 | 0.9496 | +0.56 pp Recall / -2.84 pp F1 |
| Combined multimodal attack | 1.0000 | 0.9302 | +1.11 pp Recall / -4.78 pp F1 |
| Chronological unseen campaigns | 0.9900 | 0.9659 | +0.11 pp Recall / -1.22 pp F1 |

### Robustness Comparison: MedPhishGuard vs. Static Fusion (seed 42 F1)

| Test Condition | MedPhishGuard F1 | Static Fusion F1 | Attention [U, V, M] |
| :--- | :---: | :---: | :---: |
| Clean test samples | 0.9780 | 0.9677 | `[0.362, 0.272, 0.366]` |
| URL obfuscation | 0.9704 | 0.9424 | `[0.34, 0.276, 0.384]` |
| Text modification | 0.9753 | 0.9677 | `[0.357, 0.274, 0.369]` |
| Screenshot manipulation | 0.9496 | 0.9302 | `[0.368, 0.256, 0.376]` |
| Combined multimodal attack | 0.9302 | 0.8867 | `[0.343, 0.263, 0.394]` |
| Chronological unseen campaigns | 0.9659 | 0.9448 | `[0.369, 0.281, 0.35]` |

### Missing-Modality Stress Comparison (locked clean tau, zero-filled for Static Fusion)

| Condition | MedPhishGuard F1 (AUC) | Static Fusion F1 (AUC) | Gain (pp F1) | Attention [U, V, M] |
| :--- | :---: | :---: | :---: | :---: |
| Missing URL/text | 0.9344 (0.9916) | 0.8376 (0.9649) | +9.67 | `[0.0, 0.385, 0.615]` |
| Missing screenshot | 0.9669 (0.9929) | 0.9415 (0.9930) | +2.54 | `[0.479, 0.0, 0.521]` |
| Missing metadata | 0.9542 (0.9968) | 0.9304 (0.9836) | +2.38 | `[0.591, 0.409, 0.0]` |
| URL/text only (offline) | 0.9293 (0.9822) | 0.8393 (0.9438) | +9.01 | `[1.0, 0.0, 0.0]` |

### Table X — Example Alert (`MPG_02221`)

| Field | Measured Output |
| :--- | :--- |
| Classification | Potential phishing detected (p = 0.986, threshold tau = 0.23) |
| Context | Suspected diagnostic_lab lure impersonating Quest Diagnostics (`MPG_02221`) |
| Evidence | Attention weights [URL/text=0.358, Screenshot=0.306, Metadata=0.336]; Top SHAP drivers: domain_age_days (+1.849), host_len (+1.637), query_param_count (+1.554); Grad-CAM focus: credential / sensitive-input form & CTA button (55-100%); Target URL: `https://questdiagnostics-report-view.org/login?session=11108&verify=1` |
| User guidance | Do not enter credentials or personal health details; verify directly via Quest Diagnostics's independently verified patient app or official contact channel. |

### Table XI — Real-World Public Dataset Check: PhiUSIIL (UCI #967, domain-separated test N = 602)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest (URL only) | 0.9967 | 1.0000 | 0.9932 | 0.9966 | 0.9999 |
| XGBoost (URL + tab) | 0.9967 | 0.9966 | 0.9966 | 0.9966 | 0.9999 |
| TinyBERT (real URL only) | 0.9934 | 1.0000 | 0.9863 | 0.9931 | 0.9995 |

### Statistical Validation (Seed 42, 95% Bootstrap CIs & Holm-Bonferroni McNemar)

- **MedPhishGuard F1 95% CI:** [0.9614, 0.9916] | **ROC-AUC 95% CI:** [0.9973, 0.9998]
- **Best Val-Tuned Config:** `{"lr": 0.0025, "aux_weight": 0.6, "ent_weight": 0.01, "dropout": 0.15, "label_smoothing": 0.03}`

| Baseline | A-only | B-only | F1 Diff (MPG - B) | Raw p | Holm p | Cohen's g |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 24 | 6 | +0.0483 | 0.0014 | 0.0043 | +0.300 |
| XGBoost | 14 | 4 | +0.0267 | 0.0309 | 0.0618 | +0.278 |
| TinyBERT | 23 | 4 | +0.0524 | 0.0003 | 0.0012 | +0.352 |
| MobileNetV2 | 105 | 4 | +0.2230 | 0.0000 | 0.0000 | +0.463 |
| Static fusion | 7 | 3 | +0.0103 | 0.3438 | 0.3438 | +0.200 |