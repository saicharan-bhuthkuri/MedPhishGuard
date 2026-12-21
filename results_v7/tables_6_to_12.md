## MedPhishGuard `v7` Results (HARD_REALISTIC mode, 10,000 samples, 5 seeds, test N = 1250, chrono N = 1500)

### Table VI — Overall Detection Performance (mean ± std over 5 seeds; test N = 1250)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.896 ± 0.001 | 0.855 ± 0.004 | 0.953 ± 0.004 | 0.901 ± 0.001 | 0.981 ± 0.000 |
| XGBoost | 0.979 ± 0.002 | 0.977 ± 0.001 | 0.981 ± 0.003 | 0.979 ± 0.002 | 0.998 ± 0.000 |
| TinyBERT | 0.934 ± 0.007 | 0.968 ± 0.023 | 0.898 ± 0.010 | 0.931 ± 0.006 | 0.990 ± 0.001 |
| MobileNetV2 | 0.815 ± 0.022 | 0.923 ± 0.092 | 0.698 ± 0.042 | 0.790 ± 0.010 | 0.888 ± 0.009 |
| Static fusion | 0.991 ± 0.002 | 0.996 ± 0.003 | 0.986 ± 0.004 | 0.991 ± 0.002 | 1.000 ± 0.000 |
| **MedPhishGuard** | 0.986 ± 0.003 | 0.996 ± 0.001 | 0.977 ± 0.007 | 0.986 ± 0.003 | 1.000 ± 0.000 |

### Table VII — Ablation Study (mean ± std over 5 seeds)

| Configuration | Accuracy | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| Full model | 0.986 ± 0.003 | 0.977 ± 0.007 | 0.986 ± 0.003 |
| Without URL/text | 0.947 ± 0.002 | 0.930 ± 0.013 | 0.946 ± 0.003 |
| Without screenshot | 0.979 ± 0.005 | 0.969 ± 0.012 | 0.979 ± 0.005 |
| Without metadata | 0.961 ± 0.004 | 0.928 ± 0.013 | 0.960 ± 0.005 |
| URL/text only | 0.917 ± 0.008 | 0.908 ± 0.017 | 0.916 ± 0.008 |

### Table VIII — Edge Deployment Results (Isolated Subprocess ONNX Runtime FP32 & INT8)

| Measurement | Edge Gateway | Android Device |
| :--- | :---: | :---: |
| Exact device and configuration | ONNX Runtime FP32 (4 threads, isolated subprocess) on x86_64 (simulating Edge Gateway; energy scaled at 4.5 W) | ONNX Runtime INT8 (2 threads, isolated subprocess) on x86_64 (simulating Android SoC; energy scaled at 2.2 W) |
| Model size (MB) | 63.88 | 16.42 |
| Peak RAM (MB) | 694.9 | 643.7 |
| Model inference latency (ms) | 83.34 | 208.65 |
| End-to-end latency (ms) | 94.72 | 212.83 |
| CPU utilization (%) | 61.0 | 79.5 |
| Energy per inference (J) | 0.4262 (est.) | 0.4682 (est.) |

### Table IX — Multi-Seed Robustness (5 seeds, 10 conditions)

| Test Condition | Recall (mean ± std) | MedPhishGuard F1 (mean ± std) | Static Fusion F1 | Gain (pp) | Attention [U, V, M] | Change vs. Clean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean test samples | 0.9766 ± 0.0072 | 0.9861 ± 0.0035 | 0.9908 | -0.47 | `[0.353, 0.3, 0.347]` | Reference |
| URL obfuscation | 0.9750 ± 0.0092 | 0.9804 ± 0.0034 | 0.9829 | -0.26 | `[0.349, 0.301, 0.35]` | -0.16 pp Recall / -0.57 pp F1 |
| IDN / homoglyph URL (both cls) | 0.9693 ± 0.0098 | 0.9801 ± 0.0050 | 0.9863 | -0.63 | `[0.33, 0.309, 0.361]` | -0.74 pp Recall / -0.60 pp F1 |
| IDN / homoglyph (phish-only) | 0.9693 ± 0.0098 | 0.9823 ± 0.0049 | 0.9887 | -0.64 | `[0.338, 0.306, 0.356]` | -0.74 pp Recall / -0.38 pp F1 |
| Text modification | 0.9763 ± 0.0069 | 0.9859 ± 0.0033 | 0.9902 | -0.43 | `[0.35, 0.301, 0.348]` | -0.03 pp Recall / -0.02 pp F1 |
| Screenshot manipulation | 0.9533 ± 0.0211 | 0.9736 ± 0.0108 | 0.9837 | -1.01 | `[0.376, 0.252, 0.372]` | -2.34 pp Recall / -1.25 pp F1 |
| Dark-mode screenshot | 0.9424 ± 0.0213 | 0.9688 ± 0.0109 | 0.9824 | -1.36 | `[0.34, 0.326, 0.334]` | -3.42 pp Recall / -1.73 pp F1 |
| Mobile crop / viewport | 0.9766 ± 0.0094 | 0.9851 ± 0.0043 | 0.9855 | -0.03 | `[0.377, 0.251, 0.372]` | +0.00 pp Recall / -0.10 pp F1 |
| QR / banner overlay | 0.9750 ± 0.0190 | 0.9839 ± 0.0086 | 0.9862 | -0.23 | `[0.355, 0.295, 0.35]` | -0.16 pp Recall / -0.22 pp F1 |
| Combined multimodal attack | 0.9469 ± 0.0272 | 0.9638 ± 0.0132 | 0.9743 | -1.04 | `[0.371, 0.253, 0.375]` | -2.98 pp Recall / -2.23 pp F1 |
| Chronological unseen campaigns | 0.9323 ± 0.0181 | 0.9625 ± 0.0079 | 0.9607 | +0.18 | `[0.388, 0.276, 0.336]` | -4.44 pp Recall / -2.36 pp F1 |

### Missing-Modality Stress Comparison (5 seeds, zero-filled for Static Fusion)

| Condition | MedPhishGuard F1 (mean ± std, AUC) | Static Fusion F1 (AUC) | Gain (pp F1) | Attention [U, V, M] |
| :--- | :---: | :---: | :---: | :---: |
| Missing URL/text | 0.9425 ± 0.0074 (0.9915) | 0.9163 (0.9769) | +2.62 | `[0.0, 0.451, 0.549]` |
| Missing screenshot | 0.9765 ± 0.0053 (0.9986) | 0.9757 (0.9980) | +0.08 | `[0.502, 0.0, 0.498]` |
| Missing metadata | 0.9643 ± 0.0050 (0.9956) | 0.9209 (0.9896) | +4.34 | `[0.55, 0.45, 0.0]` |
| URL/text only (offline) | 0.9195 ± 0.0099 (0.9846) | 0.8399 (0.9475) | +7.96 | `[1.0, 0.0, 0.0]` |

### Table X — Example Alert (`MPG_07876`)

| Field | Measured Output |
| :--- | :--- |
| Classification | Potential phishing detected (p = 0.913, threshold tau = 0.42) |
| Context | Suspected diagnostic_lab lure impersonating Dr Lal PathLabs (`MPG_07876`) |
| Evidence | Attention weights [URL/text=0.364, Screenshot=0.367, Metadata=0.269]; Top SHAP drivers: domain_age_days (+1.802), slash_count (+1.299), cert_age_days (+1.179); Grad-CAM focus: credential / sensitive-input form & CTA button (55-100%); Target URL: `https://lalpathlbas-portal.site/signin?ref=lalpathlabs` |
| User guidance | Do not enter credentials or personal health details; verify directly via Dr Lal PathLabs's independently verified patient app or official contact channel. |

### Table XI — Real-World Public Dataset Check: PhiUSIIL (UCI #967, domain-separated test N = 602)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (URL only) | 0.9967 | 1.0000 | 0.9932 | 0.9966 | 0.9998 | 0.9998 |
| XGBoost (URL + tab) | 0.9950 | 0.9932 | 0.9966 | 0.9949 | 0.9999 | 0.9999 |
| TinyBERT (real URL only) | 0.9934 | 1.0000 | 0.9863 | 0.9931 | 0.9996 | 0.9996 |

### Two-Tier Triage, Imbalanced 1:10 Prevalence & Cascaded Edge Gate (Seed 42)

- **Two-tier test (`tau_low=0.42`, `tau_high=0.42`):** auto-pass `50.56%`, gray-zone review `0.00%`, auto-alert `49.44%`, missed phishing `1.60%`, false auto-alert `0.48%`
- **Two-tier chrono:** missed phishing `5.47%`, gray-zone review `0.00%`, false auto-alert `1.07%`
- **Imbalanced 1:10 test (`tau_f1`):** PR-AUC `0.9957 ± 0.0030`, Prec `0.9536`, Rec `0.9848`, FPR `0.479%`
- **Imbalanced 1:10 test (`tau_high`):** Prec `0.9536`, Rec `0.9848`, FPR `0.479%`
- **Cascaded URL+meta gate (`[1,0,1]`):** skips `97.52%` of screenshots; cascaded F1 `0.9815` (vs. full `0.9895`)

### XAI Faithfulness & Failure-Case Summary (Seed 42)

- **Grad-CAM deletion (N=16):** top-25% salient drop `+0.0249` vs. random-25% drop `-0.0669`
- **SHAP top-1 deletion (N=30):** mean prob drop `+0.0270`; top-3 counts: `{'slash_count': 19, 'hyphen_count': 14, 'host_len': 12, 'url_len': 10, 'domain_age_days': 10, 'cert_age_days': 6}`
- **Hardest phishing sample:** `MPG_08044` (`p=0.0544`, error=True)
- **Hardest benign sample:** `MPG_07256` (`p=0.9233`, error=True)

### Overfitting Gap & Early Stopping Summary (Seed 42, Clean Train vs. Val)

| Model | Best / Stopped Ep | Train F1 | Val F1 | Gap F1 | Train BCE | Val BCE | Gap BCE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TinyBERT | 17 / 23 | 0.9442 | 0.9501 | -0.0059 | 0.1022 | 0.1396 | +0.0374 |
| MobileNetV2 | 12 / 18 | 0.8026 | 0.8260 | -0.0234 | 0.3313 | 0.3326 | +0.0014 |
| Static fusion | 26 / 32 | 0.9948 | 0.9895 | +0.0053 | 0.0223 | 0.0409 | +0.0185 |
| MedPhishGuard | 12 / 18 | 0.9918 | 0.9912 | +0.0006 | 0.0426 | 0.0479 | +0.0053 |

### Leakage Audit & Statistical Validation

- **Duplicate exact URLs (within & across splits):** `0` (assertions passed)
- **MedPhishGuard F1 95% CI (seed 42):** [0.9835, 0.9945] | **ROC-AUC 95% CI:** [0.9989, 0.9999]
- **Best Val-Tuned Config:** `{"lr": 0.0025, "aux_weight": 0.6, "ent_weight": 0.03, "dropout": 0.25, "label_smoothing": 0.03}`

| Baseline | A-only | B-only | Seed-42 F1 Diff | Raw p | Holm p | Cohen's g | 5-Seed Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 127 | 10 | +0.0883 | 0.0000 | 0.0000 | +0.427 | 5/5 (+0.0849±0.0037) |
| XGBoost | 24 | 12 | +0.0095 | 0.0652 | 0.1305 | +0.167 | 5/5 (+0.0069±0.0037) |
| TinyBERT | 65 | 6 | +0.0505 | 0.0000 | 0.0000 | +0.415 | 5/5 (+0.0547±0.0068) |
| MobileNetV2 | 243 | 4 | +0.2017 | 0.0000 | 0.0000 | +0.484 | 5/5 (+0.1956±0.0124) |
| Static fusion | 2 | 5 | -0.0024 | 0.4531 | 0.4531 | -0.214 | 0/5 (-0.0047±0.0023) |