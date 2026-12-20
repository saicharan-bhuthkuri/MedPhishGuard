## MedPhishGuard `v6` Results (HARD_REALISTIC mode, 10,000 samples, 5 seeds, test N = 1250, chrono N = 1500)

### Table VI — Overall Detection Performance (mean ± std over 5 seeds; test N = 1250)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.896 ± 0.001 | 0.858 ± 0.004 | 0.950 ± 0.003 | 0.902 ± 0.001 | 0.981 ± 0.000 |
| XGBoost | 0.980 ± 0.001 | 0.977 ± 0.003 | 0.982 ± 0.005 | 0.980 ± 0.001 | 0.998 ± 0.000 |
| TinyBERT | 0.935 ± 0.005 | 0.972 ± 0.017 | 0.896 ± 0.009 | 0.932 ± 0.004 | 0.990 ± 0.001 |
| MobileNetV2 | 0.803 ± 0.046 | 0.910 ± 0.137 | 0.710 ± 0.095 | 0.785 ± 0.015 | 0.886 ± 0.010 |
| Static fusion | 0.990 ± 0.003 | 0.996 ± 0.002 | 0.984 ± 0.004 | 0.990 ± 0.003 | 1.000 ± 0.000 |
| **MedPhishGuard** | 0.989 ± 0.003 | 0.990 ± 0.004 | 0.988 ± 0.006 | 0.989 ± 0.003 | 0.999 ± 0.000 |

### Table VII — Ablation Study (mean ± std over 5 seeds)

| Configuration | Accuracy | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| Full model | 0.989 ± 0.003 | 0.988 ± 0.006 | 0.989 ± 0.003 |
| Without URL/text | 0.947 ± 0.005 | 0.934 ± 0.008 | 0.947 ± 0.004 |
| Without screenshot | 0.979 ± 0.002 | 0.981 ± 0.008 | 0.979 ± 0.002 |
| Without metadata | 0.955 ± 0.010 | 0.930 ± 0.015 | 0.954 ± 0.010 |
| URL/text only | 0.895 ± 0.017 | 0.922 ± 0.024 | 0.897 ± 0.017 |

### Table VIII — Edge Deployment Results (Isolated Subprocess ONNX Runtime FP32 & INT8)

| Measurement | Edge Gateway | Android Device |
| :--- | :---: | :---: |
| Exact device and configuration | ONNX Runtime FP32 (4 threads, isolated subprocess) on x86_64 (simulating Edge Gateway; energy scaled at 4.5 W) | ONNX Runtime INT8 (2 threads, isolated subprocess) on x86_64 (simulating Android SoC; energy scaled at 2.2 W) |
| Model size (MB) | 63.88 | 16.42 |
| Peak RAM (MB) | 695.5 | 644.2 |
| Model inference latency (ms) | 57.57 | 222.96 |
| End-to-end latency (ms) | 65.53 | 227.96 |
| CPU utilization (%) | 88.7 | 80.0 |
| Energy per inference (J) | 0.2949 (est.) | 0.5015 (est.) |

### Table IX — Multi-Seed Robustness (5 seeds, 10 conditions)

| Test Condition | Recall (mean ± std) | MedPhishGuard F1 (mean ± std) | Static Fusion F1 | Gain (pp) | Attention [U, V, M] | Change vs. Clean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Clean test samples | 0.9878 ± 0.0056 | 0.9888 ± 0.0027 | 0.9900 | -0.12 | `[0.374, 0.285, 0.341]` | Reference |
| URL obfuscation | 0.9808 ± 0.0083 | 0.9791 ± 0.0042 | 0.9813 | -0.23 | `[0.36, 0.289, 0.351]` | -0.70 pp Recall / -0.97 pp F1 |
| IDN / homoglyph URL | 0.9798 ± 0.0083 | 0.9549 ± 0.0115 | 0.9685 | -1.36 | `[0.342, 0.292, 0.365]` | -0.80 pp Recall / -3.39 pp F1 |
| Text modification | 0.9878 ± 0.0056 | 0.9885 ± 0.0028 | 0.9900 | -0.16 | `[0.37, 0.286, 0.344]` | +0.00 pp Recall / -0.03 pp F1 |
| Screenshot manipulation | 0.9738 ± 0.0062 | 0.9803 ± 0.0031 | 0.9829 | -0.25 | `[0.412, 0.206, 0.382]` | -1.41 pp Recall / -0.84 pp F1 |
| Dark-mode screenshot | 0.9622 ± 0.0168 | 0.9746 ± 0.0059 | 0.9792 | -0.46 | `[0.362, 0.307, 0.331]` | -2.56 pp Recall / -1.42 pp F1 |
| Mobile crop / viewport | 0.9872 ± 0.0066 | 0.9858 ± 0.0018 | 0.9832 | +0.26 | `[0.412, 0.211, 0.377]` | -0.06 pp Recall / -0.30 pp F1 |
| QR / banner overlay | 0.9901 ± 0.0112 | 0.9861 ± 0.0044 | 0.9862 | -0.00 | `[0.385, 0.262, 0.353]` | +0.22 pp Recall / -0.27 pp F1 |
| Combined multimodal attack | 0.9629 ± 0.0096 | 0.9667 ± 0.0037 | 0.9700 | -0.32 | `[0.395, 0.211, 0.394]` | -2.50 pp Recall / -2.20 pp F1 |
| Chronological unseen campaigns | 0.9453 ± 0.0113 | 0.9641 ± 0.0034 | 0.9574 | +0.67 | `[0.426, 0.252, 0.322]` | -4.25 pp Recall / -2.47 pp F1 |

### Missing-Modality Stress Comparison (5 seeds, zero-filled for Static Fusion)

| Condition | MedPhishGuard F1 (mean ± std, AUC) | Static Fusion F1 (AUC) | Gain (pp F1) | Attention [U, V, M] |
| :--- | :---: | :---: | :---: | :---: |
| Missing URL/text | 0.9490 ± 0.0063 (0.9907) | 0.9104 (0.9766) | +3.86 | `[0.0, 0.421, 0.579]` |
| Missing screenshot | 0.9784 ± 0.0030 (0.9981) | 0.9676 (0.9978) | +1.09 | `[0.516, 0.0, 0.484]` |
| Missing metadata | 0.9505 ± 0.0059 (0.9937) | 0.8856 (0.9886) | +6.49 | `[0.587, 0.413, 0.0]` |
| URL/text only (offline) | 0.8869 ± 0.0223 (0.9749) | 0.8290 (0.9435) | +5.78 | `[1.0, 0.0, 0.0]` |

### Table X — Example Alert (`MPG_07876`)

| Field | Measured Output |
| :--- | :--- |
| Classification | Potential phishing detected (p = 0.966, threshold tau = 0.53) |
| Context | Suspected diagnostic_lab lure impersonating Dr Lal PathLabs (`MPG_07876`) |
| Evidence | Attention weights [URL/text=0.453, Screenshot=0.360, Metadata=0.187]; Top SHAP drivers: domain_age_days (+1.809), slash_count (+1.400), cert_age_days (+1.114); Grad-CAM focus: credential / sensitive-input form & CTA button (55-100%); Target URL: `https://lalpathlbas-portal.site/signin?ref=lalpathlabs` |
| User guidance | Do not enter credentials or personal health details; verify directly via Dr Lal PathLabs's independently verified patient app or official contact channel. |

### Table XI — Real-World Public Dataset Check: PhiUSIIL (UCI #967, domain-separated test N = 602)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (URL only) | 0.9967 | 1.0000 | 0.9932 | 0.9966 | 0.9999 | 0.9999 |
| XGBoost (URL + tab) | 0.9934 | 0.9898 | 0.9966 | 0.9932 | 0.9999 | 0.9999 |
| TinyBERT (real URL only) | 0.9917 | 0.9966 | 0.9863 | 0.9914 | 0.9997 | 0.9997 |

### Two-Tier Triage, Imbalanced 1:10 Prevalence & Cascaded Edge Gate (Seed 42)

- **Two-tier test (`tau_low=0.53`, `tau_high=0.59`):** auto-pass `49.92%`, gray-zone review `0.32%`, auto-alert `49.76%`, missed phishing `0.64%`, false auto-alert `0.48%`
- **Two-tier chrono:** missed phishing `4.93%`, gray-zone review `0.80%`, false auto-alert `0.67%`
- **Imbalanced 1:10 test (`tau_f1`):** PR-AUC `0.9973 ± 0.0016`, Prec `0.9255`, Rec `0.9935`, FPR `0.800%`
- **Imbalanced 1:10 test (`tau_high`):** Prec `0.9255`, Rec `0.9935`, FPR `0.800%`
- **Cascaded URL+meta gate (`[1,0,1]`):** skips `97.28%` of screenshots; cascaded F1 `0.9856` (vs. full `0.9928`)

### XAI Faithfulness & Failure-Case Summary (Seed 42)

- **Grad-CAM deletion (N=16):** top-25% salient drop `+0.0254` vs. random-25% drop `-0.0384`
- **SHAP top-1 deletion (N=30):** mean prob drop `+0.0124`; top-3 counts: `{'slash_count': 18, 'hyphen_count': 17, 'host_len': 12, 'domain_age_days': 10, 'url_len': 9, 'cert_age_days': 6}`
- **Hardest phishing sample:** `MPG_08044` (`p=0.2805`, error=True)
- **Hardest benign sample:** `MPG_07256` (`p=0.9546`, error=True)

### Overfitting Gap & Early Stopping Summary (Seed 42, Clean Train vs. Val)

| Model | Best / Stopped Ep | Train F1 | Val F1 | Gap F1 | Train BCE | Val BCE | Gap BCE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TinyBERT | 21 / 27 | 0.9481 | 0.9511 | -0.0030 | 0.0884 | 0.1122 | +0.0238 |
| MobileNetV2 | 14 / 20 | 0.8096 | 0.8229 | -0.0133 | 0.3255 | 0.3311 | +0.0056 |
| Static fusion | 10 / 16 | 0.9886 | 0.9888 | -0.0002 | 0.0494 | 0.0497 | +0.0003 |
| MedPhishGuard | 10 / 16 | 0.9915 | 0.9904 | +0.0011 | 0.0423 | 0.0484 | +0.0061 |

### Leakage Audit & Statistical Validation

- **Duplicate exact URLs (within & across splits):** `0` (assertions passed)
- **MedPhishGuard F1 95% CI (seed 42):** [0.9874, 0.9969] | **ROC-AUC 95% CI:** [0.9993, 1.0000]
- **Best Val-Tuned Config:** `{"lr": 0.0025, "aux_weight": 0.6, "ent_weight": 0.01, "dropout": 0.25, "label_smoothing": 0.03}`

| Baseline | A-only | B-only | Seed-42 F1 Diff | Raw p | Holm p | Cohen's g | 5-Seed Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 128 | 7 | +0.0916 | 0.0000 | 0.0000 | +0.448 | 5/5 (+0.0871±0.0033) |
| XGBoost | 24 | 9 | +0.0119 | 0.0135 | 0.0271 | +0.227 | 5/5 (+0.0091±0.0018) |
| TinyBERT | 77 | 5 | +0.0609 | 0.0000 | 0.0000 | +0.439 | 5/5 (+0.0568±0.0053) |
| MobileNetV2 | 210 | 5 | +0.1994 | 0.0000 | 0.0000 | +0.477 | 5/5 (+0.2040±0.0146) |
| Static fusion | 8 | 4 | +0.0032 | 0.3877 | 0.3877 | +0.167 | 2/5 (-0.0012±0.0041) |