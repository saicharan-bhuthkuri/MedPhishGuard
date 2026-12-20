#import "@preview/charged-ieee:0.1.4": ieee

#set page(
  footer: context {
    let page_num = counter(page).get().first()
    align(center, text(size: 9pt)[#page_num])
  }
)

#show: ieee.with(
  title: [MedPhishGuard: An Explainable and Lightweight Multimodal AI Framework for Detecting Phishing Attacks in Healthcare IoT and Wearable Medical Device Environments],
  abstract: [
    Wearable monitors, remote-monitoring gateways and cloud patient portals now sit inside the daily routine of many patients and clinicians. The same connectivity that makes continuous care possible also gives attackers more ways in, and phishing is among the cheapest. Fraudulent SMS messages, emails, QR codes and app notifications can pose as a hospital, a diagnostic laboratory, an insurer or a device manufacturer, and send the recipient to a cloned portal built to harvest credentials or confidential health information.
    We propose MedPhishGuard, a lightweight and explainable multimodal framework for detecting such attacks in healthcare Internet of Things (IoT) environments. It draws on three kinds of evidence: the URL together with the notification text, a screenshot of the destination page, and domain-security metadata. A compact transformer encoder handles the URL and text, MobileNetV2 encodes the screenshot, and a multilayer perceptron handles the metadata. An adaptive attention layer weights the three representations before a sigmoid classifier outputs a phishing probability. SHAP, Grad-CAM and modality-level attention weights are provided so that an analyst can see why a page was flagged. The design also considers edge inference, resource limits, privacy, intermittent connectivity, adversarial manipulation, and drift in phishing campaigns over time. Evaluation is specified on public phishing datasets and a separately curated healthcare-themed collection. In a scaled, deduplicated, domain-separated synthetic stress benchmark (`v6` `HARD_REALISTIC`, 10,000 samples, 0 duplicate URLs, 41 main + 12 unseen future brands, test $N = 1,250$, chronological holdout $N = 1,500$; five random seeds) featuring shared ambiguous notification phrasing, 25–30% missing metadata, compromised older domains, and 50% high-fidelity visual clones, the tuned MedPhishGuard framework achieved 0.989 ± 0.003 F1 (0.990 ± 0.004 Precision, 0.988 ± 0.006 Recall, 0.999 ± 0.000 ROC-AUC) with near-zero generalization gap (`gap_f1 = +0.0011`, `gap_bce = +0.0061`). It beat Random Forest, XGBoost (`p_holm = 0.0271`), TinyBERT, and MobileNetV2 across 5/5 seeds (`p_holm < 0.05`) while tying Static fusion on clean fully-observed data (`0.989` vs. `0.990` F1, `p_holm = 0.3877`), and decisively outperformed zero-filled Static fusion across all four missing-modality conditions (up to +6.49 pp F1) and chronological unseen campaigns (+0.67 pp). Under a 1:10 phishing-to-benign prevalence simulation, MedPhishGuard reached 0.9973 ± 0.0016 PR-AUC (0.800% FPR), while a cascaded URL+metadata gate skipped 97.28% of screenshots (0.9856 F1) and isolated ONNX Runtime profiling measured 695.5 MB (FP32) / 644.2 MB (INT8) Peak RAM. On a domain-separated subset of real-world PhiUSIIL URLs ($N = 602$), TinyBERT reached 0.9914 F1 (0.9997 PR-AUC). Validation on live multimodal healthcare captures and physical edge hardware remains necessary before operational claims can be made.
  ],
  authors: (
    (
      name: "Gaddam Lakshmi",
      department: [Department of Artificial Intelligence & Machine Learning],
      organization: [Trinity College of Engineering and Technology],
      location: [Peddapalli, India],
      email: "laxmi81.gaddam@gmail.com ",
    ),
  ),
  index-terms: (
    "Healthcare IoT",
    "Internet of Medical Things",
    "phishing detection",
    "wearable medical devices",
    "multimodal deep learning",
    "explainable AI",
    "TinyBERT",
    "MobileNetV2",
    "attention fusion",
    "edge computing",
    "cybersecurity",
  ),
)

= Introduction

== Background
Connected devices have become part of routine clinical and home care. Smartwatches, continuous glucose monitors, networked blood-pressure cuffs, remote-monitoring gateways, smart insulin-delivery systems and patient portals all pass data between wearables, phones, hospital networks and cloud services.

Every one of those links is also a route for attack. A patient might receive a text saying that a lab report is ready, that a prescription is due for renewal, or that a wearable needs to be re-synchronized, followed by a link. If the link leads to a convincing copy of the hospital portal, whatever the patient types in, whether a password, an insurance number or card details, goes straight to the attacker.

== Problem Statement
Most deployed phishing defences lean on URL blacklists, domain reputation or features derived from the URL string. These work well against known threats but tend to miss newly registered domains, shortened links, brand impersonation and pages that visually clone a legitimate portal. Screenshot-based detection has weaknesses of its own: it fails when the page cannot be fetched, and it can be fooled when the page's appearance is altered. Healthcare IoT adds further constraints, since detection may have to run on a phone or gateway with limited CPU, memory and battery, unreliable connectivity and strict privacy obligations.

The problem addressed here is therefore how to build and evaluate a phishing detector that uses URL/text, visual and domain evidence together, copes with healthcare-specific lures, and stays within the resource limits of edge devices.

== Practical Threat Scenario
Consider a patient who uses a wearable monitor paired with a mobile app. A message arrives saying that a medical report is ready, with a link to view it. The link opens a page that imitates the hospital's portal. If the patient logs in, the attacker captures the credentials and can try them against real healthcare services. MedPhishGuard is meant to screen both the message and its destination before any credentials are entered.

== Research Objectives
- Detect healthcare-themed phishing messages, malicious URLs and cloned medical portals.
- Build lightweight feature-extraction branches for URL/text, screenshots and domain metadata.
- Design an adaptive attention-based fusion module and compare it with single-modality and static-fusion baselines.
- Produce interpretable evidence through SHAP, Grad-CAM and modality-level explanations.
- Measure resource use, latency, privacy controls, adversarial robustness and temporal generalization under edge-IoT conditions.

== Main Contributions
- A multimodal phishing-detection architecture designed around healthcare-specific attack scenarios.
- A lightweight set of encoders: a compact text encoder, MobileNetV2 and a metadata MLP.
- An adaptive attention-based fusion module that combines heterogeneous security evidence and tolerates missing modalities.
- An explanation layer that surfaces both feature-level and visual evidence.
- An evaluation protocol covering edge deployment, privacy, adversarial inputs and evolving phishing patterns.

= Related Work and Research Gap

== Traditional and Machine-Learning Phishing Detection
Early phishing defences were rule-based: blacklists, reputation scores and hand-written rules. Machine-learning approaches replaced fixed rules with engineered features such as URL length, special-character counts, subdomain depth, use of raw IP addresses, domain age, lexical patterns and URL entropy. Random Forest @breiman2001random, Support Vector Machines and gradient-boosted trees such as XGBoost @chen2016xgboost are the usual classifiers. They operate on engineered features and are cheap at inference time, which makes them natural baselines for this study.

== Deep Learning and Multimodal Detection
Deep models can learn representations directly from token sequences, free text and images. A compact transformer encoder such as TinyBERT @jiao2020tinybert can capture context in notification wording and URL structure, while a convolutional network like MobileNetV2 @sandler2018mobilenetv2 can pick up layout cues in a page screenshot, such as logo placement or the shape of a login form. Combining the two may give complementary evidence, but whether it does is an empirical question. It should be tested on domain-separated data with controlled ablations rather than assumed.

== Explainability and Medical-Device Cybersecurity
SHAP @lundberg2017unified and Grad-CAM @selvaraju2017gradcam let an analyst see which features or image regions pushed a prediction in one direction or the other. In a healthcare setting these outputs should be read as support for a reviewer's judgement, not as proof that a page is malicious. Phishing detection is also only one layer of IoMT security. Device inventory, secure configuration, access control, software maintenance, monitoring and incident response remain necessary alongside it.

== Research Gap
#figure(
  table(
    columns: (1.2fr, 1.2fr, 1.6fr),
    align: (left, left, left),
    stroke: 0.5pt,
    table.header([*Limitation in Existing Approaches*], [*Healthcare IoT Need*], [*Proposed Response*]),
    [URL-only classification], [Identify visual impersonation and deceptive notifications], [Combine URL/text, screenshots and metadata],
    [Large or cloud-dependent models], [Operate under gateway and mobile resource limits], [Compact encoders, compression and local inference],
    [Static predictions], [Handle changing phishing campaigns], [Chronological evaluation and controlled updates],
    [Black-box classification], [Support security review], [SHAP, Grad-CAM and modality-level evidence],
    [Generic benchmarks], [Assess healthcare-themed attacks], [Curated healthcare-specific evaluation set],
    [Limited deployment reporting], [Measure real edge feasibility], [Latency, RAM, CPU and energy profiling],
  ),
  caption: [Summary of research gaps and proposed responses in healthcare IoT phishing detection.],
)

_Research gap statement:_ A reproducible, healthcare-oriented evaluation is needed for a lightweight multimodal phishing detector that combines complementary evidence, provides interpretable outputs and is assessed under realistic IoT deployment constraints.

= Proposed MedPhishGuard Framework

== System Inputs and Outputs
Let $X = {U, V, M}$ denote the inputs: $U$ is the URL and notification text, $V$ is a webpage screenshot, and $M$ is a vector of domain-security metadata. The label $y in {0, 1}$ marks a sample as legitimate ($0$) or phishing ($1$), and the model estimates $p = P(y = 1 | X)$. A threshold $tau$ converts $p$ into an operational decision. Because $tau$ sets the balance between missed phishing and false alarms, it is chosen on validation data.

== URL and Notification-Text Encoder
The first branch encodes the URL together with the notification text. Normalization and tokenization keep the tokens that matter for security, including URL delimiters and domain components. A compact transformer encoder such as TinyBERT @jiao2020tinybert produces the representation $F_U = E_U (U)$. The signals it can pick up include suspicious lexical patterns, unusual URL structure, a mismatch between the claimed brand and the domain, deep subdomain nesting and language that manufactures urgency. Medical vocabulary on its own is not treated as a sign of malice, because legitimate hospital messages use the same words.

== Visual Webpage Encoder
The second branch takes a safely retrieved screenshot of the destination page and passes it through MobileNetV2 @sandler2018mobilenetv2 to obtain $F_V = E_V (V)$. Useful cues include logo placement, overall layout, the structure of the login form, brand styling and visual inconsistencies. Capture should happen in an isolated analysis environment, and the detector must not submit credentials, run untrusted downloads or interact with active content beyond what rendering requires.

== Domain-Security Metadata Encoder
The third branch encodes a metadata vector $M$ built from whatever signals are available: domain age, certificate properties, redirect count, DNS information, reputation scores and similarity to known domains. A multilayer perceptron maps it to $F_M = E_M (M)$. Absent metadata is encoded explicitly and is not taken as evidence of malicious intent. Likewise, the presence of HTTPS does not by itself establish that a site is legitimate.

== Adaptive Attention-Based Fusion
Each encoder output is first passed through a learned projection layer so that the three representations share one dimension; $F_i$ below denotes these projected representations. For modality $i$, an attention score is computed as:
$ e_i = w_i^T tanh(W_i F_i + b_i) $
and the modality weights follow from a softmax:
$ alpha_i = frac(exp(e_i), sum_j exp(e_j)), quad "such that" sum_i alpha_i = 1 $
The fused representation is:
$ F_"fusion" = alpha_U F_U + alpha_V F_V + alpha_M F_M $
and a sigmoid classifier computes the risk probability:
$ p = sigma(w_f^T F_"fusion" + b_f) $
When a modality is unavailable, it is masked out and the weights are renormalized over the modalities that remain.

== Decision and Explanation Layer
If $p >= tau$, the system raises a phishing warning. Otherwise it reports only that the input was not flagged, which is deliberately weaker than declaring the site safe. For explanation, SHAP @lundberg2017unified quantifies the contribution of tabular and engineered features, Grad-CAM @selvaraju2017gradcam highlights the screenshot regions that influenced the output, and the attention weights summarize how much each modality contributed. The attention weights are a summary, not a causal account of the decision, and should not be presented as one.

== Deployment Architecture
We propose a tiered deployment. The wearable collects health data and communicates with an authorized mobile app. The smartphone performs lightweight screening and can forward a suspicious destination to an edge gateway for full multimodal analysis. A hospital or cloud service can distribute signed model updates and collect privacy-preserving security telemetry. If the network drops, the detector should keep working through local inference and postpone non-essential updates until the connection returns. @fig-arch summarizes the end-to-end multimodal pipeline, explainability outputs, and tiered edge deployment.

#figure(
  image("figures/fig1_architecture.svg", width: 100%),
  placement: top,
  scope: "parent",
  caption: [Overview of the proposed MedPhishGuard framework linking the URL/text (TinyBERT), webpage-screenshot (MobileNetV2), and domain-metadata (MLP) branches through adaptive attention fusion to calibrated phishing scoring (`v6` `MPG_07876` example: $tau = 0.53$, $p = 0.966$), SHAP/Grad-CAM/attention explanations, and tiered edge deployment (@tbl-edge RAM/latency figures reflect `x86_64` ONNX Runtime simulation).],
) <fig-arch>

= Healthcare IoT Challenges and Mitigation

#figure(
  table(
    columns: (1fr, 1.3fr, 1.7fr),
    align: (left, left, left),
    stroke: 0.5pt,
    table.header([*Challenge*], [*Practical Implication*], [*Proposed Mitigation / Evaluation*]),
    [Limited CPU and RAM], [Large models may not fit on gateways or phones], [Compact encoders; measure peak RAM and CPU],
    [Battery constraints], [Repeated inference may reduce device runtime], [Profile joules per inference; use selective screening],
    [Real-time requirements], [Delayed warnings may leave users exposed], [Measure end-to-end and model-only latency separately],
    [Intermittent connectivity], [Cloud reputation or screenshot services may be unavailable], [Local fallback and explicit missing-modality handling],
    [Privacy], [Notifications and medical context may contain identifiers], [Data minimization, local processing, encryption and retention controls],
    [Adversarial manipulation], [Attackers alter URLs, text, logos or page layouts], [Controlled adversarial testing and robust training],
    [Zero-day phishing], [New domains may not appear in blocklists], [Temporal and cross-dataset evaluation],
    [Concept drift], [Campaign styles and infrastructure change], [Drift monitoring and verified incremental updates],
    [False positives], [Legitimate medical communication may be interrupted], [Calibrated threshold and human review],
    [Interoperability], [Different vendors expose different data formats], [Documented input schema and standard interfaces],
  ),
  caption: [Summary of healthcare IoT challenges and corresponding mitigation strategies.],
)

The detector should not be the only safeguard for medical devices. It is intended to sit alongside secure authentication, device management, network segmentation, patch management, access controls and incident response.

= Materials and Methods

== Research Design
The study follows a comparative experimental design. The pipeline runs from dataset acquisition through preprocessing, feature extraction, training, validation and independent testing, and then on to explainability assessment, adversarial testing and edge-device profiling.

== Dataset Strategy
Candidate sources are PhiUSIIL @prasad2023phiusiil for URL features of phishing and legitimate sites, PhishTank @phishtank2026 and OpenPhish @openphish2026 for reported phishing URLs, and Tranco @lepochat2019tranco for popular domains that can serve as candidate legitimate samples. A multimodal collection such as Phish360 could supply webpage evidence, provided its licence, availability, label quality and permitted use are confirmed first. A separate healthcare-themed evaluation set will be assembled from ethically obtained, verified samples and from synthetic scenarios that are clearly labelled as such.

#figure(
  table(
    columns: (1.2fr, 1.2fr, 1.6fr),
    align: (left, left, left),
    stroke: 0.5pt,
    table.header([*Source / Collection*], [*Data Type*], [*Role and Caution*]),
    [PhiUSIIL], [URLs and website features], [URL classification benchmark; inspect dataset version and licence],
    [PhishTank], [Reported phishing URLs], [Use verified records and record retrieval date],
    [OpenPhish], [Phishing intelligence feed], [Check feed access conditions and permitted research use],
    [Tranco], [Popular-domain ranking], [Candidate legitimate domains; popularity is not proof of benignness],
    [Multimodal collection], [URLs and screenshots], [Verify licence, labels and sample provenance],
    [Healthcare-themed collection], [Messages, URLs, screenshots and labels], [Curate separately; avoid patient data and real credentials],
  ),
  caption: [Candidate data sources and usage considerations.],
)

== Healthcare-Specific Sample Categories
- Hospital-portal impersonation and fake patient-account verification.
- Diagnostic-laboratory notifications and fraudulent report-download pages.
- Wearable synchronization and account-renewal lures.
- Impersonation involving medical insurance, prescriptions and appointments.

Every sample should carry a stable identifier, source provenance, collection date, URL, message text, a screenshot where one exists, domain metadata, a label, an attack category and an annotation-confidence value. Duplicates are removed, and samples from the same domain or campaign must not be split across training and test partitions.

== Preprocessing
URL processing normalizes the scheme and host representation but keeps security-relevant structure. Text processing strips markup that carries no meaning while preserving meaningful terms and punctuation. Screenshots are resized and normalized to the input size of the chosen model. Metadata is scaled or encoded with transformations fitted on the training partition only, and missing values are marked explicitly.

== Data Splitting and Leakage Control
A preliminary split of 70% training, 15% validation and 15% test is reasonable, provided the split is grouped by domain and, where possible, by phishing campaign. A separate chronological test set should contain later samples. The final paper should state the splitting procedure, sample counts, class balance, collection windows and de-duplication rules. In the `v6` `HARD_REALISTIC` pipeline (`6,000` train, `1,250` validation, `1,250` test, `1,500` chronological holdout; `41` main and `12` unseen future brands), exact-URL deduplication eliminates repeated URLs both within and across partitions (`0` duplicates across all `10,000` samples, versus `423` within-split repeats in the earlier local `STANDARD` export). Automated pairwise leakage assertions run before training and enforce zero cross-split overlap in `brand`, `domain_group`, exact `url`, exact `notification_text`, and non-allowlisted hostnames across all six split pairs (only five URL shorteners and six shared third-party SaaS portals are permitted across splits), with an analogous zero domain-overlap assertion enforced on the PhiUSIIL check.

== Training Objective
Training uses binary cross-entropy:
$ cal(L)_"BCE" = - frac(1, N) sum_(i=1)^N [ y_i log(p_i) + (1 - y_i) log(1 - p_i) ] $
optionally with a regularization term:
$ cal(L) = cal(L)_"BCE" + lambda R(theta) $
where $R(theta)$ is the chosen regularizer and $lambda$ sets its weight. To handle class imbalance we will compare class-weighted loss with focal loss. The final objective is chosen on validation performance, and all hyperparameters are reported.

== Algorithm 1: Model Training
#block(
  fill: luma(248),
  inset: 8pt,
  radius: 3pt,
  stroke: 0.5pt + luma(200),
  width: 100%,
  [
    *Input:* Training data $cal(D)$; epochs $E$; batch size $B$; optimizer $Omega$.\
    *Output:* Trained URL/text encoder, visual encoder, metadata encoder and fusion classifier.\
    1. Validate labels, remove duplicates and create domain- and campaign-separated partitions.
    2. Preprocess the URL/text, screenshots and metadata.
    3. Initialize TinyBERT, MobileNetV2, the metadata MLP, the projection layers and the attention-fusion module.
    4. *For* each epoch $e in {1, dots, E}$ and mini-batch:
      #h(1em) a. Compute $F_U = E_U (U)$, $F_V = E_V (V)$, and $F_M = E_M (M)$.\
      #h(1em) b. Project modality outputs to a common dimension.\
      #h(1em) c. Compute attention scores $e_i$ and normalized weights $alpha_i$.\
      #h(1em) d. Fuse available modalities into $F_"fusion"$ and estimate probability $p$.\
      #h(1em) e. Compute loss $cal(L)$ and update trainable parameters using $Omega$.\
    5. Evaluate on validation data; select checkpoint and threshold $tau$ using validation data only.
    6. Evaluate the locked model once on the independent test data.
    7. Save the model, preprocessing parameters, configuration and random seeds.
  ]
)

== Algorithm 2: Inference
#block(
  fill: luma(248),
  inset: 8pt,
  radius: 3pt,
  stroke: 0.5pt + luma(200),
  width: 100%,
  [
    *Input:* Healthcare notification, URL, available screenshot and metadata.\
    *Output:* Risk probability, model decision and supporting explanation.\
    1. Parse notification and extract the destination URL.
    2. Apply safe URL normalization and retrieve available domain metadata.
    3. If webpage retrieval is permitted and safe, capture an isolated screenshot.
    4. Compute representations for each available modality.
    5. Mask unavailable modalities and renormalize attention weights.
    6. Compute fused representation and phishing probability $p$.
    7. Compare $p$ with the validation-selected threshold $tau$.
    8. If $p >= tau$, display phishing warning; otherwise report "not flagged".
    9. Generate available feature and visual explanations (SHAP, Grad-CAM).
    10. Store only the minimum privacy-preserving event information required.
  ]
)

= Experimental Design

== Baseline Models
#figure(
  table(
    columns: (1.2fr, 1.3fr, 1.5fr),
    align: (left, left, left),
    stroke: 0.5pt,
    table.header([*Model*], [*Input*], [*Purpose*]),
    [Random Forest], [Engineered URL features], [Classical machine-learning baseline @breiman2001random],
    [XGBoost], [URL and metadata features], [Boosted-tree baseline @chen2016xgboost],
    [TinyBERT], [URL and notification text], [Text-only baseline @jiao2020tinybert],
    [MobileNetV2], [Webpage screenshot], [Visual-only baseline @sandler2018mobilenetv2],
    [Static early fusion], [Concatenated modality features], [Non-adaptive fusion baseline],
    [Late fusion], [Independent model scores], [Decision-level fusion baseline],
    [MedPhishGuard], [URL/text + screenshot + metadata], [Proposed adaptive multimodal system],
  ),
  caption: [Baseline and proposed model configurations.],
)

== Evaluation Metrics
#figure(
  table(
    columns: (1fr, 1.4fr, 1.6fr),
    align: (left, left, left),
    stroke: 0.5pt,
    table.header([*Metric*], [*Formula / Definition*], [*Interpretation*]),
    [Accuracy], [$( "TP" + "TN" ) / ( "TP" + "TN" + "FP" + "FN" )$], [Overall proportion correctly classified],
    [Precision], [$"TP" / ( "TP" + "FP" )$], [Reliability of phishing-positive predictions],
    [Recall], [$"TP" / ( "TP" + "FN" )$], [Proportion of phishing samples detected],
    [F1-score], [$2 times ("Precision" times "Recall") / ("Precision" + "Recall")$], [Balance of precision and recall],
    [False-positive rate], [$"FP" / ( "FP" + "TN" )$], [Legitimate samples incorrectly flagged],
    [Latency], [$t_"end" - t_"start"$], [Report model-only and end-to-end separately],
    [Model size], [Serialized storage], [Deployment footprint],
    [Peak RAM], [Maximum process memory], [Memory requirement during inference],
    [Energy per inference], [$E_"total" / N_"inferences"$], [Power-efficiency indicator],
  ),
  caption: [Evaluation metrics and operational definitions.],
)

== Planned Experiments
- *Individual-modality evaluation:* train and test the URL/text, screenshot and metadata branches separately.
- *Fusion comparison:* compare concatenation, static weighted fusion, late fusion and adaptive attention fusion.
- *Ablation study:* remove one modality at a time and measure the change.
- *Adversarial robustness:* test URL obfuscation, text paraphrase, domain impersonation, screenshot alteration and combined attacks.
- *Zero-day evaluation:* train on earlier campaigns and test on later, unseen ones.
- *Concept-drift evaluation:* measure performance across chronological windows and assess controlled update strategies.
- *Edge evaluation:* profile inference latency, RAM, CPU, model size and energy on the chosen hardware.
- *Missing-modality evaluation:* test URL-only, URL-plus-metadata and other realistic availability combinations.
- *Explainability evaluation:* assess explanation consistency, faithfulness where measurable, and usefulness to reviewers.

== Edge-Device Test Environment
A Raspberry Pi-class edge gateway and an Android smartphone are the candidate test platforms. For each, record the exact hardware revision, CPU, RAM, operating system, thermal conditions, inference runtime, model precision and power-measurement method. Time spent retrieving URLs and capturing screenshots should be reported separately from neural-network inference time. No latency target should be claimed until it has been measured under a reproducible workload.

= Results and Discussion

This section reports the primary `v6` `HARD_REALISTIC` experiments run on Google Colab T4 (`fp16` mixed precision) using a scaled, balanced, deduplicated, domain-separated 10,000-sample healthcare dataset (`6,000` train, `1,250` validation, `1,250` held-out test, and `1,500` chronological unseen-campaign samples across `41` main and `12` unseen future brands; automated assertions verified `0` duplicate exact URLs within or across splits and `0` brand, `domain_group`, exact-text, or disallowed-host leakage across all six split pairs). The dataset includes shared ambiguous notification wording (~55% main, ~70% chronological), ~20% benign shorteners, shared third-party SaaS portals, ~90% HTTPS phishing, 25–30% missing metadata, 28–30% compromised older phishing domains, and 50% high-fidelity visual clones. Training used random resized crop and affine shift augmentations (`N_AUG_VIEWS = 4`), train-vs-validation loss/F1 gap logging, and patience-based early stopping (`patience = 6`). Means and standard deviations are computed over five random seeds (`42, 101, 202, 303, 404`) across overall detection, ablation, robustness, and missing-modality tests. Hyperparameters (`lr = 0.0025`, `aux_weight = 0.6`, `ent_weight = 0.01`, `dropout = 0.25`, `label_smoothing = 0.03`) and operating threshold $tau = 0.53$ (seed 42) were selected strictly on validation data.

== Overall Detection Performance
#figure(
  table(
    columns: (1.5fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center),
    stroke: 0.5pt,
    table.header([*Model*], [*Accuracy*], [*Precision*], [*Recall*], [*F1-Score*], [*ROC-AUC*]),
    [Random Forest], [0.896 ± 0.001], [0.858 ± 0.004], [0.950 ± 0.003], [0.902 ± 0.001], [0.981 ± 0.000],
    [XGBoost], [0.980 ± 0.001], [0.977 ± 0.003], [0.982 ± 0.005], [0.980 ± 0.001], [0.998 ± 0.000],
    [TinyBERT], [0.935 ± 0.005], [0.972 ± 0.017], [0.896 ± 0.009], [0.932 ± 0.004], [0.990 ± 0.001],
    [MobileNetV2], [0.803 ± 0.046], [0.910 ± 0.137], [0.710 ± 0.095], [0.785 ± 0.015], [0.886 ± 0.010],
    [Static fusion], [0.990 ± 0.003], [0.996 ± 0.002], [0.984 ± 0.004], [0.990 ± 0.003], [1.000 ± 0.000],
    [MedPhishGuard], [0.989 ± 0.003], [0.990 ± 0.004], [0.988 ± 0.006], [0.989 ± 0.003], [0.999 ± 0.000],
  ),
  caption: [Overall classification performance comparison (`v6` `HARD_REALISTIC`, 10,000 samples, deduplicated, Colab T4; mean ± std over 5 seeds; test $N = 1,250$).],
) <tbl-overall>

== Ablation Study
#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center),
    stroke: 0.5pt,
    table.header([*Configuration*], [*Accuracy*], [*Recall*], [*F1-Score*]),
    [Full model], [0.989 ± 0.003], [0.988 ± 0.006], [0.989 ± 0.003],
    [Without URL/text], [0.947 ± 0.005], [0.934 ± 0.008], [0.947 ± 0.004],
    [Without screenshot], [0.979 ± 0.002], [0.981 ± 0.008], [0.979 ± 0.002],
    [Without metadata], [0.955 ± 0.010], [0.930 ± 0.015], [0.954 ± 0.010],
    [URL/text only], [0.895 ± 0.017], [0.922 ± 0.024], [0.897 ± 0.017],
  ),
  caption: [Ablation study results (`v6` `HARD_REALISTIC`, Colab T4; mean ± std over 5 seeds; test $N = 1,250$).],
) <tbl-ablation>

Clean training-versus-validation convergence for `v6` (seed 42, patience = 6) is plotted in @fig-curves, confirming that early stopping and regularization kept the generalization gap tightly controlled.

#figure(
  image("figures/fig2_learning_curves_v6.svg", width: 100%),
  placement: top,
  scope: "parent",
  caption: [Clean training vs. validation BCE loss and F1-score curves for `v6` `HARD_REALISTIC` (10,000 samples, seed 42, patience = 6). MedPhishGuard converged to its best checkpoint at epoch 10/16 (`val BCE = 0.0484`, `gap_BCE = +0.0061`; `val F1 = 0.9904`, `gap_F1 = +0.0011`), halving `v5`'s BCE gap (`+0.0129`).],
) <fig-curves>

== Edge Deployment Results
#figure(
  table(
    columns: (2fr, 1.5fr, 1.5fr),
    align: (left, center, center),
    stroke: 0.5pt,
    table.header([*Measurement*], [*Edge Gateway*], [*Android Device*]),
    [Exact device and configuration], [ONNX Runtime FP32 (4 threads, isolated subprocess) on x86_64 (simulating Edge Gateway; energy scaled at 4.5 W)], [ONNX Runtime INT8 (2 threads, isolated subprocess) on x86_64 (simulating Android SoC; energy scaled at 2.2 W)],
    [Model size (MB)], [63.88], [16.42],
    [Peak RAM (MB)], [695.5], [644.2],
    [Model inference latency (ms)], [57.57], [222.96],
    [End-to-end latency (ms)], [65.53], [227.96],
    [CPU utilization (%)], [88.7], [80.0],
    [Energy per inference (J)], [0.2949 (est.)], [0.5015 (est.)],
  ),
  caption: [Edge profiling metrics (isolated subprocess ONNX Runtime FP32 and INT8, `v6` Colab `x86_64` VM; energy estimated from latency × platform power envelope). In a cascaded URL+metadata-first check (`mask = [1, 0, 1]`), 97.28% of screenshots could be skipped while retaining 0.9856 F1 (vs. full 0.9928).],
) <tbl-edge>

== Robustness Results
@fig-attn compares modality attention weights before and after anti-collapse training and illustrates 5-seed dynamic reweighting under screenshot manipulation and missing metadata.

#figure(
  image("figures/fig3_attention_weights.svg", width: 100%),
  placement: top,
  scope: "parent",
  caption: [Modality attention weights (summing to 1.0; dashed line marks uniform $1/3$ balance). (a) On example alerts, `v1` collapsed to 0.954 screenshot / 0.010 URL-text / 0.036 metadata, whereas `v5` (`MPG_02221`) and `v6` (`MPG_07876`) distribute weight across all three branches. (b) Across 5 seeds on the `v6` test set ($N = 1,250$), mean attention downweights manipulated screenshots (`0.285 → 0.206`) and masks missing metadata to `0.000`.],
) <fig-attn>

#figure(
  table(
    columns: (1.9fr, 1.15fr, 1.15fr, 0.9fr, 0.75fr, 1.4fr),
    align: (left, center, center, center, center, center),
    stroke: 0.5pt,
    table.header([*Test Condition*], [*Recall*], [*MPG F1*], [*Static F1*], [*Gain*], [*Change vs. Clean*]),
    [Clean test samples], [0.9878 ± 0.0056], [0.9888 ± 0.0027], [0.9900], [-0.12], [Reference],
    [URL obfuscation], [0.9808 ± 0.0083], [0.9791 ± 0.0042], [0.9813], [-0.23], [-0.70 pp Rec / -0.97 pp F1],
    [IDN / homoglyph URL], [0.9798 ± 0.0083], [0.9549 ± 0.0115], [0.9685], [-1.36], [-0.80 pp Rec / -3.39 pp F1],
    [Text modification], [0.9878 ± 0.0056], [0.9885 ± 0.0028], [0.9900], [-0.16], [+0.00 pp Rec / -0.03 pp F1],
    [Screenshot manipulation], [0.9738 ± 0.0062], [0.9803 ± 0.0031], [0.9829], [-0.25], [-1.41 pp Rec / -0.84 pp F1],
    [Dark-mode screenshot], [0.9622 ± 0.0168], [0.9746 ± 0.0059], [0.9792], [-0.46], [-2.56 pp Rec / -1.42 pp F1],
    [Mobile crop / viewport], [0.9872 ± 0.0066], [0.9858 ± 0.0018], [0.9832], [+0.26], [-0.06 pp Rec / -0.30 pp F1],
    [QR / banner overlay], [0.9901 ± 0.0112], [0.9861 ± 0.0044], [0.9862], [-0.00], [+0.22 pp Rec / -0.27 pp F1],
    [Combined multimodal], [0.9629 ± 0.0096], [0.9667 ± 0.0037], [0.9700], [-0.32], [-2.50 pp Rec / -2.20 pp F1],
    [Chronological unseen], [0.9453 ± 0.0113], [0.9641 ± 0.0034], [0.9574], [+0.67], [-4.25 pp Rec / -2.47 pp F1],
  ),
  placement: top,
  scope: "parent",
  caption: [Multi-seed robustness across 10 perturbation and shift conditions (`v6` `HARD_REALISTIC`, 5 seeds, test $N = 1,250$, chronological $N = 1,500$). Under 5-seed missing-modality stress (locked clean $tau$, zero-filled for Static fusion), MedPhishGuard outperformed Static fusion on all four conditions: +3.86 pp F1 without URL/text (`0.9490` vs. `0.9104`), +1.09 pp without screenshot (`0.9784` vs. `0.9676`), +6.49 pp without metadata (`0.9505` vs. `0.8856`), and +5.78 pp offline URL/text only (`0.8869` vs. `0.8290`).],
) <tbl-robust>

@fig-robust compares F1-score across the six shared conditions for `v1`, `v5`, and `v6` (5-seed mean), highlighting the recovery from `v1`'s severe screenshot-attack (`-30.6 pp`) and chronological-shift (`-12.1 pp`) drops while noting the four new `v6`-only stress tests.

#figure(
  image("figures/fig4_robustness_comparison.svg", width: 100%),
  placement: top,
  scope: "parent",
  caption: [F1-score robustness comparison across the six shared evaluation conditions (`v1` `STANDARD`, $N = 360$, $tau = 0.20$ vs. `v5` `HARD_REALISTIC`, $N = 360$, seed 42 vs. `v6` `HARD_REALISTIC`, 5-seed mean, $N = 1,250$ / `chrono` $N = 1,500$). New `v6`-only stress tests appear in the footnote (`IDN/homoglyph`: 0.955, `Dark-mode`: 0.975, `Mobile crop`: 0.986, `QR/banner`: 0.986).],
) <fig-robust>

== Real-World Public Dataset Validation (PhiUSIIL)
#figure(
  table(
    columns: (1.7fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr, 0.9fr),
    align: (left, center, center, center, center, center, center),
    stroke: 0.5pt,
    table.header([*Model*], [*Acc.*], [*Prec.*], [*Rec.*], [*F1*], [*AUC*], [*PR-AUC*]),
    [RF (URL only)], [0.9967], [1.0000], [0.9932], [0.9966], [0.9999], [0.9999],
    [XGB (URL+tab)], [0.9934], [0.9898], [0.9966], [0.9932], [0.9999], [0.9999],
    [TinyBERT (URL)], [0.9917], [0.9966], [0.9863], [0.9914], [0.9997], [0.9997],
  ),
  caption: [Real-world PhiUSIIL (UCI #967) URL/tabular check (balanced 4,000-sample subset, domain-separated test $N = 602$, `URLSimilarityIndex` excluded; zero train/test domain overlap asserted; no screenshots included in PhiUSIIL).],
) <tbl-phiusiil>

== Discussion Guide
The key empirical findings from `v6` `HARD_REALISTIC` (10,000 samples, 5 seeds) are: (i) *Clean detection vs. baselines:* MedPhishGuard (`0.989 ± 0.003` F1, `0.999 ± 0.000` AUC) beat Random Forest (`0.902`), TinyBERT (`0.932`), MobileNetV2 (`0.785`), and XGBoost (`0.980`) on `5/5` seeds, while tying Static fusion on clean fully-observed inputs (`0.990 ± 0.003`, `2/5` wins, `p_holm = 0.3877`). (ii) *Modality complementarity:* Removing any stream reduced F1 (`-1.0 pp` without screenshot, `-3.5 pp` without metadata, `-4.2 pp` without URL/text, `-9.2 pp` URL/text only). (iii) *Overfitting control & early stopping:* On seed 42, MedPhishGuard reached its best checkpoint at epoch `10/16` with `gap_f1 = +0.0011` and `gap_bce = +0.0061`—halving `v5`'s BCE gap (`+0.0129`). (iv) *Where adaptive fusion shines:* MedPhishGuard outperformed zero-filled Static fusion across _all four_ 5-seed missing-modality conditions (`+1.09` to `+6.49 pp` F1), on chronological unseen campaigns (`+0.67 pp`, `0.9641` vs. `0.9574`), and on mobile viewport crops (`+0.26 pp`), downweighting corrupted screenshots (`alpha_V`: `0.285 → 0.206`). (v) *Imbalanced prevalence & triage:* Under a 1:10 phishing-to-benign simulation (500 draws), PR-AUC remained `0.9973 ± 0.0016` (`0.800%` FPR, `0.9935` Recall). Two-tier triage (`[0.53, 0.59]`) gave `0.64%` missed phishing and `0.48%` false auto-alerts on `test` (`4.93%` missed, `0.67%` false auto-alerts on `chrono`). (vi) *Cascaded edge efficiency & XAI faithfulness:* Routing clear cases via `mask = [1, 0, 1]` skipped `97.28%` of screenshots (`0.9856` F1). On Grad-CAM deletion ($N = 16$), masking top-25% salient pixels dropped probability by `+0.0254` versus `-0.0384` for random masks (`+0.0638` margin); SHAP top-1 deletion ($N = 30$) dropped probability by `+0.0124`. Both hardest seed-42 errors—FN `MPG_08044` (`https://t.co/cK44wsH`, neutral text, `p = 0.2805`) and FP `MPG_07256` (`https://bit.ly/YmwQbms`, urgent text, `p = 0.9546`)—involved URL shorteners with clean high-fidelity layouts.

== Statistical Validation
Across five random seeds (`42, 101, 202, 303, 404`), seed-42 MedPhishGuard bootstrap 95% confidence intervals on `HARD_REALISTIC` ($N = 1,250$) were `[0.9874, 0.9969]` for F1 and `[0.9993, 1.0000]` for ROC-AUC. Exact paired McNemar tests with Holm-Bonferroni correction against MedPhishGuard were significant against four of five baselines (`p_holm < 0.05`, all `5/5` seeds won): MobileNetV2 (`210/5` discordant, seed-42 F1 diff `+0.1994`, Holm $p < 0.0001$, $g = +0.477$, 5-seed diff `+0.2040 ± 0.0146`), Random Forest (`128/7`, `+0.0916`, Holm $p < 0.0001$, $g = +0.448$, `+0.0871 ± 0.0033`), TinyBERT (`77/5`, `+0.0609`, Holm $p < 0.0001$, $g = +0.439$, `+0.0568 ± 0.0053`), and XGBoost (`24/9`, `+0.0119`, raw $p = 0.0135$, Holm $p = 0.0271$, $g = +0.227$, `+0.0091 ± 0.0018`). Static fusion tied MedPhishGuard on clean fully-observed data (`8/4`, `+0.0032`, Holm $p = 0.3877$, $g = +0.167$; 5-seed `2/5` wins, `-0.0012 ± 0.0041`).

== Diagnostic Evolution: Resolving `v1` Modality Collapse and Threshold Clipping
Early baseline experiments (`v1`, `STANDARD` split, $N = 360$) surfaced three interacting failure modes that directly motivated the `v3`–`v6` training pipeline:
+ *Winner-take-all screenshot collapse:* In `v1`, MedPhishGuard (`0.989 ± 0.014` F1, `0.994` Recall, `0.999` AUC) trailed XGBoost (`0.997 ± 0.000` Acc/F1, `1.000` Prec/AUC, `0.000` std) and Static fusion (`0.998 ± 0.002` Acc/F1). Attention on `MPG_02221` collapsed to `Screenshot = 0.954`, `Metadata = 0.036`, and `URL/text = 0.010`. Consequently, removing URL/text barely changed F1 (`0.989 → 0.988`), removing screenshots dropped F1 to `0.967`, and `URL/text only` fell to `0.669 ± 0.147` Accuracy (`0.755 ± 0.076` F1).
+ *Visual sharpness shortcut under distribution shift:* Trained on unaugmented PNG renders, MobileNetV2 learned that slight blur correlated with phishing clones. Under heavy JPEG/blur screenshot manipulation (and the combined attack), benign screenshots triggered false positives at near-100% rates: Recall stayed at `1.0000`, yet F1 collapsed from `0.9728` (clean) to `0.6667` (`-30.62 pp`, ROC-AUC `0.3247`), while chronological unseen campaigns dropped to `0.8516` F1 (`-12.12 pp`, Recall `0.9900`, ROC-AUC `0.7514`).
+ *Corner-clipped decision threshold:* Strict `>` scanning over $[0.20, 0.80]$ picked the lower bound $tau = 0.20$ whenever validation F1 plateaued across tied thresholds, eliminating safety margin against shifted benign samples and amplifying false-positive spikes.

Introducing per-sample modality dropout, shared-classifier auxiliary per-modality loss, gentle attention entropy regularization, multi-view visual capture augmentation (crop, affine shift, brightness, contrast, saturation, blur, JPEG recompression, light noise), class-agnostic lexical URL augmentation, `log1p` metadata tail compression, differential regularization (`weight_decay = 1e-2`, label smoothing `0.03`), plateau-midpoint threshold selection, exact-URL deduplication, patience early stopping, and 10,000-sample 5-seed scaling resolved all three failure modes (@tbl-diag):

#figure(
  table(
    columns: (1.7fr, 1.0fr, 0.95fr, 1.0fr, 1.0fr, 1.1fr),
    align: (left, center, center, center, center, center),
    stroke: 0.5pt,
    table.header([*Diagnostic Metric*], [*`v1` Base*], [*`v3` `STD`*], [*`v4` `HARD`*], [*`v5` `HARD`+*], [*`v6` `10k/5s`*]),
    [MedPhishGuard F1], [0.989 ± 0.014], [1.000 ± 0.000], [0.983 ± 0.007], [0.988 ± 0.003], [0.989 ± 0.003],
    [URL/text only Acc / F1], [0.669 / 0.755], [0.993 / 0.993], [0.903 / 0.905], [0.912 / 0.910], [0.895 / 0.897],
    [Screenshot manip. F1], [0.6667 (-30.6)], [1.0000 (+0.0)], [0.9496 (-2.8)], [0.9716 (-1.4)], [0.9803 (-0.8)],
    [Chronological unseen F1], [0.8516 (-12.1)], [1.0000 (+0.0)], [0.9659 (-1.2)], [0.9517 (-3.4)], [0.9641 (-2.5)],
    [Operating threshold $tau$ (s42)], [0.20 _(clip)_], [0.50 _(center)_], [0.23 _(rec)_], [0.76 _(prec)_], [0.53 _(bal)_],
    [Alert attention `[U, V, M]`], [`[0.01, 0.95, 0.04]`], [`[0.42, 0.06, 0.51]`], [`[0.36, 0.31, 0.34]`], [`[0.30, 0.40, 0.30]`], [`[0.45, 0.36, 0.19]`],
    [Baselines ($p_"holm" < 0.05$)], [0 / 5], [2 / 5 _(ceil.)_], [3 / 5], [5 / 5], [4 / 5 _(tie SF)_],
  ),
  placement: top,
  scope: "parent",
  caption: [Diagnostic progression from `v1` baseline failure modes through `v3` `STANDARD`, `v4` `HARD_REALISTIC`, `v5` deduplicated/early-stopped, and `v6` scaled 10,000-sample 5-seed benchmark (`N_test = 360` in `v1`–`v5`; `N_test = 1,250`, `N_chrono = 1,500` in `v6`).],
) <tbl-diag>

*Audit of potential leakage:* Automated checks on `v6` confirmed `0` duplicate exact URLs (both within and across splits) and `0` overlap in `brand`, `domain_group`, exact `url`, exact `notification_text`, or non-allowlisted hostnames across all six split pairs (only the five URL shorteners and six third-party SaaS portal domains appear across splits). For comparison, the earlier local `STANDARD` dataset had `0` cross-split leakage but `423` repeated exact URLs _within_ individual splits, which `v5` and `v6` eliminate.

= Practical Deployment and Safety Considerations

== Example Alert
#figure(
  table(
    columns: (1fr, 2.5fr),
    align: (left, left),
    stroke: 0.5pt,
    table.header([*Field*], [*Measured Output*]),
    [Classification], [Potential phishing detected (p = 0.966, threshold $tau = 0.53$)],
    [Context], [Suspected `diagnostic_lab` lure impersonating Dr Lal PathLabs (`MPG_07876`)],
    [Evidence], [Attention weights [URL/text=0.453, Screenshot=0.360, Metadata=0.187]; Top SHAP drivers: `domain_age_days` (+1.809), `slash_count` (+1.400), `cert_age_days` (+1.114); Grad-CAM focus: credential / sensitive-input form & CTA button (55–100%); Target URL: `https://lalpathlbas-portal.site/signin?ref=lalpathlabs`],
    [User guidance], [Do not enter credentials or personal health details; verify directly via Dr Lal PathLabs's independently verified patient app or official contact channel.],
  ),
  caption: [Measured user-facing security alert output for test sample `MPG_07876` (`v6` `HARD_REALISTIC`, Colab T4 run).],
) <tbl-alert>

The alert shown in @tbl-alert is a measured output on held-out test sample `MPG_07876` from the `v6` Colab T4 run (`tau = 0.53`). The system should never tell a user that an unflagged page is guaranteed safe.

== Privacy and Security Controls
- Collect as little notification content as possible, and never store patient credentials.
- Strip personal identifiers from retained security logs wherever feasible.
- Encrypt communications and protect the model-update channel.
- Sign model artefacts and verify the provenance of updates.
- Retrieve pages in an isolated, non-interactive environment for screenshot capture.
- Agree retention, access-control and incident-response policies with the healthcare institution.
- Make sure warnings never block emergency or essential clinical workflows unless an approved fallback exists.

== Human Oversight
High-risk alerts should be open to review by an authorized security team, and false-positive handling should give users a safe way to verify a message. The detector is a decision-support component. It does not replace medical-device safety engineering or a full hospital cybersecurity programme, and it should not be presented as either.

= Limitations and Future Work
- *Synthetic data and clean-set ceiling risk:* High scores on the `STANDARD` split—such as `v1` XGBoost (`1.000` Precision and ROC-AUC, `0.000` std) and `v3` MedPhishGuard/TinyBERT (`1.000 ± 0.000` F1)—reflect synthetic separability and shortcut cues rather than real-world difficulty. Although `v6` `HARD_REALISTIC` scales to 10,000 deduplicated samples (`41 + 12` brands), runs five seeds across 10 attack conditions, and keeps the generalization gap minimal (`gap_bce = +0.0061`), its screenshots and notifications remain programmatically synthesized.
- *Clean tie with Static fusion and IDN/homoglyph drop:* At `N_train = 6,000` with all three modalities present, Static fusion matches MedPhishGuard (`0.990` vs. `0.989` F1, `p_holm = 0.3877`); MedPhishGuard's practical advantage appears under missing modalities (`+1.09` to `+6.49 pp`), chronological shift (`+0.67 pp`), mobile viewport crops (`+0.26 pp`), and cascaded screenshot skipping (`97.28%`). Among the 10 robustness conditions, `IDN / homoglyph URL` produced the largest drop (`0.9549 ± 0.0115`, `-3.39 pp`), motivating character-level / punycode-normalized URL tokenization in future work.
- *URL-shortener ambiguity and XAI locality:* Both hardest seed-42 errors—FN `MPG_08044` (`https://t.co/cK44wsH`, neutral wording, `p = 0.2805`) and FP `MPG_07256` (`https://bit.ly/YmwQbms`, urgent wording, `p = 0.9546`)—involved shortened URLs paired with clean high-fidelity layouts. On `MPG_07876`, Grad-CAM peaked partly toward the bottom-right footer, consistent with the modest deletion faithfulness drop (`+0.0254` vs. `-0.0384` random).
- *Real-world multimodal coverage:* PhiUSIIL (`N = 602`, `URLSimilarityIndex` excluded) validates real-world URL/tabular features only and contains no webpage screenshots.
- *Edge profiling fidelity:* @tbl-edge reports isolated subprocess ONNX Runtime CPU metrics on a Colab `x86_64` VM with power-envelope energy estimates rather than physical Raspberry Pi or Android SoC power-meter measurements.
- Healthcare-specific phishing samples may be scarce, imbalanced or hard to label reliably.
- Screenshot retrieval can fail or add to end-to-end latency.
- Some wearables cannot run multimodal inference locally, so processing may have to move to a phone or gateway.
- Attackers may use strategies that the evaluation set does not represent.
- Local processing reduces data transfer but does not remove privacy risk.
- Human-centred studies are needed to establish whether explanations improve security decisions or instead encourage automation bias.

Future work could explore live multimodal healthcare captures, character-level / punycode URL defenses, privacy-preserving federated learning, continual learning with verified replay samples, multilingual healthcare phishing detection, QR-code phishing, TinyML-compatible models and integration with hospital security-monitoring systems.

= Conclusion
This manuscript proposes MedPhishGuard, an explainable and lightweight multimodal framework for detecting phishing in healthcare IoT and wearable-device environments. It combines URL and notification-text analysis, webpage-screenshot features and domain-security metadata through adaptive attention-based fusion, and it adds SHAP, Grad-CAM and modality-level evidence to help reviewers examine each prediction. The design takes up the practical constraints of IoT deployment: limited processing power, latency, energy use, intermittent connectivity, privacy, adversarial manipulation and shifting phishing campaigns.

In the scaled, deduplicated, domain-separated `v6` `HARD_REALISTIC` evaluation (10,000 samples, `0` duplicate URLs, `41 + 12` brands, five seeds), anti-collapse training achieved `0.989 ± 0.003` F1 (`0.990 ± 0.004` Precision, `0.988 ± 0.006` Recall, `0.999 ± 0.000` ROC-AUC) with near-zero generalization gap (`gap_f1 = +0.0011`, `gap_bce = +0.0061`). MedPhishGuard significantly outperformed Random Forest, XGBoost (`p_holm = 0.0271`), TinyBERT, and MobileNetV2 across `5/5` seeds, tied Static fusion on clean fully-observed inputs (`0.990` F1), and outperformed zero-filled Static fusion on all four missing-modality conditions (up to `+6.49 pp` F1) and chronological unseen campaigns (`+0.67 pp`). Under a 1:10 imbalanced prevalence simulation, PR-AUC held at `0.9973 ± 0.0016` (`0.800%` FPR); a cascaded URL+metadata gate skipped `97.28%` of screenshots (`0.9856` F1); and isolated ONNX Runtime profiling measured `695.5 MB` (FP32) / `644.2 MB` (INT8) Peak RAM. Real-world PhiUSIIL URL validation confirmed `0.9914` F1 (`0.9997` PR-AUC) for TinyBERT ($N = 602$). Live multimodal healthcare captures, punycode-robust URL encoding, physical Raspberry Pi / Android power-meter profiling, and human-centred analyst studies remain required before operational healthcare deployment.

#bibliography("references.bib", style: "ieee")