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
    We propose MedPhishGuard, a lightweight and explainable multimodal framework for detecting such attacks in healthcare Internet of Things (IoT) environments. It draws on three kinds of evidence: the URL together with the notification text, a screenshot of the destination page, and domain-security metadata. A compact transformer encoder handles the URL and text, MobileNetV2 encodes the screenshot, and a multilayer perceptron handles the metadata. An adaptive attention layer weights the three representations before a sigmoid classifier outputs a phishing probability. SHAP, Grad-CAM and modality-level attention weights are provided so that an analyst can see why a page was flagged. The design also considers edge inference, resource limits, privacy, intermittent connectivity, adversarial manipulation, and drift in phishing campaigns over time. Evaluation is specified on public phishing datasets and a separately curated healthcare-themed collection. In a deduplicated, domain-separated synthetic stress benchmark (`v5` `HARD_REALISTIC`, 2,800 samples, 0 duplicate URLs, test $N = 360$, chronological holdout $N = 400$; three random seeds) featuring shared ambiguous notification phrasing, 25–30% missing metadata, compromised older domains, and 50% high-fidelity visual clones, the tuned MedPhishGuard framework achieved 0.988 ± 0.003 F1 (0.993 ± 0.003 Precision, 0.999 ± 0.000 ROC-AUC) with near-zero generalization gap (`gap_f1 = -0.0022`, `gap_bce = +0.0129`)—significantly outperforming all five baselines after Holm-Bonferroni correction (`p_holm < 0.05`: MobileNetV2, TinyBERT, Random Forest, XGBoost, and Static fusion)—with up to +7.01 pp F1 gains under missing modalities and 696.1 MB (FP32) / 645.9 MB (INT8) isolated ONNX Runtime Peak RAM. On a domain-separated subset of real-world PhiUSIIL URLs ($N = 602$), TinyBERT reached 0.9914 F1 (0.9994 ROC-AUC). Validation on live multimodal healthcare captures and physical edge hardware remains necessary before operational claims can be made.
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
  caption: [Overview of the proposed MedPhishGuard framework linking the URL/text (TinyBERT), webpage-screenshot (MobileNetV2), and domain-metadata (MLP) branches through adaptive attention fusion to calibrated phishing scoring, SHAP/Grad-CAM/attention explanations, and tiered edge deployment (Table VIII RAM/latency figures reflect `x86_64` ONNX Runtime simulation).],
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
A preliminary split of 70% training, 15% validation and 15% test is reasonable, provided the split is grouped by domain and, where possible, by phishing campaign. A separate chronological test set should contain later samples. The final paper should state the splitting procedure, sample counts, class balance, collection windows and de-duplication rules. In the `v5` `HARD_REALISTIC` pipeline (`1,680` train, `360` validation, `360` test, `400` chronological holdout), exact-URL deduplication eliminates repeated URLs both within and across partitions (`0` duplicates across all `2,800` samples, versus `423` within-split repeats in the earlier local `STANDARD` export). Automated pairwise leakage assertions run before training and enforce zero cross-split overlap in `brand`, `domain_group`, exact `url`, exact `notification_text`, and non-allowlisted hostnames across all six split pairs (only five URL shorteners and six shared third-party SaaS portals are permitted across splits), with an analogous zero domain-overlap assertion enforced on the PhiUSIIL check.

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

This section reports the primary `v5` `HARD_REALISTIC` experiments run on Google Colab T4 (`fp16` mixed precision) using a balanced, deduplicated, domain-separated 2,800-sample healthcare dataset (`1,680` train, `360` validation, `360` held-out test, and `400` chronological unseen-campaign samples; automated assertions verified `0` duplicate exact URLs within or across splits and `0` brand, `domain_group`, exact-text, or disallowed-host leakage across all six split pairs). The dataset includes shared ambiguous notification wording (~55% main, ~70% chronological), ~20% benign shorteners, shared third-party SaaS portals, ~90% HTTPS phishing, 25–30% missing metadata, 28–30% compromised older phishing domains, and 50% high-fidelity visual clones. Training added random resized crop and affine shift augmentations (`N_AUG_VIEWS = 4`), train-vs-validation loss/F1 gap logging, and patience-based early stopping (`patience = 6`). Means and standard deviations are computed over three seeds (`42, 101, 202`). Hyperparameters (`lr = 0.0025`, `aux_weight = 0.6`, `ent_weight = 0.01`, `dropout = 0.15`, `label_smoothing = 0.03`) and operating threshold $tau = 0.76$ (seed 42; low-FPR check `val prec >= 0.95`: $tau = 0.72$, test Prec `0.9888`, Rec `0.9833`, F1 `0.9861`) were selected strictly on validation data.

== Overall Detection Performance
#figure(
  table(
    columns: (1.5fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center),
    stroke: 0.5pt,
    table.header([*Model*], [*Accuracy*], [*Precision*], [*Recall*], [*F1-Score*], [*ROC-AUC*]),
    [Random Forest], [0.931 ± 0.002], [0.905 ± 0.020], [0.965 ± 0.026], [0.934 ± 0.002], [0.990 ± 0.000],
    [XGBoost], [0.967 ± 0.003], [0.960 ± 0.012], [0.974 ± 0.008], [0.967 ± 0.002], [0.996 ± 0.000],
    [TinyBERT], [0.923 ± 0.008], [0.956 ± 0.029], [0.889 ± 0.039], [0.920 ± 0.011], [0.985 ± 0.001],
    [MobileNetV2], [0.750 ± 0.038], [0.701 ± 0.064], [0.893 ± 0.063], [0.782 ± 0.014], [0.895 ± 0.018],
    [Static fusion], [0.965 ± 0.004], [0.953 ± 0.006], [0.978 ± 0.006], [0.965 ± 0.004], [0.997 ± 0.001],
    [MedPhishGuard], [0.988 ± 0.003], [0.993 ± 0.003], [0.983 ± 0.006], [0.988 ± 0.003], [0.999 ± 0.000],
  ),
  caption: [Overall classification performance comparison (`v5` `HARD_REALISTIC`, deduplicated, Colab T4; mean ± std over 3 seeds; test $N = 360$).],
)

== Ablation Study
#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center),
    stroke: 0.5pt,
    table.header([*Configuration*], [*Accuracy*], [*Recall*], [*F1-Score*]),
    [Full model], [0.988 ± 0.003], [0.983 ± 0.006], [0.988 ± 0.003],
    [Without URL/text], [0.931 ± 0.007], [0.919 ± 0.017], [0.930 ± 0.008],
    [Without screenshot], [0.968 ± 0.003], [0.959 ± 0.017], [0.967 ± 0.004],
    [Without metadata], [0.981 ± 0.003], [0.972 ± 0.006], [0.980 ± 0.003],
    [URL/text only], [0.912 ± 0.004], [0.893 ± 0.055], [0.910 ± 0.004],
  ),
  caption: [Ablation study results (`v5` `HARD_REALISTIC`, Colab T4; mean ± std over 3 seeds; test $N = 360$).],
)

Clean training-versus-validation convergence for `v5` (seed 42, patience = 6) is plotted in @fig-curves, confirming that early stopping and regularization kept the generalization gap near zero.

#figure(
  image("figures/fig2_learning_curves_v5.svg", width: 100%),
  placement: top,
  scope: "parent",
  caption: [Clean training vs. validation BCE loss and F1-score curves for `v5` `HARD_REALISTIC` (seed 42, patience = 6). MedPhishGuard converged smoothly to its best checkpoint at epoch 29/32 (`val BCE = 0.0430`, `gap_BCE = +0.0129`; `val F1 = 0.9944`, `gap_F1 = -0.0022`), compared with Static fusion stopping at epoch 18 (best epoch 12, `gap_BCE = +0.0253`).],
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
    [Peak RAM (MB)], [696.1], [645.9],
    [Model inference latency (ms)], [84.02], [227.74],
    [End-to-end latency (ms)], [94.23], [231.92],
    [CPU utilization (%)], [55.5], [70.9],
    [Energy per inference (J)], [0.4240 (est.)], [0.5102 (est.)],
  ),
  caption: [Edge profiling metrics (isolated subprocess ONNX Runtime FP32 and INT8, `v5` Colab x86_64 VM; energy estimated from latency × platform power envelope).],
)

== Robustness Results
@fig-attn compares modality attention weights before and after anti-collapse training and illustrates dynamic reweighting under screenshot manipulation and missing metadata.

#figure(
  image("figures/fig3_attention_weights.svg", width: 100%),
  placement: top,
  scope: "parent",
  caption: [Modality attention weights (summing to 1.0; dashed line marks uniform $1/3$ balance). (a) On held-out sample `MPG_02221`, `v1` collapsed to 0.954 screenshot / 0.010 URL-text / 0.036 metadata, whereas `v4` and `v5` distribute weight across all three branches. (b) On the `v5` test set ($N = 360$, seed 42), mean attention downweights manipulated screenshots (`0.237 → 0.157`) and masks missing metadata to `0.000`.],
) <fig-attn>

#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1.5fr),
    align: (left, center, center, center),
    stroke: 0.5pt,
    table.header([*Test Condition*], [*Recall*], [*F1-Score*], [*Change vs. Clean*]),
    [Clean test samples], [0.9778], [0.9860], [Reference],
    [URL obfuscation], [0.9722], [0.9777], [-0.56 pp Recall / -0.83 pp F1],
    [Text modification], [0.9778], [0.9860], [+0.00 pp Recall / +0.00 pp F1],
    [Screenshot manipulation], [0.9500], [0.9716], [-2.78 pp Recall / -1.44 pp F1],
    [Combined multimodal attack], [0.9389], [0.9602], [-3.89 pp Recall / -2.58 pp F1],
    [Chronological unseen campaigns], [0.9350], [0.9517], [-4.28 pp Recall / -3.43 pp F1],
  ),
  caption: [Robustness evaluation across perturbation types (`v5` `HARD_REALISTIC`, seed 42, $tau = 0.76$). Under missing modalities (locked clean $tau$, zero-filled for Static fusion), MedPhishGuard outperformed Static fusion by +3.72 pp F1 without URL/text (`0.9096` vs. `0.8724`), +0.77 pp without screenshot (`0.9570` vs. `0.9493`), +7.01 pp without metadata (`0.9775` vs. `0.9075`), and +5.52 pp offline URL/text only (`0.8976` vs. `0.8424`).],
)

@fig-robust compares seed-42 F1-score across all six conditions for `v1`, `v4`, and `v5`, highlighting the recovery from `v1`'s severe screenshot-attack (`-30.6 pp`) and chronological-shift (`-12.1 pp`) drops.

#figure(
  image("figures/fig4_robustness_comparison.svg", width: 100%),
  placement: top,
  scope: "parent",
  caption: [Seed-42 F1-score robustness comparison across all six evaluation conditions (`v1` `STANDARD`, $tau = 0.20$ vs. `v4` `HARD_REALISTIC`, $tau = 0.23$ vs. deduplicated `v5` `HARD_REALISTIC`, $tau = 0.76$). Y-axis begins at 0.50 to highlight recovery under visual manipulation and temporal shift; in-bar labels mark `v1` drops relative to its clean score (`0.9728`).],
) <fig-robust>

== Real-World Public Dataset Validation (PhiUSIIL)
#figure(
  table(
    columns: (1.8fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center),
    stroke: 0.5pt,
    table.header([*Model*], [*Accuracy*], [*Precision*], [*Recall*], [*F1-Score*], [*ROC-AUC*]),
    [Random Forest (URL only)], [0.9967], [1.0000], [0.9932], [0.9966], [0.9999],
    [XGBoost (URL + tab)], [0.9967], [0.9966], [0.9966], [0.9966], [0.9999],
    [TinyBERT (real URL only)], [0.9917], [0.9966], [0.9863], [0.9914], [0.9994],
  ),
  caption: [Real-world PhiUSIIL (UCI #967) URL/tabular check (balanced 4,000-sample subset, domain-separated test $N = 602$, `URLSimilarityIndex` excluded; zero train/test domain overlap asserted; no screenshots included in PhiUSIIL).],
)

== Discussion Guide
The key empirical findings from `v5` `HARD_REALISTIC` are: (i) *Multimodal fusion vs. single modalities:* MedPhishGuard (`0.988 ± 0.003` F1, `0.999 ± 0.000` AUC) beat every baseline—XGBoost (`0.967 ± 0.002`), Static fusion (`0.965 ± 0.004`), Random Forest (`0.934 ± 0.002`), TinyBERT (`0.920 ± 0.011`), and MobileNetV2 (`0.782 ± 0.014`). (ii) *Modality complementarity:* Removing any stream lowered F1 (`-0.8 pp` without metadata, `-2.1 pp` without screenshot, `-5.8 pp` without URL/text, `-7.8 pp` URL/text only). (iii) *Overfitting control & early stopping:* Clean train-vs-validation tracking on seed 42 showed near-zero generalization gap for MedPhishGuard (`best/stopped = 29/32`, `train_f1 = 0.9922`, `val_f1 = 0.9944`, `gap_f1 = -0.0022`, `train_bce = 0.0300`, `val_bce = 0.0430`, `gap_bce = +0.0129`)—roughly half Static fusion's BCE gap (`+0.0253`, stopped at ep `18`) and nearly six times smaller than TinyBERT's (`+0.0736`). (iv) *Adaptive robustness:* MedPhishGuard beat Static fusion on all six Table IX conditions (`+3.84 pp` under URL obfuscation, `+3.03 pp` under combined multimodal attack, `+1.51 pp` on chronological unseen campaigns), automatically downweighting screenshots under blur/JPEG attack (`alpha_V`: `0.237 → 0.157`). (v) *Missing-modality resilience:* Explicit attention masking beat zero-filled Static fusion across all four offline conditions (up to `+7.01 pp` F1 without metadata and `+5.52 pp` offline URL/text only). (vi) *Edge & explainability:* Isolated subprocess ONNX profiling measured `696.1 MB` (FP32) and `645.9 MB` (INT8) Peak RAM; on `MPG_02221`, attention stayed balanced (`[0.300, 0.396, 0.304]`) and Grad-CAM focused on the credential form and CTA button (`55–100%`).

== Statistical Validation
Across three random seeds (`42, 101, 202`), seed-42 MedPhishGuard bootstrap 95% confidence intervals on `HARD_REALISTIC` ($N = 360$) were `[0.9731, 0.9972]` for F1 and `[0.9979, 1.0000]` for ROC-AUC. Exact paired McNemar tests with Holm-Bonferroni correction against MedPhishGuard were significant against _all five_ baselines (`p_holm < 0.05`): MobileNetV2 (74 vs. 3 discordant, F1 diff `+0.1903`, Holm $p = 5.0 times 10^(-18)$, Cohen's $g = +0.461$), TinyBERT (29 vs. 3, `+0.0780`, Holm $p = 1.0 times 10^(-5)$, $g = +0.406$), Random Forest (24 vs. 4, `+0.0541`, Holm $p = 0.0005$, $g = +0.357$), Static fusion (11 vs. 2, `+0.0242`, raw $p = 0.0225$, Holm $p = 0.0449$, $g = +0.346$), and XGBoost (10 vs. 2, `+0.0214`, raw $p = 0.0386$, Holm $p = 0.0449$, $g = +0.333$). Thresholds and hyperparameters were selected strictly on validation data.

== Diagnostic Evolution: Resolving `v1` Modality Collapse and Threshold Clipping
Early baseline experiments (`v1`, `STANDARD` split, $N = 360$) surfaced three interacting failure modes that directly motivated the `v3`–`v5` training pipeline:
+ *Winner-take-all screenshot collapse:* In `v1`, MedPhishGuard (`0.989 ± 0.014` F1, `0.994` Recall, `0.999` AUC) trailed XGBoost (`0.997 ± 0.000` Acc/F1, `1.000` Prec/AUC, `0.000` std) and Static fusion (`0.998 ± 0.002` Acc/F1). Attention on `MPG_02221` collapsed to `Screenshot = 0.954`, `Metadata = 0.036`, and `URL/text = 0.010`. Consequently, removing URL/text barely changed F1 (`0.989 → 0.988`), removing screenshots dropped F1 to `0.967`, and `URL/text only` fell to `0.669 ± 0.147` Accuracy (`0.755 ± 0.076` F1).
+ *Visual sharpness shortcut under distribution shift:* Trained on unaugmented PNG renders, MobileNetV2 learned that slight blur correlated with phishing clones. Under heavy JPEG/blur screenshot manipulation (and the combined attack), benign screenshots triggered false positives at near-100% rates: Recall stayed at `1.0000`, yet F1 collapsed from `0.9728` (clean) to `0.6667` (`-30.62 pp`, ROC-AUC `0.3247`), while chronological unseen campaigns dropped to `0.8516` F1 (`-12.12 pp`, Recall `0.9900`, ROC-AUC `0.7514`).
+ *Corner-clipped decision threshold:* Strict `>` scanning over $[0.20, 0.80]$ picked the lower bound $tau = 0.20$ whenever validation F1 plateaued across tied thresholds, eliminating safety margin against shifted benign samples and amplifying false-positive spikes.

Introducing per-sample modality dropout, shared-classifier auxiliary per-modality loss, gentle attention entropy regularization, multi-view visual capture augmentation (crop, affine shift, brightness, contrast, saturation, blur, JPEG recompression, light noise), class-agnostic lexical URL augmentation, `log1p` metadata tail compression, differential regularization (`weight_decay = 1e-2`, label smoothing `0.03`), plateau-midpoint threshold selection, exact-URL deduplication, and patience early stopping resolved all three failure modes:

#figure(
  table(
    columns: (1.6fr, 1.0fr, 0.95fr, 1.05fr, 1.05fr),
    align: (left, center, center, center, center),
    stroke: 0.5pt,
    table.header([*Diagnostic Metric*], [*`v1` Baseline*], [*`v3` `STD`*], [*`v4` `HARD`*], [*`v5` `HARD`+*]),
    [MedPhishGuard F1 (3 seeds)], [0.989 ± 0.014], [1.000 ± 0.000], [0.983 ± 0.007], [0.988 ± 0.003],
    [URL/text only Acc / F1], [0.669 / 0.755], [0.993 / 0.993], [0.903 / 0.905], [0.912 / 0.910],
    [Screenshot manip. F1 (s42)], [0.6667 (-30.6 pp)], [1.0000 (+0.0)], [0.9496 (-2.8)], [0.9716 (-1.4)],
    [Chronological unseen F1 (s42)], [0.8516 (-12.1 pp)], [1.0000 (+0.0)], [0.9659 (-1.2)], [0.9517 (-3.4)],
    [Operating threshold $tau$ (s42)], [0.20 _(clipped)_], [0.50 _(center)_], [0.23 _(recall)_], [0.76 _(prec)_],
    [Table X attention `[U, V, M]`], [`[0.01,0.95,0.04]`], [`[0.42,0.06,0.51]`], [`[0.36,0.31,0.34]`], [`[0.30,0.40,0.30]`],
    [Baselines beaten ($p_"holm" < 0.05$)], [0 / 5], [2 / 5 _(ceil.)_], [3 / 5], [5 / 5],
  ),
  caption: [Diagnostic progression from `v1` baseline failure modes through `v3` `STANDARD`, `v4` `HARD_REALISTIC`, and deduplicated/early-stopped `v5` `HARD_REALISTIC` (test $N = 360$, chronological $N = 400$).],
)

*Audit of potential leakage:* Automated checks on `v5` confirmed `0` duplicate exact URLs (both within and across splits) and `0` overlap in `brand`, `domain_group`, exact `url`, exact `notification_text`, or non-allowlisted hostnames across all six split pairs (only the five URL shorteners and six third-party SaaS portal domains appear across splits). For comparison, the earlier local `STANDARD` dataset had `0` cross-split leakage but `423` repeated exact URLs _within_ individual splits, which `v5` eliminates.

= Practical Deployment and Safety Considerations

== Example Alert
#figure(
  table(
    columns: (1fr, 2.5fr),
    align: (left, left),
    stroke: 0.5pt,
    table.header([*Field*], [*Measured Output*]),
    [Classification], [Potential phishing detected (p = 0.995, threshold $tau = 0.76$)],
    [Context], [Suspected `diagnostic_lab` lure impersonating Quest Diagnostics (`MPG_02221`)],
    [Evidence], [Attention weights [URL/text=0.300, Screenshot=0.396, Metadata=0.304]; Top SHAP drivers: `host_len` (+2.677), `domain_age_days` (+2.147), `domain_brand_similarity` (+0.999); Grad-CAM focus: credential / sensitive-input form & CTA button (55–100%); Target URL: `https://questdiagnostics.telemed-gateway.com/auth/portal/confirm`],
    [User guidance], [Do not enter credentials or personal health details; verify directly via Quest Diagnostics's independently verified patient app or official contact channel.],
  ),
  caption: [Measured user-facing security alert output for test sample `MPG_02221` (`v5` `HARD_REALISTIC`, Colab T4 run).],
)

The alert shown above is a measured output on held-out test sample `MPG_02221` from the `v5` Colab T4 run (`tau = 0.76`). The system should never tell a user that an unflagged page is guaranteed safe.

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
- *Synthetic data and clean-set ceiling risk:* High scores on the `STANDARD` split—such as `v1` XGBoost (`1.000` Precision and ROC-AUC, `0.000` std) and `v3` MedPhishGuard/TinyBERT (`1.000 ± 0.000` F1)—reflect synthetic separability and shortcut cues rather than real-world difficulty. Although `v5` `HARD_REALISTIC` removes duplicate URLs, injects shared wording/missing metadata/compromised domains/visual clones, and achieves a near-zero generalization gap (`gap_bce = +0.0129`), its screenshots and notifications remain programmatically synthesized.
- *Small held-out split and precision–recall trade-off:* Test (`N = 360`) and chronological (`N = 400`) splits are modest in size. At `v5`'s high-precision validation threshold ($tau = 0.76$), chronological Recall dropped slightly to `0.9350` (`F1 = 0.9517`) compared with `v4`'s lower $tau = 0.23$ (`0.9900` Recall, `0.9659` F1); operational deployments should tune $tau$ to institutional false-positive versus missed-phishing tolerances.
- *Real-world multimodal coverage:* PhiUSIIL (`N = 602`, `URLSimilarityIndex` excluded) validates real-world URL/tabular features only and contains no webpage screenshots.
- *Edge profiling fidelity:* Table VIII reports isolated subprocess ONNX Runtime CPU metrics on a Colab `x86_64` VM with power-envelope energy estimates rather than physical Raspberry Pi or Android SoC power-meter measurements.
- Healthcare-specific phishing samples may be scarce, imbalanced or hard to label reliably.
- Screenshot retrieval can fail or add to end-to-end latency.
- Some wearables cannot run multimodal inference locally, so processing may have to move to a phone or gateway.
- Attackers may use strategies that the evaluation set does not represent.
- Local processing reduces data transfer but does not remove privacy risk.
- Human-centred studies are needed to establish whether explanations improve security decisions or instead encourage automation bias.

Future work could explore privacy-preserving federated learning, continual learning with verified replay samples, multilingual healthcare phishing detection, QR-code phishing, TinyML-compatible models and integration with hospital security-monitoring systems.

= Conclusion
This manuscript proposes MedPhishGuard, an explainable and lightweight multimodal framework for detecting phishing in healthcare IoT and wearable-device environments. It combines URL and notification-text analysis, webpage-screenshot features and domain-security metadata through adaptive attention-based fusion, and it adds SHAP, Grad-CAM and modality-level evidence to help reviewers examine each prediction. The design takes up the practical constraints of IoT deployment: limited processing power, latency, energy use, intermittent connectivity, privacy, adversarial manipulation and shifting phishing campaigns.

In the deduplicated, domain-separated `v5` `HARD_REALISTIC` stress evaluation (2,800 samples, `0` duplicate URLs, three seeds), anti-collapse training combining multi-view crop/affine/blur/JPEG and lexical URL augmentations, per-sample modality dropout, shared-classifier auxiliary loss, and patience early stopping lifted MedPhishGuard to `0.988 ± 0.003` F1 (`0.993 ± 0.003` Precision, `0.999 ± 0.000` ROC-AUC) with near-zero generalization gap (`gap_f1 = -0.0022`, `gap_bce = +0.0129`). MedPhishGuard outperformed all five baselines significantly after Holm-Bonferroni correction (`p_holm < 0.05`: MobileNetV2, TinyBERT, Random Forest, XGBoost, and Static fusion), beat zero-filled Static fusion by up to `+7.01 pp` F1 under missing modalities, and measured `696.1 MB` (FP32) / `645.9 MB` (INT8) isolated ONNX Runtime Peak RAM. Real-world PhiUSIIL URL validation confirmed `0.9914` F1 for TinyBERT (`N = 602`). Live multimodal healthcare captures, physical Raspberry Pi / Android power-meter profiling, and human-centred analyst studies remain required before operational healthcare deployment.

#bibliography("references.bib", style: "ieee")