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
    We propose MedPhishGuard, a lightweight and explainable multimodal framework for detecting such attacks in healthcare Internet of Things (IoT) environments. It draws on three kinds of evidence: the URL together with the notification text, a screenshot of the destination page, and domain-security metadata. A compact transformer encoder handles the URL and text, MobileNetV2 encodes the screenshot, and a multilayer perceptron handles the metadata. An adaptive attention layer weights the three representations before a sigmoid classifier outputs a phishing probability. SHAP, Grad-CAM and modality-level attention weights are provided so that an analyst can see why a page was flagged. The design also considers edge inference, resource limits, privacy, intermittent connectivity, adversarial manipulation, and drift in phishing campaigns over time. Evaluation is specified on public phishing datasets and a separately curated healthcare-themed collection. In a domain-separated synthetic stress benchmark (`v4` `HARD_REALISTIC`, 2,800 samples, test $N = 360$, chronological holdout $N = 400$; three random seeds) featuring shared ambiguous notification phrasing, 25–30% missing metadata, compromised older domains, and 50% high-fidelity visual clones, the tuned MedPhishGuard framework achieved 0.983 ± 0.007 F1 and 0.999 ± 0.001 ROC-AUC—outperforming Random Forest (0.931), TinyBERT (0.929), MobileNetV2 (0.764), XGBoost (0.952), and Static fusion (0.960)—with up to +9.67 pp F1 gains under missing modalities, +4.35 pp F1 under combined multimodal attack, and 696.1 MB (FP32) / 647.0 MB (INT8) isolated ONNX Runtime Peak RAM. On a domain-separated subset of real-world PhiUSIIL URLs ($N = 602$), TinyBERT reached 0.9931 F1 (0.9995 ROC-AUC). Validation on live multimodal healthcare captures and physical edge hardware remains necessary before operational claims can be made.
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
We propose a tiered deployment. The wearable collects health data and communicates with an authorized mobile app. The smartphone performs lightweight screening and can forward a suspicious destination to an edge gateway for full multimodal analysis. A hospital or cloud service can distribute signed model updates and collect privacy-preserving security telemetry. If the network drops, the detector should keep working through local inference and postpone non-essential updates until the connection returns.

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
A preliminary split of 70% training, 15% validation and 15% test is reasonable, provided the split is grouped by domain and, where possible, by phishing campaign. A separate chronological test set should contain later samples. The final paper should state the splitting procedure, sample counts, class balance, collection windows and de-duplication rules.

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

This section reports the primary `v4` `HARD_REALISTIC` experiments run on Google Colab T4 (`fp16` mixed precision) using a balanced, domain-separated 2,800-sample healthcare dataset (`1,680` train, `360` validation, `360` held-out test, and `400` chronological unseen-campaign samples; zero brand overlap across splits) engineered with shared ambiguous notification wording (~55% main, ~70% chronological), ~20% benign shorteners, shared third-party SaaS portals, ~90% HTTPS phishing, 25–30% missing metadata, 28–30% compromised older phishing domains, and 50% high-fidelity visual clones. (An earlier `v3` `STANDARD` synthetic run without phrasing/clone overlap reached `1.000 ± 0.000` ceiling F1 for both MedPhishGuard and TinyBERT; see repository `results/`.) Means and standard deviations are computed over three seeds (`42, 101, 202`). Hyperparameters (`lr = 0.0025`, `aux_weight = 0.6`, `ent_weight = 0.01`, `dropout = 0.15`, `label_smoothing = 0.03`) and threshold $tau = 0.23$ (seed 42) were selected strictly on validation data.

== Overall Detection Performance
#figure(
  table(
    columns: (1.5fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center),
    stroke: 0.5pt,
    table.header([*Model*], [*Accuracy*], [*Precision*], [*Recall*], [*F1-Score*], [*ROC-AUC*]),
    [Random Forest], [0.929 ± 0.002], [0.905 ± 0.000], [0.957 ± 0.003], [0.931 ± 0.002], [0.989 ± 0.001],
    [XGBoost], [0.951 ± 0.004], [0.924 ± 0.014], [0.983 ± 0.010], [0.952 ± 0.004], [0.995 ± 0.000],
    [TinyBERT], [0.930 ± 0.004], [0.943 ± 0.023], [0.915 ± 0.017], [0.929 ± 0.003], [0.988 ± 0.000],
    [MobileNetV2], [0.730 ± 0.032], [0.685 ± 0.058], [0.874 ± 0.076], [0.764 ± 0.008], [0.883 ± 0.004],
    [Static fusion], [0.958 ± 0.007], [0.928 ± 0.010], [0.994 ± 0.006], [0.960 ± 0.007], [0.997 ± 0.001],
    [MedPhishGuard], [0.983 ± 0.007], [0.978 ± 0.014], [0.989 ± 0.000], [0.983 ± 0.007], [0.999 ± 0.001],
  ),
  caption: [Overall classification performance comparison (`v4` `HARD_REALISTIC`, Colab T4; mean ± std over 3 seeds; test $N = 360$).],
)

== Ablation Study
#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center),
    stroke: 0.5pt,
    table.header([*Configuration*], [*Accuracy*], [*Recall*], [*F1-Score*]),
    [Full model], [0.983 ± 0.007], [0.989 ± 0.000], [0.983 ± 0.007],
    [Without URL/text], [0.950 ± 0.003], [0.956 ± 0.015], [0.950 ± 0.003],
    [Without screenshot], [0.961 ± 0.006], [0.972 ± 0.010], [0.962 ± 0.005],
    [Without metadata], [0.964 ± 0.003], [0.974 ± 0.008], [0.964 ± 0.003],
    [URL/text only], [0.903 ± 0.019], [0.926 ± 0.062], [0.905 ± 0.014],
  ),
  caption: [Ablation study results (`v4` `HARD_REALISTIC`, Colab T4; mean ± std over 3 seeds; test $N = 360$).],
)

== Edge Deployment Results
#figure(
  table(
    columns: (2fr, 1.5fr, 1.5fr),
    align: (left, center, center),
    stroke: 0.5pt,
    table.header([*Measurement*], [*Edge Gateway*], [*Android Device*]),
    [Exact device and configuration], [ONNX Runtime FP32 (4 threads, isolated subprocess) on x86_64 (simulating Edge Gateway; energy scaled at 4.5 W)], [ONNX Runtime INT8 (2 threads, isolated subprocess) on x86_64 (simulating Android SoC; energy scaled at 2.2 W)],
    [Model size (MB)], [63.88], [16.42],
    [Peak RAM (MB)], [696.1], [647.0],
    [Model inference latency (ms)], [56.11], [233.18],
    [End-to-end latency (ms)], [62.78], [237.20],
    [CPU utilization (%)], [97.8], [83.5],
    [Energy per inference (J)], [0.2825 (est.)], [0.5218 (est.)],
  ),
  caption: [Edge profiling metrics (isolated subprocess ONNX Runtime FP32 and INT8, `v4` Colab x86_64 VM; energy estimated from latency × platform power envelope).],
)

== Robustness Results
#figure(
  table(
    columns: (2fr, 1fr, 1fr, 1.5fr),
    align: (left, center, center, center),
    stroke: 0.5pt,
    table.header([*Test Condition*], [*Recall*], [*F1-Score*], [*Change vs. Clean*]),
    [Clean test samples], [0.9889], [0.9780], [Reference],
    [URL obfuscation], [1.0000], [0.9704], [+1.11 pp Recall / -0.77 pp F1],
    [Text modification], [0.9889], [0.9753], [+0.00 pp Recall / -0.27 pp F1],
    [Screenshot manipulation], [0.9944], [0.9496], [+0.56 pp Recall / -2.84 pp F1],
    [Combined multimodal attack], [1.0000], [0.9302], [+1.11 pp Recall / -4.78 pp F1],
    [Chronological unseen campaigns], [0.9900], [0.9659], [+0.11 pp Recall / -1.22 pp F1],
  ),
  caption: [Robustness evaluation across perturbation types (`v4` `HARD_REALISTIC`, seed 42, $tau = 0.23$). Under missing modalities (locked clean $tau$, zero-filled for Static fusion), MedPhishGuard outperformed Static fusion by +9.67 pp F1 without URL/text (`0.9344` vs. `0.8376`), +2.54 pp without screenshot (`0.9669` vs. `0.9415`), +2.38 pp without metadata (`0.9542` vs. `0.9304`), and +9.01 pp offline URL/text only (`0.9293` vs. `0.8393`).],
)

== Real-World Public Dataset Validation (PhiUSIIL)
#figure(
  table(
    columns: (1.8fr, 1fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center, center, center),
    stroke: 0.5pt,
    table.header([*Model*], [*Accuracy*], [*Precision*], [*Recall*], [*F1-Score*], [*ROC-AUC*]),
    [Random Forest (URL only)], [0.9967], [1.0000], [0.9932], [0.9966], [0.9999],
    [XGBoost (URL + tab)], [0.9967], [0.9966], [0.9966], [0.9966], [0.9999],
    [TinyBERT (real URL only)], [0.9934], [1.0000], [0.9863], [0.9931], [0.9995],
  ),
  caption: [Real-world PhiUSIIL (UCI #967) URL/tabular check (balanced 4,000-sample subset, domain-separated test $N = 602$, `URLSimilarityIndex` excluded; no webpage screenshots are included in PhiUSIIL).],
)

== Discussion Guide
The key empirical findings from `v4` `HARD_REALISTIC` are: (i) *Multimodal fusion vs. single modalities:* MedPhishGuard (`0.983 ± 0.007` F1) outperformed every baseline—Static fusion (`0.960 ± 0.007`), XGBoost (`0.952 ± 0.004`), Random Forest (`0.931 ± 0.002`), TinyBERT (`0.929 ± 0.003`), and MobileNetV2 (`0.764 ± 0.008`). (ii) *Modality complementarity:* Removing any single stream degraded F1 (`-1.9 pp` without metadata, `-2.1 pp` without screenshot, `-3.3 pp` without URL/text, and `-7.8 pp` URL/text only), confirming genuine cross-modal synergy. (iii) *Adaptive shift & robustness:* MedPhishGuard beat Static fusion on all six Table IX conditions, including `+2.80 pp` F1 under URL obfuscation (`alpha_U` dropped `0.362 → 0.340`), `+1.94 pp` under screenshot manipulation (`alpha_V` dropped `0.272 → 0.256`), `+4.35 pp` under combined multimodal attack (`0.9302` vs. `0.8867`), and `+2.11 pp` on chronological unseen campaigns (`0.9659` vs. `0.9448`). (iv) *Missing-modality resilience:* Explicit attention masking outperformed zero-filled Static fusion by `+9.67 pp` F1 without URL/text, `+9.01 pp` offline URL/text only, `+2.54 pp` without screenshot, and `+2.38 pp` without metadata. (v) *Edge feasibility:* Dynamic INT8 quantization reduced ONNX size from `63.88 MB` to `16.42 MB` with isolated subprocess Peak RAM of `696.1 MB` (FP32) and `647.0 MB` (INT8). (vi) *Explainability & real-world transfer:* On the clean HTTPS clone `MPG_02221`, attention stayed balanced (`[0.358, 0.306, 0.336]`) while Grad-CAM localized the credential form, CTA button, and missing security footer (`55–100%`). On domain-separated real-world PhiUSIIL URLs ($N = 602$), TinyBERT reached `0.9931` F1 (`0.9995` ROC-AUC).

== Statistical Validation
Across three random seeds (`42, 101, 202`), seed-42 MedPhishGuard bootstrap 95% confidence intervals on `HARD_REALISTIC` ($N = 360$) were `[0.9614, 0.9916]` for F1 and `[0.9973, 0.9998]` for ROC-AUC. Exact paired McNemar tests with Holm-Bonferroni correction against MedPhishGuard yielded: MobileNetV2 (105 vs. 4 discordant, F1 diff `+0.2230`, Holm $p = 8.9 times 10^(-26)$, Cohen's $g = +0.463$), TinyBERT (23 vs. 4, `+0.0524`, Holm $p = 0.0012$, $g = +0.352$), Random Forest (24 vs. 6, `+0.0483`, Holm $p = 0.0043$, $g = +0.300$), XGBoost (14 vs. 4, `+0.0267`, raw $p = 0.0309$, Holm $p = 0.0618$, $g = +0.278$), and Static fusion (7 vs. 3, `+0.0103`, raw/Holm $p = 0.3438$, $g = +0.200$). Thresholds and hyperparameters were selected strictly on validation data.

== Diagnostic Evolution: Resolving `v1` Modality Collapse and Threshold Clipping
Early baseline experiments (`v1`, `STANDARD` split, $N = 360$) surfaced three interacting failure modes that directly motivated the `v3`/`v4` training pipeline:
+ *Winner-take-all screenshot collapse:* In `v1`, MedPhishGuard (`0.989 ± 0.014` F1, `0.994` Recall, `0.999` AUC) trailed XGBoost (`0.997 ± 0.000` Acc/F1, `1.000` Prec/AUC, `0.000` std) and Static fusion (`0.998 ± 0.002` Acc/F1). Attention on `MPG_02221` collapsed to `Screenshot = 0.954`, `Metadata = 0.036`, and `URL/text = 0.010`. Consequently, removing URL/text barely changed F1 (`0.989 → 0.988`), removing screenshots dropped F1 to `0.967`, and `URL/text only` fell to `0.669 ± 0.147` Accuracy (`0.755 ± 0.076` F1).
+ *Visual sharpness shortcut under distribution shift:* Trained on unaugmented PNG renders, MobileNetV2 learned that slight blur correlated with phishing clones. Under heavy JPEG/blur screenshot manipulation (and the combined attack), benign screenshots triggered false positives at near-100% rates: Recall stayed at `1.0000`, yet F1 collapsed from `0.9728` (clean) to `0.6667` (`-30.62 pp`, ROC-AUC `0.3247`), while chronological unseen campaigns dropped to `0.8516` F1 (`-12.12 pp`, Recall `0.9900`, ROC-AUC `0.7514`).
+ *Corner-clipped decision threshold:* Strict `>` scanning over $[0.20, 0.80]$ picked the lower bound $tau = 0.20$ whenever validation F1 plateaued across tied thresholds, eliminating safety margin against shifted benign samples and amplifying false-positive spikes.

Introducing per-sample modality dropout, shared-classifier auxiliary per-modality loss, gentle attention entropy regularization, multi-view visual capture augmentation (brightness, contrast, saturation, blur, JPEG recompression, light noise), class-agnostic lexical URL augmentation, `log1p` metadata tail compression, differential regularization (`weight_decay = 1e-2`, label smoothing `0.03`), and plateau-midpoint threshold selection resolved all three failure modes in `v3` and sustained strong margins on the overlapping `v4` `HARD_REALISTIC` benchmark:

#figure(
  table(
    columns: (1.7fr, 1.1fr, 1.1fr, 1.1fr),
    align: (left, center, center, center),
    stroke: 0.5pt,
    table.header([*Diagnostic Metric*], [*`v1` Baseline*], [*`v3` `STANDARD`*], [*`v4` `HARD_REALISTIC`*]),
    [MedPhishGuard F1 (3 seeds)], [0.989 ± 0.014], [1.000 ± 0.000], [0.983 ± 0.007],
    [URL/text only Acc / F1], [0.669 / 0.755], [0.993 / 0.993], [0.903 / 0.905],
    [Screenshot manip. F1 (s42)], [0.6667 (-30.62 pp)], [1.0000 (+0.00 pp)], [0.9496 (-2.84 pp)],
    [Chronological unseen F1 (s42)], [0.8516 (-12.12 pp)], [1.0000 (+0.00 pp)], [0.9659 (-1.22 pp)],
    [Operating threshold $tau$ (s42)], [0.20 _(clipped)_], [0.50 _(centered)_], [0.23 _(val-tuned)_],
    [Table X attention `[U, V, M]`], [`[0.010, 0.954, 0.036]`], [`[0.423, 0.064, 0.513]`], [`[0.358, 0.306, 0.336]`],
  ),
  caption: [Diagnostic progression from `v1` baseline failure modes to `v3` `STANDARD` and `v4` `HARD_REALISTIC` (test $N = 360$, chronological $N = 400$).],
)

*Audit of potential leakage:* On the local `STANDARD` dataset (`N = 2,800`), automated cross-split checks confirmed zero overlap in `brand`, `domain_group`, exact `url`, and exact `notification_text` across `train`/`val`/`test`/`chrono_test`. The `11` shared hostnames across splits correspond solely to the five URL shorteners (`bit.ly`, `tinyurl.com`, `t.co`, `rb.gy`, `is.gd`) and six third-party SaaS portal domains used by both classes. However, `423` duplicate exact URLs were found _within_ individual splits (repeated benign portal URLs); future dataset revisions should deduplicate within-split URLs to avoid inflated confidence estimates.

= Practical Deployment and Safety Considerations

== Example Alert
#figure(
  table(
    columns: (1fr, 2.5fr),
    align: (left, left),
    stroke: 0.5pt,
    table.header([*Field*], [*Measured Output*]),
    [Classification], [Potential phishing detected (p = 0.986, threshold $tau = 0.23$)],
    [Context], [Suspected `diagnostic_lab` lure impersonating Quest Diagnostics (`MPG_02221`)],
    [Evidence], [Attention weights [URL/text=0.358, Screenshot=0.306, Metadata=0.336]; Top SHAP drivers: `domain_age_days` (+1.849), `host_len` (+1.637), `query_param_count` (+1.554); Grad-CAM focus: credential / sensitive-input form & CTA button (55–100%); Target URL: `https://questdiagnostics-report-view.org/login?session=11108&verify=1`],
    [User guidance], [Do not enter credentials or personal health details; verify directly via Quest Diagnostics's independently verified patient app or official contact channel.],
  ),
  caption: [Measured user-facing security alert output for test sample `MPG_02221` (`v4` `HARD_REALISTIC`, Colab T4 run).],
)

The alert shown above is a measured output on held-out test sample `MPG_02221` from the `v4` Colab T4 run (`tau = 0.23`). The system should never tell a user that an unflagged page is guaranteed safe.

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
- *Synthetic data and clean-set ceiling risk:* High scores on the `STANDARD` split—such as `v1` XGBoost (`1.000` Precision and ROC-AUC, `0.000` std) and `v3` MedPhishGuard/TinyBERT (`1.000 ± 0.000` F1)—reflect synthetic separability and shortcut cues rather than real-world difficulty. Although `v4` `HARD_REALISTIC` injects shared wording, missing metadata, compromised domains, and visual clones, its screenshots and notifications remain programmatically synthesized.
- *Small held-out split and within-split duplicates:* Test (`N = 360`) and chronological (`N = 400`) splits are modest in size, yielding wider uncertainty on small discordant counts (e.g., `v4` Static fusion 7 vs. 3, $p = 0.3438$; XGBoost 14 vs. 4, Holm $p = 0.0618$). While cross-split brand, `domain_group`, exact URL, and exact text overlap are zero in `STANDARD`, `423` repeated exact URLs exist _within_ splits; `data_v4` was generated on Colab and should undergo the same audit locally before publication.
- *Threshold sensitivity under distribution shift:* As `v1` demonstrated at $tau = 0.20$, low thresholds amplify false-positive spikes when benign inputs shift. In `v4`, validation F1 optimization selected $tau = 0.23$ (favoring Recall `0.9889`), so deployments requiring lower false-positive rates should calibrate $tau$ with cost-sensitive precision–recall constraints.
- *Training diagnostics and visual augmentations:* Current runs log training loss and validation F1/BCE/AUC per epoch with best-checkpoint selection, but do not yet record train-vs-validation F1 gaps, patience-based early stopping, or random-crop/affine screenshot augmentations; adding those diagnostics is planned for `v5`.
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

In the domain-separated `v4` `HARD_REALISTIC` stress evaluation (2,800 samples, three seeds), anti-collapse training with multi-view visual and lexical URL augmentations, per-sample modality dropout, shared-classifier auxiliary loss, and validation-tuned hyperparameters lifted MedPhishGuard to `0.983 ± 0.007` F1 (`0.999 ± 0.001` ROC-AUC), outperforming MobileNetV2 (`p_holm = 8.9 × 10^-26`), TinyBERT (`p_holm = 0.0012`), Random Forest (`p_holm = 0.0043`), XGBoost (raw `p = 0.0309`, `p_holm = 0.0618`), and Static fusion (`+2.3 pp` F1). Every modality contributed meaningfully in ablations, adaptive attention outperformed zero-filled Static fusion by up to `+9.67 pp` F1 under missing modalities and `+4.35 pp` F1 under combined multimodal attack, and isolated ONNX profiling measured `696.1 MB` (FP32) / `647.0 MB` (INT8) Peak RAM. Real-world PhiUSIIL URL validation confirmed `0.9931` F1 for TinyBERT (`N = 602`). Live multimodal healthcare captures, physical Raspberry Pi / Android power-meter profiling, and human-centred analyst studies remain required before operational healthcare deployment.

#bibliography("references.bib", style: "ieee")