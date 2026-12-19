"""
Generate Table X Practical Alert Output from a real held-out test phishing sample
using the trained seed-42 MedPhishGuard model, attention weights, SHAP metadata
attributions, and Grad-CAM visual saliency.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
from PIL import Image
from transformers import AutoTokenizer
from xgboost import XGBClassifier

from features import IMAGE_TRANSFORM, META_COLS, URL_FEAT_NAMES, MetadataPreprocessor, extract_url_engineered_features
from models import MedPhishGuard


CKPT_DIR = Path("checkpoints")
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
MODEL_NAME = "checkpoints/tinybert_local"


def compute_gradcam_region(model: MedPhishGuard, input_ids, attention_mask, image, meta) -> str:
    """Compute Grad-CAM on the last MobileNetV2 conv layer and return dominant vertical region."""
    activations = []
    gradients = []

    target_layer = model.vis_enc.features[-1]

    def fwd_hook(_m, _in, out):
        activations.append(out)

    def bwd_hook(_m, _gin, gout):
        gradients.append(gout[0])

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad()
    logits, _ = model(input_ids, attention_mask, image, meta)
    logits.backward()

    h1.remove()
    h2.remove()

    act = activations[0].detach()[0]       # (C, 7, 7)
    grad = gradients[0].detach()[0]        # (C, 7, 7)
    weights = grad.mean(dim=(1, 2))        # (C,)
    cam = torch.relu((weights.view(-1, 1, 1) * act).sum(dim=0)).numpy()  # (7, 7)

    # Map peak row in 7x7 grid to webpage UI zone
    row_energy = cam.mean(axis=1)
    peak_row = int(np.argmax(row_energy))
    if peak_row <= 1:
        return "address bar / header banner (top 0-30%)"
    elif peak_row <= 3:
        return "warning banner / portal title region (30-55%)"
    else:
        return "credential / sensitive-input form & CTA button (55-100%)"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(CKPT_DIR / "medphishguard_seed42.pt", map_location="cpu", weights_only=False)
    tau = float(ckpt["tau"])

    model = MedPhishGuard(MODEL_NAME, meta_dim=len(META_COLS), pretrained_vision=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    df = pd.read_csv(DATA_DIR / "dataset.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    meta_prep = MetadataPreprocessor(META_COLS).fit(train_df)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)

    # Pick a real diagnostic_lab / medical-report phishing sample from test set
    cand = test_df[(test_df["label"] == 1) & (test_df["category"] == "diagnostic_lab")]
    row = cand.iloc[0]
    sample_df = pd.DataFrame([row])

    combined = f"URL: {row['url']} [SEP] Text: {row['notification_text']}"
    enc = tokenizer([combined], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
    img = Image.open(DATA_DIR / row["screenshot_path"]).convert("RGB")
    img_t = IMAGE_TRANSFORM(img).unsqueeze(0).requires_grad_(True)
    meta_np = meta_prep.transform(sample_df)
    meta_t = torch.tensor(meta_np, dtype=torch.float32)

    with torch.no_grad():
        logits, alphas = model(enc["input_ids"], enc["attention_mask"], img_t, meta_t)
        prob = float(torch.sigmoid(logits).item())
        a_u, a_v, a_m = [round(float(x), 3) for x in alphas[0].tolist()]

    gradcam_zone = compute_gradcam_region(model, enc["input_ids"], enc["attention_mask"], img_t, meta_t)

    # SHAP explanation using trained XGBoost on URL + Metadata features
    xgb = XGBClassifier()
    xgb.load_model(str(CKPT_DIR / "xgb_seed42.json"))
    X_url = extract_url_engineered_features(sample_df)
    X_xgb = np.hstack([X_url, meta_np])
    feat_names = URL_FEAT_NAMES + META_COLS
    explainer = shap.TreeExplainer(xgb)
    shap_vals = explainer.shap_values(X_xgb)[0]
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:3]
    top_shap = [(feat_names[i], round(float(shap_vals[i]), 3)) for i in top_idx]

    classification = (
        f"Potential phishing detected (p = {prob:.3f}, threshold tau = {tau:.2f})"
        if prob >= tau else
        f"Not flagged (p = {prob:.3f}, threshold tau = {tau:.2f})"
    )

    evidence = (
        f"Attention weights [URL/text={a_u}, Screenshot={a_v}, Metadata={a_m}]; "
        f"Top SHAP drivers: {', '.join(f'{k} ({v:+.3f})' for k, v in top_shap)}; "
        f"Grad-CAM focus: {gradcam_zone}; "
        f"Target URL: {row['url']}"
    )

    alert = {
        "sample_id": row["sample_id"],
        "category": row["category"],
        "brand_impersonated": row["brand"],
        "url": row["url"],
        "notification_text": row["notification_text"],
        "probability": round(prob, 4),
        "threshold_tau": round(tau, 4),
        "attention_weights": {"url_text": a_u, "screenshot": a_v, "metadata": a_m},
        "top_shap_features": top_shap,
        "gradcam_region": gradcam_zone,
        "table_x": {
            "Classification": classification,
            "Context": f"Fake medical-report notification impersonating {row['brand']} ({row['sample_id']})",
            "Evidence": evidence,
            "User guidance": (
                f"Do not enter credentials or personal health details; verify directly via "
                f"{row['brand']}'s independently verified patient app or official contact channel."
            ),
        },
    }

    with open(RESULTS_DIR / "table10_alert.json", "w", encoding="utf-8") as f:
        json.dump(alert, f, indent=2)

    print("Table X Alert generated:")
    print(json.dumps(alert["table_x"], indent=2))


if __name__ == "__main__":
    main()
