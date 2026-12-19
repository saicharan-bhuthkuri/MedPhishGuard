"""
Main experimental pipeline for MedPhishGuard (Tables VI & VII + Statistical Validation).

Trains and evaluates:
  Table VI baselines & proposed model across multiple random seeds:
    - Random Forest (engineered URL features)
    - XGBoost (URL + metadata features)
    - TinyBERT (URL + notification text)
    - MobileNetV2 (webpage screenshots)
    - Static fusion (concatenated modality features)
    - MedPhishGuard (adaptive attention-based multimodal fusion)

  Table VII ablation configurations:
    - Full model
    - Without URL/text
    - Without screenshot
    - Without metadata
    - URL/text only

Saves per-seed metrics, aggregated mean +- std, bootstrap 95% CIs, paired
McNemar tests with Holm-Bonferroni correction, and seed-42 checkpoints/predictions.
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from xgboost import XGBClassifier

from eval_utils import (
    bootstrap_ci,
    compute_metrics,
    holm_bonferroni,
    paired_comparison,
    select_best_threshold,
)
from features import (
    META_COLS,
    MedPhishDataset,
    MetadataPreprocessor,
    extract_url_engineered_features,
)
from models import (
    MedPhishGuard,
    MobileNetV2Classifier,
    StaticFusionModel,
    TinyBERTClassifier,
)


SEEDS = [42, 101, 202]
MODEL_NAME = "checkpoints/tinybert_local"
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
CKPT_DIR = Path("checkpoints")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_torch(
    model: nn.Module,
    loader: DataLoader,
    mode: str,
    modality_mask: Tuple[int, int, int] = (1, 1, 1),
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            amask = batch["attention_mask"].to(device)
            img = batch["image"].to(device)
            meta = batch["meta"].to(device)
            y = batch["label"].numpy()

            if mode == "tinybert":
                logits = model(ids, amask)
            elif mode == "mobilenet":
                logits = model(img)
            elif mode == "static":
                logits = model(ids, amask, img, meta)
            elif mode == "medphish":
                mm = torch.tensor(modality_mask, dtype=torch.float32, device=device).unsqueeze(0).expand(ids.size(0), -1)
                logits, _ = model(ids, amask, img, meta, modality_mask=mm)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            p = torch.sigmoid(logits).cpu().numpy()
            probs.append(p)
            labels.append(y)
    return np.concatenate(probs), np.concatenate(labels)


def train_torch_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    mode: str,
    epochs: int = 4,
    lr: float = 3e-4,
    modality_mask: Tuple[int, int, int] = (1, 1, 1),
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, float]:
    model.to(device)
    # Freeze early MobileNetV2 & TinyBERT layers for fast CPU fine-tuning & generalization
    for name, param in model.named_parameters():
        if "vis_enc.features." in name or "encoder.features." in name:
            parts = name.split(".")
            for idx, pt in enumerate(parts):
                if pt == "features" and idx + 1 < len(parts) and parts[idx + 1].isdigit():
                    if int(parts[idx + 1]) < 14:
                        param.requires_grad = False
        if "embeddings." in name or "encoder.layer.0." in name or "encoder.layer.1." in name:
            param.requires_grad = False

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    criterion = nn.BCEWithLogitsLoss()

    best_val_f1 = -1.0
    best_state = None
    best_tau = 0.5

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            ids = batch["input_ids"].to(device)
            amask = batch["attention_mask"].to(device)
            img = batch["image"].to(device)
            meta = batch["meta"].to(device)
            y = batch["label"].to(device)

            optimizer.zero_grad()
            if mode == "tinybert":
                logits = model(ids, amask)
            elif mode == "mobilenet":
                logits = model(img)
            elif mode == "static":
                logits = model(ids, amask, img, meta)
            elif mode == "medphish":
                mm = torch.tensor(modality_mask, dtype=torch.float32, device=device).unsqueeze(0).expand(ids.size(0), -1)
                logits, _ = model(ids, amask, img, meta, modality_mask=mm)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        val_prob, val_y = predict_torch(model, val_loader, mode, modality_mask, device)
        tau = select_best_threshold(val_y, val_prob)
        val_m = compute_metrics(val_y, val_prob, tau)
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_tau = tau
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_tau


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    device = torch.device("cpu")

    df = pd.read_csv(DATA_DIR / "dataset.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Leak-free metadata preprocessing fitted on train only
    meta_prep = MetadataPreprocessor(META_COLS).fit(train_df)
    X_meta_train = meta_prep.transform(train_df)
    X_meta_val = meta_prep.transform(val_df)
    X_meta_test = meta_prep.transform(test_df)

    # Classical engineered URL features for RF & XGBoost
    X_url_train = extract_url_engineered_features(train_df)
    X_url_val = extract_url_engineered_features(val_df)
    X_url_test = extract_url_engineered_features(test_df)

    X_xgb_train = np.hstack([X_url_train, X_meta_train])
    X_xgb_val = np.hstack([X_url_val, X_meta_val])
    X_xgb_test = np.hstack([X_url_test, X_meta_test])

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    train_ds = MedPhishDataset(train_df, X_meta_train, tokenizer, DATA_DIR)
    val_ds = MedPhishDataset(val_df, X_meta_val, tokenizer, DATA_DIR)
    test_ds = MedPhishDataset(test_df, X_meta_test, tokenizer, DATA_DIR)

    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    table6_records: List[Dict] = []
    table7_records: List[Dict] = []
    seed42_probs: Dict[str, Tuple[np.ndarray, float]] = {}

    for seed in SEEDS:
        print(f"\n=== Running Seed {seed} ===")
        set_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

        # 1. Random Forest (URL engineered features)
        rf = RandomForestClassifier(n_estimators=200, max_depth=14, random_state=seed, n_jobs=-1)
        rf.fit(X_url_train, y_train)
        rf_val_p = rf.predict_proba(X_url_val)[:, 1]
        rf_tau = select_best_threshold(y_val, rf_val_p)
        rf_test_p = rf.predict_proba(X_url_test)[:, 1]
        rf_m = compute_metrics(y_test, rf_test_p, rf_tau)
        table6_records.append({"model": "Random Forest", "seed": seed, "tau": rf_tau, **rf_m})
        if seed == 42:
            seed42_probs["Random Forest"] = (rf_test_p, rf_tau)
        print(f"  Random Forest: {rf_m}")

        # 2. XGBoost (URL + Metadata features)
        xgb = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, random_state=seed,
            eval_metric="logloss", n_jobs=4,
        )
        xgb.fit(X_xgb_train, y_train)
        xgb_val_p = xgb.predict_proba(X_xgb_val)[:, 1]
        xgb_tau = select_best_threshold(y_val, xgb_val_p)
        xgb_test_p = xgb.predict_proba(X_xgb_test)[:, 1]
        xgb_m = compute_metrics(y_test, xgb_test_p, xgb_tau)
        table6_records.append({"model": "XGBoost", "seed": seed, "tau": xgb_tau, **xgb_m})
        if seed == 42:
            seed42_probs["XGBoost"] = (xgb_test_p, xgb_tau)
            xgb.save_model(str(CKPT_DIR / "xgb_seed42.json"))
        print(f"  XGBoost:       {xgb_m}")

        # 3. TinyBERT (URL + Text)
        t0 = time.time()
        tb = TinyBERTClassifier(MODEL_NAME)
        tb, tb_tau = train_torch_model(tb, train_loader, val_loader, "tinybert", epochs=3, lr=3.5e-4, device=device)
        tb_test_p, _ = predict_torch(tb, test_loader, "tinybert", device=device)
        tb_m = compute_metrics(y_test, tb_test_p, tb_tau)
        table6_records.append({"model": "TinyBERT", "seed": seed, "tau": tb_tau, **tb_m})
        if seed == 42:
            seed42_probs["TinyBERT"] = (tb_test_p, tb_tau)
        print(f"  TinyBERT:      {tb_m} ({time.time() - t0:.1f}s)")

        # 4. MobileNetV2 (Screenshot only)
        t0 = time.time()
        mn = MobileNetV2Classifier(pretrained=True)
        mn, mn_tau = train_torch_model(mn, train_loader, val_loader, "mobilenet", epochs=3, lr=5e-4, device=device)
        mn_test_p, _ = predict_torch(mn, test_loader, "mobilenet", device=device)
        mn_m = compute_metrics(y_test, mn_test_p, mn_tau)
        table6_records.append({"model": "MobileNetV2", "seed": seed, "tau": mn_tau, **mn_m})
        if seed == 42:
            seed42_probs["MobileNetV2"] = (mn_test_p, mn_tau)
        print(f"  MobileNetV2:   {mn_m} ({time.time() - t0:.1f}s)")

        # 5. Static fusion (Concatenation)
        t0 = time.time()
        sf = StaticFusionModel(MODEL_NAME, meta_dim=len(META_COLS), pretrained_vision=True)
        sf, sf_tau = train_torch_model(sf, train_loader, val_loader, "static", epochs=3, lr=3.5e-4, device=device)
        sf_test_p, _ = predict_torch(sf, test_loader, "static", device=device)
        sf_m = compute_metrics(y_test, sf_test_p, sf_tau)
        table6_records.append({"model": "Static fusion", "seed": seed, "tau": sf_tau, **sf_m})
        if seed == 42:
            seed42_probs["Static fusion"] = (sf_test_p, sf_tau)
        print(f"  Static fusion: {sf_m} ({time.time() - t0:.1f}s)")

        # 6. MedPhishGuard (Full proposed model)
        t0 = time.time()
        mpg = MedPhishGuard(MODEL_NAME, meta_dim=len(META_COLS), pretrained_vision=True)
        mpg, mpg_tau = train_torch_model(mpg, train_loader, val_loader, "medphish", epochs=3, lr=3.5e-4, modality_mask=(1, 1, 1), device=device)
        mpg_test_p, _ = predict_torch(mpg, test_loader, "medphish", modality_mask=(1, 1, 1), device=device)
        mpg_m = compute_metrics(y_test, mpg_test_p, mpg_tau)
        table6_records.append({"model": "MedPhishGuard", "seed": seed, "tau": mpg_tau, **mpg_m})
        table7_records.append({"config": "Full model", "seed": seed, "tau": mpg_tau, **mpg_m})
        if seed == 42:
            seed42_probs["MedPhishGuard"] = (mpg_test_p, mpg_tau)
            torch.save({
                "state_dict": mpg.state_dict(),
                "tau": mpg_tau,
                "meta_medians": meta_prep.medians,
                "scaler_mean": meta_prep.scaler.mean_.tolist(),
                "scaler_scale": meta_prep.scaler.scale_.tolist(),
            }, CKPT_DIR / "medphishguard_seed42.pt")
        print(f"  MedPhishGuard: {mpg_m} ({time.time() - t0:.1f}s)")

        # Table VII Ablations (evaluating controlled modality-masked variants)
        ablations = [
            ("Without URL/text", (0, 1, 1)),
            ("Without screenshot", (1, 0, 1)),
            ("Without metadata", (1, 1, 0)),
            ("URL/text only", (1, 0, 0)),
        ]
        for cfg_name, mask in ablations:
            # Select threshold on validation with that modality mask, then evaluate on test
            val_p, _ = predict_torch(mpg, val_loader, "medphish", modality_mask=mask, device=device)
            abl_tau = select_best_threshold(y_val, val_p)
            test_p, _ = predict_torch(mpg, test_loader, "medphish", modality_mask=mask, device=device)
            abl_m = compute_metrics(y_test, test_p, abl_tau)
            table7_records.append({"config": cfg_name, "seed": seed, "tau": abl_tau, **abl_m})
            print(f"  Ablation [{cfg_name}]: {abl_m}")

    # Save raw per-seed logs
    t6_df = pd.DataFrame(table6_records)
    t7_df = pd.DataFrame(table7_records)
    t6_df.to_csv(RESULTS_DIR / "table6_per_seed.csv", index=False)
    t7_df.to_csv(RESULTS_DIR / "table7_per_seed.csv", index=False)

    # Aggregate mean +- std
    t6_summary = t6_df.groupby("model", sort=False)[["accuracy", "precision", "recall", "f1", "roc_auc"]].agg(["mean", "std"])
    t7_summary = t7_df.groupby("config", sort=False)[["accuracy", "recall", "f1"]].agg(["mean", "std"])
    t6_summary.to_csv(RESULTS_DIR / "table6_summary.csv")
    t7_summary.to_csv(RESULTS_DIR / "table7_summary.csv")

    # Statistical Validation (Section VII-F): Bootstrap CIs + Paired McNemar tests
    mpg_prob, mpg_tau = seed42_probs["MedPhishGuard"]
    cis = bootstrap_ci(y_test, mpg_prob, mpg_tau, n_boot=1000, seed=42)

    baselines = ["Random Forest", "XGBoost", "TinyBERT", "MobileNetV2", "Static fusion"]
    paired_rows = []
    raw_pvals = []
    for b_name in baselines:
        b_prob, b_tau = seed42_probs[b_name]
        res = paired_comparison(y_test, mpg_prob, mpg_tau, b_prob, b_tau)
        paired_rows.append({"baseline": b_name, **res})
        raw_pvals.append(res["p_value"])

    adj_pvals = holm_bonferroni(raw_pvals)
    for row, adj_p in zip(paired_rows, adj_pvals):
        row["p_value_holm"] = adj_p

    stat_out = {
        "seeds": SEEDS,
        "test_set_size": int(len(y_test)),
        "medphishguard_seed42_bootstrap_95ci": cis,
        "paired_tests_vs_medphishguard_seed42": paired_rows,
    }
    with open(RESULTS_DIR / "statistical_validation.json", "w", encoding="utf-8") as f:
        json.dump(stat_out, f, indent=2)

    print("\n=== All Table VI & VII experiments completed! ===")


if __name__ == "__main__":
    main()
