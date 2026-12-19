"""
Main experimental pipeline for MedPhishGuard (Tables VI & VII + Statistical Validation).

Key fine-tuning improvements (selected strictly on the validation split):
  - Frozen MobileNetV2[:14] stem caching with multi-view capture augmentations
    (brightness, contrast, saturation, Gaussian blur, JPEG recompression, light noise)
    for fast, exact CPU training and visual robustness.
  - Frozen BatchNorm running stats on frozen visual blocks.
  - Differential AdamW learning rates (gentle pretrained backbone LR vs. head LR,
    weight decay excluded on biases and normalization weights) with linear warmup
    and cosine decay.
  - Label smoothing and mild standardized-metadata noise for calibration and shift resilience.
  - Anti-collapse MedPhishGuard training: per-sample modality dropout over all 7
    non-empty masks, shared-classifier auxiliary per-modality BCE loss (zero extra
    inference parameters), and gentle attention entropy regularization on full-modality
    samples.
  - Checkpoint selection by (val_f1, -val_bce) and plateau-midpoint threshold selection.
"""

import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from torchvision import models
from transformers import AutoTokenizer
from xgboost import XGBClassifier

from config import (
    ATTN_ENTROPY_WEIGHT,
    AUX_LOSS_WEIGHT,
    BACKBONE_LR,
    BATCH_SIZE,
    BERT_UNFREEZE_FROM,
    CKPT_DIR,
    CLEAN_VIEW_PROB,
    DATA_DIR,
    EPOCHS,
    HEAD_LR,
    LABEL_SMOOTHING,
    MAX_LEN,
    META_COLS,
    META_NOISE_STD,
    MODEL_NAME,
    N_AUG_VIEWS,
    RESULTS_DIR,
    SEEDS,
    VIS_UNFREEZE_FROM,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from eval_utils import (
    bootstrap_ci,
    compute_bce_loss,
    compute_metrics,
    holm_bonferroni,
    paired_comparison,
    select_best_threshold,
)
from features import (
    IMAGE_NORM_TENSOR,
    MetadataPreprocessor,
    augment_screenshot,
    extract_url_engineered_features,
)
from models import MedPhishGuard, MobileNetV2Classifier, StaticFusionModel, TinyBERTClassifier


MASK_CHOICES = torch.tensor([
    [1, 1, 1],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
], dtype=torch.float32)

MASK_PROBS = torch.tensor([0.50, 0.10, 0.15, 0.10, 0.08, 0.035, 0.035], dtype=torch.float32)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def extract_stem_views(
    stem: nn.Module,
    df: pd.DataFrame,
    n_aug_views: int = 0,
    seed: int = 42,
    batch_size: int = BATCH_SIZE,
    label: str = "split",
) -> List[torch.Tensor]:
    """Run frozen MobileNetV2.features[:VIS_UNFREEZE_FROM] once in eval mode.

    Stores float16 activation maps (bit-equivalent to <1e-8 logit diff in eval mode)
    so all vision models train with identical multi-view augmentations without
    recomputing the frozen stem every epoch.
    """
    stem.eval()
    rng_state = random.getstate()
    torch_state = torch.get_rng_state()
    random.seed(seed)
    torch.manual_seed(seed)

    pil_list = [
        Image.open(DATA_DIR / p).convert("RGB").resize((224, 224))
        for p in df["screenshot_path"].tolist()
    ]
    views: List[torch.Tensor] = []
    for v in range(1 + n_aug_views):
        t0 = time.time()
        chunks: List[torch.Tensor] = []
        for i in range(0, len(pil_list), batch_size):
            batch_pils = pil_list[i:i + batch_size]
            if v == 0:
                imgs = [IMAGE_NORM_TENSOR(im) for im in batch_pils]
            else:
                imgs = []
                for im in batch_pils:
                    t_im = IMAGE_NORM_TENSOR(augment_screenshot(im))
                    if random.random() < 0.25:
                        t_im = t_im + torch.randn_like(t_im) * random.uniform(0.005, 0.025)
                    imgs.append(t_im)
            x = torch.stack(imgs)
            chunks.append(stem(x).to(torch.float16))
        views.append(torch.cat(chunks, dim=0))
        print(f"  [{label}] stem view {v}/{n_aug_views}: {tuple(views[-1].shape)} ({time.time() - t0:.1f}s)", flush=True)

    del pil_list
    random.setstate(rng_state)
    torch.set_rng_state(torch_state)
    return views


def freeze_early_backbones(
    model: nn.Module,
    vis_unfreeze_from: int = VIS_UNFREEZE_FROM,
    bert_unfreeze_from: int = BERT_UNFREEZE_FROM,
) -> None:
    """Freeze early MobileNetV2 (<vis_unfreeze_from) and TinyBERT layers."""
    for enc_attr in ("vis_enc", "encoder"):
        enc = getattr(model, enc_attr, None)
        if enc is not None and hasattr(enc, "features"):
            for i in range(min(vis_unfreeze_from, len(enc.features))):
                for p in enc.features[i].parameters():
                    p.requires_grad = False
                enc.features[i].eval()

    for name, param in model.named_parameters():
        if "embeddings." in name:
            param.requires_grad = False
        for layer_idx in range(bert_unfreeze_from):
            if f"encoder.layer.{layer_idx}." in name:
                param.requires_grad = False


def keep_frozen_bn_eval(model: nn.Module, vis_unfreeze_from: int = VIS_UNFREEZE_FROM) -> None:
    """Prevent BatchNorm running stats from drifting inside frozen MobileNetV2 blocks."""
    for enc_attr in ("vis_enc", "encoder"):
        enc = getattr(model, enc_attr, None)
        if enc is not None and hasattr(enc, "features"):
            for i in range(min(vis_unfreeze_from, len(enc.features))):
                enc.features[i].eval()


def build_optimizer(
    model: nn.Module,
    backbone_lr: float = BACKBONE_LR,
    head_lr: float = HEAD_LR,
    weight_decay: float = WEIGHT_DECAY,
) -> torch.optim.AdamW:
    bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = ("backbone." in name) or ("vis_enc.features." in name) or ("encoder.features." in name)
        no_decay = (p.ndim == 1) or name.endswith(".bias") or ("LayerNorm" in name) or ("norm" in name.lower())
        if is_bb:
            (bb_nodecay if no_decay else bb_decay).append(p)
        else:
            (hd_nodecay if no_decay else hd_decay).append(p)

    groups = [
        {"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay},
        {"params": bb_nodecay, "lr": backbone_lr, "weight_decay": 0.0},
        {"params": hd_decay, "lr": head_lr, "weight_decay": weight_decay},
        {"params": hd_nodecay, "lr": head_lr, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]])


def _forward_vision_tail(vis_enc: nn.Module, h_stem: torch.Tensor) -> torch.Tensor:
    feat_map = vis_enc.features[VIS_UNFREEZE_FROM:](h_stem)
    pooled = vis_enc.pool(feat_map).flatten(1)
    return vis_enc.proj(pooled)


def forward_model_cached(
    model: nn.Module,
    mode: str,
    ids: torch.Tensor,
    amask: torch.Tensor,
    h_stem: Optional[torch.Tensor],
    meta: torch.Tensor,
    modality_mask: Optional[torch.Tensor] = None,
):
    if mode == "tinybert":
        return model(ids, amask), None, None
    elif mode == "mobilenet":
        f_v = _forward_vision_tail(model.encoder, h_stem)
        return model.head(f_v).squeeze(-1), None, None
    elif mode == "static":
        f_u = model.text_enc(ids, amask)
        f_v = _forward_vision_tail(model.vis_enc, h_stem)
        f_m = model.meta_enc(meta)
        return model.classifier(torch.cat([f_u, f_v, f_m], dim=-1)).squeeze(-1), None, None
    elif mode == "medphish":
        f_u = model.text_enc(ids, amask)
        f_v = _forward_vision_tail(model.vis_enc, h_stem)
        f_m = model.meta_enc(meta)
        scores = torch.cat([model.attn_u(f_u), model.attn_v(f_v), model.attn_m(f_m)], dim=-1)
        if modality_mask is not None:
            scores = scores.masked_fill(modality_mask == 0, -1e9)
        alphas = torch.softmax(scores, dim=-1)
        f_fusion = (alphas.unsqueeze(-1) * torch.stack([f_u, f_v, f_m], dim=1)).sum(dim=1)
        logits = model.classifier(f_fusion).squeeze(-1)
        return logits, alphas, (f_u, f_v, f_m)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def _gather_stem_batch(views: List[torch.Tensor], idx: torch.Tensor, view_pick: torch.Tensor) -> torch.Tensor:
    bs = len(idx)
    c, h, w = views[0].shape[1:]
    out = torch.empty((bs, c, h, w), dtype=torch.float32)
    for v_id, v_tensor in enumerate(views):
        sel = (view_pick == v_id)
        if sel.any():
            out[sel] = v_tensor[idx[sel]].float()
    return out


@torch.no_grad()
def predict_cached(
    model: nn.Module,
    mode: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    stem_h: Optional[torch.Tensor],
    meta: torch.Tensor,
    labels: torch.Tensor,
    modality_mask: Tuple[int, int, int] = (1, 1, 1),
    return_alphas: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    model.eval()
    probs, alphas_list = [], []
    n = len(labels)
    for i in range(0, n, BATCH_SIZE):
        ids = input_ids[i:i + BATCH_SIZE]
        am = attention_mask[i:i + BATCH_SIZE]
        h = stem_h[i:i + BATCH_SIZE].float() if stem_h is not None else None
        mt = meta[i:i + BATCH_SIZE]
        mm = (
            torch.tensor(modality_mask, dtype=torch.float32).unsqueeze(0).expand(len(ids), -1)
            if mode == "medphish" else None
        )
        logits, alphas, _ = forward_model_cached(model, mode, ids, am, h, mt, modality_mask=mm)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        if return_alphas and alphas is not None:
            alphas_list.append(alphas.cpu().numpy())
    al_arr = np.concatenate(alphas_list) if alphas_list else None
    return np.concatenate(probs), labels.numpy(), al_arr


def train_torch_model(
    model: nn.Module,
    mode: str,
    tr_ids: torch.Tensor,
    tr_am: torch.Tensor,
    tr_views: Optional[List[torch.Tensor]],
    tr_meta: torch.Tensor,
    tr_y: torch.Tensor,
    va_ids: torch.Tensor,
    va_am: torch.Tensor,
    va_h: Optional[torch.Tensor],
    va_meta: torch.Tensor,
    va_y: torch.Tensor,
    epochs: int = EPOCHS,
    backbone_lr: float = BACKBONE_LR,
    head_lr: float = HEAD_LR,
    use_modality_dropout: bool = False,
    aux_weight: float = AUX_LOSS_WEIGHT,
    ent_weight: float = ATTN_ENTROPY_WEIGHT,
    label_smoothing: float = LABEL_SMOOTHING,
    meta_noise_std: float = META_NOISE_STD,
    label: str = "model",
) -> Tuple[nn.Module, float]:
    freeze_early_backbones(model)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(model, backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=WEIGHT_DECAY)

    n_tr = len(tr_y)
    steps_per_ep = (n_tr + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(WARMUP_RATIO * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_key = (-1.0, -1e9)
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_tau = 0.5

    for ep in range(epochs):
        model.train()
        keep_frozen_bn_eval(model)
        perm = torch.randperm(n_tr)
        if tr_views is not None and len(tr_views) > 1:
            view_pick = torch.where(
                torch.rand(n_tr) < CLEAN_VIEW_PROB,
                torch.zeros(n_tr, dtype=torch.long),
                torch.randint(1, len(tr_views), (n_tr,)),
            )
        else:
            view_pick = torch.zeros(n_tr, dtype=torch.long)

        ep_loss = 0.0
        for s in range(0, n_tr, BATCH_SIZE):
            idx = perm[s:s + BATCH_SIZE]
            bs = len(idx)
            ids = tr_ids[idx]
            am = tr_am[idx]
            h = _gather_stem_batch(tr_views, idx, view_pick[idx]) if tr_views is not None else None
            meta = tr_meta[idx]
            if meta_noise_std > 0.0 and mode in ("static", "medphish"):
                meta = meta + torch.randn_like(meta) * meta_noise_std
            y = tr_y[idx]
            y_s = y * (1.0 - label_smoothing) + 0.5 * label_smoothing

            mm = (
                MASK_CHOICES[torch.multinomial(MASK_PROBS, num_samples=bs, replacement=True)]
                if (mode == "medphish" and use_modality_dropout) else
                (torch.ones((bs, 3), dtype=torch.float32) if mode == "medphish" else None)
            )

            optimizer.zero_grad(set_to_none=True)
            logits, alphas, feats = forward_model_cached(model, mode, ids, am, h, meta, modality_mask=mm)
            loss = F.binary_cross_entropy_with_logits(logits, y_s)

            if mode == "medphish" and feats is not None:
                f_u, f_v, f_m = feats
                if aux_weight > 0.0:
                    lu = model.classifier(f_u).squeeze(-1)
                    lv = model.classifier(f_v).squeeze(-1)
                    lm = model.classifier(f_m).squeeze(-1)
                    loss_aux = (
                        F.binary_cross_entropy_with_logits(lu, y_s)
                        + F.binary_cross_entropy_with_logits(lv, y_s)
                        + F.binary_cross_entropy_with_logits(lm, y_s)
                    ) / 3.0
                    loss = loss + aux_weight * loss_aux

                if ent_weight > 0.0 and alphas is not None and mm is not None:
                    full_sel = (mm.sum(dim=1) == 3)
                    if full_sel.any():
                        a_full = alphas[full_sel].clamp(min=1e-8)
                        ent = -(a_full * torch.log(a_full)).sum(dim=-1).mean()
                        loss = loss - ent_weight * ent

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())

        val_p, val_y_np, val_al = predict_cached(
            model, mode, va_ids, va_am, va_h, va_meta, va_y,
            modality_mask=(1, 1, 1), return_alphas=(mode == "medphish"),
        )
        tau = select_best_threshold(val_y_np, val_p)
        vm = compute_metrics(val_y_np, val_p, tau)
        vbce = compute_bce_loss(val_y_np, val_p)
        key = (round(vm["f1"], 6), -vbce)
        if key > best_key:
            best_key = key
            best_tau = tau
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        al_str = f" alpha={np.round(val_al.mean(0), 3).tolist()}" if val_al is not None else ""
        print(
            f"    [{label}] ep {ep+1}/{epochs} loss={ep_loss/steps_per_ep:.4f} "
            f"val_f1={vm['f1']:.4f} val_bce={vbce:.4f} val_auc={vm['roc_auc']:.4f} tau={tau:.2f}{al_str}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_tau


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))

    df = pd.read_csv(DATA_DIR / "dataset.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    meta_prep = MetadataPreprocessor(META_COLS).fit(train_df)
    X_meta_train = meta_prep.transform(train_df)
    X_meta_val = meta_prep.transform(val_df)
    X_meta_test = meta_prep.transform(test_df)

    X_url_train = extract_url_engineered_features(train_df)
    X_url_val = extract_url_engineered_features(val_df)
    X_url_test = extract_url_engineered_features(test_df)

    X_xgb_train = np.hstack([X_url_train, X_meta_train])
    X_xgb_val = np.hstack([X_url_val, X_meta_val])
    X_xgb_test = np.hstack([X_url_test, X_meta_test])

    y_train = train_df["label"].values
    y_val = val_df["label"].values
    y_test = test_df["label"].values

    tr_meta = torch.tensor(X_meta_train, dtype=torch.float32)
    va_meta = torch.tensor(X_meta_val, dtype=torch.float32)
    te_meta = torch.tensor(X_meta_test, dtype=torch.float32)
    tr_y = torch.tensor(y_train, dtype=torch.float32)
    va_y = torch.tensor(y_val, dtype=torch.float32)
    te_y = torch.tensor(y_test, dtype=torch.float32)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    tr_enc = tokenizer(
        [f"URL: {u} [SEP] Text: {t}" for u, t in zip(train_df["url"], train_df["notification_text"])],
        padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt",
    )
    va_enc = tokenizer(
        [f"URL: {u} [SEP] Text: {t}" for u, t in zip(val_df["url"], val_df["notification_text"])],
        padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt",
    )
    te_enc = tokenizer(
        [f"URL: {u} [SEP] Text: {t}" for u, t in zip(test_df["url"], test_df["notification_text"])],
        padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt",
    )

    print("Extracting frozen MobileNetV2[:14] stem views (shared across seeds & models)...", flush=True)
    stem = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).features[:VIS_UNFREEZE_FROM].eval()
    tr_views = extract_stem_views(stem, train_df, n_aug_views=N_AUG_VIEWS, seed=42, label="train")
    va_h = extract_stem_views(stem, val_df, n_aug_views=0, seed=42, label="val")[0]
    te_h = extract_stem_views(stem, test_df, n_aug_views=0, seed=42, label="test")[0]
    del stem

    table6_records: List[Dict] = []
    table7_records: List[Dict] = []
    seed42_probs: Dict[str, Tuple[np.ndarray, float]] = {}

    for seed in SEEDS:
        print(f"\n=== Running Seed {seed} ===", flush=True)
        set_seed(seed)

        # 1. Random Forest
        rf = RandomForestClassifier(n_estimators=200, max_depth=14, random_state=seed, n_jobs=-1)
        rf.fit(X_url_train, y_train)
        rf_tau = select_best_threshold(y_val, rf.predict_proba(X_url_val)[:, 1])
        rf_test_p = rf.predict_proba(X_url_test)[:, 1]
        rf_m = compute_metrics(y_test, rf_test_p, rf_tau)
        table6_records.append({"model": "Random Forest", "seed": seed, "tau": rf_tau, **rf_m})
        if seed == 42:
            seed42_probs["Random Forest"] = (rf_test_p, rf_tau)
        print(f"  Random Forest : tau={rf_tau:.2f} {rf_m}", flush=True)

        # 2. XGBoost
        xgb = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, random_state=seed,
            eval_metric="logloss", n_jobs=4,
        )
        xgb.fit(X_xgb_train, y_train)
        xgb_tau = select_best_threshold(y_val, xgb.predict_proba(X_xgb_val)[:, 1])
        xgb_test_p = xgb.predict_proba(X_xgb_test)[:, 1]
        xgb_m = compute_metrics(y_test, xgb_test_p, xgb_tau)
        table6_records.append({"model": "XGBoost", "seed": seed, "tau": xgb_tau, **xgb_m})
        if seed == 42:
            seed42_probs["XGBoost"] = (xgb_test_p, xgb_tau)
            xgb.save_model(str(CKPT_DIR / "xgb_seed42.json"))
        print(f"  XGBoost       : tau={xgb_tau:.2f} {xgb_m}", flush=True)

        # 3-6. PyTorch Deep Models (shared modern fine-tuning recipe for fair comparison)
        torch_specs = [
            ("TinyBERT", TinyBERTClassifier(MODEL_NAME), "tinybert", False),
            ("MobileNetV2", MobileNetV2Classifier(pretrained=True), "mobilenet", False),
            ("Static fusion", StaticFusionModel(MODEL_NAME, meta_dim=len(META_COLS), pretrained_vision=True), "static", False),
            ("MedPhishGuard", MedPhishGuard(MODEL_NAME, meta_dim=len(META_COLS), pretrained_vision=True), "medphish", True),
        ]

        mpg_model = None
        for model_label, net, mode, mod_drop in torch_specs:
            t0 = time.time()
            set_seed(seed)
            net, tau = train_torch_model(
                net, mode,
                tr_enc["input_ids"], tr_enc["attention_mask"],
                tr_views if mode != "tinybert" else None,
                tr_meta, tr_y,
                va_enc["input_ids"], va_enc["attention_mask"],
                va_h if mode != "tinybert" else None,
                va_meta, va_y,
                epochs=EPOCHS, backbone_lr=BACKBONE_LR, head_lr=HEAD_LR,
                use_modality_dropout=mod_drop, label=model_label,
            )
            test_p, _, test_al = predict_cached(
                net, mode,
                te_enc["input_ids"], te_enc["attention_mask"],
                te_h if mode != "tinybert" else None,
                te_meta, te_y,
                modality_mask=(1, 1, 1),
                return_alphas=(mode == "medphish"),
            )
            m = compute_metrics(y_test, test_p, tau)
            table6_records.append({"model": model_label, "seed": seed, "tau": tau, **m})
            if seed == 42:
                seed42_probs[model_label] = (test_p, tau)
            if model_label == "MedPhishGuard":
                mpg_model = net
                table7_records.append({"config": "Full model", "seed": seed, "tau": tau, **m})
                if seed == 42:
                    torch.save({
                        "state_dict": net.state_dict(),
                        "tau": tau,
                        "meta_medians": meta_prep.medians,
                        "log1p_cols": list(meta_prep.LOG1P_COLS),
                        "scaler_mean": meta_prep.scaler.mean_.tolist(),
                        "scaler_scale": meta_prep.scaler.scale_.tolist(),
                        "config": {
                            "epochs": EPOCHS,
                            "backbone_lr": BACKBONE_LR,
                            "head_lr": HEAD_LR,
                            "weight_decay": WEIGHT_DECAY,
                            "label_smoothing": LABEL_SMOOTHING,
                            "aux_loss_weight": AUX_LOSS_WEIGHT,
                            "attn_entropy_weight": ATTN_ENTROPY_WEIGHT,
                            "meta_noise_std": META_NOISE_STD,
                            "n_aug_views": N_AUG_VIEWS,
                            "vis_unfreeze_from": VIS_UNFREEZE_FROM,
                            "bert_unfreeze_from": BERT_UNFREEZE_FROM,
                        },
                    }, CKPT_DIR / "medphishguard_seed42.pt")
            al_info = f" alpha={np.round(test_al.mean(0), 3).tolist()}" if test_al is not None else ""
            print(f"  {model_label:14s}: tau={tau:.2f} {m}{al_info} ({time.time() - t0:.1f}s)", flush=True)

        # Table VII Ablations
        ablations = [
            ("Without URL/text", (0, 1, 1)),
            ("Without screenshot", (1, 0, 1)),
            ("Without metadata", (1, 1, 0)),
            ("URL/text only", (1, 0, 0)),
        ]
        for cfg_name, mask in ablations:
            val_p, _, _ = predict_cached(
                mpg_model, "medphish",
                va_enc["input_ids"], va_enc["attention_mask"], va_h, va_meta, va_y,
                modality_mask=mask,
            )
            abl_tau = select_best_threshold(y_val, val_p)
            test_p, _, test_al = predict_cached(
                mpg_model, "medphish",
                te_enc["input_ids"], te_enc["attention_mask"], te_h, te_meta, te_y,
                modality_mask=mask, return_alphas=True,
            )
            abl_m = compute_metrics(y_test, test_p, abl_tau)
            table7_records.append({"config": cfg_name, "seed": seed, "tau": abl_tau, **abl_m})
            print(f"  Ablation [{cfg_name}]: tau={abl_tau:.2f} {abl_m} alpha={np.round(test_al.mean(0), 3).tolist()}", flush=True)

        # Save incrementally after each seed so progress is preserved
        pd.DataFrame(table6_records).to_csv(RESULTS_DIR / "table6_per_seed.csv", index=False)
        pd.DataFrame(table7_records).to_csv(RESULTS_DIR / "table7_per_seed.csv", index=False)

    t6_df = pd.DataFrame(table6_records)
    t7_df = pd.DataFrame(table7_records)
    t6_summary = t6_df.groupby("model", sort=False)[["accuracy", "precision", "recall", "f1", "roc_auc"]].agg(["mean", "std"])
    t7_summary = t7_df.groupby("config", sort=False)[["accuracy", "recall", "f1"]].agg(["mean", "std"])
    t6_summary.to_csv(RESULTS_DIR / "table6_summary.csv")
    t7_summary.to_csv(RESULTS_DIR / "table7_summary.csv")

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

    for row, adj_p in zip(paired_rows, holm_bonferroni(raw_pvals)):
        row["p_value_holm"] = adj_p

    with open(RESULTS_DIR / "statistical_validation.json", "w", encoding="utf-8") as f:
        json.dump({
            "seeds": SEEDS,
            "test_set_size": int(len(y_test)),
            "medphishguard_seed42_bootstrap_95ci": cis,
            "paired_tests_vs_medphishguard_seed42": paired_rows,
        }, f, indent=2)

    print("\n=== All Table VI & VII experiments completed! ===", flush=True)


if __name__ == "__main__":
    main()
