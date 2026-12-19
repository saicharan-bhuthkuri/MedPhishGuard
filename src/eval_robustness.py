"""
Robustness Evaluation for MedPhishGuard (Table IX).

Evaluates the trained seed-42 MedPhishGuard model under:
  1. Clean test samples (Reference)
  2. URL obfuscation
  3. Text modification
  4. Screenshot manipulation
  5. Combined multimodal attack
  6. Chronological unseen campaigns
"""

import json
import random
from io import BytesIO
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from config import CKPT_DIR, DATA_DIR, MAX_LEN, META_COLS, MODEL_NAME, RESULTS_DIR
from eval_utils import compute_metrics
from features import IMAGE_TRANSFORM, MetadataPreprocessor
from models import MedPhishGuard


def obfuscate_url(url: str, rng: random.Random) -> str:
    if "://" in url:
        scheme, rest = url.split("://", 1)
    else:
        scheme, rest = "https", url
    parts = rest.split("/", 1)
    host = parts[0]
    path = parts[1] if len(parts) > 1 else ""
    # Add deep subdomain + homoglyph + query padding
    host_obf = host.replace("o", "0", 1) if rng.random() < 0.5 else f"cdn.auth-v2.{host}"
    suffix = f"?next=portal&session_id={rng.randint(100000, 999999)}"
    if "?" in path:
        return f"{scheme}://{host_obf}/{path}&utm_src=alert"
    return f"{scheme}://{host_obf}/{path}{suffix}"


def modify_text(text: str) -> str:
    replacements = [
        ("URGENT", "Time-sensitive"),
        ("Urgent", "Important"),
        ("suspended", "temporarily restricted"),
        ("immediately", "at your earliest convenience"),
        ("Medical Report", "Clinical Summary"),
        ("Lab Result", "Diagnostic Note"),
        ("verify", "confirm"),
        ("Verify", "Confirm"),
        ("Click below", "Follow the link"),
        ("Action Required", "Account Notice"),
    ]
    out = text
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def manipulate_screenshot(img: Image.Image, rng: random.Random) -> Image.Image:
    # Brightness/contrast jitter + Gaussian blur + JPEG compression artifacts
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.80, 1.15))
    img = img.filter(ImageFilter.GaussianBlur(radius=1.1))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=35)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class PerturbedDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        meta_features: np.ndarray,
        tokenizer,
        data_root: Path,
        perturb_url: bool = False,
        perturb_text: bool = False,
        perturb_img: bool = False,
        seed: int = 42,
    ):
        self.df = df.reset_index(drop=True).copy()
        self.meta = meta_features.astype(np.float32)
        self.data_root = Path(data_root)
        self.perturb_img = perturb_img
        self.rng = random.Random(seed)

        urls = [obfuscate_url(u, self.rng) if perturb_url else u for u in self.df["url"].tolist()]
        texts = [modify_text(t) if perturb_text else t for t in self.df["notification_text"].tolist()]
        combined = [f"URL: {u} [SEP] Text: {t}" for u, t in zip(urls, texts)]

        enc = tokenizer(combined, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = torch.tensor(self.df["label"].values, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img = Image.open(self.data_root / self.df.loc[idx, "screenshot_path"]).convert("RGB")
        if self.perturb_img:
            img = manipulate_screenshot(img, random.Random(idx + 999))
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "image": IMAGE_TRANSFORM(img),
            "meta": torch.tensor(self.meta[idx], dtype=torch.float32),
            "label": self.labels[idx],
        }


@torch.inference_mode()
def eval_loader(model: MedPhishGuard, loader: DataLoader, tau: float) -> Dict:
    model.eval()
    probs, labels, alphas = [], [], []
    for batch in loader:
        logits, al = model(
            batch["input_ids"],
            batch["attention_mask"],
            batch["image"],
            batch["meta"],
            modality_mask=None,
        )
        probs.append(torch.sigmoid(logits).numpy())
        labels.append(batch["label"].numpy())
        alphas.append(al.numpy())
    metrics = compute_metrics(np.concatenate(labels), np.concatenate(probs), tau)
    metrics["alpha_mean"] = [round(float(x), 3) for x in np.concatenate(alphas).mean(axis=0)]
    return metrics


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
    chrono_df = df[df["split"] == "chrono_test"].reset_index(drop=True)

    meta_prep = MetadataPreprocessor(META_COLS).fit(train_df)
    X_meta_test = meta_prep.transform(test_df)
    X_meta_chrono = meta_prep.transform(chrono_df)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)

    conditions = [
        ("Clean test samples", test_df, X_meta_test, False, False, False),
        ("URL obfuscation", test_df, X_meta_test, True, False, False),
        ("Text modification", test_df, X_meta_test, False, True, False),
        ("Screenshot manipulation", test_df, X_meta_test, False, False, True),
        ("Combined multimodal attack", test_df, X_meta_test, True, True, True),
        ("Chronological unseen campaigns", chrono_df, X_meta_chrono, False, False, False),
    ]

    rows: List[Dict] = []
    clean_recall = None
    clean_f1 = None

    for name, sub_df, sub_meta, p_u, p_t, p_i in conditions:
        ds = PerturbedDataset(
            sub_df, sub_meta, tokenizer, DATA_DIR,
            perturb_url=p_u, perturb_text=p_t, perturb_img=p_i, seed=42,
        )
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        m = eval_loader(model, loader, tau)
        if clean_recall is None:
            clean_recall = m["recall"]
            clean_f1 = m["f1"]
            change_str = "Reference"
        else:
            d_rec = (m["recall"] - clean_recall) * 100.0
            d_f1 = (m["f1"] - clean_f1) * 100.0
            change_str = f"{d_rec:+.2f} pp Recall / {d_f1:+.2f} pp F1"

        rows.append({
            "condition": name,
            "recall": round(m["recall"], 4),
            "precision": round(m["precision"], 4),
            "f1": round(m["f1"], 4),
            "accuracy": round(m["accuracy"], 4),
            "roc_auc": round(m["roc_auc"], 4),
            "alpha_mean": m["alpha_mean"],
            "change_vs_clean": change_str,
        })
        print(
            f"  {name:32s} | Acc={m['accuracy']:.4f} Prec={m['precision']:.4f} "
            f"Rec={m['recall']:.4f} F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} "
            f"alpha={m['alpha_mean']} | {change_str}"
        )

    csv_cols = ["condition", "recall", "f1", "accuracy", "roc_auc", "change_vs_clean"]
    pd.DataFrame(rows)[csv_cols].to_csv(RESULTS_DIR / "table9_robustness.csv", index=False)
    with open(RESULTS_DIR / "table9_robustness.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
