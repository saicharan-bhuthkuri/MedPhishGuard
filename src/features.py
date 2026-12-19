"""
Feature engineering, metadata preprocessing, and PyTorch multimodal Dataset
for MedPhishGuard and baseline models.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
from torchvision import transforms


META_COLS = [
    "domain_age_days",
    "has_https",
    "cert_age_days",
    "cert_is_dv_free",
    "redirect_count",
    "dns_ttl",
    "has_spf_dmarc",
    "reputation_score",
    "domain_brand_similarity",
    "url_length",
    "subdomain_depth",
    "special_char_count",
    "has_ip_in_url",
    "metadata_missing_flag",
]

SUSPICIOUS_TLDS = (".tk", ".xyz", ".top", ".info", ".click", ".online", ".site", ".support", ".icu")
SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "rb.gy", "is.gd")
URGENT_WORDS = ("urgent", "suspend", "immediately", "expire", "hold", "critical", "final notice", "verify", "abnormal")


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)


def extract_url_engineered_features(df: pd.DataFrame) -> np.ndarray:
    """Extract classical lexical & structural URL features for Random Forest baseline."""
    feats = []
    for _, row in df.iterrows():
        u = str(row["url"])
        u_low = u.lower()
        host = u_low.split("://")[-1].split("/")[0].split(":")[0]
        digits = sum(c.isdigit() for c in u)
        letters = sum(c.isalpha() for c in u)
        hyphens = u.count("-")
        dots = host.count(".")
        slashes = u.count("/")
        query_params = u.count("=") + u.count("&")
        has_https = 1.0 if u_low.startswith("https://") else 0.0
        has_ip = float(row.get("has_ip_in_url", 0))
        susp_tld = 1.0 if any(host.endswith(t) for t in SUSPICIOUS_TLDS) else 0.0
        is_short = 1.0 if any(s in host for s in SHORTENERS) else 0.0
        ent = _entropy(u)
        feats.append([
            len(u),
            len(host),
            digits,
            digits / max(1, len(u)),
            letters / max(1, len(u)),
            hyphens,
            dots,
            slashes,
            query_params,
            has_https,
            has_ip,
            susp_tld,
            is_short,
            ent,
        ])
    return np.asarray(feats, dtype=np.float32)


URL_FEAT_NAMES = [
    "url_len", "host_len", "digit_count", "digit_ratio", "letter_ratio",
    "hyphen_count", "dot_count", "slash_count", "query_param_count",
    "has_https", "has_ip", "suspicious_tld", "is_shortener", "url_entropy",
]


class MetadataPreprocessor:
    """Fits median imputation and StandardScaler on train split only (leak-free)."""

    def __init__(self, cols: List[str] = META_COLS):
        self.cols = cols
        self.medians: Dict[str, float] = {}
        self.scaler = StandardScaler()

    def fit(self, df: pd.DataFrame) -> "MetadataPreprocessor":
        arr = df[self.cols].copy().astype(np.float32)
        for c in ["domain_age_days", "cert_age_days", "dns_ttl", "reputation_score"]:
            valid = arr.loc[arr[c] >= 0, c]
            self.medians[c] = float(valid.median()) if len(valid) > 0 else 0.0
            arr.loc[arr[c] < 0, c] = self.medians[c]
        self.scaler.fit(arr.values)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        arr = df[self.cols].copy().astype(np.float32)
        for c, med in self.medians.items():
            arr.loc[arr[c] < 0, c] = med
        return self.scaler.transform(arr.values).astype(np.float32)


IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class MedPhishDataset(Dataset):
    """Multimodal dataset returning tokenized URL+text, image tensor, metadata vector, and label."""

    def __init__(
        self,
        df: pd.DataFrame,
        meta_features: np.ndarray,
        tokenizer,
        data_root: Path,
        max_len: int = 64,
        image_transform=IMAGE_TRANSFORM,
    ):
        self.df = df.reset_index(drop=True)
        self.meta = meta_features.astype(np.float32)
        self.data_root = Path(data_root)
        self.image_transform = image_transform

        # Combine URL and notification text as specified in Section III-B
        combined_texts = [
            f"URL: {u} [SEP] Text: {t}"
            for u, t in zip(self.df["url"].tolist(), self.df["notification_text"].tolist())
        ]
        enc = tokenizer(
            combined_texts,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = torch.tensor(self.df["label"].values, dtype=torch.float32)
        self.images = [
            self.image_transform(Image.open(self.data_root / p).convert("RGB"))
            for p in self.df["screenshot_path"].tolist()
        ]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "image": self.images[idx],
            "meta": torch.tensor(self.meta[idx], dtype=torch.float32),
            "label": self.labels[idx],
        }
