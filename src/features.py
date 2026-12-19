"""
Feature engineering, metadata preprocessing, and cached PyTorch multimodal Dataset
for MedPhishGuard and baseline models.
"""

import math
import random
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset
from torchvision import transforms

from config import MAX_LEN, META_COLS


SUSPICIOUS_TLDS = (".tk", ".xyz", ".top", ".info", ".click", ".online", ".site", ".support", ".icu")
SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "rb.gy", "is.gd")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

IMAGE_NORM_TENSOR = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

IMAGE_TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.12),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.3, 1.5))], p=0.45),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def augment_screenshot(img: Image.Image) -> Image.Image:
    """Apply realistic webpage-capture degradations on-the-fly during training.

    Prevents the visual backbone from overfitting to synthetic screenshot sharpness,
    rendering contrast, or lossless PNG encoding.
    """
    if random.random() < 0.75:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
    if random.random() < 0.75:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.72, 1.25))
    if random.random() < 0.40:
        img = ImageEnhance.Color(img).enhance(random.uniform(0.82, 1.18))
    if random.random() < 0.50:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.5)))
    if random.random() < 0.50:
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(25, 85))
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
    return img


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    counts: Dict[str, int] = {}
    for c in s:
        counts[c] = counts.get(c, 0) + 1
    return -sum((cnt / n) * math.log2(cnt / n) for cnt in counts.values())


def extract_url_engineered_features(df: pd.DataFrame) -> np.ndarray:
    """Extract classical lexical & structural URL features without slow iterrows()."""
    urls = df["url"].astype(str).tolist()
    ips = df["has_ip_in_url"].astype(float).tolist() if "has_ip_in_url" in df.columns else [0.0] * len(urls)

    feats: List[List[float]] = []
    for u, has_ip in zip(urls, ips):
        u_low = u.lower()
        host = u_low.split("://")[-1].split("/")[0].split(":")[0]
        n = max(1, len(u))
        digits = sum(c.isdigit() for c in u)
        letters = sum(c.isalpha() for c in u)
        feats.append([
            float(len(u)),
            float(len(host)),
            float(digits),
            digits / n,
            letters / n,
            float(u.count("-")),
            float(host.count(".")),
            float(u.count("/")),
            float(u.count("=") + u.count("&")),
            1.0 if u_low.startswith("https://") else 0.0,
            has_ip,
            1.0 if host.endswith(SUSPICIOUS_TLDS) else 0.0,
            1.0 if any(s in host for s in SHORTENERS) else 0.0,
            _entropy(u),
        ])
    return np.asarray(feats, dtype=np.float32)


class MetadataPreprocessor:
    """Fits median imputation, log1p tail compression, and StandardScaler on train only."""

    NEG_MISSING_COLS = ("domain_age_days", "cert_age_days", "dns_ttl", "reputation_score")
    LOG1P_COLS = ("domain_age_days", "cert_age_days", "dns_ttl")

    def __init__(self, cols: List[str] = META_COLS):
        self.cols = cols
        self.medians: Dict[str, float] = {}
        self.scaler = StandardScaler()

    def _apply_log1p(self, arr: pd.DataFrame) -> pd.DataFrame:
        for c in self.LOG1P_COLS:
            if c in arr.columns:
                arr[c] = np.log1p(np.clip(arr[c].values, 0.0, None))
        return arr

    def fit(self, df: pd.DataFrame) -> "MetadataPreprocessor":
        arr = df[self.cols].copy().astype(np.float32)
        for c in self.NEG_MISSING_COLS:
            valid = arr.loc[arr[c] >= 0, c]
            self.medians[c] = float(valid.median()) if len(valid) > 0 else 0.0
            arr.loc[arr[c] < 0, c] = self.medians[c]
        arr = self._apply_log1p(arr)
        self.scaler.fit(arr.values)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        arr = df[self.cols].copy().astype(np.float32)
        for c, med in self.medians.items():
            arr.loc[arr[c] < 0, c] = med
        arr = self._apply_log1p(arr)
        return self.scaler.transform(arr.values).astype(np.float32)


class MedPhishDataset(Dataset):
    """In-memory cached multimodal dataset with on-the-fly visual augmentation."""

    def __init__(
        self,
        df: pd.DataFrame,
        meta_features: np.ndarray,
        tokenizer,
        data_root: Path,
        max_len: int = MAX_LEN,
        augment: bool = False,
        aug_prob: float = 0.75,
        meta_noise_std: float = 0.0,
    ):
        self.df = df.reset_index(drop=True)
        self.meta = torch.tensor(meta_features, dtype=torch.float32)
        self.augment = augment
        self.aug_prob = aug_prob
        self.meta_noise_std = meta_noise_std
        self.data_root = Path(data_root)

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

        self.pil_images: Optional[List[Image.Image]] = None
        self.images: List[torch.Tensor] = []
        pil_list = [
            Image.open(self.data_root / p).convert("RGB").resize((224, 224))
            for p in self.df["screenshot_path"].tolist()
        ]
        self.images = [IMAGE_NORM_TENSOR(img) for img in pil_list]
        if self.augment:
            self.pil_images = pil_list

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.augment and self.pil_images is not None and random.random() < self.aug_prob:
            img_tensor = IMAGE_NORM_TENSOR(augment_screenshot(self.pil_images[idx]))
            if random.random() < 0.20:
                img_tensor = img_tensor + torch.randn_like(img_tensor) * random.uniform(0.005, 0.025)
        else:
            img_tensor = self.images[idx]

        meta_tensor = self.meta[idx]
        if self.augment and self.meta_noise_std > 0.0:
            meta_tensor = meta_tensor + torch.randn_like(meta_tensor) * self.meta_noise_std

        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "image": img_tensor,
            "meta": meta_tensor,
            "label": self.labels[idx],
        }
