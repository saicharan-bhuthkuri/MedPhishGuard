"""
Centralized configuration for MedPhishGuard experiments.
"""

from pathlib import Path
from typing import List

SEEDS: List[int] = [42, 101, 202]
DEFAULT_SEED: int = 42

MODEL_NAME: str = "checkpoints/tinybert_local"
MAX_LEN: int = 64
BATCH_SIZE: int = 64
EPOCHS: int = 5

# Fine-tuning hyperparameters (selected on validation split only)
BACKBONE_LR: float = 1.5e-4
HEAD_LR: float = 6e-4
WEIGHT_DECAY: float = 1e-2
WARMUP_RATIO: float = 0.10
LABEL_SMOOTHING: float = 0.03
META_NOISE_STD: float = 0.04

# Backbone unfreezing cutoffs
VIS_UNFREEZE_FROM: int = 14
BERT_UNFREEZE_FROM: int = 1

# Cached frozen-stem augmentation settings
N_AUG_VIEWS: int = 3
CLEAN_VIEW_PROB: float = 0.25

# MedPhishGuard anti-collapse fusion regularization
AUX_LOSS_WEIGHT: float = 0.50
ATTN_ENTROPY_WEIGHT: float = 0.02

DATA_DIR: Path = Path("data")
IMG_DIR: Path = DATA_DIR / "screenshots"
RESULTS_DIR: Path = Path("results")
CKPT_DIR: Path = Path("checkpoints")

META_COLS: List[str] = [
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

URL_FEAT_NAMES: List[str] = [
    "url_len", "host_len", "digit_count", "digit_ratio", "letter_ratio",
    "hyphen_count", "dot_count", "slash_count", "query_param_count",
    "has_https", "has_ip", "suspicious_tld", "is_shortener", "url_entropy",
]
