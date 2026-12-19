"""
PyTorch model architectures for MedPhishGuard and deep-learning baselines.

Implements:
  - TinyBERTClassifier (URL/text-only baseline)
  - MobileNetV2Classifier (Screenshot-only baseline)
  - StaticFusionModel (Concatenated modality features, non-adaptive fusion)
  - MedPhishGuard (Proposed adaptive attention-based multimodal framework, Eq. 1-4)
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models
from transformers import AutoModel

from config import META_COLS, MODEL_NAME


class TextEncoder(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, proj_dim: int = 128):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden = self.backbone.config.hidden_size
        self.proj = nn.Sequential(
            nn.Linear(hidden, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling over non-padding tokens
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return self.proj(pooled)


class VisualEncoder(nn.Module):
    def __init__(self, proj_dim: int = 128, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        mobilenet = models.mobilenet_v2(weights=weights)
        self.features = mobilenet.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(1280, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.features(x)
        pooled = self.pool(feat_map).flatten(1)
        return self.proj(pooled)


class MetadataEncoder(nn.Module):
    def __init__(self, in_dim: int = 14, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.ReLU(),
        )

    def forward(self, m: torch.Tensor) -> torch.Tensor:
        return self.net(m)


class TinyBERTClassifier(nn.Module):
    def __init__(self, model_name: str = MODEL_NAME, proj_dim: int = 128):
        super().__init__()
        self.encoder = TextEncoder(model_name=model_name, proj_dim=proj_dim)
        self.head = nn.Linear(proj_dim, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        f_u = self.encoder(input_ids, attention_mask)
        return self.head(f_u).squeeze(-1)


class MobileNetV2Classifier(nn.Module):
    def __init__(self, proj_dim: int = 128, pretrained: bool = True):
        super().__init__()
        self.encoder = VisualEncoder(proj_dim=proj_dim, pretrained=pretrained)
        self.head = nn.Linear(proj_dim, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        f_v = self.encoder(image)
        return self.head(f_v).squeeze(-1)


class StaticFusionModel(nn.Module):
    """Non-adaptive early fusion baseline: concatenates projected modality representations."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        meta_dim: int = len(META_COLS),
        proj_dim: int = 128,
        pretrained_vision: bool = True,
    ):
        super().__init__()
        self.text_enc = TextEncoder(model_name=model_name, proj_dim=proj_dim)
        self.vis_enc = VisualEncoder(proj_dim=proj_dim, pretrained=pretrained_vision)
        self.meta_enc = MetadataEncoder(in_dim=meta_dim, proj_dim=proj_dim)
        self.classifier = nn.Sequential(
            nn.Linear(proj_dim * 3, proj_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(proj_dim, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        f_u = self.text_enc(input_ids, attention_mask)
        f_v = self.vis_enc(image)
        f_m = self.meta_enc(meta)
        concat = torch.cat([f_u, f_v, f_m], dim=-1)
        return self.classifier(concat).squeeze(-1)


class MedPhishGuard(nn.Module):
    """
    Proposed MedPhishGuard framework (Section III):
      - URL/text encoder (TinyBERT) -> F_U
      - Visual webpage encoder (MobileNetV2) -> F_V
      - Domain-security metadata encoder (MLP) -> F_M
      - Adaptive attention-based fusion (Eq. 1-4) with missing-modality masking
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        meta_dim: int = len(META_COLS),
        proj_dim: int = 128,
        attn_dim: int = 64,
        pretrained_vision: bool = True,
    ):
        super().__init__()
        self.text_enc = TextEncoder(model_name=model_name, proj_dim=proj_dim)
        self.vis_enc = VisualEncoder(proj_dim=proj_dim, pretrained=pretrained_vision)
        self.meta_enc = MetadataEncoder(in_dim=meta_dim, proj_dim=proj_dim)

        # Modality-specific attention scoring layers (Eq. 1)
        self.attn_u = nn.Sequential(nn.Linear(proj_dim, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))
        self.attn_v = nn.Sequential(nn.Linear(proj_dim, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))
        self.attn_m = nn.Sequential(nn.Linear(proj_dim, attn_dim), nn.Tanh(), nn.Linear(attn_dim, 1))

        # Final classifier head (Eq. 4)
        self.classifier = nn.Linear(proj_dim, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image: torch.Tensor,
        meta: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            modality_mask: optional binary tensor of shape (B, 3) where 1 = available, 0 = missing
                           for [URL/text, Screenshot, Metadata].
        Returns:
            logits: shape (B,)
            alphas: attention weights of shape (B, 3)
        """
        f_u = self.text_enc(input_ids, attention_mask)
        f_v = self.vis_enc(image)
        f_m = self.meta_enc(meta)

        e_u = self.attn_u(f_u)
        e_v = self.attn_v(f_v)
        e_m = self.attn_m(f_m)
        scores = torch.cat([e_u, e_v, e_m], dim=-1)  # (B, 3)

        if modality_mask is not None:
            scores = scores.masked_fill(modality_mask == 0, -1e9)

        alphas = torch.softmax(scores, dim=-1)  # (B, 3)
        stacked = torch.stack([f_u, f_v, f_m], dim=1)  # (B, 3, proj_dim)
        f_fusion = (alphas.unsqueeze(-1) * stacked).sum(dim=1)  # (B, proj_dim)

        logits = self.classifier(f_fusion).squeeze(-1)
        return logits, alphas

    def forward_with_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image: torch.Tensor,
        meta: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Forward pass exposing per-modality embeddings for training-only auxiliary losses."""
        f_u = self.text_enc(input_ids, attention_mask)
        f_v = self.vis_enc(image)
        f_m = self.meta_enc(meta)

        e_u = self.attn_u(f_u)
        e_v = self.attn_v(f_v)
        e_m = self.attn_m(f_m)
        scores = torch.cat([e_u, e_v, e_m], dim=-1)

        if modality_mask is not None:
            scores = scores.masked_fill(modality_mask == 0, -1e9)

        alphas = torch.softmax(scores, dim=-1)
        stacked = torch.stack([f_u, f_v, f_m], dim=1)
        f_fusion = (alphas.unsqueeze(-1) * stacked).sum(dim=1)

        logits = self.classifier(f_fusion).squeeze(-1)
        return logits, alphas, (f_u, f_v, f_m)
