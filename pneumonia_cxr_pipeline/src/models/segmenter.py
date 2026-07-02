"""Lung segmenter: U-Net with a pretrained encoder (segmentation_models_pytorch)."""
from __future__ import annotations

from config import SegmenterCfg


def build_segmenter(cfg: SegmenterCfg | None = None):
    import segmentation_models_pytorch as smp

    cfg = cfg or SegmenterCfg()
    arch = getattr(smp, cfg.arch)  # e.g. smp.Unet
    model = arch(
        encoder_name=cfg.encoder,
        encoder_weights=cfg.encoder_weights,
        in_channels=3,
        classes=cfg.num_classes,
        activation=None,  # raw logits; apply sigmoid at inference
    )
    return model


def dice_loss(logits, target, eps: float = 1e-6):
    import torch
    prob = torch.sigmoid(logits)
    num = 2 * (prob * target).sum(dim=(2, 3)) + eps
    den = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + eps
    return 1 - (num / den).mean()


def bce_dice_loss(logits, target):
    import torch.nn.functional as F
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)
