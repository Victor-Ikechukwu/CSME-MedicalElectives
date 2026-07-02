"""Pneumonia classifier: ImageNet-pretrained backbone + new head."""
from __future__ import annotations

from config import ClassifierCfg


def build_classifier(cfg: ClassifierCfg | None = None, pretrained: bool = True):
    """Return a torchvision backbone with a `num_classes` classification head."""
    import torch.nn as nn
    import torchvision

    cfg = cfg or ClassifierCfg()
    name = cfg.backbone.lower()

    if name == "densenet121":
        weights = torchvision.models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.densenet121(weights=weights)
        in_feat = model.classifier.in_features
        model.classifier = nn.Linear(in_feat, cfg.num_classes)
    elif name == "resnet50":
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = torchvision.models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, cfg.num_classes)
    elif name == "efficientnet_b0":
        weights = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = torchvision.models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, cfg.num_classes)
    else:
        raise ValueError(f"Unsupported backbone: {cfg.backbone}")
    return model


def target_layer_for_gradcam(model, cfg: ClassifierCfg | None = None):
    """Return the conv layer used as Grad-CAM target for the given backbone."""
    cfg = cfg or ClassifierCfg()
    name = cfg.backbone.lower()
    if name == "densenet121":
        return model.features.norm5
    if name == "resnet50":
        return model.layer4[-1]
    if name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"No Grad-CAM target defined for {cfg.backbone}")
