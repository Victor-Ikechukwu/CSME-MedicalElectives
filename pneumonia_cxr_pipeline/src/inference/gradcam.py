"""Grad-CAM explainability for the classifier."""
from __future__ import annotations

import numpy as np


def compute_gradcam(model, input_tensor, target_layer, target_category: int | None = None):
    """
    Return a [0,1] CAM (H, W) for `input_tensor` (1,3,H,W).
    Uses the `grad-cam` package if available, else a minimal fallback.
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        targets = None
        if target_category is not None:
            targets = [ClassifierOutputTarget(target_category)]
        with GradCAM(model=model, target_layers=[target_layer]) as cam:
            grayscale = cam(input_tensor=input_tensor, targets=targets)[0]
        return grayscale
    except Exception:
        return _manual_gradcam(model, input_tensor, target_layer, target_category)


def _manual_gradcam(model, input_tensor, target_layer, target_category):
    import torch

    activations, gradients = {}, {}

    def fwd_hook(_m, _i, o):
        activations["v"] = o.detach()

    def bwd_hook(_m, gi, go):
        gradients["v"] = go[0].detach()

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.eval()
        out = model(input_tensor)
        cat = int(out.argmax(1)) if target_category is None else target_category
        model.zero_grad()
        out[0, cat].backward()

        acts = activations["v"][0]           # (C,h,w)
        grads = gradients["v"][0]            # (C,h,w)
        weights = grads.mean(dim=(1, 2))     # (C,)
        cam = torch.relu((weights[:, None, None] * acts).sum(0))
        cam = cam.cpu().numpy()
    finally:
        h1.remove()
        h2.remove()

    if cam.max() > 0:
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    import cv2
    return cv2.resize(cam, (input_tensor.shape[-1], input_tensor.shape[-2]))
