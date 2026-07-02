"""Lung-opacity detector: Faster R-CNN (ResNet50-FPN)."""
from __future__ import annotations

from config import DetectorCfg


def build_detector(cfg: DetectorCfg | None = None, pretrained: bool = True):
    """Faster R-CNN with a box head sized for `num_classes` (incl. background)."""
    import torchvision
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    cfg = cfg or DetectorCfg()
    weights = (torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
               if pretrained else None)
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=weights,
        box_score_thresh=cfg.score_threshold,
        box_nms_thresh=cfg.nms_iou,
    )
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, cfg.num_classes)
    return model
