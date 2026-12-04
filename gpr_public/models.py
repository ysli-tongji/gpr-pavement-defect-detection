from types import SimpleNamespace

from .data import CLASSES


def _transfer_yolo_weights(target, source, channels):
    first = "model.0.conv.weight"
    rgb = source.get(first)
    conv = target[first]
    if (rgb is None or rgb.ndim != 4 or rgb.shape[1] != 3
            or conv.shape[1] != channels
            or rgb.shape[0] != conv.shape[0] or rgb.shape[2:] != conv.shape[2:]):
        raise ValueError("Expected compatible RGB YOLOv8s pretrained weights")

    state = {
        name: source[name]
        if name in source and source[name].shape == tensor.shape
        else tensor
        for name, tensor in target.items()
    }
    if channels == 4:
        mapped = conv.new_zeros(conv.shape)
        mapped[:, 0] = rgb.sum(dim=1)
        state[first] = mapped
    return state


def build_yolov8s(channels, pretrained_path=None):
    """Build a five-class detector from a trusted RGB COCO checkpoint."""
    if channels not in (3, 4):
        raise ValueError("YOLOv8s inputs must have three or four channels")

    from pathlib import Path

    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.nn.tasks import DetectionModel

    model = DetectionModel("yolov8s.yaml", ch=channels, nc=len(CLASSES), verbose=False)
    model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
    if pretrained_path is not None:
        weights = Path(pretrained_path)
        if not weights.is_file():
            raise FileNotFoundError("Provide a local YOLOv8s pretrained checkpoint")
        source = YOLO(str(weights), task="detect").model.float().state_dict()
        model.load_state_dict(_transfer_yolo_weights(model.state_dict(), source, channels))
    return model


def build_faster_rcnn(channels, pretrained_path=None, *, initialize=True):
    """Build a ResNet-50-FPN detector with five foreground classes."""
    if channels not in (3, 4):
        raise ValueError("Faster R-CNN inputs must have three or four channels")

    from pathlib import Path

    import torch
    from torch import nn
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_Weights,
        fasterrcnn_resnet50_fpn,
    )
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    class PaddingOnlyTransform(GeneralizedRCNNTransform):
        def resize(self, image, target=None):
            return image, target

    weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    model = fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None,
        num_classes=len(weights.meta["categories"]) if initialize else len(CLASSES) + 1,
        box_score_thresh=.001,
    )
    if initialize:
        if pretrained_path is None:
            state = weights.get_state_dict(progress=True, check_hash=True)
        else:
            state = torch.load(Path(pretrained_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(features, len(CLASSES) + 1)

    if channels == 4:
        rgb = model.backbone.body.conv1
        conv = nn.Conv2d(
            channels, rgb.out_channels, rgb.kernel_size, stride=rgb.stride,
            padding=rgb.padding, dilation=rgb.dilation, bias=rgb.bias is not None,
            device=rgb.weight.device, dtype=rgb.weight.dtype,
        )
        with torch.no_grad():
            conv.weight.zero_()
            conv.weight[:, 0].copy_(rgb.weight.sum(dim=1))
            if rgb.bias is not None:
                conv.bias.copy_(rgb.bias)
        model.backbone.body.conv1 = conv

    model.transform = PaddingOnlyTransform(
        min_size=1, max_size=1, image_mean=[0.0] * channels,
        image_std=[1.0] * channels, size_divisible=32,
    )
    return model
