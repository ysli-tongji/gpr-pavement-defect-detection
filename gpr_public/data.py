import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

CLASSES = ("loose", "uneven settlement", "water", "void", "crack")


def valid_id(sid):
    return bool(sid) and Path(sid).name == sid and sid not in {".", ".."} and chr(92) not in sid


def read_ids(path):
    ids = [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not ids or len(set(ids)) != len(ids) or any(not valid_id(sid) for sid in ids):
        raise ValueError(f"Expected unique, nonempty sample IDs in {path}")
    return ids


def waveform(path):
    path = Path(path)
    x = np.load(path, allow_pickle=False) if path.suffix == ".npy" else np.loadtxt(path, dtype=np.float32, ndmin=2)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite, nonempty 2-D waveform in {path}")
    return x


def annotations(path, shape):
    """Return native zero-based half-open xyxy boxes and class IDs."""
    height, width = shape
    path = Path(path)
    if path.suffix == ".xml":
        root = ET.parse(path).getroot()
        if (int(root.findtext("size/height")), int(root.findtext("size/width"))) != shape:
            raise ValueError(f"VOC dimensions differ from waveform in {path}")
        rows = []
        for obj in root.findall("object"):
            cls = CLASSES.index(obj.findtext("name"))
            x1, y1, x2, y2 = [float(obj.findtext(f"bndbox/{key}")) for key in ("xmin", "ymin", "xmax", "ymax")]
            rows.append([cls, x1 - 1, y1 - 1, x2, y2])
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 5)
        boxes = rows[:, 1:]
    else:
        lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
        if any(len(row) != 5 for row in lines):
            raise ValueError(f"Invalid YOLO row in {path}")
        rows = np.asarray(lines, dtype=np.float64).reshape(-1, 5)
        center = rows[:, 1:3] * [width, height]
        half = rows[:, 3:5] * [width, height] / 2
        boxes = np.column_stack((center - half, center + half))
    labels = rows[:, 0]
    bounds = np.array([width, height, width, height])
    if (not np.isfinite(rows).all() or (labels != np.floor(labels)).any()
            or ((labels < 0) | (labels >= len(CLASSES))).any()
            or ((boxes < -1e-4) | (boxes > bounds + 1e-4)).any()):
        raise ValueError(f"Invalid class or out-of-bounds box in {path}")
    boxes = np.clip(boxes, 0, bounds).astype(np.float32)
    if (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError(f"Invalid box dimensions in {path}")
    return boxes, labels.astype(np.int64)


def load_sample(root, sample_id, label_format="yolo"):
    """Load one waveform and its boxes from the published dataset layout."""
    if not valid_id(sample_id):
        raise ValueError("Invalid sample ID")
    if label_format not in {"yolo", "voc"}:
        raise ValueError("label_format must be 'yolo' or 'voc'")

    root = Path(root)
    suffix = ".txt" if label_format == "yolo" else ".xml"
    matrix = waveform(root / "waveforms" / f"{sample_id}.txt")
    boxes, labels = annotations(
        root / "labels" / label_format / f"{sample_id}{suffix}", matrix.shape
    )
    return {
        "sample_id": sample_id,
        "waveform": matrix,
        "boxes": boxes,
        "labels": labels,
        "shape": matrix.shape,
    }


def pad_batch(images, stride=32):
    """Pad C×H×W inputs on the bottom and right without resampling."""
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    images = [np.asarray(image) for image in images]
    if not images or any(image.ndim != 3 or not image.size for image in images):
        raise ValueError("Expected a nonempty batch of nonempty C×H×W arrays")

    channels = images[0].shape[0]
    if any(image.shape[0] != channels for image in images):
        raise ValueError("All images in a batch must have the same channel count")

    shapes = [image.shape[-2:] for image in images]
    height = max(h for h, _ in shapes)
    width = max(w for _, w in shapes)
    height = (height + stride - 1) // stride * stride
    width = (width + stride - 1) // stride * stride
    batch = np.zeros((len(images), channels, height, width), dtype=np.result_type(*images))
    for index, (image, (h, w)) in enumerate(zip(images, shapes)):
        batch[index, :, :h, :w] = image
    return batch, shapes


def native_boxes(boxes, shape):
    """Clip padded-frame xyxy boxes to the original matrix boundaries."""
    height, width = shape
    boxes = np.asarray(boxes)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("Expected an N×4 array of xyxy boxes")
    return np.clip(boxes, 0, [width, height, width, height])
