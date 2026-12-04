import argparse
import csv
from pathlib import Path

from .data import CLASSES, native_boxes, pad_batch, read_ids, waveform
from .metrics import PRED_FIELDS
from .models import build_faster_rcnn, build_yolov8s
from .signal import build_input


def yolo_images(images, device):
    import torch

    batch, _ = pad_batch([image.cpu().numpy() for image in images])
    return torch.from_numpy(batch).to(device)


def detections(model, kind, images, shapes, device):
    import torch

    if kind == "faster_rcnn":
        rows = [
            torch.cat((item["boxes"], item["scores"][:, None], (item["labels"] - 1)[:, None]), dim=1)
            for item in model(images)
        ]
    else:
        from ultralytics.utils.ops import non_max_suppression

        rows = non_max_suppression(
            model(yolo_images(images, device)), conf_thres=.001, iou_thres=.7,
            nc=len(CLASSES), multi_label=True,
        )
    predictions = []
    for row, shape in zip(rows, shapes):
        values = row.detach().cpu().numpy()
        values[:, :4] = native_boxes(values[:, :4], shape)
        valid = (values[:, 2:4] > values[:, :2]).all(axis=1)
        predictions.append(values[valid])
    return predictions


def predict(args):
    import torch

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    ids = read_ids(args.ids)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    kind, channels = saved["model"], saved["channels"]
    if kind == "yolov8s":
        model = build_yolov8s(channels)
    elif kind == "faster_rcnn":
        model = build_faster_rcnn(channels, initialize=False)
    else:
        raise ValueError("Unknown checkpoint model")
    model.load_state_dict(saved["model_state"])
    model.to(args.device).eval()

    with args.output.open("x", encoding="utf-8", newline="") as stream, torch.inference_mode():
        writer = csv.writer(stream)
        writer.writerow(PRED_FIELDS)
        for start in range(0, len(ids), args.batch_size):
            chunk = ids[start:start + args.batch_size]
            matrices = [waveform(args.data / "waveforms" / f"{sid}.txt") for sid in chunk]
            images = [
                torch.from_numpy(build_input(matrix, saved["representation"], saved["scales"]))
                .to(args.device)
                for matrix in matrices
            ]
            rows = detections(model, kind, images, [matrix.shape for matrix in matrices], args.device)
            for sid, result in zip(chunk, rows):
                writer.writerows([sid, *map(float, row)] for row in result)


def main():
    parser = argparse.ArgumentParser(description="Export matrix-native detection predictions")
    for name in ("data", "ids", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    predict(parser.parse_args())


if __name__ == "__main__":
    main()
