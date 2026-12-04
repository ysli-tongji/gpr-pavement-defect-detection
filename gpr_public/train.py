import argparse
import json
import random
from pathlib import Path

from .data import load_sample, read_ids
from .metrics import evaluate
from .models import build_faster_rcnn, build_yolov8s
from .predict import detections, yolo_images
from .signal import build_input, fit_scales


def _batch(root, ids, representation, scales, device, rng=None):
    import torch

    images, targets, shapes = [], [], []
    for sample_id in ids:
        sample = load_sample(root, sample_id)
        image = build_input(sample["waveform"], representation, scales)
        boxes = sample["boxes"].copy()
        if rng is not None and rng.random() < .5:
            image = image[:, :, ::-1].copy()
            boxes[:, [0, 2]] = sample["shape"][1] - boxes[:, [2, 0]]
        images.append(torch.from_numpy(image).to(device))
        targets.append({
            "boxes": torch.from_numpy(boxes).to(device),
            "labels": torch.from_numpy(sample["labels"]).to(device),
        })
        shapes.append(sample["shape"])
    return images, targets, shapes


def _loss(model, kind, images, targets, device):
    import torch

    if kind == "faster_rcnn":
        foreground = [
            {"boxes": target["boxes"], "labels": target["labels"] + 1}
            for target in targets
        ]
        return sum(model(images, foreground).values())

    batch = yolo_images(images, device)
    height, width = batch.shape[-2:]
    boxes = torch.cat([target["boxes"] for target in targets])
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    sizes = boxes[:, 2:] - boxes[:, :2]
    xywh = torch.cat((centers, sizes), dim=1) / boxes.new_tensor([width, height, width, height])
    labels = torch.cat([target["labels"] for target in targets])
    indices = torch.repeat_interleave(
        torch.arange(len(images), device=device),
        torch.tensor([len(target["labels"]) for target in targets], device=device),
    )
    loss, _ = model({"img": batch, "batch_idx": indices, "cls": labels[:, None].float(), "bboxes": xywh})
    return loss / len(images)


def _validation_map(model, kind, args, ids, scales):
    import torch

    truth, predictions = {}, {}
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(ids), args.micro_batch):
            chunk = ids[start:start + args.micro_batch]
            images, targets, shapes = _batch(args.data, chunk, args.representation, scales, args.device)
            for sid, target in zip(chunk, targets):
                truth[sid] = (target["boxes"].cpu().numpy(), target["labels"].cpu().numpy())
            predictions.update(zip(chunk, detections(model, kind, images, shapes, args.device)))
    return evaluate(truth, predictions, threshold=1.1)["mAP50_95"]


def train(args):
    import torch

    config = json.loads(args.config.read_text())
    if config["resize"] or config["padding"] != "dynamic" or config["initialization"] != "coco_pretrained":
        raise ValueError("Expected COCO initialization and padding without resizing")
    if config["checkpoint_metric"] != "mAP50_95" or set(config["augmentation"]) != {"horizontal_flip"}:
        raise ValueError("Expected mAP50_95 selection and horizontal flip configuration")
    channels = config["representations"][args.representation]
    batch_size = config["effective_batch_size"]
    if args.micro_batch < 1 or batch_size < 1 or config["epochs"] < 1:
        raise ValueError("Batch sizes and epoch count must be positive")
    train_ids, val_ids = read_ids(args.train_ids), read_ids(args.val_ids)
    if set(train_ids) & set(val_ids):
        raise ValueError("Training and validation sample IDs overlap")

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    scales = None
    if args.representation != "gray":
        scales = fit_scales(load_sample(args.data, sid)["waveform"] for sid in train_ids)
    builder = build_yolov8s if args.model == "yolov8s" else build_faster_rcnn
    model = builder(channels, args.pretrained).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.output.mkdir(parents=True, exist_ok=False)
    best = -float("inf")
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        rng.shuffle(train_ids)
        for start in range(0, len(train_ids), batch_size):
            step_ids = train_ids[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(step_ids), args.micro_batch):
                chunk = step_ids[offset:offset + args.micro_batch]
                flip_rng = rng if config["augmentation"]["horizontal_flip"] else None
                images, targets, _ = _batch(args.data, chunk, args.representation, scales, args.device, flip_rng)
                loss = _loss(model, args.model, images, targets, args.device)
                (loss * (len(chunk) / len(step_ids))).backward()
            optimizer.step()
        score = _validation_map(model, args.model, args, val_ids, scales)
        if score > best:
            best = score
            torch.save({
                "model_state": model.state_dict(), "model": args.model,
                "representation": args.representation, "channels": channels,
                "scales": scales, "seed": args.seed, "epoch": epoch,
                "validation_mAP50_95": score,
            }, args.output / "best.pt")
        print(f"Epoch {epoch}/{config['epochs']} validation mAP50-95: {score:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Train and select a GPR detector")
    for name in ("data", "train-ids", "val-ids", "config", "pretrained", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model", choices=("yolov8s", "faster_rcnn"), required=True)
    parser.add_argument("--representation", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--weight-decay", type=float, required=True)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
