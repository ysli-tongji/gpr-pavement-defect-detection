"""Detection metrics in native waveform coordinates."""
import csv
from collections import defaultdict

import numpy as np

from .data import CLASSES

PRED_FIELDS = ("sample_id", "x1", "y1", "x2", "y2", "confidence", "class_id")


def read_predictions(path):
    result = defaultdict(list)
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not set(PRED_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("Prediction CSV columns must include " + ", ".join(PRED_FIELDS))
        for row in reader:
            result[row["sample_id"]].append([float(row[k]) for k in PRED_FIELDS[1:]])
    return result


def match(boxes, labels, predictions, threshold=None):
    """Greedy score-ordered matching, with IoU tie-break among eligible GT."""
    p = np.asarray(predictions, dtype=np.float64).reshape(-1, 6)
    if (not np.isfinite(p).all() or ((p[:, 4] < 0) | (p[:, 4] > 1)).any()
            or (~np.isin(p[:, 5], np.arange(len(CLASSES)))).any()
            or (p[:, 2:4] < p[:, :2]).any()):
        raise ValueError("Invalid prediction coordinates, confidence, or class")
    p = p[np.argsort(-p[:, 4], kind="stable")]
    result = np.zeros(len(p), dtype=bool)
    used = np.zeros(len(boxes), dtype=bool)
    gt_area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    for i, row in enumerate(p):
        inter = np.maximum(0, np.minimum(boxes[:, 2:], row[2:4]) - np.maximum(boxes[:, :2], row[:2])).prod(axis=1)
        iou = inter / np.maximum(gt_area + np.prod(row[2:4] - row[:2]) - inter, 1e-12)
        if threshold is None:
            center = (row[:2] + row[2:4]) / 2
            eligible = ((boxes[:, :2] - [1, 4] <= center) & (center <= boxes[:, 2:] + [1, 4])).all(axis=1)
        else:
            eligible = iou >= threshold
        options = np.flatnonzero(eligible & ~used & (labels == row[5]))
        if options.size:
            used[options[np.argmax(iou[options])]] = result[i] = True
    return p, result


def ranked(ground_truth, predictions, overlap):
    unknown = set(predictions) - set(ground_truth)
    if unknown:
        raise ValueError(f"Unknown prediction IDs: {sorted(unknown)[:5]}")
    rows = []
    for sid, (boxes, labels) in ground_truth.items():
        p, hits = match(boxes, labels, predictions.get(sid, []), overlap)
        rows.extend(zip(p[:, 4], p[:, 5], hits))
    rows = np.asarray(rows, dtype=float).reshape(-1, 3)
    return rows[np.argsort(-rows[:, 0], kind="stable")]


def average_precision(ranked_rows, counts, floor, all_points=False):
    values = []
    grid = np.linspace(0, 1, 101)
    for cls, count in enumerate(counts):
        selected = ranked_rows[(ranked_rows[:, 1] == cls) & (ranked_rows[:, 0] > floor)]
        if not count:
            values.append(None)
            continue
        tp = np.cumsum(selected[:, 2])
        recall = tp / count
        precision = tp / np.arange(1, len(tp) + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        if all_points:
            # Integrate the precision envelope only over achieved recall.
            ap = np.dot(np.diff(np.r_[0, recall]), envelope)
        else:
            ap = np.r_[envelope, 0][np.searchsorted(recall, grid, side="left")].mean()
        values.append(float(ap))
    return values


def select_threshold(ground_truth, predictions):
    """Maximize validation tolerance F1 pooled across classes and slices."""
    total_gt = sum(len(labels) for _, labels in ground_truth.values())
    if not total_gt:
        raise ValueError("Validation requires at least one annotated object")

    rows = ranked(ground_truth, predictions, None)
    if not len(rows):
        return float(np.nextafter(1.0, np.inf))

    # Equal confidence scores must enter the operating point together.
    ends = np.flatnonzero(np.r_[rows[:-1, 0] != rows[1:, 0], True])
    true_positives = np.cumsum(rows[:, 2])[ends]
    f1 = 2 * true_positives / (ends + 1 + total_gt)
    if not np.any(true_positives):
        return float(np.nextafter(1.0, np.inf))

    # Candidates descend by confidence, so ties favor the higher threshold.
    return float(rows[ends[np.argmax(f1)], 0])


def evaluate(ground_truth, predictions, threshold, floor=.001):
    if not ground_truth:
        raise ValueError("Evaluation ground truth is empty")
    counts = np.bincount(np.concatenate([v[1] for v in ground_truth.values()]), minlength=len(CLASSES))
    if not counts.sum():
        raise ValueError("Evaluation requires at least one annotated object")
    ap = [average_precision(ranked(ground_truth, predictions, i / 100), counts, floor)
          for i in range(50, 96, 5)]
    tol_rows = ranked(ground_truth, predictions, None)
    tap = average_precision(tol_rows, counts, floor, all_points=True)
    selected = tol_rows[tol_rows[:, 0] >= threshold]
    return {"mAP50": float(np.mean([x for x in ap[0] if x is not None])),
            "mAP50_95": float(np.mean([x for row in ap for x in row if x is not None])),
            "T_AP": float(np.mean([x for x in tap if x is not None])),
            "T_Recall": float(selected[:, 2].sum() / counts.sum()),
            "T_AP_per_class": dict(zip(CLASSES, tap)),
            "gt_boxes_per_class": dict(zip(CLASSES, counts.tolist())),
            "threshold": threshold, "confidence_floor": floor}


def evaluate_test(validation_truth, validation_predictions, test_truth,
                  test_predictions, floor=.001):
    """Select the operating point on validation and apply it to test."""
    threshold = select_threshold(validation_truth, validation_predictions)
    return evaluate(test_truth, test_predictions, threshold, floor)


def main():
    import argparse
    import json
    from pathlib import Path

    from .data import load_sample, read_ids

    parser = argparse.ArgumentParser(description="Evaluate test predictions at a validation-selected operating point")
    for name in ("data", "val-ids", "test-ids", "val-predictions", "test-predictions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()

    def ground_truth(ids):
        truth = {}
        for sample_id in ids:
            sample = load_sample(args.data, sample_id)
            truth[sample_id] = (sample["boxes"], sample["labels"])
        return truth

    try:
        val_ids, test_ids = read_ids(args.val_ids), read_ids(args.test_ids)
        if set(val_ids) & set(test_ids):
            raise ValueError("Validation and test sample IDs overlap")
        result = evaluate_test(
            ground_truth(val_ids), read_predictions(args.val_predictions),
            ground_truth(test_ids), read_predictions(args.test_predictions),
        )
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
