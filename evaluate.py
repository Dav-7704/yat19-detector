"""Measure detector quality against independent, visually annotated pages."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from detect import detect
from prepare_data import CLASSES


def overlap(first, second):
    ax, ay, bx, by = first
    cx, cy, dx, dy = second
    intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    union = (bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - intersection
    return intersection / union if union else 0


def match(predictions, reference, category, iou):
    truth = {page: [box[1:] for box in boxes if box[0] == category] for page, boxes in reference.items()}
    ranked = sorted(
        ((hit[-1], page, hit[1:5]) for page, hits in predictions.items() for hit in hits if hit[0] == category),
        key=lambda item: -item[0],
    )
    unmatched = {page: set(range(len(boxes))) for page, boxes in truth.items()}
    rows = []
    for score, page, box in ranked:
        value, index = max(
            ((overlap(box, truth[page][index]), index) for index in unmatched[page]), default=(0, -1)
        )
        correct = value >= iou
        if correct:
            unmatched[page].remove(index)
        rows.append((score, int(correct)))
    return rows, sum(map(len, truth.values()))


def average_precision(rows, truth_total):
    if not truth_total:
        return None
    curve = []
    true_positives = 0
    for rank, (_, correct) in enumerate(rows, 1):
        true_positives += correct
        curve.append((true_positives / truth_total, true_positives / rank))
    return sum(max((precision for recall, precision in curve if recall >= k / 100), default=0)
               for k in range(101)) / 101


def metrics(predictions, reference, threshold):
    result = []
    for category, label in CLASSES.items():
        rows, total = match(predictions, reference, category, 0.5)
        operated = [correct for score, correct in rows if score >= threshold]
        true_positives = sum(operated)
        values = [average_precision(match(predictions, reference, category, step / 100)[0], total)
                  for step in range(50, 100, 5)] if total else []
        result.append({
            "class": label, "ground_truth": total, "tp": true_positives,
            "fp": len(operated) - true_positives, "fn": total - true_positives,
            "precision": true_positives / len(operated) if operated else 0,
            "recall": true_positives / total if total else None,
            "ap50": average_precision(rows, total),
            "ap50_95": sum(values) / len(values) if values else None,
        })
    return result


def choose_threshold(predictions, reference):
    matches = [match(predictions, reference, category, 0.5) for category in CLASSES]
    candidates = [*[number / 1000 for number in range(1, 101)],
                  *[number / 100 for number in range(11, 61)]]

    def macro_f2(threshold):
        class_scores = []
        for rows, total in matches:
            if not total:
                continue
            accepted = [correct for score, correct in rows if score >= threshold]
            true_positives = sum(accepted)
            class_scores.append(5 * true_positives / (4 * total + len(accepted)))
        return sum(class_scores) / len(class_scores), threshold

    return max(candidates, key=macro_f2)


def examples(pages, output, predictions, reference, threshold):
    output.mkdir(parents=True, exist_ok=True)
    colors = {"truth": "#3abf75", "prediction": "#fb7d2a"}
    font = ImageFont.load_default(size=13)
    for page, truth in reference.items():
        hits = [hit for hit in predictions[page] if hit[-1] >= threshold]
        if not truth and not hits:
            continue
        with Image.open(pages / page) as source:
            picture = source.convert("RGB")
        picture.thumbnail((960, 960))
        draw = ImageDraw.Draw(picture)
        for label, boxes in (("truth", truth), ("prediction", hits)):
            for category, x1, y1, x2, y2, *_ in boxes:
                rect = (x1 * picture.width, y1 * picture.height, x2 * picture.width, y2 * picture.height)
                draw.rectangle(rect, outline=colors[label], width=2)
                draw.text((rect[0], max(0, rect[1] - 14)), CLASSES[category], fill=colors[label],
                          font=font, stroke_width=2, stroke_fill="black")
        picture.save(output / page, quality=87)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--pages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", default=640, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--threshold", default=0.25, type=float)
    parser.add_argument("--calibrate", action="store_true", help="Select confidence using validation pages only")
    parser.add_argument("--backend", choices=("ultralytics", "doclayout"), default="ultralytics")
    args = parser.parse_args()
    args.conf = 0.001
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    if args.backend == "doclayout":
        from doclayout_yolo import YOLOv10
        model = YOLOv10(str(args.weights))
    else:
        model = YOLO(str(args.weights))
    reference = json.loads(args.truth.read_text(encoding="utf-8"))
    results = detect(model, sorted(reference), args.pages, args)
    if args.calibrate:
        args.threshold = choose_threshold(results, reference)
    report = metrics(results, reference, args.threshold)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "predictions.json").write_text(json.dumps(results), encoding="utf-8")
    (args.output / "metrics.json").write_text(
        json.dumps({"pages": len(reference), "threshold": args.threshold, "classes": report}, indent=2),
        encoding="utf-8",
    )
    with (args.output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    examples(args.pages, args.output / "examples", results, reference, args.threshold)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
