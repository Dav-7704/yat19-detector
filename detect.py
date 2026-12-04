"""Generate proposal labels or run the trained detector on every page."""
import argparse
import csv
import json
from itertools import batched
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from prepare_data import CLASSES, read_csv, sample_names


def identify_classes(model):
    synonyms = {"stamp": 0, "seal": 0, "cachet": 0, "signature": 1}
    classes = {int(idx): synonyms[label.strip().lower()] for idx, label in model.names.items()
               if label.strip().lower() in synonyms}
    if set(classes.values()) != set(CLASSES):
        raise ValueError(f"Expected both target classes, got {model.names}")
    return classes


def detect(model, names, pages, args):
    classes = identify_classes(model)
    results = {}
    for batch in batched(names, args.batch):
        sources = [str(pages / name) for name in batch]
        predictions = model.predict(sources, device=args.device, imgsz=args.imgsz,
                                    conf=args.conf, iou=0.5, classes=list(classes), verbose=False)
        if len(predictions) != len(batch):
            raise RuntimeError("The detector returned a different number of pages than requested")
        for name, result in zip(batch, predictions, strict=True):
            boxes = result.boxes.xyxyn.cpu().tolist()
            category = result.boxes.cls.int().cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            results[name] = [
                [classes[cls], *(round(max(0.0, min(1.0, coordinate)), 7) for coordinate in box), round(score, 6)]
                for box, cls, score in zip(boxes, category, scores, strict=True)
                if box[0] < box[2] and box[1] < box[3]
            ]
        if len(results) % 80 < args.batch or len(results) == len(names):
            print(f"{len(results)}/{len(names)}", flush=True)
    return results


def write_output(output, results):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "pages.csv").open("w", newline="", encoding="utf-8") as pages_file, (
        output / "detections.csv"
    ).open("w", newline="", encoding="utf-8") as detections_file:
        pages = csv.writer(pages_file)
        detections = csv.writer(detections_file)
        pages.writerow(["page", "stamps", "signatures"])
        detections.writerow(["page", "class", "x1", "y1", "x2", "y2", "confidence"])
        for page, hits in results.items():
            pages.writerow([page, sum(hit[0] == 0 for hit in hits), sum(hit[0] == 1 for hit in hits)])
            detections.writerows([page, CLASSES[hit[0]], *hit[1:]] for hit in hits)
    print(f"Pages: {len(results)}. Detections: {sum(map(len, results.values()))}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--work", type=Path)
    input_group.add_argument("--source", type=Path, help="One image or a directory of images")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("all", "proposals"), default="all")
    parser.add_argument("--backend", choices=("ultralytics", "doclayout"), default="ultralytics")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", default=640, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--threads", default=6, type=int)
    parser.add_argument("--conf", default=0.25, type=float)
    parser.add_argument("--train-limit", default=800, type=int)
    parser.add_argument("--val-limit", default=120, type=int)
    parser.add_argument("--seed", default=19, type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    if args.backend == "doclayout":
        from doclayout_yolo import YOLOv10
        model = YOLOv10(str(args.weights))
    else:
        model = YOLO(str(args.weights))
    if args.source:
        if args.mode != "all":
            parser.error("--source is supported only in all mode")
        pages = args.source if args.source.is_dir() else args.source.parent
        candidates = sorted(args.source.iterdir()) if args.source.is_dir() else [args.source]
        names = [path.name for path in candidates if path.is_file()
                 and path.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not names:
            parser.error("Provide at least one JPEG or PNG image")
        write_output(args.output, detect(model, names, pages, args))
        return
    rows = read_csv(args.work / "manifest.csv")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "all":
        write_output(args.output, detect(model, [row["name"] for row in rows], args.work / "pages", args))
        return
    for split, limit in (("train", args.train_limit), ("val", args.val_limit)):
        if not limit:
            continue
        names = sample_names(rows, split, limit, args.seed)
        results = detect(model, names, args.work / "pages", args)
        (args.output / f"{split}-predictions.json").write_text(json.dumps(results), encoding="utf-8")
        labels = {name: [hit[:-1] for hit in hits] for name, hits in results.items()}
        (args.output / f"{split}.json").write_text(json.dumps(labels), encoding="utf-8")
        print(split, len(labels), {label: sum(hit[0] == key for hits in labels.values() for hit in hits)
                                  for key, label in CLASSES.items()}, flush=True)


if __name__ == "__main__":
    main()
