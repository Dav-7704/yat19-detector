"""Generate proposal labels or run the trained detector on every page."""
import argparse
import csv
import json
from itertools import batched
from pathlib import Path

import cv2
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from prepare_data import CLASSES, read_csv, sample_names


def identify_classes(model):
    synonyms = {"stamp": 0, "seal": 0, "cachet": 0, "signature": 1}
    classes = {int(idx): synonyms[label.strip().lower()] for idx, label in model.names.items()
               if label.strip().lower() in synonyms}
    if set(classes.values()) != set(CLASSES):
        raise ValueError(f"Expected both target classes, got {model.names}")
    return classes


def draw_annotations(image, hits):
    draw = ImageDraw.Draw(image)
    width = max(2, round(min(image.size) / 420))
    font = ImageFont.load_default(size=max(14, width * 6))
    colors = {0: "#155aac", 1: "#a32939"}
    for category, x1, y1, x2, y2, score in hits:
        left, top = round(x1 * (image.width - 1)), round(y1 * (image.height - 1))
        right, bottom = round(x2 * (image.width - 1)), round(y2 * (image.height - 1))
        color = colors[category]
        draw.rectangle((left, top, right, bottom), outline=color, width=width)
        label = f"{CLASSES[category]} {score:.3f}"
        label_width = round(draw.textlength(label, font=font)) + 6
        label_height = font.size + 6
        label_left = max(0, min(left, image.width - label_width))
        label_top = max(0, top - label_height)
        draw.rectangle((label_left, label_top, label_left + label_width, label_top + label_height), fill=color)
        draw.text((label_left + 3, label_top + 1), label, font=font, fill="white")
    return image


def filter_signature_width(hits, max_width):
    return [hit for hit in hits if hit[0] != 1 or round(hit[3] - hit[1], 7) <= max_width]


def predict_pages(model, sources, args, classes, confidence, rect):
    predictions = model.predict(sources, device=args.device, imgsz=args.imgsz, conf=confidence,
                                iou=0.5, classes=list(classes), rect=rect, verbose=False)
    if len(predictions) != len(sources):
        raise RuntimeError("The detector returned a different number of pages than requested")
    return predictions


def extract_hits(result, classes, thresholds):
    boxes = result.boxes.xyxyn.cpu().tolist()
    category = result.boxes.cls.int().cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    return [
        [classes[cls], *(round(max(0.0, min(1.0, coordinate)), 7) for coordinate in box), round(score, 6)]
        for box, cls, score in zip(boxes, category, scores, strict=True)
        if score >= thresholds[classes[cls]] and box[0] < box[2] and box[1] < box[3]
    ]


def detect(model, names, pages, args, *, annotated=None, signature_conf=None, signature_max_width=None,
           rect=True, stamp_model=None):
    classes = identify_classes(model)
    thresholds = {0: args.conf, 1: args.conf if signature_conf is None else signature_conf}
    inference_conf = min(thresholds.values())
    if stamp_model is not None:
        classes = {idx: category for idx, category in classes.items() if category == 1}
        stamp_classes = {idx: category for idx, category in identify_classes(stamp_model).items() if category == 0}
        inference_conf = thresholds[1]
    results = {}
    for batch in batched(names, args.batch):
        sources = [str(pages / name) for name in batch]
        predictions = predict_pages(model, sources, args, classes, inference_conf, rect)
        stamps = ([extract_hits(result, stamp_classes, thresholds) for result in
                   predict_pages(stamp_model, sources, args, stamp_classes, thresholds[0], rect)]
                  if stamp_model is not None else [[] for _ in batch])
        for name, result, page_stamps in zip(batch, predictions, stamps, strict=True):
            results[name] = page_stamps + extract_hits(result, classes, thresholds)
            if signature_max_width is not None:
                results[name] = filter_signature_width(results[name], signature_max_width)
            if annotated is not None:
                image = Image.fromarray(cv2.cvtColor(result.orig_img, cv2.COLOR_BGR2RGB))
                draw_annotations(image, results[name]).save(annotated / name, quality=94)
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
    parser.add_argument("--stamp-weights", type=Path, help="Use these weights for stamps when reviewing scans")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--work", type=Path)
    input_group.add_argument("--source", type=Path, help="One image or a directory of images")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotate", action="store_true", help="Save an image with detection boxes for each --source page")
    parser.add_argument("--mode", choices=("all", "proposals"), default="all")
    parser.add_argument("--backend", choices=("ultralytics", "doclayout"), default="ultralytics")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", default=640, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--threads", default=6, type=int)
    parser.add_argument("--conf", default=0.25, type=float)
    parser.add_argument("--rect", action=argparse.BooleanOptionalAction, default=True,
                        help="Use --no-rect to pad every input to the same square size")
    parser.add_argument("--signature-conf", type=float, help="Override the confidence threshold for signatures")
    parser.add_argument("--signature-max-width", type=float, help="Maximum signature box width as a fraction of page width")
    parser.add_argument("--train-limit", default=800, type=int)
    parser.add_argument("--val-limit", default=120, type=int)
    parser.add_argument("--seed", default=19, type=int)
    args = parser.parse_args()
    if args.annotate and args.source is None:
        parser.error("--annotate requires --source")
    if args.signature_conf is not None and (not 0 < args.signature_conf <= 1 or args.source is None):
        parser.error("--signature-conf requires --source and a threshold in (0, 1]")
    if args.signature_max_width is not None and (not 0 < args.signature_max_width <= 1 or args.source is None):
        parser.error("--signature-max-width requires --source and a fraction in (0, 1]")
    if args.stamp_weights is not None:
        if args.source is None or args.backend != "ultralytics":
            parser.error("--stamp-weights requires --source and the Ultralytics backend")
        if not args.stamp_weights.is_file():
            parser.error(f"Stamp weights are missing: {args.stamp_weights}")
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
        annotated = None
        if args.annotate:
            annotated = args.output / "annotated"
            if annotated.resolve() == pages.resolve():
                parser.error("Choose an output directory that keeps annotated copies separate from the source")
            annotated.mkdir(parents=True, exist_ok=True)
        results = detect(model, names, pages, args, annotated=annotated, signature_conf=args.signature_conf,
                         signature_max_width=args.signature_max_width, rect=args.rect,
                         stamp_model=YOLO(str(args.stamp_weights)) if args.stamp_weights else None)
        write_output(args.output, results)
        return
    rows = read_csv(args.work / "manifest.csv")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "all":
        write_output(args.output, detect(model, [row["name"] for row in rows], args.work / "pages", args,
                                        rect=args.rect))
        return
    for split, limit in (("train", args.train_limit), ("val", args.val_limit)):
        if not limit:
            continue
        names = sample_names(rows, split, limit, args.seed)
        results = detect(model, names, args.work / "pages", args, rect=args.rect)
        (args.output / f"{split}-predictions.json").write_text(json.dumps(results), encoding="utf-8")
        labels = {name: [hit[:-1] for hit in hits] for name, hits in results.items()}
        (args.output / f"{split}.json").write_text(json.dumps(labels), encoding="utf-8")
        print(split, len(labels), {label: sum(hit[0] == key for hits in labels.values() for hit in hits)
                                  for key, label in CLASSES.items()}, flush=True)


if __name__ == "__main__":
    main()
