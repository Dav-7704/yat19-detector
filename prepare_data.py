"""Extract and index a YAT-19 package or build a YOLO dataset."""
import argparse
import csv
import json
import random
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import yaml


CLASSES = {0: "stamp", 1: "signature"}
SPLIT_NAMES = ("train", "val", "test")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def extract(args):
    groups = {row["filename"]: row["archive_url"] for row in read_csv(args.metadata)}
    images = args.work / "pages"
    images.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as source:
        entries = [
            (PurePosixPath(item.filename).name, item) for item in source.infolist()
            if not item.is_dir() and PurePosixPath(item.filename).suffix.lower()
            in {".jpg", ".jpeg", ".png"}
        ]
        names = {name for name, _ in entries}
        if len(entries) != args.pages or len(names) != len(entries):
            raise ValueError(f"Expected {args.pages} unique images, found {len(entries)}")
        missing = sorted(names - groups.keys())
        if missing:
            raise ValueError(f"No source groups for {len(missing)} pages, e.g. {missing[0]}")
        for name, entry in sorted(entries):
            path = images / name
            if path.exists() and path.stat().st_size == entry.file_size:
                continue
            temporary = path.with_suffix(".part")
            with source.open(entry) as incoming, temporary.open("wb") as target:
                shutil.copyfileobj(incoming, target)
            temporary.replace(path)

    group_names = sorted({groups[name] for name in names})
    if len(group_names) < 3:
        raise ValueError("At least three source groups are required")
    random.Random(args.seed).shuffle(group_names)
    held_out = max(1, round(0.15 * len(group_names)))
    test = set(group_names[:held_out])
    validation = set(group_names[held_out:2 * held_out])
    rows = []
    for name in sorted(names):
        group = groups[name]
        split = "test" if group in test else "val" if group in validation else "train"
        rows.append({"name": name, "group": group, "split": split})
    write_csv(args.work / "manifest.csv", rows)
    print("Source groups:", len(group_names))
    print({split: sum(row["split"] == split for row in rows) for split in SPLIT_NAMES})


def make_dataset(args):
    pages = {row["name"]: row for row in read_csv(args.work / "manifest.csv")}
    args.output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in SPLIT_NAMES:
        file = args.label_dir / f"{split}.json"
        if split == "test" and not file.exists():
            continue
        labels = json.loads(file.read_text(encoding="utf-8"))
        if split == "train" and args.extra_train:
            added = json.loads(args.extra_train.read_text(encoding="utf-8"))
            if labels.keys() & added.keys():
                raise ValueError("Duplicate pages in training annotation files")
            labels.update(added)
        if not labels:
            raise ValueError(f"No reviewed or predicted pages for {split}")
        imgdir = args.output / "images" / split
        labdir = args.output / "labels" / split
        imgdir.mkdir(parents=True, exist_ok=True)
        labdir.mkdir(parents=True, exist_ok=True)
        extra = {path.name for path in imgdir.iterdir()} - labels.keys()
        if extra:
            raise ValueError(f"{imgdir} contains stale files, use a fresh output directory")
        categories = {key: 0 for key in CLASSES}
        for name, boxes in sorted(labels.items()):
            if pages[name]["split"] != split:
                raise ValueError(f"Page {name} is outside split {split}")
            incoming = args.work / "pages" / name
            target = imgdir / name
            if not target.exists():
                try:
                    target.hardlink_to(incoming)
                except OSError:
                    shutil.copyfile(incoming, target)
            lines = []
            for cls, x1, y1, x2, y2 in boxes:
                if cls not in CLASSES or not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                    raise ValueError(f"Invalid annotation on {name}: {(cls, x1, y1, x2, y2)}")
                categories[cls] += 1
                values = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                lines.append(f"{cls} " + " ".join(f"{value:.8f}" for value in values))
            (labdir / f"{target.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        counts[split] = {"pages": len(labels), **{CLASSES[key]: value for key, value in categories.items()}}
    for split in ("train", "val"):
        if any(counts[split][label] == 0 for label in CLASSES.values()):
            print(f"Warning: {split} lacks at least one class: {counts[split]}")
    config = {"train": "images/train", "val": "images/val", "names": CLASSES}
    if "test" in counts:
        config["test"] = "images/test"
    (args.output / "data.yaml").write_text(
        yaml.safe_dump({"path": str(args.output.resolve()), **config}, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps(counts, indent=2))


def sample_names(manifest, split, limit, seed):
    names = [row["name"] for row in manifest if row["split"] == split]
    return random.Random(seed).sample(names, min(len(names), limit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    unpack = sub.add_parser("extract")
    unpack.add_argument("--archive", required=True, type=Path)
    unpack.add_argument("--metadata", required=True, type=Path)
    unpack.add_argument("--pages", default=5000, type=int)
    unpack.add_argument("--seed", default=19, type=int)
    dataset = sub.add_parser("yolo")
    dataset.add_argument("--label-dir", required=True, type=Path)
    dataset.add_argument("--output", required=True, type=Path)
    dataset.add_argument("--extra-train", type=Path)
    for command in (unpack, dataset):
        command.add_argument("--work", required=True, type=Path)
    args = parser.parse_args()
    {"extract": extract, "yolo": make_dataset}[args.command](args)


if __name__ == "__main__":
    main()
