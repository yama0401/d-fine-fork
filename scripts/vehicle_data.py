"""Shared helpers for the factory-vehicle detection dataset."""

from __future__ import annotations

import csv
import os
import random
import shutil
from pathlib import Path

CLASS_NAMES = {0: "car", 1: "forklift"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Open Images boxable IDs. Car, truck, and van are merged into class 0.
OPEN_IMAGES_CAR_IDS = {
    "/m/0k4j": "Car",
    "/m/07r04": "Truck",
    "/m/0h2r6": "Van",
}

PALLET_KEEP = {
    "pallet_truck",
    "bopt",
    "hpt",
    "hrt",
}
FORKLIFT_KEEP = {
    "forklift",
    "-forklift",
    "pallet_truck",
    "bopt",
    "hpt",
    "hrt",
}


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def read_yaml_names(data_yaml: Path) -> list[str]:
    import yaml

    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = payload.get("names", [])
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda item: int(item))]
    return [str(name) for name in names]


def polygon_to_box(values: list[float]) -> tuple[float, float, float, float] | None:
    if len(values) == 4:
        cx, cy, width, height = values
    elif len(values) >= 6 and len(values) % 2 == 0:
        xs = values[0::2]
        ys = values[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
    else:
        return None
    if width <= 0 or height <= 0:
        return None
    cx = min(max(cx, 0.0), 1.0)
    cy = min(max(cy, 0.0), 1.0)
    width = min(width, 1.0)
    height = min(height, 1.0)
    return cx, cy, width, height


def convert_label_file(src: Path, names: list[str], keep: set[str]) -> list[str]:
    if not src.is_file():
        return []
    rows: list[str] = []
    for raw in src.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        if class_id < 0 or class_id >= len(names):
            continue
        class_name = names[class_id].strip().lower()
        if class_name not in keep:
            continue
        box = polygon_to_box([float(value) for value in parts[1:]])
        if box is None:
            continue
        cx, cy, width, height = box
        rows.append(f"1 {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}")
    return rows


def iter_split_images(dataset_root: Path) -> list[tuple[str, Path, Path]]:
    found: list[tuple[str, Path, Path]] = []
    for split in ("train", "valid", "val", "test"):
        image_dir = dataset_root / split / "images"
        label_dir = dataset_root / split / "labels"
        if not image_dir.is_dir():
            continue
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            found.append((split, image, label_dir / f"{image.stem}.txt"))
    return found


def write_dataset_yaml(path: Path, dataset_root: Path) -> None:
    lines = [
        f"path: {dataset_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "nc: 2",
        "names:",
        "  0: car",
        "  1: forklift",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_converted_sample(
    image: Path,
    label_rows: list[str],
    dest_images: Path,
    dest_labels: Path,
    stem: str,
) -> None:
    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, dest_images / f"{stem}{image.suffix.lower()}")
    (dest_labels / f"{stem}.txt").write_text(
        ("\n".join(label_rows) + ("\n" if label_rows else "")),
        encoding="utf-8",
    )


def split_items(items: list, val_ratio: float, seed: int) -> tuple[list, list]:
    ordered = list(items)
    random.Random(seed).shuffle(ordered)
    if not ordered:
        return [], []
    val_count = max(1, int(round(len(ordered) * val_ratio))) if len(ordered) > 1 else 0
    val_count = min(val_count, len(ordered) - 1) if len(ordered) > 1 else 0
    return ordered[val_count:], ordered[:val_count]


def open_images_box_to_yolo(xmin: float, xmax: float, ymin: float, ymax: float) -> str | None:
    width = xmax - xmin
    height = ymax - ymin
    if width <= 0 or height <= 0:
        return None
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    return f"0 {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}"


def load_open_images_boxes(csv_path: Path) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("LabelName") not in OPEN_IMAGES_CAR_IDS:
                continue
            if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1":
                continue
            label = open_images_box_to_yolo(
                float(row["XMin"]),
                float(row["XMax"]),
                float(row["YMin"]),
                float(row["YMax"]),
            )
            if label is None:
                continue
            grouped.setdefault(row["ImageID"], []).append(label)
    return grouped
