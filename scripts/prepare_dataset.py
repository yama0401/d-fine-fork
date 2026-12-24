#!/usr/bin/env python3
"""Build a 2-class YOLO dataset for LibreYOLO training.

Class 0: car, including Open Images Car / Truck / Van.
Class 1: forklift, including pallet trucks from the two Roboflow datasets.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from vehicle_data import (
    FORKLIFT_KEEP,
    PALLET_KEEP,
    convert_label_file,
    copy_converted_sample,
    iter_split_images,
    load_env_file,
    load_open_images_boxes,
    read_yaml_names,
    reset_dir,
    split_items,
    write_dataset_yaml,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "factory_vehicles"
RAW_DIR = ROOT / "data" / "raw"

PALLET_PROJECT = ("mpmbp614ug-ozsaip-com", "pallet-truck-detection-futkj", 1)
FORKLIFT_PROJECT = ("forklift-6cgog", "forkliftandtugger", 1)

OI_VAL_BOXES = "https://storage.googleapis.com/openimages/2018_04/validation/validation-annotations-bbox.csv"
OI_TRAIN_BOXES = "https://storage.googleapis.com/openimages/2018_04/train/train-annotations-bbox.csv"
OI_IMAGE = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="車とフォークリフトの学習データを作成する")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-car-images", type=int, default=2000)
    parser.add_argument("--car-split", choices=("validation", "train"), default="validation")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-cars", action="store_true")
    parser.add_argument("--pallet-dir", type=Path, help="取得済みの pallet-truck YOLOv8 export")
    parser.add_argument("--forklift-dir", type=Path, help="取得済みの forkliftandtugger YOLOv8 export")
    parser.add_argument("--openimages-boxes", type=Path, help="取得済みの Open Images bbox CSV")
    parser.add_argument("--openimages-images", type=Path, help="取得済み画像ディレクトリ。ファイル名は ImageID.jpg")
    return parser.parse_args()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)


def download_roboflow(workspace: str, project: str, version: int, dest: Path) -> Path:
    if (dest / "data.yaml").is_file():
        return dest
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ROBOFLOW_API_KEY が未設定です。.env か環境変数に入れてください。")
    from roboflow import Roboflow

    client = Roboflow(api_key=api_key)
    client.workspace(workspace).project(project).version(version).download(
        model_format="yolov8",
        location=str(dest),
        overwrite=False,
    )
    return dest


def download_one_image(split: str, image_id: str, dest: Path) -> tuple[str, bool]:
    if dest.is_file() and dest.stat().st_size > 0:
        return image_id, True
    url = OI_IMAGE.format(split=split, image_id=image_id)
    try:
        download(url, dest)
        return image_id, True
    except Exception:
        if dest.exists():
            dest.unlink()
        return image_id, False


def collect_roboflow(dataset_dir: Path, prefix: str, keep: set[str]) -> list[tuple[str, Path, list[str]]]:
    names = read_yaml_names(dataset_dir / "data.yaml")
    samples = []
    for _split, image, label in iter_split_images(dataset_dir):
        rows = convert_label_file(label, names, keep)
        samples.append((f"{prefix}_{image.stem}", image, rows))
    return samples


def main() -> None:
    args = parse_args()
    load_env_file(ROOT / ".env")
    if not 0 < args.val_ratio < 0.5:
        raise SystemExit("--val-ratio は 0 より大きく 0.5 未満にしてください。")

    raw = RAW_DIR
    raw.mkdir(parents=True, exist_ok=True)

    pallet_dir = args.pallet_dir or download_roboflow(*PALLET_PROJECT, raw / "pallet-truck-v1")
    forklift_dir = args.forklift_dir or download_roboflow(*FORKLIFT_PROJECT, raw / "forkliftandtugger-v1")

    samples: list[tuple[str, Path, list[str]]] = []
    samples.extend(collect_roboflow(pallet_dir, "pallet", PALLET_KEEP))
    samples.extend(collect_roboflow(forklift_dir, "forklift", FORKLIFT_KEEP))

    car_stats = {"requested": 0, "downloaded": 0, "missing": 0}
    if not args.skip_cars:
        boxes_url = OI_VAL_BOXES if args.car_split == "validation" else OI_TRAIN_BOXES
        boxes_path = args.openimages_boxes or (raw / "openimages" / Path(boxes_url).name)
        if args.openimages_boxes is None:
            print(f"Open Images のアノテーションを取得します: {boxes_url}", flush=True)
            download(boxes_url, boxes_path)
        grouped = load_open_images_boxes(boxes_path)
        image_ids = sorted(grouped)
        random.Random(args.seed).shuffle(image_ids)
        image_ids = image_ids[: args.max_car_images]
        car_stats["requested"] = len(image_ids)
        image_root = args.openimages_images or (raw / "openimages" / args.car_split)
        image_root.mkdir(parents=True, exist_ok=True)

        missing = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(download_one_image, args.car_split, image_id, image_root / f"{image_id}.jpg")
                for image_id in image_ids
                if args.openimages_images is None or not (image_root / f"{image_id}.jpg").is_file()
            ]
            if args.openimages_images is not None:
                for image_id in image_ids:
                    if not (image_root / f"{image_id}.jpg").is_file():
                        missing.append(image_id)
            for future in as_completed(futures):
                image_id, ok = future.result()
                if not ok:
                    missing.append(image_id)

        for image_id in image_ids:
            image = image_root / f"{image_id}.jpg"
            if not image.is_file():
                continue
            samples.append((f"car_{image_id}", image, grouped[image_id]))
            car_stats["downloaded"] += 1
        car_stats["missing"] = len(set(missing))

    train_samples, val_samples = split_items(samples, args.val_ratio, args.seed)
    reset_dir(args.out)
    for split, split_samples in (("train", train_samples), ("val", val_samples)):
        for stem, image, rows in split_samples:
            copy_converted_sample(
                image,
                rows,
                args.out / "images" / split,
                args.out / "labels" / split,
                stem,
            )
    write_dataset_yaml(args.out / "data.yaml", args.out)

    summary = {
        "images": len(samples),
        "train": len(train_samples),
        "val": len(val_samples),
        "car_boxes": sum(row.startswith("0 ") for _, _, rows in samples for row in rows),
        "forklift_boxes": sum(row.startswith("1 ") for _, _, rows in samples for row in rows),
        "cars": car_stats,
        "pallet_source": str(pallet_dir),
        "forklift_source": str(forklift_dir),
    }
    (args.out / "prepare_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"dataset: {args.out / 'data.yaml'}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
