#!/usr/bin/env python3
"""Compare detection recall before and after fine-tuning on a labeled eval set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vehicle_data import CLASS_NAMES, IMAGE_SUFFIXES, polygon_to_box

ROOT = Path(__file__).resolve().parents[1]

# Pretrained COCO weights have no forklift class. Car-like COCO names are scored as car.
COCO_TO_CAR = {"car", "truck", "bus", "van"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="検証画像で検知率を比較する")
    parser.add_argument("--eval-dir", type=Path, required=True, help="images/ と labels/ がある検証データ")
    parser.add_argument("--baseline", default="LibreDFINEm.pt")
    parser.add_argument("--trained", type=Path, help="追加学習後の重み。省略時は baseline だけ測る")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "eval" / "compare.json")
    return parser.parse_args()


def resolve_eval_dirs(eval_dir: Path) -> tuple[Path, Path]:
    candidates = [
        (eval_dir / "images", eval_dir / "labels"),
        (eval_dir / "images" / "val", eval_dir / "labels" / "val"),
        (eval_dir / "images" / "valid", eval_dir / "labels" / "valid"),
    ]
    for image_dir, label_dir in candidates:
        if image_dir.is_dir() and label_dir.is_dir():
            return image_dir, label_dir
    raise SystemExit(
        "検証データは images/ と labels/、または images/val と labels/val を置いてください。"
    )


def load_ground_truth(label_path: Path, width: int, height: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    if not label_path.is_file():
        raise SystemExit(f"ラベルがありません: {label_path}")
    boxes = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        class_id = int(float(parts[0]))
        if class_id not in CLASS_NAMES:
            raise SystemExit(f"クラス ID は 0 (car) か 1 (forklift) にしてください: {label_path}")
        parsed = polygon_to_box([float(value) for value in parts[1:]])
        if parsed is None:
            continue
        cx, cy, box_w, box_h = parsed
        x1 = (cx - box_w / 2) * width
        y1 = (cy - box_h / 2) * height
        x2 = (cx + box_w / 2) * width
        y2 = (cy + box_h / 2) * height
        boxes.append((class_id, (x1, y1, x2, y2)))
    return boxes


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def map_prediction(class_name: str) -> int | None:
    name = class_name.strip().lower()
    if name in COCO_TO_CAR or name == "car":
        return 0
    if name == "forklift":
        return 1
    return None


def as_list(value) -> list:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def predict_image(model, image: Path, conf: float, imgsz: int, device: str) -> list[tuple[int, float, tuple[float, float, float, float]]]:
    result = model.predict(str(image), conf=conf, imgsz=imgsz, device=device, verbose=False)
    if isinstance(result, list):
        result = result[0]
    names = result.names or getattr(model, "names", {})
    boxes = result.boxes
    if boxes is None:
        return []
    xyxy = as_list(boxes.xyxy)
    confs = as_list(boxes.conf)
    classes = as_list(boxes.cls)
    mapped = []
    for box, score, class_id in zip(xyxy, confs, classes):
        class_index = int(class_id)
        if isinstance(names, dict):
            class_name = str(names.get(class_index, class_index))
        else:
            class_name = str(names[class_index]) if class_index < len(names) else str(class_index)
        target = map_prediction(class_name)
        if target is None:
            continue
        mapped.append((target, float(score), (float(box[0]), float(box[1]), float(box[2]), float(box[3]))))
    mapped.sort(key=lambda item: item[1], reverse=True)
    return mapped


def score_model(model, image_dir: Path, label_dir: Path, conf: float, iou_thr: float, imgsz: int, device: str) -> dict:
    from PIL import Image

    totals = {
        class_id: {"gt": 0, "matched": 0, "predictions": 0, "agnostic_matched": 0}
        for class_id in CLASS_NAMES
    }
    images = [path for path in sorted(image_dir.iterdir()) if path.suffix.lower() in IMAGE_SUFFIXES]
    if not images:
        raise SystemExit(f"検証画像がありません: {image_dir}")

    for image_path in images:
        with Image.open(image_path) as image:
            width, height = image.size
        truth = load_ground_truth(label_dir / f"{image_path.stem}.txt", width, height)
        preds = predict_image(model, image_path, conf, imgsz, device)
        for class_id, _box in truth:
            totals[class_id]["gt"] += 1
        for class_id, _score, _box in preds:
            totals[class_id]["predictions"] += 1

        used = set()
        for gt_class, gt_box in truth:
            best_index = -1
            best_iou = 0.0
            for index, (pred_class, _score, pred_box) in enumerate(preds):
                if index in used or pred_class != gt_class:
                    continue
                overlap = iou(gt_box, pred_box)
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index
            if best_index >= 0 and best_iou >= iou_thr:
                used.add(best_index)
                totals[gt_class]["matched"] += 1

        used_any = set()
        for gt_class, gt_box in truth:
            best_index = -1
            best_iou = 0.0
            for index, (_pred_class, _score, pred_box) in enumerate(preds):
                if index in used_any:
                    continue
                overlap = iou(gt_box, pred_box)
                if overlap > best_iou:
                    best_iou = overlap
                    best_index = index
            if best_index >= 0 and best_iou >= iou_thr:
                used_any.add(best_index)
                totals[gt_class]["agnostic_matched"] += 1

    report = {"images": len(images), "classes": {}}
    matched = 0
    gt = 0
    for class_id, name in CLASS_NAMES.items():
        item = totals[class_id]
        recall = item["matched"] / item["gt"] if item["gt"] else None
        precision = item["matched"] / item["predictions"] if item["predictions"] else None
        agnostic = item["agnostic_matched"] / item["gt"] if item["gt"] else None
        report["classes"][name] = {
            "gt": item["gt"],
            "matched": item["matched"],
            "predictions": item["predictions"],
            "recall": recall,
            "precision": precision,
            "class_agnostic_recall": agnostic,
        }
        matched += item["matched"]
        gt += item["gt"]
    report["recall"] = matched / gt if gt else None
    return report


def inference_device(device: str) -> str:
    if device in {"cpu", "mps", "cuda", "auto"}:
        return device
    return "cuda"


def load_model(weights: str, device: str):
    from libreyolo import LibreYOLO

    return LibreYOLO(weights, device=inference_device(device))


def print_report(title: str, report: dict) -> None:
    print(f"\n== {title} ==")
    print(f"images: {report['images']}")
    print(f"overall recall: {format_rate(report['recall'])}")
    for name, item in report["classes"].items():
        print(
            f"{name}: recall {format_rate(item['recall'])}  "
            f"precision {format_rate(item['precision'])}  "
            f"class-agnostic recall {format_rate(item['class_agnostic_recall'])}  "
            f"gt {item['gt']}"
        )


def format_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def delta(after: float | None, before: float | None) -> str:
    if after is None or before is None:
        return "n/a"
    return f"{(after - before) * 100:+.1f} pt"


def main() -> None:
    args = parse_args()
    image_dir, label_dir = resolve_eval_dirs(args.eval_dir)

    baseline = load_model(args.baseline, args.device)
    baseline_report = score_model(
        baseline, image_dir, label_dir, args.conf, args.iou, args.imgsz, args.device
    )
    print_report("baseline " + args.baseline, baseline_report)

    payload = {
        "conf": args.conf,
        "iou": args.iou,
        "baseline_weights": args.baseline,
        "baseline": baseline_report,
    }
    if args.trained:
        trained = load_model(str(args.trained), args.device)
        trained_report = score_model(
            trained, image_dir, label_dir, args.conf, args.iou, args.imgsz, args.device
        )
        print_report("trained " + str(args.trained), trained_report)
        print("\n== recall change ==")
        print(f"overall: {delta(trained_report['recall'], baseline_report['recall'])}")
        for name in CLASS_NAMES.values():
            print(
                f"{name}: {delta(trained_report['classes'][name]['recall'], baseline_report['classes'][name]['recall'])}"
            )
        payload["trained_weights"] = str(args.trained)
        payload["trained"] = trained_report

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
