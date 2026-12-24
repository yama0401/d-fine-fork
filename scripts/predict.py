#!/usr/bin/env python3
"""Run a detector on one image and save the boxes it drew."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "runs" / "train" / "dfine_factory" / "weights" / "best.pt"
DEFAULT_OUT = ROOT / "runs" / "predict"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="学習後のモデルで画像 1 枚の検出結果を見る")
    parser.add_argument("--image", type=Path, required=True, help="判定する画像")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="使う重み")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="省略時は CUDA があれば 0、なければ cpu")
    parser.add_argument("--out", type=Path, default=None, help="枠を描いた画像の保存先")
    return parser.parse_args()


def choose_device(requested: str | None) -> str:
    if requested:
        return requested
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def as_list(value) -> list:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def class_name(names, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if names is not None and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def detections(result, model) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    boxes = result.boxes
    if boxes is None:
        return []
    names = result.names or getattr(model, "names", {})
    rows = []
    for box, score, class_id in zip(as_list(boxes.xyxy), as_list(boxes.conf), as_list(boxes.cls)):
        rows.append(
            (
                class_name(names, int(class_id)),
                float(score),
                (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
            )
        )
    rows.sort(key=lambda item: item[1], reverse=True)
    return rows


def default_output(image: Path) -> Path:
    return DEFAULT_OUT / f"{image.stem}.jpg"


def main() -> None:
    args = parse_args()
    image = args.image
    weights = args.weights
    if not image.is_file():
        raise SystemExit(f"画像がありません: {image}")
    # LibreDFINEm.pt のようなモデル名は、ファイルが無くてもライブラリが取得する。
    if not weights.is_file() and weights.parent != Path("."):
        raise SystemExit(f"重みがありません: {weights}")

    from libreyolo import LibreYOLO

    device = choose_device(args.device)
    model = LibreYOLO(str(weights), device=device)
    result = model.predict(str(image), conf=args.conf, imgsz=args.imgsz, device=device)
    if isinstance(result, list):
        result = result[0]

    rows = detections(result, model)
    print(f"image: {image}")
    print(f"weights: {weights}")
    print(f"device: {device}")
    print(f"detections: {len(rows)}")
    if not rows:
        print("検出なし")
    for name, score, box in rows:
        x1, y1, x2, y2 = box
        print(f"{name} {score:.3f} xyxy=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")

    out = args.out or default_output(image)
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = result.save(str(out))
    print(f"saved: {saved}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
