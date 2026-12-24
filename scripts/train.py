#!/usr/bin/env python3
"""Fine-tune LibreDFINEm on the prepared 2-class dataset."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from vehicle_data import load_env_file

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "factory_vehicles" / "data.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LibreDFINEm を車とフォークリフト向けに追加学習する")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--eval-dir", type=Path, help="ラベル付き検証データ。指定したときだけ検知率を比較する")
    parser.add_argument("--model", default="LibreDFINEm.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=-1, help="-1 で GPU メモリに合わせて自動決定")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--freeze", default="backbone")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--project", type=Path, default=ROOT / "runs" / "train")
    parser.add_argument("--name", default="dfine_factory")
    parser.add_argument("--prepare", action="store_true", help="学習データの作成から実行する")
    parser.add_argument("--conf", type=float, default=0.25)
    return parser.parse_args()


def require_cuda(device: str) -> None:
    import torch

    if device == "cpu" or not torch.cuda.is_available():
        raise SystemExit("この学習スクリプトは CUDA GPU で実行してください。")


def find_best(project: Path, name: str) -> Path:
    direct = project / name / "weights" / "best.pt"
    if direct.is_file():
        return direct
    matches = sorted(project.glob(f"{name}*/weights/best.pt"))
    if matches:
        return matches[-1]
    raise SystemExit(f"best.pt が見つかりません: {project / name}")


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    load_env_file(ROOT / ".env")
    require_cuda(args.device)

    if args.prepare or not args.data.is_file():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_dataset.py")], check=True)
    if not args.data.is_file():
        raise SystemExit(f"学習データの YAML がありません: {args.data}")

    cli = shutil.which("libreyolo")
    if cli is None:
        raise SystemExit("libreyolo コマンドが見つかりません。仮想環境を有効にしてください。")
    doctor = subprocess.run(
        [cli, "doctor", str(args.data), "fast=true"],
        check=False,
    )
    if doctor.returncode != 0:
        raise SystemExit("libreyolo doctor がデータセットのエラーを報告しました。")

    from libreyolo import LibreYOLO

    model = LibreYOLO(args.model, device=args.device)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        freeze=args.freeze,
        patience=args.patience,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        optimizer="adamw",
        lr0=2e-4,
        weight_decay=1e-4,
    )
    best = find_best(args.project, args.name)
    print(f"best weights: {best}")
    print(
        "1 枚の判定: "
        f"python scripts/predict.py --weights {best} --image path/to/one.jpg"
    )

    if args.eval_dir is None:
        return
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "evaluate.py"),
            "--eval-dir",
            str(args.eval_dir),
            "--baseline",
            args.model,
            "--trained",
            str(best),
            "--conf",
            str(args.conf),
            "--device",
            args.device,
            "--imgsz",
            str(args.imgsz),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
