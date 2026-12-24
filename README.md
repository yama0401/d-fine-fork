# 工場車両の追加学習

LibreYOLO の `LibreDFINEm.pt` を、車とフォークリフトの 2 クラスで追加学習するためのスクリプトです。学習は CUDA GPU 端末で実行します。

| ID | クラス | 含めるもの |
| --- | --- | --- |
| 0 | `car` | 乗用車、トラック、バン |
| 1 | `forklift` | フォークリフト、パレットトラック、ハンドパレット |

学習画像の取得元:

- 車: Open Images の検証分割。`Car`、`Truck`、`Van` の枠だけを使います。
- フォークリフト系: Roboflow の `pallet-truck-detection-futkj` version 1 と `forkliftandtugger` version 1。

`forkliftandtugger` は version 2 以降で物体切り出しが入るため、version 1 を使います。version 1 の画像には、公開時点の切り抜き、ぼかし、切り出し加工がすでに入っています。

学習後の確認は、画像を 1 枚渡して検出結果を見る方法です。ラベルは不要です。

## セットアップ

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

`.env` の `ROBOFLOW_API_KEY` に Roboflow の Private API key を入れます。Windows では `source .venv/bin/activate` の代わりに `.venv\Scripts\activate` を使います。

## 実行

データの作成と追加学習:

```bash
python scripts/prepare_dataset.py
python scripts/train.py
```

`train.py` は CUDA が使えない環境では停止します。既定値は次のとおりです。

- モデル: `LibreDFINEm.pt`
- 入力サイズ: 640
- epoch: 50
- batch: `-1`（GPU メモリの約 60% に収まるバッチを自動選択）
- backbone を凍結
- optimizer: AdamW、`lr0=2e-4`

学習の出力は `runs/train/dfine_factory/` です。学習後の重みは `runs/train/dfine_factory/weights/best.pt` です。

## 1 枚の画像で判定を見る

学習後のモデルに画像を 1 枚渡し、検出したクラス、信頼度、枠を表示します。枠を描いた画像は `runs/predict/` に保存します。

```bash
python scripts/predict.py --weights runs/train/dfine_factory/weights/best.pt --image path/to/one.jpg
```

CUDA が無い環境では CPU で推論します。信頼度の下限は `--conf` で変えられます。既定値は 0.25 です。

学習前の `LibreDFINEm.pt` でも同じ画像を見られます。

```bash
python scripts/predict.py --weights LibreDFINEm.pt --image path/to/one.jpg
```

学習前モデルは COCO のクラス名で出します。車は `car`、`truck`、`bus` などとして出ることがあり、フォークリフトのクラスはありません。

## ラベル付き画像で検知率を比べる場合

正解ラベルがある画像をまとめて比べるときだけ、`evaluate.py` を使います。

```text
eval/
  images/
    001.jpg
  labels/
    001.txt
```

ラベルは YOLO 形式です。1 行が 1 物体です。

```text
<class_id> <cx> <cy> <w> <h>
```

座標は 0 から 1 の正規化値です。`class_id` は `0` が車、`1` がフォークリフトです。画像と同じ stem の `.txt` が必要です。対象が写っていない画像は、空の `.txt` を置きます。

```bash
python scripts/evaluate.py --eval-dir eval --trained runs/train/dfine_factory/weights/best.pt
```

検知率は、信頼度 0.25、IoU 0.5 で正解枠と対応した割合です。結果は `runs/eval/compare.json` に保存します。学習と同時に行う場合は `python scripts/train.py --eval-dir eval` です。

車の枚数を変える場合:

```bash
python scripts/prepare_dataset.py --max-car-images 4000
```

## ライセンス

- Open Images の画像は元画像のライセンスに従います。アノテーションは CC BY 4.0 です。
- `pallet-truck-detection-futkj` は CC BY 4.0 です。
- `forkliftandtugger` は MIT です。
- `LibreDFINEm.pt` は Apache-2.0 です。
