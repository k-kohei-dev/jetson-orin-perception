# 001: YOLOX-S を INT8 にすると mAP は何点落ちるか（PC）

- 状態: PC での計測済み（結果は末尾）
- 作成日: 2026-12-16
- ブランチ: `exp/001-int8-ptq`

## 問い

1. 再学習なしの量子化（PTQ）で INT8 にすると、FP32 と比べて mAP は何点落ちるか。
2. キャリブレーション手法（MinMax / Entropy / Percentile）で、その差はどれだけ変わるか。

対象外: 層ごとの感度分析（002）、混合精度（003）、Jetson での計測（PC の結果が出たあと）。

## 比べるもの

| ID | 実行方法 | キャリブレーション | 量子化しない層 | 既存の mAP（5000 枚） |
|---|---|---|---|---|
| A | TensorRT FP32 | - | - | 40.26 |
| B | TensorRT FP16 | - | - | 40.25 |
| C | TensorRT INT8 | MinMax | FP32 | - |
| D | TensorRT INT8 | Entropy | FP32 | - |
| E | TensorRT INT8 | Percentile（99.999） | FP32 | - |
| F | TensorRT INT8 | C〜E で mAP が最も高い手法 | FP16 | - |

C〜E で残りの層を FP32 にするのは、mAP の低下を INT8 だけの影響として読むため。F は実際に使う構成に近い形での確認。

## そろえる条件

- モデル: 公式の `yolox_s.pth`。重みをチャネルごとに量子化するには opset 13 以上が必要なので、ONNX を opset 11 から 13 に書き出し直し、A・B もこの ONNX から作り直す。
- 量子化の方法: `onnxruntime.quantization.quantize_static`（導入済みの 1.24.4）で Q/DQ を入れた ONNX を作り、TensorRT で engine にする。新しい依存は追加しない。
- 量子化する場所: Conv 83 個の入力と重みだけ。Conv の出力と、Conv 以外（Sigmoid・Mul・Concat など）には入れない。最小の構成から始め、範囲を広げるかは結果を見て決める。
- スケール: 重みはチャネルごと、入力は層ごと。どちらも対称（zero-point は 0）。
- キャリブレーション画像: COCO train2017 から 512 枚（seed 0 で固定、ID の一覧をリポジトリに置く）。前処理は評価と同じ関数を使う。
- 評価: 500 枚のサブセットで動作を確かめ、結論は val2017 の 5000 枚で出す。しきい値などは既存の `eval_coco.py` のまま。

## この実験の数字を信用する条件

1つでも外れたら結果を採用せず、原因を調べる。

1. opset 13 の ONNX から作った FP32 engine が、500 枚で mAP 40.35 ± 0.05 を再現する。
2. キャリブレーション画像と評価画像に重複がない（テストで確認する）。
3. engine の層の情報で、Conv 83 個のうち 95% 以上が INT8 で動いている。
4. 同じ Q/DQ 入り ONNX を ONNX Runtime で動かした mAP と、TensorRT の mAP の差が 0.3 以内（500 枚）。超えたら、量子化ではなく変換側の問題を疑う。
5. 既存と追加のテストがすべて PASS する。

## 結果の読み方

FP32（A）からの mAP の低下（5000 枚、C〜E の最良）で次を決める。区切りは作業を進めるための目安で、文献の基準値ではない。

| 低下 | 次にすること |
|---|---|
| 1.0 以内 | 002 は確認程度に縮め、003 が必要かを判断する |
| 1.0 超〜5.0 | 予定どおり 002 で原因の層を探す |
| 5.0 超 | 先に実装ミス（前処理、スケール、画像の選び方）を疑う |

速さとメモリは参考値として記録する。この PC は GPU を画面表示と共有していて 10〜30% ぶれるため、速さの結論は Jetson で出す。

## 想定しているリスク

- Entropy と Percentile は途中の出力をためるので、512 枚ではメモリが足りない可能性がある。枚数を減らすのは条件の変更にあたるので、先に確認を取る。
- 小さな 3 層のモデルでは、3 手法とも TensorRT 10.3 の INT8 の畳み込みになることを確認した（2026-12-16）。YOLOX-S では未確認。

## 作るもの

- `scripts/quantize_onnx.py`（Q/DQ 入り ONNX の作成）と、キャリブレーション画像の取得・一覧
- `scripts/build_engine.py` の INT8 対応と、層の情報の書き出し
- 上の条件 2・3 を確かめるテスト
- このファイルへの結果の追記と、README の比較表の更新

## 結果（PC、2026-12-19）

YOLOX-S、640x640、batch 1、RTX 4060（WSL2、画面表示と共有）、TensorRT 10.3.0、onnxruntime-gpu 1.24.4。

### 数字を信用する条件

| # | 条件 | 結果 | 合否 |
|---|---|---|---|
| 1 | opset 13 の FP32 engine が 500 枚で 40.35 ± 0.05 | 40.35 | 合格 |
| 2 | キャリブレーション画像と評価画像が重複しない | `tests/test_calib_set.py`（val2017 全 5000 枚・500 枚サブセットと重複なし） | 合格 |
| 3 | Conv 83 個のうち 95% 以上が INT8 | C〜F すべて 83 / 83 | 合格 |
| 4 | ORT と TensorRT の mAP の差が 0.3 以内（500 枚） | MinMax 0.24、Entropy 0.24、Percentile 0.04 | 合格 |
| 5 | 既存と追加のテストがすべて PASS | 29 passed | 合格 |

条件 4 の確かめ直し（2026-12-20、[002](002-int8-robustness.md)）: ORT の CUDA 実行は、同じ Q/DQ 入り ONNX でも CPU 実行と最大 0.39 違うので、参照を CPU 実行に変えて確かめ直した。CPU 実行と TensorRT の差は MinMax 0.06、Entropy 0.18、Percentile 0.16 で、合格のまま。

条件 4 の内訳（500 枚、mAP / AP50 / AP75）:

| 手法 | ONNX Runtime | TensorRT |
|---|---|---|
| MinMax | 38.74 / 56.59 / 41.86 | 38.50 / 56.49 / 42.05 |
| Entropy | 38.44 / 56.83 / 41.87 | 38.68 / 56.82 / 42.44 |
| Percentile | 39.57 / 58.33 / 42.75 | 39.53 / 57.63 / 42.84 |

### 精度（val2017 5000 枚）

| ID | 構成 | mAP | AP50 | AP75 | AP_S | AP_M | AP_L | A との差（mAP） |
|---|---|---|---|---|---|---|---|---|
| A | TensorRT FP32 | 40.26 | 58.92 | 43.58 | 23.15 | 44.62 | 53.92 | - |
| B | TensorRT FP16 | 40.26 | 58.91 | 43.65 | 23.10 | 44.62 | 53.97 | 0.00 |
| C | INT8 MinMax、残り FP32 | 38.69 | 57.59 | 41.90 | 21.12 | 43.08 | 51.73 | -1.57 |
| D | INT8 Entropy、残り FP32 | 39.05 | 58.00 | 42.65 | 21.86 | 43.41 | 51.93 | -1.21 |
| E | INT8 Percentile（99.999）、残り FP32 | 39.75 | 58.63 | 43.15 | 22.94 | 44.04 | 53.07 | -0.51 |
| F | INT8 Percentile、残り FP16 | 39.66 | 58.56 | 43.05 | 22.58 | 44.01 | 53.12 | -0.60 |

A・B は opset 13 の ONNX から作り直したもの。5000 枚の mAP は既存（opset 11）の A 40.26・B 40.25 に対し、A 40.26・B 40.26。

### 速さとメモリ（参考値、5000 枚）

| ID | 推論 平均 / p99（ms） | engine サイズ | TRT device memory | GPU メモリ増加のピーク |
|---|---|---|---|---|
| A | 4.01 / 4.46 | 49.6 MiB | 34.0 MiB | 96 MiB |
| B | 2.73 / 3.52 | 20.5 MiB | 15.0 MiB | 62 MiB |
| C | 2.32 / 3.82 | 12.0 MiB | 10.4 MiB | 36 MiB |
| D | 2.21 / 3.35 | 12.0 MiB | 10.4 MiB | 38 MiB |
| E | 2.30 / 3.80 | 11.5 MiB | 10.4 MiB | 36 MiB |
| F | 2.33 / 3.71 | 12.1 MiB | 10.2 MiB | 38 MiB |

B の平均は既存の計測（500 枚で 1.93 ms）より遅く、画面表示との共有によるぶれと考えられる（未確認）。速さの結論は Jetson で出す。

### 読み方に沿った判断

C〜E の最良は E（Percentile）で、A からの低下は 0.51 点。「1.0 以内」に当たるので、002 は確認程度に縮め、003 が必要かを判断する。

### 実装上の判断と気づいたこと

- メモリ: ORT の Entropy / Percentile（MinMax も）は、キャリブレーション対象の全テンソルを全画像ぶんメモリにためてから集計する。対象は Conv の入出力 150 個で 1 枚あたり約 246 MiB、512 枚では約 123 GiB になり、この PC（31 GB）に収まらない。枚数は変えず、ORT の `CalibStridedMinMax`（名前に反して全手法で使われる）で 16 枚ずつ流した。MinMax は一括と同じ結果になる。Entropy / Percentile はヒストグラムを 16 枚ごとに足し合わせるので、最初の 16 枚でビンの幅が決まる（Percentile は範囲外の値が来るとビンを足して広げ、Entropy は範囲を広げて詰め直す）。一括で流した場合と完全には一致しない。最大 RSS は約 6 GB。
  - 2026-12-19: 16 枚ずつ流す方法をメンテナーが承認した。枚数（512）と手法は変えていないので、比較条件の変更には当たらないと判断した。
- ビン数は ORT の既定のまま（Entropy 128、Percentile 2048）。TensorRT 自身の Entropy キャリブレータ（2048 ビン）とは別物。
- キャリブレーション時の活性の範囲は ORT の既定（MinMax / Entropy は非対称に集計し、量子化時に `ActivationSymmetric` で対称にする。Percentile は絶対値で集計）。
- 層の情報: 83 個の Conv はすべて INT8 の入力と INT8 の重みで動いた。head の `reg_preds.N` と `obj_preds.N` は入力が同じなので 1 つの層に融合され、engine の畳み込み層は 80 個。Conv ごとの判定は、層の `Metadata` に並ぶ ONNX ノード名から対応付けた（`scripts/layer_precision.py`）。
- 条件 4 は mAP では満たしたが、Percentile の AP50 は ORT 58.33 と TRT 57.63 で 0.70 の差がある（AP75 は 0.09）。原因は未調査。
- F（残り FP16）は E（残り FP32）とほぼ同じ速さだった。Sigmoid・Mul は Conv に融合され、FP32 のまま残る層が少ないためと考えられる（未確認）。

### 再現手順

```bash
M=~/models/yolox
python scripts/make_calib_set.py   # 512 枚を datasets/coco/train2017/ へ（一覧は data/coco_train2017_calib512.txt）
python scripts/export_onnx.py --ckpt $M/yolox_s.pth --output $M/yolox_s_op13.onnx --opset 13
python scripts/build_engine.py --onnx $M/yolox_s_op13.onnx --output $M/yolox_s_op13_fp32.engine --precision fp32
python scripts/build_engine.py --onnx $M/yolox_s_op13.onnx --output $M/yolox_s_op13_fp16.engine --precision fp16
for m in minmax entropy percentile; do
  python scripts/quantize_onnx.py --onnx $M/yolox_s_op13.onnx --output $M/yolox_s_int8_$m.onnx --method $m
  python scripts/build_engine.py --onnx $M/yolox_s_int8_$m.onnx --output $M/yolox_s_int8_$m.engine \
      --precision int8 --layer-info $M/yolox_s_int8_$m.layers.json
  python scripts/layer_precision.py --onnx $M/yolox_s_int8_$m.onnx --layers $M/yolox_s_int8_$m.layers.json
  python scripts/eval_coco.py --backend ort --onnx $M/yolox_s_int8_$m.onnx --label ort_$m --subset data/coco_val2017_subset500.txt
  python scripts/eval_coco.py --backend trt --engine $M/yolox_s_int8_$m.engine --label trt_$m
done
python scripts/build_engine.py --onnx $M/yolox_s_int8_percentile.onnx --output $M/yolox_s_int8fp16_percentile.engine \
    --precision int8-fp16 --layer-info $M/yolox_s_int8fp16_percentile.layers.json
python scripts/eval_coco.py --backend trt --engine $M/yolox_s_int8fp16_percentile.engine --label trt_int8fp16_percentile
```
