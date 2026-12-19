# 002: 001 の INT8 の結果はどれだけ確かか（PC）

- 状態: PC での計測済み（計画を 2026-12-20 に一部修正。末尾の「計画の修正」と「結果」を参照）
- 作成日: 2026-12-19
- ブランチ: `exp/002-int8-robustness`
- 前提: [001](001-int8-ptq.md)。Percentile で mAP 40.26 → 39.75（−0.51）、MinMax 38.69、Entropy 39.05。

## 問い

1. キャリブレーション画像（512 枚）を別の画像に替えると、mAP はどれだけぶれるか。001 の手法の順位（Percentile > Entropy > MinMax）は変わらないか。
2. 001 で Entropy が Percentile に負けたのは、手法そのもののせいか、設定のせいか。001 の Entropy は ONNX Runtime の既定のままで、区間（ビン）が 128 個しかなく、値の範囲を左右非対称で数えていた（`CalibTensorRangeSymmetric` を渡していなかったため。MinMax も同じ。Percentile は既定で対称）。
   - 注記（2026-12-20）: この前提は誤りだった。ORT 1.24.4 の Entropy は元から 0 を中心とした対称なヒストグラムで数えており、`CalibTensorRangeSymmetric` は Entropy には効かない。問い 2 は「区間を 128 → 2048 に増やすと Percentile に追いつくか（D0 → H）」に絞る。末尾の「計画の修正」を参照。
3. 小さい物の精度（AP_S）も許容の判断に入れると、結論は変わるか。

対象外: 層ごとの感度分析と混合精度（003）、Jetson での計測、速さの比較。

## 比べるもの

001 と同じく、Conv 83 個の入力と重みだけを INT8 にし、残りの層は FP32。量子化の設定（重みはチャネルごと、入力は層ごと、どちらも対称、Q/DQ 形式）も 001 と同じ。

### その 1: キャリブレーション画像を替える

| ID | 手法 | 画像（train2017 から 512 枚） |
|---|---|---|
| C0 / D0 / E0 | MinMax / Entropy / Percentile | seed 0（001 の結果をそのまま使う） |
| C1 / D1 / E1 | 同上 | seed 1 |
| C2 / D2 / E2 | 同上 | seed 2 |

seed の違う画像の組どうしで、一部の画像が重なってもよい。

### その 2: Entropy の設定を変える（画像は seed 0）

| ID | 区間の数 | 範囲の数え方 |
|---|---|---|
| D0 | 128 | 非対称（001 のまま） |
| G（外した） | 128 | 対称 |
| H | 2048（INT8 側の区間は 128 のまま） | 対称 |

D0 → G で「対称にした効果」、G → H で「区間を増やした効果」を分けて読む。（2026-12-20 修正: G は D0 と同一の ONNX になったので比較から外し、D0 → H を「区間を増やした効果」として読む。）H は TensorRT 自身の Entropy キャリブレータ（2048 区間）に近い設定。

## そろえる条件

- 16 枚ずつ流して集計する（001 と同じ。`CalibStridedMinMax=16`）。
- 評価は val2017 の 5000 枚。mAP・AP50・AP75・AP_S を記録する。速さは記録だけして、比較には使わない。
- `quantize_static`（onnxruntime 1.24.4）は区間の数を渡せない（`num_bins` が extra_options から calibrator に渡らないことを確認済み）。H は `create_calibrator` を直接使って範囲を求め、001 と同じ設定で Q/DQ を入れる。新しい依存は追加しない。

## この実験の数字を信用する条件

1. seed 0 の Percentile をもう一度作り、5000 枚の mAP が 001 の 39.75 ± 0.05 になる。
2. 新しい engine すべてで、Conv 83 個のうち 83 個が INT8 で動いている。
3. G と H で、ONNX Runtime と TensorRT の mAP の差が 0.3 以内（500 枚）。（2026-12-20 変更: ONNX Runtime は CPU 実行を参照にする。対象は H。CUDA 実行との差は参考値として記録する。）
4. seed 1・2 の画像が val2017 と重ならない（テストで確認する）。
5. 既存と追加のテストがすべて PASS する。

## 結果の読み方

- ばらつき: 手法ごとに 3 回の mAP の「最大 − 最小」を出す。手法どうしの差がこのぶれより大きければ、順位は確かと読む。Percentile のぶれが 0.2 以内なら、001 の −0.51 は確かと読む。
- Entropy: H が Percentile（同じ seed 0）との差 0.1 以内まで上がれば、001 で負けた主な原因は設定（区間の数・対称）と読む。G と H の両方が低いままなら、この層の分布では手法そのものが不利と読む。
- 許容の目安（この実験から使う）: FP32 からの低下が mAP 1.0 以内、かつ AP_S 1.0 以内。区切りは作業を進めるための目安で、文献の基準値ではない。
- 003（混合精度）: 一番よい設定が 3 つの seed すべてで許容の目安に入れば、003 は省くか小さくする。入らなければ、AP_S の低下を主な対象にして 003 を行う。

## 想定しているリスク

- Entropy を 2048 区間にすると、キャリブレーションの時間とメモリが増える。16 枚ずつなら収まる見込み（未確認）。収まらない場合は止めて報告する。
- 対称にすると、SiLU の出力のように負の側がほとんどない値では、片側の目盛りが無駄になる。これは 001 の Percentile とも共通の条件。

## 作るもの

- seed 1・2 のキャリブレーション画像の一覧（`data/`）
- `scripts/quantize_onnx.py` に、対称の指定と、区間の数を変えた Entropy（`create_calibrator` を直接使う）を追加
- 条件 4 のテスト
- このファイルへの結果の追記と、README の比較表の更新

## メンテナーの予想（2026-12-20、実装前に記録）

1. キャリブレーション画像を替えると、mAP は 3 点くらい変わる可能性がある。
2. Entropy が負けた主な原因は、範囲を左右非対称で数えていたこと（G で大きく上がり、H での上がり幅は小さい）。
   - 注記（2026-12-20）: この予想の前提（001 の Entropy は非対称で数えていた）は誤りだった。予想の文は記録のまま残す。
3. 画像を替えると、手法の順位は 3 回とも同じにはならない可能性がある。

## 計画の修正（2026-12-20、メンテナー承認）

実装後、計測の途中で次の 2 点が分かり、作業を止めて判断を仰いだ。

1. **G は D0 と同じもの**: ORT 1.24.4 の `symmetric`（`CalibTensorRangeSymmetric`）は、Percentile の集計と閾値の計算にしか使われない。Entropy のヒストグラムは元から 0 を中心とした対称な範囲（`-threshold`〜`threshold`）で作られる。実際、G の ONNX の活性のスケール 67 個はすべて D0 と一致した。001 の Entropy は「非対称で数えて」いなかったので、問い 2 の前提が誤っていた。→ G を比較から外し、Entropy の問いを D0 → H（区間 128 → 2048）に絞る。
2. **条件 3 の参照が実行環境でぶれる**: H を ORT の CUDA 実行と TRT で比べると、差は 0.56 で基準を外れた。同じ ONNX でも ORT の CPU 実行と CUDA 実行で mAP が最大 0.39 違い、CPU 実行と TRT の差は 0.3 以内だった。FP32 の ONNX では CPU と CUDA が一致する（500 枚で 40.35）ので、違いは Q/DQ の扱いにあるとみている（原因は未確認）。→ 条件 3 の参照を ORT の CPU 実行に変え、001 の条件 4（C0・D0・E0）も CPU 実行で確かめ直す。CUDA 実行との差は参考値として記録する。

## 結果（PC、2026-12-20）

YOLOX-S、640x640、batch 1、RTX 4060（WSL2）、TensorRT 10.3.0、onnxruntime-gpu 1.24.4。どの構成も Conv 83 個の入力と重みだけを INT8 にし、残りの層は FP32。

### 数字を信用する条件

| # | 条件 | 結果 | 合否 |
|---|---|---|---|
| 1 | seed 0 の Percentile を作り直し、5000 枚で 39.75 ± 0.05 | 39.75 | 合格 |
| 2 | 新しい engine すべてで Conv 83 / 83 が INT8 | C1・C2・D1・D2・E1・E2・E0（作り直し）・H すべて 83 / 83（G も 83 / 83） | 合格 |
| 3 | H で ORT（CPU 実行）と TRT の mAP の差が 0.3 以内（500 枚） | 0.17 | 合格 |
| 4 | seed 1・2 の画像が val2017 と重ならない | `tests/test_calib_set.py` | 合格 |
| 5 | 既存と追加のテストがすべて PASS | 34 passed | 合格 |

条件 3（と 001 の条件 4 の確かめ直し）の内訳。500 枚の mAP。差は TRT との絶対値。

| ID | ORT CPU | ORT CUDA | TRT | CPU と TRT の差 | CUDA と TRT の差（参考） | CPU と CUDA の差（参考） |
|---|---|---|---|---|---|---|
| C0 | 38.56 | 38.74 | 38.50 | 0.06 | 0.24 | 0.18 |
| D0 | 38.50 | 38.44 | 38.68 | 0.18 | 0.24 | 0.06 |
| E0 | 39.37 | 39.57 | 39.53 | 0.16 | 0.04 | 0.20 |
| H | 39.90 | 39.51 | 40.07 | 0.17 | 0.56 | 0.39 |

E0 はこの実験で作り直した ONNX と engine。C0・D0 は 001 のもの。

### 精度（val2017 5000 枚）

| ID | 手法 | seed | mAP | AP50 | AP75 | AP_S | A からの低下（mAP / AP_S） |
|---|---|---|---|---|---|---|---|
| A | FP32（001） | - | 40.26 | 58.92 | 43.58 | 23.15 | - |
| C0 | MinMax | 0 | 38.69 | 57.59 | 41.90 | 21.12 | 1.57 / 2.03 |
| C1 | MinMax | 1 | 38.44 | 57.42 | 41.57 | 21.47 | 1.82 / 1.68 |
| C2 | MinMax | 2 | 38.81 | 57.69 | 42.06 | 21.86 | 1.45 / 1.29 |
| D0 | Entropy 128 区間 | 0 | 39.05 | 58.00 | 42.65 | 21.86 | 1.21 / 1.29 |
| D1 | Entropy 128 区間 | 1 | 38.86 | 57.71 | 42.15 | 21.82 | 1.40 / 1.33 |
| D2 | Entropy 128 区間 | 2 | 38.78 | 57.67 | 42.22 | 21.72 | 1.48 / 1.43 |
| E0 | Percentile 99.999 | 0 | 39.75 | 58.63 | 43.15 | 22.94 | 0.51 / 0.21 |
| E1 | Percentile 99.999 | 1 | 39.73 | 58.68 | 43.04 | 22.49 | 0.53 / 0.66 |
| E2 | Percentile 99.999 | 2 | 39.67 | 58.54 | 43.11 | 22.81 | 0.59 / 0.34 |
| H | Entropy 2048 区間 | 0 | 39.21 | 57.70 | 42.70 | 22.60 | 1.05 / 0.55 |

C0・D0 は 001 の結果をそのまま使った。E0 は作り直したもの（001 と同じ数字）。

### seed ごとのぶれ（3 回の最大 − 最小）

| 手法 | mAP（最小〜最大） | ぶれ（mAP） | AP_S（最小〜最大） | ぶれ（AP_S） |
|---|---|---|---|---|
| MinMax | 38.44〜38.81 | 0.37 | 21.12〜21.86 | 0.74 |
| Entropy | 38.78〜39.05 | 0.27 | 21.72〜21.86 | 0.14 |
| Percentile | 39.67〜39.75 | 0.08 | 22.49〜22.94 | 0.45 |

seed ごとの mAP の順位: seed 0 は Percentile > Entropy > MinMax、seed 1 は Percentile > Entropy > MinMax、seed 2 は Percentile > MinMax > Entropy。

### Entropy の区間数（seed 0）

| | mAP | AP50 | AP75 | AP_S |
|---|---|---|---|---|
| H − D0 | +0.16 | −0.30 | +0.05 | +0.74 |
| H − E0 | −0.54 | −0.93 | −0.45 | −0.34 |

### 実装上の判断と気づいたこと

- H は `create_calibrator` と `QDQQuantizer` を直接使って作った（`quantize_onnx.py --num-bins`）。同じ経路で 128 区間・非対称を作ると、001 の Entropy の ONNX とスケール（Q/DQ 300 個）もグラフも完全に一致したので、量子化の設定は 001 と同じと判断した。
- H のキャリブレーションは 329 秒（128 区間は約 255 秒）で、最大 RSS は約 6 GB。16 枚ずつで収まった。
- seed 0・1・2 の画像の組どうしの重なりは、0 と 1 で 3 枚、0 と 2 で 2 枚、1 と 2 で 1 枚。
- 推論の速さはレポートに残したが、比較には使わない（同じ構成でも平均 2.2〜4.8 ms とぶれた）。

### 再現手順

```bash
M=~/models/yolox; X=$M/exp002; S=data/coco_val2017_subset500.txt
for s in 1 2; do python scripts/make_calib_set.py --make-list --seed $s; done
for s in 0 1 2; do for m in minmax entropy percentile; do
  python scripts/quantize_onnx.py --onnx $M/yolox_s_op13.onnx --output $X/${m}_s$s.onnx --method $m --seed $s
  python scripts/build_engine.py --onnx $X/${m}_s$s.onnx --output $X/${m}_s$s.engine --precision int8 --layer-info $X/${m}_s$s.layers.json
  python scripts/layer_precision.py --onnx $X/${m}_s$s.onnx --layers $X/${m}_s$s.layers.json
  python scripts/eval_coco.py --backend trt --engine $X/${m}_s$s.engine --label ${m}_s$s
done; done
python scripts/quantize_onnx.py --onnx $M/yolox_s_op13.onnx --output $X/H.onnx --method entropy --symmetric-calib --num-bins 2048
python scripts/build_engine.py --onnx $X/H.onnx --output $X/H.engine --precision int8 --layer-info $X/H.layers.json
python scripts/eval_coco.py --backend trt --engine $X/H.engine --label H
python scripts/eval_coco.py --backend ort --ort-device cpu --onnx $X/H.onnx --label H_ort_cpu --subset $S
python scripts/eval_coco.py --backend trt --engine $X/H.engine --label H_trt --subset $S
```
