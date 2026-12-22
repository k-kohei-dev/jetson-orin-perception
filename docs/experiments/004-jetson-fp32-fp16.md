# 004: Jetson で FP32 / FP16 の評価を再現する

- 状態: 承認済み（2026-12-22、Python 環境と numpy への書き直しを含む）。実施中
- 作成日: 2026-12-22
- ブランチ: `exp/004-jetson-fp32-fp16`
- 前提: W4。PC の結果（W2、実験 003）を、本番の機器である Jetson Orin Nano Super で取り直す。カメラは使わない（CSI カメラは 2026-12-22 時点で認識されていないため。カメラは W8 で使う）。

## 問い

1. PC と同じ ONNX から Jetson で engine を作り直したとき、mAP は PC と同じになるか。
2. Jetson の推論の時間は、PC（RTX 4060）の何倍か。FP16 にしたときの速さの伸び（FP32 との比）は、PC と比べて大きいか小さいか。
3. 1 枚あたりの時間を段階（前処理・転送・推論・後処理）に分けると、Jetson では PC と比べて、どの段階の割合が増えるか。
4. Jetson で engine が使うメモリは、PC と比べてどうか。CPU と GPU がメモリを共有する（統合メモリ）ことで、測り方はどう変わるか。

対象外: INT8（W5 以降に Jetson で取り直す）、C++ の推論（W8）、カメラと ROS 2、PyTorch での推論。

## 比べるもの

| ID | 機器 | engine | 画像 |
|---|---|---|---|
| J32 | Jetson | FP32（Jetson で `yolox_s.onnx` から作る） | COCO val2017 全 5000 枚と、固定 500 枚 |
| J16 | Jetson | FP16（同上） | 同上 |
| P32 / P16 | PC | W2 の結果をそのまま使う（取り直さない） | 同上 |

- ONNX は W2 と同じ `yolox_s.onnx`（opset 11）。engine は機器ごとに作り直す（engine は作った GPU でしか使えないため）。
- 推論の時間は W2 と同じ測り方（20 枚の warmup のあと、1 枚ずつ `execute_async_v3` と同期）。全 5000 枚で 3 回測り、中央値と p99 を出す。
- 段階ごとの時間は、実験 003 の `scripts/stage_bench.py` を FP16 で 500 枚、3 回流す。
- 計測中は `tegrastats` を記録し、GPU のクロック・温度・メモリを残す。

## 計測の条件（電源とクロック）

- 電源モードは MAXN_SUPER（確認済み、変えない）。
- 計測の前に `sudo jetson_clocks` で CPU・GPU のクロックを最高に固定する。負荷に応じてクロックが上下すると、同じ処理でも時間がぶれるため。**sudo が要るので、本人が SSH で実行する**（再起動すると元に戻る）。
- ファンは jetson_clocks で最大になる。温度が上がってクロックが下がっていないかを、tegrastats で確かめる。

## Jetson の Python 環境（承認が要る）

Jetson には TensorRT 10.3（PC と同じ版）、numpy 1.21.5、OpenCV 4.5.4 の Python 版が入っている。pip、pycocotools、cuda-python、PyTorch はない。sudo を使わずに、次のように用意する。

1. `python3 -m venv --system-site-packages --without-pip` で venv を作り、JetPack の TensorRT・numpy・OpenCV をそのまま使う（python3.10-venv が入っていないので、pip は公式の `pip.pyz` で入れる）。
2. pip で入れるのは、PC の requirements にもある次の 5 つだけ: pycocotools、cuda-python（CUDA 12.6 に合う版）、tqdm、loguru、tabulate。版は `requirements-jetson.txt` に固定する。cuda-python が Jetson で動くかは未確認で、動かなければ止めて相談する。
3. PyTorch は入れない。今の評価コードは、YOLOX の部品（前処理・出力のデコード・NMS）を読み込むときに PyTorch も読み込んでしまう。そこで、評価に使う部品を numpy だけで書き直し（YOLOX、Apache-2.0 から写し、出典を書く）、PyTorch と YOLOX のソースがなくても動くようにする。PC では、書き直した部品が元の部品と同じ結果を出すことをテストで確かめる。
4. 置き場所は SSD（`/ssd/jop/`）。リポジトリ、COCO の val2017（約 0.9 GB、送付済み）、ONNX（送付済み）を置く。

## 先に書く予想（結果を見る前に、チャットで送る）

1. Jetson の FP16 の推論の時間は、PC（1 枚 1.9 ms）の何倍くらいか。
2. FP32 → FP16 で速くなる割合は、PC（約 2 倍）と比べて大きいか、小さいか、同じくらいか。その理由。
3. 段階ごとの時間の割合で、Jetson で PC より割合が増えるのはどの段階か（前処理・転送・推論・後処理）。その理由。
4. mAP は PC と同じになるか（完全に同じ ／ ごくわずかに違う ／ 目に見えて違う）。

### 本人の予想（2026-12-22、結果を見る前）

PC と Jetson のスペック比較（計算性能は FP32 で約 7 倍、INT8 で約 3.6 倍、メモリ帯域は約 2.7 倍）を見たうえでの予想。

1. 5 倍程度。FP16 の性能差は FP32 と INT8 の間で、メモリ帯域の影響もあるため。
2. 同じくらい。計算量の減り方は、どちらの機器でも同じため。
3. 推論。PC と Jetson で、計算の性能が最も大きく変わるため。
4. 完全に同じ（最初は「ごくわずかに違う」と答え、結果を見る前に訂正）。WSL2 でも Jetson と同等の環境でやっていたため。

## この数字を信用する条件

1. 書き直した numpy の部品で PC の評価を流すと、W2 の TensorRT FP16（500 枚で 40.34）を ± 0.01 で再現する（部品の書き直しで結果が変わっていないことの確認）。
2. J32 の mAP が、PC の FP32（全 5000 枚で 40.26）と ± 0.05 以内。
3. J16 の mAP が、PC の FP16（全 5000 枚で 40.25）と ± 0.1 以内。
4. 計測中、tegrastats で GPU のクロックが固定の値から下がっていない（温度による制限がない）。
5. 3 回の計測で、推論の時間の中央値のぶれが 5% 以内。
6. Python のテストがすべて PASS する（PC と Jetson の両方）。

## 結果の読み方

- 推論の時間の比は、GPU の計算性能の差（RTX 4060 と Orin Nano）とおおむね同じになるはず。大きく外れたら、engine の作り方（使える Tensor Core・メモリの帯域）の違いを疑う。
- Jetson の CPU は PC より遅いので、前処理・後処理の割合が増えれば、W8（C++）と W10（前処理の GPU 化）の意味が大きくなる。
- メモリは、Jetson では CPU と GPU が同じ 8 GB を使うので、`cudaMemGetInfo` の値がほかのプロセスの影響を受ける。tegrastats の RAM と合わせて読む。
- 条件 2・3 を満たさないときは、結果として扱わず、ONNX と engine の作り方の違いから調べる。
