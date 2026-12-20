# 003: C++ で TensorRT の推論を動かし、Python と比べる（PC）

- 状態: PC での計測済み（結果は末尾）
- 作成日: 2026-12-21
- ブランチ: `exp/003-cpp-trt-runner`
- 前提: W8（C++ の推論ノード）の前倒し。推論の部分だけを先に C++ にし、ROS 2 への接続は W8 で行う。番号 003 は、もともと混合精度の予定だったが、[ADR 0001](../adr/0001-int8-calibration.md) で当面行わないことにしたので、この実験に使う。

## 問い

1. Python と同じ engine と同じ画像を使うと、C++ でも同じ出力・同じ mAP になるか。
2. 1 枚あたりの時間を「前処理・GPU への転送・推論・CPU への転送・後処理」に分けると、どこに一番時間がかかるか。Python と C++ で、その内訳はどう違うか。
3. TensorRT の C++ API のオブジェクト（runtime・engine・context）と GPU のメモリを、寿命を明示した形（RAII）で管理し、リークなしに動かせるか。

対象外: ROS 2 とカメラへの接続（W8）、前処理の GPU 化（W10）、Jetson での実行（W4 以降）、INT8 の engine。

## 比べるもの

| ID | 実行 | engine | 入力 |
|---|---|---|---|
| P | Python（既存の `scripts/` に段階ごとの計測を足す） | FP16（W2 と同じ ONNX から作る） | COCO val2017 の固定 500 枚（W2 と同じ） |
| C | C++（新規 `cpp/trt_runner/`） | P と同じ engine ファイル | 同上 |

- 段階: 前処理（リサイズ・余白・並べ替え・float 化）、GPU への転送、推論、CPU への転送、後処理（デコード・NMS）。画像ファイルの読み込みは含めない。
- 時間は、warmup の 20 枚のあと 500 枚を測り、段階ごとの中央値と p99 を出す。これを P と C で交互に 3 回ずつ行う（PC の速さのぶれを、P と C の差と区別するため）。
- C++ の後処理は CPU で行う。GPU の処理は TensorRT の推論だけなので、nvcc（CUDA Toolkit）は不要。

## ビルドに使うもの（2026-12-21 承認済み）

- TensorRT のライブラリ（`libnvinfer.so.10`）と CUDA ランタイムは、venv の pip パッケージに入っているものをそのまま使う。新しいランタイム依存は増えない。
- TensorRT の C++ のヘッダー（`NvInfer.h` など）は PC にない。NVIDIA の公開リポジトリ（GitHub の TensorRT、タグ v10.3.0、Apache-2.0）から `include/` だけをビルド時に取得する。リポジトリには入れない（`third_party/` を .gitignore に足す）。sudo は使わない。
- これで、W8 に予定していた「CUDA Toolkit と TensorRT の開発用パッケージを sudo で入れる」作業が要らなくなる見込み（Jetson は JetPack にヘッダーが入っている）。
- OpenCV は、WSL2 に入っている libopencv-dev（4.6）を使う。

## 設計（レビューの観点）

- runtime・engine・context は `std::unique_ptr` で持ち、作った順と逆の順（context → engine → runtime）に壊す。
- GPU のメモリは、`cudaFree` を呼ぶ deleter つきの `unique_ptr` で持つ。コピーは禁止し、ムーブだけ許す。
- エラーは、TensorRT と CUDA の戻り値をすべて確かめ、失敗したら例外で止める。

## 先に書く予想（結果を見る前に、チャットで送る）

1. C++ と Python の出力（8400 × 85）の差は、どのくらいか（完全に同じ ／ ごくわずかに違う ／ 目に見えて違う）。その理由。
2. Python で、1 枚あたりの時間が一番かかるのはどの段階か。
3. C++ にすると、推論以外の段階（前処理・後処理）は Python の何割くらいになるか（例: 9 割 ／ 5 割 ／ 1 割）。

### 本人の予想（2026-12-21、結果を見る前）

1. ごくわずかに違う。基本の計算は同じだが、途中の処理や使うライブラリが完全には同じでないため。
2. 推論。データのコピーは言語によらないが、推論は言語の影響を一番受けると考えるため。
3. 1 割くらい。

## この数字を信用する条件

1. P の mAP が、W2 の TensorRT FP16（500 枚で 40.34）を ± 0.05 で再現する。
2. C の mAP が、P と ± 0.05 以内。
3. 同じ前処理済みの入力を渡したとき、C と P の推論の出力が一致する（最大の差 1e-3 以内）。前処理の違いと推論の違いを分けて確かめるため。
4. C を AddressSanitizer（リークの検出を含む）つきでビルドして 500 枚を流し、エラーとリークが出ない（CUDA のドライバ内部の報告は除外し、除外したものを記録する）。
5. Python のテストがすべて PASS し、C++ の前処理と NMS の単体テスト（Python と同じ入力で同じ結果になるか）も PASS する。

## 結果の読み方

- 前処理・後処理が推論より長ければ、W10 の改善候補は「前処理の GPU 化」が有力。推論が一番長ければ、W10 では推論の設定（batch・精度など）を見る。
- C の推論の時間が P と同じくらいなら、TensorRT の推論そのものは言語に関係なく、C++ の利点は推論の前後にあると読む。
- 予想 1 で出力がずれた場合、条件 3（同じ入力での一致）と比べて、ずれが前処理（OpenCV の版の違いなど）から来たのか推論から来たのかを切り分ける。

## 結果（PC、2026-12-21）

RTX 4060（WSL2、画面表示と共有）、TensorRT 10.3.0、engine は W2 の FP16（`yolox_s_fp16.engine`、opset 11 の ONNX から作ったもの）。画像は `data/coco_val2017_subset500.txt` の 500 枚、warmup は先頭の 20 枚を同じ流れで 1 回ずつ。P と C を P → C の順で交互に 3 回ずつ流した。

### 数字を信用する条件

| # | 条件 | 結果 | 合否 |
|---|---|---|---|
| 1 | P の mAP が 40.34 ± 0.05 | 3 回とも 40.34 | 合格 |
| 2 | C の mAP が P と ± 0.05 以内 | 3 回とも 40.34（検出数も 23,699 で同じ） | 合格 |
| 3 | 同じ前処理済みの入力で、出力の最大の差が 1e-3 以内 | 500 枚で最大の差 0.0（完全に一致） | 合格 |
| 4 | ASan / LSan でエラーとリークが出ない | エラー 0、リーク 0（ドライバー内の 2 件を除外。下記） | 合格 |
| 5 | Python のテストと C++ の前処理・NMS の単体テストが PASS | pytest 38 passed、ctest 12 passed（ASan つきでも 12 passed） | 合格 |

条件 3 のついでに、C++ の前処理（OpenCV 4.6 の `imread` と `resize`）と Python の前処理（opencv-python 5.1）も 500 枚で比べた。値はすべて一致した（違う値 0 個）。

### 段階ごとの時間（1 枚あたり、ms）

中央値 / p99。3 回それぞれの値と、3 回の平均。

| 段階 | P 1 回目 | P 2 回目 | P 3 回目 | P 平均 | C 1 回目 | C 2 回目 | C 3 回目 | C 平均 | C / P（中央値の平均） |
|---|---|---|---|---|---|---|---|---|---|
| 前処理 | 0.79 / 1.32 | 0.66 / 1.12 | 0.72 / 1.12 | 0.72 / 1.19 | 1.16 / 1.48 | 0.59 / 1.05 | 0.57 / 0.89 | 0.77 / 1.14 | 1.07 |
| GPU への転送 | 0.55 / 0.81 | 0.57 / 0.70 | 0.54 / 0.72 | 0.55 / 0.74 | 0.50 / 0.62 | 0.49 / 0.56 | 0.50 / 0.58 | 0.50 / 0.59 | 0.90 |
| 推論 | 1.81 / 3.29 | 1.76 / 3.32 | 1.76 / 4.46 | 1.78 / 3.69 | 1.63 / 1.97 | 1.65 / 1.89 | 1.63 / 1.88 | 1.64 / 1.91 | 0.92 |
| CPU への転送 | 0.43 / 0.62 | 0.42 / 0.49 | 0.42 / 0.52 | 0.42 / 0.54 | 0.38 / 0.46 | 0.38 / 0.45 | 0.37 / 0.44 | 0.38 / 0.45 | 0.89 |
| 後処理 | 1.46 / 2.63 | 1.38 / 2.23 | 1.32 / 2.46 | 1.38 / 2.44 | 0.37 / 0.90 | 0.38 / 0.90 | 0.38 / 0.82 | 0.38 / 0.87 | 0.27 |
| 合計 | 5.18 / 7.10 | 5.03 / 7.39 | 4.99 / 7.74 | 5.07 / 7.41 | 4.09 / 5.34 | 3.55 / 4.55 | 3.52 / 4.19 | 3.72 / 4.69 | 0.73 |

合計は 1 枚ごとの 5 段階の和の中央値 / p99（段階ごとの中央値の和ではない）。

### 計測の条件と気づいたこと

- 時間の区切り: どちらも段階ごとに stream を同期してから時刻を取る。画像の読み込みは計測の前にすべて済ませる。COCO 形式への変換は含めない。
- 転送: P も C も、ページロックしていない通常のメモリから `cudaMemcpyAsync` する（P は NumPy 配列から直接）。
- C の前処理の 1 回目（1.16 ms）は 2・3 回目（約 0.58 ms）の 2 倍だった。動作確認で 1 回だけ流したときも 1.10 ms だった。原因は調べていない（推測: 最初の実行の OpenCV のスレッドやキャッシュ、CPU のクロック）。
- C の推論の p99 は 1.9 ms 前後で安定していた。P は 3.3〜4.5 ms とばらついた。推論の中身は同じ engine なので、差は Python 側の呼び出しの間に入る処理によるとみている（未確認）。
- ASan / LSan: CUDA を ASan 下で動かすには `ASAN_OPTIONS=protect_shadow_gap=0` が必要だった（ないと `cudaStreamCreate` が out of memory で失敗し、例外で止まった）。抑制ファイルなしで 500 枚を流すと、リークの報告は 2 件だけで、どちらも WSL2 の CUDA ドライバー（`/usr/lib/wsl/lib/libcuda.so.1`、`cuGetProcAddress_v2` の中の 260 バイトと 20 バイト）が確保したものだった。この 2 件だけを `cpp/trt_runner/lsan.supp`（`leak:libcuda.so.1`）で除外した。
- NMS の単体テスト: 残る箱・順番・クラス・スコアは完全一致を求める。座標だけは 2e-4 px までの差を許した。箱の大きさは `exp` で求めるが、NumPy の float32 の `exp`（SIMD 実装）は正しい丸めから最大 2 ulp ずれ、glibc の `expf` はほぼ正しく丸めるため（10 万個の入力で NumPy は 38,800 個、glibc は 67 個が正しい丸めと違った）。前処理の単体テストは完全一致で通っている。
- 後処理は torchvision の `batched_nms` の 2 つの経路（候補 1000 個以下は座標をずらして 1 回の NMS、1000 個より多いとクラスごとの NMS）をそのまま写した。単体テストの fixture は両方の経路を通る（候補 280 個と 1,411 個）。
- ビルドに使うもの（承認内容からの逸脱。2026-12-21 に本人が承認。PC だけの回避策で、crt/ がある環境（Jetson の JetPack など）では使われない）: pip の `nvidia-cuda-runtime-cu12`（CUDA 12.4）には、`cuda_runtime_api.h` が読み込む `crt/host_defines.h` などの `crt/` が入っていない。venv に torch の依存としてすでに入っている triton が、同じ CUDA 12.4 のヘッダーを `crt/` つきで持っている（`cuda_runtime_api.h` と `driver_types.h` はバイト単位で同一）。`crt/` だけをそこから使い、CMake で `CUDART_VERSION` が一致することを確かめている。新しく入れたものはない。
- RAII: runtime・engine・context は `TrtEngine` のメンバーの `unique_ptr` で、宣言の順（logger → runtime → engine → context → stream → バッファ）と逆に破棄される。GPU のメモリ（`DeviceBuffer`）と stream（`CudaStream`）は、`cudaFree` / `cudaStreamDestroy` を呼ぶ deleter つきの `unique_ptr` で持ち、コピーを禁止している。

### 再現手順

```bash
E=~/models/yolox/yolox_s_fp16.engine
cmake -S cpp/trt_runner -B cpp/trt_runner/build -DCMAKE_BUILD_TYPE=Release   # TensorRT のヘッダーを third_party/ に取得
cmake --build cpp/trt_runner/build -j && ctest --test-dir cpp/trt_runner/build
python scripts/stage_bench.py manifest
for r in 1 2 3; do
  python scripts/stage_bench.py run --engine $E --label P_run$r
  cpp/trt_runner/build/trt_runner --engine $E --manifest outputs/stages/manifest.txt --out-dir outputs/stages --label C_run$r
  python scripts/stage_bench.py score --label C_run$r
done
python scripts/stage_bench.py summary --labels P_run1 C_run1 P_run2 C_run2 P_run3 C_run3
# 条件 3（約 7 GB を書き出す）
python scripts/stage_bench.py dump-raw --engine $E
cpp/trt_runner/build/trt_runner --engine $E --raw-dir outputs/stages/raw
python scripts/stage_bench.py compare-raw
# 条件 4
cmake -S cpp/trt_runner -B cpp/trt_runner/build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTRT_RUNNER_SANITIZE=ON
cmake --build cpp/trt_runner/build-asan -j
ASAN_OPTIONS=protect_shadow_gap=0 LSAN_OPTIONS=suppressions=cpp/trt_runner/lsan.supp:print_suppressions=1 \
  cpp/trt_runner/build-asan/trt_runner --engine $E --manifest outputs/stages/manifest.txt --out-dir outputs/stages --label C_asan
```
