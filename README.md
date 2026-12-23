# Jetson Orin Nano CSI Camera ROS 2 Node

A ROS 2 node that captures frames from a CSI camera (Raspberry Pi Camera V2 / Sony IMX219) on the NVIDIA Jetson Orin Nano and publishes them as `sensor_msgs/Image` messages. This serves as the perception input layer for an autonomous-driving-oriented edge AI pipeline.

## Goal

Take a camera-input perception pipeline all the way to deployment on an edge device (Jetson Orin Nano Super, JetPack 6.2.1), and optimize inference on it: quantization (FP16 / INT8 / mixed precision) and end-to-end latency.

### v1.0 definition of done (target: 2027-03)

1. Camera input (simulated or IMX219) -> YOLOX (object detection) -> ROS 2 publishing runs on the Jetson. The simulated camera replays recorded video on the same topic at a fixed frame rate, so runs are repeatable and need no camera hardware. Latency measured with it does not include sensor capture delay.
2. A comparison table of FP32 / FP16 / INT8 accuracy (mAP), latency, and memory usage, with a root-cause analysis of the INT8 accuracy drop and a data-backed decision on whether mixed precision is needed ([ADR 0001](docs/adr/0001-int8-calibration.md): not needed for now, since Percentile calibration stays within the tolerance).
3. A per-stage latency breakdown (capture -> acquire -> preprocess -> inference -> postprocess -> publish), with before/after numbers for at least one optimization.
4. Engine build through benchmarking is reproducible with a single command.
5. This README documents the architecture diagram, results, design decisions, and a log of what did not work.

### Policies

- YOLOX is the Megvii implementation (Apache-2.0). The Ultralytics implementation (AGPL-3.0) is not used.
- COCO images are not committed to this repository; they are downloaded by a script.

## Overview

This project implements the camera input stage of a real-time perception pipeline on the Jetson Orin Nano Super. It uses GStreamer with NVIDIA's hardware-accelerated `nvarguscamerasrc` to capture frames from the IMX219 CSI sensor, converts them to OpenCV format via `cv_bridge`, and publishes them on a ROS 2 topic at 30 FPS.

The node is designed as the foundation for downstream perception tasks such as object detection, depth estimation, and tracking in an autonomous driving context.

## Features

- Hardware-accelerated CSI camera capture via GStreamer (`nvarguscamerasrc`)
- Publishes `sensor_msgs/Image` on `/camera/image_raw` at 30 Hz
- GPU-to-CPU pipeline using NVIDIA Multimedia Memory (NVMM)
- Written in modern C++17 using `rclcpp`

## Hardware

- NVIDIA Jetson Orin Nano Super Developer Kit (8GB)
- Raspberry Pi Camera Module V2 (Sony IMX219, MIPI CSI-2)

## Software

- JetPack 6.2.1 (Jetson Linux 36.4.3)
- ROS 2 Humble
- OpenCV 4 (built with GStreamer support)
- cv_bridge

## Setup

### 1. Enable the IMX219 camera

The IMX219 requires Device Tree configuration via jetson-io:

\`\`\`bash
sudo /opt/nvidia/jetson-io/jetson-io.py
# Select the CSI connector configuration -> "Camera IMX219 Dual" -> Save and reboot
\`\`\`

Verify the camera is detected:

\`\`\`bash
ls /dev/video0
dmesg | grep imx219
\`\`\`

### 2. Build

\`\`\`bash
cd ~/ros2_ws
colcon build --packages-select camera_publisher
source install/setup.bash
\`\`\`

## Usage

Run the node:

\`\`\`bash
ros2 run camera_publisher camera_publisher
\`\`\`

In another terminal, verify the published topic:

\`\`\`bash
ros2 topic list
ros2 topic hz /camera/image_raw
\`\`\`

## Object detection on a PC (Phase 2)

YOLOX-S -> ONNX -> TensorRT, run on an x86_64 PC (RTX 4060, WSL2).

Set up the environment as described at the top of `requirements-pc.txt`, then:

```bash
unset PYTHONPATH   # keep a sourced ROS 2 environment out of the venv
M=~/models/yolox   # weights and engines live outside the repository
gh release download 0.1.1rc0 -R Megvii-BaseDetection/YOLOX -p yolox_s.pth -D $M

python scripts/export_onnx.py --ckpt $M/yolox_s.pth --output $M/yolox_s.onnx
python scripts/build_engine.py --onnx $M/yolox_s.onnx --output $M/yolox_s_fp32.engine --precision fp32
python scripts/build_engine.py --onnx $M/yolox_s.onnx --output $M/yolox_s_fp16.engine --precision fp16
python scripts/infer.py --image ~/src/YOLOX/assets/dog.jpg --ckpt $M/yolox_s.pth \
    --engine fp32=$M/yolox_s_fp32.engine --engine fp16=$M/yolox_s_fp16.engine --out-dir $M/outputs
```

`infer.py` prints detections and inference-only latency (mean / p50 / p99 over 100 runs after warmup) for each backend, compares each engine's detections with the PyTorch FP32 reference, and writes annotated images and a JSON report.

### COCO evaluation results (PC)

YOLOX-S, 640x640, batch 1, official weights (`yolox_s.pth`, release 0.1.1rc0).

**500-image subset** (`data/coco_val2017_subset500.txt`, seed 0):

| Backend | mAP | AP50 | Latency mean / p50 / p99 (ms) | Engine size | TRT device memory | Peak GPU memory increase |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 40.35 | 59.28 | 8.65 / 8.63 / 10.03 | - | (allocator peak 83.7 MiB) | 120 MiB |
| TensorRT FP32 | 40.35 | 59.28 | 3.85 / 3.84 / 4.24 | 49.2 MiB | 34.0 MiB | 96 MiB |
| TensorRT FP16 | 40.34 | 59.25 | 1.93 / 1.88 / 2.55 | 20.6 MiB | 15.3 MiB | 62 MiB |

**Full val2017 (5000 images)**, mAP / AP50 / AP small / medium / large:

| Backend | mAP | AP50 | AP_S | AP_M | AP_L |
|---|---|---|---|---|---|
| PyTorch FP32 | 40.26 | 58.92 | 23.15 | 44.62 | 53.92 |
| TensorRT FP32 | 40.26 | 58.92 | 23.15 | 44.62 | 53.92 |
| TensorRT FP16 | 40.25 | 58.91 | 23.13 | 44.60 | 53.93 |

**INT8 post-training quantization (experiment 001)**, full val2017, TensorRT engines rebuilt from an opset 13 ONNX. INT8 rows quantize the inputs and weights of all 83 Conv layers (Q/DQ ONNX from `onnxruntime.quantization.quantize_static`, symmetric, per-channel weights, 512 COCO train2017 calibration images); the engine inspector confirms 83/83 Conv run in INT8. Details and validity checks: [docs/experiments/001-int8-ptq.md](docs/experiments/001-int8-ptq.md).

| Config | mAP | AP50 | AP75 | Latency mean / p99 (ms) | Engine size |
|---|---|---|---|---|---|
| FP32 | 40.26 | 58.92 | 43.58 | 4.01 / 4.46 | 49.6 MiB |
| FP16 | 40.26 | 58.91 | 43.65 | 2.73 / 3.52 | 20.5 MiB |
| INT8 MinMax, rest FP32 | 38.69 | 57.59 | 41.90 | 2.32 / 3.82 | 12.0 MiB |
| INT8 Entropy, rest FP32 | 39.05 | 58.00 | 42.65 | 2.21 / 3.35 | 12.0 MiB |
| INT8 Percentile 99.999, rest FP32 | 39.75 | 58.63 | 43.15 | 2.30 / 3.80 | 11.5 MiB |
| INT8 Percentile 99.999, rest FP16 | 39.66 | 58.56 | 43.05 | 2.33 / 3.71 | 12.1 MiB |

Latency here is for reference only (same GPU-sharing caveat as above); speed conclusions will come from the Jetson.

**Robustness of the INT8 results (experiment 002)**, full val2017. Each calibration method was run with three different 512-image calibration sets (train2017, seeds 0, 1 and 2); the spread is max - min over the three seeds. All engines run 83/83 Conv in INT8. Details: [docs/experiments/002-int8-robustness.md](docs/experiments/002-int8-robustness.md).

| Calibration | mAP (seed 0 / 1 / 2) | Spread | AP_S (seed 0 / 1 / 2) | Spread |
|---|---|---|---|---|
| MinMax | 38.69 / 38.44 / 38.81 | 0.37 | 21.12 / 21.47 / 21.86 | 0.74 |
| Entropy, 128 bins | 39.05 / 38.86 / 38.78 | 0.27 | 21.86 / 21.82 / 21.72 | 0.14 |
| Percentile 99.999 | 39.75 / 39.73 / 39.67 | 0.08 | 22.94 / 22.49 / 22.81 | 0.45 |
| Entropy, 2048 bins | 39.21 (seed 0) | - | 22.60 (seed 0) | - |

FP32 reference: mAP 40.26, AP_S 23.15. ONNX Runtime with symmetric range collection gives the same Entropy model as the default, because ORT 1.24.4 already builds Entropy histograms symmetric around zero. The Q/DQ models are checked against ONNX Runtime on CPU; its CUDA execution provider differs from the CPU result by up to 0.39 mAP for the same model.

The official YOLOX `tools/eval.py` gives 40.3 mAP for the same weights in this environment, matching `eval_coco.py`. The published figure is 40.5; the 0.2-point gap is not yet explained.

Conditions:

- GPU: GeForce RTX 4060 8 GB under WSL2, shared with the desktop display; TensorRT 10.3.0, PyTorch 2.6.0 (cu124).
- Accuracy follows the official YOLOX evaluation: letterbox to 640x640 (pad 114, BGR, no normalization; `ValTransform(legacy=False)`), `test_conf` 0.01, class-aware NMS 0.65, pycocotools bbox AP.
- Latency is inference only: one `execute_async_v3` + stream sync (TensorRT) or one forward + `torch.cuda.synchronize` (PyTorch), per image over the evaluated set after 20 warmup runs. Pre/post-processing and host<->device copies are excluded. Numbers vary by roughly 10-30% between runs because the GPU also drives the display.
- PyTorch and TensorRT FP32 run with TF32 disabled.
- TRT device memory: `ICudaEngine.device_memory_size_v2` (activation/scratch memory for one execution context; weights not included).
- Peak GPU memory increase: device-wide used memory (`cudaMemGetInfo`) sampled every 50 images, minus a baseline taken after CUDA context creation. It includes weights, activations, I/O buffers and allocator overhead, and can be disturbed by other processes.

### Reproducing the evaluation

```bash
python scripts/download_coco.py   # ~1 GB into datasets/coco/ (git-ignored); skips files already present
S=data/coco_val2017_subset500.txt
python scripts/eval_coco.py --backend pytorch --ckpt $M/yolox_s.pth --label pytorch_fp32 --subset $S
python scripts/eval_coco.py --backend trt --engine $M/yolox_s_fp32.engine --label trt_fp32 --subset $S
python scripts/eval_coco.py --backend trt --engine $M/yolox_s_fp16.engine --label trt_fp16 --subset $S
```

Drop `--subset` to evaluate all 5000 images. Reports and COCO-format detections are written to `outputs/eval/`. `python scripts/download_coco.py --make-subset` regenerates the subset list.

### C++ TensorRT runner vs Python, per stage (experiment 003)

`cpp/trt_runner` runs the same FP16 engine from C++ (RAII ownership of the TensorRT runtime/engine/context, device memory and stream; CPU pre/post-processing mirroring the Python code). On the 500-image subset both give mAP 40.34 with identical detections, and for identical preprocessed inputs the raw outputs match exactly. The 500-image run is clean under AddressSanitizer/LeakSanitizer apart from two allocations inside the WSL2 CUDA driver, which are suppressed in `cpp/trt_runner/lsan.supp`.

Per-image time in ms, median / p99, averaged over three alternating runs of each (image decoding excluded; each stage ends with a stream sync; pageable host memory for both):

| Stage | Python | C++ |
|---|---|---|
| Preprocess (letterbox, CHW float) | 0.72 / 1.19 | 0.77 / 1.14 |
| Host -> device | 0.55 / 0.74 | 0.50 / 0.59 |
| Inference | 1.78 / 3.69 | 1.64 / 1.91 |
| Device -> host | 0.42 / 0.54 | 0.38 / 0.45 |
| Postprocess (decode, NMS) | 1.38 / 2.44 | 0.38 / 0.87 |
| Total | 5.07 / 7.41 | 3.72 / 4.69 |

The C++ preprocessing median was 1.16 ms in the first run and about 0.58 ms in the other two; the cause has not been investigated. Details and reproduction: [docs/experiments/003-cpp-trt-runner.md](docs/experiments/003-cpp-trt-runner.md).

```bash
cmake -S cpp/trt_runner -B cpp/trt_runner/build -DCMAKE_BUILD_TYPE=Release   # in the venv; fetches TensorRT v10.3.0 headers into third_party/
cmake --build cpp/trt_runner/build -j && ctest --test-dir cpp/trt_runner/build
```

### Jetson Orin Nano Super: FP32 / FP16 (experiment 004)

The same ONNX, with engines rebuilt on the Jetson (L4T R36.4.7, TensorRT 10.3.0, MAXN_SUPER, clocks fixed with `jetson_clocks`: GPU 1020 MHz, CPU 1728 MHz). Full val2017; Jetson latency is the median over three runs.

| Precision | mAP Jetson / PC | Inference p50 Jetson / PC (ms) | Jetson / PC |
|---|---|---|---|
| FP32 | 40.26 / 40.26 | 25.5 / 3.84 | 6.6x |
| FP16 | 40.26 / 40.25 | 6.33 / 1.88 | 3.4x |

FP16 is about 4x faster than FP32 on the Jetson, against about 2x on the PC. PC latencies are the 500-image values above, measured on a GPU shared with the display, so treat the ratios as approximate.

Per-image time in ms, FP16, 500 images, median / p99, averaged over three runs (Python, NumPy post-processing on both, image decoding excluded):

| Stage | PC | Jetson |
|---|---|---|
| Preprocess | 0.62 / 0.98 | 1.50 / 2.37 |
| Host -> device | 0.55 / 0.70 | 0.73 / 0.79 |
| Inference | 1.69 / 2.07 | 6.29 / 6.33 |
| Device -> host | 0.41 / 0.50 | 0.52 / 0.56 |
| Postprocess (decode, NMS) | 1.41 / 5.17 | 6.19 / 21.07 |
| Total | 4.78 / 8.57 | 15.36 / 30.24 |

Python post-processing takes as long as inference on the Jetson. The evaluation runs there without PyTorch (`requirements-jetson.txt`). Details, validity checks and reproduction: [docs/experiments/004-jetson-fp32-fp16.md](docs/experiments/004-jetson-fp32-fp16.md).

### Jetson Orin Nano Super: INT8 (experiment 005)

The Percentile INT8 model from experiment 001 (83/83 Conv in INT8), with engines built on the Jetson under the same fixed-clock conditions as experiment 004. Full val2017, median inference latency over three alternating runs; the total is the per-image median over 500 images with Python pre/post-processing.

| Config | mAP | AP_S | Inference p50 (ms) | Total (ms) | TRT device memory |
|---|---|---|---|---|---|
| FP32 (experiment 004) | 40.26 | 23.15 | 25.5 | - | 35.6 MB |
| FP16 | 40.25 | 23.11 | 6.36 | 15.45 | 13.7 MB |
| INT8, rest FP32 | 39.75 | 22.94 | 5.44 | 14.43 | 10.9 MB |
| INT8, rest FP16 | 39.76 | 22.63 | 5.15 | 14.29 | 10.6 MB |

INT8 cuts inference time by 14-19% relative to FP16 for a 0.5-point mAP drop, far from the 2x suggested by peak compute figures. End to end the gain is about 7%, because Python post-processing (about 6.2 ms) is unchanged. Details: [docs/experiments/005-jetson-int8.md](docs/experiments/005-jetson-int8.md).

### Jetson Orin Nano Super: C++ runner vs Python (experiment 006)

Same INT8 engine (non-quantized layers in FP32) and the same 500 images, three alternating runs each, clocks fixed. Median / p99 in ms, averaged over the runs:

| Stage | Python | C++ | C++ / Python |
|---|---|---|---|
| Preprocess | 1.49 / 2.47 | 0.76 / 1.49 | 0.51 |
| Host to device | 0.73 / 0.79 | 0.61 / 0.67 | 0.84 |
| Inference | 5.43 / 5.47 | 5.12 / 5.39 | 0.94 |
| Device to host | 0.52 / 0.56 | 0.47 / 0.50 | 0.90 |
| Postprocess | 6.15 / 20.20 | 0.84 / 1.59 | 0.14 |
| **Total** | **14.46 / 28.66** | **7.92 / 9.21** | **0.55** |

Total time drops by 45% at the same mAP (39.53 on this subset). Raw network outputs are bit-identical; one of 23,345 detections differs because g++ on aarch64 fuses multiply-add, which moves a box across the NMS threshold. Image decoding and camera capture are not included. Details: [docs/experiments/006-jetson-cpp-runner.md](docs/experiments/006-jetson-cpp-runner.md).

## Architecture

\`\`\`
IMX219 sensor
  -> GStreamer (nvarguscamerasrc, NVMM)
  -> cv::VideoCapture (OpenCV)
  -> cv_bridge (cv::Mat -> sensor_msgs/Image)
  -> ROS 2 publisher (/camera/image_raw)
\`\`\`

## Roadmap

- [x] Phase 1: CSI camera capture and ROS 2 publishing
- [ ] Phase 2: YOLOX-S -> ONNX -> TensorRT FP16 on a PC (RTX 4060); evaluate FP32 / FP16 mAP and latency on a COCO val subset
- [ ] Phase 3: Reproduce on the Jetson; INT8 PTQ (calibration); mixed precision deferred by [ADR 0001](docs/adr/0001-int8-calibration.md) unless the Jetson drop exceeds 1.0 point
- [ ] Phase 4: C++ TensorRT inference node connected to the camera topic (simulated camera first, IMX219 optional); per-stage latency measurement and optimization (GPU preprocessing, fewer copies, etc.)
- [ ] Phase 5: Single-command reproduction, documentation, and demo

## License

Apache-2.0
