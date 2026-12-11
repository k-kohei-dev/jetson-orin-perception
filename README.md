# Jetson Orin Nano CSI Camera ROS 2 Node

A ROS 2 node that captures frames from a CSI camera (Raspberry Pi Camera V2 / Sony IMX219) on the NVIDIA Jetson Orin Nano and publishes them as `sensor_msgs/Image` messages. This serves as the perception input layer for an autonomous-driving-oriented edge AI pipeline.

## Goal

Take a camera-input perception pipeline all the way to deployment on an edge device (Jetson Orin Nano Super, JetPack 6.2.1), and optimize inference on it: quantization (FP16 / INT8 / mixed precision) and end-to-end latency.

### v1.0 definition of done (target: 2027-03)

1. IMX219 -> YOLOX (object detection) -> ROS 2 publishing runs on the Jetson.
2. A comparison table of FP32 / FP16 / INT8 accuracy (mAP), latency, and memory usage, with a root-cause analysis of the INT8 accuracy drop and the results of a mixed-precision fix.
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
- [ ] Phase 3: Reproduce on the Jetson; INT8 PTQ (calibration), per-layer sensitivity analysis, mixed precision
- [ ] Phase 4: C++ TensorRT inference node connected to the existing camera publisher; per-stage latency measurement and optimization (GPU preprocessing, fewer copies, etc.)
- [ ] Phase 5: Single-command reproduction, documentation, and demo

## License

Apache-2.0
