# AGENTS.md

Edge perception pipeline: IMX219 camera -> YOLOX -> TensorRT -> ROS 2 on Jetson Orin Nano Super (JetPack 6.2.1). See README.md for goals and roadmap.

## Commands

Python commands run in the PC venv (`. ~/venvs/trt/bin/activate && unset PYTHONPATH`).

- test: `python -m pytest -q tests` (CPU only; no GPU or dataset needed)
- typecheck: none
- lint: `python -m py_compile scripts/*.py tests/*.py`
- preview: `python scripts/infer.py --image ~/src/YOLOX/assets/dog.jpg --ckpt ~/models/yolox/yolox_s.pth --engine fp16=~/models/yolox/yolox_s_fp16.engine --out-dir ~/models/yolox/outputs`
- release: none (push to `main`)
- build (Jetson): `colcon build --packages-select camera_publisher` in `~/ros2_ws`

## Rules

- Public repository: no personal information, only technical content.
- YOLOX is the Megvii implementation (Apache-2.0). Do not use the Ultralytics implementation (AGPL-3.0).
- Never commit weights, ONNX files, engines, datasets or generated images.
- Keep TensorRT at 10.3.x on the PC to match JetPack 6.2.1; share ONNX, rebuild engines per device.
