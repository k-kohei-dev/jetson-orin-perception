# AGENTS.md

Edge perception pipeline: IMX219 camera -> YOLOX -> TensorRT -> ROS 2 on Jetson Orin Nano Super (JetPack 6.2.1). See README.md for goals and roadmap.

## Commands

Python commands run in the PC venv (`. ~/venvs/trt/bin/activate && unset PYTHONPATH`).

- test: `python -m pytest -q tests` (CPU only; no GPU or dataset needed)
- test (C++): `cmake -S cpp/trt_runner -B cpp/trt_runner/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/trt_runner/build -j && ctest --test-dir cpp/trt_runner/build` (in the venv; the first configure fetches TensorRT headers into `third_party/`)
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

## Experiment workflow

- One experiment = one memo in `docs/experiments/NNN-*.md` (question, conditions, validity criteria) and one branch `exp/NNN-*`.
- Do not start implementing until the maintainer has approved the memo and recorded their predictions.
- Work may run ahead on branches by at most one roadmap phase. Merge to `main` only after the maintainer can explain the result.
- Stop and ask before: adding a dependency, using sudo, changing Jetson settings, or changing the memo's conditions or validity criteria. Also stop after the same failure happens twice.
- If any validity criterion fails, do not report the numbers as results; investigate first.
