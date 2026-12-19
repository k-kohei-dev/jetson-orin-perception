"""Evaluate YOLOX-S on COCO val2017 (full set or a fixed subset).

Matches the official YOLOX evaluation: ValTransform (legacy=False, i.e.
letterbox to 640x640 with 114 padding, BGR, no normalization), batch 1,
test_conf 0.01, class-aware NMS 0.65, pycocotools bbox AP.

Reports:
  - mAP@[.50:.95], AP50, AP75, AP small/medium/large
  - inference-only latency per image (mean / p50 / p99, after warmup)
  - GPU memory: backend figures (TRT engine device memory, or PyTorch allocator
    peak) and the peak device-wide used-memory increase over a baseline taken
    after CUDA init (cudaMemGetInfo; includes other processes, e.g. the display)

Examples:
  python scripts/eval_coco.py --backend pytorch --ckpt yolox_s.pth --label pytorch_fp32
  python scripts/eval_coco.py --backend trt --engine yolox_s_fp16.engine --label trt_fp16 \
      --subset data/coco_val2017_subset500.txt
  python scripts/eval_coco.py --backend ort --onnx yolox_s_int8_minmax.onnx --label ort_int8_minmax
"""

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
from cuda.bindings import runtime as cudart
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import yolox_common as yc
from runners import _ck, device_used_bytes, stats

REPO = Path(__file__).resolve().parent.parent
METRIC_NAMES = ["mAP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]


def read_subset(path):
    ids = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(int(line))
    return ids


def coco_metrics(coco_gt, results, img_ids):
    if not results:
        return {k: 0.0 for k in METRIC_NAMES}
    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.params.imgIds = img_ids
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    print(buf.getvalue())
    return {k: round(float(v), 4) for k, v in zip(METRIC_NAMES, ev.stats[:6])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["pytorch", "trt", "ort"], required=True)
    p.add_argument("--ckpt", type=Path, help="YOLOX .pth (pytorch backend)")
    p.add_argument("--engine", type=Path, help="TensorRT engine (trt backend)")
    p.add_argument("--onnx", type=Path, help="ONNX model (ort backend)")
    p.add_argument("--ort-device", choices=["cuda", "cpu"], default="cuda",
                   help="ort backend execution provider (cpu: CPUExecutionProvider only)")
    p.add_argument("--label", required=True, help="name used for output files, e.g. trt_fp16")
    p.add_argument("--coco-root", type=Path, default=REPO / "datasets" / "coco")
    p.add_argument("--subset", type=Path, help="image id list; default: all 5000 val2017 images")
    p.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "eval")
    p.add_argument("--conf", type=float, default=0.01)
    p.add_argument("--nms", type=float, default=0.65)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--limit", type=int, help="evaluate only the first N images (smoke test)")
    args = p.parse_args()

    if args.backend == "pytorch" and not args.ckpt:
        p.error("--ckpt is required for --backend pytorch")
    if args.backend == "trt" and not args.engine:
        p.error("--engine is required for --backend trt")
    if args.backend == "ort" and not args.onnx:
        p.error("--onnx is required for --backend ort")

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(args.coco_root / "annotations" / "instances_val2017.json"))
    class_ids = sorted(coco_gt.getCatIds())
    img_ids = read_subset(args.subset) if args.subset else sorted(coco_gt.getImgIds())
    if args.limit:
        img_ids = img_ids[: args.limit]
    missing = [i for i in img_ids if i not in coco_gt.imgs]
    if missing:
        raise SystemExit(f"{len(missing)} subset ids not in annotations, e.g. {missing[:3]}")

    _ck(cudart.cudaFree(0))  # create the CUDA context before the baseline
    baseline = device_used_bytes()
    if args.backend == "pytorch":
        from runners import TorchRunner
        runner = TorchRunner(args.ckpt)
    elif args.backend == "ort":
        from runners import OrtRunner
        providers = ("CPUExecutionProvider",) if args.ort_device == "cpu" else (
            "CUDAExecutionProvider", "CPUExecutionProvider")
        runner = OrtRunner(args.onnx, providers)
    else:
        from runners import TrtRunner
        runner = TrtRunner(args.engine)
    peak = device_used_bytes()

    img_dir = args.coco_root / "val2017"

    def load(img_id):
        path = img_dir / coco_gt.imgs[img_id]["file_name"]
        img = cv2.imread(str(path))
        if img is None:
            raise SystemExit(f"cannot read image: {path}")
        return yc.preprocess(img)

    blob, _ = load(img_ids[0])
    for _ in range(args.warmup):
        runner.infer(blob)

    results, infer_ms = [], []
    t_start = time.perf_counter()
    for n, img_id in enumerate(img_ids, 1):
        blob, ratio = load(img_id)
        raw, ms = runner.infer(blob)
        infer_ms.append(ms)
        dets = yc.eval_postprocess(raw, args.conf, args.nms)
        results.extend(yc.to_coco(dets, ratio, img_id, class_ids))
        if n % 50 == 0 or n == len(img_ids):
            peak = max(peak, device_used_bytes())
        if n % 500 == 0:
            print(f"  {n}/{len(img_ids)} images", flush=True)
    wall_s = time.perf_counter() - t_start
    memory = runner.memory_info()
    runner.close()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.label}_detections.json").write_text(json.dumps(results))
    metrics = coco_metrics(coco_gt, results, img_ids)
    memory["peak_device_used_increase_bytes"] = int(peak - baseline)
    report = {
        "label": args.label,
        "backend": args.backend,
        "model": str(args.engine or args.onnx or args.ckpt),
        "subset": str(args.subset) if args.subset else "val2017 (all)",
        "num_images": len(img_ids),
        "conf_thre": args.conf,
        "nms_thre": args.nms,
        "metrics": metrics,
        "latency": stats(infer_ms),
        "memory": memory,
        "wall_seconds": round(wall_s, 1),
    }
    if args.engine:
        report["engine_bytes"] = args.engine.stat().st_size
    out = args.out_dir / f"{args.label}_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("label", "num_images", "metrics", "latency", "memory")}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
