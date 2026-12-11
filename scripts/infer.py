"""Run YOLOX-S on one image with PyTorch and/or TensorRT engines.

For each backend: detections (class, score, box) as JSON, an annotated image,
and inference-only latency (device buffers pre-allocated; pre/post-processing
and host<->device copies excluded). The first backend is the reference for the
detection-agreement check.

Example:
  python scripts/infer.py --image assets/dog.jpg --ckpt yolox_s.pth \
      --engine fp32=yolox_s_fp32.engine --engine fp16=yolox_s_fp16.engine
"""

import argparse
import json
from pathlib import Path

import cv2
import tensorrt as trt
import torch

import yolox_common as yc
from runners import TorchRunner, TrtRunner


def compare(ref, other, iou_thr=0.5):
    """Greedy same-class IoU matching of `other` against `ref`."""
    used, matches = set(), []
    for r in ref:
        best, best_iou = None, 0.0
        for j, o in enumerate(other):
            if j in used or o["class_id"] != r["class_id"]:
                continue
            v = yc.iou(r["box"], o["box"])
            if v > best_iou:
                best, best_iou = j, v
        if best is not None and best_iou >= iou_thr:
            used.add(best)
            matches.append((best_iou, abs(r["score"] - other[best]["score"])))
    return {
        "ref_count": len(ref),
        "count": len(other),
        "matched": len(matches),
        "min_iou": round(min((m[0] for m in matches), default=0.0), 4),
        "max_score_diff": round(max((m[1] for m in matches), default=0.0), 4),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--ckpt", type=Path, help="YOLOX .pth for the PyTorch FP32 reference")
    p.add_argument("--engine", action="append", default=[], metavar="LABEL=PATH")
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument("--nms-thr", type=float, default=0.45)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    args = p.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"cannot read image: {args.image}")
    blob, ratio = yc.preprocess(img)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    backends = []
    if args.ckpt:
        backends.append(("pytorch_fp32", lambda: TorchRunner(args.ckpt)))
    for spec in args.engine:
        label, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--engine expects LABEL=PATH, got {spec!r}")
        backends.append((f"trt_{label}", lambda path=path: TrtRunner(path)))
    if not backends:
        raise SystemExit("give --ckpt and/or --engine")

    report = {"image": str(args.image), "gpu": torch.cuda.get_device_name(0),
              "tensorrt": trt.__version__, "torch": torch.__version__, "backends": {}}
    ref = None
    for label, make in backends:
        runner = make()
        raw, _ = runner.infer(blob)
        dets = yc.postprocess(raw, ratio, score_thr=args.score_thr, nms_thr=args.nms_thr)
        latency = runner.bench(args.warmup, args.iters)
        runner.close()
        yc.draw(img, dets, args.out_dir / f"{args.image.stem}_{label}.jpg")
        entry = {"latency": latency, "detections": dets}
        if ref is None:
            ref = dets
        else:
            entry["vs_reference"] = compare(ref, dets)
        report["backends"][label] = entry
        print(f"[{label}] {latency}")
        for d in dets:
            box = ", ".join(f"{v:.1f}" for v in d["box"])
            print(f"   {d['class']:<12} {d['score']:.3f}  [{box}]")
        if "vs_reference" in entry:
            print(f"   vs {backends[0][0]}: {entry['vs_reference']}")

    out = args.out_dir / f"{args.image.stem}_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
