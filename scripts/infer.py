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
import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch
from cuda.bindings import runtime as cudart

import yolox_common as yc


def _ck(result):
    err = result[0]
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error: {err}")
    return result[1] if len(result) > 1 else None


def stats(samples_ms):
    a = np.asarray(samples_ms)
    return {
        "mean_ms": round(float(a.mean()), 3),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
        "iters": int(a.size),
    }


class TrtRunner:
    def __init__(self, engine_path):
        logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.stream = _ck(cudart.cudaStreamCreate())
        self.host, self.dev = {}, {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            self.host[name] = np.empty(shape, dtype=dtype)
            self.dev[name] = _ck(cudart.cudaMalloc(self.host[name].nbytes))
            self.ctx.set_tensor_address(name, self.dev[name])
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_name = name

    def _copy(self, dst, src, nbytes, kind):
        _ck(cudart.cudaMemcpyAsync(dst, src, nbytes, kind, self.stream))

    def execute(self):
        if not self.ctx.execute_async_v3(self.stream):
            raise RuntimeError("TensorRT execution failed")
        _ck(cudart.cudaStreamSynchronize(self.stream))

    def __call__(self, blob):
        h_in, h_out = self.host[self.input_name], self.host[self.output_name]
        np.copyto(h_in, blob)
        self._copy(self.dev[self.input_name], h_in.ctypes.data, h_in.nbytes,
                   cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
        self.execute()
        self._copy(h_out.ctypes.data, self.dev[self.output_name], h_out.nbytes,
                   cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
        _ck(cudart.cudaStreamSynchronize(self.stream))
        return h_out.copy()

    def bench(self, warmup, iters):
        for _ in range(warmup):
            self.execute()
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            self.execute()
            samples.append((time.perf_counter() - t0) * 1e3)
        return stats(samples)

    def close(self):
        for ptr in self.dev.values():
            _ck(cudart.cudaFree(ptr))
        _ck(cudart.cudaStreamDestroy(self.stream))


class TorchRunner:
    """FP32 PyTorch reference on CUDA (TF32 disabled)."""

    def __init__(self, ckpt, name="yolox-s"):
        from yolox.exp import get_exp

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = get_exp(None, name).get_model()
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model", state))
        model.head.decode_in_inference = False
        self.model = model.cuda().eval()
        self.x = None

    @torch.inference_mode()
    def __call__(self, blob):
        self.x = torch.from_numpy(blob).cuda()
        return self.model(self.x).float().cpu().numpy()

    @torch.inference_mode()
    def bench(self, warmup, iters):
        for _ in range(warmup):
            self.model(self.x)
        torch.cuda.synchronize()
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            self.model(self.x)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        return stats(samples)

    def close(self):
        pass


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
        dets = yc.postprocess(runner(blob), ratio, score_thr=args.score_thr, nms_thr=args.nms_thr)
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
