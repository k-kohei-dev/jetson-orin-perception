"""Insert Q/DQ nodes into the YOLOX-S ONNX model (post-training INT8, experiment 001).

Uses onnxruntime.quantization.quantize_static (QDQ format) so TensorRT can
build an explicitly quantized engine from the result:

  - only Conv is quantized: its activation input (per tensor) and its weight
    (per output channel); Conv outputs and all other ops stay in float
  - symmetric scales (zero point 0) for activations and weights; bias in float
  - calibration on the fixed COCO train2017 list (scripts/make_calib_set.py),
    preprocessed with the same function as the evaluation

ORT keeps every calibrated tensor of every image in memory before building
histograms (~246 MiB per 640x640 image here), so images are fed in strides
(extra option CalibStridedMinMax, which applies to all calibrators): for
MinMax the result is identical, for Entropy/Percentile the histograms are
merged stride by stride.

  python scripts/quantize_onnx.py --onnx yolox_s_op13.onnx --output yolox_s_int8_minmax.onnx --method minmax
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

import yolox_common as yc
from make_calib_set import DEFAULT_LIST, VAL_IDS, read_ids

REPO = Path(__file__).resolve().parent.parent
METHODS = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
}
PERCENTILE = 99.999


def quant_options(method):
    """quantize_static keyword arguments shared by every calibration method."""
    extra = {
        "ActivationSymmetric": True,
        "WeightSymmetric": True,
        "AddQDQPairToWeight": True,  # keep float weights + Q/DQ so TensorRT sees per-channel scales
        "QuantizeBias": False,
        "OpTypesToExcludeOutputQuantization": ["Conv"],
    }
    if method == "percentile":
        extra["CalibPercentile"] = PERCENTILE
    return {
        "quant_format": QuantFormat.QDQ,
        "op_types_to_quantize": ["Conv"],
        "per_channel": True,
        "activation_type": QuantType.QInt8,
        "weight_type": QuantType.QInt8,
        "calibrate_method": METHODS[method],
        "extra_options": extra,
    }


class CocoCalibReader(CalibrationDataReader):
    """Feeds preprocessed calibration images; supports ORT's strided calibration."""

    def __init__(self, paths, input_name):
        self.paths = list(paths)
        self.input_name = input_name
        self.set_range(0, len(self.paths))

    def __len__(self):
        return len(self.paths)

    def set_range(self, start_index, end_index):
        self._it = iter(self.paths[start_index:end_index])

    def get_next(self):
        path = next(self._it, None)
        if path is None:
            return None
        img = cv2.imread(str(path))
        if img is None:
            raise RuntimeError(f"cannot read image: {path}")
        blob, _ = yc.preprocess(img)
        return {self.input_name: np.ascontiguousarray(blob)}


def calib_paths(list_path, img_dir):
    ids = read_ids(list_path)
    overlap = set(ids) & set(read_ids(VAL_IDS))
    if overlap:
        raise SystemExit(f"calibration ids overlap val2017: {sorted(overlap)[:5]}")
    paths = [img_dir / f"{i:012d}.jpg" for i in ids]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} calibration images missing (run scripts/make_calib_set.py)")
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True, type=Path, help="float ONNX, opset >= 13")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--method", choices=sorted(METHODS), required=True)
    p.add_argument("--calib-list", type=Path, default=DEFAULT_LIST)
    p.add_argument("--calib-dir", type=Path, default=REPO / "datasets" / "coco" / "train2017")
    p.add_argument("--stride", type=int, default=16, help="images per calibration pass (memory bound)")
    p.add_argument("--providers", default="CUDAExecutionProvider,CPUExecutionProvider")
    args = p.parse_args()

    model = onnx.load(str(args.onnx))
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    if opset < 13:
        raise SystemExit(f"per-channel Q/DQ needs opset >= 13, got {opset}")
    paths = calib_paths(args.calib_list, args.calib_dir)
    reader = CocoCalibReader(paths, model.graph.input[0].name)

    opts = quant_options(args.method)
    opts["extra_options"]["CalibStridedMinMax"] = args.stride
    args.output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    quantize_static(str(args.onnx), str(args.output), reader,
                    calibration_providers=args.providers.split(","), **opts)
    seconds = time.perf_counter() - t0

    q = onnx.load(str(args.output))
    counts = {op: sum(n.op_type == op for n in q.graph.node) for op in ("Conv", "QuantizeLinear", "DequantizeLinear")}
    meta = {
        "onnx": str(args.onnx),
        "output": str(args.output),
        "method": args.method,
        "percentile": PERCENTILE if args.method == "percentile" else None,
        "calib_list": str(args.calib_list.relative_to(REPO) if args.calib_list.is_relative_to(REPO) else args.calib_list),
        "calib_images": len(paths),
        "stride": args.stride,
        "extra_options": opts["extra_options"],
        "node_counts": counts,
        "seconds": round(seconds, 1),
    }
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
