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

Calibration options (experiment 002):
  --seed N            use the committed calibration list for seed N
  --symmetric-calib   collect the activation range symmetrically
                      (CalibTensorRangeSymmetric; Percentile is symmetric by default)
  --num-bins N        histogram bins for Entropy. quantize_static does not forward
                      num_bins to the calibrator, so this path calls create_calibrator
                      itself and then inserts Q/DQ with QDQQuantizer, the same steps
                      quantize_static takes with the same quantization options.

  python scripts/quantize_onnx.py --onnx yolox_s_op13.onnx --output yolox_s_int8_minmax.onnx --method minmax
  python scripts/quantize_onnx.py --onnx yolox_s_op13.onnx --output yolox_s_int8_entropy_h.onnx \
      --method entropy --symmetric-calib --num-bins 2048
"""

import argparse
import json
import tempfile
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
from make_calib_set import VAL_IDS, list_for_seed, read_ids

REPO = Path(__file__).resolve().parent.parent
METHODS = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
}
PERCENTILE = 99.999


def quant_options(method, symmetric_calib=False):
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
    if symmetric_calib:
        extra["CalibTensorRangeSymmetric"] = True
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


def quantize_with_calibrator(onnx_in, onnx_out, reader, opts, stride, providers, num_bins):
    """quantize_static's calibration and QDQ steps, with num_bins forwarded to the calibrator.

    Mirrors onnxruntime 1.24.4 quantize_static for a float ONNX file input
    (no SmoothQuant): strided collect_data, compute_data, then QDQQuantizer.
    """
    from onnxruntime.quantization.calibrate import TensorsData, create_calibrator
    from onnxruntime.quantization.qdq_quantizer import QDQQuantizer
    from onnxruntime.quantization.quant_utils import load_model_with_shape_infer, update_opset_version

    extra = opts["extra_options"]
    calib_extra = {"num_bins": num_bins, "num_quantized_bins": 128}
    if "CalibTensorRangeSymmetric" in extra:
        calib_extra["symmetric"] = extra["CalibTensorRangeSymmetric"]
    if "CalibPercentile" in extra:
        calib_extra["percentile"] = extra["CalibPercentile"]

    model = load_model_with_shape_infer(Path(onnx_in))
    if update_opset_version(model, opts["weight_type"]) is not model:
        raise SystemExit("unexpected opset update; this path expects an opset >= 13 int8 model")
    with tempfile.TemporaryDirectory(prefix="ort.quant.") as tmp:
        calibrator = create_calibrator(
            Path(onnx_in),
            opts["op_types_to_quantize"],
            augmented_model_path=str(Path(tmp) / "augmented_model.onnx"),
            calibrate_method=opts["calibrate_method"],
            providers=providers,
            extra_options=calib_extra,
        )
        if len(reader) % stride:
            raise SystemExit(f"{len(reader)} images not divisible by stride {stride}")
        for start in range(0, len(reader), stride):
            reader.set_range(start_index=start, end_index=start + stride)
            calibrator.collect_data(reader)
        tensors_range = calibrator.compute_data()
        if not isinstance(tensors_range, TensorsData):
            raise TypeError(f"unexpected calibration result {type(tensors_range)}")
        del calibrator

    quantizer = QDQQuantizer(
        model,
        opts["per_channel"],
        False,  # reduce_range
        opts["weight_type"],
        opts["activation_type"],
        tensors_range,
        [],  # nodes_to_quantize
        [],  # nodes_to_exclude
        opts["op_types_to_quantize"],
        extra,
    )
    quantizer.quantize_model()
    quantizer.model.save_model_to_file(str(onnx_out), False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True, type=Path, help="float ONNX, opset >= 13")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--method", choices=sorted(METHODS), required=True)
    p.add_argument("--seed", type=int, default=0, help="calibration list seed (see make_calib_set.py)")
    p.add_argument("--calib-list", type=Path, help="default: the committed list for --seed")
    p.add_argument("--symmetric-calib", action="store_true", help="CalibTensorRangeSymmetric=True")
    p.add_argument("--num-bins", type=int, help="Entropy histogram bins (calls create_calibrator directly)")
    p.add_argument("--calib-dir", type=Path, default=REPO / "datasets" / "coco" / "train2017")
    p.add_argument("--stride", type=int, default=16, help="images per calibration pass (memory bound)")
    p.add_argument("--providers", default="CUDAExecutionProvider,CPUExecutionProvider")
    args = p.parse_args()
    args.calib_list = args.calib_list or list_for_seed(args.seed)
    if args.num_bins and args.method != "entropy":
        p.error("--num-bins is only used for --method entropy")

    model = onnx.load(str(args.onnx))
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    if opset < 13:
        raise SystemExit(f"per-channel Q/DQ needs opset >= 13, got {opset}")
    paths = calib_paths(args.calib_list, args.calib_dir)
    reader = CocoCalibReader(paths, model.graph.input[0].name)

    opts = quant_options(args.method, args.symmetric_calib)
    opts["extra_options"]["CalibStridedMinMax"] = args.stride
    providers = args.providers.split(",")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.num_bins:
        quantize_with_calibrator(args.onnx, args.output, reader, opts, args.stride, providers, args.num_bins)
    else:
        quantize_static(str(args.onnx), str(args.output), reader, calibration_providers=providers, **opts)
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
        "seed": args.seed,
        "num_bins": args.num_bins,
        "path": "create_calibrator + QDQQuantizer" if args.num_bins else "quantize_static",
        "stride": args.stride,
        "extra_options": opts["extra_options"],
        "node_counts": counts,
        "seconds": round(seconds, 1),
    }
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
