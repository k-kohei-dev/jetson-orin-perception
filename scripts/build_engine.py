"""Build a TensorRT engine from an ONNX model with the TensorRT Python API.

Writes the serialized engine, a JSON sidecar with build time and size, and
(with --layer-info) the engine inspector's per-layer information as JSON.

Precisions:
  fp32       strict FP32 (TF32 off)
  fp16       FP16 allowed
  int8       explicitly quantized ONNX (Q/DQ); layers without Q/DQ stay FP32 (TF32 off)
  int8-fp16  as int8, but layers without Q/DQ may run in FP16
"""

import argparse
import json
import time
from pathlib import Path

import tensorrt as trt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--precision", choices=["fp32", "fp16", "int8", "int8-fp16"], default="fp16")
    p.add_argument("--workspace-mib", type=int, default=2048)
    p.add_argument("--layer-info", type=Path,
                   help="write engine inspector layer information (JSON); enables DETAILED profiling verbosity")
    args = p.parse_args()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # explicit batch is the default in TRT 10
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(args.onnx.read_bytes()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("failed to parse ONNX")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mib << 20)
    if args.precision in ("fp16", "int8-fp16"):
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        config.clear_flag(trt.BuilderFlag.TF32)  # strict FP32 for non-quantized layers
    if args.precision.startswith("int8"):
        config.set_flag(trt.BuilderFlag.INT8)  # scales come from the ONNX Q/DQ nodes
    if args.layer_info:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    build_s = time.perf_counter() - t0
    if serialized is None:
        raise SystemExit("engine build failed")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(serialized)
    meta = {
        "onnx": str(args.onnx),
        "engine": str(args.output),
        "precision": args.precision,
        "tensorrt": trt.__version__,
        "build_seconds": round(build_s, 2),
        "engine_bytes": args.output.stat().st_size,
    }
    if args.layer_info:
        engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
        info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
        args.layer_info.parent.mkdir(parents=True, exist_ok=True)
        args.layer_info.write_text(info)
        meta["layer_info"] = str(args.layer_info)
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
