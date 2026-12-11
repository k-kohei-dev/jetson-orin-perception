"""Build a TensorRT engine from an ONNX model with the TensorRT Python API.

Writes the serialized engine and a JSON sidecar with build time and size.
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
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp16")
    p.add_argument("--workspace-mib", type=int, default=2048)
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
    if args.precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        config.clear_flag(trt.BuilderFlag.TF32)  # strict FP32 baseline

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
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
