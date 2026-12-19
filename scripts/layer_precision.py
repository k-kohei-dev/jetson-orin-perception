"""Which ONNX Conv nodes run in INT8 in a TensorRT engine (experiment 001, criterion 3).

Reads the engine inspector JSON written by build_engine.py --layer-info
(profiling verbosity DETAILED) and the ONNX model the engine was built from.
Each engine convolution layer lists the ONNX nodes it was fused from in
"Metadata" ("[ONNX Layer: <name>]"); several Conv nodes can share one layer
(e.g. horizontally fused head convs). A Conv counts as INT8 when its engine
layer reads an Int8 input and holds Int8 weights.

  python scripts/layer_precision.py --onnx yolox_s_int8_minmax.onnx --layers yolox_s_int8_minmax.layers.json
"""

import argparse
import json
import re
from pathlib import Path

ONNX_LAYER = re.compile(r"\[ONNX Layer: ([^\]]+)\]")


def conv_precisions(layers, conv_names):
    """Map each ONNX Conv name to "int8", the engine layer's input datatype, or None if not found."""
    wanted = set(conv_names)
    result = {name: None for name in conv_names}
    for layer in layers:
        if layer.get("ParameterType") != "Convolution":
            continue
        fused = [n for n in ONNX_LAYER.findall(layer.get("Metadata", "")) if n in wanted]
        in_type = layer["Inputs"][0]["Format/Datatype"]
        weight_type = layer.get("Weights", {}).get("Type")
        precision = "int8" if "Int8" in in_type and weight_type == "Int8" else f"{in_type} / weights {weight_type}"
        for name in fused:
            result[name] = precision
    return result


def summarize(precisions):
    n_int8 = sum(p == "int8" for p in precisions.values())
    total = len(precisions)
    return {
        "conv_total": total,
        "conv_int8": n_int8,
        "int8_ratio": round(n_int8 / total, 4) if total else 0.0,
        "not_int8": {k: v for k, v in precisions.items() if v != "int8"},
    }


def main():
    import onnx

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True, type=Path)
    p.add_argument("--layers", required=True, type=Path)
    p.add_argument("--output", type=Path, help="write the summary as JSON")
    args = p.parse_args()

    convs = [n.name for n in onnx.load(str(args.onnx)).graph.node if n.op_type == "Conv"]
    layers = json.loads(args.layers.read_text())["Layers"]
    summary = summarize(conv_precisions(layers, convs))
    text = json.dumps(summary, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
