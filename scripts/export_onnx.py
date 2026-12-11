"""Export a Megvii YOLOX checkpoint to ONNX (static batch).

Mirrors YOLOX tools/export_onnx.py, which calls the removed private
``torch.onnx._export`` and fails on torch >= 2.5.
The head is exported without decoding (decode_in_inference=False), matching
the upstream ONNX demo; decoding is done in scripts/yolox_common.py.
"""

import argparse
from pathlib import Path

import onnx
import torch
from torch import nn
from yolox.exp import get_exp
from yolox.models.network_blocks import SiLU
from yolox.utils import replace_module


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="yolox-s", help="YOLOX exp name, e.g. yolox-s")
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--opset", type=int, default=11)
    p.add_argument("--no-onnxsim", action="store_true")
    args = p.parse_args()

    exp = get_exp(None, args.name)
    model = exp.get_model()
    # Official checkpoints store numpy/python objects besides tensors.
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    model = replace_module(model, nn.SiLU, SiLU)
    model.head.decode_in_inference = False

    dummy = torch.randn(1, 3, *exp.test_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        input_names=["images"],
        output_names=["output"],
        opset_version=args.opset,
        dynamo=False,
    )
    print(f"exported {args.output}")

    if not args.no_onnxsim:
        from onnxsim import simplify

        simp, ok = simplify(onnx.load(str(args.output)))
        assert ok, "simplified ONNX model could not be validated"
        onnx.save(simp, str(args.output))
        print(f"simplified {args.output}")

    m = onnx.load(str(args.output))
    for t in list(m.graph.input) + list(m.graph.output):
        dims = [d.dim_value for d in t.type.tensor_type.shape.dim]
        print(f"  {t.name}: {dims}")


if __name__ == "__main__":
    main()
