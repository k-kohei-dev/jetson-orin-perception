"""Experiment 001, validity criterion 3: counting Conv nodes that run in INT8 (CPU only)."""

from layer_precision import conv_precisions, summarize

INT8_IN = "Thirty-two wide channel vectorized row major Int8 format"
FP32_IN = "Row major linear FP32"


def conv_layer(onnx_names, in_type=INT8_IN, weight_type="Int8"):
    return {
        "Name": " + ".join(onnx_names),
        "LayerType": "CaskConvolution",
        "ParameterType": "Convolution",
        "Inputs": [{"Format/Datatype": in_type}],
        "Weights": {"Type": weight_type, "Count": 9},
        "Metadata": "".join(f"[ONNX Layer: {n}]" for n in onnx_names),
    }


class TestSC003IntegerConvCount:
    def test_given_int8_input_and_weights_when_counted_then_conv_is_int8(self):
        layers = [conv_layer(["w_QuantizeLinear", "/a/Conv", "/a/act/Sigmoid"])]

        assert conv_precisions(layers, ["/a/Conv"]) == {"/a/Conv": "int8"}

    def test_given_fp32_input_when_counted_then_conv_is_not_int8(self):
        layers = [conv_layer(["/a/Conv"], in_type=FP32_IN, weight_type="Float")]

        assert conv_precisions(layers, ["/a/Conv"])["/a/Conv"] != "int8"

    def test_given_int8_input_but_float_weights_then_conv_is_not_int8(self):
        layers = [conv_layer(["/a/Conv"], weight_type="Float")]

        assert conv_precisions(layers, ["/a/Conv"])["/a/Conv"] != "int8"

    def test_given_horizontally_fused_convs_then_each_onnx_conv_is_counted(self):
        layers = [conv_layer(["/head/reg/Conv", "/head/obj/Conv"])]

        assert conv_precisions(layers, ["/head/reg/Conv", "/head/obj/Conv"]) == {
            "/head/reg/Conv": "int8", "/head/obj/Conv": "int8"}

    def test_given_conv_missing_from_engine_then_it_is_not_counted_as_int8(self):
        layers = [conv_layer(["/a/Conv"])]

        s = summarize(conv_precisions(layers, ["/a/Conv", "/b/Conv"]))

        assert (s["conv_int8"], s["conv_total"]) == (1, 2)
        assert s["not_int8"] == {"/b/Conv": None}

    def test_given_non_conv_layers_then_they_are_ignored(self):
        pointwise = {"Name": "PWN(/a/Conv)", "LayerType": "PointWiseV2", "ParameterType": "PointWise",
                     "Inputs": [{"Format/Datatype": INT8_IN}], "Metadata": "[ONNX Layer: /a/Conv]"}

        assert conv_precisions([pointwise], ["/a/Conv"]) == {"/a/Conv": None}

    def test_given_83_convs_then_95_percent_boundary_is_between_78_and_79_int8(self):
        names = [f"/c{i}/Conv" for i in range(83)]

        def ratio(n_int8):
            layers = [conv_layer([n]) for n in names[:n_int8]]
            layers += [conv_layer([n], FP32_IN, "Float") for n in names[n_int8:]]
            return summarize(conv_precisions(layers, names))["int8_ratio"]

        assert ratio(78) < 0.95 <= ratio(79)
