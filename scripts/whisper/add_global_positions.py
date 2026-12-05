"""Upgrade a sherpa Whisper ONNX encoder, including an int8 export, for stitching."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def add_global_positions(model):
    graph = model.graph
    # The dynamic Whisper export slices the saved [context, width] audio
    # position table to the length of the stride-two convolution output.
    tables = {
        w.name: w for w in graph.initializer if w.name.endswith("positional_embedding")
    }
    matches = [n for n in graph.node if n.op_type == "Slice" and n.input[0] in tables]
    if len(matches) != 1 or len(graph.input) != 1:
        raise ValueError(
            "Expected a single-input Whisper encoder with a sliced position table"
        )
    old = matches[0]
    table = tables[old.input[0]]
    context, width = table.dims
    if (
        width < 4
        or width % 2
        or table.data_type not in (TensorProto.FLOAT, TensorProto.FLOAT16)
    ):
        raise ValueError("Unsupported Whisper audio position table")

    # Keep the original slice to obtain its (dynamic) time dimension.
    # Gather exact checkpoint rows in range. Extrapolate the fixed Whisper
    # sinusoid only for rows beyond the end of the checkpoint.
    prefix = "whisper_global_position/"
    nodes = []

    def constant(name, data):
        name = prefix + name
        graph.initializer.append(numpy_helper.from_array(np.asarray(data), name))
        return name

    def node(op, inputs, name, **attrs):
        out = prefix + name
        nodes.append(helper.make_node(op, inputs, [out], **attrs))
        return out

    zero = constant("zero", np.int64(0))
    one = constant("one", np.int64(1))
    axis = constant("last_axis", np.array([-1], np.int64))
    limit = constant("last_row", np.int64(context - 1))
    frequencies = np.exp(
        np.arange(width // 2, dtype=np.float32)
        * np.float32(-np.log(10000) / (width // 2 - 1))
    )
    size = node("Shape", [old.output[0]], "shape")
    length = node("Gather", [size, zero], "length")
    local = node("Range", [zero, length, one], "local")
    starts = node("Unsqueeze", ["position_offset", axis], "starts")
    positions = node("Add", [starts, local], "positions")
    bounded = node("Min", [positions, limit], "bounded")
    saved = node("Gather", [table.name, bounded], "saved")
    time = node("Cast", [positions], "time", to=TensorProto.FLOAT)
    phase = node(
        "Mul",
        [
            node("Unsqueeze", [time, axis], "time_column"),
            constant("frequency", frequencies),
        ],
        "phase",
    )
    extra = node(
        "Concat",
        [node("Sin", [phase], "sin"), node("Cos", [phase], "cos")],
        "extra",
        axis=-1,
    )
    if table.data_type != TensorProto.FLOAT:
        extra = node("Cast", [extra], "typed_extra", to=table.data_type)
    mask = node(
        "Unsqueeze", [node("Greater", [positions, limit], "past_end"), axis], "mask"
    )
    result = node("Where", [mask, extra, saved], "rows")
    index = next(i for i, n in enumerate(graph.node) if n.output[0] == old.output[0])
    for n in graph.node[index + 1 :]:
        for i, inp in enumerate(n.input):
            if inp == old.output[0]:
                n.input[i] = result
    for i, n in enumerate(nodes, index + 1):
        graph.node.insert(i, n)
    graph.input.append(
        helper.make_tensor_value_info("position_offset", TensorProto.INT64, ["n_audio"])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = onnx.load(args.encoder, load_external_data=False)
    if args.encoder.parent.resolve() != args.output.parent.resolve() and any(
        w.data_location == TensorProto.EXTERNAL for w in model.graph.initializer
    ):
        parser.error("Place the output alongside the encoder's external weights")
    add_global_positions(model)
    with args.output.open("xb") as f:
        onnx.save(model, f)


if __name__ == "__main__":
    main()
