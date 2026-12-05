"""Pair an existing sherpa ONNX decoder with a LiteRT encoder without re-exporting weights."""

import argparse
from pathlib import Path

import onnx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "encoder", type=Path, help="matching original sherpa ONNX encoder"
    )
    parser.add_argument("decoder", type=Path)
    parser.add_argument("output", type=Path, help="new ONNX decoder")
    args = parser.parse_args()
    encoder = onnx.load(args.encoder, load_external_data=False)
    metadata = {m.key: m.value for m in encoder.metadata_props}
    if not {"n_mels", "n_text_layer", "sot_sequence"} <= metadata.keys():
        parser.error("expected sherpa Whisper encoder metadata")
    del encoder
    decoder = onnx.load(args.decoder, load_external_data=False)
    if args.output.parent.resolve() != args.decoder.parent.resolve() and any(
        t.data_location == onnx.TensorProto.EXTERNAL for t in decoder.graph.initializer
    ):
        parser.error("put the new decoder beside the existing external weights")
    onnx.helper.set_model_props(
        decoder, {**{m.key: m.value for m in decoder.metadata_props}, **metadata}
    )
    with args.output.open("xb") as f:
        onnx.save(decoder, f)


if __name__ == "__main__":
    main()
