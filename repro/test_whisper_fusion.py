"""Run with a KenLM-enabled SHERPA_ONNX_OFFLINE binary and numpy/onnx."""

import base64
import json
import os
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


class TestWhisperFusion(unittest.TestCase):
    def test_competing_utf8_completions(self):
        # Two siblings complete the same two-byte prefix as 한 or 할. The
        # acoustics prefer 한. Only the final byte distinguishes the words.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parts = [b"\xed", b"\x95", b"\x9c", b"\xa0"]
            tokens = root / "tokens.txt"
            tokens.write_text(
                "".join(
                    f"{base64.b64encode(piece).decode()} {i}\n"
                    for i, piece in enumerate(parts)
                )
            )
            eot, sot, no_ts = 4, 5, 6
            logits = np.full((7, 7), -40, dtype=np.float32)
            logits[no_ts, 0] = logits[0, 1] = logits[1, 2] = 0
            logits[1, 3] = -0.5
            logits[2:4, eot] = 0
            value = helper.make_tensor_value_info
            f, i64 = TensorProto.FLOAT, TensorProto.INT64
            cache_shape = [1, 1, 32, 1]
            cross_shape = [1, 1, "audio", 1]

            def tensor(name, values):
                return numpy_helper.from_array(np.array(values, dtype=np.int64), name)

            # A fixed twelve-second encoder and a variable-time decoder.
            # Emit each row's absolute position so the decoder can check that
            # overlapped and batched windows reconstruct the full position ramp.
            enc = helper.make_graph(
                [
                    helper.make_node("Cast", ["position_offset"], ["offset_f"], to=f),
                    helper.make_node(
                        "Unsqueeze", ["offset_f", "offset_axes"], ["starts"]
                    ),
                    helper.make_node("Add", ["starts", "local_index"], ["absolute"]),
                    helper.make_node("Unsqueeze", ["absolute", "layer_axis"], ["k"]),
                    helper.make_node("Identity", ["k"], ["v"]),
                ],
                "encoder",
                [
                    value("mel", f, ["batch", 80, 1200]),
                    value("position_offset", i64, ["batch"]),
                ],
                [value(n, f, [1, "batch", 600, 1]) for n in ["k", "v"]],
                [
                    tensor("layer_axis", [0]),
                    tensor("offset_axes", [1, 2]),
                    numpy_helper.from_array(
                        np.arange(600, dtype=np.float32).reshape(1, 600, 1),
                        "local_index",
                    ),
                ],
            )
            dec = helper.make_graph(
                [
                    helper.make_node("Gather", ["scores", "tokens"], ["acoustic"]),
                    helper.make_node("Shape", ["cv"], ["dims"]),
                    helper.make_node("Gather", ["dims", "time_axis"], ["time"]),
                    helper.make_node("Range", ["first", "time", "step"], ["indices"]),
                    helper.make_node("Cast", ["indices"], ["expected"], to=f),
                    helper.make_node("Reshape", ["cv", "flat_shape"], ["actual"]),
                    helper.make_node("Sub", ["actual", "expected"], ["diff"]),
                    helper.make_node("Abs", ["diff"], ["errors"]),
                    helper.make_node(
                        "ReduceMax", ["errors"], ["max_error"], keepdims=0
                    ),
                    helper.make_node("Less", ["max_error", "epsilon"], ["aligned"]),
                    helper.make_node("Greater", ["time", "thirty_seconds"], ["long"]),
                    helper.make_node("And", ["long", "aligned"], ["valid"]),
                    helper.make_node("Where", ["valid", "bonus", "zero"], ["bias"]),
                    helper.make_node("Add", ["acoustic", "bias"], ["logits"]),
                    helper.make_node("Identity", ["sk"], ["next_k"]),
                    helper.make_node("Identity", ["sv"], ["next_v"]),
                ],
                "decoder",
                [value("tokens", i64, [1, "N"])]
                + [value(n, f, cache_shape) for n in ["sk", "sv"]]
                + [value(n, f, cross_shape) for n in ["ck", "cv"]]
                + [value("offset", i64, [1])],
                [value("logits", f, [1, "N", 7])]
                + [value(n, f, cache_shape) for n in ["next_k", "next_v"]],
                [
                    numpy_helper.from_array(logits, "scores"),
                    tensor("time_axis", 2),
                    tensor("first", 0),
                    tensor("step", 1),
                    tensor("flat_shape", [-1]),
                    tensor("thirty_seconds", 1500),
                    numpy_helper.from_array(np.asarray(0.01, np.float32), "epsilon"),
                    numpy_helper.from_array(
                        np.array([0, 0, 0, 1, 0, 0, 0], np.float32), "bonus"
                    ),
                    numpy_helper.from_array(np.float32(0).reshape(()), "zero"),
                ],
            )
            for graph in (enc, dec):
                model = helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
                )
                if graph is enc:
                    metadata = dict(
                        n_mels=80,
                        n_text_layer=1,
                        n_text_ctx=32,
                        n_text_state=1,
                        n_vocab=7,
                        sot=sot,
                        eot=eot,
                        blank_id=0,
                        translate=0,
                        transcribe=0,
                        is_multilingual=0,
                        no_timestamps=no_ts,
                        no_speech=0,
                        sot_sequence=sot,
                        model_type="whisper",
                    )
                    helper.set_model_props(
                        model, {k: str(v) for k, v in metadata.items()}
                    )
                onnx.save(model, root / f"{graph.name}.onnx")
            with wave.open(str(root / "input.wav"), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(32000))

            def decode(*flags):
                cmd = [
                    os.environ.get("SHERPA_ONNX_OFFLINE", "sherpa-onnx-offline"),
                    f"--whisper-encoder={root}/encoder.onnx",
                    f"--whisper-decoder={root}/decoder.onnx",
                    f"--tokens={tokens}",
                    "--decoding-method=prefix_beam_search",
                    "--max-active-paths=2",
                    *flags,
                    str(root / "input.wav"),
                ]
                out = subprocess.check_output(cmd, text=True)
                return json.loads(out[out.index('{"lang"') :])["text"]

            self.assertEqual(decode(), "한")
            with wave.open(str(root / "input.wav"), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(32000 * 31))
            self.assertEqual(decode("--encoder.window.seconds=12"), "할")
            bulk = Path(os.environ.get("SHERPA_ONNX_OFFLINE", "sherpa-onnx-offline"))
            scp = root / "wav.scp"
            scp.write_text(f"{root}/input.wav\n{root}/input.wav\n")
            out = subprocess.check_output(
                [
                    str(bulk.with_name("sherpa-onnx-offline-parallel")),
                    f"--whisper-encoder={root}/encoder.onnx",
                    f"--whisper-decoder={root}/decoder.onnx",
                    f"--tokens={tokens}",
                    "--encoder.window.seconds=12",
                    "--decode-threads=2",
                    "--search-batch-size=1",
                    "--batch-size=2",
                    "--warm-up=0",
                    f"--wav-scp={scp}",
                ],
                text=True,
            )
            self.assertEqual(
                [json.loads(line)["text"] for line in out.splitlines()], ["할", "할"]
            )
            # Without stitching the decoder still sees only the fixed window.
            self.assertEqual(decode(), "한")
            # Reward the complete character, or its final recognizer token.
            for unit, favored in [("char", "할"), ("token", "3")]:
                lm = root / "lm.arpa"
                lm.write_text(
                    "\\data\\\nngram 1=4\nngram 2=2\n\n\\1-grams:\n"
                    f"-5\t<unk>\n-99\t<s>\n-0.1\t</s>\n-0.01\t{favored}\n"
                    f"\n\\2-grams:\n-0.01\t<s> {favored}\n-0.01\t{favored} </s>\n\n\\end\\\n"
                )
                # Token-unit LM assigns <unk> to both common prefix tokens.
                self.assertEqual(
                    decode(
                        "--scorer.type=kenlm",
                        f"--scorer.model={lm}",
                        f"--scorer.unit={unit}",
                        "--scorer.extra="
                        + ('{"id-offset":0}' if unit == "token" else "{}"),
                        "--scorer.weight=0.2",
                    ),
                    "할",
                )

            # The higher-acoustic branch keeps emitting token 2 and assigns
            # negligible probability to EOT. Reaching the token cap must not
            # let it finish for free and beat the lower-probability real EOT.
            logits[2, eot] = -40
            logits[2, 2] = 0
            model = onnx.load(root / "decoder.onnx")
            scores = next(w for w in model.graph.initializer if w.name == "scores")
            scores.CopyFrom(numpy_helper.from_array(logits, "scores"))
            onnx.save(model, root / "decoder.onnx")
            self.assertEqual(decode(), "할")


if __name__ == "__main__":
    unittest.main()
