"""Compare every cross K/V tensor of matching LiteRT and global-position ONNX encoders."""

import argparse

import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tflite")
    parser.add_argument("onnx")
    args = parser.parse_args()
    interpreter = Interpreter(model_path=args.tflite, num_threads=2)
    run = interpreter.get_signature_runner()
    inputs = run.get_input_details()
    b, m, t = inputs["mel"]["shape"]
    width = inputs["position"]["shape"][-1]
    mel = np.random.default_rng(17).normal(size=(b, m, t)).astype(np.float32)
    freq = np.exp(
        np.arange(width // 2, dtype=np.float32)
        * np.float32(-np.log(10000) / (width // 2 - 1))
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    reference = ort.InferenceSession(
        args.onnx, options, providers=["CPUExecutionProvider"]
    )
    for first in (0, 1500):
        offsets = first + np.arange(b, dtype=np.int64) * (t // 4)
        phase = (offsets[:, None] + np.arange(t // 2)).astype(np.float32)[
            :, :, None
        ] * freq
        pos = np.concatenate([np.sin(phase), np.cos(phase)], axis=-1)
        actual = run(mel=mel, position=pos)
        expected = reference.run(None, {"mel": mel, "position_offset": offsets})
        for name, ref in zip(("cross_k", "cross_v"), expected):
            diff = actual[name] - ref
            relative = np.linalg.norm(diff) / np.linalg.norm(ref)
            print(f"{name} starts={offsets.tolist()} relative L2={relative:.6g}")
            assert np.isfinite(relative) and relative < 0.002, name


if __name__ == "__main__":
    main()
