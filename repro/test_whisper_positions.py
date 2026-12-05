"""Check the exported encoder's position rows, including a table boundary."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


class TestWhisperPositions(unittest.TestCase):
    def test_overlap_across_table_boundary(self):
        value = helper.make_tensor_value_info
        # Distinctive saved rows verify that conversion preserves the checkpoint.
        saved = np.arange(32, dtype=np.float32).reshape(4, 8)
        graph = helper.make_graph(
            [
                helper.make_node(
                    "Slice", ["positional_embedding", "zero", "end"], ["local"]
                ),
                helper.make_node("Add", ["features", "local"], ["rows"]),
            ],
            "encoder",
            [value("features", TensorProto.FLOAT, ["batch", 4, 8])],
            [value("rows", TensorProto.FLOAT, ["batch", 4, 8])],
            [
                numpy_helper.from_array(saved, "positional_embedding"),
                numpy_helper.from_array(np.array([0], np.int64), "zero"),
                numpy_helper.from_array(np.array([4], np.int64), "end"),
            ],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
        )
        script = (
            Path(__file__).resolve().parents[1]
            / "scripts/whisper/add_global_positions.py"
        )
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "encoder.onnx", Path(d) / "global.onnx"
            onnx.save(model, src)
            subprocess.run([sys.executable, script, src, dst], check=True)
            session = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
            (rows,) = session.run(
                None,
                {
                    "features": np.zeros((3, 4, 8), np.float32),
                    "position_offset": np.array([0, 2, 3], np.int64),
                },
            )
        np.testing.assert_array_equal(rows[0], saved)
        np.testing.assert_array_equal(rows[1, 1:], rows[2, :3])
        np.testing.assert_array_equal(rows[1, :2], saved[2:])
        angles = np.arange(4, 7)[:, None] * 10000 ** (-np.arange(4) / 3)
        expected = np.concatenate([np.sin(angles), np.cos(angles)], axis=1)
        np.testing.assert_allclose(rows[2, 1:], expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
