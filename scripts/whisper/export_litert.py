"""Export a fixed-shape Whisper encoder for the sherpa ONNX decoder."""

import argparse
import tempfile
from pathlib import Path

import litert_torch
import torch
from torch import nn
from torch.nn import functional as F
from whisper import load_model
from whisper.model import disable_sdpa, sinusoids


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.keys = nn.ModuleList(b.cross_attn.key for b in model.decoder.blocks)
        self.values = nn.ModuleList(b.cross_attn.value for b in model.decoder.blocks)

    def forward(self, mel, position):
        x = F.gelu(self.encoder.conv1(mel))
        x = F.gelu(self.encoder.conv2(x)).transpose(1, 2) + position
        for block in self.encoder.blocks:
            x = block(x)
        x = self.encoder.ln_post(x)
        return {
            "cross_k": torch.stack([key(x) for key in self.keys]),
            "cross_v": torch.stack([value(x) for value in self.values]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="OpenAI model name or .pt checkpoint"
    )
    parser.add_argument("--frames", required=True, type=int, help="10 ms mel frames")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--soc", choices=["Tensor_G5", "Tensor_G6"])
    args = parser.parse_args()
    model = load_model(args.model, device="cpu").eval()
    dims = model.dims
    if (
        not (2 <= args.frames <= 2 * dims.n_audio_ctx)
        or args.frames % 2
        or args.batch < 1
    ):
        parser.error(
            "choose an even frame count within the checkpoint context and a positive batch"
        )
    table = sinusoids(dims.n_audio_ctx, dims.n_audio_state)
    if not torch.allclose(
        model.encoder.positional_embedding, table, atol=5e-4, rtol=1e-5
    ):
        parser.error(
            "the LiteRT runner supplies standard Whisper sinusoidal audio positions"
        )
    samples = dict(
        mel=torch.zeros(args.batch, dims.n_mels, args.frames),
        position=table[: args.frames // 2].expand(args.batch, -1, -1).contiguous(),
    )
    with torch.no_grad(), disable_sdpa():
        litert_torch.convert(Encoder(model).eval(), sample_kwargs=samples).export(
            str(args.output)
        )
    if args.soc:
        from ai_edge_litert.aot import aot_compile
        from ai_edge_litert.aot.vendors.google_tensor import target

        with tempfile.TemporaryDirectory(dir=args.output.parent) as scratch:
            result = aot_compile.aot_compile(
                str(args.output),
                output_dir=scratch,
                target=[target.Target(target.SocModel(args.soc))],
                keep_going=False,
            )
            ((_, compiled),) = result.models_with_backend
            compiled.path.replace(args.output.with_suffix(f".{args.soc}.tflite"))
            print(compiled.partition_stats)


if __name__ == "__main__":
    main()
