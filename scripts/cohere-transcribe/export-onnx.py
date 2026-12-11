#!/usr/bin/env python3
# Copyright (c)  2026  graehl

"""
Export Cohere Transcribe 2.0 (transformers' cohere_asr_v2) to ONNX for
sherpa-onnx's OfflineCohereTranscribeModel.

Usage:

    ./export-onnx.py --out-dir OUT
    ./export-onnx.py --out-dir OUT --decoder-only --batch --ilm-head HEADS.pt

It writes to OUT:

  - encoder.fp32.onnx, encoder.int8.onnx (not with --decoder-only)
  - decoder.fp32.onnx, decoder.int8.onnx
  - decoder-ilm.fp32.onnx, decoder-ilm.int8.onnx (only with --ilm-head)
  - tokens.txt
  - export.json: the options, each file's SHA-256 and the checks below

The int8 graphs have their MatMul weights dynamically quantized to int8 per
channel; in the encoder, Conv and the feed-forward down projections stay
float.

Encoder:

  - mel: float32 (1, 128, T), log-mel features
  - n_layer_cross_k, n_layer_cross_v: float32 (4, 1, T_enc, 1024), each
    decoder layer's cross-attention keys and values

Decoder (N is 1 unless --batch):

  - tokens: int64 (N, S)
  - in_n_layer_self_k_cache, in_n_layer_self_v_cache: float32
    (4, N, 4, max_seq_len, 128)
  - n_layer_cross_k, n_layer_cross_v: from the encoder, batch 1 always
  - offset: int64 scalar, the cache position of tokens[:, 0]
  - logits: float32 (N, S, vocab_size), unnormalized
  - out_n_layer_self_k_cache, out_n_layer_self_v_cache: as the inputs
  - internal_lm_logits: float32 (N, S, vocab_size), decoder-ilm only

--batch makes N dynamic: several hypotheses of one utterance, at one offset,
in one run. sherpa-onnx's prefix_beam_search uses it only for a graph whose
"quantization" metadata is "none" (or "static"), since dynamic quantization
takes each activation's range over the whole batch, so a hypothesis's logits
would depend on the others in its run. The checks in export.json show the
size of that effect.

--ilm-head adds a second decoder, decoder-ilm, the same graph with one more
output for --internal-lm-weight: an estimate of the decoder's own language
model, from a 1024x1024 linear map on the first layer's state after
self-attention and before cross-attention (which has seen the token prefix
and nothing of the audio), followed by the decoder's final norm and output
projection. HEADS.pt is a torch file mapping --ilm-head-key to a state dict
with `map.weight` (1024, 1024) and `map.bias` (1024,). The plain decoder is
written too: use it when no language model is fused.

Metadata of every graph: model_type, version, source_model, quantization
("none" or "dynamic").
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
    apply_rotary_pos_emb,
    repeat_kv,
)

DECODER_INPUTS = [
    "tokens",
    "in_n_layer_self_k_cache",
    "in_n_layer_self_v_cache",
    "n_layer_cross_k",
    "n_layer_cross_v",
    "offset",
]
ILM_OUTPUT = "internal_lm_logits"


def get_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-id", default="CohereLabs/cohere-transcribe-2.0-nano")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Give the decoder a dynamic batch axis over hypotheses",
    )
    parser.add_argument(
        "--ilm-head",
        type=Path,
        help="Heads file; also write decoder-ilm with internal_lm_logits",
    )
    parser.add_argument("--ilm-head-key", default="l1lin")
    parser.add_argument(
        "--decoder-only", action="store_true", help="Skip the encoder graphs"
    )
    return parser.parse_args()


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder
        self.projector = model.model.multi_modal_projector
        self.dec_layers = model.model.decoder.layers

    def forward(self, mel: torch.Tensor):
        # sherpa-onnx passes (1, 128, T); the encoder expects (1, T, 128)
        feats = mel.transpose(1, 2)
        enc_out = self.encoder(feats, attention_mask=None).last_hidden_state
        proj = self.projector(enc_out)  # (1, T_enc, 1024)
        bsz, src_len, _ = proj.shape
        ks, vs = [], []
        for layer in self.dec_layers:
            ca = layer.encoder_attn
            kv_shape = (bsz, src_len, -1, ca.head_dim)
            # per-head k_norm, then back to (1, T_enc, 1024)
            k = ca.k_norm(ca.k_proj(proj).view(*kv_shape)).reshape(bsz, src_len, -1)
            ks.append(k)
            vs.append(ca.v_proj(proj))
        return torch.stack(ks, dim=0), torch.stack(vs, dim=0)


class Decoder(nn.Module):
    def __init__(self, model, max_seq_len: int, ilm_head: Optional[nn.Linear]):
        super().__init__()
        self.decoder = model.model.decoder
        self.proj_out = model.proj_out
        self.max_seq_len = max_seq_len
        self.ilm_head = ilm_head

    def forward(self, tokens, in_self_k, in_self_v, cross_k, cross_v, offset):
        hidden = self.decoder.embed_tokens(tokens)
        bsz, tgt_len, _ = hidden.shape
        positions = torch.arange(tgt_len, device=tokens.device, dtype=torch.long)
        cos, sin = self.decoder.rotary_emb(hidden, (positions + offset).unsqueeze(0))

        end_pos = offset + tgt_len
        q_pos = positions.unsqueeze(1) + offset
        k_pos = torch.arange(end_pos, device=tokens.device, dtype=torch.long)
        causal_mask = torch.where(k_pos.unsqueeze(0) <= q_pos, 0.0, -1e9)
        causal_mask = causal_mask.to(hidden.dtype)[None, None, :, :]

        out_ks, out_vs = [], []
        src_len = cross_k.shape[2]
        ilm_hidden = None
        for i, layer in enumerate(self.decoder.layers):
            residual = hidden
            h = layer.input_layernorm(hidden)
            sa = layer.self_attn
            h_shape = (bsz, tgt_len, -1, sa.head_dim)
            q = sa.q_norm(sa.q_proj(h).view(*h_shape)).transpose(1, 2)
            k = sa.k_norm(sa.k_proj(h).view(*h_shape)).transpose(1, 2)
            v = sa.v_proj(h).view(*h_shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            # splice into the fixed-size (N, 4, max_seq_len, 128) cache
            k_active = torch.cat([in_self_k[i, :, :, :offset, :], k], dim=2)
            v_active = torch.cat([in_self_v[i, :, :, :offset, :], v], dim=2)
            out_ks.append(torch.cat([k_active, in_self_k[i, :, :, end_pos:, :]], dim=2))
            out_vs.append(torch.cat([v_active, in_self_v[i, :, :, end_pos:, :]], dim=2))

            k_rep = repeat_kv(k_active, sa.num_key_value_groups)
            v_rep = repeat_kv(v_active, sa.num_key_value_groups)
            scores = torch.matmul(q, k_rep.transpose(2, 3)) * sa.scaling + causal_mask
            sa_out = torch.matmul(F.softmax(scores, dim=-1), v_rep)
            sa_out = sa_out.transpose(1, 2).contiguous().view(bsz, tgt_len, -1)
            hidden = residual + sa.o_proj(sa_out)
            if i == 0 and self.ilm_head is not None:
                # this state has seen the token prefix and nothing of the audio
                ilm_hidden = self.ilm_head(hidden)

            # the cached cross K/V (1, T_enc, 1024) broadcast over hypotheses
            residual = hidden
            h = layer.post_attention_layernorm(hidden)
            ca = layer.encoder_attn
            q_ca = ca.q_norm(ca.q_proj(h).view(bsz, tgt_len, -1, ca.head_dim))
            q_ca = q_ca.transpose(1, 2)
            ck = cross_k[i].view(1, src_len, -1, ca.head_dim).transpose(1, 2)
            cv = cross_v[i].view(1, src_len, -1, ca.head_dim).transpose(1, 2)
            c_scores = torch.matmul(q_ca, ck.transpose(2, 3)) * ca.scaling
            ca_out = torch.matmul(F.softmax(c_scores, dim=-1), cv)
            ca_out = ca_out.transpose(1, 2).contiguous().view(bsz, tgt_len, -1)
            hidden = residual + ca.o_proj(ca_out)

            residual = hidden
            hidden = residual + layer.mlp(layer.final_layernorm(hidden))

        logits = self.proj_out(self.decoder.norm(hidden))
        outputs = (logits, torch.stack(out_ks, dim=0), torch.stack(out_vs, dim=0))
        if ilm_hidden is not None:
            outputs += (self.proj_out(self.decoder.norm(ilm_hidden)),)
        return outputs


def write_tokens(processor, filename: Path) -> None:
    vocab = processor.tokenizer.get_vocab()
    id2token = {i: t for t, i in vocab.items()}
    with filename.open("w", encoding="utf-8") as f:
        for i in range(max(id2token) + 1):
            piece = id2token.get(i, f"<unused_{i}>")
            if any(ch.isspace() for ch in piece):
                piece = base64.b64encode(piece.encode("utf-8")).decode("ascii")
            f.write(f"{piece} {i}\n")


def add_meta_data(filename: Path, meta_data: Dict[str, str]) -> None:
    model = onnx.load(str(filename))
    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)
    onnx.save(model, str(filename))


def fold_initializer_identities(filename: Path) -> int:
    """Remove Identity nodes that only rename an initializer; return how many.

    The exporter gives a weight used by two nodes to the second through an
    Identity. quantize_dynamic quantizes a MatMul only when its weight is an
    initializer, so the second MatMul would stay float and keep a float copy
    of the weight: for the output projection, which decoder-ilm uses for both
    logits and internal_lm_logits, 64 MB.
    """
    model = onnx.load(str(filename))
    initializers = {t.name for t in model.graph.initializer}
    renamed = {
        n.output[0]: n.input[0]
        for n in model.graph.node
        if n.op_type == "Identity" and n.input[0] in initializers
    }
    if not renamed:
        return 0
    kept = [
        n
        for n in model.graph.node
        if not (n.op_type == "Identity" and n.output[0] in renamed)
    ]
    for node in kept:
        for i, name in enumerate(node.input):
            if name in renamed:
                node.input[i] = renamed[name]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    onnx.save(model, str(filename))
    return len(renamed)


def export_decoder(decoder: Decoder, filename: Path, batch: bool) -> None:
    rows = 2 if batch else 1
    outputs = ["logits", "out_n_layer_self_k_cache", "out_n_layer_self_v_cache"]
    axes = {
        "tokens": {1: "n_tokens"},
        "logits": {1: "n_tokens"},
        "n_layer_cross_k": {2: "n_enc_frames"},
        "n_layer_cross_v": {2: "n_enc_frames"},
    }
    if decoder.ilm_head is not None:
        outputs.append(ILM_OUTPUT)
        axes[ILM_OUTPUT] = {1: "n_tokens"}
    if batch:
        for name in ("tokens", "logits", ILM_OUTPUT):
            if name in axes:
                axes[name][0] = "n_hyps"
        for name in DECODER_INPUTS[1:3] + outputs[1:3]:
            axes[name] = {1: "n_hyps"}
    torch.onnx.export(
        decoder,
        (
            torch.tensor([[1, 2, 3]] * rows, dtype=torch.long),
            torch.zeros(4, rows, 4, decoder.max_seq_len, 128),
            torch.zeros(4, rows, 4, decoder.max_seq_len, 128),
            torch.randn(4, 1, 63, 1024),
            torch.randn(4, 1, 63, 1024),
            torch.tensor(0, dtype=torch.long),
        ),
        str(filename),
        input_names=DECODER_INPUTS,
        output_names=outputs,
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )


def decode_rows(
    session: ort.InferenceSession,
    tokens: np.ndarray,
    cross: Tuple[np.ndarray, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Prefill tokens[:, :3], then one step per further column.

    Returns the last-position logits of every call, (rows, calls, vocab), for
    logits and, when the graph has it, internal_lm_logits.
    """
    rows = tokens.shape[0]
    max_seq_len = session.get_inputs()[1].shape[3]
    k = np.zeros((4, rows, 4, max_seq_len, 128), np.float32)
    v = np.zeros_like(k)
    names = [o.name for o in session.get_outputs()]
    logits = {n: [] for n in names if n in ("logits", ILM_OUTPUT)}
    offset = 0
    chunks = [tokens[:, :3]] + [tokens[:, i : i + 1] for i in range(3, tokens.shape[1])]
    for chunk in chunks:
        values = (chunk, k, v, cross[0], cross[1], np.array(offset, np.int64))
        out = dict(zip(names, session.run(None, dict(zip(DECODER_INPUTS, values)))))
        k, v = out["out_n_layer_self_k_cache"], out["out_n_layer_self_v_cache"]
        for name in logits:
            logits[name].append(out[name][:, -1])
        offset += chunk.shape[1]
    return {name: np.stack(steps, axis=1) for name, steps in logits.items()}


def check_decoder(
    filename: Path, decoder: Optional[Decoder], batch: bool
) -> Dict[str, Any]:
    """Largest logit differences of one decoder graph, on random states.

    against_pytorch (with `decoder`): the graph against the module, one
    hypothesis. batch_against_single (--batch): four hypotheses in one run
    against one run each.
    """
    rng = np.random.default_rng(0)
    cross = tuple(
        rng.standard_normal((4, 1, 40, 1024)).astype(np.float32) for _ in range(2)
    )
    tokens = rng.integers(20, 16000, size=(4, 8))
    tokens[:, :3] = tokens[0, :3]
    session = ort.InferenceSession(str(filename), providers=["CPUExecutionProvider"])
    single = [decode_rows(session, tokens[r : r + 1], cross) for r in range(4)]
    record: Dict[str, Any] = {
        "check": "random cross-attention states, 3-token prefill, 5 steps, CPU"
    }
    if decoder is not None:
        with torch.no_grad():
            k = torch.zeros(4, 1, 4, decoder.max_seq_len, 128)
            out = decoder(
                torch.from_numpy(tokens[:1, :3]),
                k,
                torch.zeros_like(k),
                torch.from_numpy(cross[0]),
                torch.from_numpy(cross[1]),
                torch.tensor(0),
            )
        diff = np.abs(out[0][:, -1].numpy() - single[0]["logits"][:, 0]).max()
        record["against_pytorch_max_abs_logits_diff"] = float(diff)
    if batch:
        together = decode_rows(session, tokens, cross)
        for name, values in together.items():
            alone = np.concatenate([s[name] for s in single], axis=0)
            record[f"batch_against_single_max_abs_{name}_diff"] = float(
                np.abs(values - alone).max()
            )
            agree = int((values.argmax(-1) == alone.argmax(-1)).sum())
            record[f"batch_against_single_argmax_agree_{name}"] = (
                f"{agree}/{values.shape[0] * values.shape[1]}"
            )
    return record


def sha256(filename: Path) -> str:
    digest = hashlib.sha256()
    with filename.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_ilm_head(filename: Path, key: str) -> nn.Linear:
    state = torch.load(filename, map_location="cpu")[key]
    head = nn.Linear(1024, 1024)
    head.load_state_dict(
        {"weight": state["map.weight"].float(), "bias": state["map.bias"].float()}
    )
    return head.eval()


@torch.no_grad()
def main():
    args = get_args()
    print(vars(args))
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model_id, dtype=torch.float32
    )
    model.eval()

    write_tokens(processor, out_dir / "tokens.txt")
    meta_data = {
        "model_type": "cohere-transcribe-2.0-nano",
        "version": "2",
        "source_model": args.model_id,
    }
    written: List[Path] = [out_dir / "tokens.txt"]

    def quantize(fp32: Path, int8: Path, exclude: List[str]) -> None:
        quantize_dynamic(
            str(fp32),
            str(int8),
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul"],
            nodes_to_exclude=exclude,
        )
        add_meta_data(fp32, {**meta_data, "quantization": "none"})
        add_meta_data(int8, {**meta_data, "quantization": "dynamic"})
        written.extend([fp32, int8])

    if not args.decoder_only:
        fp32 = out_dir / "encoder.fp32.onnx"
        torch.onnx.export(
            Encoder(model).eval(),
            (torch.randn(1, 128, 500),),
            str(fp32),
            input_names=["mel"],
            output_names=["n_layer_cross_k", "n_layer_cross_v"],
            dynamic_axes={
                "mel": {2: "n_frames"},
                "n_layer_cross_k": {2: "n_enc_frames"},
                "n_layer_cross_v": {2: "n_enc_frames"},
            },
            opset_version=17,
            dynamo=False,
        )
        down = [
            n.name
            for n in onnx.load(str(fp32)).graph.node
            if n.op_type == "MatMul"
            and (
                "down_proj" in n.name
                or ("feed_forward" in n.name and "down" in n.name)
            )
        ]
        quantize(fp32, out_dir / "encoder.int8.onnx", down)

    heads = {"decoder": None}
    if args.ilm_head is not None:
        heads["decoder-ilm"] = load_ilm_head(args.ilm_head, args.ilm_head_key)
    checks = {}
    for stem, head in heads.items():
        decoder = Decoder(model, args.max_seq_len, head).eval()
        fp32, int8 = out_dir / f"{stem}.fp32.onnx", out_dir / f"{stem}.int8.onnx"
        export_decoder(decoder, fp32, args.batch)
        fold_initializer_identities(fp32)
        quantize(fp32, int8, [])
        checks[fp32.name] = check_decoder(fp32, decoder, args.batch)
        checks[int8.name] = check_decoder(int8, None, args.batch)

    summary = {
        "model_id": args.model_id,
        "max_seq_len": args.max_seq_len,
        "batch": args.batch,
        "decoder_only": args.decoder_only,
        "ilm_head": None
        if args.ilm_head is None
        else {
            "file": args.ilm_head.name,
            "key": args.ilm_head_key,
            "sha256": sha256(args.ilm_head),
        },
        "files": {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in written},
        "checks": checks,
    }
    (out_dir / "export.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
