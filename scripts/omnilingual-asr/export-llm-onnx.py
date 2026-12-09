#!/usr/bin/env python3
# Copyright (c)  2026  graehl

"""Export Meta's omniASR-LLM (Wav2Vec2 + Llama) models to ONNX for sherpa-onnx.

Produces:
  - encoder.onnx (+ encoder.weights if >2GB, optional encoder.int8.onnx)
  - decoder.onnx (+ decoder.weights if >2GB, optional decoder.int8.onnx)
  - tokens.txt

The encoder maps 16kHz normalized waveform (N, num_samples) -> (N, T_audio, D)
and can be run independently on GPU/TPU (or converted to LiteRT .tflite).
The unified decoder takes (audio_embeds, lang_ids, token_ids, past_k, past_v)
for both prefill (T_audio > 0, T_past = 0) and autoregressive steps
(T_audio = 0, T_lang = 0, T_tok = 1, T_past > 0) with zero weight duplication.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from fairseq2.nn.batch_layout import BatchLayout
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
from onnxruntime.quantization import QuantType, quantize_dynamic


def get_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--model-card",
        type=str,
        default="omniASR_LLM_300M_v2",
        help="fairseq2 model card (e.g. omniASR_LLM_300M_v2, omniASR_LLM_1B_v2).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("."),
        help="Output directory for encoder.onnx, decoder.onnx, and tokens.txt.",
    )
    ap.add_argument(
        "--int8",
        action="store_true",
        help="Also produce dynamic-quantized int8 ONNX files.",
    )
    ap.add_argument(
        "--opset",
        type=int,
        default=14,
        help="ONNX opset version.",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Verify exported ONNX encoder+decoder against PyTorch on random audio.",
    )
    return ap.parse_args()


def _external_locations(message) -> set[str]:
    locs: set[str] = set()
    if isinstance(message, onnx.TensorProto):
        for kv in message.external_data:
            if kv.key == "location":
                locs.add(kv.value)
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in value if field.is_repeated else [value]:
                locs.update(_external_locations(child))
    return locs


def save_with_metadata(
    onnx_path: Path, meta_data: Dict[str, str], use_external_data: bool
) -> None:
    probe = onnx.load(str(onnx_path), load_external_data=False)
    old_locs = _external_locations(probe)
    use_external_data = use_external_data or bool(old_locs) or onnx_path.stat().st_size > 1_500_000_000
    model = onnx.load(str(onnx_path), load_external_data=True)
    while len(model.metadata_props):
        model.metadata_props.pop()
    for key, value in meta_data.items():
        meta = model.metadata_props.add()
        meta.key = key
        meta.value = str(value)
    if use_external_data:
        weights_name = onnx_path.stem + ".weights"
        weights_path = onnx_path.with_name(weights_name)
        if weights_path.exists():
            weights_path.unlink()
        onnx.save(
            model,
            str(onnx_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=weights_name,
        )
        for loc in old_locs:
            p = onnx_path.parent / loc
            if p.is_file() and loc != weights_name:
                p.unlink()
    else:
        onnx.save(model, str(onnx_path))


class OmniAsrLlmEncoderWrapper(nn.Module):
    """Wraps Wav2Vec2Frontend + TransformerEncoder + stacking + encoder_proj."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.encoder_frontend = model.encoder_frontend
        self.encoder = model.encoder
        self.encoder_proj = model.encoder_proj
        self.encoder_stacking = int(model.encoder_stacking)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, num_samples) float32 normalized 16kHz waveform
        seq_lens = [x.shape[1]] * int(x.shape[0])
        layout = BatchLayout(shape=x.shape, seq_lens=seq_lens)
        enc_out, enc_layout, _ = self.encoder_frontend.extract_features(x, layout)
        enc_out, _ = self.encoder_frontend.process_features(enc_out, enc_layout, None)
        enc_out = self.encoder(enc_out, enc_layout)
        if self.encoder_stacking > 1:
            rem = enc_out.size(1) % self.encoder_stacking
            if rem != 0:
                enc_out = F.pad(enc_out, (0, 0, 0, self.encoder_stacking - rem))
            enc_out = enc_out.view(
                enc_out.size(0),
                enc_out.size(1) // self.encoder_stacking,
                enc_out.size(-1) * self.encoder_stacking,
            )
        return self.encoder_proj(enc_out)


def apply_fairseq2_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Applies fairseq2 RotaryEncoder (adjacent-pair complex rotation).

    x: (B, T, H, Hd), cos/sin: (1, T, 1, Hd // 2).
    """
    x_r = x[..., 0::2]
    x_i = x[..., 1::2]
    out_r = x_r * cos - x_i * sin
    out_i = x_r * sin + x_i * cos
    return torch.stack((out_r, out_i), dim=-1).flatten(-2)


class OmniAsrLlmDecoderWrapper(nn.Module):
    """Unified prefill + cached-step ONNX wrapper for Wav2Vec2LlamaModel's Llama decoder."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.text_frontend = model.text_frontend
        self.lang_embeddings = model.lang_embeddings
        self.layers = model.llama_decoder.layers
        self.layer_norm = model.llama_decoder.layer_norm
        self.final_proj = model.final_proj
        self.lid_marker = int(model.special_tokens.lid_marker)
        self.num_layers = len(self.layers)

        attn0 = self.layers[0].self_attn
        self.num_heads = int(attn0.num_heads)
        self.num_kv_heads = int(attn0.num_key_value_heads)
        self.head_dim = int(attn0.head_dim)
        self.num_query_groups = self.num_heads // self.num_kv_heads
        self.scale = float(self.head_dim) ** -0.5

        # Precomputed (max_seq_len + 1, Hd // 2, 2) table from fairseq2 RotaryEncoder.
        # Position p uses index 1 + p (index 0 is padding).
        freqs = attn0.pos_encoder.freqs.detach().float()
        self.register_buffer("rope_cos", freqs[:, :, 0].contiguous())
        self.register_buffer("rope_sin", freqs[:, :, 1].contiguous())
        self.register_buffer(
            "lid_marker_buf",
            torch.tensor([[self.lid_marker]], dtype=torch.int64),
        )

    def forward(
        self,
        audio_embeds: torch.Tensor,
        lang_ids: torch.Tensor,
        token_ids: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ):
        # audio_embeds: (1, T_audio, D)
        # lang_ids:     (1, T_lang)  with T_lang in {0, 1}
        # token_ids:    (1, T_tok)   with T_tok >= 1
        # past_k/v:     (L, 1, H_kv, T_past, Hd)
        parts = [audio_embeds]
        if self.lang_embeddings is not None:
            t_lang = lang_ids.shape[1]
            lid_ids = self.lid_marker_buf[:, :t_lang]
            parts.append(self.text_frontend(lid_ids))
            parts.append(self.lang_embeddings(lang_ids))
        parts.append(self.text_frontend(token_ids))
        x = torch.cat(parts, dim=1)  # (1, T_new, D)

        t_past = past_k.shape[3]
        t_new = x.shape[1]
        t_total = t_past + t_new

        # RoPE indices: 1 + [t_past, ..., t_past + t_new - 1]
        pos_idx = torch.arange(t_new, device=x.device, dtype=torch.int64) + (t_past + 1)
        cos = self.rope_cos.index_select(0, pos_idx).view(1, t_new, 1, -1)
        sin = self.rope_sin.index_select(0, pos_idx).view(1, t_new, 1, -1)

        # Causal mask: (1, 1, T_new, T_total), 0 where allowed, -1e9 where masked.
        q_pos = (
            torch.arange(t_new, device=x.device, dtype=torch.int64) + t_past
        ).unsqueeze(1)
        k_pos = torch.arange(t_total, device=x.device, dtype=torch.int64).unsqueeze(0)
        causal_mask = torch.where(
            k_pos <= q_pos,
            torch.zeros(1, dtype=x.dtype, device=x.device),
            torch.full((1,), -1e9, dtype=x.dtype, device=x.device),
        ).view(1, 1, t_new, t_total)

        next_k_list = []
        next_v_list = []
        for idx, layer in enumerate(self.layers):
            residual = x
            h = layer.self_attn_layer_norm(x)
            attn = layer.self_attn

            q = attn.q_proj(h).view(1, t_new, self.num_heads, self.head_dim)
            k = attn.k_proj(h).view(1, t_new, self.num_kv_heads, self.head_dim)
            v = attn.v_proj(h).view(1, t_new, self.num_kv_heads, self.head_dim)

            q = apply_fairseq2_rope(q, cos, sin).transpose(1, 2)  # (1, H, T_new, Hd)
            k = apply_fairseq2_rope(k, cos, sin).transpose(1, 2)  # (1, H_kv, T_new, Hd)
            v = v.transpose(1, 2)  # (1, H_kv, T_new, Hd)

            k_all = torch.cat([past_k[idx], k], dim=2)  # (1, H_kv, T_total, Hd)
            v_all = torch.cat([past_v[idx], v], dim=2)
            next_k_list.append(k_all)
            next_v_list.append(v_all)

            if self.num_query_groups > 1:
                k_attn = k_all.repeat_interleave(self.num_query_groups, dim=1)
                v_attn = v_all.repeat_interleave(self.num_query_groups, dim=1)
            else:
                k_attn = k_all
                v_attn = v_all

            scores = torch.matmul(q, k_attn.transpose(-2, -1)) * self.scale + causal_mask
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v_attn)  # (1, H, T_new, Hd)
            ctx = ctx.transpose(1, 2).contiguous().view(1, t_new, self.num_heads * self.head_dim)
            x = residual + attn.output_proj(ctx)

            residual = x
            x = residual + layer.ffn(layer.ffn_layer_norm(x))

        if self.layer_norm is not None:
            x = self.layer_norm(x)
        logits = self.final_proj(x[:, -1:, :])  # (1, 1, V)
        next_k = torch.stack(next_k_list, dim=0)  # (L, 1, H_kv, T_total, Hd)
        next_v = torch.stack(next_v_list, dim=0)
        return logits, next_k, next_v


@torch.no_grad()
def main() -> None:
    args = get_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(vars(args))

    pipeline = ASRInferencePipeline(
        model_card=args.model_card,
        device="cpu",
        dtype=torch.float32,
    )
    model = pipeline.model
    model.eval()

    tok_model = pipeline.tokenizer._model
    vocab_size = int(tok_model.vocabulary_size)
    tokens_path = args.out_dir / "tokens.txt"
    with tokens_path.open("w", encoding="utf-8") as f:
        for i in range(vocab_size):
            f.write(f"{tok_model.index_to_token(i)} {i}\n")
    print(f"Saved {tokens_path} ({vocab_size} tokens)")

    lang_mapping = getattr(model, "lang_mapping", None) or {}
    lang_mapping_str = ",".join(
        f"{k}:{v}" for k, v in sorted(lang_mapping.items(), key=lambda kv: kv[1])
    )

    attn0 = model.llama_decoder.layers[0].self_attn
    num_layers = len(model.llama_decoder.layers)
    num_kv_heads = int(attn0.num_key_value_heads)
    head_dim = int(attn0.head_dim)
    model_dim = int(model.model_dim)
    encoder_stacking = int(model.encoder_stacking)
    subsampling_factor = 320 * encoder_stacking
    bos_id = int(model.target_vocab_info.bos_idx)
    eos_id = int(model.target_vocab_info.eos_idx)
    pad_id = int(model.target_vocab_info.pad_idx)
    max_seq_len = int(attn0.pos_encoder.max_seq_len)
    has_lang = 1 if model.lang_embeddings is not None else 0

    common_meta: Dict[str, str] = {
        "model_type": "omnilingual-asr-llm",
        "version": "1",
        "sample_rate": "16000",
        "vocab_size": str(vocab_size),
        "model_dim": str(model_dim),
        "subsampling_factor": str(subsampling_factor),
        "encoder_stacking": str(encoder_stacking),
        "num_decoder_layers": str(num_layers),
        "num_kv_heads": str(num_kv_heads),
        "head_dim": str(head_dim),
        "bos_id": str(bos_id),
        "eos_id": str(eos_id),
        "pad_id": str(pad_id),
        "has_lang_embeddings": str(has_lang),
        "max_seq_len": str(max_seq_len),
        "model_card": args.model_card,
        "url": "https://github.com/facebookresearch/omnilingual-asr",
    }

    enc_wrapper = OmniAsrLlmEncoderWrapper(model).eval()
    enc_path = args.out_dir / "encoder.onnx"
    dummy_wav = torch.randn(1, 16000 * 2, dtype=torch.float32)
    torch.onnx.export(
        enc_wrapper,
        (dummy_wav,),
        str(enc_path),
        opset_version=args.opset,
        input_names=["x"],
        output_names=["audio_embeds"],
        dynamic_axes={
            "x": {0: "N", 1: "num_samples"},
            "audio_embeds": {0: "N", 1: "num_frames"},
        },
    )
    use_ext_enc = enc_path.stat().st_size > 1_500_000_000
    save_with_metadata(enc_path, common_meta, use_external_data=use_ext_enc)
    print(f"Saved {enc_path}")

    import fairseq2.nn.normalization as _f2_norm

    _f2_norm._has_rms_norm = False
    dec_wrapper = OmniAsrLlmDecoderWrapper(model).eval()
    dec_path = args.out_dir / "decoder.onnx"
    dummy_audio = torch.randn(1, 10, model_dim, dtype=torch.float32)
    dummy_lang = torch.zeros(1, has_lang, dtype=torch.int64)
    dummy_tok = torch.tensor([[bos_id]], dtype=torch.int64)
    dummy_pk = torch.zeros(num_layers, 1, num_kv_heads, 4, head_dim, dtype=torch.float32)
    dummy_pv = torch.zeros(num_layers, 1, num_kv_heads, 4, head_dim, dtype=torch.float32)
    torch.onnx.export(
        dec_wrapper,
        (dummy_audio, dummy_lang, dummy_tok, dummy_pk, dummy_pv),
        str(dec_path),
        opset_version=args.opset,
        input_names=["audio_embeds", "lang_ids", "token_ids", "past_k", "past_v"],
        output_names=["logits", "next_k", "next_v"],
        dynamic_axes={
            "audio_embeds": {1: "T_audio"},
            "lang_ids": {1: "T_lang"},
            "token_ids": {1: "T_tok"},
            "past_k": {3: "T_past"},
            "past_v": {3: "T_past"},
            "next_k": {3: "T_total"},
            "next_v": {3: "T_total"},
        },
    )
    dec_meta = dict(common_meta)
    dec_meta["lang_mapping"] = lang_mapping_str
    save_with_metadata(dec_path, dec_meta, use_external_data=True)
    print(f"Saved {dec_path}")

    if args.int8:
        enc_int8 = args.out_dir / "encoder.int8.onnx"
        quantize_dynamic(
            model_input=str(enc_path),
            model_output=str(enc_int8),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QUInt8,
            use_external_data_format=bool(_external_locations(onnx.load(str(enc_path), load_external_data=False))),
        )
        print(f"Saved {enc_int8}")

        dec_int8 = args.out_dir / "decoder.int8.onnx"
        quantize_dynamic(
            model_input=str(dec_path),
            model_output=str(dec_int8),
            op_types_to_quantize=["MatMul"],
            weight_type=QuantType.QUInt8,
            use_external_data_format=True,
        )
        print(f"Saved {dec_int8}")

    if args.verify:
        import numpy as np
        import onnxruntime as ort

        enc_sess = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
        dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"])

        wav = torch.randn(1, 16000, dtype=torch.float32)
        wav = (wav - wav.mean()) / (wav.std() + 1e-7)
        pt_audio = enc_wrapper(wav)
        ort_audio = enc_sess.run(None, {"x": wav.numpy()})[0]
        enc_diff = float(np.max(np.abs(pt_audio.numpy() - ort_audio)))
        print(f"Verify encoder max abs diff: {enc_diff:.3e}")

        empty_k = np.zeros((num_layers, 1, num_kv_heads, 0, head_dim), dtype=np.float32)
        lang_np = np.zeros((1, has_lang), dtype=np.int64)
        bos_np = np.array([[bos_id]], dtype=np.int64)
        pt_logits, pt_k, pt_v = dec_wrapper(
            pt_audio,
            torch.from_numpy(lang_np),
            torch.from_numpy(bos_np),
            torch.from_numpy(empty_k),
            torch.from_numpy(empty_k),
        )
        ort_logits, ort_k, ort_v = dec_sess.run(
            None,
            {
                "audio_embeds": ort_audio,
                "lang_ids": lang_np,
                "token_ids": bos_np,
                "past_k": empty_k,
                "past_v": empty_k,
            },
        )
        dec_diff = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
        print(f"Verify prefill logits max abs diff: {dec_diff:.3e}")

        # Verify step 1 (T_audio=0, T_lang=0, T_tok=1, T_past>0)
        tok1 = np.array([[int(np.argmax(ort_logits))]], dtype=np.int64)
        empty_audio = np.zeros((1, 0, model_dim), dtype=np.float32)
        empty_lang = np.zeros((1, 0), dtype=np.int64)
        pt_l1, _, _ = dec_wrapper(
            torch.from_numpy(empty_audio),
            torch.from_numpy(empty_lang),
            torch.from_numpy(tok1),
            pt_k,
            pt_v,
        )
        ort_l1, _, _ = dec_sess.run(
            None,
            {
                "audio_embeds": empty_audio,
                "lang_ids": empty_lang,
                "token_ids": tok1,
                "past_k": ort_k,
                "past_v": ort_v,
            },
        )
        step_diff = float(np.max(np.abs(pt_l1.numpy() - ort_l1)))
        print(f"Verify step-1 logits max abs diff: {step_diff:.3e}")


if __name__ == "__main__":
    main()
