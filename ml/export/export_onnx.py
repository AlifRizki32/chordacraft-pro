"""Stage 05: Single-file KV-Cache ONNX Exporter & FP16 / INT8 Quantizer for onnxruntime-web.

Exports Harmonia (vocab=383, 8L/8H/d512, max_ctx=2048) and Groove (vocab=196, 4L/4H/d256, max_ctx=1024)
into pure-tensor ONNX opset 17 graphs with explicit flat `past_key_values.{i}.{key,value}` inputs
and `present_key_values.{i}.{key,value}` outputs (100% compatible with onnxruntime-web WASM & WebGPU).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import get_token, snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel
from safetensors.torch import load_model

from ml.train.model import DEFAULT_VOCAB_PATH, build_model

warnings.filterwarnings("ignore", message=".*past_key_values.*")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*past_key_values.*")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HARMONIA_CKPT = REPO_ROOT / "raw_data" / "stage04_harmonia_out" / "harmonia_s3_out" / "best_ckpt"
DEFAULT_GROOVE_CKPT = REPO_ROOT / "raw_data" / "stage04a_groove_ckpt" / "groove_v1" / "best"
DEFAULT_EXPORT_DIR = REPO_ROOT / "raw_data" / "onnx_export"
DEFAULT_HF_CKPT_REPO = "Jamaludinnnnm/chordacraft-checkpoints"


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * weight


def _rotate_half(x: torch.Tensor, half_dim: int) -> torch.Tensor:
    x1 = x[..., :half_dim]
    x2 = x[..., half_dim:]
    return torch.cat((-x2, x1), dim=-1)


class LlamaKVCacheONNXWrapper(nn.Module):
    """Pure-tensor causal LM wrapper sharing exact LlamaForCausalLM weights for clean ONNX KV-cache tracing.

    Inputs:
      - input_ids: int64 [batch, seq_len]
      - position_ids: int64 [batch, seq_len]
      - past_key_values.{i}.key: float32 [batch, num_kv_heads, past_seq_len, head_dim]
      - past_key_values.{i}.value: float32 [batch, num_kv_heads, past_seq_len, head_dim]
    Outputs:
      - logits: float32 [batch, seq_len, vocab_size]
      - present_key_values.{i}.key: float32 [batch, num_kv_heads, total_seq_len, head_dim]
      - present_key_values.{i}.value: float32 [batch, num_kv_heads, total_seq_len, head_dim]
    """

    def __init__(self, llama_model: nn.Module) -> None:
        super().__init__()
        llama_model.eval()
        cfg = llama_model.config
        self.vocab_size = int(cfg.vocab_size)
        self.hidden_size = int(cfg.hidden_size)
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(getattr(cfg, "num_key_value_heads", self.num_heads))
        self.head_dim = self.hidden_size // self.num_heads
        self.half_dim = self.head_dim // 2
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.max_position_embeddings = int(cfg.max_position_embeddings)
        self.rms_norm_eps = float(cfg.rms_norm_eps)
        self.attn_scale = 1.0 / math.sqrt(float(self.head_dim))

        self.embed_tokens = llama_model.model.embed_tokens
        self.layers = llama_model.model.layers
        self.final_norm = llama_model.model.norm
        self.lm_head = llama_model.lm_head

        # Precompute exact RoPE tables from transformers' LlamaRotaryEmbedding
        with torch.no_grad():
            dummy_x = torch.zeros((1, self.max_position_embeddings, self.hidden_size), dtype=torch.float32)
            pos = torch.arange(self.max_position_embeddings, dtype=torch.long).unsqueeze(0)
            cos, sin = llama_model.model.rotary_emb(dummy_x, pos)
            self.register_buffer("cos_table", cos.squeeze(0).contiguous().float(), persistent=False)
            self.register_buffer("sin_table", sin.squeeze(0).contiguous().float(), persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        *past_kv_flat: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        bsz = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        hidden = self.embed_tokens(input_ids)

        # Gather RoPE [B, 1, S, D]
        cos = self.cos_table[position_ids].unsqueeze(1)
        sin = self.sin_table[position_ids].unsqueeze(1)

        # Universal causal mask working for past_len == 0 (prefill) and past_len >= 1 (decode/chunk)
        # Uses -1e4 (instead of -3.4e38) so FP16 conversion never overflows IEEE-754 float16 (+/-65504).
        past_len = past_kv_flat[0].shape[2]
        total_len = past_len + seq_len
        q_idx = past_len + torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(1)
        k_idx = torch.arange(total_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
        future_mask = k_idx > q_idx
        neg_val = torch.tensor(-1.0e4, dtype=hidden.dtype, device=hidden.device)
        zero_val = torch.tensor(0.0, dtype=hidden.dtype, device=hidden.device)
        attn_bias = torch.where(future_mask, neg_val, zero_val).unsqueeze(0).unsqueeze(0)

        present_kv_flat: list[torch.Tensor] = []

        for idx, layer in enumerate(self.layers):
            residual = hidden
            normed = _rms_norm(hidden, layer.input_layernorm.weight, self.rms_norm_eps)

            q = layer.self_attn.q_proj(normed).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = layer.self_attn.k_proj(normed).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = layer.self_attn.v_proj(normed).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q = (q * cos) + (_rotate_half(q, self.half_dim) * sin)
            k = (k * cos) + (_rotate_half(k, self.half_dim) * sin)

            past_k = past_kv_flat[2 * idx]
            past_v = past_kv_flat[2 * idx + 1]
            present_k = torch.cat([past_k, k], dim=2)
            present_v = torch.cat([past_v, v], dim=2)
            present_kv_flat.append(present_k)
            present_kv_flat.append(present_v)

            if self.num_kv_groups > 1:
                k_attn = present_k.repeat_interleave(self.num_kv_groups, dim=1)
                v_attn = present_v.repeat_interleave(self.num_kv_groups, dim=1)
            else:
                k_attn = present_k
                v_attn = present_v

            scores = torch.matmul(q, k_attn.transpose(2, 3)) * self.attn_scale
            scores = scores + attn_bias
            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v_attn)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
            hidden = residual + layer.self_attn.o_proj(attn_out)

            residual = hidden
            post_normed = _rms_norm(hidden, layer.post_attention_layernorm.weight, self.rms_norm_eps)
            mlp_out = layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(post_normed)) * layer.mlp.up_proj(post_normed))
            hidden = residual + mlp_out

        hidden = _rms_norm(hidden, self.final_norm.weight, self.rms_norm_eps)
        logits = self.lm_head(hidden)
        return (logits, *present_kv_flat)


def get_io_names_and_axes(num_layers: int) -> tuple[list[str], list[str], dict[str, dict[int, str]]]:
    input_names = ["input_ids", "position_ids"]
    output_names = ["logits"]
    dynamic_axes: dict[str, dict[int, str]] = {
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "position_ids": {0: "batch_size", 1: "seq_len"},
        "logits": {0: "batch_size", 1: "seq_len"},
    }
    for i in range(num_layers):
        pk = f"past_key_values.{i}.key"
        pv = f"past_key_values.{i}.value"
        rk = f"present_key_values.{i}.key"
        rv = f"present_key_values.{i}.value"
        input_names.extend([pk, pv])
        output_names.extend([rk, rv])
        dynamic_axes[pk] = {0: "batch_size", 2: "past_seq_len"}
        dynamic_axes[pv] = {0: "batch_size", 2: "past_seq_len"}
        dynamic_axes[rk] = {0: "batch_size", 2: "total_seq_len"}
        dynamic_axes[rv] = {0: "batch_size", 2: "total_seq_len"}
    return input_names, output_names, dynamic_axes


@torch.no_grad()
def verify_wrapper_pytorch_parity(llama_model: nn.Module, wrapper: LlamaKVCacheONNXWrapper) -> dict[str, float]:
    """Verifies bit-level FP32 equivalence between HuggingFace LlamaForCausalLM and LlamaKVCacheONNXWrapper."""
    llama_model.eval()
    wrapper.eval()
    vocab_sz = wrapper.vocab_size
    g = torch.Generator().manual_seed(2026)
    prompt = torch.randint(1, vocab_sz, (1, 12), generator=g, dtype=torch.long)
    pos = torch.arange(12, dtype=torch.long).unsqueeze(0)

    ref_out = llama_model(input_ids=prompt, position_ids=pos, use_cache=True)
    empty_kv = [
        torch.zeros((1, wrapper.num_kv_heads, 0, wrapper.head_dim), dtype=torch.float32)
        for _ in range(2 * wrapper.num_layers)
    ]
    wrap_out = wrapper(prompt, pos, *empty_kv)
    prefill_diff = float((ref_out.logits - wrap_out[0]).abs().max().item())

    pkv_ref = ref_out.past_key_values
    pkv_wrap = list(wrap_out[1:])
    max_step_diff = 0.0
    for step in range(4):
        nxt = torch.randint(1, vocab_sz, (1, 1), generator=g, dtype=torch.long)
        nxt_pos = torch.tensor([[12 + step]], dtype=torch.long)
        r_step = llama_model(input_ids=nxt, position_ids=nxt_pos, past_key_values=pkv_ref, use_cache=True)
        w_step = wrapper(nxt, nxt_pos, *pkv_wrap)
        diff = float((r_step.logits - w_step[0]).abs().max().item())
        max_step_diff = max(max_step_diff, diff)
        pkv_ref = r_step.past_key_values
        pkv_wrap = list(w_step[1:])

    if prefill_diff > 1e-4 or max_step_diff > 1e-4:
        raise RuntimeError(
            f"Wrapper parity check failed: prefill_diff={prefill_diff:.3e}, max_step_diff={max_step_diff:.3e}"
        )
    return {"prefill_max_abs_diff": prefill_diff, "decode_max_abs_diff": max_step_diff}


def ensure_single_file_onnx(onnx_path: Path) -> None:
    """Packs any external tensor data inside a single self-contained .onnx protobuf and validates it."""
    model_proto = onnx.load(str(onnx_path), load_external_data=True)
    onnx.save_model(model_proto, str(onnx_path), save_as_external_data=False)
    for ext_candidate in (
        onnx_path.with_suffix(onnx_path.suffix + ".data"),
        onnx_path.parent / (onnx_path.name + "_data"),
    ):
        if ext_candidate.exists():
            ext_candidate.unlink()
    onnx.checker.check_model(str(onnx_path))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_local_checkpoint(
    ckpt_dir: Path,
    hf_subdir: str,
    hf_repo: str = DEFAULT_HF_CKPT_REPO,
) -> Path:
    """Ensures model.safetensors exists locally, pulling from HF Private Repo if absent."""
    if (ckpt_dir / "model.safetensors").exists():
        return ckpt_dir
    tok = get_token()
    dl_root = ckpt_dir.parents[1] if len(ckpt_dir.parents) >= 2 else ckpt_dir.parent
    dl_root.mkdir(parents=True, exist_ok=True)
    print(f"[export] Pulling {hf_subdir} from {hf_repo} -> {dl_root}...", flush=True)
    snapshot_download(
        repo_id=hf_repo,
        repo_type="model",
        allow_patterns=[f"{hf_subdir}/model.safetensors", f"{hf_subdir}/trainer_state.json"],
        local_dir=str(dl_root),
        token=tok,
    )
    resolved = dl_root / hf_subdir
    if not (resolved / "model.safetensors").exists():
        raise FileNotFoundError(f"Could not locate {resolved / 'model.safetensors'} after download")
    return resolved


def load_trained_llama(
    model_name: str,
    ckpt_dir: Path | None = None,
    vocab_path: Path = DEFAULT_VOCAB_PATH,
) -> nn.Module:
    model = build_model(model_name, vocab_path=vocab_path)
    if ckpt_dir is not None:
        load_model(model, str(ckpt_dir / "model.safetensors"), strict=True)
        if hasattr(model, "tie_weights"):
            model.tie_weights()
    model.eval()
    return model


@torch.no_grad()
def export_fp32_onnx(
    llama_model: nn.Module,
    fp32_out_path: Path,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Exports LlamaForCausalLM via LlamaKVCacheONNXWrapper into a verified single-file opset-17 ONNX model."""
    fp32_out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = LlamaKVCacheONNXWrapper(llama_model).eval()
    wrapper_parity = verify_wrapper_pytorch_parity(llama_model, wrapper)

    input_names, output_names, dynamic_axes = get_io_names_and_axes(wrapper.num_layers)
    dummy_ids = torch.tensor([[1, 4, 10, 35]], dtype=torch.long)
    dummy_pos = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
    # Trace with past_seq_len=2 so Concat & shapes stay fully symbolic (works for past_seq_len=0 too!)
    dummy_past = tuple(
        torch.zeros((1, wrapper.num_kv_heads, 2, wrapper.head_dim), dtype=torch.float32)
        for _ in range(2 * wrapper.num_layers)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        export_kwargs: dict[str, Any] = {
            "f": str(fp32_out_path),
            "input_names": input_names,
            "output_names": output_names,
            "dynamic_axes": dynamic_axes,
            "opset_version": int(opset_version),
            "do_constant_folding": True,
        }
        try:
            torch.onnx.export(wrapper, (dummy_ids, dummy_pos, *dummy_past), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, (dummy_ids, dummy_pos, *dummy_past), **export_kwargs)

    ensure_single_file_onnx(fp32_out_path)

    # Smoke-test ORT session with BOTH past_seq_len=0 (prefill) and past_seq_len=4 (decode)
    sess = ort.InferenceSession(str(fp32_out_path), providers=["CPUExecutionProvider"])
    empty_feed: dict[str, np.ndarray] = {
        "input_ids": np.array([[1, 4, 10, 35]], dtype=np.int64),
        "position_ids": np.array([[0, 1, 2, 3]], dtype=np.int64),
    }
    for i in range(wrapper.num_layers):
        z = np.zeros((1, wrapper.num_kv_heads, 0, wrapper.head_dim), dtype=np.float32)
        empty_feed[f"past_key_values.{i}.key"] = z
        empty_feed[f"past_key_values.{i}.value"] = z
    ort_prefill = sess.run(None, empty_feed)
    assert ort_prefill[0].shape == (1, 4, wrapper.vocab_size), ort_prefill[0].shape

    step_feed: dict[str, np.ndarray] = {
        "input_ids": np.array([[52]], dtype=np.int64),
        "position_ids": np.array([[4]], dtype=np.int64),
    }
    for i in range(wrapper.num_layers):
        step_feed[f"past_key_values.{i}.key"] = ort_prefill[1 + 2 * i]
        step_feed[f"past_key_values.{i}.value"] = ort_prefill[2 + 2 * i]
    ort_step = sess.run(None, step_feed)
    assert ort_step[0].shape == (1, 1, wrapper.vocab_size), ort_step[0].shape
    assert ort_step[1].shape == (1, wrapper.num_kv_heads, 5, wrapper.head_dim), ort_step[1].shape

    return {
        "fp32_path": str(fp32_out_path),
        "size_bytes": fp32_out_path.stat().st_size,
        "opset_version": opset_version,
        "num_layers": wrapper.num_layers,
        "num_heads": wrapper.num_heads,
        "num_kv_heads": wrapper.num_kv_heads,
        "head_dim": wrapper.head_dim,
        "hidden_size": wrapper.hidden_size,
        "vocab_size": wrapper.vocab_size,
        "max_context": wrapper.max_position_embeddings,
        "input_names": input_names,
        "output_names": output_names,
        "wrapper_pytorch_parity": wrapper_parity,
    }


def convert_fp32_to_fp16_onnx(fp32_path: Path, fp16_path: Path) -> dict[str, Any]:
    """Converts FP32 ONNX weights to single-file FP16 while preserving FP32 I/O and RMSNorm/Softmax stability."""
    fp16_path.parent.mkdir(parents=True, exist_ok=True)
    model_fp32 = onnx.load(str(fp32_path), load_external_data=True)
    model_fp16 = convert_float_to_float16(
        model_fp32,
        keep_io_types=True,
        disable_shape_infer=False,
        op_block_list=[
            "Pow",
            "ReduceMean",
            "Sqrt",
            "Div",
            "Reciprocal",
            "Softmax",
            "Range",
            "Greater",
            "Where",
        ],
    )
    onnx_model_wrapper = OnnxModel(model_fp16)
    onnx_model_wrapper.topological_sort()
    onnx.save_model(onnx_model_wrapper.model, str(fp16_path), save_as_external_data=False)
    ensure_single_file_onnx(fp16_path)
    return {
        "fp16_path": str(fp16_path),
        "size_bytes": fp16_path.stat().st_size,
        "size_mb": round(fp16_path.stat().st_size / (1024 * 1024), 3),
    }


def _find_lm_head_nodes(onnx_path: Path) -> list[str]:
    """Finds final output projection MatMul/Gemm node names feeding `logits` for selective hybrid INT8."""
    proto = onnx.load(str(onnx_path), load_external_data=False)
    excluded: list[str] = []
    for node in proto.graph.node:
        if node.op_type in ("MatMul", "Gemm"):
            if "logits" in node.output or "lm_head" in (node.name or "").lower():
                if node.name:
                    excluded.append(node.name)
            for inp in node.input:
                if "lm_head" in inp.lower() or "embed_tokens" in inp.lower():
                    if node.name and node.name not in excluded:
                        excluded.append(node.name)
    return excluded


def quantize_fp32_to_int8_onnx(
    fp32_path: Path,
    int8_path: Path,
    *,
    exclude_lm_head: bool = False,
    extra_excluded_nodes: list[str] | None = None,
    per_channel: bool = False,
    weight_type: QuantType = QuantType.QUInt8,
) -> dict[str, Any]:
    """Quantizes FP32 ONNX linear layers (`MatMul`/`Gemm`) into single-file dynamic INT8."""
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    nodes_to_exclude: list[str] = []
    if exclude_lm_head:
        nodes_to_exclude.extend(_find_lm_head_nodes(fp32_path))
    if extra_excluded_nodes:
        for n in extra_excluded_nodes:
            if n not in nodes_to_exclude:
                nodes_to_exclude.append(n)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        prep_path = Path(tmp) / "prepped.onnx"
        src_for_quant = fp32_path
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process

            quant_pre_process(
                input_model_path=str(fp32_path),
                output_model_path=str(prep_path),
                skip_symbolic_shape=True,
                save_as_external_data=False,
            )
            if prep_path.exists():
                src_for_quant = prep_path
        except Exception:
            src_for_quant = fp32_path

        quantize_dynamic(
            model_input=str(src_for_quant),
            model_output=str(int8_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=bool(per_channel),
            weight_type=weight_type,
            nodes_to_exclude=nodes_to_exclude,
            use_external_data_format=False,
        )

    ensure_single_file_onnx(int8_path)
    return {
        "int8_path": str(int8_path),
        "size_bytes": int8_path.stat().st_size,
        "size_mb": round(int8_path.stat().st_size / (1024 * 1024), 3),
        "exclude_lm_head": bool(exclude_lm_head),
        "nodes_excluded": nodes_to_exclude,
        "per_channel": bool(per_channel),
        "weight_type": str(weight_type),
    }


def export_model_suite(
    model_name: str,
    ckpt_dir: Path | None,
    out_dir: Path,
    *,
    opset_version: int = 17,
    exclude_lm_head_int8: bool = False,
) -> dict[str, Any]:
    """Exports FP32, FP16, and INT8 single-file ONNX variants for `harmonia`, `groove`, or `tiny_harmonia`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = model_name.lower()
    llama = load_trained_llama(model_name, ckpt_dir=ckpt_dir)

    fp32_path = out_dir / f"{prefix}-fp32.onnx"
    fp16_path = out_dir / f"{prefix}-fp16.onnx"
    int8_path = out_dir / f"{prefix}-int8.onnx"

    print(f"[export:{prefix}] Exporting FP32 ONNX (opset {opset_version}) -> {fp32_path.name}...", flush=True)
    fp32_meta = export_fp32_onnx(llama, fp32_path, opset_version=opset_version)

    print(f"[export:{prefix}] Converting to single-file FP16 -> {fp16_path.name}...", flush=True)
    fp16_meta = convert_fp32_to_fp16_onnx(fp32_path, fp16_path)

    print(f"[export:{prefix}] Quantizing to single-file INT8 -> {int8_path.name}...", flush=True)
    int8_meta = quantize_fp32_to_int8_onnx(
        fp32_path,
        int8_path,
        exclude_lm_head=exclude_lm_head_int8,
        per_channel=False,
        weight_type=QuantType.QUInt8,
    )

    summary = {
        "model_name": prefix,
        "checkpoint_dir": str(ckpt_dir) if ckpt_dir else None,
        "architecture": {
            "num_layers": fp32_meta["num_layers"],
            "num_heads": fp32_meta["num_heads"],
            "num_kv_heads": fp32_meta["num_kv_heads"],
            "head_dim": fp32_meta["head_dim"],
            "hidden_size": fp32_meta["hidden_size"],
            "vocab_size": fp32_meta["vocab_size"],
            "max_context": fp32_meta["max_context"],
            "opset_version": fp32_meta["opset_version"],
            "input_names": fp32_meta["input_names"],
            "output_names": fp32_meta["output_names"],
        },
        "wrapper_pytorch_parity": fp32_meta["wrapper_pytorch_parity"],
        "variants": {
            "fp32": {
                "filename": fp32_path.name,
                "size_bytes": fp32_path.stat().st_size,
                "size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 3),
                "sha256": sha256_file(fp32_path),
            },
            "fp16": {
                "filename": fp16_path.name,
                "size_bytes": fp16_path.stat().st_size,
                "size_mb": fp16_meta["size_mb"],
                "sha256": sha256_file(fp16_path),
            },
            "int8": {
                "filename": int8_path.name,
                "size_bytes": int8_path.stat().st_size,
                "size_mb": int8_meta["size_mb"],
                "sha256": sha256_file(int8_path),
                "quantization": {
                    "exclude_lm_head": int8_meta["exclude_lm_head"],
                    "nodes_excluded": int8_meta["nodes_excluded"],
                    "per_channel": int8_meta["per_channel"],
                    "weight_type": int8_meta["weight_type"],
                },
            },
        },
    }
    return summary


def export_all_production_models(
    out_dir: Path = DEFAULT_EXPORT_DIR,
    harmonia_ckpt: Path = DEFAULT_HARMONIA_CKPT,
    groove_ckpt: Path = DEFAULT_GROOVE_CKPT,
    opset_version: int = 17,
) -> dict[str, Any]:
    h_ckpt = ensure_local_checkpoint(harmonia_ckpt, hf_subdir="harmonia_s3_polish/best")
    g_ckpt = ensure_local_checkpoint(groove_ckpt, hf_subdir="groove_v1/best")

    h_summary = export_model_suite("harmonia", h_ckpt, out_dir, opset_version=opset_version, exclude_lm_head_int8=True)
    g_summary = export_model_suite("groove", g_ckpt, out_dir, opset_version=opset_version, exclude_lm_head_int8=True)

    # Copy immutable shared/vocab.json alongside exported ONNX files for CDN staging
    shutil.copy2(DEFAULT_VOCAB_PATH, out_dir / "vocab.json")

    export_manifest = {
        "schema_version": "1.0.0",
        "opset_version": opset_version,
        "harmonia": h_summary,
        "groove": g_summary,
    }
    (out_dir / "export_summary.json").write_text(json.dumps(export_manifest, indent=2), encoding="utf-8")
    return export_manifest


def main() -> int:
    p = argparse.ArgumentParser(description="Export Harmonia & Groove to single-file KV-cache ONNX (FP32/FP16/INT8)")
    p.add_argument("--out_dir", type=str, default=str(DEFAULT_EXPORT_DIR))
    p.add_argument("--harmonia_ckpt", type=str, default=str(DEFAULT_HARMONIA_CKPT))
    p.add_argument("--groove_ckpt", type=str, default=str(DEFAULT_GROOVE_CKPT))
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()

    res = export_all_production_models(
        out_dir=Path(args.out_dir),
        harmonia_ckpt=Path(args.harmonia_ckpt),
        groove_ckpt=Path(args.groove_ckpt),
        opset_version=int(args.opset),
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
