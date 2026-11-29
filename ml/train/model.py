"""LlamaForCausalLM architecture factories for Harmonia (~25.9M) & Groove (~3.3M) (Bab 5.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from transformers import LlamaConfig, LlamaForCausalLM

DEFAULT_VOCAB_PATH = Path(__file__).resolve().parents[2] / "shared" / "vocab.json"


def load_vocab_meta(vocab_path: Path | str = DEFAULT_VOCAB_PATH) -> dict[str, Any]:
    raw = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    return {
        "harmonia_vocab_size": len(raw["harmonia"]["tokens"]),
        "groove_vocab_size": len(raw["groove"]["tokens"]),
        "harmonia_tokens": raw["harmonia"]["tokens"],
        "groove_tokens": raw["groove"]["tokens"],
        "groove_velocity_centers": raw["groove"]["velocity_centers"],
        "harmonia_max_context": int(raw["harmonia"]["max_context"]),
        "groove_max_context": int(raw["groove"]["max_context"]),
    }


def build_model_config(
    model_name: str,
    vocab_path: Path | str = DEFAULT_VOCAB_PATH,
    overrides: dict[str, Any] | None = None,
) -> LlamaConfig:
    """Builds LlamaConfig (RoPE, SwiGLU, RMSNorm, Pre-Norm, SDPA, tie_word_embeddings=True)."""
    meta = load_vocab_meta(vocab_path)
    name = model_name.lower()

    if name == "harmonia":
        cfg_kwargs: dict[str, Any] = {
            "vocab_size": meta["harmonia_vocab_size"],
            "hidden_size": 512,
            "intermediate_size": 1408,
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "attention_dropout": 0.10,
            "tie_word_embeddings": True,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "use_cache": False,
        }
    elif name == "groove":
        cfg_kwargs = {
            "vocab_size": meta["groove_vocab_size"],
            "hidden_size": 256,
            "intermediate_size": 704,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "attention_dropout": 0.15,
            "tie_word_embeddings": True,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "use_cache": False,
        }
    elif name == "tiny_harmonia":
        cfg_kwargs = {
            "vocab_size": meta["harmonia_vocab_size"],
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "attention_dropout": 0.0,
            "tie_word_embeddings": True,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "use_cache": False,
        }
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    if overrides:
        cfg_kwargs.update(overrides)

    cfg = LlamaConfig(**cfg_kwargs)
    # Force PyTorch native F.scaled_dot_product_attention (T4 Turing sm_75 safe; never flash_attention_2)
    cfg._attn_implementation = "sdpa"
    return cfg


def build_model(
    model_name: str,
    vocab_path: Path | str = DEFAULT_VOCAB_PATH,
    overrides: dict[str, Any] | None = None,
) -> LlamaForCausalLM:
    cfg = build_model_config(model_name, vocab_path=vocab_path, overrides=overrides)
    model = LlamaForCausalLM(cfg)
    # Explicitly guarantee weight tying
    model.tie_weights()
    return model


def count_parameters(model: LlamaForCausalLM) -> int:
    """Returns unique trainable parameter count (accounting for tied embeddings)."""
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total
