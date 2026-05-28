"""
CAT adapter utilities: VAE LoRA injection + state-dict key mapping + weight loading.

Provides:
- build_cat_vae_lora_config(cat_adapter_rank, target_module)
- load_cat_adapter_state_dict(path)
- load_cat_adapter_into_vae(vae, path, cat_adapter_rank, target_module, strict=True)

Key mapping from saved checkpoint to PEFT-compatible names:
  1. Keep only keys prefixed with "vae.", then strip the prefix.
  2. "lora.up"   -> "lora_B"
  3. "lora.down" -> "lora_A"
"""

from __future__ import annotations

from typing import Dict, Literal

import torch
from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
from safetensors.torch import load_file

TargetModule = Literal["encoder", "decoder", "both"]


def build_cat_vae_lora_config(cat_adapter_rank: int, target_module: TargetModule) -> LoraConfig:
    if target_module == "encoder":
        return LoraConfig(
            r=cat_adapter_rank,
            lora_alpha=cat_adapter_rank,
            init_lora_weights="gaussian",
            target_modules=".*encoder.*(conv|conv1|conv2|to_q|to_k|to_v|to_out\\.0)$",
        )
    if target_module == "decoder":
        return LoraConfig(
            r=cat_adapter_rank,
            lora_alpha=cat_adapter_rank,
            init_lora_weights="gaussian",
            target_modules=".*decoder.*(conv|conv1|conv2|to_q|to_k|to_v|to_out\\.0)$",
        )
    if target_module == "both":
        return LoraConfig(
            r=cat_adapter_rank,
            lora_alpha=cat_adapter_rank,
            init_lora_weights="gaussian",
            target_modules=["conv", "conv1", "conv2", "to_q", "to_k", "to_v", "to_out.0"],
        )
    raise ValueError(f"Invalid target_module: {target_module!r}. Must be one of: encoder/decoder/both.")


def load_cat_adapter_state_dict(cat_adapter_path: str) -> Dict[str, torch.Tensor]:
    raw = load_file(cat_adapter_path)
    mapped = {k.replace("vae.", ""): v for k, v in raw.items() if k.startswith("vae.")}
    mapped = {k.replace("lora.up", "lora_B") if "lora.up" in k else k: v for k, v in mapped.items()}
    mapped = {k.replace("lora.down", "lora_A") if "lora.down" in k else k: v for k, v in mapped.items()}
    return mapped


def load_cat_adapter_into_vae(
    vae: torch.nn.Module,
    cat_adapter_path: str,
    cat_adapter_rank: int,
    target_module: TargetModule,
    *,
    strict: bool = True,
) -> torch.nn.Module:
    vae_lora_config = build_cat_vae_lora_config(cat_adapter_rank=cat_adapter_rank, target_module=target_module)
    vae = inject_adapter_in_model(vae_lora_config, vae)

    peft_state_dict = load_cat_adapter_state_dict(cat_adapter_path)
    outcome = set_peft_model_state_dict(vae, peft_state_dict)

    if strict and getattr(outcome, "unexpected_keys", None):
        raise AssertionError(f"Unexpected keys when loading CAT adapter: {outcome.unexpected_keys}")

    return vae
