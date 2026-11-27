"""In-Memory `.safetensors` LoRA Weight Merger for `Wan2.2-S2V-14B`, `Wan2.2-I2V-A14B`, and `LightX2V` (`barlock/synthesis/lora_merge.py`).

Why this exists:
Upstream `Wan-Video/Wan2.2/generate.py` does NOT expose a `--lora_dir` flag on `s2v-14B`.
This module fuses `.safetensors` Low-Rank Adapters (both `LightX2V` 4-step distillation LoRAs and
`musubi-tuner` / `peft` character LoRAs) directly into PyTorch `nn.Linear` weights in GPU/CPU RAM,
and optionally records deltas so character LoRA scales can be adjusted between shots without reloading
28 GB of base DiT weights!
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple


def _normalize_module_key(raw_key: str) -> str:
    k = raw_key
    for prefix in (
        "diffusion_model.",
        "transformer.",
        "model.diffusion_model.",
        "lora_unet_",
        "base_model.model.",
    ):
        if k.startswith(prefix):
            k = k[len(prefix) :]
    for suffix in (
        ".lora_down.weight",
        ".lora_up.weight",
        ".lora_A.weight",
        ".lora_B.weight",
        ".lora_A.default.weight",
        ".lora_B.default.weight",
        ".alpha",
    ):
        if k.endswith(suffix):
            k = k[: -len(suffix)]
    # `musubi-tuner` replaces dots in block paths with underscores (`blocks_0_self_attn_q` -> `blocks.0.self_attn.q`)
    if "_" in k and "." not in k and k.startswith("blocks_"):
        parts = k.split("_")
        # blocks_<idx>_<sub...>
        if len(parts) >= 4 and parts[1].isdigit():
            blk_idx = parts[1]
            rest = "_".join(parts[2:])
            for comp in ("self_attn", "cross_attn", "audio_cross_attn", "ffn"):
                if rest.startswith(comp + "_"):
                    leaf = rest[len(comp) + 1 :].replace("_", ".")
                    return f"blocks.{blk_idx}.{comp}.{leaf}"
    return k


def merge_lora_safetensors_in_place(
    model,
    safetensors_path: str,
    scale: float = 1.0,
) -> Tuple[int, List[Tuple[object, object]]]:
    """Fuse a `.safetensors` LoRA file into `model`'s `nn.Linear` / `nn.Conv*` layers in place.

    Returns `(applied_layer_count, undo_records)` where `undo_records` can be passed to
    `unmerge_lora_records(undo_records)` to cleanly restore exact original weights.
    """
    import torch
    from safetensors.torch import load_file

    p = Path(safetensors_path)
    if not p.exists():
        raise FileNotFoundError(f"LoRA file not found: {safetensors_path}")

    sd = load_file(str(p), device="cpu")
    downs: Dict[str, torch.Tensor] = {}
    ups: Dict[str, torch.Tensor] = {}
    alphas: Dict[str, float] = {}

    for k, v in sd.items():
        norm_k = _normalize_module_key(k)
        if k.endswith((".lora_down.weight", ".lora_A.weight", ".lora_A.default.weight")):
            downs[norm_k] = v
        elif k.endswith((".lora_up.weight", ".lora_B.weight", ".lora_B.default.weight")):
            ups[norm_k] = v
        elif k.endswith(".alpha"):
            alphas[norm_k] = float(v.item())

    module_map = dict(model.named_modules())
    applied = 0
    undo_records: List[Tuple[object, object]] = []

    with torch.no_grad():
        for norm_k, down_w in downs.items():
            up_w = ups.get(norm_k)
            if up_w is None:
                continue
            target_mod = module_map.get(norm_k)
            if target_mod is None or not hasattr(target_mod, "weight"):
                continue

            w_param = target_mod.weight
            rank = down_w.shape[0]
            alpha = alphas.get(norm_k, float(rank))
            eff_scale = float(scale) * (alpha / float(max(1, rank)))

            dev = w_param.device
            orig_dtype = w_param.dtype
            if down_w.ndim == 2 and up_w.ndim == 2:
                delta = (up_w.to(device=dev, dtype=torch.float32) @ down_w.to(device=dev, dtype=torch.float32)) * eff_scale
            else:
                delta = (
                    up_w.flatten(1).to(device=dev, dtype=torch.float32)
                    @ down_w.flatten(1).to(device=dev, dtype=torch.float32)
                ).view_as(w_param) * eff_scale

            if delta.shape != w_param.shape:
                continue

            # Support FP8 or BF16/FP16 base weights cleanly
            if orig_dtype in (torch.float16, torch.bfloat16, torch.float32):
                delta_cast = delta.to(dtype=orig_dtype)
                w_param.data.add_(delta_cast)
                undo_records.append((w_param, delta_cast.cpu()))
            else:
                updated = (w_param.data.to(torch.float32) + delta).to(orig_dtype)
                prev_cpu = w_param.data.cpu().clone()
                w_param.data.copy_(updated)
                undo_records.append((w_param, ("restore_exact", prev_cpu)))
            applied += 1

    return applied, undo_records


def unmerge_lora_records(undo_records: List[Tuple[object, object]]) -> None:
    """Revert an in-place LoRA merge using the `undo_records` returned by `merge_lora_safetensors_in_place`."""
    import torch

    with torch.no_grad():
        for w_param, payload in reversed(undo_records):
            if isinstance(payload, tuple) and len(payload) == 2 and payload[0] == "restore_exact":
                w_param.data.copy_(payload[1].to(device=w_param.device))
            else:
                w_param.data.sub_(payload.to(device=w_param.device, dtype=w_param.dtype))  # type: ignore[union-attr]
