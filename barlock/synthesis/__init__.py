"""Native vocal-to-video, biometric keyframe generation, LoRA merging, and neural super-resolution."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "LocalGPUSynthWorker": ("barlock.synthesis.engines", "LocalGPUSynthWorker"),
    "SelfHealingRenderOrchestrator": ("barlock.synthesis.engines", "SelfHealingRenderOrchestrator"),
    "compose_shot_prompt": ("barlock.synthesis.engines", "compose_shot_prompt"),
    "slice_dry_vocal_wav": ("barlock.synthesis.engines", "slice_dry_vocal_wav"),
    "OpenSourceKeyframeGenerator": ("barlock.synthesis.keyframes", "OpenSourceKeyframeGenerator"),
    "merge_lora_safetensors_in_place": ("barlock.synthesis.lora_merge", "merge_lora_safetensors_in_place"),
    "unmerge_lora_records": ("barlock.synthesis.lora_merge", "unmerge_lora_records"),
    "PERFORMANCE_MOTION_STYLES": ("barlock.synthesis.motion_library", "PERFORMANCE_MOTION_STYLES"),
    "render_retargeted_wan_pose_mp4": ("barlock.synthesis.motion_library", "render_retargeted_wan_pose_mp4"),
    "select_vocal_motion_style": ("barlock.synthesis.motion_library", "select_vocal_motion_style"),
    "NeuralVideoUpscaler": ("barlock.synthesis.upscale", "NeuralVideoUpscaler"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
