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
    "restore_cinema_detail": ("barlock.synthesis.upscale", "restore_cinema_detail"),
    "restore_video_cinema_detail": ("barlock.synthesis.upscale", "restore_video_cinema_detail"),
    "LONGCAT_STANDARD_NEGATIVE_PROMPT": ("barlock.synthesis.longcat_avatar", "LONGCAT_STANDARD_NEGATIVE_PROMPT"),
    "LongCatVocalMode": ("barlock.synthesis.longcat_avatar", "LongCatVocalMode"),
    "LongCatRenderSpec": ("barlock.synthesis.longcat_avatar", "LongCatRenderSpec"),
    "sanitize_longcat_motion_prompt": ("barlock.synthesis.longcat_avatar", "sanitize_longcat_motion_prompt"),
    "build_expressive_rap_motion_prompt": ("barlock.synthesis.longcat_avatar", "build_expressive_rap_motion_prompt"),
    "compute_auto_dual_speaker_split": ("barlock.synthesis.longcat_avatar", "compute_auto_dual_speaker_split"),
    "verify_dry_vocal_zero_lag": ("barlock.synthesis.longcat_avatar", "verify_dry_vocal_zero_lag"),
    "select_longcat_vocal_mode": ("barlock.synthesis.longcat_avatar", "select_longcat_vocal_mode"),
    "prepare_preroll_agc_driving_stem": ("barlock.synthesis.longcat_avatar", "prepare_preroll_agc_driving_stem"),
    "build_dual_speaker_masks": ("barlock.synthesis.longcat_avatar", "build_dual_speaker_masks"),
    "compute_zero_clone_ref_attn_weighted_mean": ("barlock.synthesis.longcat_avatar", "compute_zero_clone_ref_attn_weighted_mean"),
    "trim_preroll_frames_exact": ("barlock.synthesis.longcat_avatar", "trim_preroll_frames_exact"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
