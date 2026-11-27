"""Native vocal-to-video, biometric keyframe generation, LoRA merging, and neural super-resolution."""
from barlock.synthesis.engines import (
    LocalGPUSynthWorker,
    SelfHealingRenderOrchestrator,
    compose_shot_prompt,
    slice_dry_vocal_wav,
)
from barlock.synthesis.keyframes import OpenSourceKeyframeGenerator
from barlock.synthesis.lora_merge import merge_lora_safetensors_in_place, unmerge_lora_records
from barlock.synthesis.motion_library import (
    PERFORMANCE_MOTION_STYLES,
    render_retargeted_wan_pose_mp4,
    select_vocal_motion_style,
)
from barlock.synthesis.upscale import NeuralVideoUpscaler

__all__ = [
    "LocalGPUSynthWorker",
    "NeuralVideoUpscaler",
    "OpenSourceKeyframeGenerator",
    "PERFORMANCE_MOTION_STYLES",
    "SelfHealingRenderOrchestrator",
    "compose_shot_prompt",
    "merge_lora_safetensors_in_place",
    "render_retargeted_wan_pose_mp4",
    "select_vocal_motion_style",
    "slice_dry_vocal_wav",
    "unmerge_lora_records",
]
