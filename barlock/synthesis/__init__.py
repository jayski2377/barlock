"""Native vocal-to-video, biometric keyframe generation, LoRA merging, and neural super-resolution."""
from barlock.synthesis.engines import (
    LocalGPUSynthWorker,
    SelfHealingRenderOrchestrator,
    compose_shot_prompt,
    slice_dry_vocal_wav,
)
from barlock.synthesis.keyframes import OpenSourceKeyframeGenerator
from barlock.synthesis.lora_merge import merge_lora_safetensors_in_place, unmerge_lora_records
from barlock.synthesis.upscale import NeuralVideoUpscaler

__all__ = [
    "LocalGPUSynthWorker",
    "NeuralVideoUpscaler",
    "OpenSourceKeyframeGenerator",
    "SelfHealingRenderOrchestrator",
    "compose_shot_prompt",
    "merge_lora_safetensors_in_place",
    "slice_dry_vocal_wav",
    "unmerge_lora_records",
]
