"""Native vocal-to-video and cinema synthesis runners."""
from barlock.synthesis.engines import (
    LocalGPUSynthWorker,
    SelfHealingRenderOrchestrator,
    compose_shot_prompt,
    slice_dry_vocal_wav,
)

__all__ = [
    "LocalGPUSynthWorker",
    "SelfHealingRenderOrchestrator",
    "compose_shot_prompt",
    "slice_dry_vocal_wav",
]
