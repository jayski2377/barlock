"""Commercial-safe artist biometric vault and character LoRA trainer."""
from barlock.identity.lora_trainer import build_musubi_wan22_lora_cmd, prepare_disentangled_lora_dataset, run_lora_training
from barlock.identity.vault import (
    BiometricFaceEngine,
    build_artist_vault,
    extract_lower_face_signature,
    inspect_headwear_region,
    measure_mouth_aperture,
    score_beard_continuity,
)

__all__ = [
    "BiometricFaceEngine",
    "build_artist_vault",
    "build_musubi_wan22_lora_cmd",
    "extract_lower_face_signature",
    "inspect_headwear_region",
    "measure_mouth_aperture",
    "prepare_disentangled_lora_dataset",
    "run_lora_training",
    "score_beard_continuity",
]
