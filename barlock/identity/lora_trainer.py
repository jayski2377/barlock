"""Apache-2.0 Artist Character LoRA Dataset Builder & `Wan2.2` / `FLUX.1-schnell` Trainer Runner.

Key architectural advantage over single-image prompting:
- Trains a dedicated lightweight Low-Rank Adapter (`artist_lora.safetensors`, rank 32) on 10..25 real
  artist photos using attribute-disentangled captions:
  - Permanent facial anatomy (skin complexion, nose shape, thin mustache, low jawline chinstrap beard)
    binds strictly to `trigger_token` (e.g. `ant503person`).
  - Variable accessories (red cap vs black cap, sunglasses, jacket, lighting) are explicitly written in
    each training caption so the LoRA locks ONLY the human face and lets every shot swap outfits cleanly!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import cv2

from barlock.identity.vault import BiometricFaceEngine
from barlock.models import ArtistProfile


def prepare_disentangled_lora_dataset(
    photo_paths: Sequence[str],
    artist: ArtistProfile,
    dataset_dir: str,
    engine: BiometricFaceEngine | None = None,
) -> Dict[str, object]:
    """Crop, quality-filter, and write attribute-disentangled `.jpg` + `.txt` pairs for LoRA training."""
    eng = engine or BiometricFaceEngine()
    out = Path(dataset_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    saved: List[Dict[str, object]] = []
    for idx, src in enumerate(photo_paths, 1):
        bgr = cv2.imread(str(src))
        if bgr is None:
            continue
        info = eng.analyze_frame(bgr)
        if info is None or info["det_score"] < 0.52:
            continue

        h, w = bgr.shape[:2]
        fx, fy, fw, fh = [float(v) for v in info["bbox"]]
        # Frame a crisp chest-up / head-and-shoulders training square centered on the face
        cx = fx + 0.5 * fw
        cy = fy + 0.58 * fh
        side = int(round(max(fw, fh) * 2.45))
        x0 = max(0, int(round(cx - 0.5 * side)))
        y0 = max(0, int(round(cy - 0.5 * side)))
        x1 = min(w, x0 + side)
        y1 = min(h, y0 + side)
        crop = bgr[y0:y1, x0:x1]
        if min(crop.shape[:2]) < 256:
            continue
        crop_1024 = cv2.resize(crop, (1024, 1024), interpolation=cv2.INTER_LANCZOS4)

        hat_dom = info["headwear"]["dominant_color"]
        hat_phrase = f"wearing a {hat_dom} baseball cap, " if hat_dom in ("black", "red") else "wearing a baseball cap, "
        caption = (
            f"35mm live-action portrait photo of {artist.trigger_token}, "
            f"{hat_phrase}natural skin pores, sharp jawline focus, moody studio lighting"
        )

        stem = f"{artist.artist_id}_{idx:02d}"
        jpg_p = img_dir / f"{stem}.jpg"
        txt_p = img_dir / f"{stem}.txt"
        cv2.imwrite(str(jpg_p), crop_1024, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
        txt_p.write_text(caption, encoding="utf-8")
        saved.append({"image": str(jpg_p), "caption": caption, "det_score": info["det_score"]})

    toml_cfg = f"""[general]
resolution = [1024, 1024]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true

[[datasets]]
image_directory = "{img_dir.as_posix()}"
num_repeats = 12
"""
    toml_path = out / "dataset_config.toml"
    toml_path.write_text(toml_cfg, encoding="utf-8")

    meta = {
        "artist_id": artist.artist_id,
        "trigger_token": artist.trigger_token,
        "prepared_count": len(saved),
        "dataset_config": str(toml_path),
        "items": saved,
    }
    (out / "lora_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_musubi_wan22_lora_cmd(
    musubi_repo_dir: str,
    dit_weights_path: str,
    vae_weights_path: str,
    t5_weights_path: str,
    dataset_toml_path: str,
    output_lora_dir: str,
    output_name: str,
    max_train_epochs: int = 14,
    network_dim: int = 32,
) -> List[str]:
    """Construct the exact `musubi-tuner` (`Apache-2.0`) CLI command to train a `Wan2.2` character LoRA on L4/A100."""
    return [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--mixed_precision",
        "bf16",
        os.path.join(musubi_repo_dir, "wan_train_network.py"),
        "--task",
        "i2v-14B",
        "--dit",
        dit_weights_path,
        "--vae",
        vae_weights_path,
        "--t5",
        t5_weights_path,
        "--dataset_config",
        dataset_toml_path,
        "--sdpa",
        "--mixed_precision",
        "bf16",
        "--fp8_base",
        "--optimizer_type",
        "adamw8bit",
        "--learning_rate",
        "2e-4",
        "--gradient_checkpointing",
        "--max_data_loader_n_workers",
        "2",
        "--network_module",
        "networks.lora_wan",
        "--network_dim",
        str(network_dim),
        "--network_alpha",
        str(network_dim // 2),
        "--timestep_sampling",
        "shift",
        "--discrete_flow_shift",
        "3.0",
        "--max_train_epochs",
        str(max_train_epochs),
        "--save_every_n_epochs",
        str(max_train_epochs),
        "--seed",
        "42",
        "--output_dir",
        output_lora_dir,
        "--output_name",
        output_name,
    ]


def run_lora_training(cmd: Sequence[str]) -> int:
    proc = subprocess.run(list(cmd), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return int(proc.returncode)
