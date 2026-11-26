"""Dual-Engine Native 14B Vocal-to-Video & Cinema Synthesis Orchestrator (Apache-2.0 stack).

Replaces buggy 2D mouth-box paste-back (`Wav2Lip` / `LatentSync` / `MuseTalk`) with full-frame
audio-conditioned Video Diffusion Transformers:
1. `Wan2.2-S2V-14B` + `LightX2V` 4-Step Distillation (`Apache-2.0`):
   Synthesizes waist-up and three-quarter rap/singing performances where jawbone, lips, teeth,
   chinstrap beard, head nod, and shoulder rhythm are driven simultaneously by the 16kHz dry vocal.
2. `MeiGen-AI/InfiniteTalk` + `LightX2V` 4-Step + TeaCache (`Apache-2.0`):
   Handles sustained close-up hooks AND Real-Human Motion Transfer (passing a phone/webcam driver clip).
3. `Wan2.2-I2V-A14B` (`Apache-2.0`):
   Synthesizes widescreen/vertical cutaway action shots.
4. Self-Healing QA Retry Loop:
   Every rendered clip is scored immediately by `ClipQualityInspector`. If face match, chinstrap beard
   continuity, headwear color, or lip-to-vocal correlation fails, the orchestrator automatically shifts
   seed, widens framing to `waist_up`, and increases Artist LoRA weight (`0.85 -> 0.95`) up to `max_attempts`.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import httpx
import imageio_ffmpeg
import librosa
import numpy as np
import soundfile as sf

from barlock.models import ArtistProfile, FramingStyle, QAResult, ShotKind, ShotSpec, SynthBackend
from barlock.qa.inspector import ClipQualityInspector


def slice_dry_vocal_wav(dry_vocal_16k_path: str, start_sec: float, duration_sec: float, out_wav: str, tail_pad_sec: float = 0.16) -> str:
    """Slice exact `[start_sec, start_sec + duration_sec]` from 16kHz dry vocal with clean silent tail pad."""
    wav, _ = librosa.load(dry_vocal_16k_path, sr=16000, mono=True)
    s0 = max(0, int(round(start_sec * 16000)))
    target_len = int(round((duration_sec + tail_pad_sec) * 16000))
    seg = wav[s0 : min(len(wav), s0 + int(round(duration_sec * 16000)))]
    if len(seg) < target_len:
        seg = np.pad(seg, (0, target_len - len(seg)))
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, seg.astype(np.float32), 16000, subtype="PCM_16")
    return out_wav


def compose_shot_prompt(artist: ArtistProfile, shot: ShotSpec, wider_retry: bool = False) -> str:
    if shot.kind == ShotKind.CINEMA_ACTION:
        return (
            f"Single unbroken live-action 35mm anamorphic cinema shot, no scene cuts. "
            f"{shot.camera_motion}. {shot.environment_prompt}. Rich night contrast, natural film grain, zero text or logos."
        )

    look = next((lk for lk in artist.wardrobe_looks if lk.look_id == shot.look_id), None)
    wardrobe_txt = (
        f"wearing {look.headwear}, {look.eyewear}, {look.garments}, and {look.jewelry}"
        if look
        else f"wearing {artist.eyewear_style}"
    )
    framing_txt = (
        "Waist-up medium wide 35mm framing with full cap crown and torso clearly visible"
        if (wider_retry or shot.framing == FramingStyle.WAIST_UP)
        else "Chest-up medium 35mm framing with full cap crown clearly visible"
    )
    beard_txt = f" Keep {artist.facial_hair_notes} sharp and unchanged." if artist.facial_hair_notes else ""
    return (
        f"Single unbroken live-action 35mm music video performance shot of {artist.trigger_token}, no scene cuts. "
        f"{framing_txt}. {shot.camera_motion}. {artist.stage_name} {wardrobe_txt}, performing expressive rap vocals "
        f"with natural head nod on the beat in {shot.environment_prompt}.{beard_txt} Hands stay below chest level, "
        f"crisp natural teeth and lip articulation, zero text or logos."
    )


class LocalGPUSynthWorker:
    """Executes `Wan2.2-S2V-14B`, `InfiniteTalk`, and `FlashVSR` directly on a 24GB+ L4 / RTX 4090 / A100 GPU."""

    def __init__(
        self,
        weights_root: str = "/weights",
        wan_repo: str = "/opt/Wan2.2",
        infinitetalk_repo: str = "/opt/InfiniteTalk",
        use_lightx2v_4step: bool = True,
    ):
        self.weights_root = Path(weights_root)
        self.wan_repo = Path(wan_repo)
        self.infinitetalk_repo = Path(infinitetalk_repo)
        self.use_lightx2v_4step = use_lightx2v_4step
        self.ff = imageio_ffmpeg.get_ffmpeg_exe()

    def render_raw_shot(
        self,
        artist: ArtistProfile,
        shot: ShotSpec,
        keyframe_jpg: str,
        vocal_slice_wav: Optional[str],
        out_mp4: str,
        seed: int = 1247,
        lora_scale: float = 0.88,
        wider_retry: bool = False,
        driver_video_mp4: Optional[str] = None,
    ) -> str:
        prompt = compose_shot_prompt(artist, shot, wider_retry=wider_retry)
        tmp_raw = out_mp4 + f".raw_{seed}.mp4"

        if shot.kind == ShotKind.CINEMA_ACTION:
            cmd = [
                sys.executable,
                str(self.wan_repo / "generate.py"),
                "--task", "i2v-A14B",
                "--size", "1280*720",
                "--ckpt_dir", str(self.weights_root / "Wan2.2-I2V-A14B"),
                "--offload_model", "True",
                "--convert_model_dtype",
                "--sample_steps", "4" if self.use_lightx2v_4step else "20",
                "--base_seed", str(seed),
                "--image", keyframe_jpg,
                "--prompt", prompt,
                "--save_file", tmp_raw,
            ]
        elif shot.backend == SynthBackend.INFINITETALK_14B or driver_video_mp4:
            input_json = Path(tempfile.gettempdir()) / f"it_{shot.shot_id}_{seed}.json"
            payload: Dict[str, object] = {"prompt": prompt, "cond_audio": {"person1": vocal_slice_wav}}
            if driver_video_mp4:
                payload["cond_video"] = driver_video_mp4
            else:
                payload["cond_video"] = keyframe_jpg
            input_json.write_text(json.dumps(payload), encoding="utf-8")
            cmd = [
                sys.executable,
                str(self.infinitetalk_repo / "generate_infinitetalk.py"),
                "--ckpt_dir", str(self.weights_root / "Wan2.1-I2V-14B-480P"),
                "--wav2vec_dir", str(self.weights_root / "chinese-wav2vec2-base"),
                "--infinitetalk_dir", str(self.weights_root / "InfiniteTalk" / "single" / "infinitetalk.safetensors"),
                "--input_json", str(input_json),
                "--size", "infinitetalk-720",
                "--sample_steps", "4" if self.use_lightx2v_4step else "16",
                "--mode", "streaming",
                "--motion_frame", "9",
                "--use_teacache",
                "--base_seed", str(seed),
                "--save_file", tmp_raw,
            ]
            if self.use_lightx2v_4step:
                cmd.extend(["--lora_dir", str(self.weights_root / "LightX2V" / "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"), "--lora_scale", "1.0"])
        else:
            # Primary engine: Wan2.2-S2V-14B Native Vocal-to-Video
            cmd = [
                sys.executable,
                str(self.wan_repo / "generate.py"),
                "--task", "s2v-14B",
                "--size", "1024*704",
                "--ckpt_dir", str(self.weights_root / "Wan2.2-S2V-14B"),
                "--offload_model", "True",
                "--convert_model_dtype",
                "--sample_steps", "4" if self.use_lightx2v_4step else "20",
                "--base_seed", str(seed),
                "--image", keyframe_jpg,
                "--audio", str(vocal_slice_wav),
                "--prompt", prompt,
                "--save_file", tmp_raw,
            ]
            if artist.lora_safetensors and Path(artist.lora_safetensors).exists():
                cmd.extend(["--lora_dir", artist.lora_safetensors, "--lora_scale", f"{lora_scale:.2f}"])

        proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode != 0:
            raise RuntimeError(f"Synthesis failed on {shot.shot_id}: {(proc.stderr or proc.stdout)[-500:]}")

        # Cinema 1080p Lanczos4 + unsharp + subtle 35mm film grain polish
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        vf = "scale=1920:1080:flags=lanczos,unsharp=5:5:0.42:5:5:0.0,noise=alls=2:allf=t+u,format=yuv420p"
        subprocess.run(
            [
                self.ff, "-nostdin", "-loglevel", "error", "-y", "-i", tmp_raw,
                "-vf", vf, "-r", "25", "-an",
                "-c:v", "libx264", "-preset", "fast", "-crf", "16", out_mp4,
            ],
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if os.path.exists(tmp_raw):
            os.remove(tmp_raw)
        return out_mp4


class SelfHealingRenderOrchestrator:
    """Runs synthesis locally or via remote Cloud Run L4 / Colab GPU worker with 3-Gate QA auto-retry."""

    def __init__(
        self,
        artist: ArtistProfile,
        inspector: ClipQualityInspector,
        dry_vocal_16k_path: str,
        local_worker: Optional[LocalGPUSynthWorker] = None,
        remote_worker_url: Optional[str] = None,
        remote_api_key: Optional[str] = None,
        max_attempts: int = 3,
    ):
        self.artist = artist
        self.inspector = inspector
        self.dry_vocal_16k_path = dry_vocal_16k_path
        self.local_worker = local_worker
        self.remote_worker_url = remote_worker_url.rstrip("/") if remote_worker_url else None
        self.remote_api_key = remote_api_key
        self.max_attempts = max_attempts

    def render_and_verify_shot(self, shot: ShotSpec, out_mp4: str, driver_video_mp4: Optional[str] = None) -> Tuple[str, QAResult]:
        if not shot.keyframe_path or not Path(shot.keyframe_path).exists():
            raise FileNotFoundError(f"Missing verified keyframe for {shot.shot_id}: {shot.keyframe_path}")

        tmp_wav = None
        if shot.kind != ShotKind.CINEMA_ACTION:
            tmp_wav = str(Path(tempfile.gettempdir()) / f"bl_voc_{shot.shot_id}.wav")
            slice_dry_vocal_wav(self.dry_vocal_16k_path, shot.start_sec, shot.duration_sec, tmp_wav)

        best_qa: Optional[QAResult] = None
        best_mp4: Optional[str] = None

        try:
            for attempt in range(1, self.max_attempts + 1):
                seed = 1247 + (attempt - 1) * 7919 + shot.position * 31
                lora_scale = min(0.98, 0.86 + 0.05 * (attempt - 1))
                wider = attempt >= 2
                cand_mp4 = out_mp4 + f".try{attempt}.mp4"

                if self.remote_worker_url:
                    self._dispatch_remote(shot, shot.keyframe_path, tmp_wav, cand_mp4, seed, lora_scale, wider)
                elif self.local_worker:
                    self.local_worker.render_raw_shot(
                        self.artist, shot, shot.keyframe_path, tmp_wav, cand_mp4,
                        seed=seed, lora_scale=lora_scale, wider_retry=wider, driver_video_mp4=driver_video_mp4,
                    )
                else:
                    raise RuntimeError("Configure either `local_worker` (24GB+ GPU) or `remote_worker_url` (Cloud Run L4 / Colab).")

                qa = self.inspector.inspect_clip(shot, cand_mp4, self.dry_vocal_16k_path)
                if best_qa is None or (qa.face_min_similarity + qa.beard_continuity_score + qa.lip_vocal_correlation) > (
                    best_qa.face_min_similarity + best_qa.beard_continuity_score + best_qa.lip_vocal_correlation
                ):
                    if best_mp4 and os.path.exists(best_mp4):
                        os.remove(best_mp4)
                    best_qa = qa
                    best_mp4 = cand_mp4
                else:
                    if os.path.exists(cand_mp4):
                        os.remove(cand_mp4)

                if qa.passed:
                    break

            assert best_mp4 is not None and best_qa is not None
            Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
            os.replace(best_mp4, out_mp4)
            shot.raw_clip_path = out_mp4
            return out_mp4, best_qa
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    def _dispatch_remote(
        self,
        shot: ShotSpec,
        keyframe_jpg: str,
        vocal_wav: Optional[str],
        out_mp4: str,
        seed: int,
        lora_scale: float,
        wider: bool,
    ) -> None:
        headers = {"Content-Type": "application/json"}
        if self.remote_api_key:
            headers["Authorization"] = f"Bearer {self.remote_api_key}"
        req_body = {
            "artist": self.artist.model_dump(),
            "shot": shot.model_dump(),
            "keyframe_b64": base64.b64encode(Path(keyframe_jpg).read_bytes()).decode("ascii"),
            "vocal_wav_b64": base64.b64encode(Path(vocal_wav).read_bytes()).decode("ascii") if vocal_wav else None,
            "seed": seed,
            "lora_scale": lora_scale,
            "wider_retry": wider,
        }
        with httpx.Client(timeout=600.0) as client:
            resp = client.post(f"{self.remote_worker_url}/v1/render-shot", headers=headers, json=req_body)
            resp.raise_for_status()
            data = resp.json()
            Path(out_mp4).write_bytes(base64.b64decode(data["video_mp4_b64"]))
