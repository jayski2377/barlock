"""Resident GPU Synthesis, LoRA Training & Keyframe Worker (`deploy/gpu_worker_server.py`).

Exposes a clean FastAPI service on any 24GB+ GPU (`NVIDIA L4` / `A100` / `RTX 4090` / `Colab`):
- `GET  /v1/health` -> GPU name, VRAM, loaded model status
- `POST /v1/train-flux-lora` -> Trains `FLUX.1-schnell` (`Apache-2.0`) Character LoRA from artist photos
- `POST /v1/generate-keyframe` -> Generates 3-Gate Biometric-Verified `1920x1080` (`16:9`) keyframe
- `POST /v1/render-shot` -> Synthesizes native `Wan2.2-S2V-14B` / `InfiniteTalk` clip + `RealESRGAN_x2plus` 1080p upscale
"""
from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from barlock.identity.lora_trainer import train_flux_schnell_character_lora
from barlock.models import ArtistProfile, ShotSpec
from barlock.qa.inspector import ClipQualityInspector
from barlock.synthesis.engines import LocalGPUSynthWorker
from barlock.synthesis.keyframes import OpenSourceKeyframeGenerator

app = FastAPI(title="BarLock Resident GPU Worker", version="0.5.0")
WORKER_API_KEY = os.environ.get("BARLOCK_WORKER_KEY", "").strip()
WEIGHTS_ROOT = os.environ.get("BARLOCK_WEIGHTS_ROOT", "/weights")
WAN_REPO = os.environ.get("BARLOCK_WAN_REPO", "/opt/Wan2.2")
FLUX_MODEL = os.environ.get("BARLOCK_FLUX_MODEL", "unsloth/FLUX.1-schnell")

_worker: Optional[LocalGPUSynthWorker] = None
_kf_gen: Optional[OpenSourceKeyframeGenerator] = None


def _check_auth(authorization: Optional[str]) -> None:
    if WORKER_API_KEY and authorization != f"Bearer {WORKER_API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized GPU worker request")


def get_worker() -> LocalGPUSynthWorker:
    global _worker, _kf_gen
    if _kf_gen is not None:
        _kf_gen.unload()
        _kf_gen = None
    if _worker is None:
        _worker = LocalGPUSynthWorker(
            weights_root=WEIGHTS_ROOT,
            wan_repo=WAN_REPO,
            use_lightx2v_4step=False,
            enable_neural_upscale=False,
            sampling_steps_s2v=20,
        )
    return _worker


class TrainLoraRequest(BaseModel):
    artist_id: str
    images: List[Dict[str, str]]  # [{"filename": "01.jpg", "jpg_b64": "...", "caption": "..."}]
    steps: int = 220
    rank: int = 16


class GenerateKeyframeRequest(BaseModel):
    artist: dict
    co_artist: Optional[dict] = None
    shot: dict
    centroid_npy_b64: Optional[str] = None
    lower_sig_json: Optional[dict] = None
    anchor_jpg_b64: Optional[str] = None
    lora_name: Optional[str] = None
    base_seed: int = 4100


class RenderShotRequest(BaseModel):
    artist: dict
    co_artist: Optional[dict] = None
    shot: dict
    song_bpm: float = 120.0
    keyframe_b64: str
    vocal_wav_b64: Optional[str] = None
    driver_mp4_b64: Optional[str] = None
    seed: int = 1247
    lora_scale: float = 0.88
    wider_retry: bool = False


@app.get("/v1/health")
def health() -> dict:
    import torch

    return {
        "ok": True,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "weights_root": WEIGHTS_ROOT,
        "wan_s2v_ready": (Path(WEIGHTS_ROOT) / "Wan2.2-S2V-14B").exists(),
        "wan_ti2v_ready": (Path(WEIGHTS_ROOT) / "Wan2.2-TI2V-5B").exists() or (Path(WEIGHTS_ROOT) / "Wan2.2-I2V-A14B").exists(),
        "multitalk_ready": (Path(WEIGHTS_ROOT) / "MeiGen-MultiTalk").exists(),
    }


@app.post("/v1/train-flux-lora")
def api_train_flux_lora(req: TrainLoraRequest, authorization: Optional[str] = Header(default=None)) -> dict:
    global _worker, _kf_gen
    _check_auth(authorization)
    if _worker is not None:
        _worker._unload_heavy_dit(keep="none")
    if _kf_gen is not None:
        _kf_gen.unload()
        _kf_gen = None

    lora_dir = Path(WEIGHTS_ROOT) / "loras"
    lora_dir.mkdir(parents=True, exist_ok=True)
    out_lora = lora_dir / f"{req.artist_id}_flux_lora.safetensors"

    with tempfile.TemporaryDirectory() as tdir:
        img_dir = Path(tdir) / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(req.images, 1):
            stem = Path(item.get("filename", f"img_{idx:02d}.jpg")).stem
            (img_dir / f"{stem}.jpg").write_bytes(base64.b64decode(item["jpg_b64"]))
            (img_dir / f"{stem}.txt").write_text(item.get("caption", "35mm portrait photo"), encoding="utf-8")

        saved_path = train_flux_schnell_character_lora(
            dataset_dir=tdir,
            output_safetensors_path=str(out_lora),
            model_id_or_path=FLUX_MODEL,
            steps=req.steps,
            rank=req.rank,
        )

    return {
        "ok": True,
        "lora_name": out_lora.name,
        "lora_path": saved_path,
        "size_bytes": out_lora.stat().st_size,
        "lora_b64": base64.b64encode(out_lora.read_bytes()).decode("ascii"),
    }


@app.post("/v1/generate-keyframe")
def api_generate_keyframe(req: GenerateKeyframeRequest, authorization: Optional[str] = Header(default=None)) -> dict:
    global _worker, _kf_gen
    _check_auth(authorization)
    if _worker is not None:
        _worker._unload_heavy_dit(keep="none")

    artist = ArtistProfile(**req.artist)
    shot = ShotSpec(**req.shot)

    with tempfile.TemporaryDirectory() as tdir:
        td = Path(tdir)
        if req.centroid_npy_b64:
            cp = td / "centroid.npy"
            cp.write_bytes(base64.b64decode(req.centroid_npy_b64))
            artist.full_face_centroid_npy = str(cp)
        if req.lower_sig_json:
            sp = td / "lower_sig.json"
            import json

            sp.write_text(json.dumps(req.lower_sig_json), encoding="utf-8")
            artist.lower_face_signature_json = str(sp)
        if req.anchor_jpg_b64:
            ap = td / "anchor.jpg"
            ap.write_bytes(base64.b64decode(req.anchor_jpg_b64))
            if artist.wardrobe_looks:
                for lk in artist.wardrobe_looks:
                    lk.anchor_paths = [str(ap)]
            else:
                from barlock.models import WardrobeLook

                artist.wardrobe_looks = [
                    WardrobeLook(
                        look_id=shot.look_id or "L1",
                        label="Primary Artist Look",
                        headwear=artist.hair_or_headwear_notes,
                        eyewear=artist.eyewear_style,
                        garments=artist.wardrobe_notes or "authentic artist stage wardrobe",
                        jewelry="",
                        anchor_paths=[str(ap)],
                    )
                ]
        if req.lora_name:
            lp = Path(WEIGHTS_ROOT) / "loras" / req.lora_name
            if lp.exists():
                artist.flux_lora_safetensors = str(lp)

        co_prof = ArtistProfile(**req.co_artist) if req.co_artist else None
        inspector = ClipQualityInspector(artist, co_artist=co_prof)
        if _kf_gen is None or _kf_gen.artist.flux_lora_safetensors != artist.flux_lora_safetensors:
            if _kf_gen is not None:
                _kf_gen.unload()
            _kf_gen = OpenSourceKeyframeGenerator(artist=artist, inspector=inspector, model_id_or_path=FLUX_MODEL, co_artist=co_prof)
        else:
            _kf_gen.artist = artist
            _kf_gen.co_artist = co_prof
            _kf_gen.inspector = inspector

        out_jpg = str(td / f"{shot.shot_id}_kf.jpg")
        meta = _kf_gen.generate_verified_keyframe(shot, out_jpg, base_seed=req.base_seed)
        return {
            "ok": True,
            "shot_id": shot.shot_id,
            "meta": meta,
            "keyframe_jpg_b64": base64.b64encode(Path(out_jpg).read_bytes()).decode("ascii"),
        }


@app.post("/v1/render-shot")
def render_shot(req: RenderShotRequest, authorization: Optional[str] = Header(default=None)) -> dict:
    _check_auth(authorization)
    artist = ArtistProfile(**req.artist)
    co_prof = ArtistProfile(**req.co_artist) if req.co_artist else None
    shot = ShotSpec(**req.shot)

    with tempfile.TemporaryDirectory() as tdir:
        td = Path(tdir)
        kf_path = str(td / "keyframe.jpg")
        Path(kf_path).write_bytes(base64.b64decode(req.keyframe_b64))

        wav_path = None
        if req.vocal_wav_b64:
            wav_path = str(td / "vocal.wav")
            Path(wav_path).write_bytes(base64.b64decode(req.vocal_wav_b64))

        drv_path = None
        if req.driver_mp4_b64:
            drv_path = str(td / "driver.mp4")
            Path(drv_path).write_bytes(base64.b64decode(req.driver_mp4_b64))

        out_mp4 = str(td / f"{shot.shot_id}.mp4")
        get_worker().render_raw_shot(
            artist=artist,
            shot=shot,
            keyframe_jpg=kf_path,
            vocal_slice_wav=wav_path,
            out_mp4=out_mp4,
            seed=req.seed,
            lora_scale=req.lora_scale,
            wider_retry=req.wider_retry,
            driver_video_mp4=drv_path,
            co_artist=co_prof,
            song_bpm=req.song_bpm,
        )
        b64 = base64.b64encode(Path(out_mp4).read_bytes()).decode("ascii")
        return {"ok": True, "shot_id": shot.shot_id, "video_mp4_b64": b64}
