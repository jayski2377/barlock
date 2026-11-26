"""Serverless GPU Worker HTTP Endpoint (`deploy/gpu_worker_server.py`) for Cloud Run `nvidia-l4` / RunPod / Colab."""
from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from barlock.models import ArtistProfile, ShotSpec
from barlock.synthesis.engines import LocalGPUSynthWorker

app = FastAPI(title="BarLock Serverless GPU Synthesis Worker", version="0.1.0")
WORKER_API_KEY = os.environ.get("BARLOCK_WORKER_KEY", "").strip()
WEIGHTS_ROOT = os.environ.get("BARLOCK_WEIGHTS_ROOT", "/weights")

_worker: Optional[LocalGPUSynthWorker] = None


def get_worker() -> LocalGPUSynthWorker:
    global _worker
    if _worker is None:
        _worker = LocalGPUSynthWorker(weights_root=WEIGHTS_ROOT, use_lightx2v_4step=True)
    return _worker


class RenderShotRequest(BaseModel):
    artist: dict
    shot: dict
    keyframe_b64: str
    vocal_wav_b64: Optional[str] = None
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
    }


@app.post("/v1/render-shot")
def render_shot(req: RenderShotRequest, authorization: Optional[str] = Header(default=None)) -> dict:
    if WORKER_API_KEY and authorization != f"Bearer {WORKER_API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized GPU worker request")

    artist = ArtistProfile(**req.artist)
    shot = ShotSpec(**req.shot)

    with tempfile.TemporaryDirectory() as tdir:
        td = Path(tdir)
        kf_path = str(td / "keyframe.jpg")
        Path(kf_path).write_bytes(base64.b64decode(req.keyframe_b64))

        wav_path = None
        if req.vocal_wav_b64:
            wav_path = str(td / "vocal.wav")
            Path(wav_path).write_bytes(base64.b64decode(req.vocal_wav_b64))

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
        )
        b64 = base64.b64encode(Path(out_mp4).read_bytes()).decode("ascii")
        return {"ok": True, "shot_id": shot.shot_id, "video_mp4_b64": b64}
