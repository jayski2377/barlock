"""Open-Source 512x512 Video-to-Video Lip-Sync Engine (`barlock/synthesis/lipsync_v2v.py`, `Apache-2.0`).

Applies ByteDance LatentSync 1.6 (`512x512` audio-conditioned latent diffusion U-Net + Whisper-tiny + TREPA)
on top of a dynamic cinema performance clip (`Wan2.2-I2V-A14B` 27B MoE / `Wan2.2-TI2V-5B`) so the artist's full body,
shoulders, hands, camera tracking, and billowing smoke move freely like a live-action music video while the mouth
and lower jaw articulate every syllable at 512x512 supersampled precision.

Uses BarLock's permissive `COCO-WholeBody 133` (`dw-ll_ucoco_384.onnx`, `Apache-2.0`) 68-point facial landmarks
with MIT `YuNet` fallback — zero non-commercial `InsightFace` or `face-alignment` dependencies.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import librosa
import numpy as np


def ensure_latentsync_ready(weights_root: Path, latentsync_repo: Path = Path("/opt/LatentSync")) -> Tuple[Path, Path]:
    """Ensure `LatentSync` Apache-2.0 repo, lightweight Python deps, and `LatentSync-1.6` 512p weights are present."""
    for pkg_mod, pip_spec in (
        ("omegaconf", "omegaconf>=2.3.0"),
        ("kornia", "kornia>=0.7.3"),
        ("matplotlib", "matplotlib>=3.7.0"),
    ):
        chk = subprocess.run([sys.executable, "-c", f"import {pkg_mod}"], capture_output=True)
        if chk.returncode != 0:
            print(f"[LatentSync] Installing {pip_spec}...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_spec])

    if not (latentsync_repo / "latentsync" / "pipelines" / "lipsync_pipeline.py").exists():
        print(f"[LatentSync] Cloning ByteDance/LatentSync (Apache-2.0) -> {latentsync_repo}...", flush=True)
        latentsync_repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/ByteDance/LatentSync.git", str(latentsync_repo)]
        )

    ckpt_dir = weights_root / "LatentSync-1.6"
    unet_pt = ckpt_dir / "latentsync_unet.pt"
    whisper_pt = ckpt_dir / "whisper" / "tiny.pt"
    if not (unet_pt.exists() and whisper_pt.exists()):
        from huggingface_hub import snapshot_download

        print("[LatentSync] Downloading ByteDance/LatentSync-1.6 (512x512 weights)...", flush=True)
        snapshot_download(
            repo_id="ByteDance/LatentSync-1.6",
            local_dir=str(ckpt_dir),
            allow_patterns=["latentsync_unet.pt", "whisper/*"],
        )

    vae_dir = weights_root / "sd-vae-ft-mse"
    if not (vae_dir / "config.json").exists():
        from huggingface_hub import snapshot_download

        print("[LatentSync] Downloading stabilityai/sd-vae-ft-mse...", flush=True)
        snapshot_download(
            repo_id="stabilityai/sd-vae-ft-mse",
            local_dir=str(vae_dir),
            ignore_patterns=["*.ckpt", "*.msgpack", "*.onnx"],
        )

    return ckpt_dir, vae_dir


class PermissiveDWPoseFaceDetector:
    """Apache-2.0 / MIT replacement for LatentSync's `FaceDetector` (zero `InsightFace`).

    Extracts `[left_eyebrow_center, right_eyebrow_center, nose_center]` from RGB frames via
    `COCO-WholeBody 133` (`dw-ll_ucoco_384.onnx`) 68-point facial landmarks (`kps[23:91]`),
    guided by MIT `YuNet` face box when available, with temporal fallback so dark sunglasses
    and energetic rap head nods never fail.
    """

    def __init__(self, device: str = "cuda") -> None:
        import onnxruntime as ort
        from barlock.identity.vault import ensure_yunet_onnx
        from barlock.synthesis.motion_library import ensure_dwpose_onnx

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "cuda" in str(device) else ["CPUExecutionProvider"]
        avail = ort.get_available_providers()
        active_p = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        self._sess = ort.InferenceSession(ensure_dwpose_onnx(allow_download=True), providers=active_p)
        self._yunet_path = ensure_yunet_onnx()
        self._last_lm3: Optional[np.ndarray] = None

    def detect_landmarks3_rgb(self, image_rgb: np.ndarray) -> np.ndarray:
        h, w = image_rgb.shape[:2]
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # Locate primary artist face center via MIT YuNet so crop tracks walking/leaning across the frame
        cx, cy = w * 0.50, h * 0.36
        yunet_lm3: Optional[np.ndarray] = None
        try:
            det = cv2.FaceDetectorYN.create(self._yunet_path, "", (w, h), 0.32, 0.3, 5000)
            _, faces = det.detect(bgr)
            if faces is not None and len(faces) > 0:
                best = max(faces, key=lambda f: f[2] * f[3])
                fx, fy, fw, fh = [float(v) for v in best[:4]]
                cx = fx + 0.5 * fw
                cy = fy + 0.55 * fh
                # YuNet 5-point fallback: right_eye(viewer left)=[4,5], left_eye(viewer right)=[6,7], nose=[8,9]
                re_x, re_y = float(best[4]), float(best[5])
                le_x, le_y = float(best[6]), float(best[7])
                no_x, no_y = float(best[8]), float(best[9])
                yunet_lm3 = np.array(
                    [[re_x, re_y - 0.14 * fh], [le_x, le_y - 0.14 * fh], [no_x, no_y - 0.04 * fh]],
                    dtype=np.float32,
                )
        except Exception:
            pass

        win_h = int(round(h * 0.95))
        win_w = int(round(win_h * 0.75))
        x0 = int(round(cx)) - win_w // 2
        y0 = int(round(cy)) - int(round(win_h * 0.38))

        canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x0 + win_w), min(h, y0 + win_h)
        dx0, dy0 = sx0 - x0, sy0 - y0
        if sx1 > sx0 and sy1 > sy0:
            canvas[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = image_rgb[sy0:sy1, sx0:sx1]

        rs = cv2.resize(canvas, (288, 384), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        inp = ((rs - mean) / std).transpose(2, 0, 1)[None, ...].astype(np.float32)

        simcc_x, simcc_y = self._sess.run(None, {"input": inp})
        px = x0 + (np.argmax(simcc_x[0], axis=-1).astype(np.float32) / 2.0 / 288.0) * win_w
        py = y0 + (np.argmax(simcc_y[0], axis=-1).astype(np.float32) / 2.0 / 384.0) * win_h
        conf = np.minimum(np.max(simcc_x[0], axis=-1), np.max(simcc_y[0], axis=-1)).astype(np.float32)

        face68_xy = np.stack([px[23:91], py[23:91]], axis=-1)
        face68_c = conf[23:91]
        eye_span = float(np.hypot(*(np.mean(face68_xy[22:27], axis=0) - np.mean(face68_xy[17:22], axis=0))))

        if float(np.mean(face68_c[17:36])) >= 0.18 and 18.0 <= eye_span <= w * 0.45:
            pt_l = np.mean(face68_xy[17:22], axis=0)
            pt_r = np.mean(face68_xy[22:27], axis=0)
            pt_n = np.mean(face68_xy[[29, 30, 31, 35]], axis=0)
            lm3 = np.stack([pt_l, pt_r, pt_n], axis=0).astype(np.float32)
        elif yunet_lm3 is not None:
            lm3 = yunet_lm3
        elif self._last_lm3 is not None:
            lm3 = self._last_lm3.copy()
        else:
            lm3 = np.array([[w * 0.45, h * 0.24], [w * 0.55, h * 0.24], [w * 0.50, h * 0.30]], dtype=np.float32)

        if self._last_lm3 is not None:
            lm3 = 0.30 * self._last_lm3 + 0.70 * lm3
        self._last_lm3 = lm3.copy()
        return lm3

    def __call__(self, image_rgb) -> Tuple[np.ndarray, np.ndarray]:
        if hasattr(image_rgb, "cpu"):
            arr = image_rgb.detach().cpu().numpy()
            if arr.ndim == 3 and arr.shape[0] == 3:
                arr = np.transpose(arr, (1, 2, 0))
            image_rgb = arr.astype(np.uint8)
        lm3 = self.detect_landmarks3_rgb(image_rgb)
        # Populate exact indices read by LatentSync's `ImageProcessor.affine_transform` (`[43,48,49,51,50]`, `101:106`, `[74,77,83,86]`)
        lm106 = np.zeros((106, 2), dtype=np.float32)
        for idx in (43, 48, 49, 51, 50):
            lm106[idx] = lm3[0]
        lm106[101:106] = lm3[1]
        for idx in (74, 77, 83, 86):
            lm106[idx] = lm3[2]
        span = max(24.0, float(np.hypot(*(lm3[1] - lm3[0]))))
        cx, cy = float(lm3[2, 0]), float(lm3[2, 1])
        bbox = np.array([cx - span, cy - span, cx + span, cy + 1.2 * span], dtype=np.float32)
        return bbox, lm106


def _install_latentsync_shims(latentsync_repo: Path) -> None:
    repo_s = str(latentsync_repo)
    if repo_s not in sys.path:
        sys.path.insert(0, repo_s)

    # Shim `decord.AudioReader` if Linux wheel omitted AudioReader
    try:
        import decord

        if not hasattr(decord, "AudioReader"):
            class _AudioReaderShim:
                def __init__(self, path: str, sample_rate: int = 16000, mono: bool = True):
                    wav, _ = librosa.load(path, sr=sample_rate, mono=mono)
                    self._wav = wav.astype(np.float32)[None, :]

                def __getitem__(self, item):
                    class _ArrWrap:
                        def __init__(self, a):
                            self._a = a

                        def asnumpy(self):
                            return self._a

                    return _ArrWrap(self._wav[item])

            decord.AudioReader = _AudioReaderShim
    except Exception:
        pass

    # Pre-register permissive `latentsync.utils.face_detector` module BEFORE `image_processor` imports it
    mod_name = "latentsync.utils.face_detector"
    shim_mod = types.ModuleType(mod_name)
    shim_mod.FaceDetector = PermissiveDWPoseFaceDetector
    sys.modules[mod_name] = shim_mod


def run_latentsync_512_v2v(
    video_25fps_mp4: str,
    vocal_16k_wav: str,
    out_mp4: str,
    weights_root: Path,
    latentsync_repo: Path = Path("/opt/LatentSync"),
    inference_steps: int = 25,
    guidance_scale: float = 1.6,
    seed: int = 1247,
) -> str:
    """Inpaint 512x512 syllable-accurate lip movement onto `video_25fps_mp4` while preserving 100% of body/camera motion."""
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler
    from omegaconf import OmegaConf

    ckpt_dir, vae_dir = ensure_latentsync_ready(weights_root, latentsync_repo)
    _install_latentsync_shims(latentsync_repo)

    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    import latentsync.utils.util as ls_util
    from latentsync.whisper.audio2feature import Audio2Feature

    def _safe_read_audio(audio_path: str, audio_sample_rate: int = 16000):
        wav, _ = librosa.load(audio_path, sr=audio_sample_rate, mono=True)
        return torch.from_numpy(wav.astype(np.float32))

    ls_util.read_audio = _safe_read_audio

    cfg = OmegaConf.load(str(latentsync_repo / "configs" / "unet" / "stage2_512.yaml"))
    is_fp16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7
    dtype = torch.float16 if is_fp16 else torch.float32

    scheduler = DDIMScheduler.from_pretrained(str(latentsync_repo / "configs"))
    audio_encoder = Audio2Feature(
        model_path=str(ckpt_dir / "whisper" / "tiny.pt"),
        device="cuda" if torch.cuda.is_available() else "cpu",
        num_frames=int(cfg.data.num_frames),
        audio_feat_length=list(cfg.data.audio_feat_length),
    )
    vae = AutoencoderKL.from_pretrained(str(vae_dir), torch_dtype=dtype)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0

    unet, _ = UNet3DConditionModel.from_pretrained(
        OmegaConf.to_container(cfg.model),
        str(ckpt_dir / "latentsync_unet.pt"),
        device="cpu",
    )
    unet = unet.to(dtype=dtype)

    pipe = LipsyncPipeline(
        vae=vae,
        audio_encoder=audio_encoder,
        unet=unet,
        scheduler=scheduler,
    ).to("cuda" if torch.cuda.is_available() else "cpu")

    tmp_work = Path(tempfile.mkdtemp(prefix="bl_ls512_"))
    old_cwd = os.getcwd()
    try:
        os.chdir(str(latentsync_repo))
        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        pipe(
            video_path=str(Path(video_25fps_mp4).resolve()),
            audio_path=str(Path(vocal_16k_wav).resolve()),
            video_out_path=str(Path(out_mp4).resolve()),
            num_frames=int(cfg.data.num_frames),
            video_fps=25,
            audio_sample_rate=16000,
            height=512,
            width=512,
            num_inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            weight_dtype=dtype,
            mask_image_path=str(latentsync_repo / "latentsync" / "utils" / "mask.png"),
            temp_dir=str(tmp_work),
            generator=gen,
        )
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(tmp_work, ignore_errors=True)
        del pipe, unet, vae, audio_encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_mp4
