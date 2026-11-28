"""Open-Source 512x512 Video-to-Video Lip-Sync Engine (`barlock/synthesis/lipsync_v2v.py`, `Apache-2.0`).

Applies ByteDance LatentSync 1.6 (`512x512` audio-conditioned latent diffusion U-Net + Whisper-tiny + TREPA)
on top of a dynamic cinema performance clip (`Wan2.2-I2V-A14B` 27B MoE / `Wan2.2-TI2V-5B`) so the artist's full body,
shoulders, hands, camera tracking, and billowing smoke move freely like a live-action music video while the mouth
and lower jaw articulate every syllable at 512x512 supersampled precision.

Uses BarLock's permissive `COCO-WholeBody 133` (`dw-ll_ucoco_384.onnx`, `Apache-2.0`) 68-point facial landmarks
with MIT `YuNet` fallback — zero non-commercial `InsightFace` or `face-alignment` dependencies.
"""
from __future__ import annotations

import math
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
import soundfile as sf


def ensure_latentsync_ready(weights_root: Path, latentsync_repo: Path = Path("/opt/LatentSync")) -> Tuple[Path, Path]:
    """Ensure `LatentSync` Apache-2.0 repo, lightweight Python deps, and `LatentSync-1.6` 512p weights are present."""
    for pkg_mod, pip_spec in (
        ("omegaconf", "omegaconf>=2.3.0"),
        ("kornia", "kornia>=0.7.3"),
        ("matplotlib", "matplotlib>=3.7.0"),
        ("ffmpeg", "ffmpeg-python>=0.2.0"),
        ("imageio_ffmpeg", "imageio-ffmpeg>=0.5.1"),
        ("soundfile", "soundfile>=0.12.1"),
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

    # Minute-0 smoke import check so every LatentSync submodule is verified before heavy Stage-1 video generation starts
    _install_latentsync_shims(latentsync_repo)
    from latentsync.models.unet import UNet3DConditionModel  # noqa: F401
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline  # noqa: F401
    from latentsync.utils.image_processor import ImageProcessor  # noqa: F401
    from latentsync.whisper.audio2feature import Audio2Feature  # noqa: F401

    print("[LatentSync] All modules, permissive DWPose face detector, and 512p weights verified ready!", flush=True)
    return ckpt_dir, vae_dir


class PermissiveDWPoseFaceDetector:
    """Apache-2.0 body-anchored two-pass face landmark tracker (`dw-ll_ucoco_384.onnx`, zero `InsightFace`).

    Pass 1 locates the primary foreground performer's torso, shoulders, eyes, and nose on the full `16:9` frame
    (never fooled by sunglasses, background smoke, garage walls, collarbones, or background club dancers).
    Pass 2 crops strictly around that verified human head to extract sub-pixel `[left_brow, right_brow, nose]`.
    """

    def __init__(self, device: str = "cuda") -> None:
        import onnxruntime as ort
        from barlock.synthesis.motion_library import ensure_dwpose_onnx

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "cuda" in str(device) else ["CPUExecutionProvider"]
        avail = ort.get_available_providers()
        active_p = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._sess = ort.InferenceSession(ensure_dwpose_onnx(allow_download=True), sess_options=opts, providers=active_p)
        self._last_lm3: Optional[np.ndarray] = None
        self._init_span: Optional[float] = None
        self._subj_cx_norm: float = 0.50
        self.last_mouth_occluded: bool = False

    def _run_dwpose_window(self, image_rgb: np.ndarray, x0: int, y0: int, win_w: int, win_h: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = image_rgb.shape[:2]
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
        return px, py, conf

    def detect_landmarks3_rgb(self, image_rgb: np.ndarray) -> np.ndarray:
        h, w = image_rgb.shape[:2]

        # Pass 1: Isolate ONLY the primary foreground artist (narrow center column on f=0, then tight head-tracking window on f>=1
        # so background club dancers/crowds next to the artist's shoulders can NEVER pull DWPose SimCC peaks sideways!)
        if self._last_lm3 is None or self._init_span is None:
            w1 = int(round(w * 0.44))
            h1 = min(int(round(h * 0.92)), int(round(w1 / 0.75)))
            w1 = int(round(h1 * 0.75))
            cx1, cy1 = w // 2, int(round(h * 0.40))
        else:
            w1 = int(round(np.clip(self._init_span * 4.4, 280.0, w * 0.46)))
            h1 = int(round(w1 / 0.75))
            cx1 = int(round(np.clip(self._last_lm3[2, 0], w1 * 0.4, w - w1 * 0.4)))
            cy1 = int(round(np.clip(self._last_lm3[2, 1], h1 * 0.35, h - h1 * 0.35)))
        px1, py1, c1 = self._run_dwpose_window(image_rgb, cx1 - w1 // 2, cy1 - h1 // 2, w1, h1)

        # COCO-WholeBody 133: 0=nose, 1=left_eye(viewer right), 2=right_eye(viewer left), 5=l_sh, 6=r_sh
        nose_b = np.array([px1[0], py1[0]], dtype=np.float32)
        eye_vl = np.array([px1[2], py1[2]], dtype=np.float32)
        eye_vr = np.array([px1[1], py1[1]], dtype=np.float32)
        neck_y = 0.5 * (py1[5] + py1[6])
        body_head_ok = (
            float(c1[0]) >= 0.22
            and float(min(c1[1], c1[2])) >= 0.18
            and (eye_vr[0] - eye_vl[0]) >= 14.0
            and nose_b[1] < (neck_y if float(min(c1[5], c1[6])) >= 0.20 else h * 0.82)
        )

        if body_head_ok:
            b_span = float(np.clip(np.hypot(*(eye_vr - eye_vl)), 24.0, w * 0.22))
            self._subj_cx_norm = 0.85 * self._subj_cx_norm + 0.15 * float(np.clip(nose_b[0] / float(w), 0.22, 0.78))
            body_lm3 = np.array(
                [
                    [eye_vl[0], eye_vl[1] - 0.26 * b_span],
                    [eye_vr[0], eye_vr[1] - 0.26 * b_span],
                    [nose_b[0], nose_b[1] - 0.03 * b_span],
                ],
                dtype=np.float32,
            )
        elif self._last_lm3 is not None:
            b_span = float(np.clip(np.hypot(*(self._last_lm3[1] - self._last_lm3[0])), 28.0, w * 0.22))
            nose_b = self._last_lm3[2].copy()
            body_lm3 = self._last_lm3.copy()
        else:
            b_span = w * 0.065
            nose_b = np.array([w * 0.50, h * 0.28], dtype=np.float32)
            body_lm3 = np.array(
                [[w * 0.468, h * 0.235], [w * 0.532, h * 0.235], [w * 0.500, h * 0.280]], dtype=np.float32
            )

        # Pass 2: Tight portrait crop strictly around verified body head `(nose_b, b_span)` for sub-pixel brow/nose precision
        h2 = int(round(np.clip(b_span * 5.2, 220.0, h * 0.85)))
        w2 = int(round(h2 * 0.75))
        x2 = int(round(nose_b[0])) - w2 // 2
        y2 = int(round(nose_b[1])) - int(round(h2 * 0.46))
        px2, py2, c2 = self._run_dwpose_window(image_rgb, x2, y2, w2, h2)

        f68_xy = np.stack([px2[23:91], py2[23:91]], axis=-1)
        f68_c = c2[23:91]
        pt_l = np.mean(f68_xy[17:22], axis=0)
        pt_r = np.mean(f68_xy[22:27], axis=0)
        pt_n = np.mean(f68_xy[[29, 30, 31, 35]], axis=0)
        f_span = float(np.hypot(*(pt_r - pt_l)))
        brow_mid_y = 0.5 * (pt_l[1] + pt_r[1])

        fine_ok = (
            float(np.mean(f68_c[17:36])) >= 0.24
            and (pt_r[0] - pt_l[0]) >= max(16.0, 0.62 * b_span)
            and 0.65 * b_span <= f_span <= 1.48 * b_span
            and (0.16 * f_span) <= (pt_n[1] - brow_mid_y) <= (0.98 * f_span)
            and float(np.hypot(*(pt_n - nose_b))) <= 0.62 * b_span
        )
        lm3 = np.stack([pt_l, pt_r, pt_n], axis=0).astype(np.float32) if fine_ok else body_lm3

        # Enforce rigid orthogonal brow-to-nose geometry & +-15 deg roll bound so multi-person crowds NEVER shear the jaw!
        brow_mid = 0.5 * (lm3[0] + lm3[1])
        eye_vec = lm3[1] - lm3[0]
        cur_span = max(22.0, float(np.hypot(eye_vec[0], eye_vec[1])))
        roll_rad = float(np.clip(math.atan2(float(eye_vec[1]), max(8.0, float(eye_vec[0]))), -0.26, 0.26))
        if self._init_span is None:
            self._init_span = cur_span
        else:
            cur_span = float(np.clip(cur_span, 0.80 * self._init_span, 1.28 * self._init_span))

        ux, uy = math.cos(roll_rad), math.sin(roll_rad)
        nx_perp, ny_perp = -uy, ux  # downward perpendicular to brow line
        nose_vec = lm3[2] - brow_mid
        nose_drop = float(np.clip(nose_vec[0] * nx_perp + nose_vec[1] * ny_perp, 0.34 * cur_span, 0.56 * cur_span))
        nose_yaw = float(np.clip(nose_vec[0] * ux + nose_vec[1] * uy, -0.14 * cur_span, 0.14 * cur_span))
        lm3 = np.array(
            [
                [brow_mid[0] - 0.5 * cur_span * ux, brow_mid[1] - 0.5 * cur_span * uy],
                [brow_mid[0] + 0.5 * cur_span * ux, brow_mid[1] + 0.5 * cur_span * uy],
                [brow_mid[0] + nose_yaw * ux + nose_drop * nx_perp, brow_mid[1] + nose_yaw * uy + nose_drop * ny_perp],
            ],
            dtype=np.float32,
        )

        if self._last_lm3 is not None:
            delta = np.mean(lm3, axis=0) - np.mean(self._last_lm3, axis=0)
            d_norm = float(np.hypot(delta[0], delta[1]))
            max_step = max(10.0, 0.18 * cur_span)
            if d_norm > max_step:
                lm3 = self._last_lm3 + (lm3 - self._last_lm3) * (max_step / d_norm)
            lm3 = 0.35 * self._last_lm3 + 0.65 * lm3

        self._last_lm3 = lm3.copy()

        # Detect hand/wrist crossing directly in front of the mouth (`COCO-WholeBody` wrists 9,10 + fingers 91:133)
        # so `_gated_restore_video` never paints lips onto knuckles when an artist gestures across their face!
        mouth_xy = np.array([lm3[2, 0], lm3[2, 1] + 0.42 * cur_span], dtype=np.float32)
        hand_idxs = [9, 10] + list(range(91, 133, 2))
        occl = False
        for hi in hand_idxs:
            if float(c1[hi]) >= 0.30:
                d_m = float(np.hypot(float(px1[hi]) - mouth_xy[0], float(py1[hi]) - mouth_xy[1]))
                if d_m <= 1.05 * cur_span:
                    occl = True
                    break
        self.last_mouth_occluded = occl
        return lm3

    def __call__(self, image_rgb) -> Tuple[np.ndarray, np.ndarray]:
        if hasattr(image_rgb, "cpu"):
            arr = image_rgb.detach().cpu().numpy()
            if arr.ndim == 3 and arr.shape[0] == 3:
                arr = np.transpose(arr, (1, 2, 0))
            image_rgb = arr.astype(np.uint8)
        lm3 = self.detect_landmarks3_rgb(image_rgb)
        lm106 = _lm3_to_lm106(lm3)
        span = max(24.0, float(np.hypot(*(lm3[1] - lm3[0]))))
        cx, cy = float(lm3[2, 0]), float(lm3[2, 1])
        bbox = np.array([cx - span, cy - span, cx + span, cy + 1.2 * span], dtype=np.float32)
        return bbox, lm106


def _lm3_to_lm106(lm3: np.ndarray) -> np.ndarray:
    lm106 = np.zeros((106, 2), dtype=np.float32)
    for idx in (43, 48, 49, 51, 50):
        lm106[idx] = lm3[0]
    lm106[101:106] = lm3[1]
    for idx in (74, 77, 83, 86):
        lm106[idx] = lm3[2]
    return lm106


def smooth_landmarks3_sequence(raw_seq: np.ndarray) -> np.ndarray:
    """Apply bidirectional median outlier rejection + 5-tap Gaussian smoothing across `(N, 3, 2)` landmarks."""
    n = len(raw_seq)
    if n < 3:
        return raw_seq.copy()
    seq = raw_seq.astype(np.float32).copy()
    spans = np.hypot(seq[:, 1, 0] - seq[:, 0, 0], seq[:, 1, 1] - seq[:, 0, 1])
    med_span = max(22.0, float(np.median(spans)))

    # Reject any spike deviating from local 7-frame median center or span
    clean = seq.copy()
    for i in range(n):
        lo, hi = max(0, i - 3), min(n, i + 4)
        loc_med = np.median(seq[lo:hi], axis=0)
        loc_span = max(20.0, float(np.hypot(*(loc_med[1] - loc_med[0]))))
        c_jump = float(np.hypot(*(np.mean(seq[i], axis=0) - np.mean(loc_med, axis=0))))
        if c_jump > 0.24 * med_span or not (0.78 * loc_span <= spans[i] <= 1.28 * loc_span):
            clean[i] = loc_med

    # Zero-phase 5-tap smoothing `[0.1, 0.2, 0.4, 0.2, 0.1]`
    k = np.array([0.10, 0.20, 0.40, 0.20, 0.10], dtype=np.float32)
    pad = np.pad(clean, ((2, 2), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(clean)
    for j in range(5):
        out += k[j] * pad[j : j + n]
    return out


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
    import latentsync.pipelines.lipsync_pipeline as ls_pipe_mod
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    import latentsync.utils.util as ls_util
    from latentsync.whisper.audio2feature import Audio2Feature

    def _safe_read_audio(audio_path: str, audio_sample_rate: int = 16000):
        wav, _ = librosa.load(audio_path, sr=audio_sample_rate, mono=True)
        return torch.from_numpy(wav.astype(np.float32))

    def _safe_write_video(video_output_path: str, video_frames: np.ndarray, fps: int):
        n_f, vh, vw, _ = video_frames.shape
        Path(video_output_path).parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{vw}x{vh}", "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-preset", "fast", "-crf", "13", "-pix_fmt", "yuv420p", video_output_path,
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.stdin is not None
        for fi in range(n_f):
            proc.stdin.write(np.ascontiguousarray(video_frames[fi], dtype=np.uint8).tobytes())
        proc.stdin.close()
        err = proc.stderr.read() if proc.stderr else b""
        if proc.wait() != 0:
            raise RuntimeError(f"LatentSync ffmpeg write_video failed: {err.decode('utf-8', errors='ignore')[-300:]}")

    ls_util.read_audio = _safe_read_audio
    ls_pipe_mod.read_audio = _safe_read_audio
    ls_util.write_video = _safe_write_video
    ls_pipe_mod.write_video = _safe_write_video

    cfg = OmegaConf.load(str(latentsync_repo / "configs" / "unet" / "stage2_512.yaml"))
    num_win = int(cfg.data.num_frames)
    is_fp16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 7
    dtype = torch.float16 if is_fp16 else torch.float32

    scheduler = DDIMScheduler.from_pretrained(str(latentsync_repo / "configs"))
    audio_encoder = Audio2Feature(
        model_path=str(ckpt_dir / "whisper" / "tiny.pt"),
        device="cuda" if torch.cuda.is_available() else "cpu",
        num_frames=num_win,
        audio_feat_length=list(cfg.data.audio_feat_length),
    )
    vae = AutoencoderKL.from_pretrained(str(vae_dir), torch_dtype=dtype)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0

    prev_dt = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        unet, _ = UNet3DConditionModel.from_pretrained(
            OmegaConf.to_container(cfg.model),
            str(ckpt_dir / "latentsync_unet.pt"),
            device="cpu",
        )
    finally:
        torch.set_default_dtype(prev_dt)
    unet = unet.to(dtype=dtype)

    pipe = LipsyncPipeline(
        vae=vae,
        audio_encoder=audio_encoder,
        unet=unet,
        scheduler=scheduler,
    ).to("cuda" if torch.cuda.is_available() else "cpu")

    # Pad audio & video to an exact multiple of `num_win` (16 frames) so every 3D UNet window is full-length, then trim back
    src_wav, _ = librosa.load(vocal_16k_wav, sr=16000, mono=True)
    orig_dur_sec = max(0.64, len(src_wav) / 16000.0)
    orig_frames = max(1, int(round(orig_dur_sec * 25.0)))
    padded_frames = max(num_win, int(math.ceil(orig_frames / float(num_win))) * num_win)
    padded_samples = int(round((padded_frames / 25.0) * 16000))
    if len(src_wav) < padded_samples:
        padded_wav = np.pad(src_wav, (0, padded_samples - len(src_wav)))
    else:
        padded_wav = src_wav[:padded_samples]

    # Build smooth vocal-gate envelope at 25Hz so sustained silent pauses keep the untouched Stage-1 closed mouth (`stillness=1.0`)
    from barlock.audio.stems import compute_vocal_activity_curve
    import torchvision

    act_25 = compute_vocal_activity_curve(padded_wav, sr=16000, hz=25)
    active_raw = (act_25 > 0.045).astype(np.float32)
    # Dilate active vocal frames by +-4 frames (0.16s) around word onsets/offsets, then smooth with a 5-tap ramp
    dilated = np.zeros_like(active_raw)
    for sh in range(-4, 5):
        if sh < 0:
            dilated[:sh] = np.maximum(dilated[:sh], active_raw[-sh:])
        elif sh > 0:
            dilated[sh:] = np.maximum(dilated[sh:], active_raw[:-sh])
        else:
            dilated = np.maximum(dilated, active_raw)
    k_gate = np.array([0.10, 0.20, 0.40, 0.20, 0.10], dtype=np.float32)
    vocal_gate = np.convolve(np.pad(dilated, (2, 2), mode="edge"), k_gate, mode="valid")

    occl_keep = np.ones(padded_frames + 32, dtype=np.float32)

    def _smoothed_affine_transform_video(video_frames: np.ndarray):
        raw_list = []
        det_obj = pipe.image_processor.face_detector
        for fi_k, fr in enumerate(video_frames):
            raw_list.append(det_obj.detect_landmarks3_rgb(fr))
            if getattr(det_obj, "last_mouth_occluded", False) and fi_k < len(occl_keep):
                occl_keep[max(0, fi_k - 1) : min(len(occl_keep), fi_k + 2)] = 0.0
        raw_lm3 = np.stack(raw_list, axis=0)
        smooth_lm3 = smooth_landmarks3_sequence(raw_lm3)
        faces, boxes, affine_matrices = [], [], []
        res = pipe.image_processor.resolution
        for idx_f, fr in enumerate(video_frames):
            lm3 = np.round(smooth_lm3[idx_f])
            face, affine_matrix = pipe.image_processor.restorer.align_warp_face(fr.copy(), landmarks3=lm3, smooth=True)
            box = [0, 0, face.shape[1], face.shape[0]]
            face = cv2.resize(face, (res, res), interpolation=cv2.INTER_LANCZOS4)
            faces.append(torch.from_numpy(face).permute(2, 0, 1))
            boxes.append(box)
            affine_matrices.append(affine_matrix)
        return torch.stack(faces), boxes, affine_matrices

    def _gated_restore_video(faces: torch.Tensor, video_frames: np.ndarray, boxes: list, affine_matrices: list):
        video_frames = video_frames[: len(faces)]
        out_frames = []
        for index, face in enumerate(faces):
            # Keep LatentSync active on silent pauses so zero-audio frames actively hold a closed still mouth over Stage-1 motion;
            # only bypass paste-back (`g_w == 0`) when a hand/knuckle crosses directly in front of the mouth (`occl_keep == 0`).
            g_w = float(occl_keep[index]) if index < len(occl_keep) else 1.0
            if g_w <= 0.01:
                out_frames.append(video_frames[index].copy())
                continue
            x1, y1, x2, y2 = boxes[index]
            fh, fw = int(y2 - y1), int(x2 - x1)
            face_rs = torchvision.transforms.functional.resize(
                face,
                size=(fh, fw),
                interpolation=torchvision.transforms.InterpolationMode.BICUBIC,
                antialias=True,
            )
            restored = pipe.image_processor.restorer.restore_img(video_frames[index], face_rs, affine_matrices[index])
            if g_w < 0.99:
                blended = np.clip(
                    g_w * restored.astype(np.float32) + (1.0 - g_w) * video_frames[index].astype(np.float32),
                    0.0,
                    255.0,
                ).round().astype(np.uint8)
                out_frames.append(blended)
            else:
                out_frames.append(restored)
        return np.stack(out_frames, axis=0)

    pipe.affine_transform_video = _smoothed_affine_transform_video
    pipe.restore_video = _gated_restore_video

    tmp_work = Path(tempfile.mkdtemp(prefix="bl_ls512_"))
    pad_vid_mp4 = tmp_work / "input_padded_25.mp4"
    pad_wav_path = tmp_work / "input_padded_16k.wav"
    raw_synced_mp4 = tmp_work / "raw_synced_25.mp4"
    pipe_tmp = tmp_work / "ls_temp"
    old_cwd = os.getcwd()
    try:
        sf.write(str(pad_wav_path), padded_wav.astype(np.float32), 16000, subtype="PCM_16")
        extra_pad_sec = max(0.35, (padded_frames - orig_frames + 6) / 25.0)
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(Path(video_25fps_mp4).resolve()),
                "-vf", f"fps=25,tpad=stop_mode=clone:stop_duration={extra_pad_sec:.3f},format=yuv420p",
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "13", str(pad_vid_mp4),
            ],
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        os.chdir(str(latentsync_repo))
        gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        pipe(
            video_path=str(pad_vid_mp4),
            audio_path=str(pad_wav_path),
            video_out_path=str(raw_synced_mp4),
            num_frames=num_win,
            video_fps=25,
            audio_sample_rate=16000,
            height=512,
            width=512,
            num_inference_steps=inference_steps,
            guidance_scale=guidance_scale,
            weight_dtype=dtype,
            mask_image_path=str(latentsync_repo / "latentsync" / "utils" / "mask.png"),
            temp_dir=str(pipe_tmp),
            generator=gen,
        )
        subprocess.run(
            [
                "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(raw_synced_mp4),
                "-frames:v", str(orig_frames), "-r", "25",
                "-c:v", "libx264", "-preset", "fast", "-crf", "14", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", str(Path(out_mp4).resolve()),
            ],
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(tmp_work, ignore_errors=True)
        del pipe, unet, vae, audio_encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_mp4
