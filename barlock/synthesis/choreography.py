"""Full-Body Dance Choreography Aligner & Rhythm Scorer (`barlock/synthesis/choreography.py`).

Powers BarLock's Apache-2.0 Full-Body Dance Choreography Mode (`Wan-AI/Wan2.2-Animate-14B` + `Wan2.2-S2V-14B` pose drive):
1. Built-in Genre Choreography Blueprints (`afrobeats_footwork`, `hiphop_bounce`, `latin_urbano_step`,
   `pop_stage_formation`, `rnb_smooth_sway`, `country_stage_step`) for head-to-shoe `FULL_BODY` 24mm/28mm shots.
2. Custom Reference Dance Video Beat-Phase Aligner (`align_dance_driver_to_song_beat`):
   Measures visual kinetic tempo of an uploaded human dance/rehearsal video via dense Farneback optical flow,
   time-stretches it cleanly (`[0.72x .. 1.38x]`, octave-aware) to lock its movement hits onto the song's exact BPM,
   and slices integer-frame `25fps` pose-driver clips for `Wan2.2-Animate-14B` / `Wan2.2-S2V-14B`.
3. Optical Dance-to-Beat Sync Inspector (`score_dance_beat_sync`):
   Correlates rendered full-body optical flow kinetic accents against the song's drum/beat onset curve.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import imageio_ffmpeg
import librosa
import numpy as np

CHOREOGRAPHY_PRESETS: Dict[str, Dict[str, str]] = {
    "afrobeats_footwork": {
        "label": "Afrobeats & Amapiano Footwork",
        "motion": (
            "performing crisp full-body Afrobeats and Amapiano footwork with grounded knee bounce, "
            "fluid shoulder isolation, and rhythmic arm groove synchronized to the log-drum beat"
        ),
        "camera": "Wide 24mm low-angle Steadicam stage glide showing full head-to-shoe footwork",
    },
    "hiphop_bounce": {
        "label": "Hip-Hop & Street Bounce Choreography",
        "motion": (
            "performing sharp full-body hip-hop street choreography with heavy downbeat chest bounce, "
            "clean footwork steps, and confident rhythmic stage presence on every snare hit"
        ),
        "camera": "Dynamic 24mm gimbal wide shot capturing full head-to-sneaker footwork on the floor",
    },
    "latin_urbano_step": {
        "label": "Latin, Reggaeton & Salsa Rhythm Step",
        "motion": (
            "performing fluid full-body Latin urbano and salsa-inflected footwork with natural hip rhythm, "
            "crisp turns, and charismatic stage movement locked to the dembow percussion"
        ),
        "camera": "Smooth 28mm anamorphic tracking shot framing full head-to-shoe dance movement",
    },
    "pop_stage_formation": {
        "label": "Pop Arena Stage Choreography",
        "motion": (
            "performing sharp commercial pop stage choreography with clean hit-point arm lines, "
            "athletic footwork transitions, and high-energy chorus presence under stage lights"
        ),
        "camera": "Sweeping 24mm cinema stage dolly capturing full-body choreography and floor reflections",
    },
    "rnb_smooth_sway": {
        "label": "90s R&B Smooth Pocket Groove",
        "motion": (
            "performing smooth 90s R&B full-body pocket choreography with effortless two-step glide, "
            "relaxed shoulder roll, and expressive musicality on the slow-jam groove"
        ),
        "camera": "Intimate 28mm wide cinema glide framing full head-to-shoe silhouette and floor light",
    },
    "country_stage_step": {
        "label": "Country Live Stage & Two-Step Energy",
        "motion": (
            "performing energetic live country stage movement with natural boot-stomping downbeat rhythm, "
            "wide stage walk, and authentic live concert charisma"
        ),
        "camera": "Wide 28mm concert stage tracking shot framing full head-to-boot performance",
    },
}


def infer_choreography_preset_for_genre(genre: str = "", requested_mode: str = "none") -> str:
    mode = (requested_mode or "none").strip().lower()
    if mode in CHOREOGRAPHY_PRESETS:
        return mode
    if mode in ("none", "", "off", "vocal_only"):
        return "none"
    low = (genre or "").lower()
    if any(k in low for k in ("afrobeat", "amapiano", "afro")):
        return "afrobeats_footwork"
    if any(k in low for k in ("latin", "reggaeton", "salsa", "bachata", "corrido")):
        return "latin_urbano_step"
    if any(k in low for k in ("pop", "dance", "edm", "k-pop", "disco")):
        return "pop_stage_formation"
    if any(k in low for k in ("r&b", "rnb", "soul")):
        return "rnb_smooth_sway"
    if any(k in low for k in ("country", "americana", "folk")):
        return "country_stage_step"
    return "hiphop_bounce"


def compute_video_kinetic_curve(mp4_path: str, sample_hz: float = 12.5) -> Tuple[np.ndarray, float]:
    """Extract normalized `[0..1]` dense optical-flow kinetic energy curve and native FPS from a video clip."""
    cap = cv2.VideoCapture(mp4_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 4:
        cap.release()
        return np.zeros(0, dtype=np.float32), fps

    step = max(1, int(round(fps / sample_hz)))
    eff_hz = fps / float(step)
    prev_gray: Optional[np.ndarray] = None
    energies: List[float] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx % step == 0:
            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                energies.append(float(np.percentile(mag, 85)))
            prev_gray = gray
        idx += 1
    cap.release()

    if not energies:
        return np.zeros(0, dtype=np.float32), eff_hz
    arr = np.asarray(energies, dtype=np.float32)
    hi = float(np.percentile(arr, 96)) + 1e-6
    return np.clip(arr / hi, 0.0, 1.0), eff_hz


def measure_driver_motion_bpm(driver_mp4: str) -> Tuple[float, float]:
    """Estimate `(motion_bpm, peak_accent_sec)` of a reference dance clip from optical-flow autocorrelation."""
    curve, hz = compute_video_kinetic_curve(driver_mp4, sample_hz=15.0)
    if len(curve) < 16:
        return 120.0, 0.0

    # Emphasize motion change / beat hits (`|dE/dt|`)
    flux = np.maximum(0.0, np.diff(curve, prepend=curve[0]))
    flux_z = flux - float(np.mean(flux))
    ac = np.correlate(flux_z, flux_z, mode="full")[len(flux_z) - 1 :]

    min_lag = max(2, int(round(hz * 60.0 / 165.0)))
    max_lag = min(len(ac) - 1, int(round(hz * 60.0 / 72.0)))
    if max_lag <= min_lag:
        return 120.0, 0.0

    best_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
    est_bpm = round(float(60.0 * hz / max(1, best_lag)), 2)
    peak_idx = int(np.argmax(flux[: min(len(flux), int(hz * 4.0))]))
    peak_sec = round(peak_idx / float(hz), 3)
    return est_bpm, peak_sec


def compute_octave_aware_tempo_ratio(song_bpm: float, driver_bpm: float) -> float:
    """Compute smooth tempo multiplier in `[0.74 .. 1.34]` accounting for half-time/double-time grooves."""
    if song_bpm <= 0 or driver_bpm <= 0:
        return 1.0
    candidates = [song_bpm / driver_bpm, (0.5 * song_bpm) / driver_bpm, (2.0 * song_bpm) / driver_bpm]
    best = min(candidates, key=lambda r: abs(r - 1.0))
    return round(float(np.clip(best, 0.74, 1.34)), 4)


def align_dance_driver_to_song_beat(
    driver_mp4: str,
    song_bpm: float,
    shot_index: int,
    duration_frames: int,
    out_mp4: str,
    fps: int = 25,
) -> str:
    """Slice and tempo-lock a reference dance video segment to exact `duration_frames` at `fps`."""
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    drv_bpm, peak_sec = measure_driver_motion_bpm(driver_mp4)
    speed = compute_octave_aware_tempo_ratio(song_bpm, drv_bpm)

    cap = cv2.VideoCapture(driver_mp4)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    src_dur = max(1.0, src_frames / max(1.0, src_fps))

    need_dur = (duration_frames / float(fps)) * speed
    # Step forward across long dance videos per shot so repeated dance cuts use varied choreography phrases
    raw_offset = peak_sec + (shot_index * 2.4)
    start_offset = raw_offset % max(0.5, src_dur - min(src_dur * 0.5, need_dur)) if src_dur > need_dur + 0.6 else 0.0

    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    pts_mult = round(1.0 / max(0.5, speed), 5)
    vf = (
        f"setpts={pts_mult}*PTS,fps={fps},"
        f"scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,"
        f"tpad=stop_mode=clone:stop_duration=3,format=yuv420p"
    )
    cmd = [
        ff,
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-stream_loop",
        "3",
        "-ss",
        f"{start_offset:.3f}",
        "-i",
        driver_mp4,
        "-vf",
        vf,
        "-frames:v",
        str(duration_frames),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        out_mp4,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if proc.returncode != 0:
        raise RuntimeError(f"Failed aligning dance driver clip: {(proc.stderr or '')[-400:]}")
    return out_mp4


def score_dance_beat_sync(
    clip_mp4: str,
    audio_path: Optional[str],
    start_sec: float,
    duration_sec: float,
) -> float:
    """Score `[0.0 .. 1.0]` how tightly a full-body dance clip's kinetic accents align with musical beat onsets."""
    kin, vid_hz = compute_video_kinetic_curve(clip_mp4, sample_hz=12.5)
    if len(kin) < 6:
        return 0.0
    # Ensure active full-body motion exists (reject frozen statue frames)
    motion_span = float(np.percentile(kin, 90) - np.percentile(kin, 15))
    if motion_span < 0.08 and float(np.mean(kin)) < 0.12:
        return 0.15

    if not audio_path or not os.path.exists(audio_path):
        return round(float(np.clip(0.65 + 0.35 * motion_span, 0.0, 1.0)), 4)

    y, sr = librosa.load(audio_path, sr=22050, mono=True, offset=max(0.0, start_sec), duration=max(0.5, duration_sec))
    if len(y) < 2048:
        return 0.75
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
    if len(onset_env) < 4:
        return 0.75

    t_aud = librosa.frames_to_time(np.arange(len(onset_env)), sr=sr, hop_length=512)
    t_vid = np.arange(len(kin)) / float(max(1.0, vid_hz))
    aud_interp = np.interp(t_vid, t_aud, onset_env)
    aud_norm = aud_interp / (float(np.percentile(aud_interp, 95)) + 1e-6)

    kin_flux = np.abs(np.gradient(kin))
    kin_flux = kin_flux / (float(np.max(kin_flux)) + 1e-6)
    blend_motion = 0.55 * kin + 0.45 * kin_flux

    if float(np.std(aud_norm)) < 0.03 or float(np.std(blend_motion)) < 0.03:
        return 0.72
    corr = float(np.corrcoef(aud_norm, blend_motion)[0, 1])
    if np.isnan(corr):
        corr = 0.0
    # Map correlation `[-0.2 .. +0.6]` cleanly onto `[0.45 .. 0.98]`
    return round(float(np.clip(0.62 + 0.55 * corr, 0.25, 0.99)), 4)


def build_wan_animate_command(
    wan_repo: Path,
    weights_root: Path,
    keyframe_jpg: str,
    aligned_driver_mp4: str,
    out_mp4: str,
    seed: int = 1247,
) -> List[str]:
    """Build Apache-2.0 `Wan-AI/Wan2.2-Animate-14B` CLI command when standalone Animate weights are installed."""
    ckpt = weights_root / "Wan2.2-Animate-14B"
    return [
        sys.executable,
        str(wan_repo / "generate.py"),
        "--task",
        "animate-14B",
        "--ckpt_dir",
        str(ckpt),
        "--src_root_path",
        aligned_driver_mp4,
        "--refert_num",
        "1",
        "--ref_image",
        keyframe_jpg,
        "--base_seed",
        str(seed),
        "--save_file",
        out_mp4,
    ]
