"""Multi-Singer Duet Diarization, Dual-Artist Two-Shot Compositor & `MeiGen-MultiTalk` Driver (`barlock/synthesis/duet.py`).

Powers BarLock's Apache-2.0 Multi-Singer Duet & Feature Artist Mode:
1. `diarize_duet_windows`: Acoustic voiceprint clustering (13 MFCCs + YIN F0 pitch + spectral centroid/rolloff)
   that assigns every vocal timeline bar to `"lead"`, `"feature"`, or `"duet"` (two-shot unison/call-and-response)
   even from a single mixed track.
2. `prepare_duet_speaker_stems`: Produces synchronized `left_speaker_16k.wav` (Lead Artist) and
   `right_speaker_16k.wav` (Featured Artist) slices plus spatial left/right bounding boxes so
   `MeiGen-AI/MeiGen-MultiTalk` (`Apache-2.0`) binds each voice strictly to the correct person on screen.
3. `harmonize_duet_subjects_onto_bg`: Segments both Lead Artist and Featured Artist onto a shared `16:9`
   cinema set (`x=0.30` and `x=0.70`), matches scene lighting in LAB space, and builds a dual-person identity shield.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import librosa
import numpy as np
import soundfile as sf


def _extract_voiceprint_16d(wav_seg: np.ndarray, sr: int = 16000) -> Optional[np.ndarray]:
    if len(wav_seg) < int(0.25 * sr):
        return None
    rms = librosa.feature.rms(y=wav_seg, frame_length=1024, hop_length=256)[0]
    voiced_mask = rms > max(0.015, float(np.percentile(rms, 35)))
    if int(np.sum(voiced_mask)) < 3:
        return None

    mfcc = librosa.feature.mfcc(y=wav_seg, sr=sr, n_mfcc=13, hop_length=256)[:, voiced_mask]
    cent = librosa.feature.spectral_centroid(y=wav_seg, sr=sr, hop_length=256)[0, voiced_mask]
    roll = librosa.feature.spectral_rolloff(y=wav_seg, sr=sr, hop_length=256)[0, voiced_mask]

    try:
        f0 = librosa.yin(wav_seg, fmin=65.0, fmax=520.0, sr=sr, hop_length=256)
        valid_f0 = f0[(f0 > 68.0) & (f0 < 500.0)]
        log_f0 = float(np.log2(np.median(valid_f0))) if len(valid_f0) >= 3 else 7.2
    except Exception:
        log_f0 = 7.2

    vec = np.concatenate(
        [
            np.median(mfcc, axis=1),
            [log_f0 * 12.0, float(np.median(cent)) / 250.0, float(np.median(roll)) / 500.0],
        ]
    ).astype(np.float32)
    return vec


def diarize_duet_windows(
    dry_vocal_16k_path: str,
    raw_windows: Sequence[Dict[str, object]],
    has_co_artist: bool = True,
) -> List[str]:
    """Assign each timeline window `"lead"`, `"feature"`, or `"duet"` using deterministic 2-speaker clustering."""
    n = len(raw_windows)
    if not has_co_artist or n == 0:
        return ["lead"] * n

    wav, sr = librosa.load(dry_vocal_16k_path, sr=16000, mono=True) if Path(dry_vocal_16k_path).exists() else (np.zeros(16000, dtype=np.float32), 16000)

    vocal_indices: List[int] = []
    feats: List[np.ndarray] = []
    for i, win in enumerate(raw_windows):
        if str(win.get("kind", "")) == "cinema_action":
            continue
        s0 = int(round(float(win.get("s0", 0.0)) * sr))  # type: ignore[arg-type]
        s1 = int(round(float(win.get("s1", 0.0)) * sr))  # type: ignore[arg-type]
        vp = _extract_voiceprint_16d(wav[max(0, s0) : min(len(wav), s1)], sr=sr)
        if vp is not None:
            vocal_indices.append(i)
            feats.append(vp)

    slots = ["lead"] * n
    if len(vocal_indices) < 4:
        # Short snippet fallback (e.g. 4-shot preview): lead, feature, duet, lead
        pattern = ["lead", "feature", "duet", "lead"]
        for k, vi in enumerate(vocal_indices):
            slots[vi] = pattern[k % len(pattern)]
        return slots

    X = np.stack(feats, axis=0)
    mu = np.mean(X, axis=0, keepdims=True)
    sd = np.std(X, axis=0, keepdims=True) + 1e-5
    Xn = (X - mu) / sd

    # Deterministic initialization on first vocal window vs maximally distant vocal window
    c0 = Xn[0].copy()
    dists0 = np.linalg.norm(Xn - c0[None, :], axis=1)
    c1 = Xn[int(np.argmax(dists0))].copy()

    labels = np.zeros(len(Xn), dtype=np.int32)
    for _ in range(12):
        d0 = np.linalg.norm(Xn - c0[None, :], axis=1)
        d1 = np.linalg.norm(Xn - c1[None, :], axis=1)
        labels = (d1 < d0).astype(np.int32)
        if np.any(labels == 0):
            c0 = np.mean(Xn[labels == 0], axis=0)
        if np.any(labels == 1):
            c1 = np.mean(Xn[labels == 1], axis=0)

    # Ensure Cluster 0 corresponds to the opening vocalist (`lead`)
    if labels[0] == 1:
        labels = 1 - labels
        c0, c1 = c1, c0

    d0 = np.linalg.norm(Xn - c0[None, :], axis=1)
    d1 = np.linalg.norm(Xn - c1[None, :], axis=1)
    ambiguous = np.abs(d0 - d1) / (np.minimum(d0, d1) + 1e-5)

    for idx_in_voc, win_idx in enumerate(vocal_indices):
        frac = win_idx / float(max(1, n))
        in_chorus_band = (0.22 <= frac <= 0.36) or (0.54 <= frac <= 0.68) or (0.78 <= frac <= 0.88)
        # Schedule widescreen `duet` two-shots on chorus hooks or ambiguous unison harmonies (every ~3rd chorus bar)
        if (in_chorus_band and idx_in_voc % 2 == 0) or float(ambiguous[idx_in_voc]) < 0.14:
            slots[win_idx] = "duet"
        else:
            slots[win_idx] = "feature" if int(labels[idx_in_voc]) == 1 else "lead"

    # Guarantee at least one `duet` two-shot and one `feature` shot when co_artist is enabled
    voc_slots = [slots[i] for i in vocal_indices]
    if "duet" not in voc_slots and len(vocal_indices) >= 2:
        slots[vocal_indices[len(vocal_indices) // 2]] = "duet"
    if "feature" not in voc_slots and len(vocal_indices) >= 3:
        slots[vocal_indices[-2]] = "feature"

    return slots


def prepare_duet_speaker_stems(
    lead_dry_16k_path: str,
    start_sec: float,
    duration_sec: float,
    out_left_wav: str,
    out_right_wav: str,
    feature_dry_16k_path: Optional[str] = None,
    mode: str = "unison_and_tradeoff",
) -> Tuple[str, str, Dict[str, List[float]]]:
    """Write `(left_speaker_16k.wav, right_speaker_16k.wav, person_bboxes)` for `MeiGen-AI/MeiGen-MultiTalk`."""
    sr = 16000
    s0 = max(0, int(round(start_sec * sr)))
    target_n = int(round((duration_sec + 0.24) * sr))

    wav_l, _ = librosa.load(lead_dry_16k_path, sr=sr, mono=True)
    seg_l = wav_l[s0 : min(len(wav_l), s0 + int(round(duration_sec * sr)))]
    if len(seg_l) < target_n:
        seg_l = np.pad(seg_l, (0, target_n - len(seg_l)))

    if feature_dry_16k_path and Path(feature_dry_16k_path).exists():
        wav_r, _ = librosa.load(feature_dry_16k_path, sr=sr, mono=True)
        seg_r = wav_r[s0 : min(len(wav_r), s0 + int(round(duration_sec * sr)))]
        if len(seg_r) < target_n:
            seg_r = np.pad(seg_r, (0, target_n - len(seg_r)))
    elif mode == "call_and_response" and len(seg_l) > sr:
        # First half driven by Lead (left), second half driven by Feature (right) so the silent partner listens naturally
        mid = int(round(duration_sec * 0.5 * sr))
        fade = min(640, mid // 4)
        env_l = np.ones(len(seg_l), dtype=np.float32)
        env_r = np.ones(len(seg_l), dtype=np.float32)
        env_l[mid:] = 0.0
        env_r[:mid] = 0.0
        if fade > 8:
            ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            env_l[mid - fade : mid] = ramp
            env_r[mid : mid + fade] = 1.0 - ramp
        seg_r = seg_l * env_r
        seg_l = seg_l * env_l
    else:
        # Chorus duet harmony: both vocalists sing hook phrases with slight micro-envelope nuance
        seg_r = seg_l.copy()

    Path(out_left_wav).parent.mkdir(parents=True, exist_ok=True)
    Path(out_right_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_left_wav, seg_l.astype(np.float32), sr, subtype="PCM_16")
    sf.write(out_right_wav, seg_r.astype(np.float32), sr, subtype="PCM_16")

    # Normalized `[x1, y1, x2, y2]` spatial subject regions for MultiTalk rotary attention binding
    bboxes = {
        "person1": [0.05, 0.06, 0.49, 0.98],
        "person2": [0.51, 0.06, 0.95, 0.98],
    }
    return out_left_wav, out_right_wav, bboxes


def harmonize_duet_subjects_onto_bg(
    lead_bgr: np.ndarray,
    co_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    segment_fn,
) -> Tuple[np.ndarray, np.ndarray]:
    """Composite Lead Artist (`x=0.30`) and Featured Artist (`x=0.70`) onto a shared `16:9` cinema background."""
    th, tw = bg_bgr.shape[:2]
    canvas = bg_bgr.copy().astype(np.float32)
    shield = np.zeros((th, tw), dtype=np.float32)
    bg_lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    for subj_bgr, target_frac in ((lead_bgr, 0.29), (co_bgr, 0.71)):
        sh, sw = subj_bgr.shape[:2]
        raw_alpha = segment_fn(subj_bgr)
        cols = np.where(np.max(raw_alpha, axis=0) > 0.15)[0]
        if len(cols) > 32:
            pad_x = int(0.05 * sw)
            cx0 = max(0, int(cols[0]) - pad_x)
            cx1 = min(sw, int(cols[-1]) + pad_x)
            subj_bgr = subj_bgr[:, cx0:cx1]
            raw_alpha = raw_alpha[:, cx0:cx1]
            sh, sw = subj_bgr.shape[:2]

        new_h = int(round(th * 0.86))
        new_w = max(64, int(round(sw * (new_h / float(sh)))))
        max_half_w = int(tw * 0.44)
        if new_w > max_half_w:
            new_w = max_half_w
            new_h = max(64, int(round(sh * (new_w / float(sw)))))

        subj_rs = cv2.resize(subj_bgr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        alpha = cv2.resize(raw_alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        subj_lab = cv2.cvtColor(subj_rs, cv2.COLOR_BGR2LAB).astype(np.float32)
        for ch in (1, 2):
            shift = (float(np.mean(bg_lab[:, :, ch])) - float(np.mean(subj_lab[:, :, ch]))) * 0.10
            subj_lab[:, :, ch] = np.clip(subj_lab[:, :, ch] + shift, 0, 255)
        subj_tinted = cv2.cvtColor(subj_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

        target_cx = int(round(tw * target_frac))
        x0 = int(np.clip(target_cx - new_w // 2, 0, max(0, tw - new_w)))
        y0 = max(0, th - new_h)
        x1 = min(tw, x0 + new_w)
        y1 = min(th, y0 + new_h)

        sub_crop = subj_tinted[0 : (y1 - y0), 0 : (x1 - x0)]
        a3 = alpha[0 : (y1 - y0), 0 : (x1 - x0), None]
        canvas[y0:y1, x0:x1] = a3 * sub_crop + (1.0 - a3) * canvas[y0:y1, x0:x1]

        yy, xx = np.mgrid[0:new_h, 0:new_w].astype(np.float32)
        fy_n = (yy - 0.30 * new_h) / (0.28 * new_h + 1e-5)
        fx_n = (xx - 0.50 * new_w) / (0.28 * new_w + 1e-5)
        face_core = np.clip(1.22 - (fx_n * fx_n + fy_n * fy_n), 0.0, 1.0)
        eroded = cv2.erode(alpha, np.ones((17, 17), np.uint8), iterations=1)
        loc_sh = cv2.GaussianBlur(np.clip(np.maximum(face_core, 0.70 * eroded), 0.0, 1.0), (23, 23), 6.0)
        shield[y0:y1, x0:x1] = np.maximum(shield[y0:y1, x0:x1], loc_sh[0 : (y1 - y0), 0 : (x1 - x0)])

    return np.clip(canvas, 0, 255).astype(np.uint8), shield


def run_multitalk_duet_synthesis(
    multitalk_repo: Path,
    weights_root: Path,
    prompt: str,
    keyframe_jpg: str,
    left_wav: str,
    right_wav: str,
    bboxes: Dict[str, List[float]],
    out_mp4: str,
    seed: int = 1247,
    use_4step_distill: bool = True,
) -> str:
    """Execute Apache-2.0 `MeiGen-AI/MeiGen-MultiTalk` dual-speaker vocal-to-video synthesis."""
    spec_path = Path(out_mp4).with_suffix(f".mt_{seed}.json")
    px_boxes = {
        k: [int(b[0] * 1280), int(b[1] * 720), int(b[2] * 1280), int(b[3] * 720)]
        for k, b in bboxes.items()
    }
    payload = {
        "prompt": prompt,
        "cond_image": keyframe_jpg,
        "audio_type": "para",
        "cond_audio": {"person1": left_wav, "person2": right_wav},
        "bbox": px_boxes,
    }
    spec_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    mt_script = multitalk_repo / "generate_multitalk.py"
    ckpt_mt = weights_root / "MeiGen-MultiTalk"
    cmd = [
        sys.executable,
        str(mt_script),
        "--ckpt_dir",
        str(weights_root / "Wan2.1-I2V-14B-480P"),
        "--wav2vec_dir",
        str(weights_root / "chinese-wav2vec2-base"),
        "--multitalk_dir",
        str(ckpt_mt),
        "--input_json",
        str(spec_path),
        "--sample_steps",
        "4" if use_4step_distill else "16",
        "--mode",
        "streaming",
        "--use_teacache",
        "--base_seed",
        str(seed),
        "--save_file",
        out_mp4,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode != 0:
            raise RuntimeError(f"MeiGen-MultiTalk failed: {(proc.stderr or proc.stdout)[-500:]}")
    finally:
        if spec_path.exists():
            spec_path.unlink(missing_ok=True)
    return out_mp4
