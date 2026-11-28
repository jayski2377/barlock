"""Real-Human Whole-Body `AAPose` Motion Library, ONNX Pose Extractor & Keyframe Retargeter (`barlock/synthesis/motion_library.py`).

Powers expressive upper-body vocal swagger, rap hand gestures, 15-second webcam/phone "Record My Vibe" transfer,
and full-body dance choreography for `Wan2.2-S2V-14B` (`pose_video`) and `Wan2.2-Animate-14B` (`Apache-2.0`):
1. Uses Apache-2.0 `dw-ll_ucoco_384.onnx` (133-keypoint COCO-WholeBody SimCC) to extract 20-body + 21-left-hand +
   21-right-hand `AAPose` skeletons from real human reference/webcam/dance videos.
2. Ships captured real-human motion sequences in `barlock/assets/motions/*.json` so every genre and every rap/vocal
   bar gets authentic human bounce, shoulder sway, hand gestures, or footwork out of the box with zero user setup.
3. Retargets any motion sequence to the artist's exact starting position & shoulder scale in `keyframe_jpg` (with a
   smooth 4-frame onset blend from the keyframe pose) and renders the exact RGB `AAPose` skeleton conditioning video
   on a `[0, 0, 0]` black canvas expected by `WanS2V.load_pose_cond` and `WanAnimate`.
"""
from __future__ import annotations

import colorsys
import json
import math
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from barlock.identity.vault import get_cache_dir
from barlock.synthesis.choreography import compute_octave_aware_tempo_ratio

DWPOSE_ONNX_URL = "https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx"
ASSETS_MOTION_DIR = Path(__file__).resolve().parent.parent / "assets" / "motions"

# Exact Alibaba Wan2.2 `draw_aapose_new` 1-based limb pairs and RGB colors (`wan/modules/animate/preprocess/human_visualization.py`)
WAN_LIMB_SEQ: List[Tuple[int, int]] = [
    (2, 3),
    (2, 6),   # shoulders
    (3, 4),
    (4, 5),   # right arm
    (6, 7),
    (7, 8),   # left arm
    (2, 9),
    (9, 10),
    (10, 11), # right leg
    (2, 12),
    (12, 13),
    (13, 14), # left leg
    (2, 1),   # neck -> nose
    (1, 15),
    (15, 17),
    (1, 16),
    (16, 18), # upper face (nose, eyes, ears; zero mouth lock so audio drives lips freely!)
    (14, 19),
    (11, 20), # feet
]

WAN_BODY_COLORS_RGB: List[Tuple[int, int, int]] = [
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
    (255, 0, 85),
    (200, 200, 0),
    (100, 100, 0),
]

WAN_HAND_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

PERFORMANCE_MOTION_STYLES: Dict[str, Dict[str, str]] = {
    "rap_point_handheld": {
        "file": "rap_point_handheld.json",
        "prompt_cue": "vibing hard on the beat with natural shoulder bounce, torso lean, and expressive rap hand gestures toward the camera",
    },
    "rap_mic_crowd": {
        "file": "rap_mic_crowd.json",
        "prompt_cue": "performing live with charismatic head nod, active upper-body groove, and expressive stage hand movement on every snare",
    },
    "rap_chain_bounce": {
        "file": "rap_chain_bounce.json",
        "prompt_cue": "riding the rhythm with heavy downbeat chest bounce, confident shoulder swagger, and expressive hand emphasis",
    },
    "rap_arms_wide": {
        "file": "rap_arms_wide.json",
        "prompt_cue": "commanding the hook with wide open-arm stage energy, rhythmic torso sway, and energetic head movement",
    },
    "rap_profile_turn": {
        "file": "rap_profile_turn.json",
        "prompt_cue": "turning smoothly into the lens with rhythmic shoulder movement, natural head groove, and expressive hand motion",
    },
    "vocal_expressive_sway": {
        "file": "vocal_expressive_sway.json",
        "prompt_cue": "singing with natural full-torso breathing, fluid shoulder sway, and expressive musical hand movement",
    },
    "self_anchored_groove": {
        "file": "rap_mic_crowd.json",
        "prompt_cue": "grooving smoothly on the beat with charismatic head nod and shoulder swagger while hands stay steadily anchored in their exact starting pose",
    },
}

CHOREO_TO_MOTION_FILE: Dict[str, str] = {
    "afrobeats_footwork": "dance_club_rhythm.json",
    "hiphop_bounce": "dance_fullbody_groove.json",
    "latin_urbano_step": "dance_club_rhythm.json",
    "pop_stage_formation": "dance_fullbody_groove.json",
    "rnb_smooth_sway": "vocal_expressive_sway.json",
    "country_stage_step": "dance_fullbody_groove.json",
}

_POSE_SESS = None


def ensure_dwpose_onnx(allow_download: bool = True) -> Optional[str]:
    p = get_cache_dir() / "dw-ll_ucoco_384.onnx"
    if p.exists() and p.stat().st_size > 100_000_000:
        return str(p)
    if not allow_download:
        return None
    req = urllib.request.Request(DWPOSE_ONNX_URL, headers={"User-Agent": "BarLock/0.5 (Apache-2.0)"})
    tmp = p.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=240) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, p)
    return str(p)


def _get_pose_sess(allow_download: bool = True):
    global _POSE_SESS
    if _POSE_SESS is not None:
        return _POSE_SESS
    onnx_p = ensure_dwpose_onnx(allow_download=allow_download)
    if not onnx_p:
        return None
    import onnxruntime as ort

    avail = ort.get_available_providers()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    _POSE_SESS = ort.InferenceSession(onnx_p, sess_options=opts, providers=providers)
    return _POSE_SESS


def split_coco133_to_aapose(kps133: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert `(133, 3)` `[x_norm, y_norm, score]` into Wan2.2 `(20, 3)` body + `(21, 3)` lhand + `(21, 3)` rhand."""
    idx_a = [0, 6, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 17, 20]
    idx_b = [0, 5, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3, 18, 21]
    body = np.zeros((20, 3), dtype=np.float32)
    body[:, :2] = 0.5 * (kps133[idx_a, :2] + kps133[idx_b, :2])
    body[:, 2] = np.minimum(kps133[idx_a, 2], kps133[idx_b, 2])
    lhand = kps133[91:112].astype(np.float32).copy()
    rhand = kps133[112:133].astype(np.float32).copy()
    return body, lhand, rhand


def extract_frame_aapose(
    bgr: np.ndarray,
    subject_center_x: float = 0.5,
    full_body_crop: bool = False,
    allow_download: bool = True,
    wide_frame: bool = False,
) -> Optional[Dict[str, np.ndarray]]:
    """Extract normalized `[0..1]` image-space `(body_20x3, lhand_21x3, rhand_21x3)` from a BGR frame."""
    sess = _get_pose_sess(allow_download=allow_download)
    if sess is None or bgr is None or bgr.size == 0:
        return None

    h, w = bgr.shape[:2]
    # Build an aspect-locked `3:4` (`288:384`) padded window centered on the subject so arms/hands are never clipped
    win_h = int(round(h * (1.06 if full_body_crop else 1.14)))
    win_w = int(round(win_h * 0.75))
    if wide_frame and win_w < int(w * 0.88):
        win_w = int(round(w * 0.88))
        win_h = int(round(win_w / 0.75))
    elif full_body_crop and win_w < int(w * 0.65):
        win_w = int(round(w * 0.72))
        win_h = int(round(win_w / 0.75))

    cx = int(round(w * float(np.clip(subject_center_x, 0.20, 0.80))))
    cy = h // 2
    x0 = cx - win_w // 2
    y0 = cy - win_h // 2

    canvas = np.zeros((win_h, win_w, 3), dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + win_w), min(h, y0 + win_h)
    dx0, dy0 = sx0 - x0, sy0 - y0
    if sx1 > sx0 and sy1 > sy0:
        canvas[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = bgr[sy0:sy1, sx0:sx1]

    rs = cv2.resize(canvas, (288, 384), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(rs, cv2.COLOR_BGR2RGB).astype(np.float32)
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    inp = ((rgb - mean) / std).transpose(2, 0, 1)[None, ...]

    simcc_x, simcc_y = sess.run(None, {"input": inp})
    px_288 = np.argmax(simcc_x[0], axis=-1).astype(np.float32) / 2.0
    py_384 = np.argmax(simcc_y[0], axis=-1).astype(np.float32) / 2.0
    conf = np.minimum(np.max(simcc_x[0], axis=-1), np.max(simcc_y[0], axis=-1)).astype(np.float32)

    # Map back to original image normalized `[0..1]` coordinates
    img_x = (x0 + (px_288 / 288.0) * win_w) / float(w)
    img_y = (y0 + (py_384 / 384.0) * win_h) / float(h)
    kps133 = np.stack([img_x, img_y, conf], axis=-1)
    body, lhand, rhand = split_coco133_to_aapose(kps133)
    return {"body": body, "lhand": lhand, "rhand": rhand}


def _smooth_pose_track(arr: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Apply zero-phase temporal smoothing across `(T, K, 3)` `[x, y, conf]` keypoints to remove single-frame jitter."""
    if len(arr) < kernel:
        return arr
    out = arr.copy()
    pad = kernel // 2
    weights = np.hanning(kernel + 2)[1:-1].astype(np.float32)
    weights /= np.sum(weights)
    padded = np.pad(arr[:, :, :2], ((pad, pad), (0, 0), (0, 0)), mode="edge")
    smoothed_xy = np.zeros_like(arr[:, :, :2])
    for i in range(kernel):
        smoothed_xy += weights[i] * padded[i : i + len(arr)]
    out[:, :, :2] = smoothed_xy
    return out


def extract_video_aapose_sequence(
    video_path: str,
    target_fps: float = 25.0,
    max_seconds: float = 8.0,
    full_body_crop: bool = False,
    estimated_bpm: float = 120.0,
) -> Dict[str, object]:
    """Extract a smoothed, real-human `AAPose` sequence dict from an `.mp4`/`.mov`/`.webm` video."""
    cap = cv2.VideoCapture(video_path)
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        raise ValueError(f"Empty or unreadable motion video: {video_path}")

    max_src_frames = int(round(min(total, max_seconds * src_fps)))
    step = max(1.0, src_fps / target_fps)
    sample_indices = [int(round(i * step)) for i in range(int(max_src_frames / step)) if int(round(i * step)) < total]

    bodies: List[np.ndarray] = []
    lhands: List[np.ndarray] = []
    rhands: List[np.ndarray] = []
    cur_cx = 0.50

    for f_idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        pose = extract_frame_aapose(bgr, subject_center_x=cur_cx, full_body_crop=full_body_crop)
        if pose is None:
            continue
        b = pose["body"]
        if b[1, 2] > 0.25:
            cur_cx = float(0.7 * cur_cx + 0.3 * np.clip(b[1, 0], 0.22, 0.78))
        bodies.append(b)
        lhands.append(pose["lhand"])
        rhands.append(pose["rhand"])
    cap.release()

    if len(bodies) < 4:
        raise RuntimeError(f"Could not detect human pose sequence in {video_path}")

    b_arr = _smooth_pose_track(np.stack(bodies, axis=0), kernel=5)
    lh_arr = _smooth_pose_track(np.stack(lhands, axis=0), kernel=3)
    rh_arr = _smooth_pose_track(np.stack(rhands, axis=0), kernel=3)

    return {
        "fps": round(src_fps / step, 2),
        "bpm": round(float(estimated_bpm), 2),
        "frame_count": int(len(b_arr)),
        "body": np.round(b_arr, 4).tolist(),
        "lhand": np.round(lh_arr, 4).tolist(),
        "rhand": np.round(rh_arr, 4).tolist(),
    }


def select_vocal_motion_style(artist_genre: str, vocal_delivery: str, shot_position: int, section: str) -> str:
    """Cycle varied, natural performance motion styles across bars so consecutive shots never repeat the same move."""
    blob = f"{artist_genre} {vocal_delivery}".lower()
    is_rap = any(k in blob for k in ("rap", "hip-hop", "hip hop", "drill", "trap", "corrido", "urbano", "reggaeton"))
    if is_rap:
        if section.lower() in ("hook", "chorus", "drop"):
            cycle = ["rap_arms_wide", "rap_point_handheld", "rap_mic_crowd", "rap_chain_bounce"]
        else:
            cycle = ["rap_point_handheld", "rap_mic_crowd", "rap_chain_bounce", "rap_profile_turn"]
        return cycle[(shot_position - 1) % len(cycle)]
    return "vocal_expressive_sway" if (shot_position % 2 == 1) else "rap_mic_crowd"


def load_builtin_motion_sequence(style_or_choreo: str) -> Optional[Dict[str, object]]:
    """Load a bundled real-human `AAPose` sequence from `barlock/assets/motions/`."""
    fname = ""
    if style_or_choreo in PERFORMANCE_MOTION_STYLES:
        fname = PERFORMANCE_MOTION_STYLES[style_or_choreo]["file"]
    elif style_or_choreo in CHOREO_TO_MOTION_FILE:
        fname = CHOREO_TO_MOTION_FILE[style_or_choreo]
    elif style_or_choreo.endswith(".json"):
        fname = style_or_choreo
    if not fname:
        return None
    p = ASSETS_MOTION_DIR / fname
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _infer_keyframe_anchor(keyframe_bgr: np.ndarray, full_body: bool = False) -> Tuple[Optional[Dict[str, np.ndarray]], float, float, float]:
    """Detect `(kf_pose, neck_x, neck_y, shoulder_span)` in `keyframe_bgr` via DWPose ONNX with YuNet fallback."""
    pose = extract_frame_aapose(keyframe_bgr, subject_center_x=0.50, full_body_crop=full_body, allow_download=True)
    if pose is not None:
        b = pose["body"]
        if b[1, 2] > 0.22 and b[2, 2] > 0.20 and b[5, 2] > 0.20:
            nx, ny = float(b[1, 0]), float(b[1, 1])
            span = float(np.hypot(b[5, 0] - b[2, 0], b[5, 1] - b[2, 1]))
            if 0.05 <= span <= 0.65:
                return pose, nx, ny, span

    # Fallback: estimate neck & shoulder anchor from MIT YuNet face box
    try:
        from barlock.identity.vault import ensure_yunet_onnx

        h, w = keyframe_bgr.shape[:2]
        det = cv2.FaceDetectorYN.create(ensure_yunet_onnx(), "", (w, h), 0.38, 0.3, 5000)
        _, faces = det.detect(keyframe_bgr)
        if faces is not None and len(faces) > 0:
            best = max(faces, key=lambda f: f[2] * f[3])
            fx, fy, fw, fh = [float(v) for v in best[:4]]
            nx = (fx + 0.5 * fw) / float(w)
            ny = (fy + 1.32 * fh) / float(h)
            span = np.clip((fw * 2.15) / float(w), 0.10, 0.42)
            return None, float(nx), float(ny), float(span)
    except Exception:
        pass
    return None, 0.50, (0.28 if full_body else 0.42), (0.14 if full_body else 0.24)


def draw_wan_aapose_frame(
    height: int,
    width: int,
    body_20x3: np.ndarray,
    lhand_21x3: Optional[np.ndarray] = None,
    rhand_21x3: Optional[np.ndarray] = None,
    threshold: float = 0.22,
    draw_head: bool = False,
) -> np.ndarray:
    """Render one RGB `[0, 0, 0]` black-canvas `AAPose` frame matching Alibaba Wan2.2 `draw_aapose_new`.

    Note: `draw_head=False` on vocal lip-sync shots keeps facial/jaw pixels unconstrained so `Wan2.2-S2V-14B`
    drives head micro-tilt, jaw, lips, and chinstrap beard cleanly from the dry vocal + artist reference image,
    while neck, shoulders, torso, arms, wrists, and 21-finger hands follow the real performance motion!
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    kp = body_20x3.copy()
    if not draw_head:
        kp[[0, 14, 15, 16, 17], 2] = 0.0

    px = np.zeros((20, 3), dtype=np.float32)
    px[:, 0] = kp[:, 0] * width
    px[:, 1] = kp[:, 1] * height
    px[:, 2] = kp[:, 2]

    stickwidth = max(int(min(height, width) / 200) - 1, 2)

    for (k1_idx, k2_idx), col_rgb in zip(WAN_LIMB_SEQ, WAN_BODY_COLORS_RGB):
        p1 = px[k1_idx - 1]
        p2 = px[k2_idx - 1]
        if p1[2] < threshold or p2[2] < threshold:
            continue
        if not (2 <= p1[0] < width - 2 and 2 <= p1[1] < height - 2 and 2 <= p2[0] < width - 2 and 2 <= p2[1] < height - 2):
            continue
        Y = np.array([p1[0], p2[0]])
        X = np.array([p1[1], p2[1]])
        mX, mY = float(np.mean(X)), float(np.mean(Y))
        length = float(np.hypot(X[0] - X[1], Y[0] - Y[1]))
        if length < 2.0:
            continue
        angle = math.degrees(math.atan2(X[0] - X[1], Y[0] - Y[1]))
        poly = cv2.ellipse2Poly((int(mY), int(mX)), (max(1, int(length / 2)), stickwidth), int(angle), 0, 360, 1)
        bgr_limb = (int(col_rgb[2] * 0.6), int(col_rgb[1] * 0.6), int(col_rgb[0] * 0.6))
        cv2.fillConvexPoly(canvas, poly, bgr_limb)

    for idx_k, (pt, col_rgb) in enumerate(zip(px, WAN_BODY_COLORS_RGB)):
        if pt[2] < threshold:
            continue
        if 2 <= pt[0] < width - 2 and 2 <= pt[1] < height - 2:
            cv2.circle(canvas, (int(pt[0]), int(pt[1])), stickwidth, (col_rgb[2], col_rgb[1], col_rgb[0]), thickness=-1)

    hand_stick = max(stickwidth // 2, 1)
    for hand_arr in (lhand_21x3, rhand_21x3):
        if hand_arr is None or len(hand_arr) < 21:
            continue
        hx = hand_arr[:, 0] * width
        hy = hand_arr[:, 1] * height
        hc = hand_arr[:, 2]
        for ie, (e1, e2) in enumerate(WAN_HAND_EDGES):
            if hc[e1] < threshold or hc[e2] < threshold:
                continue
            x1, y1, x2, y2 = int(hx[e1]), int(hy[e1]), int(hx[e2]), int(hy[e2])
            if 2 <= x1 < width - 2 and 2 <= y1 < height - 2 and 2 <= x2 < width - 2 and 2 <= y2 < height - 2:
                r_f, g_f, b_f = colorsys.hsv_to_rgb(ie / float(len(WAN_HAND_EDGES)), 1.0, 1.0)
                cv2.line(canvas, (x1, y1), (x2, y2), (int(b_f * 255), int(g_f * 255), int(r_f * 255)), thickness=hand_stick)
        for i_p in range(21):
            if hc[i_p] >= threshold and 2 <= hx[i_p] < width - 2 and 2 <= hy[i_p] < height - 2:
                cv2.circle(canvas, (int(hx[i_p]), int(hy[i_p])), hand_stick, (255, 0, 0), thickness=-1)

    return canvas


def _interp_1d_valid(vals: np.ndarray, valid: np.ndarray, default_val: float, is_angle: bool = False) -> np.ndarray:
    """Fill missing/low-confidence frames via linear interpolation (unwrapped for angles) so 0-conf frames never spike."""
    n = len(vals)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    idx = np.arange(n, dtype=np.float32)
    v_idx = np.where(valid)[0]
    if len(v_idx) == 0:
        return np.full((n,), default_val, dtype=np.float32)
    v_vals = vals[v_idx].astype(np.float64)
    if is_angle and len(v_vals) >= 2:
        v_vals = np.unwrap(v_vals)
    interp = np.interp(idx, v_idx.astype(np.float64), v_vals)
    if len(interp) >= 5:
        kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
        interp = np.pad(interp, (1, 1), mode="edge")
        interp = np.convolve(interp, kernel, mode="valid")
    return interp.astype(np.float32)


def _blend_angle(a0: float, a1: float, alpha: float) -> float:
    diff = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
    return a0 + alpha * diff


def render_retargeted_wan_pose_mp4(
    keyframe_jpg: str,
    out_mp4: str,
    duration_sec: float,
    song_bpm: float = 120.0,
    shot_index: int = 0,
    motion_style: str = "rap_point_handheld",
    custom_driver_mp4: Optional[str] = None,
    full_body: bool = False,
    target_fps: int = 16,
    width: int = 1024,
    height: int = 576,
) -> Optional[str]:
    """Build a BPM-synced, anatomically rigid forward-kinematic `Wan2.2` `AAPose` RGB skeleton `.mp4` on `[0, 0, 0]`."""
    seq: Optional[Dict[str, object]] = None
    if custom_driver_mp4 and os.path.exists(custom_driver_mp4):
        try:
            seq = extract_video_aapose_sequence(
                custom_driver_mp4,
                target_fps=float(target_fps),
                max_seconds=max(6.0, duration_sec + 2.0),
                full_body_crop=full_body,
                estimated_bpm=song_bpm,
            )
        except Exception:
            seq = None

    if seq is None:
        seq = load_builtin_motion_sequence(motion_style)
    if seq is None:
        return None

    kf_bgr = cv2.imread(keyframe_jpg)
    if kf_bgr is None:
        return None
    kf_pose, tgt_nx, tgt_ny, tgt_span = _infer_keyframe_anchor(kf_bgr, full_body=full_body)
    if motion_style == "self_anchored_groove":
        wide_pose = extract_frame_aapose(kf_bgr, subject_center_x=0.50, full_body_crop=full_body, allow_download=True, wide_frame=True)
        if wide_pose is not None and float(wide_pose["body"][1, 2]) > 0.22:
            kf_pose = wide_pose
            wb = wide_pose["body"]
            tgt_nx, tgt_ny = float(wb[1, 0]), float(wb[1, 1])
            w_span = float(np.hypot(wb[5, 0] - wb[2, 0], wb[5, 1] - wb[2, 1]))
            if 0.05 <= w_span <= 0.65:
                tgt_span = w_span

    b_src = np.asarray(seq["body"], dtype=np.float32)
    lh_src = np.asarray(seq["lhand"], dtype=np.float32)
    rh_src = np.asarray(seq["rhand"], dtype=np.float32)
    src_fps = float(seq.get("fps", 25.0))
    seq_bpm = float(seq.get("bpm", 110.0))
    n_src = len(b_src)
    if n_src == 0:
        return None

    # Work in aspect-corrected coordinates `(X = x * ar, Y = y)` so rotating limbs preserves exact pixel bone lengths!
    ar = float(width) / max(1.0, float(height))
    sh_span_px = float(np.clip(tgt_span * ar, 0.14, 0.58))
    sh_half = 0.5 * sh_span_px
    base_nx_px = float(tgt_nx * ar)
    base_ny_px = float(tgt_ny)

    # Pre-clean continuous anatomical angles & beat groove offsets from the real-human source clip
    v_neck = b_src[:, 1, 2] > 0.25
    src_nx_s = _interp_1d_valid(b_src[:, 1, 0] * ar, v_neck, 0.5 * ar)
    src_ny_s = _interp_1d_valid(b_src[:, 1, 1], v_neck, 0.38)
    # Remove slow camera walk-drift via moving window (or median) while keeping beat bounce & sway
    win = min(max(9, int(round(src_fps * 1.2))), n_src)
    if n_src >= 7:
        pad_n = win // 2
        kern = np.ones(win, dtype=np.float32) / float(win)
        drift_x = np.convolve(np.pad(src_nx_s, (pad_n, win - 1 - pad_n), mode="edge"), kern, mode="valid")
        drift_y = np.convolve(np.pad(src_ny_s, (pad_n, win - 1 - pad_n), mode="edge"), kern, mode="valid")
    else:
        drift_x = np.full_like(src_nx_s, float(np.median(src_nx_s)))
        drift_y = np.full_like(src_ny_s, float(np.median(src_ny_s)))

    v_sh = (b_src[:, 2, 2] > 0.25) & (b_src[:, 5, 2] > 0.25)
    raw_spans = np.hypot((b_src[:, 5, 0] - b_src[:, 2, 0]) * ar, b_src[:, 5, 1] - b_src[:, 2, 1])
    src_span_px = float(np.median(raw_spans[v_sh])) if np.any(v_sh) else 0.32
    groove_scale = float(np.clip(sh_span_px / max(0.10, src_span_px), 0.55, 1.65))
    groove_dx = np.clip((src_nx_s - drift_x) * groove_scale * 0.75, -0.38 * sh_half, 0.38 * sh_half)
    groove_dy = np.clip((src_ny_s - drift_y) * groove_scale * 0.85, -0.28 * sh_half, 0.28 * sh_half)

    raw_tilt = np.arctan2(b_src[:, 5, 1] - b_src[:, 2, 1], (b_src[:, 5, 0] - b_src[:, 2, 0]) * ar)
    tilt_s = _interp_1d_valid(raw_tilt, v_sh, 0.0, is_angle=True)
    tilt_delta = np.clip(tilt_s - float(np.median(tilt_s)), -0.20, 0.20)

    def _limb_angle_series(j_parent: int, j_child: int, default_ang: float) -> np.ndarray:
        valid_l = (b_src[:, j_parent, 2] > 0.25) & (b_src[:, j_child, 2] > 0.25)
        dx_l = (b_src[:, j_child, 0] - b_src[:, j_parent, 0]) * ar
        dy_l = b_src[:, j_child, 1] - b_src[:, j_parent, 1]
        valid_l = valid_l & (np.hypot(dx_l, dy_l) > 0.015)
        angs = np.arctan2(dy_l, dx_l)
        return _interp_1d_valid(angs, valid_l, default_ang, is_angle=True)

    ang_ru_s = _limb_angle_series(2, 3, math.radians(105.0))
    ang_rf_s = _limb_angle_series(3, 4, math.radians(65.0))
    ang_lu_s = _limb_angle_series(5, 6, math.radians(75.0))
    ang_lf_s = _limb_angle_series(6, 7, math.radians(115.0))

    # Extract exact Frame-0 bone lengths & starting angles from keyframe (or realistic human proportions)
    k_b = kf_pose["body"] if kf_pose is not None else None
    k_lh = kf_pose["lhand"] if kf_pose is not None else None
    k_rh = kf_pose["rhand"] if kf_pose is not None else None

    def _kf_bone(j_p: int, j_c: int, def_len: float, min_l: float, max_l: float, def_ang: float) -> Tuple[float, float]:
        if k_b is not None and k_b[j_p, 2] > 0.22 and k_b[j_c, 2] > 0.22:
            dx0 = float(k_b[j_c, 0] - k_b[j_p, 0]) * ar
            dy0 = float(k_b[j_c, 1] - k_b[j_p, 1])
            ln = float(np.hypot(dx0, dy0))
            if ln > 0.01:
                return float(np.clip(ln, min_l, max_l)), math.atan2(dy0, dx0)
        return def_len, def_ang

    len_rsh, ang_rsh0 = _kf_bone(1, 2, sh_half, 0.75 * sh_half, 1.25 * sh_half, math.pi)
    len_lsh, ang_lsh0 = _kf_bone(1, 5, sh_half, 0.75 * sh_half, 1.25 * sh_half, 0.0)
    len_ru, ang_ru0 = _kf_bone(2, 3, 1.28 * sh_half, 0.90 * sh_half, 1.65 * sh_half, math.radians(105.0))
    len_rf, ang_rf0 = _kf_bone(3, 4, 1.15 * sh_half, 0.82 * sh_half, 1.55 * sh_half, math.radians(60.0))
    len_lu, ang_lu0 = _kf_bone(5, 6, 1.28 * sh_half, 0.90 * sh_half, 1.65 * sh_half, math.radians(75.0))
    len_lf, ang_lf0 = _kf_bone(6, 7, 1.15 * sh_half, 0.82 * sh_half, 1.55 * sh_half, math.radians(120.0))
    len_rhip, ang_rhip0 = _kf_bone(1, 8, 2.25 * sh_half, 1.70 * sh_half, 2.90 * sh_half, math.radians(102.0))
    len_lhip, ang_lhip0 = _kf_bone(1, 11, 2.25 * sh_half, 1.70 * sh_half, 2.90 * sh_half, math.radians(78.0))

    speed = compute_octave_aware_tempo_ratio(song_bpm, seq_bpm)
    raw_needed = int(math.ceil(duration_sec * target_fps / 4.0)) * 4
    total_out_frames = min(80, max(48, raw_needed)) if duration_sec <= 4.95 else max(48, raw_needed)
    phase_offset = (shot_index * 19) % max(1, n_src)
    cycle_len = max(2, 2 * n_src - 2)

    def _sample_idx(f_out: int) -> int:
        t_sec = (f_out / float(target_fps)) * speed
        pos = int(round(phase_offset + t_sec * src_fps)) % cycle_len
        return pos if pos < n_src else (cycle_len - pos)

    si_0 = _sample_idx(0)
    g_dx0, g_dy0, tilt0 = float(groove_dx[si_0]), float(groove_dy[si_0]), float(tilt_delta[si_0])

    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ff,
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(target_fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        out_mp4,
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    assert proc.stdin is not None

    x_min_px, x_max_px = 0.12 * ar, 0.88 * ar
    y_min_px, y_max_px = 0.24, 0.88

    is_self_anchored = motion_style == "self_anchored_groove"
    for f_i in range(total_out_frames):
        si = _sample_idx(f_i)
        ramp = min(1.0, f_i / 8.0)
        g_scale_f = 0.58 if is_self_anchored else 1.0

        b_cur = np.zeros((20, 3), dtype=np.float32)
        nx_px = float(np.clip(base_nx_px + ramp * g_scale_f * (float(groove_dx[si]) - g_dx0), 0.22 * ar, 0.78 * ar))
        ny_px = float(np.clip(base_ny_px + ramp * g_scale_f * (float(groove_dy[si]) - g_dy0), 0.16, 0.62))
        d_tilt = ramp * g_scale_f * (float(tilt_delta[si]) - tilt0)

        b_cur[1] = [nx_px / ar, ny_px, 0.95]

        # Rigid shoulders with natural beat shrug/tilt
        rsh_x = nx_px + len_rsh * math.cos(ang_rsh0 + d_tilt)
        rsh_y = ny_px + len_rsh * math.sin(ang_rsh0 + d_tilt)
        lsh_x = nx_px + len_lsh * math.cos(ang_lsh0 + d_tilt)
        lsh_y = ny_px + len_lsh * math.sin(ang_lsh0 + d_tilt)
        b_cur[2] = [rsh_x / ar, rsh_y, 0.95]
        b_cur[5] = [lsh_x / ar, lsh_y, 0.95]

        if is_self_anchored:
            # Prop-locked / chest-up self-anchored pose: zero cross-person arm warp and zero mid-air finger blur!
            rh_cur = np.zeros((21, 3), dtype=np.float32)
            lh_cur = np.zeros((21, 3), dtype=np.float32)
            for j_sh, j_el, j_wr, sh_x_cur, sh_y_cur, def_ang_u, k_h0, h_dst in (
                (2, 3, 4, rsh_x, rsh_y, math.radians(98.0), k_rh, rh_cur),
                (5, 6, 7, lsh_x, lsh_y, math.radians(82.0), k_lh, lh_cur),
            ):
                has_inframe_wrist = (
                    k_b is not None
                    and float(k_b[j_wr, 2]) >= 0.22
                    and 0.04 <= float(k_b[j_wr, 0]) <= 0.96
                    and 0.08 <= float(k_b[j_wr, 1]) <= 0.96
                )
                if has_inframe_wrist and k_b is not None:
                    # Keep wrist & all 21 fingers planted on their exact Frame-0 prop coordinates; flex elbow smoothly!
                    wx0, wy0 = float(k_b[j_wr, 0]), float(k_b[j_wr, 1])
                    b_cur[j_wr] = [wx0, wy0, 0.95]
                    d_sh_x = (sh_x_cur / ar) - float(k_b[j_sh, 0])
                    d_sh_y = sh_y_cur - float(k_b[j_sh, 1])
                    if float(k_b[j_el, 2]) >= 0.20:
                        ex = float(np.clip(float(k_b[j_el, 0]) + 0.5 * d_sh_x, 0.04, 0.96))
                        ey = float(np.clip(float(k_b[j_el, 1]) + 0.5 * d_sh_y, 0.08, 0.96))
                    else:
                        ex = 0.5 * ((sh_x_cur / ar) + wx0)
                        ey = 0.5 * (sh_y_cur + wy0)
                    b_cur[j_el] = [ex, ey, 0.92]
                    if k_h0 is not None and float(k_h0[0, 2]) >= 0.20:
                        dist_root = float(np.hypot((float(k_h0[0, 0]) - wx0) * ar, float(k_h0[0, 1]) - wy0))
                        rad_each = np.hypot((k_h0[:, 0] - wx0) * ar, k_h0[:, 1] - wy0)
                        vis_m = (k_h0[:, 2] >= 0.22) & (rad_each <= 0.14 * ar)
                        if dist_root <= 0.08 * ar and int(np.sum(vis_m)) >= 12:
                            h_dst[:, 0] = np.clip(k_h0[:, 0], 0.02, 0.98)
                            h_dst[:, 1] = np.clip(k_h0[:, 1], 0.05, 0.99)
                            h_dst[:, 2] = np.where(vis_m, 0.88, 0.0)
                else:
                    # Chest-up framing with arms relaxed at sides: point upper arms downward past bottom edge and suppress wrists!
                    el_x = (sh_x_cur + 1.22 * sh_half * math.cos(def_ang_u)) / ar
                    el_y = min(0.99, sh_y_cur + 1.22 * sh_half * math.sin(def_ang_u))
                    b_cur[j_el] = [float(np.clip(el_x, 0.05, 0.95)), float(el_y), 0.90]

            frame_bgr = draw_wan_aapose_frame(
                height=height,
                width=width,
                body_20x3=b_cur,
                lhand_21x3=lh_cur,
                rhand_21x3=rh_cur,
                threshold=0.22,
                draw_head=False,
            )
            proc.stdin.write(frame_bgr.tobytes())
            continue

        # Forward-kinematic upper arms & forearms blended smoothly from Frame-0 into real performance gesture angles
        ru_ang = _blend_angle(ang_ru0, float(ang_ru_s[si]), ramp * 0.85)
        lu_ang = _blend_angle(ang_lu0, float(ang_lu_s[si]), ramp * 0.85)
        rel_x = float(np.clip(rsh_x + len_ru * math.cos(ru_ang), x_min_px, x_max_px))
        rel_y = float(np.clip(rsh_y + len_ru * math.sin(ru_ang), y_min_px, y_max_px))
        lel_x = float(np.clip(lsh_x + len_lu * math.cos(lu_ang), x_min_px, x_max_px))
        lel_y = float(np.clip(lsh_y + len_lu * math.sin(lu_ang), y_min_px, y_max_px))
        b_cur[3] = [rel_x / ar, rel_y, 0.92]
        b_cur[6] = [lel_x / ar, lel_y, 0.92]

        rf_ang = _blend_angle(ang_rf0, float(ang_rf_s[si]), ramp * 0.92)
        lf_ang = _blend_angle(ang_lf0, float(ang_lf_s[si]), ramp * 0.92)
        rw_x = rel_x + len_rf * math.cos(rf_ang)
        rw_y = rel_y + len_rf * math.sin(rf_ang)
        lw_x = lel_x + len_lf * math.cos(lf_ang)
        lw_y = lel_y + len_lf * math.sin(lf_ang)

        # Keep wrists comfortably inside frame while preserving exact forearm bone length!
        if not (x_min_px <= rw_x <= x_max_px and y_min_px <= rw_y <= y_max_px):
            inward_r = math.atan2((ny_px + 0.75 * sh_half) - rel_y, (nx_px - 0.35 * sh_half) - rel_x)
            rf_ang = _blend_angle(rf_ang, inward_r, 0.65)
            rw_x = float(np.clip(rel_x + len_rf * math.cos(rf_ang), x_min_px, x_max_px))
            rw_y = float(np.clip(rel_y + len_rf * math.sin(rf_ang), y_min_px, y_max_px))
        if not (x_min_px <= lw_x <= x_max_px and y_min_px <= lw_y <= y_max_px):
            inward_l = math.atan2((ny_px + 0.75 * sh_half) - lel_y, (nx_px + 0.35 * sh_half) - lel_x)
            lf_ang = _blend_angle(lf_ang, inward_l, 0.65)
            lw_x = float(np.clip(lel_x + len_lf * math.cos(lf_ang), x_min_px, x_max_px))
            lw_y = float(np.clip(lel_y + len_lf * math.sin(lf_ang), y_min_px, y_max_px))

        b_cur[4] = [rw_x / ar, rw_y, 0.92]
        b_cur[7] = [lw_x / ar, lw_y, 0.92]

        # Hips & optional full-body legs
        rhip_x = nx_px + len_rhip * math.cos(ang_rhip0 - 0.35 * d_tilt)
        rhip_y = ny_px + len_rhip * math.sin(ang_rhip0 - 0.35 * d_tilt)
        lhip_x = nx_px + len_lhip * math.cos(ang_lhip0 - 0.35 * d_tilt)
        lhip_y = ny_px + len_lhip * math.sin(ang_lhip0 - 0.35 * d_tilt)
        if rhip_y < 0.96:
            b_cur[8] = [float(np.clip(rhip_x / ar, 0.10, 0.90)), float(rhip_y), 0.85]
        if lhip_y < 0.96:
            b_cur[11] = [float(np.clip(lhip_x / ar, 0.10, 0.90)), float(lhip_y), 0.85]

        if full_body:
            for hj, kj, aj, fj in ((8, 9, 10, 19), (11, 12, 13, 18)):
                if b_cur[hj, 2] > 0.2 and b_src[si, hj, 2] > 0.2 and b_src[si, kj, 2] > 0.2:
                    ang_k = math.atan2(b_src[si, kj, 1] - b_src[si, hj, 1], (b_src[si, kj, 0] - b_src[si, hj, 0]) * ar)
                    kx = b_cur[hj, 0] * ar + 1.85 * sh_half * math.cos(ang_k)
                    ky = b_cur[hj, 1] + 1.85 * sh_half * math.sin(ang_k)
                    if ky < 0.96:
                        b_cur[kj] = [float(np.clip(kx / ar, 0.08, 0.92)), float(ky), 0.85]
                        if b_src[si, aj, 2] > 0.2:
                            ang_a = math.atan2(b_src[si, aj, 1] - b_src[si, kj, 1], (b_src[si, aj, 0] - b_src[si, kj, 0]) * ar)
                            ax = kx + 1.80 * sh_half * math.cos(ang_a)
                            ay = ky + 1.80 * sh_half * math.sin(ang_a)
                            if ay < 0.98:
                                b_cur[aj] = [float(np.clip(ax / ar, 0.08, 0.92)), float(ay), 0.85]
                                b_cur[fj] = [float(np.clip((ax + 0.25 * sh_half) / ar, 0.08, 0.92)), float(min(0.98, ay + 0.02)), 0.80]

            # Upper head joints when full_body=True (still zero mouth lock)
            b_cur[0] = [nx_px / ar, max(0.05, ny_px - 0.85 * sh_half), 0.90]
            b_cur[14] = [(nx_px - 0.16 * sh_half) / ar, max(0.04, ny_px - 1.00 * sh_half), 0.85]
            b_cur[15] = [(nx_px + 0.16 * sh_half) / ar, max(0.04, ny_px - 1.00 * sh_half), 0.85]
            b_cur[16] = [(nx_px - 0.34 * sh_half) / ar, max(0.04, ny_px - 0.95 * sh_half), 0.80]
            b_cur[17] = [(nx_px + 0.34 * sh_half) / ar, max(0.04, ny_px - 0.95 * sh_half), 0.80]

        # 21-keypoint hands anchored rigidly to each retargeted wrist with true human hand radius (`0.54 * sh_half`)
        hand_target_rad = 0.54 * sh_half

        def _retarget_hand(wx_px: float, wy_px: float, h_src_f: np.ndarray, k_h0: Optional[np.ndarray]) -> np.ndarray:
            out_h = np.zeros((21, 3), dtype=np.float32)
            has_src = float(np.mean(h_src_f[:, 2] > 0.22)) >= 0.45
            has_kf = k_h0 is not None and float(np.mean(k_h0[:, 2] > 0.22)) >= 0.45
            if not has_src and not has_kf:
                return out_h

            def _norm_rel(h_arr: np.ndarray) -> np.ndarray:
                rx = (h_arr[:, 0] - h_arr[0, 0]) * ar
                ry = h_arr[:, 1] - h_arr[0, 1]
                max_r = float(np.max(np.hypot(rx, ry)))
                s_h = hand_target_rad / max(0.025, max_r) if max_r > 0.005 else 1.0
                s_h = float(np.clip(s_h, 0.35, 2.2))
                return np.stack([rx * s_h, ry * s_h], axis=1)

            if has_src and has_kf and k_h0 is not None:
                rel = (1.0 - ramp) * _norm_rel(k_h0) + ramp * _norm_rel(h_src_f)
            elif has_src:
                rel = _norm_rel(h_src_f)
            else:
                assert k_h0 is not None
                rel = _norm_rel(k_h0)

            out_h[:, 0] = np.clip((wx_px + rel[:, 0]) / ar, 0.06, 0.94)
            out_h[:, 1] = np.clip(wy_px + rel[:, 1], 0.15, 0.92)
            out_h[:, 2] = 0.85
            return out_h

        rh_cur = _retarget_hand(rw_x, rw_y, rh_src[si], k_rh)
        lh_cur = _retarget_hand(lw_x, lw_y, lh_src[si], k_lh)

        frame_bgr = draw_wan_aapose_frame(
            height=height,
            width=width,
            body_20x3=b_cur,
            lhand_21x3=lh_cur,
            rhand_21x3=rh_cur,
            threshold=0.22,
            draw_head=full_body,
        )
        proc.stdin.write(frame_bgr.tobytes())

    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    if proc.stderr:
        proc.stderr.close()
    if proc.wait() != 0:
        raise RuntimeError(f"Failed encoding retargeted Wan pose MP4: {err.decode('utf-8', errors='ignore')[-300:]}")
    return out_mp4
