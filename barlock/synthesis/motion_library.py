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
) -> Optional[Dict[str, np.ndarray]]:
    """Extract normalized `[0..1]` image-space `(body_20x3, lhand_21x3, rhand_21x3)` from a BGR frame."""
    sess = _get_pose_sess(allow_download=allow_download)
    if sess is None or bgr is None or bgr.size == 0:
        return None

    h, w = bgr.shape[:2]
    # Build an aspect-locked `3:4` (`288:384`) padded window centered on the subject so arms/hands are never clipped
    win_h = int(round(h * (1.06 if full_body_crop else 1.14)))
    win_w = int(round(win_h * 0.75))
    if full_body_crop and win_w < int(w * 0.65):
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
    """Build a BPM-synced, keyframe-retargeted `Wan2.2` `AAPose` RGB skeleton `.mp4` on a `[0, 0, 0]` canvas."""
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

    b_src = np.asarray(seq["body"], dtype=np.float32)
    lh_src = np.asarray(seq["lhand"], dtype=np.float32)
    rh_src = np.asarray(seq["rhand"], dtype=np.float32)
    src_fps = float(seq.get("fps", 25.0))
    seq_bpm = float(seq.get("bpm", 110.0))

    # Reference median neck & shoulder width of the source motion clip
    valid_necks = b_src[:, 1, 2] > 0.20
    src_nx = float(np.median(b_src[valid_necks, 1, 0])) if np.any(valid_necks) else 0.50
    src_ny = float(np.median(b_src[valid_necks, 1, 1])) if np.any(valid_necks) else 0.38
    spans = np.hypot(b_src[:, 5, 0] - b_src[:, 2, 0], b_src[:, 5, 1] - b_src[:, 2, 1])
    valid_sp = spans[(b_src[:, 2, 2] > 0.20) & (b_src[:, 5, 2] > 0.20)]
    src_span = float(np.median(valid_sp)) if len(valid_sp) > 0 else 0.20
    scale = float(np.clip(tgt_span / max(0.06, src_span), 0.52, 1.85))

    speed = compute_octave_aware_tempo_ratio(song_bpm, seq_bpm)
    raw_needed = int(math.ceil(duration_sec * target_fps / 4.0)) * 4
    total_out_frames = min(80, max(48, raw_needed)) if duration_sec <= 4.95 else max(48, raw_needed)
    n_src = len(b_src)
    phase_offset = (shot_index * 19) % max(1, n_src)

    # Ping-pong seamless loop index helper so long bars never jump discontinuously at clip end
    cycle_len = max(2, 2 * n_src - 2)

    def _sample_idx(f_out: int) -> int:
        t_sec = (f_out / float(target_fps)) * speed
        pos = int(round(phase_offset + t_sec * src_fps)) % cycle_len
        return pos if pos < n_src else (cycle_len - pos)

    si_0 = _sample_idx(0)
    b_ref0 = b_src[si_0].copy()
    lh_ref0 = lh_src[si_0].copy()
    rh_ref0 = rh_src[si_0].copy()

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

    for f_i in range(total_out_frames):
        si = _sample_idx(f_i)
        b_cur = b_src[si].copy()
        lh_cur = lh_src[si].copy()
        rh_cur = rh_src[si].copy()

        if kf_pose is not None:
            k_b = kf_pose["body"]
            k_lh = kf_pose["lhand"]
            k_rh = kf_pose["rhand"]
            for j in range(len(b_cur)):
                if k_b[j, 2] > 0.22 and 0.03 <= k_b[j, 0] <= 0.97 and 0.03 <= k_b[j, 1] <= 0.95:
                    dx = (b_src[si, j, 0] - b_ref0[j, 0]) * scale
                    dy = (b_src[si, j, 1] - b_ref0[j, 1]) * scale
                    b_cur[j, 0] = float(np.clip(k_b[j, 0] + dx, 0.05, 0.95))
                    b_cur[j, 1] = float(np.clip(k_b[j, 1] + dy, 0.05, 0.92))
                    b_cur[j, 2] = max(float(k_b[j, 2]), float(b_src[si, j, 2]), 0.65)
                else:
                    b_cur[j, 0] = float(np.clip(tgt_nx + (b_src[si, j, 0] - src_nx) * scale, 0.05, 0.95))
                    b_cur[j, 1] = float(np.clip(tgt_ny + (b_src[si, j, 1] - src_ny) * scale, 0.05, 0.90))

            # Anchor 21-finger hands directly to the retargeted wrist + finger delta so fingers articulate cleanly in-frame
            for w_idx, h_cur, h_src_f, h_ref_f, k_h in (
                (4, rh_cur, rh_src[si], rh_ref0, k_rh),
                (7, lh_cur, lh_src[si], lh_ref0, k_lh),
            ):
                wx, wy = float(b_cur[w_idx, 0]), float(b_cur[w_idx, 1])
                if float(np.mean(k_h[:, 2] > 0.22)) >= 0.50:
                    w_dx = wx - float(k_b[w_idx, 0])
                    w_dy = wy - float(k_b[w_idx, 1])
                    f_dx = (h_src_f[:, 0] - h_ref_f[:, 0]) * scale * 0.65
                    f_dy = (h_src_f[:, 1] - h_ref_f[:, 1]) * scale * 0.65
                    h_cur[:, 0] = np.clip(k_h[:, 0] + w_dx + f_dx, 0.04, 0.96)
                    h_cur[:, 1] = np.clip(k_h[:, 1] + w_dy + f_dy, 0.04, 0.93)
                    h_cur[:, 2] = np.maximum(k_h[:, 2], 0.60)
                else:
                    rel_x = (h_src_f[:, 0] - b_src[si, w_idx, 0]) * scale
                    rel_y = (h_src_f[:, 1] - b_src[si, w_idx, 1]) * scale
                    h_cur[:, 0] = np.clip(wx + rel_x, 0.04, 0.96)
                    h_cur[:, 1] = np.clip(wy + rel_y, 0.04, 0.93)
        else:
            # Fallback when keyframe has no detected skeleton (e.g. synthetic test frame): keep all limbs inside [0.05..0.90]
            for arr in (b_cur, lh_cur, rh_cur):
                arr[:, 0] = np.clip(tgt_nx + (arr[:, 0] - src_nx) * scale, 0.05, 0.95)
                arr[:, 1] = np.clip(tgt_ny + (arr[:, 1] - src_ny) * scale, 0.05, 0.90)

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
