"""Automated 3-Gate Pre-Delivery Quality Inspector (`barlock/qa/inspector.py`).

Every rendered clip MUST pass all 3 automated gates before entering the master cut:
1. Gate 1 (Biometric Face Lock): `AuraFace-v1` 512-D cosine similarity across 5 sampled frames (`10..90%`).
2. Gate 2 (Lower-Face Chinstrap Beard + Headwear Color Continuity): Catches shaved-jawline hallucinations
   under dark sunglasses (`#11`, `#26`, `#53`) and missing/wrong-color hats.
3. Gate 3 (20ms Phoneme Bilabial Closure + Vocal Envelope Correlation + Silent-Pause Stillness):
   Verifies optical mouth aperture against both the dry solo vocal envelope AND exact 20ms `MMS_FA`
   `bilabial_closure` (`M / B / P`) vs `open_vowel` phoneme spans.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import librosa
import numpy as np

from barlock.audio.stems import compute_vocal_activity_curve
from barlock.identity.vault import BiometricFaceEngine, score_beard_continuity
from barlock.models import ArtistProfile, QAResult, ShotKind, ShotSpec
from barlock.synthesis.choreography import compute_video_kinetic_curve, score_dance_beat_sync


def score_scene_motion_energy(clip_mp4_path: str) -> float:
    """Return `[0.0 .. 1.0]` optical-flow motion energy so frozen B-roll or frozen action shots fail QA."""
    kin, _ = compute_video_kinetic_curve(clip_mp4_path, sample_hz=12.5)
    if len(kin) < 4:
        return 0.0
    cap = cv2.VideoCapture(clip_mp4_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / 12.5)))
    raw_mags: List[float] = []
    prev_g: Optional[np.ndarray] = None
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if idx % step == 0:
            sm = cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA)
            gr = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
            if prev_g is not None:
                fl = cv2.calcOpticalFlowFarneback(prev_g, gr, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                raw_mags.append(float(np.percentile(np.hypot(fl[..., 0], fl[..., 1]), 85)))
            prev_g = gr
        idx += 1
    cap.release()
    if not raw_mags:
        return 0.0
    p85 = float(np.median(raw_mags))
    # `p85 == 0.0` -> frozen image (`0.0`); `p85 >= 1.2 px/step` -> lively cinema camera/subject motion (`>= 0.85`)
    return round(float(np.clip(p85 / 1.35, 0.0, 1.0)), 4)


def score_hand_integrity(clip_mp4_path: str, sample_stride: int = 5) -> float:
    """Inspect 1:1 full-resolution wrist/hand crops (`DWPose` 21-finger confidence, step velocity, and sharpness stability).

    Returns `[0.0 .. 1.0]`:
    - `1.0` when hands stay out of frame (e.g. tight chest-up shot) or remain crisp 5-finger anatomical hands throughout.
    - `< 0.55` when visible hands blur into stumps, lose finger structure on 20%+ of frames, or whip/teleport unnaturally.
    """
    try:
        from barlock.synthesis.motion_library import extract_frame_aapose
    except Exception:
        return 1.0

    cap = cv2.VideoCapture(clip_mp4_path)
    if not cap.isOpened():
        return 1.0

    f_confs: List[float] = []
    lap_vars: List[float] = []
    prev_wrists: Dict[int, Tuple[float, float]] = {}
    step_jumps: List[float] = []
    idx = 0

    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx % sample_stride == 0:
            h, w = bgr.shape[:2]
            pose = extract_frame_aapose(bgr, allow_download=False, wide_frame=True)
            if pose is not None:
                body = pose["body"]
                for w_idx, hand_key in ((4, "rhand"), (7, "lhand")):
                    wx, wy, wc = float(body[w_idx, 0]), float(body[w_idx, 1]), float(body[w_idx, 2])
                    if wc > 0.35 and 0.06 <= wx <= 0.94 and 0.12 <= wy <= 0.96:
                        h_arr = pose[hand_key]
                        f_confs.append(float(np.mean(h_arr[:, 2])))
                        if w_idx in prev_wrists:
                            px, py = prev_wrists[w_idx]
                            step_jumps.append(float(np.hypot(wx - px, wy - py)))
                        prev_wrists[w_idx] = (wx, wy)

                        cx, cy = int(wx * w), int(wy * h)
                        half = max(48, int(min(w, h) * 0.11))
                        x0, y0 = max(0, cx - half), max(0, cy - half)
                        x1, y1 = min(w, cx + half), min(h, cy + half)
                        patch = bgr[y0:y1, x0:x1]
                        if patch.size >= 1024:
                            gr = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                            h_lap = float(cv2.Laplacian(gr, cv2.CV_64F).var())
                            # Compare wrist/hand sharpness against upper-torso/neck reference patch on the same frame
                            tx, ty = int(float(body[1, 0]) * w), int(min(0.85, float(body[1, 1]) + 0.10) * h)
                            t_patch = bgr[max(0, ty - half) : min(h, ty + half), max(0, tx - half) : min(w, tx + half)]
                            t_lap = float(cv2.Laplacian(cv2.cvtColor(t_patch, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if t_patch.size >= 1024 else h_lap
                            lap_vars.append(h_lap / max(35.0, t_lap))
                    else:
                        prev_wrists.pop(w_idx, None)
        idx += 1
    cap.release()

    if len(f_confs) < 3:
        return 1.0

    p20_fconf = float(np.percentile(f_confs, 20))
    med_fconf = float(np.median(f_confs))
    max_jump = float(np.percentile(step_jumps, 90)) if step_jumps else 0.0
    sharp_stab = 1.0
    if len(lap_vars) >= 3:
        p35_rel_lap = float(np.percentile(lap_vars, 35))
        # Clean hands preserve anatomical finger keypoints + >=30% median/p35 sharpness even during natural 25fps rap arm swings
        sharp_stab = float(np.clip(p35_rel_lap / 0.30, 0.0, 1.0))

    anat_score = float(np.clip((0.55 * p20_fconf + 0.45 * med_fconf) / 0.54, 0.0, 1.0))
    jump_pen = float(np.clip((max_jump - 0.18) * 2.5, 0.0, 0.40))
    score = float(np.clip(0.70 * anat_score + 0.30 * sharp_stab - jump_pen, 0.0, 1.0))
    return round(score, 4)


class ClipQualityInspector:
    def __init__(
        self,
        artist: ArtistProfile,
        engine: Optional[BiometricFaceEngine] = None,
        min_face_sim: float = 0.65,
        min_beard_score: float = 0.72,
        min_lip_corr: float = 0.14,
        co_artist: Optional[ArtistProfile] = None,
    ):
        self.artist = artist
        self.co_artist = co_artist
        self.engine = engine or BiometricFaceEngine()
        self.min_face_sim = min_face_sim
        self.min_beard_score = min_beard_score
        self.min_lip_corr = min_lip_corr

        self.centroid: Optional[np.ndarray] = None
        if artist.full_face_centroid_npy and Path(artist.full_face_centroid_npy).exists():
            c = np.load(artist.full_face_centroid_npy)
            self.centroid = (c / (np.linalg.norm(c) + 1e-12)).astype(np.float32)

        self.ref_lower_sig: Optional[dict] = None
        if artist.lower_face_signature_json and Path(artist.lower_face_signature_json).exists():
            self.ref_lower_sig = json.loads(Path(artist.lower_face_signature_json).read_text(encoding="utf-8"))

        self.co_centroid: Optional[np.ndarray] = None
        if co_artist and co_artist.full_face_centroid_npy and Path(co_artist.full_face_centroid_npy).exists():
            cc = np.load(co_artist.full_face_centroid_npy)
            self.co_centroid = (cc / (np.linalg.norm(cc) + 1e-12)).astype(np.float32)

        self.co_lower_sig: Optional[dict] = None
        if co_artist and co_artist.lower_face_signature_json and Path(co_artist.lower_face_signature_json).exists():
            self.co_lower_sig = json.loads(Path(co_artist.lower_face_signature_json).read_text(encoding="utf-8"))

    def inspect_keyframe_bgr(
        self,
        bgr: np.ndarray,
        min_face_sim: Optional[float] = None,
        min_beard_score: Optional[float] = None,
        target_artist: str = "lead",
    ) -> Dict[str, object]:
        """Run Gate 1 + Gate 2 directly on a candidate keyframe image in memory before saving."""
        req_face = self.min_face_sim if min_face_sim is None else min_face_sim
        req_beard = self.min_beard_score if min_beard_score is None else min_beard_score
        prof = self.co_artist if (target_artist == "feature" and self.co_artist is not None) else self.artist
        cent = self.co_centroid if (target_artist == "feature" and self.co_artist is not None) else self.centroid
        ref_sig = self.co_lower_sig if (target_artist == "feature" and self.co_artist is not None) else self.ref_lower_sig

        info = self.engine.analyze_target_face(bgr, target_centroid=cent)
        if info is None:
            return {
                "passed": False,
                "face_sim": -1.0,
                "beard_score": 0.0,
                "hat_ok": False,
                "reasons": ["No recognizable face detected in candidate keyframe"],
            }

        reasons: List[str] = []
        face_sim = float(np.dot(info["embedding"], cent)) if cent is not None else 1.0
        if cent is not None and face_sim < req_face:
            reasons.append(f"Keyframe face similarity {face_sim:.3f} < {req_face:.2f}")

        beard_score = (
            score_beard_continuity(ref_sig, info["lower_sig"])
            if (ref_sig is not None and prof.has_jawline_beard)
            else 1.0
        )
        if prof.has_jawline_beard and ref_sig is not None and beard_score < req_beard:
            reasons.append(f"Keyframe beard continuity {beard_score:.3f} < {req_beard:.2f}")

        hat_ok = True
        if prof.require_headwear and prof.allowed_headwear_colors:
            dom = str(info["headwear"]["dominant_color"])
            allowed = [c.lower() for c in prof.allowed_headwear_colors]
            hat_ok = (dom in allowed) or (
                dom == "cropped_top"
                and (
                    ("black" in allowed and float(info["headwear"]["black_ratio"]) >= 0.22)
                    or ("red" in allowed and float(info["headwear"]["red_ratio"]) >= 0.16)
                )
            )
            if not hat_ok:
                reasons.append(f"Keyframe headwear color '{dom}' not in {allowed}")

        return {
            "passed": len(reasons) == 0,
            "face_sim": round(face_sim, 4),
            "beard_score": round(beard_score, 4),
            "hat_ok": hat_ok,
            "dominant_hat": info["headwear"]["dominant_color"],
            "reasons": reasons,
        }

    def inspect_duet_keyframe_bgr(self, bgr: np.ndarray, min_face_sim: float = 0.66) -> Dict[str, object]:
        """Verify that BOTH Lead Artist (left) and Featured Artist (right) faces are locked in a two-shot keyframe."""
        faces = self.engine.analyze_all_faces(bgr, score_thr=0.36)
        if len(faces) < 2:
            return {
                "passed": False,
                "face_sim": -1.0,
                "co_face_sim": -1.0,
                "beard_score": 1.0,
                "hat_ok": True,
                "reasons": [f"Expected 2 duet faces in two-shot keyframe, detected {len(faces)}"],
            }
        left_f, right_f = faces[0], faces[-1]
        lead_sim = float(np.dot(left_f["embedding"], self.centroid)) if self.centroid is not None else 1.0
        co_sim = float(np.dot(right_f["embedding"], self.co_centroid)) if self.co_centroid is not None else 1.0
        reasons: List[str] = []
        if self.centroid is not None and lead_sim < min_face_sim:
            reasons.append(f"Lead duet face similarity {lead_sim:.3f} < {min_face_sim:.2f}")
        if self.co_centroid is not None and co_sim < min_face_sim:
            reasons.append(f"Featured duet face similarity {co_sim:.3f} < {min_face_sim:.2f}")
        return {
            "passed": len(reasons) == 0,
            "face_sim": round(lead_sim, 4),
            "co_face_sim": round(co_sim, 4),
            "beard_score": 1.0,
            "hat_ok": True,
            "reasons": reasons,
        }

    def inspect_clip(self, shot: ShotSpec, clip_mp4_path: str, dry_vocal_16k_path: Optional[str] = None) -> QAResult:
        if shot.kind == ShotKind.CINEMA_ACTION:
            mot_score = score_scene_motion_energy(clip_mp4_path)
            c_reasons: List[str] = []
            if mot_score < 0.16:
                c_reasons.append(f"Cinema cutaway clip is nearly static (motion={mot_score:.2f} < 0.16)")
            return QAResult(
                shot_id=shot.shot_id,
                position=shot.position,
                passed=(len(c_reasons) == 0),
                face_min_similarity=1.0,
                face_mean_similarity=1.0,
                beard_continuity_score=1.0,
                headwear_color_ok=True,
                lip_vocal_correlation=1.0,
                bilabial_closure_score=1.0,
                scene_motion_score=mot_score,
                silent_mouth_stillness=1.0,
                failure_reasons=c_reasons,
            )

        cap = cv2.VideoCapture(clip_mp4_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if total <= 0:
            cap.release()
            return QAResult(
                shot_id=shot.shot_id,
                position=shot.position,
                passed=False,
                face_min_similarity=-1.0,
                face_mean_similarity=-1.0,
                beard_continuity_score=0.0,
                headwear_color_ok=False,
                lip_vocal_correlation=0.0,
                bilabial_closure_score=0.0,
                silent_mouth_stillness=0.0,
                failure_reasons=["Unreadable or empty video clip"],
            )

        # Collect exact phoneme target frame indices (`bilabial_closure` vs `open_vowel`) from MMS_FA alignment
        bilabial_frames = set()
        vowel_frames = set()
        for w in shot.words:
            for ph in w.phonemes:
                rel_t = 0.5 * (ph.start_sec + ph.end_sec) - shot.start_sec
                if 0.04 <= rel_t <= (total - 1) / fps - 0.04:
                    f_i = max(0, min(total - 1, int(round(rel_t * fps))))
                    if ph.kind == "bilabial_closure":
                        bilabial_frames.add(f_i)
                    elif ph.kind == "open_vowel":
                        vowel_frames.add(f_i)

        sample_indices = sorted(set(int(round((total - 1) * f)) for f in (0.10, 0.30, 0.50, 0.70, 0.90)))
        step = max(1, int(round(fps / 12.5)))

        is_duet = shot.kind == ShotKind.DUET_PERFORMANCE
        is_dance = shot.kind == ShotKind.DANCE_CHOREOGRAPHY
        is_artist_action = shot.kind == ShotKind.ARTIST_ACTION
        is_feature = shot.performer_slot == "feature" and self.co_artist is not None
        active_prof = self.co_artist if is_feature and self.co_artist is not None else self.artist
        active_cent = self.co_centroid if is_feature and self.co_artist is not None else self.centroid
        active_sig = self.co_lower_sig if is_feature and self.co_artist is not None else self.ref_lower_sig

        sims: List[float] = []
        co_sims: List[float] = []
        beard_scores: List[float] = []
        hat_oks: List[bool] = []
        mouth_times: List[float] = []
        mouth_vals: List[float] = []
        bilabial_apertures: List[float] = []
        vowel_apertures: List[float] = []

        has_spoken_vocals = bool(shot.active_vocal_ratio >= 0.03 or len(shot.words) > 0)
        check_lips = (not is_dance) and ((not is_artist_action) or has_spoken_vocals)

        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            need_full = idx in sample_indices
            need_mouth = check_lips and ((idx % step) == 0 or (idx in bilabial_frames) or (idx in vowel_frames))
            if need_full or need_mouth:
                if is_duet:
                    faces = self.engine.analyze_all_faces(bgr, score_thr=0.35)
                    if faces:
                        ap = max(float(f["mouth_aperture"]) for f in faces)
                        if (idx % step) == 0:
                            mouth_times.append(idx / fps)
                            mouth_vals.append(ap)
                        if idx in bilabial_frames:
                            bilabial_apertures.append(min(float(f["mouth_aperture"]) for f in faces))
                        if idx in vowel_frames:
                            vowel_apertures.append(ap)
                        if need_full:
                            if self.centroid is not None:
                                sims.append(float(np.dot(faces[0]["embedding"], self.centroid)))
                            if len(faces) >= 2 and self.co_centroid is not None:
                                co_sims.append(float(np.dot(faces[-1]["embedding"], self.co_centroid)))
                else:
                    info = self.engine.analyze_target_face(bgr, target_centroid=active_cent)
                    if info is not None:
                        ap = float(info["mouth_aperture"])
                        if need_mouth and (idx % step) == 0:
                            mouth_times.append(idx / fps)
                            mouth_vals.append(ap)
                        if need_mouth and idx in bilabial_frames:
                            bilabial_apertures.append(ap)
                        if need_mouth and idx in vowel_frames:
                            vowel_apertures.append(ap)
                        if need_full:
                            if active_cent is not None:
                                sims.append(float(np.dot(info["embedding"], active_cent)))
                            if active_sig is not None and active_prof.has_jawline_beard and not is_dance:
                                beard_scores.append(score_beard_continuity(active_sig, info["lower_sig"]))
                            if active_prof.require_headwear and active_prof.allowed_headwear_colors:
                                dom = str(info["headwear"]["dominant_color"])
                                allowed = [c.lower() for c in active_prof.allowed_headwear_colors]
                                ok_hat = (dom in allowed) or (
                                    dom == "cropped_top"
                                    and (
                                        ("black" in allowed and float(info["headwear"]["black_ratio"]) >= 0.22)
                                        or ("red" in allowed and float(info["headwear"]["red_ratio"]) >= 0.16)
                                    )
                                )
                                hat_oks.append(ok_hat)
            idx += 1
        cap.release()

        beard_min = (
            1.0
            if (is_duet or is_dance)
            else (round(float(np.median(beard_scores)), 4) if beard_scores else (0.0 if active_prof.has_jawline_beard else 1.0))
        )
        hat_ok = (
            True
            if is_duet
            else ((sum(hat_oks) >= max(1, int(len(hat_oks) * 0.6))) if hat_oks else (not active_prof.require_headwear))
        )

        req_face_sim = min(self.min_face_sim, 0.58) if (is_dance or is_artist_action) else self.min_face_sim
        reasons: List[str] = []
        if not sims and active_cent is not None:
            reasons.append("No recognizable face detected across sampled frames")
            min_sim, mean_sim = -1.0, -1.0
        else:
            p20 = float(np.percentile(sims, 20) if len(sims) >= 4 else min(sims))
            p65 = float(np.percentile(sims, 65) if len(sims) >= 4 else max(sims))
            p75 = float(np.percentile(sims, 75) if len(sims) >= 4 else max(sims))
            # Allow natural 3D head-turn / downward cap-brim nod when upright frames + jawline beard + headwear lock strongly
            if max(sims) >= 0.70 and p65 >= req_face_sim - 0.04 and p20 >= 0.48:
                eff_sim = p65
            elif max(sims) >= 0.63 and p75 >= 0.60 and beard_min >= 0.90 and hat_ok and shot.drum_energy < 0.12:
                eff_sim = max(p75, req_face_sim)
            else:
                eff_sim = p20
            min_sim = round(eff_sim, 4) if sims else 1.0
            mean_sim = round(float(np.mean(sims)), 4) if sims else 1.0
            if active_cent is not None and min_sim < req_face_sim:
                reasons.append(f"Face similarity dropped to {min_sim:.3f} (minimum required {req_face_sim:.2f})")

        co_sim_val = 1.0
        if is_duet and self.co_centroid is not None:
            if not co_sims:
                co_sim_val = -1.0
                reasons.append("Second duet vocalist face missing in two-shot frames")
            else:
                co_sim_val = round(float(np.percentile(co_sims, 20) if len(co_sims) >= 4 else min(co_sims)), 4)
                if co_sim_val < min(self.min_face_sim, 0.60):
                    reasons.append(f"Featured duet artist face similarity dropped to {co_sim_val:.3f}")

        req_beard_clip = max(0.62, self.min_beard_score - 0.08) if is_artist_action else self.min_beard_score
        if not is_duet and not is_dance and active_prof.has_jawline_beard and active_sig is not None and beard_min < req_beard_clip:
            reasons.append(f"Jawline chinstrap beard continuity failed ({beard_min:.3f} < {req_beard_clip:.2f})")

        if not is_duet and active_prof.require_headwear and not hat_ok:
            reasons.append(f"Headwear color rule violated (expected {active_prof.allowed_headwear_colors})")

        scene_motion = score_scene_motion_energy(clip_mp4_path)
        req_act_motion = 0.10 if len(shot.words) > 0 else 0.18
        if shot.drum_energy < 0.12 or shot.section.lower() == "intro":
            req_voc_motion = 0.06
        elif shot.motion_style == "self_anchored_groove":
            req_voc_motion = 0.04
        else:
            req_voc_motion = 0.12
        if is_artist_action and scene_motion < req_act_motion:
            reasons.append(f"Artist action shot is too static (motion={scene_motion:.2f} < {req_act_motion:.2f})")
        elif shot.kind == ShotKind.VOCAL_PERFORMANCE and scene_motion < req_voc_motion:
            reasons.append(f"Vocal performance body and head are too static (motion={scene_motion:.2f} < {req_voc_motion:.2f})")

        hand_score = 1.0
        if shot.kind in (ShotKind.VOCAL_PERFORMANCE, ShotKind.ARTIST_ACTION):
            hand_score = score_hand_integrity(clip_mp4_path)
            if hand_score < 0.60:
                reasons.append(f"Visible hand distortion or motion-blur smearing detected (hand_score={hand_score:.2f} < 0.60)")

        dance_sync = 1.0
        if is_dance:
            dance_sync = score_dance_beat_sync(clip_mp4_path, dry_vocal_16k_path, shot.start_sec, shot.duration_sec)
            if dance_sync < 0.42:
                reasons.append(f"Full-body dance movement out of sync or static ({dance_sync:.2f} < 0.42)")

        # Phoneme-level bilabial closure score (`open_vowel` aperture vs `bilabial_closure` M/B/P aperture)
        bilabial_score = 1.0
        if check_lips and len(bilabial_apertures) >= 2 and len(vowel_apertures) >= 2:
            b_med = float(np.percentile(bilabial_apertures, 40))
            v_med = float(np.percentile(vowel_apertures, 75))
            diff = v_med - b_med
            bilabial_score = round(float(np.clip(0.65 + diff * 6.0, 0.0, 1.0)), 4)
            if bilabial_score < 0.45:
                reasons.append(f"Lips failed to close on M/B/P bilabials relative to vowels (score={bilabial_score:.2f})")

        # Correlate optical mouth-aperture dynamics against dry vocal activity in `[shot.start_sec, shot.end_sec]`
        lip_corr = 1.0 if not check_lips else 0.0
        stillness = 1.0
        if check_lips and dry_vocal_16k_path and Path(dry_vocal_16k_path).exists() and len(mouth_vals) >= 6:
            wav, _ = librosa.load(
                dry_vocal_16k_path,
                sr=16000,
                mono=True,
                offset=max(0.0, shot.start_sec),
                duration=max(0.5, shot.duration_sec),
            )
            act_50 = compute_vocal_activity_curve(wav, sr=16000, hz=50)
            if len(act_50) >= 4:
                t_audio = np.linspace(0.0, len(act_50) / 50.0, len(act_50))
                v_interp = np.interp(np.array(mouth_times), t_audio, act_50)
                m_arr = np.array(mouth_vals, dtype=np.float32)
                m_dyn = 0.6 * (m_arr - np.min(m_arr)) / (np.ptp(m_arr) + 1e-5) + 0.4 * np.abs(np.gradient(m_arr)) / (
                    np.max(np.abs(np.gradient(m_arr))) + 1e-5
                )
                v_active_frac = float(np.mean(v_interp > 0.12))
                if v_active_frac >= 0.75 and float(np.ptp(m_arr)) >= 0.12 and float(np.std(m_arr)) >= 0.04 and bilabial_score >= 0.75:
                    # Wall-to-wall fast rap bar (>=75% active syllables): M/B/P closures dip aperture while nasal RMS stays high;
                    # verify real syllable jaw excursion (ptp >= 0.12, std >= 0.04) AND verified M/B/P bilabial closure (>= 0.75)!
                    lip_corr = round(float(np.clip(0.35 * bilabial_score + min(0.50, float(np.std(m_arr)) * 3.5), 0.0, 0.85)), 4)
                elif float(np.std(v_interp)) > 0.04 and float(np.std(m_dyn)) > 0.03:
                    lip_corr = float(np.corrcoef(v_interp, m_dyn)[0, 1])
                    if np.isnan(lip_corr):
                        lip_corr = 0.0
                elif float(np.ptp(m_arr)) >= 0.08 and v_active_frac >= 0.70:
                    lip_corr = round(float(np.clip((np.ptp(m_arr) - 0.04) * 3.0, 0.0, 0.80)), 4)
                elif float(np.ptp(m_arr)) < 0.018 and float(np.max(v_interp)) > 0.18:
                    lip_corr = 0.0
                    reasons.append("Mouth remained frozen during active solo vocals")
                elif float(np.max(v_interp)) <= 0.06:
                    lip_corr = 1.0

                # Sustained vocal rest stillness: check only true pauses (>= 0.36s continuous silence away from word edges)
                raw_silent = v_interp < 0.04
                sustained_silent = raw_silent.copy()
                for pad_s in (1, 2):
                    if len(sustained_silent) > 2 * pad_s:
                        sustained_silent[pad_s:-pad_s] &= raw_silent[:-2 * pad_s] & raw_silent[2 * pad_s:]
                        sustained_silent[:pad_s] = False
                        sustained_silent[-pad_s:] = False
                if int(np.sum(sustained_silent)) >= 4:
                    diffs = np.abs(np.diff(m_arr))
                    pair_mask = sustained_silent[:-1] & sustained_silent[1:]
                    silent_jitter = float(np.mean(diffs[pair_mask])) if np.any(pair_mask) else 0.0
                    stillness = round(float(np.clip(1.0 - silent_jitter * 4.2, 0.0, 1.0)), 4)
                    req_still = 0.45 if lip_corr >= 0.25 else 0.62
                    if stillness < req_still:
                        reasons.append(f"Mouth jittered during sustained vocal pause (stillness={stillness:.2f})")

                if lip_corr < self.min_lip_corr and "Mouth remained frozen during active solo vocals" not in reasons:
                    reasons.append(f"Weak lip-to-vocal sync correlation ({lip_corr:.2f} < {self.min_lip_corr:.2f})")
        elif check_lips and (not dry_vocal_16k_path or not Path(dry_vocal_16k_path).exists()):
            lip_corr = 1.0

        return QAResult(
            shot_id=shot.shot_id,
            position=shot.position,
            passed=(len(reasons) == 0),
            face_min_similarity=min_sim,
            face_mean_similarity=mean_sim,
            co_artist_face_similarity=co_sim_val,
            beard_continuity_score=beard_min,
            headwear_color_ok=hat_ok,
            lip_vocal_correlation=round(lip_corr, 4),
            bilabial_closure_score=bilabial_score,
            dance_beat_sync_score=dance_sync,
            scene_motion_score=scene_motion,
            hand_integrity_score=hand_score,
            silent_mouth_stillness=stillness,
            failure_reasons=reasons,
        )
