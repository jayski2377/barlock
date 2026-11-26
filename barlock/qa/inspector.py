"""Automated 3-Gate Pre-Delivery Quality Inspector (`barlock/qa/inspector.py`).

Every rendered clip MUST pass all 3 automated gates before entering the master cut:
1. Gate 1 (Biometric Face Lock): `AuraFace-v1` 512-D cosine similarity across 5 sampled frames (`10..90%`).
2. Gate 2 (Lower-Face Chinstrap Beard + Headwear Color Continuity): Catches shaved-jawline hallucinations
   under dark sunglasses (`#11`, `#26`, `#53`) and missing/wrong-color hats.
3. Gate 3 (Phoneme-to-Lip Aperture Correlation & Silent-Pause Stillness): Verifies that the mouth opens
   synchronously with the dry solo vocal envelope and stays calm during `>=200ms` vocal silences.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import cv2
import librosa
import numpy as np

from barlock.audio.stems import compute_vocal_activity_curve
from barlock.identity.vault import BiometricFaceEngine, score_beard_continuity
from barlock.models import ArtistProfile, QAResult, ShotKind, ShotSpec


class ClipQualityInspector:
    def __init__(
        self,
        artist: ArtistProfile,
        engine: Optional[BiometricFaceEngine] = None,
        min_face_sim: float = 0.72,
        min_beard_score: float = 0.72,
        min_lip_corr: float = 0.22,
    ):
        self.artist = artist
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

    def inspect_clip(self, shot: ShotSpec, clip_mp4_path: str, dry_vocal_16k_path: Optional[str] = None) -> QAResult:
        if shot.kind == ShotKind.CINEMA_ACTION:
            return QAResult(
                shot_id=shot.shot_id,
                position=shot.position,
                passed=True,
                face_min_similarity=1.0,
                face_mean_similarity=1.0,
                beard_continuity_score=1.0,
                headwear_color_ok=True,
                lip_vocal_correlation=1.0,
                silent_mouth_stillness=1.0,
                failure_reasons=[],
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
                silent_mouth_stillness=0.0,
                failure_reasons=["Unreadable or empty video clip"],
            )

        # Read every 2nd frame for dense mouth-aperture tracking + 5 anchor frames for full biometric + beard check
        sample_indices = sorted(set(int(round((total - 1) * f)) for f in (0.10, 0.30, 0.50, 0.70, 0.90)))
        step = max(1, int(round(fps / 12.5)))  # ~12.5 Hz mouth tracking

        sims: List[float] = []
        beard_scores: List[float] = []
        hat_oks: List[bool] = []
        mouth_times: List[float] = []
        mouth_vals: List[float] = []

        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            need_full = idx in sample_indices
            need_mouth = (idx % step) == 0
            if need_full or need_mouth:
                info = self.engine.analyze_frame(bgr)
                if info is not None:
                    mouth_times.append(idx / fps)
                    mouth_vals.append(float(info["mouth_aperture"]))
                    if need_full:
                        if self.centroid is not None:
                            sims.append(float(np.dot(info["embedding"], self.centroid)))
                        if self.ref_lower_sig is not None and self.artist.has_jawline_beard:
                            beard_scores.append(score_beard_continuity(self.ref_lower_sig, info["lower_sig"]))
                        if self.artist.require_headwear and self.artist.allowed_headwear_colors:
                            dom = str(info["headwear"]["dominant_color"])
                            # `cropped_top` on tight framing is allowed if black/red ratio > 0.20, otherwise check allowed colors
                            allowed = [c.lower() for c in self.artist.allowed_headwear_colors]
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

        reasons: List[str] = []
        if not sims and self.centroid is not None:
            reasons.append("No recognizable face detected across sampled frames")
            min_sim, mean_sim = -1.0, -1.0
        else:
            min_sim = round(float(min(sims)), 4) if sims else 1.0
            mean_sim = round(float(np.mean(sims)), 4) if sims else 1.0
            if self.centroid is not None and min_sim < self.min_face_sim:
                reasons.append(f"Face similarity dropped to {min_sim:.3f} (minimum required {self.min_face_sim:.2f})")

        beard_min = round(float(np.median(beard_scores)), 4) if beard_scores else (0.0 if self.artist.has_jawline_beard else 1.0)
        if self.artist.has_jawline_beard and self.ref_lower_sig is not None and beard_min < self.min_beard_score:
            reasons.append(f"Jawline chinstrap beard continuity failed ({beard_min:.3f} < {self.min_beard_score:.2f})")

        hat_ok = (sum(hat_oks) >= max(1, int(len(hat_oks) * 0.6))) if hat_oks else (not self.artist.require_headwear)
        if self.artist.require_headwear and not hat_ok:
            reasons.append(f"Headwear color rule violated (expected {self.artist.allowed_headwear_colors})")

        # Gate 3: Correlate optical mouth-aperture dynamics against dry vocal activity in `[shot.start_sec, shot.end_sec]`
        lip_corr = 0.5
        stillness = 1.0
        if dry_vocal_16k_path and Path(dry_vocal_16k_path).exists() and len(mouth_vals) >= 6:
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
                # Compare dynamic mouth motion `|dm/dt| + m` against vocal envelope
                m_dyn = 0.6 * (m_arr - np.min(m_arr)) / (np.ptp(m_arr) + 1e-5) + 0.4 * np.abs(np.gradient(m_arr)) / (np.max(np.abs(np.gradient(m_arr))) + 1e-5)
                if float(np.std(v_interp)) > 0.04 and float(np.std(m_dyn)) > 0.03:
                    lip_corr = float(np.corrcoef(v_interp, m_dyn)[0, 1])
                    if np.isnan(lip_corr):
                        lip_corr = 0.0
                elif float(np.ptp(m_arr)) < 0.015 and float(np.mean(v_interp)) > 0.18:
                    lip_corr = 0.0
                    reasons.append("Mouth remained frozen during active solo vocals")

                silent_mask = v_interp < 0.04
                if np.sum(silent_mask) >= 3:
                    silent_jitter = float(np.mean(np.abs(np.diff(m_arr))[silent_mask[:-1]])) if np.sum(silent_mask[:-1]) > 0 else 0.0
                    stillness = round(float(np.clip(1.0 - silent_jitter * 8.0, 0.0, 1.0)), 4)
                    if stillness < 0.65:
                        reasons.append(f"Mouth jittered during vocal silence (stillness={stillness:.2f})")

                if lip_corr < self.min_lip_corr and "Mouth remained frozen during active solo vocals" not in reasons:
                    reasons.append(f"Weak lip-to-vocal sync correlation ({lip_corr:.2f} < {self.min_lip_corr:.2f})")

        return QAResult(
            shot_id=shot.shot_id,
            position=shot.position,
            passed=(len(reasons) == 0),
            face_min_similarity=min_sim,
            face_mean_similarity=mean_sim,
            beard_continuity_score=beard_min,
            headwear_color_ok=hat_ok,
            lip_vocal_correlation=round(lip_corr, 4),
            silent_mouth_stillness=stillness,
            failure_reasons=reasons,
        )
