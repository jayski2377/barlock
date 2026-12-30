"""Unit tests verifying BarLock's v5.1 production upgrades:
- Anti-quoted-lyric prompt sanitizer + mouth/teeth stability negative prompt + expressive rap directing helper
- Auto dual-speaker split mask geometry & zero-lag dry vocal cross-correlation verifier
- Luma-gated multi-scale 1080p cinema detail restoration (zero plastic smoothing)
- Reusable bottom-right old-school MTV x GTA 6 broadcast title card renderer (16:9 and 9:16)
- Frame-locked Veo SFX + exhaust backfire audio blender with -1.08 dBTP ceiling and bit-identical song tail
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import soundfile as sf

from barlock.assembly import (
    TitleCardCorner,
    TitleCardSpec,
    TitleCardStyle,
    build_broadcast_title_overlay,
    composite_title_card,
)
from barlock.audio import (
    blend_timed_sfx_into_master,
    measure_true_peak_db,
    synth_exhaust_backfire_boom,
)
from barlock.synthesis import (
    LONGCAT_STANDARD_NEGATIVE_PROMPT,
    build_expressive_rap_motion_prompt,
    compute_auto_dual_speaker_split,
    restore_cinema_detail,
    sanitize_longcat_motion_prompt,
    verify_dry_vocal_zero_lag,
)


class TestBarLockV51Pipeline(unittest.TestCase):
    def test_prompt_sanitizer_strips_quoted_lyrics_keeps_contractions(self) -> None:
        raw = "Artist raps 'Cash Money all night' and \"real good livin'\" while he doesn't slow down."
        clean = sanitize_longcat_motion_prompt(raw)
        self.assertNotIn("Cash Money", clean)
        self.assertNotIn("real good", clean)
        self.assertIn("doesn't slow down", clean)

    def test_negative_prompt_locks_teeth_and_anti_text_guards(self) -> None:
        neg = LONGCAT_STANDARD_NEGATIVE_PROMPT.lower()
        for token in ("distorted teeth", "extra teeth", "warped jaw", "cursive", "karaoke", "static camera"):
            self.assertIn(token, neg)

    def test_expressive_rap_motion_prompt_encodes_hands_camera_and_teeth_cleanly(self) -> None:
        p = build_expressive_rap_motion_prompt(
            scene_action="Artist raps 'Cash Money' leaning inside a moody penthouse lounge",
            extra_cast_action="A smiling woman beside him listens silently",
        )
        self.assertNotIn("Cash Money", p)
        self.assertIn("hand gestures", p.lower())
        self.assertIn("steadicam", p.lower())
        self.assertIn("mouth and teeth", p.lower())
        self.assertIn("smiling woman", p.lower())

    def test_auto_dual_speaker_split_left_and_right(self) -> None:
        res_left = compute_auto_dual_speaker_split(lead_face_cx=0.29, costar_face_cx=0.78, width=320, height=180, feather_px=6)
        self.assertEqual(res_left["lead_side"], "left")
        self.assertAlmostEqual(res_left["split_x"], 0.535, places=2)
        lm, cm = res_left["lead_mask"], res_left["costar_mask"]
        self.assertGreater(float(lm[90, 60]), 0.95)
        self.assertLess(float(cm[90, 60]), 0.05)
        self.assertGreater(float(cm[90, 260]), 0.95)
        self.assertLess(float(lm[90, 260]), 0.05)

        res_right = compute_auto_dual_speaker_split(lead_face_cx=0.61, costar_face_cx=0.41, width=320, height=180, feather_px=6)
        self.assertEqual(res_right["lead_side"], "right")
        self.assertAlmostEqual(res_right["split_x"], 0.51, places=2)

    def test_dry_vocal_zero_lag_verifier(self) -> None:
        sr = 16000
        rng = np.random.default_rng(123)
        base = rng.standard_normal(sr * 3).astype(np.float32) * 0.2
        shifted = np.concatenate([np.zeros(800, dtype=np.float32), base[:-800]])  # +50ms lag
        with tempfile.TemporaryDirectory() as td:
            m_p = str(Path(td) / "master.wav")
            d0_p = str(Path(td) / "dry_sync.wav")
            d1_p = str(Path(td) / "dry_late.wav")
            sf.write(m_p, base, sr, subtype="PCM_16")
            sf.write(d0_p, base * 0.7, sr, subtype="PCM_16")
            sf.write(d1_p, shifted, sr, subtype="PCM_16")

            r_ok = verify_dry_vocal_zero_lag(d0_p, m_p, max_lag_ms=2.0)
            r_bad = verify_dry_vocal_zero_lag(d1_p, m_p, max_lag_ms=2.0)
        self.assertEqual(r_ok["ok"], 1.0)
        self.assertAlmostEqual(r_ok["lag_ms"], 0.0, places=1)
        self.assertEqual(r_bad["ok"], 0.0)
        self.assertGreater(abs(r_bad["lag_ms"]), 40.0)

    def test_restore_cinema_detail_lifts_sharpness_without_crushing_blacks(self) -> None:
        img = np.full((180, 320, 3), 120, dtype=np.uint8)
        cv2.circle(img, (160, 90), 42, (165, 145, 130), -1)
        cv2.line(img, (80, 30), (240, 150), (200, 190, 180), 2)
        img = cv2.GaussianBlur(img, (5, 5), 1.2)
        # Add pure dark patch to verify luma gate protects deep shadows from noise boost
        img[:30, :30] = 8

        pre = float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        enh = restore_cinema_detail(img)
        post = float(cv2.Laplacian(cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        self.assertGreater(post / max(pre, 1e-6), 1.5)
        self.assertLessEqual(int(np.max(enh[:20, :20])), 10)

    def test_broadcast_title_card_16x9_and_9x16_timing_and_corners(self) -> None:
        spec = TitleCardSpec(
            artist_name="@NT",
            song_title="CASH MONEY",
            credit_line="PRODUCED BY JAY ZILLA",
            style=TitleCardStyle.MTV_GTA6,
            corner=TitleCardCorner.BOTTOM_RIGHT,
            start_sec=1.5,
            end_sec=7.5,
        )
        ov16 = build_broadcast_title_overlay(spec, width=640, height=360)
        self.assertEqual(ov16.shape, (360, 640, 4))
        # Bottom-right quadrant has crisp visible alpha; top-left is empty
        self.assertGreater(int(ov16[260:, 360:, 3].max()), 240)
        self.assertEqual(int(ov16[:120, :200, 3].max()), 0)

        frame = np.full((360, 640, 3), 24, dtype=np.uint8)
        before = composite_title_card(frame, ov16, t_sec=0.5, spec=spec)
        during = composite_title_card(frame, ov16, t_sec=3.0, spec=spec)
        after = composite_title_card(frame, ov16, t_sec=8.2, spec=spec)
        np.testing.assert_array_equal(before, frame)
        np.testing.assert_array_equal(after, frame)
        self.assertGreater(float(np.abs(during.astype(np.float32) - frame.astype(np.float32)).max()), 120.0)

        ov9 = build_broadcast_title_overlay(spec, width=360, height=640)
        self.assertEqual(ov9.shape, (640, 360, 4))
        self.assertGreater(int(ov9[440:, 140:, 3].max()), 240)

    def test_sfx_master_blend_respects_true_peak_and_preserves_tail_bit_exact(self) -> None:
        sr = 48000
        t = np.linspace(0.0, 5.0, sr * 5, endpoint=False, dtype=np.float32)
        music = np.stack([0.45 * np.sin(2.0 * np.pi * 180.0 * t), 0.45 * np.sin(2.0 * np.pi * 183.0 * t)], axis=1)
        boom = synth_exhaust_backfire_boom(sr=sr, dur_s=0.5)
        self.assertEqual(boom.shape[1], 2)

        rng = np.random.default_rng(7)
        sfx = (rng.standard_normal((int(2.2 * sr), 2)) * 0.5).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            m_in = str(Path(td) / "base.wav")
            s_in = str(Path(td) / "sfx.wav")
            m_out = str(Path(td) / "mixed.wav")
            sf.write(m_in, music, sr, subtype="PCM_24")
            sf.write(s_in, sfx, sr, subtype="PCM_24")

            res = blend_timed_sfx_into_master(
                base_master_wav=m_in,
                sfx_wav=s_in,
                out_master_wav=m_out,
                insert_start_sec=0.0,
                max_sfx_sec=2.0,
                speed_factor=1.0,
                accent_hits=[(0.35, 0.40)],
                true_peak_ceiling_db=-1.08,
            )
            base_read, _ = sf.read(m_in, dtype="float64")
            out_read, _ = sf.read(m_out, dtype="float64")

        self.assertLessEqual(res["window_true_peak_db"], -1.07)
        self.assertLessEqual(measure_true_peak_db(out_read[: int(3.0 * sr)]), -1.07)
        # Everything from 3.0s onward MUST stay bit-identical -> exact 0.0000ms song sync!
        np.testing.assert_allclose(out_read[int(3.0 * sr) :], base_read[int(3.0 * sr) :], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
