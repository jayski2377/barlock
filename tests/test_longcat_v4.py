"""Unit tests verifying BarLock's production LongCat-Video-Avatar 1.6 engine (`barlock/synthesis/longcat_avatar.py`)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from barlock.models import FramingStyle, ShotKind, ShotSpec, SynthBackend
from barlock.synthesis.engines import apply_hybrid_veo_backends
from barlock.synthesis.longcat_avatar import (
    LongCatVocalMode,
    build_dual_speaker_masks,
    compute_zero_clone_ref_attn_weighted_mean,
    prepare_preroll_agc_driving_stem,
    select_longcat_vocal_mode,
)


class TestLongCatV4Engine(unittest.TestCase):
    def test_backend_enum_registered(self) -> None:
        self.assertEqual(SynthBackend.VERTEX_VEO_LONGCAT_16.value, "veo-3.1-generate-001+longcat-avatar-1.6")
        self.assertEqual(SynthBackend.LONGCAT_AVATAR_16.value, "longcat-video-avatar-1.6")
        dummy = [
            ShotSpec(
                position=1, shot_id="s1", kind=ShotKind.VOCAL_PERFORMANCE, backend=SynthBackend.WAN_S2V_14B,
                framing=FramingStyle.CHEST_UP, section="Hook", title="Hook", camera_motion="handheld",
                environment_prompt="garage", start_frame=0, end_frame=50, duration_frames=50,
                start_sec=0.0, end_sec=2.0, duration_sec=2.0, active_vocal_ratio=0.9,
            )
        ]
        apply_hybrid_veo_backends(dummy, total_duration_sec=25.0, prefer_longcat_v4=True)
        self.assertEqual(dummy[0].backend, SynthBackend.VERTEX_VEO_LONGCAT_16)

    def test_mode_routing_enforces_full_cfg_and_preroll(self) -> None:
        # Quiet intro / silent pauses / multi-face -> MUST route to Pure Full-CFG + 12f pre-roll (never 8-step!)
        spec_quiet = select_longcat_vocal_mode(active_vocal_ratio=0.65, quiet_vocal_db=-24.0, has_continuous_camera_rig=True)
        self.assertEqual(spec_quiet.mode, LongCatVocalMode.PURE_FULL_CFG_PREROLL)
        self.assertEqual(spec_quiet.num_inference_steps, 16)
        self.assertEqual(spec_quiet.text_cfg, 5.0)
        self.assertEqual(spec_quiet.audio_cfg, 5.0)
        self.assertEqual(spec_quiet.preroll_frames, 12)
        self.assertEqual(spec_quiet.trim_slice(43), (12, 55))

        # Tight close-up -> MUST reduce audio_cfg=4.3 & target_rms=0.130 so stressed vowels never over-open jaw!
        spec_cu = select_longcat_vocal_mode(active_vocal_ratio=0.90, is_tight_closeup=True)
        self.assertEqual(spec_cu.mode, LongCatVocalMode.PURE_FULL_CFG_PREROLL)
        self.assertLessEqual(spec_cu.audio_cfg, 4.4)
        self.assertLessEqual(spec_cu.target_rms, 0.135)

        # Dual-face shot (Ant + silent woman in car) -> MUST use Pure Full-CFG + split_num=16
        spec_dual = select_longcat_vocal_mode(active_vocal_ratio=0.95, has_continuous_camera_rig=True, visible_face_count=2)
        self.assertEqual(spec_dual.mode, LongCatVocalMode.PURE_FULL_CFG_PREROLL)
        self.assertEqual(spec_dual.split_num, 16)

        # Single-face continuous high-energy tracking rig -> V2V-SDEdit sigma=0.82
        spec_v2v = select_longcat_vocal_mode(active_vocal_ratio=0.92, has_silent_pauses=False, has_continuous_camera_rig=True, visible_face_count=1)
        self.assertEqual(spec_v2v.mode, LongCatVocalMode.V2V_SDEDIT)
        self.assertAlmostEqual(spec_v2v.sdedit_sigma, 0.82, places=2)
        self.assertEqual(spec_v2v.preroll_frames, 0)

    def test_preroll_agc_and_echo_tail_gate(self) -> None:
        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        # Quiet spoken line (-26 dB) in first 1.0s + tiny -45 dB reverb tail in second 1.0s
        wav = np.zeros_like(t)
        wav[:sr] = 0.04 * np.sin(2.0 * np.pi * 220.0 * t[:sr])
        wav[sr:] = 0.0015 * np.sin(2.0 * np.pi * 220.0 * t[sr:])

        with tempfile.TemporaryDirectory() as td:
            src_p = str(Path(td) / "dry.wav")
            out_p = str(Path(td) / "drv.wav")
            sf.write(src_p, wav, sr, subtype="PCM_16")
            meta = prepare_preroll_agc_driving_stem(src_p, start_sec=0.0, duration_sec=2.0, out_wav_path=out_p, preroll_frames=12)
            drv, sr_out = sf.read(out_p, dtype="float32")

        self.assertEqual(sr_out, 16000)
        self.assertEqual(meta["preroll_samples"], 7680)  # 12/25 * 16000 exact!
        # Pre-roll region must be exact digital silence
        self.assertLess(float(np.max(np.abs(drv[:7680]))), 1e-5)
        # Voiced section lifted into Whisper sweet spot (~0.17 RMS)
        voiced_rms = float(np.sqrt(np.mean(drv[7680 + 1600 : 7680 + 14400] ** 2)))
        self.assertGreater(voiced_rms, 0.12)
        self.assertLess(voiced_rms, 0.30)
        # Echo tail suppressed strictly below noise floor
        tail_rms = float(np.sqrt(np.mean(drv[7680 + 18000 : 7680 + 30000] ** 2)))
        self.assertLess(tail_rms, 0.005)

    def test_dual_speaker_masks_disjoint_and_normalized(self) -> None:
        lead_m, co_m = build_dual_speaker_masks(
            width=320,
            height=180,
            lead_bbox_norm=(0.50, 0.15, 0.85, 0.90),
            silent_costar_bboxes_norm=[(0.15, 0.20, 0.54, 0.90)],
            feather_px=8,
        )
        self.assertEqual(lead_m.shape, (180, 320))
        self.assertLessEqual(float(np.max(lead_m + co_m)), 1.001)
        # Deep inside lead region -> lead=1, costar=0
        self.assertGreater(float(lead_m[90, 220]), 0.95)
        self.assertLess(float(co_m[90, 220]), 0.05)
        # Deep inside co-star region -> costar=1, lead=0
        self.assertGreater(float(co_m[90, 90]), 0.95)
        self.assertLess(float(lead_m[90, 90]), 0.05)

    def test_zero_clone_ref_attn_matches_exact_naive_formula(self) -> None:
        rng = np.random.default_rng(42)
        attn = rng.random((2, 4, 64, 32)).astype(np.float32)
        mask = (rng.random((4, 8)) > 0.45).astype(np.float32)
        # Naive reference formula
        m_flat = mask.reshape(1, 1, 1, -1)
        expected = (attn * m_flat).sum(axis=-1) / m_flat.sum()
        got = compute_zero_clone_ref_attn_weighted_mean(attn, mask, split_num=16)
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
