"""End-to-end verification tests for BarLock v0.4.0 (`Apache-2.0`)."""
from __future__ import annotations

import ast
import os
import re
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("BARLOCK_DISABLE_CRM", "1")

import cv2
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from barlock.assembly.master import film_look_grade_filter, write_fcpxml_timeline
from barlock.audio.beat_director import build_beat_locked_timeline
from barlock.audio.director_chat import chat_with_creative_director
from barlock.audio.storyboard import _match_offline_world, detect_culture_pack_key, generate_lyric_storyboard
from barlock.identity.social_ingest import ingest_social_and_music_links, parse_links_list
from barlock.models import ArtistProfile, FramingStyle, ProjectManifest, ShotKind, ShotSpec, SynthBackend, WardrobeLook, WordSpan
from barlock.qa.inspector import ClipQualityInspector
from barlock.server.saas_api import _slice_shots_to_chorus_hook, app
from barlock.synthesis.choreography import (
    align_dance_driver_to_song_beat,
    compute_octave_aware_tempo_ratio,
    infer_choreography_preset_for_genre,
    score_dance_beat_sync,
)
from barlock.synthesis.duet import (
    diarize_duet_windows,
    harmonize_duet_subjects_onto_bg,
    prepare_duet_speaker_stems,
)
from barlock.synthesis.engines import compose_shot_prompt
from barlock.synthesis.lora_merge import merge_lora_safetensors_in_place, unmerge_lora_records


class TestBarLockPipeline(unittest.TestCase):
    def test_zero_non_permissive_imports(self) -> None:
        """Guarantee zero non-commercial InsightFace / buffalo_l or gated FLUX.1-dev references in code."""
        repo_root = Path(__file__).resolve().parent.parent
        banned = ("insightface", "buffalo_l", "FLUX.1-dev")
        for py_file in (repo_root / "barlock").rglob("*.py"):
            src = py_file.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for b in banned:
                            self.assertNotIn(b.lower(), alias.name.lower(), f"Banned import in {py_file}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for b in banned:
                        self.assertNotIn(b.lower(), node.module.lower(), f"Banned import in {py_file}")
            self.assertNotIn("black-forest-labs/FLUX.1-dev", src, f"Gated model ref in {py_file}")

    def test_semantic_lyric_storyboard_diversity(self) -> None:
        """Verify semantic lyric world matcher maps distinct lyrics to distinct worlds (never a 4-scene loop)."""
        artist = ArtistProfile(
            artist_id="test_mc",
            stage_name="@TEST",
            trigger_token="testmcperson",
            wardrobe_looks=[
                WardrobeLook(look_id="L1", label="Look 1", headwear="black cap", eyewear="dark shades", garments="leather jacket"),
                WardrobeLook(look_id="L2", label="Look 2", headwear="red cap", eyewear="dark shades", garments="silk shirt"),
            ],
        )
        w1, _ = _match_offline_world("Pulling up in the widebody coupe lane at midnight", 0, [])
        w2, _ = _match_offline_world("Counting stacks inside the bank vault all night", 1, [w1])
        w3, _ = _match_offline_world("Cigarette boat cutting across harbor water", 2, [w1, w2])
        self.assertEqual(len({w1, w2, w3}), 3)

        old_url = os.environ.pop("BARLOCK_LLM_BASE_URL", None)
        old_gem = os.environ.pop("BARLOCK_USE_GEMINI_STORYBOARD", None)
        try:
            windows = [
                {"kind": "cinema_action", "start_sec": 0.0, "end_sec": 4.0, "lyric_text": "", "active_vocal_ratio": 0.0},
                {"kind": "vocal_performance", "start_sec": 4.0, "end_sec": 8.0, "lyric_text": "Widebody coupe on the road", "active_vocal_ratio": 0.7},
                {"kind": "vocal_performance", "start_sec": 8.0, "end_sec": 12.0, "lyric_text": "Counting cash stacks in the vault", "active_vocal_ratio": 0.8},
                {"kind": "vocal_performance", "start_sec": 12.0, "end_sec": 16.0, "lyric_text": "Cigarette boat out in the harbor", "active_vocal_ratio": 0.8},
            ]
            scenes = generate_lyric_storyboard(windows, artist, "TEST SONG")
            self.assertEqual(len(scenes), 4)
            self.assertEqual(len({sc["title"] for sc in scenes}), 4)
        finally:
            if old_url is not None:
                os.environ["BARLOCK_LLM_BASE_URL"] = old_url
            if old_gem is not None:
                os.environ["BARLOCK_USE_GEMINI_STORYBOARD"] = old_gem

    def test_multi_genre_culture_storyboards_and_zero_cap_hardcode(self) -> None:
        """Verify non-rap artists receive authentic genre/culture scenes and zero forced baseball caps or rap cues."""
        self.assertEqual(detect_culture_pack_key("Country & Americana", "Nashville Ranch", ""), "country")
        self.assertEqual(detect_culture_pack_key("Latin, Reggaeton & Urbano", "San Juan", ""), "latin")
        self.assertEqual(detect_culture_pack_key("Afrobeats & Amapiano", "Lagos", ""), "afrobeats")
        self.assertEqual(detect_culture_pack_key("R&B & Neo-Soul", "90s Soul", ""), "rnb")

        singer = ArtistProfile(
            artist_id="maya_vance",
            stage_name="Maya Vance",
            trigger_token="mayavanceperson",
            genre="Country & Americana",
            culture_and_era="Nashville Golden Hour",
            vocal_delivery="melodic_singing",
            wardrobe_notes="weathered denim jacket",
            hair_or_headwear_notes="natural curls",
            require_headwear=False,
            has_jawline_beard=False,
        )
        old_gem = os.environ.pop("BARLOCK_USE_GEMINI_STORYBOARD", None)
        try:
            wins = [
                {"kind": "vocal_performance", "start_sec": 0.0, "end_sec": 3.2, "lyric_text": "Driving my old truck down the gravel road", "active_vocal_ratio": 0.8},
                {"kind": "vocal_performance", "start_sec": 3.2, "end_sec": 6.4, "lyric_text": "Playing guitar inside the cedar barn", "active_vocal_ratio": 0.8},
            ]
            scenes = generate_lyric_storyboard(wins, singer, "BACKROAD SUN", "Golden hour acoustic country", genre="Country & Americana")
            titles = " ".join(s["title"] for s in scenes)
            self.assertTrue("Backroad" in titles or "Barn" in titles, f"Expected country scenes, got {titles}")
            self.assertNotIn("Vault", titles)
        finally:
            if old_gem is not None:
                os.environ["BARLOCK_USE_GEMINI_STORYBOARD"] = old_gem

        shot = ShotSpec(
            position=1,
            shot_id="s_01",
            kind=ShotKind.VOCAL_PERFORMANCE,
            backend=SynthBackend.WAN_S2V_14B,
            framing=FramingStyle.WAIST_UP,
            section="Verse",
            title="Cedar Barn Sunbeams",
            camera_motion="50mm cinema push-in",
            environment_prompt="in a sunlit cedar barn doorway",
            start_frame=0,
            end_frame=80,
            duration_frames=80,
            start_sec=0.0,
            end_sec=3.2,
            duration_sec=3.2,
            lyric_text="Playing guitar in the barn",
            active_vocal_ratio=0.8,
        )
        prompt = compose_shot_prompt(singer, shot)
        self.assertNotIn("baseball cap", prompt.lower())
        self.assertNotIn("rap vocals", prompt.lower())
        self.assertIn("singing expressive melodic vocals", prompt.lower())
        self.assertIn("weathered denim jacket", prompt.lower())

    def test_conversational_director_chat_and_social_endpoints(self) -> None:
        """Verify `/v1/director/chat`, `/v1/social/preview`, `/v1/pricing`, FCPXML export, and 15s Hook Preview slicer."""
        res = chat_with_creative_director(
            message="Make this a warm Lagos golden-hour Afrobeats rooftop party in a linen shirt with lyric captions.",
            stage_name="Kofi",
            song_title="Sunset Groove",
            allow_llm=False,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["treatment"]["genre"], "Afrobeats & Amapiano")
        self.assertEqual(res["treatment"]["film_look"], "golden_hour")
        self.assertTrue(res["treatment"]["burn_kinetic_lyrics"])
        self.assertEqual(len(res["preview_scenes"]), 4)
        self.assertNotIn("\u2014", res["reply"])

        links = parse_links_list("@maya_music, https://open.spotify.com/track/12345")
        self.assertEqual(links[0], "https://www.instagram.com/maya_music/")
        soc = ingest_social_and_music_links("@maya_music", allow_network=False)
        self.assertEqual(soc["stage_name"], "@maya_music")

        client = TestClient(app)
        pr = client.get("/v1/pricing").json()
        self.assertIn("three-pack", pr["tiers"])
        self.assertIn("single-track", pr["tiers"])

        chat_http = client.post(
            "/v1/director/chat",
            json={"message": "90s R&B slow jam in a silk shirt with 16mm vintage film grain", "stage_name": "Nia", "song_title": "Rain"},
        )
        self.assertEqual(chat_http.status_code, 200)
        self.assertTrue(chat_http.json()["ok"])

        # Verify live Stripe Payment Links + HMAC-SHA256 signed webhook fulfillment + pass status
        co_http = client.post("/v1/billing/checkout", json={"tier": "single-track", "customer_email": "nia@example.com"})
        self.assertEqual(co_http.status_code, 200)
        self.assertIn("https://buy.stripe.com/", co_http.json()["checkout_url"])
        self.assertIn("prefilled_email=nia%40example.com", co_http.json()["checkout_url"])

        import hashlib
        import hmac
        import json as _json
        import time as _time

        old_wh = os.environ.get("STRIPE_WEBHOOK_SECRET")
        old_gate = os.environ.get("BARLOCK_REQUIRE_PAYMENT_FOR_FULL")
        try:
            test_secret = "whsec_unit_test_secret_key"
            os.environ["STRIPE_WEBHOOK_SECRET"] = test_secret
            os.environ["BARLOCK_REQUIRE_PAYMENT_FOR_FULL"] = "1"

            # Unpaid full_master upload should return HTTP 402 with live Stripe checkout URL
            unpaid_res = client.post(
                "/v1/projects/upload",
                data={"stage_name": "Nia", "song_title": "Rain", "customer_email": "unpaid@example.com", "run_mode": "full_master"},
            )
            self.assertEqual(unpaid_res.status_code, 402)
            self.assertTrue(unpaid_res.json()["payment_required"])

            # Valid HMAC-signed checkout.session.completed webhook grants credits
            ev_sid = f"cs_live_test_{int(_time.time() * 1000)}"
            ev_body = _json.dumps(
                {
                    "type": "checkout.session.completed",
                    "data": {
                        "object": {
                            "id": ev_sid,
                            "amount_total": 4500,
                            "customer_details": {"email": "paid_artist@example.com", "name": "Paid Artist"},
                            "metadata": {"app": "barlock", "tier": "three-pack", "credits": "3"},
                        }
                    },
                }
            ).encode("utf-8")
            ts_now = int(_time.time())
            sig = hmac.new(test_secret.encode("utf-8"), f"{ts_now}.".encode("utf-8") + ev_body, hashlib.sha256).hexdigest()
            wh_res = client.post(
                "/v1/billing/webhook",
                content=ev_body,
                headers={"Content-Type": "application/json", "Stripe-Signature": f"t={ts_now},v1={sig}"},
            )
            self.assertEqual(wh_res.status_code, 200)
            self.assertTrue(wh_res.json()["fulfilled"])

            ps_res = client.get(f"/v1/billing/pass-status?session_id={ev_sid}").json()
            self.assertTrue(ps_res["active"])
            self.assertEqual(ps_res["credits_remaining"], 3)
            self.assertEqual(ps_res["tier"], "three-pack")
        finally:
            if old_wh is None:
                os.environ.pop("STRIPE_WEBHOOK_SECRET", None)
            else:
                os.environ["STRIPE_WEBHOOK_SECRET"] = old_wh
            if old_gate is None:
                os.environ.pop("BARLOCK_REQUIRE_PAYMENT_FOR_FULL", None)
            else:
                os.environ["BARLOCK_REQUIRE_PAYMENT_FOR_FULL"] = old_gate

        # Verify film grade filter + FCPXML export + 15s chorus hook slicer
        self.assertIn("noise=", film_look_grade_filter("vintage_16mm"))
        dummy_shots = [
            ShotSpec(
                position=i + 1,
                shot_id=f"c_{i+1:02d}",
                kind=ShotKind.VOCAL_PERFORMANCE,
                backend=SynthBackend.WAN_S2V_14B,
                framing=FramingStyle.WAIST_UP,
                section="Hook" if 3 <= i <= 6 else "Verse",
                title=f"Shot {i+1}",
                camera_motion="35mm dolly",
                environment_prompt="studio loft",
                start_frame=i * 75,
                end_frame=(i + 1) * 75,
                duration_frames=75,
                start_sec=i * 3.0,
                end_sec=(i + 1) * 3.0,
                duration_sec=3.0,
            )
            for i in range(12)
        ]
        m = ProjectManifest(
            project_id="hook_test",
            song_title="Rain",
            fps=25,
            total_frames=900,
            total_duration_sec=36.0,
            master_audio_path="master.mp3",
            artist=ArtistProfile(artist_id="nia", stage_name="Nia", trigger_token="niaperson"),
            shots=dummy_shots,
        )
        with tempfile.TemporaryDirectory() as td:
            xml_p = write_fcpxml_timeline(m, Path(td))
            self.assertTrue(Path(xml_p).exists())
            self.assertIn("<fcpxml version=\"1.9\">", Path(xml_p).read_text(encoding="utf-8"))

        _slice_shots_to_chorus_hook(m, target_sec=15.0)
        self.assertTrue(m.is_hook_preview)
        self.assertLessEqual(len(m.shots), 6)
        self.assertEqual(m.shots[-1].end_frame, m.total_frames)

    def test_ui_plain_english_and_zero_em_dashes(self) -> None:
        """Verify visible Studio HTML and README contain zero em dashes and zero forbidden internal jargon."""
        repo_root = Path(__file__).resolve().parent.parent
        html_raw = (repo_root / "barlock" / "web" / "index.html").read_text(encoding="utf-8")
        # Strip <style> and <script> blocks to inspect user-visible copy
        visible = re.sub(r"<style[^>]*>.*?</style>", " ", html_raw, flags=re.S | re.I)
        visible = re.sub(r"<script[^>]*>.*?</script>", " ", visible, flags=re.S | re.I)
        visible = re.sub(r"<[^>]+>", " ", visible)
        self.assertNotIn("\u2014", visible, "Em dash found in visible HTML")
        self.assertNotIn("--", visible, "Double-hyphen found in visible HTML")

        forbidden = (
            "mesh", "actor", "widget", "descriptor", "hism", "idempotent",
            "world partition", "workflow", "subagent", "agent", "bridge",
            "routine", "harness", "uproperty", "nanite", "bmesh", "flipbook",
            "niagara", "polygon", "shader", "voxel", "raymarch", "billboard",
            "robust", "seamless", "leverage", "unlock", "comprehensive",
            "crucial", "delve", "streamline",
        )
        low_vis = visible.lower()
        for word in forbidden:
            self.assertIsNone(re.search(rf"\b{re.escape(word)}\b", low_vis), f"Forbidden jargon '{word}' in visible Studio UI")

        readme_raw = (repo_root / "README.md").read_text(encoding="utf-8")
        readme_prose = re.sub(r"```.*?```", " ", readme_raw, flags=re.S)
        readme_prose = re.sub(r"`[^`]+`", " ", readme_prose)
        readme_prose = re.sub(r"(?m)^\|[-:\s|]+\|$", " ", readme_prose)
        self.assertNotIn("\u2014", readme_prose, "Em dash found in README.md")
        self.assertNotIn("--", readme_prose, "Double-hyphen found in README.md prose")
        for word in forbidden:
            self.assertIsNone(re.search(rf"\b{re.escape(word)}\b", readme_prose.lower()), f"Forbidden jargon '{word}' in README.md")

    def test_lora_in_place_merge_and_exact_unmerge(self) -> None:
        """Verify in-memory .safetensors LoRA weight fusion and lossless unmerge (`max_err < 1e-6`)."""
        import torch
        from safetensors.torch import save_file

        class TinyDiT(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = torch.nn.ModuleList([torch.nn.Linear(32, 32, bias=False)])

        torch.manual_seed(42)
        mod = TinyDiT()
        orig_w = mod.blocks[0].weight.detach().clone()

        down = torch.randn(4, 32) * 0.1
        up = torch.randn(32, 4) * 0.1
        with tempfile.TemporaryDirectory() as td:
            sf_path = str(Path(td) / "adapter.safetensors")
            save_file(
                {
                    "diffusion_model.blocks.0.lora_down.weight": down,
                    "diffusion_model.blocks.0.lora_up.weight": up,
                },
                sf_path,
            )
            applied, undo = merge_lora_safetensors_in_place(mod, sf_path, scale=0.85)
            self.assertEqual(applied, 1)
            self.assertGreater(float((mod.blocks[0].weight - orig_w).abs().max()), 1e-3)

            unmerge_lora_records(undo)
            max_err = float((mod.blocks[0].weight - orig_w).abs().max())
            self.assertLess(max_err, 1e-6)

    def test_cash_money_manifest_and_3gate_inspector(self) -> None:
        """Verify @NT CASH MONEY 0.000ms integer-frame continuity and live 3-Gate QA check on gm_03.mp4."""
        proj_dir = Path(__file__).resolve().parent.parent / "projects" / "ant_cash_money"
        m_path = proj_dir / "manifest.json"
        if not m_path.exists():
            self.skipTest("ant_cash_money manifest not present")
        m = ProjectManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
        self.assertEqual(len(m.shots), 62)
        self.assertEqual(m.fps, 25)
        self.assertEqual(m.total_frames, 7525)

        cursor = 0
        for idx, s in enumerate(m.shots, 1):
            self.assertEqual(s.position, idx)
            self.assertEqual(s.start_frame, cursor)
            self.assertEqual(s.end_frame - s.start_frame, s.duration_frames)
            self.assertGreater(s.duration_frames, 0)
            cursor = s.end_frame
            if s.kind == ShotKind.VOCAL_PERFORMANCE:
                self.assertTrue(bool(s.look_id), f"Vocal shot {s.shot_id} missing wardrobe look_id")
        self.assertEqual(cursor, m.total_frames)

        gm03_mp4 = proj_dir / "clips" / "gm_03.mp4"
        dry_voc = Path(m.stems.get("lead_dry", ""))
        if gm03_mp4.exists() and dry_voc.exists():
            insp = ClipQualityInspector(m.artist, min_face_sim=0.65, min_beard_score=0.72, min_lip_corr=0.14)
            qa = insp.inspect_clip(m.shots[2], str(gm03_mp4), str(dry_voc))
            # Verify biometric face, chinstrap beard, and lip sync pass while strict motion gate flags legacy static body (`motion < 0.10`)
            self.assertGreaterEqual(qa.face_min_similarity, 0.68)
            self.assertGreaterEqual(qa.beard_continuity_score, 0.90)
            self.assertGreaterEqual(qa.lip_vocal_correlation, 0.25)
            if qa.scene_motion_score < 0.10:
                self.assertFalse(qa.passed)
                self.assertTrue(any("too static" in r for r in qa.failure_reasons))
            else:
                self.assertTrue(qa.passed)

    def test_dance_choreography_tempo_align_and_timeline(self) -> None:
        """Verify full-body dance choreography preset inference, BPM-locked pose driver slicing, and beat sync scoring."""
        self.assertEqual(infer_choreography_preset_for_genre("Afrobeats & Amapiano", "auto"), "afrobeats_footwork")
        self.assertEqual(infer_choreography_preset_for_genre("Latin, Reggaeton & Urbano", "auto"), "latin_urbano_step")
        self.assertAlmostEqual(compute_octave_aware_tempo_ratio(120.0, 60.0), 1.0, places=3)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            drv_raw = str(td_p / "dance_src.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(drv_raw, fourcc, 25.0, (320, 180))
            for f in range(85):
                canvas = np.zeros((180, 320, 3), dtype=np.uint8)
                # Periodic full-body dance bounce every 15 frames (100 BPM at 25fps)
                cx = int(160 + 42 * np.sin(2.0 * np.pi * f / 15.0))
                cy = int(95 + 24 * np.abs(np.cos(np.pi * f / 15.0)))
                cv2.rectangle(canvas, (cx - 24, cy - 55), (cx + 24, cy + 55), (235, 200, 140), -1)
                vw.write(canvas)
            vw.release()

            aligned_mp4 = str(td_p / "dance_aligned.mp4")
            align_dance_driver_to_song_beat(
                driver_mp4=drv_raw,
                song_bpm=120.0,
                shot_index=0,
                duration_frames=50,
                out_mp4=aligned_mp4,
                fps=25,
            )
            cap = cv2.VideoCapture(aligned_mp4)
            out_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            cap.release()
            self.assertEqual(out_frames, 50)
            self.assertEqual(out_w, 1280)

            # Synthesize matching 120 BPM drum + vocal test track (12.0s)
            sr = 16000
            t = np.linspace(0.0, 12.0, 12 * sr, endpoint=False)
            pulses = (np.sin(2.0 * np.pi * 2.0 * t) > 0.85).astype(np.float32)
            voc_wave = (0.35 * np.sin(2.0 * np.pi * 190.0 * t) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 1.5 * t))).astype(np.float32)
            mix_wave = np.clip(voc_wave + 0.45 * pulses * np.sin(2.0 * np.pi * 90.0 * t), -0.95, 0.95).astype(np.float32)
            master_wav = str(td_p / "master.wav")
            dry_wav = str(td_p / "dry.wav")
            sf.write(master_wav, mix_wave, sr)
            sf.write(dry_wav, voc_wave, sr)

            sync_score = score_dance_beat_sync(aligned_mp4, master_wav, 0.0, 2.0)
            self.assertGreaterEqual(sync_score, 0.45)

            words = [
                WordSpan(word=f"move{i}", start_sec=i * 0.6 + 0.1, end_sec=i * 0.6 + 0.48)
                for i in range(18)
            ]
            dancer = ArtistProfile(artist_id="kofi", stage_name="Kofi", trigger_token="kofiperson", genre="Afrobeats & Amapiano")
            old_gem = os.environ.pop("BARLOCK_USE_GEMINI_STORYBOARD", None)
            try:
                _, total_f, _, shots = build_beat_locked_timeline(
                    master_audio_path=master_wav,
                    dry_vocal_path=dry_wav,
                    words=words,
                    artist=dancer,
                    song_title="LAGOS STEP",
                    genre="Afrobeats & Amapiano",
                    choreography_mode="afrobeats_footwork",
                    choreography_video_path=drv_raw,
                    fps=25,
                )
            finally:
                if old_gem is not None:
                    os.environ["BARLOCK_USE_GEMINI_STORYBOARD"] = old_gem
            self.assertEqual(sum(s.duration_frames for s in shots), total_f)
            dance_shots = [s for s in shots if s.kind == ShotKind.DANCE_CHOREOGRAPHY]
            self.assertGreaterEqual(len(dance_shots), 1)
            self.assertEqual(dance_shots[0].framing, FramingStyle.FULL_BODY)
            self.assertEqual(dance_shots[0].backend, SynthBackend.WAN_ANIMATE_14B)
            dance_prompt = compose_shot_prompt(dancer, dance_shots[0])
            self.assertIn("head-to-shoe", dance_prompt.lower())

    def test_two_singer_duet_diarization_compositor_and_director_chat(self) -> None:
        """Verify 2-speaker voiceprint diarization, left/right stem binding, dual two-shot compositor, and Director Duet chat."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sr = 16000
            segs = []
            raw_wins = []
            # 6 x 3.0s bars: 2 low baritone bars (110 Hz) + 2 bright soprano bars (285 Hz + 1400 Hz harmonic) + 2 duet bars
            for idx in range(6):
                t = np.linspace(0.0, 3.0, 3 * sr, endpoint=False)
                if idx in (0, 1):
                    sig = 0.45 * np.sin(2.0 * np.pi * 110.0 * t) + 0.15 * np.sin(2.0 * np.pi * 220.0 * t)
                elif idx in (2, 3):
                    sig = 0.35 * np.sin(2.0 * np.pi * 285.0 * t) + 0.30 * np.sin(2.0 * np.pi * 1425.0 * t)
                else:
                    sig = 0.28 * np.sin(2.0 * np.pi * 110.0 * t) + 0.28 * np.sin(2.0 * np.pi * 285.0 * t)
                segs.append(sig.astype(np.float32))
                raw_wins.append({"s0": idx * 3.0, "s1": (idx + 1) * 3.0, "kind": "vocal_performance"})

            duet_wav = str(td_p / "duet_dry.wav")
            sf.write(duet_wav, np.concatenate(segs), sr)
            slots = diarize_duet_windows(duet_wav, raw_wins, has_co_artist=True)
            self.assertEqual(len(slots), 6)
            self.assertEqual(slots[0], "lead")
            self.assertIn("feature", slots)
            self.assertIn("duet", slots)

            lw = str(td_p / "left.wav")
            rw = str(td_p / "right.wav")
            _, _, bboxes = prepare_duet_speaker_stems(duet_wav, 0.0, 3.0, lw, rw, mode="call_and_response")
            self.assertTrue(Path(lw).exists() and Path(rw).exists())
            self.assertLess(bboxes["person1"][2], 0.50)
            self.assertGreater(bboxes["person2"][0], 0.50)

            lead_img = np.full((512, 384, 3), (80, 110, 180), dtype=np.uint8)
            co_img = np.full((512, 384, 3), (180, 100, 90), dtype=np.uint8)
            bg_img = np.full((768, 1360, 3), (25, 30, 40), dtype=np.uint8)

            def _mock_seg(im: np.ndarray) -> np.ndarray:
                m = np.zeros(im.shape[:2], dtype=np.float32)
                m[40:-10, 60:-60] = 1.0
                return m

            comp_bgr, shield = harmonize_duet_subjects_onto_bg(lead_img, co_img, bg_img, _mock_seg)
            self.assertEqual(comp_bgr.shape, (768, 1360, 3))
            self.assertGreater(float(shield[350, int(1360 * 0.29)]), 0.5)
            self.assertGreater(float(shield[350, int(1360 * 0.71)]), 0.5)

        lead_a = ArtistProfile(artist_id="marcus", stage_name="Marcus", trigger_token="marcusperson", wardrobe_notes="black suit")
        co_a = ArtistProfile(artist_id="elena", stage_name="Elena Cruz", trigger_token="elenaperson", wardrobe_notes="crimson gown")
        duet_shot = ShotSpec(
            position=3,
            shot_id="duet_03",
            kind=ShotKind.DUET_PERFORMANCE,
            backend=SynthBackend.MULTITALK_14B,
            framing=FramingStyle.TWO_SHOT,
            section="Hook",
            title="Vinyl Loft (Duet)",
            camera_motion="Wide 35mm two-shot",
            environment_prompt="candlelit vinyl loft",
            start_frame=150,
            end_frame=225,
            duration_frames=75,
            start_sec=6.0,
            end_sec=9.0,
            duration_sec=3.0,
            performer_slot="duet",
        )
        dp = compose_shot_prompt(lead_a, duet_shot, co_artist=co_a)
        self.assertIn("Marcus", dp)
        self.assertIn("Elena Cruz", dp)

        d_res = chat_with_creative_director(
            message="90s R&B duet featuring Elena Cruz with smooth full-body dance choreography on the chorus",
            stage_name="Marcus",
            song_title="Midnight Two-Step",
            allow_llm=False,
        )
        self.assertEqual(d_res["treatment"]["co_artist_name"], "Elena Cruz")
        self.assertEqual(d_res["treatment"]["choreography_mode"], "rnb_smooth_sway")

        client = TestClient(app)
        h = client.get("/v1/health").json()
        self.assertEqual(h["version"], "0.6.0")
        self.assertTrue(h["duet_multitalk_ready"])
        self.assertIn("gta6_vice", h["film_looks"])
        self.assertIn("afrobeats_footwork", h["choreography_presets"])
        self.assertIn("vip_cast_and_party", h["cast_modes"])
        self.assertIn("rap_point_handheld", h["motion_library_styles"])

    def test_v05_motion_library_chamuco_pacing_and_cast_modes(self) -> None:
        """Verify 8 real-human motion JSONs, retargeted AAPose MP4, unrestricted hands, CHAMUCO pacing, and cast modes."""
        from barlock.assembly.master import beat_reactive_fx_filter
        from barlock.models import BeatEvent
        from barlock.synthesis.motion_library import (
            ASSETS_MOTION_DIR,
            CHOREO_TO_MOTION_FILE,
            PERFORMANCE_MOTION_STYLES,
            render_retargeted_wan_pose_mp4,
        )

        expected_files = {v["file"] for v in PERFORMANCE_MOTION_STYLES.values()} | set(CHOREO_TO_MOTION_FILE.values())
        import json as _json_m

        for fn in expected_files:
            mp = ASSETS_MOTION_DIR / fn
            self.assertTrue(mp.exists(), f"Missing bundled real-human motion JSON: {fn}")
            seq = _json_m.loads(mp.read_text(encoding="utf-8"))
            b = np.asarray(seq["body"], dtype=np.float32)
            rh = np.asarray(seq["rhand"], dtype=np.float32)
            lh = np.asarray(seq["lhand"], dtype=np.float32)
            # Anti-cheat gate: wrists must sit inside frame (< 0.90) with real finger visibility (>= 0.85) and active movement (>= 0.15)
            self.assertLessEqual(float(np.median(b[:, 4, 1])), 0.90, f"{fn} right wrist median off-screen")
            self.assertLessEqual(float(np.median(b[:, 7, 1])), 0.90, f"{fn} left wrist median off-screen")
            self.assertGreaterEqual(float(np.mean(rh[:, :, 2] >= 0.22)), 0.85, f"{fn} right hand finger visibility too low")
            self.assertGreaterEqual(float(np.mean(lh[:, :, 2] >= 0.22)), 0.85, f"{fn} left hand finger visibility too low")
            max_ptp = max(float(np.hypot(*np.ptp(b[:, 4, :2], axis=0))), float(np.hypot(*np.ptp(b[:, 7, :2], axis=0))))
            self.assertGreaterEqual(max_ptp, 0.15, f"{fn} wrist motion range too static ({max_ptp:.3f})")

        rapper = ArtistProfile(
            artist_id="ant",
            stage_name="@NT",
            trigger_token="antperson",
            genre="Hip-Hop & Rap",
            vocal_delivery="rap",
            wardrobe_notes="black leather jacket",
        )
        rap_shot = ShotSpec(
            position=2,
            shot_id="cm_02",
            kind=ShotKind.VOCAL_PERFORMANCE,
            backend=SynthBackend.WAN_S2V_14B,
            framing=FramingStyle.WAIST_UP,
            section="Hook",
            title="VIP Lounge",
            camera_motion="35mm handheld push-in",
            environment_prompt="velvet VIP booth with sparklers",
            motion_style="rap_point_handheld",
            start_frame=0,
            end_frame=75,
            duration_frames=75,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
        )
        p_txt = compose_shot_prompt(rapper, rap_shot)
        self.assertNotIn("hands stay below chest level", p_txt.lower())
        self.assertIn("five-finger hands", p_txt.lower())

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            kf_jpg = str(td_p / "kf.jpg")
            cv2.imwrite(kf_jpg, np.full((576, 1024, 3), (30, 35, 45), dtype=np.uint8))
            pose_mp4 = str(td_p / "pose.mp4")
            out_p = render_retargeted_wan_pose_mp4(
                keyframe_jpg=kf_jpg,
                out_mp4=pose_mp4,
                duration_sec=3.0,
                song_bpm=96.0,
                shot_index=0,
                motion_style="rap_point_handheld",
            )
            self.assertIsNotNone(out_p)
            cap = cv2.VideoCapture(pose_mp4)
            f_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            ok, f0 = cap.read()
            cap.release()
            self.assertGreaterEqual(f_cnt, 48)
            self.assertTrue(ok and f0 is not None)
            # Background median must be pure black [0, 0, 0] matching Wan2.2 load_pose_cond [-1, -1, -1]
            self.assertLessEqual(float(np.median(f0)), 4.0)
            self.assertGreater(float(np.max(f0)), 120.0)

            # Verify CHAMUCO-style timeline mix weaves ARTIST_ACTION + VIP cast descriptions and never stacks >2 talking heads
            sr = 16000
            t = np.linspace(0.0, 20.0, 20 * sr, endpoint=False)
            voc_wave = (0.40 * np.sin(2.0 * np.pi * 175.0 * t)).astype(np.float32)
            pulses = (np.sin(2.0 * np.pi * 2.0 * t) > 0.85).astype(np.float32)
            mix_wave = np.clip(voc_wave + 0.40 * pulses * np.sin(2.0 * np.pi * 80.0 * t), -0.95, 0.95).astype(np.float32)
            m_wav = str(td_p / "mix.wav")
            d_wav = str(td_p / "dry.wav")
            sf.write(m_wav, mix_wave, sr)
            sf.write(d_wav, voc_wave, sr)
            words = [WordSpan(word=f"bar{i}", start_sec=i * 0.5 + 0.05, end_sec=i * 0.5 + 0.42) for i in range(36)]

            old_gem = os.environ.pop("BARLOCK_USE_GEMINI_STORYBOARD", None)
            try:
                acc_out = []
                _, tot_f, _, shots = build_beat_locked_timeline(
                    master_audio_path=m_wav,
                    dry_vocal_path=d_wav,
                    words=words,
                    artist=rapper,
                    song_title="CASH FLOW",
                    genre="Hip-Hop & Rap",
                    cast_mode="vip_cast_and_party",
                    out_accents=acc_out,
                    fps=25,
                )
            finally:
                if old_gem is not None:
                    os.environ["BARLOCK_USE_GEMINI_STORYBOARD"] = old_gem

            self.assertEqual(sum(s.duration_frames for s in shots), tot_f)
            self.assertGreater(len(acc_out), 0)
            self.assertTrue(any(s.kind == ShotKind.ARTIST_ACTION for s in shots), "Expected ARTIST_ACTION cuts in CHAMUCO mix")
            self.assertTrue(any("glamorous" in s.environment_prompt.lower() for s in shots), "Expected VIP cast description")

            run_voc = 0
            for s in shots:
                if s.kind == ShotKind.VOCAL_PERFORMANCE:
                    run_voc += 1
                    self.assertLessEqual(run_voc, 2, "Exceeded max 2 consecutive talking-head cuts")
                else:
                    run_voc = 0

        fx = beat_reactive_fx_filter(rap_shot, [BeatEvent(time_sec=1.0, frame_idx=25, strength=1.0, kind="downbeat")], "Hip-Hop")
        self.assertIn("scale=1920:1080:flags=lanczos", fx)
        self.assertNotIn("sin(", fx, "Whole-pixel integer crop sine wobble must be banned")
        self.assertIn("brightness=", fx)

        # Verify anti-cheat invariants: forward vehicle physics, zero head-paste default, GTA 6 Vice look, zero B-roll over active vocals
        from barlock.synthesis.keyframes import OpenSourceKeyframeGenerator, enforce_forward_vehicle_physics

        fixed_car = enforce_forward_vehicle_physics(
            "A matte-black widebody Challenger Hellcat with twin white front headlights roaring toward a glittering skyline"
        )
        self.assertIn("advancing forward toward and past", fixed_car)
        self.assertNotIn("toward a glittering skyline", fixed_car)

        insp_dummy = ClipQualityInspector(rapper)
        kf_dummy = OpenSourceKeyframeGenerator(rapper, insp_dummy, film_look="gta6_vice")
        self.assertFalse(kf_dummy.allow_head_paste, "2D studio head-cutout paste must be disabled by default")
        self.assertGreaterEqual(kf_dummy.inference_steps, 8)
        gta_grade = film_look_grade_filter("gta6_vice")
        self.assertIn("saturation=1.14", gta_grade)

        gta_chat = chat_with_creative_director(
            message="Give Cash Money a clean GTA 6 Vice City luxury look",
            stage_name="@NT",
            song_title="Cash Money",
            allow_llm=False,
        )
        self.assertEqual(gta_chat["treatment"]["film_look"], "gta6_vice")

    def test_fresh_process_import_order_has_zero_cycles(self) -> None:
        """Verify fresh Python processes can import qa.inspector, synthesis, audio, and server in any order."""
        import subprocess
        import sys

        repo_root = str(Path(__file__).resolve().parent.parent)
        orders = [
            "from barlock.qa.inspector import ClipQualityInspector; from barlock.synthesis.engines import LocalGPUSynthWorker",
            "from barlock.synthesis.keyframes import OpenSourceKeyframeGenerator; from barlock.audio.beat_director import build_beat_locked_timeline",
            "from barlock.assembly.master import assemble_project_deliverables; from barlock.server.saas_api import app",
        ]
        for snippet in orders:
            proc = subprocess.run([sys.executable, "-c", snippet], cwd=repo_root, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"Circular import failed for {snippet!r}: {proc.stderr}")

    def test_v07_intro_drum_gate_and_hand_integrity_gate(self) -> None:
        """Verify drumless Intro blocks fast club dancing and 1:1 hand integrity gate catches melted wrist patches."""
        from barlock.audio.storyboard import build_cast_scene_clause

        calm_intro = build_cast_scene_clause("vip_cast_and_party", "hiphop", "vocal_performance", 1, section="Intro", drum_energy=0.04)
        self.assertNotIn("dancing", calm_intro.lower())
        self.assertIn("unhurried", calm_intro.lower())

        hyped_hook = build_cast_scene_clause("vip_cast_and_party", "hiphop", "vocal_performance", 1, section="Hook", drum_energy=0.65)
        self.assertIn("dancing", hyped_hook.lower())

        rapper = ArtistProfile(artist_id="ant", stage_name="@NT", trigger_token="antperson", genre="Hip-Hop & Rap", vocal_delivery="rap")
        intro_shot = ShotSpec(
            position=3,
            shot_id="cm07_03",
            kind=ShotKind.VOCAL_PERFORMANCE,
            backend=SynthBackend.WAN_S2V_14B,
            framing=FramingStyle.WAIST_UP,
            section="Intro",
            drum_energy=0.04,
            title="Calm Intro",
            camera_motion="Slow push-in",
            environment_prompt="garage Hellcat door",
            start_frame=0,
            end_frame=75,
            duration_frames=75,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
        )
        intro_prompt = compose_shot_prompt(rapper, intro_shot, film_look="gta6_vice")
        self.assertIn("calm composed intro vocals", intro_prompt.lower())

        # Verify v0.8 pipeline defaults: steady cruising taillights, billowing smoke, and Two-Stage 27B MoE + 512p LatentSync vocal backend
        from barlock.synthesis.keyframes import enforce_forward_vehicle_physics
        from barlock.synthesis.lipsync_v2v import PermissiveDWPoseFaceDetector

        cruise_p = enforce_forward_vehicle_physics("Matte-black Challenger Hellcat cruising down the dusk causeway")
        self.assertIn("never braking or flashing brake lights", cruise_p)

        det = PermissiveDWPoseFaceDetector(device="cpu")
        bb, lm106 = det(np.zeros((360, 640, 3), dtype=np.uint8))
        self.assertEqual(lm106.shape, (106, 2))
        self.assertEqual(len(bb), 4)

        v2v_shot = ShotSpec(
            position=5,
            shot_id="cm08_05",
            kind=ShotKind.VOCAL_PERFORMANCE,
            backend=SynthBackend.WAN_I2V_LATENTSYNC,
            framing=FramingStyle.WAIST_UP,
            section="Verse",
            drum_energy=0.72,
            title="Burnout Street Rap",
            camera_motion="Dynamic 35mm push-in",
            environment_prompt="billowing white burnout smoke behind him",
            start_frame=0,
            end_frame=75,
            duration_frames=75,
            start_sec=0.0,
            end_sec=3.0,
            duration_sec=3.0,
        )
        v2v_prompt = compose_shot_prompt(rapper, v2v_shot, film_look="gta6_vice")
        self.assertIn("upper-torso bounce", v2v_prompt.lower())
        self.assertIn("rap hand gestures", v2v_prompt.lower())


if __name__ == "__main__":
    unittest.main()
