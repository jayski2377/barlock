"""Unified command-line interface (`barlock`) for open-source creators & cloud operators."""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import uvicorn

from barlock.assembly.master import assemble_project_deliverables
from barlock.audio.align import load_or_transcribe_words
from barlock.audio.beat_director import build_beat_locked_timeline, select_peak_social_reels
from barlock.audio.stems import isolate_dry_lead_vocal, separate_song_stems
from barlock.audio.storyboard import load_external_scene_manifest
from barlock.identity.lora_trainer import prepare_disentangled_lora_dataset, train_flux_schnell_character_lora
from barlock.identity.vault import build_artist_vault
from barlock.models import ArtistProfile, ProjectManifest, WordSpan
from barlock.qa.inspector import ClipQualityInspector
from barlock.synthesis.engines import LocalGPUSynthWorker, SelfHealingRenderOrchestrator
from barlock.synthesis.keyframes import OpenSourceKeyframeGenerator


def cmd_analyze_song(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.vocals_stem and Path(args.vocals_stem).exists():
        dry_16k = str(out / "lead_dry_16k.wav")
        isolate_dry_lead_vocal(args.vocals_stem, dry_16k, str(out / "lead_dry_44k.wav"))
        stems = {
            "vocals": args.vocals_stem,
            "lead_dry": dry_16k,
            "drums": args.drums_stem or "",
            "bass": args.bass_stem or "",
        }
    else:
        stems = separate_song_stems(args.audio, str(out / "stems"))

    words = load_or_transcribe_words(stems["lead_dry"], transcript_json_path=args.transcript)
    summary = {
        "master_audio": str(Path(args.audio).resolve()),
        "stems": stems,
        "word_count": len(words),
        "phoneme_span_count": sum(len(w.phonemes) for w in words),
        "bilabial_closure_words": sum(1 for w in words if w.closes_lips),
        "words": [w.model_dump() for w in words],
    }
    (out / "audio_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved audio analysis ({len(words)} MMS_FA phoneme-aligned words) -> {out / 'audio_analysis.json'}")


def cmd_ingest_artist(args: argparse.Namespace) -> None:
    out = Path(args.out)
    photos = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp")
        for p in glob.glob(str(Path(args.photos) / ext))
    )
    cent_path, sig_path, sig = build_artist_vault(photos, str(out / "vault"))
    hat_colors = [c.strip().lower() for c in args.require_hat.split(",") if c.strip()] if args.require_hat else []
    artist = ArtistProfile(
        artist_id=args.artist_id,
        stage_name=args.name,
        trigger_token=f"{args.artist_id}person",
        genre=args.genre or "",
        culture_and_era=args.culture or "",
        wardrobe_notes=args.wardrobe or "",
        hair_or_headwear_notes=args.hair_notes or "",
        require_headwear=bool(hat_colors),
        allowed_headwear_colors=hat_colors,
        require_eyewear=bool(args.eyewear),
        eyewear_style=args.eyewear or "",
        has_jawline_beard=args.jawline_beard,
        facial_hair_notes=args.beard_notes or "",
        full_face_centroid_npy=cent_path,
        lower_face_signature_json=sig_path,
    )
    lora_meta = prepare_disentangled_lora_dataset(photos, artist, str(out / "lora_dataset"))
    if args.train_flux_lora:
        lora_out = str(out / "vault" / f"{args.artist_id}_flux_lora.safetensors")
        train_flux_schnell_character_lora(str(out / "lora_dataset"), lora_out, steps=args.lora_steps)
        artist.flux_lora_safetensors = lora_out
    (out / "artist_profile.json").write_text(artist.model_dump_json(indent=2), encoding="utf-8")
    print(f"Vault locked ({sig['photo_count']} photos, {lora_meta['prepared_count']} LoRA pairs) -> {out / 'artist_profile.json'}")


def cmd_plan_timeline(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    audio_info = json.loads(Path(args.audio_analysis).read_text(encoding="utf-8"))
    artist = ArtistProfile.model_validate_json(Path(args.artist_profile).read_text(encoding="utf-8"))
    co_artist = (
        ArtistProfile.model_validate_json(Path(args.co_artist_profile).read_text(encoding="utf-8"))
        if args.co_artist_profile and Path(args.co_artist_profile).exists()
        else None
    )
    words = [WordSpan(**w) for w in audio_info["words"]]
    ext_scenes = load_external_scene_manifest(args.scenes_json) if args.scenes_json else None

    accents_out = []
    bpm, total_frames, total_dur, shots = build_beat_locked_timeline(
        master_audio_path=audio_info["master_audio"],
        dry_vocal_path=audio_info["stems"]["lead_dry"],
        words=words,
        artist=artist,
        song_title=args.song_title,
        creative_brief=args.brief,
        genre=args.genre or artist.genre,
        culture_and_era=args.culture or artist.culture_and_era,
        film_look=args.film_look,
        cast_mode=args.cast_mode,
        co_artist=co_artist,
        choreography_mode=args.choreography_mode,
        choreography_video_path=args.choreography_video,
        vibe_driver_video_path=args.vibe_video,
        pacing_style=args.pacing,
        out_accents=accents_out,
        scene_concepts=ext_scenes,
        drums_path=audio_info["stems"].get("drums") or None,
        bass_path=audio_info["stems"].get("bass") or None,
        fps=args.fps,
    )
    reels = select_peak_social_reels(shots, fps=args.fps, count=4)
    manifest = ProjectManifest(
        project_id=args.project_id,
        song_title=args.song_title,
        produced_by=args.produced_by or "",
        logo_path=args.logo_path or "",
        genre=args.genre or artist.genre,
        culture_and_era=args.culture or artist.culture_and_era,
        film_look=args.film_look,
        creative_brief=args.brief,
        cast_mode=args.cast_mode,
        choreography_mode=args.choreography_mode,
        choreography_video_path=args.choreography_video,
        vibe_driver_video_path=args.vibe_video,
        beat_reactive_fx=not args.no_beat_fx,
        burn_kinetic_lyrics=args.burn_lyrics,
        fps=args.fps,
        total_frames=total_frames,
        total_duration_sec=total_dur,
        master_audio_path=audio_info["master_audio"],
        stems=audio_info["stems"],
        artist=artist,
        co_artist=co_artist,
        beat_events=accents_out,
        shots=shots,
        reels=reels,
    )
    mpath = out / "manifest.json"
    mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    perf_n = sum(1 for s in shots if s.kind.value == "vocal_performance")
    act_n = sum(1 for s in shots if s.kind.value == "artist_action")
    dance_n = sum(1 for s in shots if s.kind.value == "dance_choreography")
    duet_n = sum(1 for s in shots if s.kind.value == "duet_performance")
    print(
        f"Planned {len(shots)} beat-snapped shots "
        f"({perf_n} vocal, {act_n} artist-motion, {dance_n} dance, {duet_n} duet, {bpm} BPM, {len(reels)} reels) -> {mpath}"
    )


def cmd_render(args: argparse.Namespace) -> None:
    mpath = Path(args.project)
    pdir = mpath.parent
    manifest = ProjectManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
    inspector = ClipQualityInspector(manifest.artist, co_artist=manifest.co_artist)

    worker_url = args.worker_url or os.environ.get("BARLOCK_GPU_WORKER_URL", "").strip()
    local_worker = None if worker_url else LocalGPUSynthWorker(weights_root=args.weights_root, wan_repo=args.wan_repo)

    if not worker_url:
        kf_gen = OpenSourceKeyframeGenerator(manifest.artist, inspector, co_artist=manifest.co_artist)
        for s in manifest.shots:
            if not s.keyframe_path or not Path(s.keyframe_path).exists():
                kf_gen.generate_verified_keyframe(s, str(pdir / "keyframes" / f"{s.shot_id}.jpg"))
        kf_gen.unload()

    orch = SelfHealingRenderOrchestrator(
        artist=manifest.artist,
        inspector=inspector,
        dry_vocal_16k_path=manifest.stems["lead_dry"],
        local_worker=local_worker,
        remote_worker_url=worker_url or None,
        remote_api_key=os.environ.get("BARLOCK_WORKER_KEY", "").strip() or None,
        co_artist=manifest.co_artist,
        choreography_video_path=manifest.choreography_video_path,
        vibe_driver_video_path=manifest.vibe_driver_video_path,
    )
    for s in manifest.shots:
        if args.only_shot and s.shot_id != args.only_shot:
            continue
        out_mp4 = str(pdir / "clips" / f"{s.shot_id}.mp4")
        _, qa = orch.render_and_verify_shot(s, out_mp4)
        manifest.qa_report[s.shot_id] = qa
        mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        print(f"  [{'PASS' if qa.passed else 'FLAG'}] #{s.position:02d} {s.shot_id} face={qa.face_min_similarity:.2f} beard={qa.beard_continuity_score:.2f}")


def cmd_inspect_qa(args: argparse.Namespace) -> None:
    mpath = Path(args.project)
    manifest = ProjectManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
    inspector = ClipQualityInspector(
        manifest.artist,
        min_face_sim=args.min_face_sim,
        min_beard_score=args.min_beard_score,
        co_artist=manifest.co_artist,
    )
    passed, failed = 0, 0
    for s in manifest.shots:
        if not s.raw_clip_path or not Path(s.raw_clip_path).exists():
            continue
        qa = inspector.inspect_clip(s, s.raw_clip_path, manifest.stems.get("lead_dry"))
        manifest.qa_report[s.shot_id] = qa
        if qa.passed:
            passed += 1
        else:
            failed += 1
            print(f"  [FAIL] #{s.position:02d} ({s.shot_id}): {', '.join(qa.failure_reasons)}")
    mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    print(f"QA Inspection complete: {passed} passed, {failed} flagged.")


def cmd_assemble(args: argparse.Namespace) -> None:
    mpath = Path(args.project)
    manifest = ProjectManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
    res = assemble_project_deliverables(manifest, args.out)
    print("Assembled deliverables:", json.dumps(res, indent=2))


def cmd_studio(args: argparse.Namespace) -> None:
    uvicorn.run("barlock.server.saas_api:app", host=args.host, port=args.port, reload=False)


def main() -> None:
    p = argparse.ArgumentParser(prog="barlock", description="BarLock Open-Source Music Video Studio & Engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze-song")
    p_an.add_argument("--audio", required=True)
    p_an.add_argument("--vocals-stem", default="")
    p_an.add_argument("--drums-stem", default="")
    p_an.add_argument("--bass-stem", default="")
    p_an.add_argument("--transcript", default="")
    p_an.add_argument("--out", required=True)
    p_an.set_defaults(func=cmd_analyze_song)

    p_ig = sub.add_parser("ingest-artist")
    p_ig.add_argument("--photos", required=True)
    p_ig.add_argument("--artist-id", default="artist")
    p_ig.add_argument("--name", required=True)
    p_ig.add_argument("--genre", default="")
    p_ig.add_argument("--culture", default="")
    p_ig.add_argument("--wardrobe", default="")
    p_ig.add_argument("--hair-notes", default="")
    p_ig.add_argument("--require-hat", default="")
    p_ig.add_argument("--eyewear", default="")
    p_ig.add_argument("--jawline-beard", action="store_true")
    p_ig.add_argument("--beard-notes", default="")
    p_ig.add_argument("--train-flux-lora", action="store_true")
    p_ig.add_argument("--lora-steps", type=int, default=240)
    p_ig.add_argument("--out", required=True)
    p_ig.set_defaults(func=cmd_ingest_artist)

    p_pl = sub.add_parser("plan-timeline")
    p_pl.add_argument("--project-id", required=True)
    p_pl.add_argument("--song-title", required=True)
    p_pl.add_argument("--produced-by", default="")
    p_pl.add_argument("--logo-path", default="")
    p_pl.add_argument("--genre", default="")
    p_pl.add_argument("--culture", default="")
    p_pl.add_argument("--film-look", default="kodak_35mm")
    p_pl.add_argument("--cast-mode", default="auto")
    p_pl.add_argument("--choreography-mode", default="none")
    p_pl.add_argument("--choreography-video", default="")
    p_pl.add_argument("--vibe-video", default="")
    p_pl.add_argument("--pacing", default="chamuco_mix")
    p_pl.add_argument("--no-beat-fx", action="store_true")
    p_pl.add_argument("--co-artist-profile", default="")
    p_pl.add_argument("--burn-lyrics", action="store_true")
    p_pl.add_argument("--brief", default="")
    p_pl.add_argument("--scenes-json", default="")
    p_pl.add_argument("--audio-analysis", required=True)
    p_pl.add_argument("--artist-profile", required=True)
    p_pl.add_argument("--fps", type=int, default=25)
    p_pl.add_argument("--out", required=True)
    p_pl.set_defaults(func=cmd_plan_timeline)

    p_rn = sub.add_parser("render")
    p_rn.add_argument("--project", required=True)
    p_rn.add_argument("--worker-url", default="")
    p_rn.add_argument("--weights-root", default="/weights")
    p_rn.add_argument("--wan-repo", default="/opt/Wan2.2")
    p_rn.add_argument("--only-shot", default="")
    p_rn.set_defaults(func=cmd_render)

    p_qa = sub.add_parser("inspect-qa")
    p_qa.add_argument("--project", required=True)
    p_qa.add_argument("--min-face-sim", type=float, default=0.72)
    p_qa.add_argument("--min-beard-score", type=float, default=0.72)
    p_qa.set_defaults(func=cmd_inspect_qa)

    p_as = sub.add_parser("assemble")
    p_as.add_argument("--project", required=True)
    p_as.add_argument("--out", required=True)
    p_as.set_defaults(func=cmd_assemble)

    p_st = sub.add_parser("studio")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8795)
    p_st.set_defaults(func=cmd_studio)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
