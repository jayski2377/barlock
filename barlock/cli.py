"""Unified command-line interface (`barlock`) for open-source creators & cloud operators."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import uvicorn

from barlock.assembly.master import assemble_project_deliverables
from barlock.audio.align import load_or_transcribe_words
from barlock.audio.beat_director import build_beat_locked_timeline
from barlock.audio.stems import isolate_dry_lead_vocal, separate_song_stems
from barlock.identity.lora_trainer import prepare_disentangled_lora_dataset
from barlock.identity.vault import build_artist_vault
from barlock.models import ArtistProfile, ProjectManifest
from barlock.qa.inspector import ClipQualityInspector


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
        "bilabial_closure_words": sum(1 for w in words if w.closes_lips),
        "words": [w.model_dump() for w in words],
    }
    (out / "audio_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved audio analysis ({len(words)} syllable-tightened words) -> {out / 'audio_analysis.json'}")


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
    (out / "artist_profile.json").write_text(artist.model_dump_json(indent=2), encoding="utf-8")
    print(f"Vault locked ({sig['photo_count']} photos, {lora_meta['prepared_count']} LoRA pairs) -> {out / 'artist_profile.json'}")


def cmd_plan_timeline(args: argparse.Namespace) -> None:
    out = Path(args.out)
    audio_info = json.loads(Path(args.audio_analysis).read_text(encoding="utf-8"))
    artist = ArtistProfile.model_validate_json(Path(args.artist_profile).read_text(encoding="utf-8"))
    from barlock.models import WordSpan

    words = [WordSpan(**w) for w in audio_info["words"]]
    bpm, total_frames, total_dur, shots = build_beat_locked_timeline(
        master_audio_path=audio_info["master_audio"],
        dry_vocal_path=audio_info["stems"]["lead_dry"],
        words=words,
        artist=artist,
        drums_path=audio_info["stems"].get("drums") or None,
        bass_path=audio_info["stems"].get("bass") or None,
        fps=args.fps,
    )
    manifest = ProjectManifest(
        project_id=args.project_id,
        song_title=args.song_title,
        produced_by=args.produced_by or "",
        fps=args.fps,
        total_frames=total_frames,
        total_duration_sec=total_dur,
        master_audio_path=audio_info["master_audio"],
        stems=audio_info["stems"],
        artist=artist,
        shots=shots,
    )
    mpath = out / "manifest.json"
    mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    perf_n = sum(1 for s in shots if s.kind.value == "vocal_performance")
    print(f"Planned {len(shots)} beat-snapped shots ({perf_n} vocal, {len(shots)-perf_n} action, {bpm} BPM, {total_frames} exact frames) -> {mpath}")


def cmd_inspect_qa(args: argparse.Namespace) -> None:
    mpath = Path(args.project)
    manifest = ProjectManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
    inspector = ClipQualityInspector(manifest.artist, min_face_sim=args.min_face_sim, min_beard_score=args.min_beard_score)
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
    p_ig.add_argument("--require-hat", default="")
    p_ig.add_argument("--eyewear", default="")
    p_ig.add_argument("--jawline-beard", action="store_true")
    p_ig.add_argument("--beard-notes", default="")
    p_ig.add_argument("--out", required=True)
    p_ig.set_defaults(func=cmd_ingest_artist)

    p_pl = sub.add_parser("plan-timeline")
    p_pl.add_argument("--project-id", required=True)
    p_pl.add_argument("--song-title", required=True)
    p_pl.add_argument("--produced-by", default="")
    p_pl.add_argument("--audio-analysis", required=True)
    p_pl.add_argument("--artist-profile", required=True)
    p_pl.add_argument("--fps", type=int, default=25)
    p_pl.add_argument("--out", required=True)
    p_pl.set_defaults(func=cmd_plan_timeline)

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
