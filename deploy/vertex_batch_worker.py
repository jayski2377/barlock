"""Sharded & Dynamic Work-Stealing Cloud GPU Batch Worker (`deploy/vertex_batch_worker.py`) for Vertex AI `NVIDIA_TESLA_A100` / `NVIDIA_L4`.

Runs natively on Google Cloud Vertex AI Custom Jobs (using `$0` cash via included Google Cloud credit,
and auto-terminating the GPU node the instant the job completes so zero idle compute ever accrues):
1. Supports `VOCAL_PERFORMANCE` (with real-human `AAPose` `pose_video` motion driving), `ARTIST_ACTION` and
   `CINEMA_ACTION` (via native 720p 24fps `Wan2.2-TI2V-5B` / `Wan2.2-I2V-A14B`), `DANCE_CHOREOGRAPHY`, and `DUET_PERFORMANCE`.
2. Deduplicates shared `models_t5_umt5-xxl-enc-bf16.pth` (`11.4 GB`) across `Wan2.2-TI2V-5B` and `Wan2.2-S2V-14B` via symlinks,
   and groups renders into Wave A (Action/Lifestyle) -> Wave B (Vocal/Dance) so heavy DiTs load only ONCE per worker!
3. Supports `--job-id` + `--assemble-when-done` for serverless end-to-end fulfillment of `barlockstudio.web.app` uploads.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import List, Optional

# Self-check torch + torchvision + torchaudio shared-library ABI before importing diffusion/vision modules
_abi = subprocess.run(
    [sys.executable, "-c", "import torch, torchvision, torchaudio; print(torch.__version__, torchvision.__version__, torchaudio.__version__)"],
    capture_output=True,
    text=True,
)
if _abi.returncode != 0:
    print("[Worker] Aligning torchvision/torchaudio wheels with installed torch...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "torchvision", "torchaudio"])
else:
    print(f"[Worker] PyTorch ABI verified: {_abi.stdout.strip()}", flush=True)

from google.cloud import storage
from huggingface_hub import snapshot_download

from barlock.assembly.master import assemble_project_deliverables
from barlock.identity.lora_trainer import train_flux_schnell_character_lora
from barlock.models import ProjectManifest, QAResult, ShotKind, ShotSpec
from barlock.qa.inspector import ClipQualityInspector
from barlock.synthesis.engines import LocalGPUSynthWorker, SelfHealingRenderOrchestrator
from barlock.synthesis.keyframes import OpenSourceKeyframeGenerator
from barlock.synthesis.motion_library import ensure_dwpose_onnx


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    assert uri.startswith("gs://"), f"Invalid GCS URI: {uri}"
    rest = uri[5:].strip("/")
    bucket, _, prefix = rest.partition("/")
    return bucket, prefix


def download_prefix(bucket: storage.Bucket, prefix: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    for blob in bucket.list_blobs(prefix=prefix.rstrip("/") + "/"):
        rel = blob.name[len(prefix.rstrip("/")) + 1 :]
        if not rel or rel.endswith("/"):
            continue
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(dst))


def upload_directory(bucket: storage.Bucket, local_dir: Path, gcs_prefix: str) -> None:
    for p in local_dir.rglob("*"):
        if p.is_file() and "_segments_cache" not in p.parts:
            rel = p.relative_to(local_dir).as_posix()
            bucket.blob(f"{gcs_prefix.rstrip('/')}/{rel}").upload_from_filename(str(p))


def upload_file(bucket: storage.Bucket, local_path: Path, gcs_key: str) -> None:
    blob = bucket.blob(gcs_key)
    blob.upload_from_filename(str(local_path))


def update_gcs_job_status(bucket: storage.Bucket, job_id: str, **updates: object) -> None:
    if not job_id:
        return
    try:
        blob = bucket.blob(f"jobs/{job_id}.json")
        cur = json.loads(blob.download_as_text(encoding="utf-8")) if blob.exists() else {"job_id": job_id}
        cur.update(updates)
        cur["updated_at"] = int(time.time())
        blob.upload_from_string(json.dumps(cur, indent=2), content_type="application/json")
    except Exception:
        pass


def try_acquire_gcs_lock(bucket: storage.Bucket, lock_key: str, worker_id: str, ttl_sec: float = 1320.0) -> Optional[storage.Blob]:
    blob = bucket.blob(lock_key)
    payload = json.dumps({"worker": worker_id, "ts": time.time()})
    for attempt in range(2):
        try:
            blob.upload_from_string(payload, content_type="application/json", if_generation_match=0)
            return blob
        except Exception:
            try:
                if not blob.exists():
                    time.sleep(0.6)
                    continue
                blob.reload()
                if blob.updated and (time.time() - blob.updated.timestamp()) > ttl_sec:
                    blob.delete()
                    blob.upload_from_string(payload, content_type="application/json", if_generation_match=0)
                    return blob
                return None
            except Exception:
                if attempt == 0:
                    time.sleep(0.6)
    return None


def release_gcs_lock(blob: Optional[storage.Blob]) -> None:
    if blob is None:
        return
    try:
        blob.delete()
    except Exception:
        pass


def _link_shared_t5(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for rel_name in ("models_t5_umt5-xxl-enc-bf16.pth", "google"):
        s_p = src_dir / rel_name
        d_p = dst_dir / rel_name
        if s_p.exists() and not d_p.exists():
            try:
                os.symlink(str(s_p.resolve()), str(d_p))
            except Exception:
                pass


def ensure_wan_i2v_weights(weights_root: Path) -> Path:
    ckpt_dir = weights_root / "Wan2.2-I2V-A14B"
    marker = ckpt_dir / "Wan2.1_VAE.pth"
    if marker.exists():
        return ckpt_dir
    s2v_dir = weights_root / "Wan2.2-S2V-14B"
    ti2v_dir = weights_root / "Wan2.2-TI2V-5B"
    donor = s2v_dir if (s2v_dir / "models_t5_umt5-xxl-enc-bf16.pth").exists() else (ti2v_dir if (ti2v_dir / "models_t5_umt5-xxl-enc-bf16.pth").exists() else None)
    ignore = ["assets/*", "examples/*"]
    if donor is not None:
        ignore.extend(["models_t5_umt5-xxl-enc-bf16.pth", "google/*"])
    print(f"[Weights] Downloading Wan-AI/Wan2.2-I2V-A14B (27B MoE, shared_t5={donor is not None})...", flush=True)
    t0 = time.time()
    snapshot_download(repo_id="Wan-AI/Wan2.2-I2V-A14B", local_dir=str(ckpt_dir), ignore_patterns=ignore)
    if donor is not None:
        _link_shared_t5(donor, ckpt_dir)
    print(f"[Weights] Wan2.2-I2V-A14B ready in {time.time() - t0:.1f}s", flush=True)
    return ckpt_dir


def ensure_wan_ti2v_weights(weights_root: Path) -> Path:
    ckpt_dir = weights_root / "Wan2.2-TI2V-5B"
    marker = ckpt_dir / "Wan2.2_VAE.pth"
    if marker.exists():
        return ckpt_dir
    s2v_dir = weights_root / "Wan2.2-S2V-14B"
    has_shared_t5 = (s2v_dir / "models_t5_umt5-xxl-enc-bf16.pth").exists()
    ignore = ["assets/*", "examples/*"]
    if has_shared_t5:
        ignore.extend(["models_t5_umt5-xxl-enc-bf16.pth", "google/*"])
    print(f"[Weights] Downloading Wan-AI/Wan2.2-TI2V-5B (shared_t5={has_shared_t5})...", flush=True)
    t0 = time.time()
    snapshot_download(repo_id="Wan-AI/Wan2.2-TI2V-5B", local_dir=str(ckpt_dir), ignore_patterns=ignore)
    if has_shared_t5:
        _link_shared_t5(s2v_dir, ckpt_dir)
    print(f"[Weights] Wan2.2-TI2V-5B ready in {time.time() - t0:.1f}s", flush=True)
    return ckpt_dir


def ensure_wan_s2v_weights(weights_root: Path) -> Path:
    ckpt_dir = weights_root / "Wan2.2-S2V-14B"
    marker = ckpt_dir / "Wan2.1_VAE.pth"
    if marker.exists():
        return ckpt_dir
    ti2v_dir = weights_root / "Wan2.2-TI2V-5B"
    has_shared_t5 = (ti2v_dir / "models_t5_umt5-xxl-enc-bf16.pth").exists()
    ignore = ["assets/*"]
    if has_shared_t5:
        ignore.extend(["models_t5_umt5-xxl-enc-bf16.pth", "google/*"])
    print(f"[Weights] Downloading Wan-AI/Wan2.2-S2V-14B (shared_t5={has_shared_t5})...", flush=True)
    t0 = time.time()
    snapshot_download(repo_id="Wan-AI/Wan2.2-S2V-14B", local_dir=str(ckpt_dir), ignore_patterns=ignore)
    if has_shared_t5:
        _link_shared_t5(ti2v_dir, ckpt_dir)
    print(f"[Weights] Wan2.2-S2V-14B ready in {time.time() - t0:.1f}s", flush=True)
    return ckpt_dir


def _estimate_manifest_bpm(manifest: ProjectManifest) -> float:
    downbeats = [e.time_sec for e in manifest.beat_events if e.kind == "downbeat"]
    if len(downbeats) >= 3:
        diffs = [downbeats[i + 1] - downbeats[i] for i in range(len(downbeats) - 1) if 1.0 <= (downbeats[i + 1] - downbeats[i]) <= 4.5]
        if diffs:
            bar_sec = sorted(diffs)[len(diffs) // 2]
            return round(240.0 / bar_sec, 2)
    return 120.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcs-project-uri", required=True)
    ap.add_argument("--mode", choices=["lora-and-test", "render-shard", "render-pool", "keyframes-only"], required=True)
    ap.add_argument("--only-shots", default="")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--lora-steps", type=int, default=200)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--job-id", default="")
    ap.add_argument("--assemble-when-done", action="store_true")
    ap.add_argument("--weights-root", default="/weights")
    ap.add_argument("--wan-repo", default="/opt/Wan2.2")
    ap.add_argument("--regen-keyframes", action="store_true", help="Force regenerating keyframes even if already in GCS")
    args = ap.parse_args()

    import torch

    worker_tag = f"s{args.shard_idx:02d}of{args.num_shards:02d}"
    print(
        f"[Worker {worker_tag}] Starting mode={args.mode} "
        f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        flush=True,
    )

    b_name, prefix = parse_gcs_uri(args.gcs_project_uri)
    client = storage.Client()
    bucket = client.bucket(b_name)

    work = Path("/tmp/barlock_job")
    weights_root = Path(args.weights_root)
    weights_root.mkdir(parents=True, exist_ok=True)

    for sub in ("vault", "vault_co", "anchors", "stems", "inputs"):
        download_prefix(bucket, f"{prefix}/{sub}", work / sub)
    bucket.blob(f"{prefix}/manifest_cloud.json").download_to_filename(str(work / "manifest.json"))

    manifest = ProjectManifest.model_validate_json((work / "manifest.json").read_text(encoding="utf-8"))
    if (work / "vault" / "auraface_centroid.npy").exists():
        manifest.artist.full_face_centroid_npy = str(work / "vault" / "auraface_centroid.npy")
    if (work / "vault" / "lower_face_signature.json").exists():
        manifest.artist.lower_face_signature_json = str(work / "vault" / "lower_face_signature.json")
    manifest.stems["lead_dry"] = str(work / "stems" / "lead_dry_16k.wav")

    if manifest.co_artist is not None:
        if (work / "vault_co" / "auraface_centroid.npy").exists():
            manifest.co_artist.full_face_centroid_npy = str(work / "vault_co" / "auraface_centroid.npy")
        if (work / "vault_co" / "lower_face_signature.json").exists():
            manifest.co_artist.lower_face_signature_json = str(work / "vault_co" / "lower_face_signature.json")

    for prof in (manifest.artist, manifest.co_artist):
        if prof is None:
            continue
        for lk in prof.wardrobe_looks:
            resolved = []
            for p in lk.anchor_paths:
                bn = str(p).replace("\\", "/").rsplit("/", 1)[-1]
                for cand in (work / "anchors" / bn, work / "inputs" / "photos" / bn, work / "inputs" / "co_photos" / bn):
                    if cand.exists():
                        resolved.append(str(cand))
                        break
            lk.anchor_paths = resolved

    for attr_name in ("master_audio_path", "choreography_video_path", "vibe_driver_video_path"):
        val = getattr(manifest, attr_name, "")
        if val:
            bn = str(val).replace("\\", "/").rsplit("/", 1)[-1]
            cand = work / "inputs" / bn
            if cand.exists():
                setattr(manifest, attr_name, str(cand))

    inspector = ClipQualityInspector(manifest.artist, min_face_sim=0.65, min_beard_score=0.72, min_lip_corr=0.14, co_artist=manifest.co_artist)
    ensure_dwpose_onnx(allow_download=True)

    total_n = len(manifest.shots)
    only_set = {x.strip() for x in args.only_shots.split(",") if x.strip()}
    if only_set:
        ordered_shots = [s for s in manifest.shots if s.shot_id in only_set]
    elif args.mode == "render-shard":
        ordered_shots = [s for idx, s in enumerate(manifest.shots) if (idx % args.num_shards) == args.shard_idx]
    else:
        start_i = (args.shard_idx * max(1, total_n // max(1, args.num_shards))) % total_n
        ordered_shots = [manifest.shots[(start_i + off) % total_n] for off in range(total_n)]

    if not ordered_shots:
        print(f"[Worker {worker_tag}] No shots assigned; exiting cleanly.", flush=True)
        return

    lora_rel = f"vault/{manifest.artist.artist_id}_flux_lora.safetensors"
    lora_local = work / lora_rel
    lora_blob = bucket.blob(f"{prefix}/{lora_rel}")
    if lora_blob.exists():
        lora_local.parent.mkdir(parents=True, exist_ok=True)
        lora_blob.download_to_filename(str(lora_local))
        manifest.artist.flux_lora_safetensors = str(lora_local)
    elif args.mode in ("lora-and-test", "keyframes-only") and args.lora_steps > 0:
        update_gcs_job_status(bucket, args.job_id, progress=75, stage="Training FLUX.1-schnell Artist Character Model on Cloud GPU")
        download_prefix(bucket, f"{prefix}/lora_dataset", work / "lora_dataset")
        if (work / "lora_dataset" / "images").exists() and list((work / "lora_dataset" / "images").glob("*.jpg")):
            print(f"[LoRA] Training FLUX.1-schnell Character LoRA ({max(args.lora_steps, 420)} steps, rank=32)...", flush=True)
            train_flux_schnell_character_lora(
                dataset_dir=str(work / "lora_dataset"),
                output_safetensors_path=str(lora_local),
                model_id_or_path="unsloth/FLUX.1-schnell",
                steps=max(args.lora_steps, 420),
                rank=32,
            )
            upload_file(bucket, lora_local, f"{prefix}/{lora_rel}")
            manifest.artist.flux_lora_safetensors = str(lora_local)

    # Phase 1: Generate all missing full-scene action keyframes BEFORE loading heavy video DiTs
    kf_dir = work / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    existing_kfs = {Path(b.name).stem for b in bucket.list_blobs(prefix=f"{prefix}/keyframes/") if b.name.endswith(".jpg")}
    kf_gen: Optional[OpenSourceKeyframeGenerator] = None
    try:
        for s in ordered_shots:
            if not args.regen_keyframes and s.shot_id in existing_kfs:
                continue
            kf_blob_key = f"{prefix}/keyframes/{s.shot_id}.jpg"
            if not args.regen_keyframes and bucket.blob(kf_blob_key).exists():
                continue
            kf_lock = None
            if not only_set:
                kf_lock = try_acquire_gcs_lock(bucket, f"{prefix}/locks/kf_{s.shot_id}.lock", worker_tag, ttl_sec=300.0)
                if kf_lock is None:
                    continue
            try:
                if kf_gen is None:
                    kf_gen = OpenSourceKeyframeGenerator(
                        artist=manifest.artist,
                        inspector=inspector,
                        model_id_or_path="unsloth/FLUX.1-schnell",
                        max_seeds=8,
                        co_artist=manifest.co_artist,
                        film_look=manifest.film_look,
                        allow_head_paste=False,
                        inference_steps=8,
                    )
                kf_local = kf_dir / f"{s.shot_id}.jpg"
                t_kf = time.time()
                meta = kf_gen.generate_verified_keyframe(s, str(kf_local))
                upload_file(bucket, kf_local, kf_blob_key)
                existing_kfs.add(s.shot_id)
                update_gcs_job_status(
                    bucket,
                    args.job_id,
                    progress=min(84, 76 + int(8 * len(existing_kfs) / max(1, total_n))),
                    stage=f"Generated verified full-scene starting frame {len(existing_kfs)}/{total_n}",
                )
                print(
                    f"[Keyframe {worker_tag}] #{s.position:02d} {s.shot_id} ({s.kind.value}, mode={meta.get('mode')}) "
                    f"passed={meta.get('passed')} face={meta.get('face_sim', 1.0)} beard={meta.get('beard_score', 1.0)} ({time.time()-t_kf:.1f}s)",
                    flush=True,
                )
            finally:
                release_gcs_lock(kf_lock)
    finally:
        if kf_gen is not None:
            kf_gen.unload()
            kf_gen = None

    if args.mode == "keyframes-only":
        print(f"[Worker {worker_tag}] Keyframes-only mode complete!", flush=True)
        return

    # Phase 2: Download required Wan2.2 engines (deduplicating 11.4GB T5-XXL via symlinks) & render in engine-grouped waves!
    action_kinds = {ShotKind.CINEMA_ACTION}
    need_action = any(s.kind in action_kinds for s in ordered_shots)
    need_i2v_ls = any(s.backend.value == "wan2.2-i2v-a14b+latentsync-1.6" for s in ordered_shots)
    need_s2v = any((s.kind not in action_kinds) and (s.backend.value != "wan2.2-i2v-a14b+latentsync-1.6") for s in ordered_shots)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 24.0
    want_i2v_moe = vram_gb >= 36.0 and (
        need_i2v_ls or (need_action and any(s.backend.value == "wan2.2-i2v-a14b" for s in ordered_shots if s.kind in action_kinds))
    )
    if need_s2v:
        ensure_wan_s2v_weights(weights_root)
    if want_i2v_moe:
        ensure_wan_i2v_weights(weights_root)
        if need_action:
            ensure_wan_ti2v_weights(weights_root)
    elif need_action or need_i2v_ls:
        ensure_wan_ti2v_weights(weights_root)
    if need_i2v_ls:
        from barlock.synthesis.lipsync_v2v import ensure_latentsync_ready

        ensure_latentsync_ready(weights_root)

    # Group Wave A (TI2V Action & Artist Lifestyle) -> Wave B (S2V Vocal, Vibe, Dance & Duet) so each DiT loads once!
    wave_ordered: List[ShotSpec] = (
        [s for s in ordered_shots if s.kind in action_kinds]
        + [s for s in ordered_shots if s.kind not in action_kinds]
    )

    song_bpm = _estimate_manifest_bpm(manifest)
    synth = LocalGPUSynthWorker(
        weights_root=str(weights_root),
        wan_repo=args.wan_repo,
        use_lightx2v_4step=False,
        enable_neural_upscale=False,
        sampling_steps_s2v=16,
        film_look=manifest.film_look,
    )
    orch = SelfHealingRenderOrchestrator(
        artist=manifest.artist,
        inspector=inspector,
        dry_vocal_16k_path=manifest.stems["lead_dry"],
        local_worker=synth,
        max_attempts=args.max_attempts,
        co_artist=manifest.co_artist,
        choreography_video_path=manifest.choreography_video_path,
        vibe_driver_video_path=manifest.vibe_driver_video_path,
        song_bpm=song_bpm,
    )

    clips_dir = work / "clips"
    qa_dir = work / "qa"
    clips_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    passes = 1 if (only_set or args.mode == "render-shard") else 24
    for _sweep in range(passes):
        done_clips = {Path(b.name).stem for b in bucket.list_blobs(prefix=f"{prefix}/clips/") if b.name.endswith(".mp4")}
        if not only_set and len(done_clips) >= total_n:
            break

        for s in wave_ordered:
            if not only_set and s.shot_id in done_clips:
                continue
            clip_gcs_key = f"{prefix}/clips/{s.shot_id}.mp4"
            qa_gcs_key = f"{prefix}/qa/{s.shot_id}.json"
            if not only_set and bucket.blob(clip_gcs_key).exists() and bucket.blob(qa_gcs_key).exists():
                done_clips.add(s.shot_id)
                continue

            kf_blob_key = f"{prefix}/keyframes/{s.shot_id}.jpg"
            kf_local = kf_dir / f"{s.shot_id}.jpg"
            if not kf_local.exists():
                kf_b = bucket.blob(kf_blob_key)
                if not kf_b.exists():
                    continue
                kf_b.download_to_filename(str(kf_local))
            s.keyframe_path = str(kf_local)

            clip_lock = None
            if not only_set:
                clip_lock = try_acquire_gcs_lock(bucket, f"{prefix}/locks/clip_{s.shot_id}.lock", worker_tag, ttl_sec=1320.0)
                if clip_lock is None:
                    continue

            t_clip = time.time()
            out_mp4 = clips_dir / f"{s.shot_id}.mp4"
            try:
                print(f"[Claim {worker_tag}] Rendering #{s.position:02d} {s.shot_id} ({s.kind.value}, {s.duration_sec:.2f}s)...", flush=True)
                _, qa = orch.render_and_verify_shot(s, str(out_mp4))
                qa_p = qa_dir / f"{s.shot_id}.json"
                qa_p.write_text(qa.model_dump_json(indent=2), encoding="utf-8")

                upload_file(bucket, out_mp4, clip_gcs_key)
                upload_file(bucket, qa_p, qa_gcs_key)
                if out_mp4.exists() and not args.assemble_when_done:
                    out_mp4.unlink()
                done_clips.add(s.shot_id)
                update_gcs_job_status(
                    bucket,
                    args.job_id,
                    progress=min(97, 84 + int(13 * len(done_clips) / max(1, total_n))),
                    stage=f"Rendered & 3-Gate verified clip {len(done_clips)}/{total_n} ({s.shot_id})",
                )
                print(
                    f"[Rendered {worker_tag}] #{s.position:02d} {s.shot_id} ({s.kind.value}) passed={qa.passed} "
                    f"face={qa.face_min_similarity:.3f} beard={qa.beard_continuity_score:.3f} "
                    f"motion={qa.scene_motion_score:.3f} lip={qa.lip_vocal_correlation:.3f} ({time.time()-t_clip:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[Error {worker_tag}] Shot {s.shot_id} failed: {exc}\n{traceback.format_exc()[-600:]}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            finally:
                release_gcs_lock(clip_lock)

        if passes > 1:
            time.sleep(6)

    if args.assemble_when_done:
        asm_lock = try_acquire_gcs_lock(bucket, f"{prefix}/locks/final_assemble.lock", worker_tag, ttl_sec=900.0)
        if asm_lock is not None:
            try:
                done_now = {Path(b.name).stem for b in bucket.list_blobs(prefix=f"{prefix}/clips/") if b.name.endswith(".mp4")}
                if len(done_now) >= total_n and manifest.master_audio_path and Path(manifest.master_audio_path).exists():
                    update_gcs_job_status(bucket, args.job_id, progress=98, stage="Applying 35mm film grade, beat-reactive polish, 9:16 reels & Spotify Canvas")
                    download_prefix(bucket, f"{prefix}/clips", clips_dir)
                    download_prefix(bucket, f"{prefix}/qa", qa_dir)
                    for s in manifest.shots:
                        s.raw_clip_path = str(clips_dir / f"{s.shot_id}.mp4")
                        qp = qa_dir / f"{s.shot_id}.json"
                        if qp.exists():
                            manifest.qa_report[s.shot_id] = QAResult.model_validate_json(qp.read_text(encoding="utf-8"))
                    out_dir = work / "out"
                    outputs = assemble_project_deliverables(manifest, str(out_dir), keep_work_cache=False)
                    upload_directory(bucket, out_dir, f"{prefix}/out")
                    upload_file(bucket, work / "manifest.json", f"{prefix}/manifest_done.json")
                    update_gcs_job_status(
                        bucket,
                        args.job_id,
                        status="completed",
                        progress=100,
                        stage=(
                            "15s Chorus Hook Preview ready! Get Full 1080p Track ($19) below."
                            if manifest.is_hook_preview
                            else "Complete! Master video, 4 vertical reels, Spotify Canvas, XML, and review board ready."
                        ),
                        outputs={
                            "clean_master": f"/projects/{manifest.project_id}/out/{Path(str(outputs['clean_master'])).name}",
                            "approval_dashboard": f"/projects/{manifest.project_id}/out/approval_dashboard.html",
                            "spotify_canvas": f"/projects/{manifest.project_id}/out/SPOTIFY_CANVAS_9x16.mp4",
                        },
                    )
            finally:
                release_gcs_lock(asm_lock)

    print(f"[Worker {worker_tag}] Finished cleanly!", flush=True)


if __name__ == "__main__":
    main()
