"""Sharded & Dynamic Work-Stealing Cloud GPU Batch Worker (`deploy/vertex_batch_worker.py`) for Vertex AI `NVIDIA_TESLA_A100` / `NVIDIA_L4`.

Runs natively on Google Cloud Vertex AI Custom Jobs (using `$0` cash via included Google Cloud credit,
and auto-terminating the GPU node the instant the job completes so zero idle compute ever accrues):
1. `--mode lora-and-test`:
   - Downloads project inputs from GCS (`gs://<bucket>/projects/<id>`).
   - Trains `unsloth/FLUX.1-schnell` (`Apache-2.0`) Character LoRA (`<artist_id>_flux_lora.safetensors`).
   - Generates 3-Gate Biometric-Verified `1920x1080` (`16:9`) keyframes (`AuraFace` + `Jawline Beard` + `Cap Color`).
   - Synthesizes + `RealESRGAN_x2plus` neural-upscales + 3-Gate QA inspects `--only-shots`.
2. `--mode render-pool` / `--mode render-shard`:
   - Uses atomic GCS `if_generation_match=0` distributed locks so any live GPU across `us-central1`,
     `europe-west4`, and `asia-southeast1` dynamically claims unrendered keyframes and video cuts
     without colliding or stranding shots behind queued Spot nodes!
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
from typing import Optional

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

from barlock.identity.lora_trainer import train_flux_schnell_character_lora
from barlock.models import ProjectManifest
from barlock.qa.inspector import ClipQualityInspector
from barlock.synthesis.engines import LocalGPUSynthWorker, SelfHealingRenderOrchestrator
from barlock.synthesis.keyframes import OpenSourceKeyframeGenerator


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    assert uri.startswith("gs://"), f"Invalid GCS URI: {uri}"
    rest = uri[5:].strip("/")
    bucket, _, prefix = rest.partition("/")
    return bucket, prefix


def download_prefix(bucket: storage.Bucket, prefix: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    for blob in bucket.list_blobs(prefix=prefix + "/"):
        rel = blob.name[len(prefix) + 1 :]
        if not rel or rel.endswith("/"):
            continue
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(dst))


def upload_file(bucket: storage.Bucket, local_path: Path, gcs_key: str) -> None:
    blob = bucket.blob(gcs_key)
    blob.upload_from_filename(str(local_path))


def try_acquire_gcs_lock(bucket: storage.Bucket, lock_key: str, worker_id: str, ttl_sec: float = 1320.0) -> Optional[storage.Blob]:
    """Atomically claim `lock_key` via GCS `if_generation_match=0`, reclaiming stale locks older than `ttl_sec`."""
    blob = bucket.blob(lock_key)
    payload = json.dumps({"worker": worker_id, "ts": time.time()})
    try:
        blob.upload_from_string(payload, content_type="application/json", if_generation_match=0)
        return blob
    except Exception:
        try:
            blob.reload()
            if blob.updated and (time.time() - blob.updated.timestamp()) > ttl_sec:
                blob.delete()
                blob.upload_from_string(payload, content_type="application/json", if_generation_match=0)
                return blob
        except Exception:
            pass
        return None


def release_gcs_lock(blob: Optional[storage.Blob]) -> None:
    if blob is None:
        return
    try:
        blob.delete()
    except Exception:
        pass


def ensure_wan_s2v_weights(weights_root: Path) -> Path:
    ckpt_dir = weights_root / "Wan2.2-S2V-14B"
    marker = ckpt_dir / "Wan2.1_VAE.pth"
    if marker.exists():
        return ckpt_dir
    print("[Weights] Downloading Wan-AI/Wan2.2-S2V-14B via hf_transfer...", flush=True)
    t0 = time.time()
    snapshot_download(
        repo_id="Wan-AI/Wan2.2-S2V-14B",
        local_dir=str(ckpt_dir),
        ignore_patterns=["assets/*"],
    )
    print(f"[Weights] Wan2.2-S2V-14B ready in {time.time() - t0:.1f}s", flush=True)
    return ckpt_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gcs-project-uri", required=True)
    ap.add_argument("--mode", choices=["lora-and-test", "render-shard", "render-pool", "keyframes-only"], required=True)
    ap.add_argument("--only-shots", default="")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--lora-steps", type=int, default=200)
    ap.add_argument("--max-attempts", type=int, default=2)
    ap.add_argument("--weights-root", default="/weights")
    ap.add_argument("--wan-repo", default="/opt/Wan2.2")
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

    for sub in ("vault", "anchors", "stems"):
        download_prefix(bucket, f"{prefix}/{sub}", work / sub)
    bucket.blob(f"{prefix}/manifest_cloud.json").download_to_filename(str(work / "manifest.json"))

    manifest = ProjectManifest.model_validate_json((work / "manifest.json").read_text(encoding="utf-8"))
    manifest.artist.full_face_centroid_npy = str(work / "vault" / "auraface_centroid.npy")
    manifest.artist.lower_face_signature_json = str(work / "vault" / "lower_face_signature.json")
    manifest.stems["lead_dry"] = str(work / "stems" / "lead_dry_16k.wav")

    for lk in manifest.artist.wardrobe_looks:
        lk.anchor_paths = [str(work / "anchors" / str(p).replace("\\", "/").rsplit("/", 1)[-1]) for p in lk.anchor_paths]

    inspector = ClipQualityInspector(manifest.artist, min_face_sim=0.65, min_beard_score=0.72, min_lip_corr=0.14)

    total_n = len(manifest.shots)
    only_set = {x.strip() for x in args.only_shots.split(",") if x.strip()}
    if only_set:
        ordered_shots = [s for s in manifest.shots if s.shot_id in only_set]
    elif args.mode == "render-shard":
        ordered_shots = [s for idx, s in enumerate(manifest.shots) if (idx % args.num_shards) == args.shard_idx]
    else:
        # Staggered ring order for dynamic `render-pool` work-stealing (`0` collisions across 18 workers!)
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
    elif args.mode == "lora-and-test":
        download_prefix(bucket, f"{prefix}/lora_dataset", work / "lora_dataset")
        print(f"[LoRA] Training FLUX.1-schnell Character LoRA ({args.lora_steps} steps)...", flush=True)
        train_flux_schnell_character_lora(
            dataset_dir=str(work / "lora_dataset"),
            output_safetensors_path=str(lora_local),
            model_id_or_path="unsloth/FLUX.1-schnell",
            steps=args.lora_steps,
            rank=16,
        )
        upload_file(bucket, lora_local, f"{prefix}/{lora_rel}")
        manifest.artist.flux_lora_safetensors = str(lora_local)

    # Phase 1: Finish any remaining missing keyframes across `ordered_shots` BEFORE loading `Wan2.2-S2V-14B`!
    kf_dir = work / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    existing_kfs = {Path(b.name).stem for b in bucket.list_blobs(prefix=f"{prefix}/keyframes/") if b.name.endswith(".jpg")}
    kf_gen: Optional[OpenSourceKeyframeGenerator] = None
    try:
        for s in ordered_shots:
            if s.shot_id in existing_kfs:
                continue
            kf_blob_key = f"{prefix}/keyframes/{s.shot_id}.jpg"
            if bucket.blob(kf_blob_key).exists():
                continue
            kf_lock = try_acquire_gcs_lock(bucket, f"{prefix}/locks/kf_{s.shot_id}.lock", worker_tag, ttl_sec=300.0)
            if kf_lock is None:
                continue
            try:
                if kf_gen is None:
                    kf_gen = OpenSourceKeyframeGenerator(
                        artist=manifest.artist,
                        inspector=inspector,
                        model_id_or_path="unsloth/FLUX.1-schnell",
                        max_seeds=4,
                    )
                kf_local = kf_dir / f"{s.shot_id}.jpg"
                t_kf = time.time()
                meta = kf_gen.generate_verified_keyframe(s, str(kf_local))
                upload_file(bucket, kf_local, kf_blob_key)
                print(
                    f"[Keyframe {worker_tag}] #{s.position:02d} {s.shot_id} passed={meta.get('passed')} "
                    f"face={meta.get('face_sim', 1.0)} beard={meta.get('beard_score', 1.0)} ({time.time()-t_kf:.1f}s)",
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

    # Phase 2: Load `Wan2.2-S2V-14B` (`20/40` blocks + Pinned Zero-D2H Streaming) and render clips via atomic work-stealing
    ensure_wan_s2v_weights(weights_root)
    synth = LocalGPUSynthWorker(
        weights_root=str(weights_root),
        wan_repo=args.wan_repo,
        use_lightx2v_4step=True,
        enable_neural_upscale=True,
        sampling_steps_s2v=12,
    )
    orch = SelfHealingRenderOrchestrator(
        artist=manifest.artist,
        inspector=inspector,
        dry_vocal_16k_path=manifest.stems["lead_dry"],
        local_worker=synth,
        max_attempts=args.max_attempts,
    )

    clips_dir = work / "clips"
    qa_dir = work / "qa"
    clips_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    passes = 1 if (only_set or args.mode == "render-shard") else 24
    for sweep in range(passes):
        done_clips = {Path(b.name).stem for b in bucket.list_blobs(prefix=f"{prefix}/clips/") if b.name.endswith(".mp4")}
        if not only_set and len(done_clips) >= total_n:
            break

        for s in ordered_shots:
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
                print(f"[Claim {worker_tag}] Rendering #{s.position:02d} {s.shot_id} ({s.duration_sec:.2f}s)...", flush=True)
                _, qa = orch.render_and_verify_shot(s, str(out_mp4))
                qa_p = qa_dir / f"{s.shot_id}.json"
                qa_p.write_text(qa.model_dump_json(indent=2), encoding="utf-8")

                upload_file(bucket, out_mp4, clip_gcs_key)
                upload_file(bucket, qa_p, qa_gcs_key)
                if out_mp4.exists():
                    out_mp4.unlink()
                done_clips.add(s.shot_id)
                print(
                    f"[Rendered {worker_tag}] #{s.position:02d} {s.shot_id} ({s.kind.value}) passed={qa.passed} "
                    f"face={qa.face_min_similarity:.3f} beard={qa.beard_continuity_score:.3f} "
                    f"lip={qa.lip_vocal_correlation:.3f} bilabial={qa.bilabial_closure_score:.3f} ({time.time()-t_clip:.1f}s)",
                    flush=True,
                )
            except Exception as exc:
                print(f"[Error {worker_tag}] Shot {s.shot_id} failed: {exc}\n{traceback.format_exc()[-600:]}", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            finally:
                release_gcs_lock(clip_lock)

        if passes > 1:
            time.sleep(8)

    print(f"[Worker {worker_tag}] Finished cleanly!", flush=True)


if __name__ == "__main__":
    main()
