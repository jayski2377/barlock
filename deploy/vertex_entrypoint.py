"""Bootstrap wrapper for Vertex AI GPU jobs: applies optional GCS code hot-patch (`/app`), then invokes `deploy.vertex_batch_worker`."""
from __future__ import annotations

import os
import runpy
import sys
import tarfile
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"

from google.cloud import storage


def maybe_apply_hot_patch() -> None:
    # Look for `--gcs-project-uri gs://<bucket>/...` in argv and check `<bucket>/code_patch/patch.tgz`
    bucket_name = ""
    for i, a in enumerate(sys.argv):
        if a == "--gcs-project-uri" and i + 1 < len(sys.argv) and sys.argv[i + 1].startswith("gs://"):
            bucket_name = sys.argv[i + 1][5:].split("/", 1)[0]
            break
    if not bucket_name:
        return
    try:
        client = storage.Client()
        blob = client.bucket(bucket_name).blob("code_patch/patch.tgz")
        if blob.exists():
            dst = Path("/tmp/patch.tgz")
            blob.download_to_filename(str(dst))
            with tarfile.open(dst, "r:gz") as tf:
                tf.extractall("/app")
            print("[Bootstrap] Applied latest code_patch/patch.tgz onto /app", flush=True)
    except Exception as exc:
        print(f"[Bootstrap] Hot-patch check skipped: {exc}", flush=True)


if __name__ == "__main__":
    maybe_apply_hot_patch()
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    runpy.run_module("deploy.vertex_batch_worker", run_name="__main__")
