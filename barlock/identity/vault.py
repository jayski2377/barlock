"""Commercial-Safe Artist Identity Vault (`YuNet` MIT + `AuraFace-v1` Apache-2.0 + Sunglasses-Safe Beard Lock).

Solves the two biggest identity failures in AI music videos:
1. Licensing trap: InsightFace `buffalo_l` is non-commercial. BarLock uses `YuNet` (MIT) + `fal/AuraFace-v1`
   (Apache-2.0 ResNet100 512-D ArcFace) so the entire identity stack is 100% legal for commercial SaaS.
2. Sunglasses + Beard Failure: When an artist wears dark designer sunglasses, eye landmarks disappear and
   standard generators often shave off a jawline chinstrap beard into a bare jaw. BarLock measures a
   lighting-normalized Cheek-to-Jawline Luminance & Hair-Stroke Texture Signature on the aligned 112x112
   lower face plus an HSV Headwear Crown/Brim Color check above the brow.
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
AURAFACE_URL = "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx"

# Standard 112x112 5-point ArcFace reference landmarks: left_eye, right_eye, nose, mouth_left, mouth_right
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def get_cache_dir() -> Path:
    d = Path(os.environ.get("BARLOCK_CACHE_DIR", Path.home() / ".cache" / "barlock" / "models"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def ensure_yunet_onnx() -> str:
    p = get_cache_dir() / "face_detection_yunet_2023mar.onnx"
    if not p.exists() or p.stat().st_size < 100_000:
        urllib.request.urlretrieve(YUNET_URL, str(p))
    return str(p)


def ensure_auraface_onnx(allow_download: bool = True) -> str:
    """Return path to Apache-2.0 `fal/AuraFace-v1` (`glintr100.onnx`)."""
    p = get_cache_dir() / "auraface_v1_glintr100.onnx"
    if p.exists() and p.stat().st_size > 50_000_000:
        return str(p)
    if not allow_download:
        raise FileNotFoundError(f"AuraFace-v1 ONNX not cached yet at {p}")
    req = urllib.request.Request(AURAFACE_URL, headers={"User-Agent": "BarLock/0.1 (Apache-2.0)"})
    tmp = p.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, p)
    return str(p)


def umeyama_align_112(bgr: np.ndarray, kps5: np.ndarray) -> np.ndarray:
    """Similarity-align a detected 5-keypoint face to canonical `112x112` BGR."""
    M, _ = cv2.estimateAffinePartial2D(kps5.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
    if M is None:
        M = cv2.getAffineTransform(kps5[:3].astype(np.float32), ARCFACE_DST[:3])
    return cv2.warpAffine(bgr, M, (112, 112), borderValue=0.0)


class BiometricFaceEngine:
    """Commercial-safe YuNet (MIT) + AuraFace-v1 (Apache-2.0) face embedder & beard/hat verifier."""

    def __init__(self, onnx_path: Optional[str] = None, use_gpu: bool = True):
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        import onnxruntime as ort

        self.yunet_path = ensure_yunet_onnx()
        self.rec_path = onnx_path or ensure_auraface_onnx(allow_download=True)
        avail = ort.get_available_providers()
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (use_gpu and "CUDAExecutionProvider" in avail) else ["CPUExecutionProvider"]
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self.rec_sess = ort.InferenceSession(self.rec_path, sess_options=sess_opts, providers=providers)
        self.in_name = self.rec_sess.get_inputs()[0].name
        self._det_cache: Dict[Tuple[int, int, float], object] = {}

    def detect_primary_face(self, bgr: np.ndarray, score_thr: float = 0.42) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """Return `(bbox_xywh, kps_5x2, score)` for the primary central/largest face, or `None`."""
        if bgr is None or bgr.size == 0:
            return None
        h, w = bgr.shape[:2]
        scale = 1.0
        work = bgr
        if max(h, w) > 960:
            scale = 960.0 / float(max(h, w))
            work = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        wh, ww = work.shape[:2]
        ckey = (ww, wh, score_thr)
        det = self._det_cache.get(ckey)
        if det is None:
            det = cv2.FaceDetectorYN.create(self.yunet_path, "", (ww, wh), score_thr, 0.3, 5000)
            self._det_cache[ckey] = det
        _, faces = det.detect(work)
        if faces is None or len(faces) == 0:
            return None
        best = max(faces, key=lambda f: (f[2] * f[3]) * (1.25 - 0.5 * abs((f[0] + 0.5 * f[2]) / ww - 0.5)))
        inv = 1.0 / scale
        bbox = best[:4].astype(np.float32) * inv
        kps = best[4:14].reshape(5, 2).astype(np.float32) * inv
        return bbox, kps, float(best[14])

    def detect_all_faces(self, bgr: np.ndarray, score_thr: float = 0.38) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """Return all detected faces sorted left-to-right `(bbox_xywh, kps_5x2, score)` for two-singer duet shots."""
        if bgr is None or bgr.size == 0:
            return []
        h, w = bgr.shape[:2]
        scale = 1.0
        work = bgr
        if max(h, w) > 960:
            scale = 960.0 / float(max(h, w))
            work = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        wh, ww = work.shape[:2]
        ckey = (ww, wh, score_thr)
        det = self._det_cache.get(ckey)
        if det is None:
            det = cv2.FaceDetectorYN.create(self.yunet_path, "", (ww, wh), score_thr, 0.3, 5000)
            self._det_cache[ckey] = det
        _, faces = det.detect(work)
        if faces is None or len(faces) == 0:
            return []
        inv = 1.0 / scale
        out: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for f in faces:
            bbox = f[:4].astype(np.float32) * inv
            kps = f[4:14].reshape(5, 2).astype(np.float32) * inv
            out.append((bbox, kps, float(f[14])))
        out.sort(key=lambda item: float(item[0][0] + 0.5 * item[0][2]))
        return out

    def analyze_all_faces(self, bgr: np.ndarray, score_thr: float = 0.38) -> List[Dict]:
        """Analyze all faces in frame sorted left-to-right (`person1` left, `person2` right)."""
        results: List[Dict] = []
        for bbox, kps, score in self.detect_all_faces(bgr, score_thr=score_thr):
            aligned = umeyama_align_112(bgr, kps)
            emb = self.embed_aligned_112(aligned)
            results.append(
                {
                    "bbox": bbox.tolist(),
                    "det_score": round(score, 4),
                    "embedding": emb,
                    "aligned_112": aligned,
                    "lower_sig": extract_lower_face_signature(aligned),
                    "headwear": inspect_headwear_region(bgr, bbox),
                    "mouth_aperture": measure_mouth_aperture(aligned),
                }
            )
        return results

    def embed_aligned_112(self, aligned_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[None, ...]
        emb = self.rec_sess.run(None, {self.in_name: blob})[0][0]
        norm = float(np.linalg.norm(emb)) + 1e-12
        return (emb / norm).astype(np.float32)

    def analyze_target_face(
        self,
        bgr: np.ndarray,
        target_centroid: Optional[np.ndarray] = None,
        score_thr: float = 0.36,
    ) -> Optional[Dict]:
        """Find and analyze the face matching `target_centroid` even inside crowded club, stage, or cast scenes.

        When `target_centroid` is `None` (such as single-person vault photo ingestion), falls back to central/largest face.
        """
        if target_centroid is None:
            return self.analyze_frame(bgr)
        faces = self.analyze_all_faces(bgr, score_thr=score_thr)
        if not faces:
            return None
        h, w = bgr.shape[:2]
        frame_area = float(max(1, h * w))
        cent = (target_centroid / (np.linalg.norm(target_centroid) + 1e-12)).astype(np.float32)

        def _match_rank(f: Dict) -> float:
            sim = float(np.dot(f["embedding"], cent))
            bx = f["bbox"]
            area_frac = float(bx[2] * bx[3]) / frame_area
            # Prioritize identity cosine match while slightly breaking ties in favor of foreground subject scale
            return sim + 0.06 * min(1.0, area_frac * 25.0)

        return max(faces, key=_match_rank)

    def analyze_frame(self, bgr: np.ndarray) -> Optional[Dict]:
        det = self.detect_primary_face(bgr)
        if det is None:
            return None
        bbox, kps, score = det
        aligned = umeyama_align_112(bgr, kps)
        emb = self.embed_aligned_112(aligned)
        lower_sig = extract_lower_face_signature(aligned)
        hat_info = inspect_headwear_region(bgr, bbox)
        mouth_open = measure_mouth_aperture(aligned)
        return {
            "bbox": bbox.tolist(),
            "det_score": round(score, 4),
            "embedding": emb,
            "aligned_112": aligned,
            "lower_sig": lower_sig,
            "headwear": hat_info,
            "mouth_aperture": mouth_open,
        }


def extract_lower_face_signature(aligned_112: np.ndarray) -> Dict[str, float]:
    """Compute lighting-normalized beard, mustache, and jawline contrast metrics on canonical 112x112 BGR.

    Why this catches bare-jaw hallucinations even under dark sunglasses:
    - Bare upper-cheek patches (`y=57..71, x=20..36` & `x=76..92`) give the artist's illuminated skin luminance.
    - Low jawline chinstrap patches (`y=82..105, x=14..33` & `x=79..98`) and chin tuft (`y=98..111, x=43..69`)
      show strong darkening + high-frequency hair-stroke Sobel gradients when the chinstrap beard is present,
      and drop near zero when a model shaves off the jawline beard!
    """
    lab = cv2.cvtColor(aligned_112, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    gray = cv2.cvtColor(aligned_112, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    # Exclude dark sunglasses plastic (`L <= 48`) when sampling bare mid-cheek/nose skin luminance!
    mid_face = np.concatenate([L[60:78, 22:45].ravel(), L[60:78, 67:90].ravel(), L[56:72, 48:64].ravel()])
    lit_skin = mid_face[mid_face > 48.0]
    skin_L = float(np.percentile(lit_skin, 70) if len(lit_skin) >= 16 else np.percentile(mid_face, 85)) + 1e-5

    jaw_l = L[84:106, 14:34]
    jaw_r = L[84:106, 78:98]
    chin = L[99:112, 42:70]
    mustache = L[74:85, 38:74]

    jaw_dark = float(0.5 * ((skin_L - np.percentile(jaw_l, 30)) + (skin_L - np.percentile(jaw_r, 30))) / max(skin_L, 55.0))
    chin_dark = float((skin_L - np.percentile(chin, 30)) / max(skin_L, 55.0))
    must_dark = float((skin_L - np.percentile(mustache, 25)) / max(skin_L, 55.0))

    jaw_tex = float(0.5 * (np.mean(grad[84:106, 14:34]) + np.mean(grad[84:106, 78:98])) / (np.mean(grad[62:76, 26:42]) + np.mean(grad[62:76, 70:86]) + 8.0))

    return {
        "skin_L": round(skin_L, 2),
        "jaw_strap_contrast": round(max(0.0, jaw_dark), 4),
        "chin_tuft_contrast": round(max(0.0, chin_dark), 4),
        "mustache_contrast": round(max(0.0, must_dark), 4),
        "jaw_hair_texture_ratio": round(jaw_tex, 4),
    }


def score_beard_continuity(ref_sig: Dict[str, float], cand_sig: Dict[str, float]) -> float:
    """Return `[0..1]` continuity score comparing candidate lower-face hair structure against artist reference."""
    ref_jaw = max(0.08, float(ref_sig.get("jaw_strap_contrast", 0.22)))
    ref_chin = max(0.08, float(ref_sig.get("chin_tuft_contrast", 0.25)))
    ref_must = max(0.08, float(ref_sig.get("mustache_contrast", 0.25)))

    s_jaw = min(1.0, float(cand_sig.get("jaw_strap_contrast", 0.0)) / (ref_jaw * 0.72))
    s_chin = min(1.0, float(cand_sig.get("chin_tuft_contrast", 0.0)) / (ref_chin * 0.72))
    s_must = min(1.0, float(cand_sig.get("mustache_contrast", 0.0)) / (ref_must * 0.72))
    # Jawline strap carries 55% weight so shaved-cheek/jawline hallucinations fail immediately
    return round(float(0.55 * s_jaw + 0.25 * s_chin + 0.20 * s_must), 4)


def inspect_headwear_region(bgr: np.ndarray, bbox_xywh: np.ndarray) -> Dict[str, object]:
    """Inspect crown/brim region above brow in HSV space to verify black/red/custom cap rules."""
    h, w = bgr.shape[:2]
    fx, fy, fw, fh = [float(v) for v in bbox_xywh]
    x0 = max(0, int(round(fx + 0.12 * fw)))
    x1 = min(w, int(round(fx + 0.88 * fw)))
    y0 = max(0, int(round(fy - 0.36 * fh)))
    y1 = min(h, int(round(fy + 0.08 * fh)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return {"dominant_color": "cropped_top", "black_ratio": 0.0, "red_ratio": 0.0}

    roi = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    black_mask = V < 68
    red_mask = ((H <= 14) | (H >= 164)) & (S >= 80) & (V >= 42)
    b_ratio = float(np.mean(black_mask))
    r_ratio = float(np.mean(red_mask))
    dom = "red" if r_ratio >= 0.22 else ("black" if b_ratio >= 0.32 else "other")
    return {
        "dominant_color": dom,
        "black_ratio": round(b_ratio, 3),
        "red_ratio": round(r_ratio, 3),
    }


def measure_mouth_aperture(aligned_112: np.ndarray) -> float:
    """Measure true inter-lip opening (oral cavity shadow + exposed teeth contrast) strictly below the mustache."""
    # Central vermilion/inter-lip slit `y=88..101, x=45..67` avoids upper mustache (`y=74..85`)!
    slit_bgr = aligned_112[88:101, 45:67]
    lab = cv2.cvtColor(slit_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    A = lab[:, :, 1]  # Redness (`A` is high on closed pink/red lips, low on white teeth & dark oral cavity!)
    # Closed lips have uniform warm `L` + high `A`; open mouth introduces dark inner cavity (`low L`) + white teeth (`low A, high L`) + high vertical std!
    l_span = float(np.percentile(L, 90) - np.percentile(L, 10)) / 140.0
    low_red_ratio = float(np.mean((A < 134.0) | (L < 45.0)))
    return float(round(np.clip(0.55 * l_span + 0.45 * low_red_ratio, 0.0, 1.0), 4))


def build_artist_vault(
    photo_paths: Sequence[str],
    out_dir: str,
    engine: Optional[BiometricFaceEngine] = None,
) -> Tuple[str, str, Dict]:
    """Ingest 5..30 real artist photos and save locked `auraface_centroid.npy` + `lower_face_sig.json`."""
    eng = engine or BiometricFaceEngine()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    embs: List[np.ndarray] = []
    sigs: List[Dict[str, float]] = []
    accepted: List[str] = []

    for p in photo_paths:
        bgr = cv2.imread(str(p))
        info = eng.analyze_frame(bgr) if bgr is not None else None
        if info is None or info["det_score"] < 0.50:
            continue
        embs.append(info["embedding"])
        sigs.append(info["lower_sig"])
        accepted.append(str(p))

    if not embs:
        raise ValueError("No valid faces detected in artist reference photos.")

    centroid = np.mean(np.stack(embs, axis=0), axis=0)
    centroid = (centroid / (np.linalg.norm(centroid) + 1e-12)).astype(np.float32)
    cent_path = str(out / "auraface_centroid.npy")
    np.save(cent_path, centroid)

    avg_sig = {
        k: round(float(np.median([s[k] for s in sigs])), 4)
        for k in sigs[0].keys()
    }
    avg_sig["photo_count"] = len(accepted)
    sig_path = str(out / "lower_face_signature.json")
    Path(sig_path).write_text(json.dumps(avg_sig, indent=2), encoding="utf-8")
    return cent_path, sig_path, avg_sig
