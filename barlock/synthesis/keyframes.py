"""Apache-2.0 Full-Scene Action & Cast Keyframe Generator (`barlock/synthesis/keyframes.py`).

Generates `1920x1080` (`16:9`) starting keyframes for `VOCAL_PERFORMANCE`, `ARTIST_ACTION`, `DANCE_CHOREOGRAPHY`,
`DUET_PERFORMANCE`, and `CINEMA_ACTION` shots using `unsloth/FLUX.1-schnell` (`Apache-2.0`) + Character LoRA
AND enforces an in-memory 3-Gate Biometric Acceptance Loop (`Crowd-Safe AuraFace` + `Jawline Beard` + `Headwear Color`):
1. Generates the artist natively inside lively rooms, stages, cars, and crowds in active physical poses (gripping a
   stage mic, leaning on a widebody coupe, gesturing toward a handheld lens, counting stacks in VIP with cast and
   sparklers, walking toward a tracking camera, or standing head-to-shoe on a dance floor) — zero flat torso cutouts
   and zero "nobody present" ghost-town stripping!
2. When a wide/full-body shot or untrained-LoRA run needs stronger facial lock, `_refine_head_identity_in_scene`
   pose-warps ONLY the head/cap/sunglasses/jawline oval onto the generated full-scene body while keeping 100% of the
   generated torso, arms, hands, mic, legs, shoes, and background cast intact.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from barlock.identity.vault import BiometricFaceEngine
from barlock.models import ArtistProfile, FramingStyle, ShotKind, ShotSpec
from barlock.qa.inspector import ClipQualityInspector
from barlock.synthesis.choreography import CHOREOGRAPHY_PRESETS
from barlock.synthesis.duet import harmonize_duet_subjects_onto_bg

_SEG_MODEL = None

ACTION_POSE_CLAUSES: Dict[str, str] = {
    "rap_point_handheld": "leaning dynamically toward a handheld 35mm lens with one hand raised gesturing on the beat and shoulders angled",
    "rap_mic_crowd": "gripping a vintage stage microphone in one hand and gesturing with the other hand in live concert energy",
    "rap_chain_bounce": "in an athletic three-quarter stance with one hand near collar jewelry and expressive mid-bar energy",
    "rap_arms_wide": "in a commanding low-angle hero stance with arms open wide on the chorus hook",
    "rap_profile_turn": "captured mid-turn from three-quarter profile toward the camera lens with natural shoulder motion",
    "vocal_expressive_sway": "singing expressively into the scene light with natural torso poise and one hand raised gently at chest height",
}


def _segment_person_alpha(subject_bgr: np.ndarray) -> np.ndarray:
    """Extract clean soft-feathered human + headwear alpha `[0..1]` via `torchvision` `deeplabv3_resnet50` (`BSD-3-Clause`)."""
    global _SEG_MODEL
    import torch
    from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _SEG_MODEL is None:
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        _SEG_MODEL = (deeplabv3_resnet50(weights=weights).eval().to(dev), weights.transforms())

    model, tfm = _SEG_MODEL
    sh, sw = subject_bgr.shape[:2]
    rgb = cv2.cvtColor(subject_bgr, cv2.COLOR_BGR2RGB)
    from PIL import Image

    inp = tfm(Image.fromarray(rgb)).unsqueeze(0).to(dev)
    with torch.no_grad():
        logits = model(inp)["out"][0]
        probs = torch.softmax(logits, dim=0)[15].float().cpu().numpy()

    alpha = cv2.resize(probs, (sw, sh), interpolation=cv2.INTER_LINEAR)
    alpha = np.clip((alpha - 0.25) / 0.55, 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (15, 15), 4.0)
    return alpha.astype(np.float32)


def _refine_head_identity_in_scene(
    scene_bgr: np.ndarray,
    anchor_bgr: np.ndarray,
    engine: BiometricFaceEngine,
    target_centroid: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Pose-align ONLY the inner facial features (shades, nose, mustache, lips, jawline) onto a full-scene body.

    Intersects with person foreground alpha so background studio pixels or duplicate cap brims NEVER leak,
    transfers scene LAB color/illumination, and returns a tight core shield so FLUX welds the perimeter seamlessly.
    """
    a_det = engine.detect_primary_face(anchor_bgr, score_thr=0.38)
    if a_det is None:
        return None
    a_bbox, a_kps, _ = a_det

    # Neutralize colored studio rim-light casts (e.g. neon magenta/blue cheek stripes) on the anchor photo
    anc_lab = cv2.cvtColor(anchor_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    nx0 = max(0, int(a_bbox[0] + 0.16 * a_bbox[2]))
    nx1 = min(anchor_bgr.shape[1], int(a_bbox[0] + 0.42 * a_bbox[2]))
    ny0 = max(0, int(a_bbox[1] + 0.50 * a_bbox[3]))
    ny1 = min(anchor_bgr.shape[0], int(a_bbox[1] + 0.72 * a_bbox[3]))
    if nx1 - nx0 > 6 and ny1 - ny0 > 6:
        ref_a = float(np.median(anc_lab[ny0:ny1, nx0:nx1, 1]))
        ref_b = float(np.median(anc_lab[ny0:ny1, nx0:nx1, 2]))
        rim_cast = np.clip((ref_b - anc_lab[:, :, 2]) / 16.0, 0.0, 1.0) * np.clip((anc_lab[:, :, 1] - ref_a + 4.0) / 14.0, 0.0, 1.0)
        anc_lab[:, :, 1] = anc_lab[:, :, 1] * (1.0 - 0.88 * rim_cast) + ref_a * (0.88 * rim_cast)
        anc_lab[:, :, 2] = anc_lab[:, :, 2] * (1.0 - 0.92 * rim_cast) + ref_b * (0.92 * rim_cast)
        anchor_bgr = cv2.cvtColor(np.clip(anc_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    s_det = None
    if target_centroid is not None:
        from barlock.identity.vault import umeyama_align_112

        faces = engine.detect_all_faces(scene_bgr, score_thr=0.52)
        if faces:
            best_sim = -2.0
            for fb, fk, fs in faces:
                emb = engine.embed_aligned_112(umeyama_align_112(scene_bgr, fk))
                sim = float(np.dot(emb, target_centroid))
                if sim > best_sim:
                    best_sim = sim
                    s_det = (fb, fk, fs)
    if s_det is None:
        s_det = engine.detect_primary_face(scene_bgr, score_thr=0.45)
    if s_det is None:
        return None

    s_bbox, s_kps, _ = s_det
    sh, sw = scene_bgr.shape[:2]
    ah, aw = anchor_bgr.shape[:2]

    scale_ratio = float(s_bbox[2]) / max(8.0, float(a_bbox[2]))
    if scale_ratio < 0.08 or scale_ratio > 2.8:
        return None

    # Reject 2D affine paste if 3D head yaw differs between anchor and scene (prevents jawline seam across cheek)
    a_iod = max(6.0, float(np.linalg.norm(a_kps[1] - a_kps[0])))
    s_iod = max(6.0, float(np.linalg.norm(s_kps[1] - s_kps[0])))
    a_yaw = float(a_kps[2, 0] - 0.5 * (a_kps[0, 0] + a_kps[1, 0])) / a_iod
    s_yaw = float(s_kps[2, 0] - 0.5 * (s_kps[0, 0] + s_kps[1, 0])) / s_iod
    if abs(a_yaw - s_yaw) > 0.14:
        return None

    M, _ = cv2.estimateAffinePartial2D(a_kps.astype(np.float32), s_kps.astype(np.float32), method=cv2.LMEDS)
    if M is None:
        return None

    # Tight inner-face oval (shades + nose + mustache + chinstrap jaw; excludes outer cap brim & studio backdrop)
    yy, xx = np.mgrid[0:ah, 0:aw].astype(np.float32)
    cx = float(a_bbox[0] + 0.50 * a_bbox[2])
    cy = float(a_bbox[1] + 0.53 * a_bbox[3])
    rx = max(10.0, float(a_bbox[2] * 0.46))
    ry = max(12.0, float(a_bbox[3] * 0.50))
    ell = 1.0 - (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    head_mask = np.clip(ell * 1.85, 0.0, 1.0).astype(np.float32)
    try:
        fg_alpha = _segment_person_alpha(anchor_bgr)
        head_mask = head_mask * np.clip(fg_alpha * 1.15, 0.0, 1.0)
    except Exception:
        pass
    k_blur = max(9, (int(min(ah, aw) // 16) | 1))
    head_mask = cv2.GaussianBlur(head_mask, (k_blur, k_blur), k_blur * 0.38)

    warped_head = cv2.warpAffine(anchor_bgr, M, (sw, sh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    warped_mask = cv2.warpAffine(head_mask, M, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0.0)
    if float(np.max(warped_mask)) < 0.25:
        return None

    # Reinhard LAB illumination & color-cast harmonization over the active face zone (eliminates purple/cool studio rim leaks)
    active = warped_mask > 0.32
    if int(np.sum(active)) > 64:
        w_lab = cv2.cvtColor(warped_head, cv2.COLOR_BGR2LAB).astype(np.float32)
        s_lab = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        for ch, strength in ((0, 0.65), (1, 0.82), (2, 0.82)):
            s_vals = s_lab[:, :, ch][active]
            w_vals = w_lab[:, :, ch][active]
            s_mean, s_std = float(np.mean(s_vals)), max(4.0, float(np.std(s_vals)))
            w_mean, w_std = float(np.mean(w_vals)), max(4.0, float(np.std(w_vals)))
            matched = (w_lab[:, :, ch] - w_mean) * np.clip(s_std / w_std, 0.65, 1.35) + s_mean
            w_lab[:, :, ch] = np.clip((1.0 - strength) * w_lab[:, :, ch] + strength * matched, 0, 255)
        warped_head = cv2.cvtColor(w_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    m3 = (warped_mask * 0.88)[:, :, None]
    blended = np.clip(m3 * warped_head.astype(np.float32) + (1.0 - m3) * scene_bgr.astype(np.float32), 0, 255).astype(np.uint8)
    # Tight core-only shield so FLUX img2img freely welds the outer cheek, ear, and cap brim transition
    shield = np.clip((warped_mask - 0.28) * 1.05, 0.0, 0.72)
    return blended, shield


class OpenSourceKeyframeGenerator:
    """Renders 3-Gate Biometric-Verified `1920x1080` full-scene action keyframes with `FLUX.1-schnell` + Character LoRA."""

    def __init__(
        self,
        artist: ArtistProfile,
        inspector: ClipQualityInspector,
        model_id_or_path: str = "unsloth/FLUX.1-schnell",
        gen_width: int = 1360,
        gen_height: int = 768,
        max_seeds: int = 4,
        co_artist: Optional[ArtistProfile] = None,
    ):
        self.artist = artist
        self.co_artist = co_artist
        self.inspector = inspector
        self.model_id_or_path = model_id_or_path
        self.gen_width = gen_width
        self.gen_height = gen_height
        self.max_seeds = max_seeds
        self._t2i_pipe = None
        self._i2i_pipe = None

    def _ensure_pipes(self) -> None:
        if self._t2i_pipe is not None:
            return
        import torch
        from diffusers import FluxImg2ImgPipeline, FluxPipeline

        dtype = torch.bfloat16
        self._t2i_pipe = FluxPipeline.from_pretrained(self.model_id_or_path, torch_dtype=dtype)
        if self.artist.flux_lora_safetensors and Path(self.artist.flux_lora_safetensors).exists():
            lora_p = Path(self.artist.flux_lora_safetensors)
            self._t2i_pipe.load_lora_weights(str(lora_p.parent), weight_name=lora_p.name)

        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
        if vram_gb >= 35.0:
            self._t2i_pipe.to("cuda")
        else:
            self._t2i_pipe.enable_model_cpu_offload()
        self._i2i_pipe = FluxImg2ImgPipeline(**self._t2i_pipe.components)

    def unload(self) -> None:
        global _SEG_MODEL
        import torch

        self._t2i_pipe = None
        self._i2i_pipe = None
        _SEG_MODEL = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _pick_look_anchor(self, shot: ShotSpec, prof: Optional[ArtistProfile] = None) -> Optional[str]:
        target_prof = prof or self.artist
        look = next((lk for lk in target_prof.wardrobe_looks if lk.look_id == shot.look_id), None)
        if look and look.anchor_paths:
            for p in look.anchor_paths:
                if Path(p).exists():
                    return p
        for lk in target_prof.wardrobe_looks:
            for p in lk.anchor_paths:
                if Path(p).exists():
                    return p
        return None

    @staticmethod
    def _describe_artist_wardrobe(prof: ArtistProfile, look_id: str) -> str:
        look = next((lk for lk in prof.wardrobe_looks if lk.look_id == look_id), None)
        if look:
            look_bits = [b for b in (look.headwear, look.eyewear, look.garments, look.jewelry) if b]
            return f"wearing {', '.join(look_bits)}" if look_bits else "in signature artist styling"
        fallback_bits = []
        if prof.require_headwear and prof.allowed_headwear_colors:
            fallback_bits.append(f"a {prof.allowed_headwear_colors[0]} baseball cap")
        elif prof.hair_or_headwear_notes:
            fallback_bits.append(prof.hair_or_headwear_notes)
        if prof.eyewear_style:
            fallback_bits.append(prof.eyewear_style)
        if prof.wardrobe_notes:
            fallback_bits.append(prof.wardrobe_notes)
        return f"wearing {', '.join(fallback_bits)}" if fallback_bits else "in authentic stage wardrobe"

    def _build_full_scene_prompt(self, shot: ShotSpec, active_prof: ArtistProfile, time_tone: str) -> str:
        wardrobe_desc = self._describe_artist_wardrobe(active_prof, shot.look_id)
        facial_clause = f"with {active_prof.facial_hair_notes}, " if active_prof.facial_hair_notes else ""

        if shot.kind == ShotKind.DUET_PERFORMANCE and self.co_artist is not None:
            lead_w = self._describe_artist_wardrobe(self.artist, shot.look_id)
            co_w = self._describe_artist_wardrobe(self.co_artist, "")
            return (
                f"35mm anamorphic widescreen {time_tone} two-shot of two vocalists performing side by side: "
                f"on the left {self.artist.trigger_token} {lead_w}, and on the right {self.co_artist.trigger_token} {co_w}, "
                f"{shot.environment_prompt}, directional cinema lighting, natural skin texture, subtle 35mm film grain, zero text or signs."
            )

        if shot.kind == ShotKind.DANCE_CHOREOGRAPHY:
            preset_cfg = CHOREOGRAPHY_PRESETS.get(shot.choreography_style, CHOREOGRAPHY_PRESETS["hiphop_bounce"])
            return (
                f"Wide 24mm full-body head-to-shoe {time_tone} of {active_prof.trigger_token}, "
                f"{wardrobe_desc}, {facial_clause}standing full length with both legs and shoes clearly visible on the floor, "
                f"{preset_cfg['motion']}, {shot.environment_prompt}, directional cinema lighting, subtle 35mm film grain, zero text or signs."
            )

        if shot.kind == ShotKind.ARTIST_ACTION:
            return (
                f"35mm anamorphic medium-wide {time_tone} of {active_prof.trigger_token}, "
                f"{wardrobe_desc}, {facial_clause}natural skin pores, {shot.camera_motion}, "
                f"{shot.environment_prompt}, directional cinema key and rim lighting, subtle 35mm film grain, zero text or signs."
            )

        framing_map = {
            FramingStyle.FULL_BODY: "Wide 28mm full-body framing showing head to shoes",
            FramingStyle.WAIST_UP: "Dynamic 35mm waist-up medium-wide cinema framing with full headwear crown, torso, and hands visible",
            FramingStyle.THREE_QUARTER: "Dynamic 35mm knees-up three-quarter hero cinema framing with active upper body and hands visible",
            FramingStyle.CHEST_UP: "Expressive 40mm cinema performance framing with headwear crown and shoulders visible",
        }
        framing_lead = framing_map.get(shot.framing, framing_map[FramingStyle.WAIST_UP])
        pose_clause = ACTION_POSE_CLAUSES.get(
            shot.motion_style,
            ACTION_POSE_CLAUSES["rap_point_handheld" if (shot.position % 2 == 1) else "rap_mic_crowd"],
        )
        return (
            f"{framing_lead}, {time_tone} of {active_prof.trigger_token}, "
            f"{wardrobe_desc}, {facial_clause}{pose_clause}, {shot.environment_prompt}, "
            f"natural dry skin texture, directional cinema key and rim lighting, subtle 35mm film grain, zero text or signs."
        )

    def generate_verified_keyframe(self, shot: ShotSpec, out_jpg_path: str, base_seed: int = 4100) -> Dict[str, object]:
        import torch
        from PIL import Image

        self._ensure_pipes()
        assert self._t2i_pipe is not None and self._i2i_pipe is not None
        out_p = Path(out_jpg_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)

        env_low = (shot.environment_prompt or "").lower()
        is_daylight = any(
            w in env_low
            for w in ("sunlit", "daylight", "golden hour", "morning", "afternoon", "sunny", "beach", "ranch", "meadow", "desert", "white cyclorama")
        )
        time_tone = "live-action natural daylight cinema photography" if is_daylight else "live-action cinema photography"

        if shot.kind == ShotKind.CINEMA_ACTION:
            prompt = (
                f"35mm anamorphic cinema film still, {time_tone}, {shot.camera_motion}. "
                f"{shot.environment_prompt}. Directional key and rim light, natural lens bokeh, subtle 35mm film grain, zero text or watermarks."
            )
            gen = torch.Generator("cpu").manual_seed(base_seed + shot.position * 17)
            pil_out = self._t2i_pipe(
                prompt=prompt,
                width=self.gen_width,
                height=self.gen_height,
                num_inference_steps=4,
                guidance_scale=0.0,
                max_sequence_length=256,
                generator=gen,
            ).images[0]
            bgr = cv2.cvtColor(np.asarray(pil_out), cv2.COLOR_RGB2BGR)
            bgr_1080 = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
            cv2.imwrite(str(out_p), bgr_1080, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            shot.keyframe_path = str(out_p)
            return {"shot_id": shot.shot_id, "passed": True, "mode": "flux_action", "path": str(out_p)}

        is_duet = shot.kind == ShotKind.DUET_PERFORMANCE and self.co_artist is not None
        is_dance = shot.kind == ShotKind.DANCE_CHOREOGRAPHY
        is_artist_act = shot.kind == ShotKind.ARTIST_ACTION
        is_feature = shot.performer_slot == "feature" and self.co_artist is not None
        active_prof = self.co_artist if (is_feature and self.co_artist is not None) else self.artist
        has_lora = bool(active_prof.flux_lora_safetensors and Path(active_prof.flux_lora_safetensors).exists())

        subj_prompt = self._build_full_scene_prompt(shot, active_prof, time_tone)

        anchor_path = self._pick_look_anchor(shot, prof=active_prof)
        anchor_bgr = cv2.imread(anchor_path) if anchor_path else None
        lead_anchor_bgr = cv2.imread(self._pick_look_anchor(shot, prof=self.artist) or "") if is_duet else None
        co_anchor_bgr = cv2.imread(self._pick_look_anchor(shot, prof=self.co_artist) or "") if is_duet and self.co_artist else None

        req_face_gate = 0.64 if (is_dance or is_artist_act) else 0.68
        req_beard_gate = 0.66 if is_artist_act else 0.70
        lora_kw = {"scale": 1.15} if has_lora else None

        best_bgr: Optional[np.ndarray] = None
        best_meta: Optional[Dict[str, object]] = None
        best_score = -99.0

        for attempt in range(self.max_seeds):
            seed = base_seed + shot.position * 53 + attempt * 997
            gen = torch.Generator("cpu").manual_seed(seed)

            if is_duet and lead_anchor_bgr is not None and co_anchor_bgr is not None and attempt < self.max_seeds - 1:
                bg_pil = self._t2i_pipe(
                    prompt=f"35mm anamorphic cinema wide set, {shot.environment_prompt}, directional cinema lighting, shallow bokeh, zero text.",
                    width=self.gen_width,
                    height=self.gen_height,
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    max_sequence_length=256,
                    generator=gen,
                ).images[0]
                bg_bgr = cv2.cvtColor(np.asarray(bg_pil), cv2.COLOR_RGB2BGR)
                comp_bgr, shield = harmonize_duet_subjects_onto_bg(lead_anchor_bgr, co_anchor_bgr, bg_bgr, _segment_person_alpha)
                comp_pil = Image.fromarray(cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB))
                i2i_pil = self._i2i_pipe(
                    prompt=subj_prompt,
                    image=comp_pil,
                    strength=0.26 if attempt == 0 else 0.20,
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    max_sequence_length=256,
                    generator=torch.Generator("cpu").manual_seed(seed + 11),
                ).images[0]
                i2i_bgr = cv2.cvtColor(np.asarray(i2i_pil), cv2.COLOR_RGB2BGR)
                if i2i_bgr.shape[:2] != comp_bgr.shape[:2]:
                    i2i_bgr = cv2.resize(i2i_bgr, (comp_bgr.shape[1], comp_bgr.shape[0]), interpolation=cv2.INTER_LANCZOS4)
                sh3 = shield[:, :, None]
                cand_bgr = np.clip(sh3 * comp_bgr.astype(np.float32) + (1.0 - sh3) * i2i_bgr.astype(np.float32), 0, 255).astype(np.uint8)
                mode = "flux_duet_two_shot"
            else:
                # Primary Path: Native Full-Scene Action Pose (`FLUX.1-schnell` + Character LoRA) with real body, hands, props, and cast!
                t2i_pil = self._t2i_pipe(
                    prompt=subj_prompt,
                    width=self.gen_width,
                    height=self.gen_height,
                    num_inference_steps=4,
                    guidance_scale=0.0,
                    max_sequence_length=256,
                    joint_attention_kwargs=lora_kw,
                    generator=gen,
                ).images[0]
                cand_bgr = cv2.cvtColor(np.asarray(t2i_pil), cv2.COLOR_RGB2BGR)
                mode = "flux_lora_full_scene"

                # Check native full-scene biometric match first; if untrained LoRA or wide shot needs head-lock refinement,
                # pose-align ONLY the inner face oval while preserving 100% of the generated cap, body, hands, legs, and cast!
                raw_gate = self.inspector.inspect_keyframe_bgr(
                    cand_bgr,
                    min_face_sim=req_face_gate,
                    min_beard_score=req_beard_gate,
                    target_artist="feature" if is_feature else "lead",
                )
                # Try native 3D FLUX+LoRA first; if LoRA alone misses >=0.68 face lock on attempts 0..1, apply yaw-matched de-purpled head lock!
                need_head_lock = (not raw_gate["passed"]) and (anchor_bgr is not None) and (not has_lora or attempt >= 2)
                if need_head_lock and anchor_bgr is not None:
                    t_cent = self.inspector.co_centroid if (is_feature and self.inspector.co_centroid is not None) else self.inspector.centroid
                    refined = _refine_head_identity_in_scene(cand_bgr, anchor_bgr, self.inspector.engine, target_centroid=t_cent)
                    if refined is not None:
                        ref_bgr, shield = refined
                        ref_pil = Image.fromarray(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB))
                        weld_pil = self._i2i_pipe(
                            prompt=subj_prompt,
                            image=ref_pil,
                            strength=0.22,
                            num_inference_steps=4,
                            guidance_scale=0.0,
                            max_sequence_length=256,
                            joint_attention_kwargs=lora_kw,
                            generator=torch.Generator("cpu").manual_seed(seed + 19),
                        ).images[0]
                        weld_bgr = cv2.cvtColor(np.asarray(weld_pil), cv2.COLOR_RGB2BGR)
                        if weld_bgr.shape[:2] != ref_bgr.shape[:2]:
                            weld_bgr = cv2.resize(weld_bgr, (ref_bgr.shape[1], ref_bgr.shape[0]), interpolation=cv2.INTER_LANCZOS4)
                        sh3 = shield[:, :, None]
                        cand_bgr = np.clip(sh3 * ref_bgr.astype(np.float32) + (1.0 - sh3) * weld_bgr.astype(np.float32), 0, 255).astype(np.uint8)
                        mode = "flux_full_scene_head_lock"

            if is_duet:
                gate = self.inspector.inspect_duet_keyframe_bgr(cand_bgr, min_face_sim=0.66)
                rank_val = float(gate["face_sim"]) + float(gate.get("co_face_sim", 0.0))
            else:
                gate = self.inspector.inspect_keyframe_bgr(
                    cand_bgr,
                    min_face_sim=req_face_gate,
                    min_beard_score=req_beard_gate,
                    target_artist="feature" if is_feature else "lead",
                )
                rank_val = float(gate["face_sim"]) + float(gate["beard_score"]) + (0.5 if gate["hat_ok"] else -1.0)
            if rank_val > best_score:
                best_score = rank_val
                best_bgr = cand_bgr
                best_meta = {**gate, "mode": mode, "seed": seed, "attempt": attempt + 1}

            if gate["passed"]:
                break

        assert best_bgr is not None and best_meta is not None
        bgr_1080 = cv2.resize(best_bgr, (1920, 1080), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(out_p), bgr_1080, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        shot.keyframe_path = str(out_p)
        best_meta["path"] = str(out_p)
        best_meta["shot_id"] = shot.shot_id
        return best_meta
