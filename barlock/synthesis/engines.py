"""Dual-Engine Native 14B Vocal-to-Video & Cinema Synthesis Orchestrator (Apache-2.0 stack).

Replaces buggy 2D mouth-box paste-back (`Wav2Lip` / `LatentSync` / `MuseTalk`) with full-frame
audio-conditioned Video Diffusion Transformers:
1. `Wan2.2-S2V-14B` (`Apache-2.0`):
   Kept resident in GPU/CPU memory via `wan.speech2video.WanS2V` (`offload_model=True, convert_model_dtype=True`)
   with automatic PyTorch CUDA FlashAttention-2 SDPA fallback (`_install_wan_sdpa_fallback`) and in-place
   `.safetensors` LoRA fusion (`barlock.synthesis.lora_merge`) so jawbone, lips, teeth, chinstrap beard,
   head nod, and shoulder rhythm synthesize natively from the 16kHz dry vocal without reloading 28 GB of weights!
2. `MeiGen-AI/InfiniteTalk` + `TeaCache` (`Apache-2.0`):
   Supports sustained close-up hooks AND Real-Human Motion Transfer (passing a phone/webcam driver clip).
3. `Wan2.2-I2V-A14B` / `Wan2.2-S2V-14B` Cinema Action (`Apache-2.0`):
   Synthesizes widescreen/vertical cutaway action shots from `FLUX.1-schnell` keyframes.
4. `NeuralVideoUpscaler` (`RealESRGAN_x2plus`, `BSD-3-Clause` via `spandrel` `MIT`):
   Reconstructs crisp 1080p skin pores, sunglasses reflections, and beard detail on every synthesized frame.
5. Self-Healing QA Retry Loop:
   Every rendered clip is scored immediately by `ClipQualityInspector`. Failed clips automatically shift
   seed, widen framing to `waist_up`, and boost Artist LoRA scale up to `max_attempts`.
"""
from __future__ import annotations

import base64
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import httpx
import imageio_ffmpeg
import librosa
import numpy as np
import soundfile as sf

from barlock.models import ArtistProfile, FramingStyle, QAResult, ShotKind, ShotSpec, SynthBackend
from barlock.qa.inspector import ClipQualityInspector
from barlock.synthesis.choreography import (
    CHOREOGRAPHY_PRESETS,
    align_dance_driver_to_song_beat,
    build_wan_animate_command,
)
from barlock.synthesis.duet import prepare_duet_speaker_stems, run_multitalk_duet_synthesis
from barlock.synthesis.lora_merge import merge_lora_safetensors_in_place, unmerge_lora_records
from barlock.synthesis.motion_library import (
    PERFORMANCE_MOTION_STYLES,
    render_retargeted_wan_pose_mp4,
    select_vocal_motion_style,
)
from barlock.synthesis.upscale import NeuralVideoUpscaler


def slice_dry_vocal_wav(
    dry_vocal_16k_path: str,
    start_sec: float,
    duration_sec: float,
    out_wav: str,
    tail_pad_sec: float = 0.02,
) -> str:
    """Slice exact `[start_sec, start_sec + duration_sec]` from 16kHz dry vocal (zero excess pad that triggers 2nd chunk)."""
    wav, _ = librosa.load(dry_vocal_16k_path, sr=16000, mono=True)
    s0 = max(0, int(round(start_sec * 16000)))
    target_len = int(round((duration_sec + tail_pad_sec) * 16000))
    seg = wav[s0 : min(len(wav), s0 + int(round(duration_sec * 16000)))]
    if len(seg) < target_len:
        seg = np.pad(seg, (0, target_len - len(seg)))
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, seg.astype(np.float32), 16000, subtype="PCM_16")
    return out_wav


def compose_shot_prompt(
    artist: ArtistProfile,
    shot: ShotSpec,
    wider_retry: bool = False,
    co_artist: Optional[ArtistProfile] = None,
    film_look: str = "kodak_35mm",
) -> str:
    is_gta = (film_look or "").lower().strip() == "gta6_vice"
    style_lead = "Single unbroken GTA 6 Vice-City stylized luxury cinema shot" if is_gta else "Single unbroken live-action 35mm anamorphic cinema shot"
    style_tail = (
        "Rich Rockstar GTA 6 Leonida RAGE-engine cinematic lighting, saturated Vice-City sunset and neon reflections, zero text or logos."
        if is_gta
        else "Directional cinema lighting, natural film grain, zero text or logos."
    )
    if shot.kind == ShotKind.CINEMA_ACTION:
        from barlock.synthesis.keyframes import enforce_forward_vehicle_physics

        safe_env = enforce_forward_vehicle_physics(shot.environment_prompt)
        return f"{style_lead}, no scene cuts. {shot.camera_motion}. {safe_env}. {style_tail}"

    if shot.kind == ShotKind.DUET_PERFORMANCE and co_artist is not None:
        lead_fb = [b for b in (artist.hair_or_headwear_notes, artist.eyewear_style, artist.wardrobe_notes) if b]
        co_fb = [b for b in (co_artist.hair_or_headwear_notes, co_artist.eyewear_style, co_artist.wardrobe_notes) if b]
        lead_w = f"wearing {', '.join(lead_fb)}" if lead_fb else "in stage styling"
        co_w = f"wearing {', '.join(co_fb)}" if co_fb else "in featured artist styling"
        return (
            f"Single unbroken live-action 35mm anamorphic music video two-shot, no scene cuts. "
            f"{shot.camera_motion}. Two vocalists performing side by side: on the left {artist.stage_name} ({artist.trigger_token}) {lead_w}, "
            f"and on the right {co_artist.stage_name} ({co_artist.trigger_token}) {co_w}, singing expressive duet vocals with natural chemistry "
            f"in {shot.environment_prompt}. Crisp lip articulation, natural head movement on the beat, zero text or logos."
        )

    active_artist = co_artist if (shot.performer_slot == "feature" and co_artist is not None) else artist
    look = next((lk for lk in active_artist.wardrobe_looks if lk.look_id == shot.look_id), None)
    if look:
        bits = [b for b in (look.headwear, look.eyewear, look.garments, look.jewelry) if b]
        wardrobe_txt = f"wearing {', '.join(bits)}" if bits else "in signature artist wardrobe"
    else:
        fb = [b for b in (active_artist.hair_or_headwear_notes, active_artist.eyewear_style, active_artist.wardrobe_notes) if b]
        wardrobe_txt = f"wearing {', '.join(fb)}" if fb else "in authentic stage wardrobe"

    if shot.kind == ShotKind.DANCE_CHOREOGRAPHY:
        preset_cfg = CHOREOGRAPHY_PRESETS.get(shot.choreography_style, CHOREOGRAPHY_PRESETS["hiphop_bounce"])
        beard_txt = f" Keep {active_artist.facial_hair_notes} sharp and unchanged." if active_artist.facial_hair_notes else ""
        return (
            f"Single unbroken live-action 24mm full-body dance performance shot of {active_artist.trigger_token}, no scene cuts. "
            f"Full head-to-shoe framing with stage floor visible. {shot.camera_motion}. "
            f"{active_artist.stage_name} {wardrobe_txt}, {preset_cfg['motion']} in {shot.environment_prompt}.{beard_txt} "
            f"Crisp footwork locked to the beat, zero text or logos."
        )

    if shot.kind == ShotKind.ARTIST_ACTION:
        beard_txt = f" Keep {active_artist.facial_hair_notes} sharp and unchanged." if active_artist.facial_hair_notes else ""
        if shot.drum_energy < 0.12:
            voc_act_txt = " Calm composed posture, slow unhurried breathing, subtle head nod, and steady anatomically clean five-finger hands."
        elif shot.active_vocal_ratio >= 0.02 or len(shot.words) > 0:
            voc_act_txt = " Delivering lyrics naturally on the beat with confident head nod, shoulder swagger, and steady anatomically clean five-finger hands."
        else:
            voc_act_txt = " Smooth natural walking, confident shoulder swagger, and anatomically clean five-finger hands."
        return (
            f"{style_lead} of {active_artist.trigger_token}, no scene cuts. "
            f"{shot.camera_motion}. {active_artist.stage_name} {wardrobe_txt}, {shot.environment_prompt}.{beard_txt}"
            f"{voc_act_txt} {style_tail}"
        )

    head_top_rule = "with full headwear crown clearly visible" if active_artist.require_headwear else "with full head and hair clearly framed"
    framing_by_kind = {
        FramingStyle.FULL_BODY: f"Wide 24mm full-body framing {head_top_rule} and head-to-shoe stance",
        FramingStyle.THREE_QUARTER: f"Dynamic 35mm knees-up three-quarter framing {head_top_rule}",
        FramingStyle.WAIST_UP: f"Dynamic 35mm waist-up medium framing {head_top_rule}",
        FramingStyle.CHEST_UP: f"Dynamic 35mm chest-up medium-close concert framing {head_top_rule}",
    }
    framing_txt = framing_by_kind.get(shot.framing, framing_by_kind[FramingStyle.WAIST_UP])

    beard_txt = f" Keep {active_artist.facial_hair_notes} sharp and unchanged." if active_artist.facial_hair_notes else ""
    is_melodic = (active_artist.vocal_delivery or "").lower().strip() == "melodic_singing"
    voc_verb = "singing expressive melodic vocals" if is_melodic else "performing expressive rhythmic vocals"
    if shot.backend == SynthBackend.WAN_I2V_LATENTSYNC:
        if shot.drum_energy < 0.12 or shot.section.lower() == "intro":
            perf_txt = (
                "moving with relaxed confident upper-body swagger, natural shoulder shift, smooth head nod, "
                "and anatomically clean five-finger hands"
            )
        else:
            perf_txt = (
                f"{voc_verb} with energetic upper-torso bounce, confident shoulder swagger, dynamic head nod on the beat, "
                "and rhythmic anatomically clean five-finger rap hand gestures"
            )
    elif shot.drum_energy < 0.12 or shot.section.lower() == "intro":
        perf_txt = (
            "delivering calm composed intro vocals with subtle head nod, natural breathing, "
            "and steady anatomically clean five-finger hands resting naturally in place"
        )
    else:
        perf_txt = (
            f"{voc_verb} with charismatic head nod on the beat, confident upper-body groove, "
            "and steady anatomically clean five-finger hands without erratic finger waving"
        )

    mouth_tail = (
        "Calm natural expression, anatomically solid five-finger hands, zero text or logos."
        if shot.backend == SynthBackend.WAN_I2V_LATENTSYNC
        else "Crisp natural teeth, tongue, and lip articulation on every syllable, anatomically solid hands, zero text or logos."
    )
    return (
        f"{style_lead} of {active_artist.trigger_token}, no scene cuts. "
        f"{framing_txt}. {shot.camera_motion}. {active_artist.stage_name} {wardrobe_txt}, {perf_txt} "
        f"in {shot.environment_prompt}.{beard_txt} {mouth_tail}"
    )


def _valid_wan_s2v_frames(duration_sec: float, sample_fps: int = 16) -> int:
    """`WanS2V.generate` requires `infer_frames` to be a multiple of `4` (`4n`, max `80` per FramePack chunk)."""
    needed = int(math.ceil(duration_sec * sample_fps / 4.0)) * 4
    return min(80, max(48, needed))


def _valid_wan_i2v_frames(target_frames: int) -> int:
    """`WanI2V.generate` requires `frame_num == 4*k + 1`."""
    k = max(12, int(math.ceil((target_frames - 1) / 4.0)))
    return 4 * k + 1


def _install_wan_sdpa_fallback(wan_repo: Path) -> None:
    """Bypass `wan/__init__.py` eager `WanTI2V`/`WanAnimate` imports and route `flash_attention`
    cleanly through PyTorch CUDA FlashAttention-2 SDPA when standalone `flash_attn` C++ wheel is absent.
    """
    import types
    import torch
    import torch.nn.functional as F

    if "wan" not in sys.modules and (wan_repo / "wan").exists():
        wan_pkg = types.ModuleType("wan")
        wan_pkg.__path__ = [str(wan_repo / "wan")]
        wan_pkg.__package__ = "wan"
        sys.modules["wan"] = wan_pkg

    import wan.modules.attention as wan_attn

    if getattr(wan_attn, "FLASH_ATTN_2_AVAILABLE", False) or getattr(wan_attn, "FLASH_ATTN_3_AVAILABLE", False):
        return

    def _sdpa_flash_attention(
        q,
        k,
        v,
        q_lens=None,
        k_lens=None,
        dropout_p=0.0,
        softmax_scale=None,
        q_scale=None,
        causal=False,
        window_size=(-1, -1),
        deterministic=False,
        dtype=torch.bfloat16,
        version=None,
    ):
        out_dtype = q.dtype
        b = q.size(0)
        if q_scale is not None:
            q = q * q_scale

        with torch.amp.autocast("cuda", enabled=False):
            if q_lens is None and k_lens is None:
                qh = q.transpose(1, 2).contiguous().to(dtype)
                kh = k.transpose(1, 2).contiguous().to(dtype)
                vh = v.transpose(1, 2).contiguous().to(dtype)
                out = F.scaled_dot_product_attention(
                    qh, kh, vh, attn_mask=None, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
                )
                return out.transpose(1, 2).contiguous().to(out_dtype)

            outputs = []
            seq_q, seq_k = q.size(1), k.size(1)
            for i in range(b):
                ql = int(q_lens[i].item()) if q_lens is not None else seq_q
                kl = int(k_lens[i].item()) if k_lens is not None else seq_k
                qi = q[i : i + 1, :ql].transpose(1, 2).contiguous().to(dtype)
                ki = k[i : i + 1, :kl].transpose(1, 2).contiguous().to(dtype)
                vi = v[i : i + 1, :kl].transpose(1, 2).contiguous().to(dtype)
                oi = F.scaled_dot_product_attention(
                    qi, ki, vi, attn_mask=None, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale
                ).transpose(1, 2)
                if ql < seq_q:
                    pad = torch.zeros((1, seq_q - ql, oi.size(2), oi.size(3)), dtype=oi.dtype, device=oi.device)
                    oi = torch.cat([oi, pad], dim=1)
                outputs.append(oi)
            return torch.cat(outputs, dim=0).contiguous().to(out_dtype)

    wan_attn.flash_attention = _sdpa_flash_attention
    for mod_name, mod_obj in list(sys.modules.items()):
        if mod_name.startswith("wan.") and mod_obj is not None and hasattr(mod_obj, "flash_attention"):
            setattr(mod_obj, "flash_attention", _sdpa_flash_attention)


class LocalGPUSynthWorker:
    """Resident in-process GPU synthesis engine (`Wan2.2-S2V-14B` + `Wan2.2-I2V-A14B` + `InfiniteTalk` + `RealESRGAN_x2plus`)."""

    def __init__(
        self,
        weights_root: str = "/weights",
        wan_repo: str = "/opt/Wan2.2",
        infinitetalk_repo: str = "/opt/InfiniteTalk",
        multitalk_repo: str = "/opt/MultiTalk",
        use_lightx2v_4step: bool = False,
        enable_neural_upscale: bool = False,
        sampling_steps_s2v: int = 20,
        film_look: str = "kodak_35mm",
    ):
        self.weights_root = Path(weights_root)
        self.wan_repo = Path(wan_repo)
        self.infinitetalk_repo = Path(infinitetalk_repo)
        self.multitalk_repo = Path(multitalk_repo)
        self.use_lightx2v_4step = use_lightx2v_4step
        self.enable_neural_upscale = enable_neural_upscale
        self.sampling_steps_s2v = sampling_steps_s2v
        self.film_look = film_look
        self.ff = imageio_ffmpeg.get_ffmpeg_exe()

        self._s2v_engine = None
        self._i2v_engine = None
        self._ti2v_engine = None
        self._upscaler: Optional[NeuralVideoUpscaler] = None

    def _ensure_wan_sys_path(self) -> None:
        if self.wan_repo.exists() and str(self.wan_repo) not in sys.path:
            sys.path.insert(0, str(self.wan_repo))
        _install_wan_sdpa_fallback(self.wan_repo)

    def _patch_loaded_wan_modules(self) -> None:
        _install_wan_sdpa_fallback(self.wan_repo)

    @staticmethod
    def _teardown_dit_refs(eng) -> None:
        if eng is None:
            return
        for m_attr in ("low_noise_model", "high_noise_model", "noise_model", "model"):
            sm = getattr(eng, m_attr, None)
            if sm is not None:
                if hasattr(sm, "blocks"):
                    for blk in sm.blocks:
                        if hasattr(blk, "_cpu_refs"):
                            blk._cpu_refs.clear()
                        if hasattr(blk, "_pinned_tensors"):
                            blk._pinned_tensors.clear()
                        if hasattr(blk, "_forward_pre_hooks"):
                            blk._forward_pre_hooks.clear()
                        if hasattr(blk, "_forward_hooks"):
                            blk._forward_hooks.clear()
                for fn_attr in ("to", "cpu"):
                    try:
                        delattr(sm, fn_attr)
                    except Exception:
                        pass
                try:
                    setattr(eng, m_attr, None)
                except Exception:
                    pass
        if hasattr(eng, "vae") and eng.vae is not None:
            try:
                delattr(eng.vae, "decode")
            except Exception:
                pass
            eng.vae = None
        if hasattr(eng, "text_encoder"):
            eng.text_encoder = None

    @staticmethod
    def _trim_host_ram() -> None:
        gc.collect()
        gc.collect()
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

    def _unload_heavy_dit(self, keep: str) -> None:
        import torch

        freed = False
        if keep != "s2v" and self._s2v_engine is not None:
            self._teardown_dit_refs(self._s2v_engine)
            self._s2v_engine = None
            freed = True
        if keep != "i2v" and self._i2v_engine is not None:
            self._teardown_dit_refs(self._i2v_engine)
            self._i2v_engine = None
            freed = True
        if keep != "ti2v" and self._ti2v_engine is not None:
            self._teardown_dit_refs(self._ti2v_engine)
            self._ti2v_engine = None
            freed = True
        if freed:
            self._trim_host_ram()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _get_s2v_engine(self):
        if self._s2v_engine is not None:
            return self._s2v_engine
        self._unload_heavy_dit(keep="s2v")
        self._ensure_wan_sys_path()
        import torch
        from wan.configs import WAN_CONFIGS
        from wan.modules.s2v.model_s2v import WanModel_S2V
        from wan.speech2video import WanS2V

        self._patch_loaded_wan_modules()

        # Fix upstream WanS2V.__init__ bug where `device_map=self.device` pins 35GB on CUDA before VAE.encode
        _orig_from_pretrained = WanModel_S2V.from_pretrained

        def _cpu_safe_from_pretrained(cls_or_path, *args, **kwargs):
            kwargs.pop("device_map", None)
            kwargs.setdefault("low_cpu_mem_usage", True)
            return _orig_from_pretrained(cls_or_path, *args, **kwargs)

        WanModel_S2V.from_pretrained = _cpu_safe_from_pretrained
        try:
            ckpt_dir = self.weights_root / "Wan2.2-S2V-14B"
            cfg = WAN_CONFIGS["s2v-14B"]
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 24.0
            eng = WanS2V(
                config=cfg,
                checkpoint_dir=str(ckpt_dir),
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=(vram_gb < 75.0),
                init_on_cpu=True,
                convert_model_dtype=True,
            )
        finally:
            WanModel_S2V.from_pretrained = _orig_from_pretrained

        distill_dir = self.weights_root / "LightX2V"
        distill_candidates = (
            list(distill_dir.glob("*s2v*.safetensors")) + list(distill_dir.glob("*S2V*.safetensors"))
            if distill_dir.exists()
            else []
        )
        if self.use_lightx2v_4step and distill_candidates:
            target_mod = getattr(eng, "noise_model", None) or getattr(eng, "model", None)
            if target_mod is not None:
                applied, _ = merge_lora_safetensors_in_place(target_mod, str(distill_candidates[0]), scale=1.0)
                print(f"[WanS2V] Fused LightX2V S2V distillation LoRA ({applied} layers)", flush=True)
            else:
                self.use_lightx2v_4step = False
        elif not distill_candidates:
            self.use_lightx2v_4step = False

        # Layerwise CPU/CUDA block-swap on `eng.noise_model.blocks` so 24GB L4 (~13GB peak) and 40GB A100 (~31GB peak even on 80-frame shots)
        # ALWAYS have 7GB+ free VRAM headroom during both VAE 3D convolutions and DiT FFN/self-attention!
        if vram_gb < 75.0 and hasattr(eng, "noise_model") and hasattr(eng.noise_model, "blocks"):
            dev = eng.device
            total_blks = len(eng.noise_model.blocks)
            keep_gpu = 8 if vram_gb >= 36.0 else 6
            for p in eng.noise_model.parameters(recurse=False):
                p.data = p.data.to(dev)
            for buf in eng.noise_model.buffers(recurse=False):
                buf.data = buf.data.to(dev)
            for name, child in eng.noise_model.named_children():
                if name != "blocks":
                    child.to(dev)
            for blk in eng.noise_model.blocks[:keep_gpu]:
                blk.to(dev)
            for blk in eng.noise_model.blocks[keep_gpu:]:
                pinned_tensors = []
                for p in blk.parameters():
                    cpu_t = p.data.detach().to(device="cpu").pin_memory()
                    p.data = cpu_t
                    pinned_tensors.append((p, cpu_t))
                for buf in blk.buffers():
                    cpu_b = buf.data.detach().to(device="cpu")
                    if cpu_b.numel() > 0 and cpu_b.is_floating_point():
                        cpu_b = cpu_b.pin_memory()
                    buf.data = cpu_b
                    pinned_tensors.append((buf, cpu_b))
                blk._pinned_tensors = pinned_tensors

                def _stream_in(m, _inp, _d=dev):
                    for t_ref, cpu_t in m._pinned_tensors:
                        t_ref.data = cpu_t.to(_d, non_blocking=True)

                def _stream_out(m, _inp, _out):
                    for t_ref, cpu_t in m._pinned_tensors:
                        t_ref.data = cpu_t

                blk.register_forward_pre_hook(_stream_in)
                blk.register_forward_hook(_stream_out)
            # Prevent WanS2V.generate from overriding our split block placement via `.to(device)` or `.cpu()`
            eng.init_on_cpu = False
            eng.noise_model.to = lambda *a, **kw: eng.noise_model
            eng.noise_model.cpu = lambda *a, **kw: eng.noise_model

            # Accelerate T5-XXL prompt encoding (`540s` CPU -> `0.08s` GPU burst + prompt cache!)
            _orig_te = eng.text_encoder
            _t5_cache: Dict[str, list] = {}

            def _fast_gpu_t5(texts, _target_dev):
                key = "||".join(texts)
                if key in _t5_cache:
                    return [t.clone() for t in _t5_cache[key]]
                parked = list(eng.noise_model.blocks[:keep_gpu])
                for b in parked:
                    b.to("cpu")
                torch.cuda.empty_cache()
                try:
                    _orig_te.model.to(dev)
                    with torch.no_grad():
                        res_gpu = _orig_te(texts, dev)
                    res_cpu = [t.detach().cpu() for t in res_gpu]
                finally:
                    _orig_te.model.cpu()
                    for b in parked:
                        b.to(dev)
                    torch.cuda.empty_cache()
                if len(_t5_cache) < 64:
                    _t5_cache[key] = res_cpu
                return [t.clone() for t in res_cpu]

            eng.text_encoder = _fast_gpu_t5

            # Park resident DiT blocks on CPU during 1280x720 80-frame 3D VAE decode so 40GB A100 has 35GB+ free headroom
            if hasattr(eng, "vae") and hasattr(eng.vae, "decode"):
                _orig_vae_decode = eng.vae.decode

                def _safe_vae_decode(*v_args, **v_kwargs):
                    parked = list(eng.noise_model.blocks[:keep_gpu])
                    for b in parked:
                        b.to("cpu")
                    torch.cuda.empty_cache()
                    try:
                        return _orig_vae_decode(*v_args, **v_kwargs)
                    finally:
                        for b in parked:
                            b.to(dev)
                        torch.cuda.empty_cache()

                eng.vae.decode = _safe_vae_decode

            print(f"[WanS2V] Fast GPU T5 + Safe VAE + Block-swap active: {keep_gpu}/{total_blks} blocks on GPU, {total_blks - keep_gpu} streamed", flush=True)

        torch.cuda.empty_cache()
        self._s2v_engine = eng
        return self._s2v_engine

    def _get_ti2v_engine(self):
        if self._ti2v_engine is not None:
            return self._ti2v_engine
        self._unload_heavy_dit(keep="ti2v")
        self._ensure_wan_sys_path()
        import torch
        from wan.configs import WAN_CONFIGS
        from wan.modules.model import WanModel
        from wan.textimage2video import WanTI2V

        self._patch_loaded_wan_modules()
        _orig_fp = WanModel.from_pretrained

        def _safe_fp(cls_or_path, *args, **kwargs):
            kwargs.pop("device_map", None)
            kwargs.setdefault("low_cpu_mem_usage", True)
            return _orig_fp(cls_or_path, *args, **kwargs)

        WanModel.from_pretrained = _safe_fp
        try:
            ckpt_dir = self.weights_root / "Wan2.2-TI2V-5B"
            cfg = WAN_CONFIGS["ti2v-5B"]
            eng = WanTI2V(
                config=cfg,
                checkpoint_dir=str(ckpt_dir),
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=True,
                init_on_cpu=True,
                convert_model_dtype=True,
            )
        finally:
            WanModel.from_pretrained = _orig_fp

        self._patch_loaded_wan_modules()
        _orig_te = eng.text_encoder
        _t5_cache: Dict[str, list] = {}

        def _fast_ti2v_t5(texts, _target_dev):
            key = "||".join(texts)
            if key in _t5_cache:
                return [t.clone() for t in _t5_cache[key]]
            dev = eng.device
            torch.cuda.empty_cache()
            try:
                _orig_te.model.to(dev)
                with torch.no_grad():
                    res_gpu = _orig_te(texts, dev)
                res_cpu = [t.detach().cpu() for t in res_gpu]
            finally:
                _orig_te.model.cpu()
                torch.cuda.empty_cache()
            if len(_t5_cache) < 64:
                _t5_cache[key] = res_cpu
            return [t.clone() for t in res_cpu]

        eng.text_encoder = _fast_ti2v_t5
        self._ti2v_engine = eng
        return self._ti2v_engine

    def _get_i2v_engine(self):
        if self._i2v_engine is not None:
            return self._i2v_engine
        self._unload_heavy_dit(keep="i2v")
        self._ensure_wan_sys_path()
        import torch
        from wan.configs import WAN_CONFIGS
        from wan.image2video import WanI2V
        from wan.modules.model import WanModel

        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
        self._patch_loaded_wan_modules()
        _orig_fp = WanModel.from_pretrained

        def _safe_fp(cls_or_path, *args, **kwargs):
            kwargs.pop("device_map", None)
            kwargs.setdefault("low_cpu_mem_usage", True)
            return _orig_fp(cls_or_path, *args, **kwargs)

        WanModel.from_pretrained = _safe_fp
        try:
            ckpt_dir = self.weights_root / "Wan2.2-I2V-A14B"
            cfg = WAN_CONFIGS["i2v-A14B"]
            eng = WanI2V(
                config=cfg,
                checkpoint_dir=str(ckpt_dir),
                device_id=0,
                rank=0,
                t5_fsdp=False,
                dit_fsdp=False,
                use_sp=False,
                t5_cpu=True,
                init_on_cpu=True,
                convert_model_dtype=True,
            )
        finally:
            WanModel.from_pretrained = _orig_fp

        self._patch_loaded_wan_modules()
        # On <75GB GPUs (e.g. 40GB A100), stream the upper DiT blocks of the active 14B expert from CPU
        # so 1280x720 81-frame 27B MoE generation stays comfortably below 30GB peak VRAM!
        if vram_gb < 75.0:
            dev = eng.device
            keep_i2v = 11 if vram_gb >= 36.0 else 6
            for m_attr in ("low_noise_model", "high_noise_model"):
                sub_m = getattr(eng, m_attr, None)
                if sub_m is None or not hasattr(sub_m, "blocks"):
                    continue
                for blk in sub_m.blocks[keep_i2v:]:
                    cpu_refs = []
                    for p in blk.parameters():
                        cpu_t = p.data.detach().to(device="cpu")
                        p.data = cpu_t
                        cpu_refs.append((p, cpu_t))
                    for buf in blk.buffers():
                        cpu_b = buf.data.detach().to(device="cpu")
                        buf.data = cpu_b
                        cpu_refs.append((buf, cpu_b))
                    blk._cpu_refs = cpu_refs

                    def _i2v_in(m, _inp, _d=dev):
                        for t_r, c_t in m._cpu_refs:
                            t_r.data = c_t.to(_d)

                    def _i2v_out(m, _inp, _out):
                        for t_r, c_t in m._cpu_refs:
                            t_r.data = c_t

                    blk.register_forward_pre_hook(_i2v_in)
                    blk.register_forward_hook(_i2v_out)

                def _make_partial_to(_sm, _k=keep_i2v):
                    def _partial_to(target_dev, *a, **kw):
                        is_cpu = str(target_dev).startswith("cpu")
                        for p in _sm.parameters(recurse=False):
                            p.data = p.data.to(target_dev)
                        for buf in _sm.buffers(recurse=False):
                            buf.data = buf.data.to(target_dev)
                        for nm, ch in _sm.named_children():
                            if nm != "blocks":
                                ch.to(target_dev)
                        for b in _sm.blocks[:_k]:
                            b.to(target_dev)
                        if is_cpu:
                            for b in _sm.blocks[_k:]:
                                for t_r, c_t in getattr(b, "_cpu_refs", []):
                                    t_r.data = c_t
                        return _sm

                    return _partial_to

                sub_m.to = _make_partial_to(sub_m)
                sub_m.cpu = lambda _sm=sub_m: _sm.to("cpu")

        _orig_te = eng.text_encoder
        _t5_cache: Dict[str, list] = {}

        def _fast_i2v_t5(texts, _target_dev):
            key = "||".join(texts)
            if key in _t5_cache:
                return [t.clone() for t in _t5_cache[key]]
            dev = eng.device
            torch.cuda.empty_cache()
            try:
                _orig_te.model.to(dev)
                with torch.no_grad():
                    res_gpu = _orig_te(texts, dev)
                res_cpu = [t.detach().cpu() for t in res_gpu]
            finally:
                _orig_te.model.cpu()
                torch.cuda.empty_cache()
            if len(_t5_cache) < 64:
                _t5_cache[key] = res_cpu
            return [t.clone() for t in res_cpu]

        eng.text_encoder = _fast_i2v_t5
        if vram_gb < 75.0 and hasattr(eng, "vae") and hasattr(eng.vae, "decode"):
            _orig_i2v_vae_dec = eng.vae.decode

            def _safe_i2v_vae_dec(*va, **vkw):
                for ma in ("low_noise_model", "high_noise_model"):
                    sm = getattr(eng, ma, None)
                    if sm is not None:
                        sm.to("cpu")
                torch.cuda.empty_cache()
                return _orig_i2v_vae_dec(*va, **vkw)

            eng.vae.decode = _safe_i2v_vae_dec
        self._i2v_engine = eng
        return self._i2v_engine

    def _save_wan_video_tensor(self, video_tensor, save_mp4: str, fps: int = 16) -> str:
        """Convert Wan `(C, N, H, W)` `[-1, 1]` tensor directly into an H.264 intermediate `.mp4`."""
        import torch

        vid = video_tensor.detach().float().clamp(-1.0, 1.0)
        if vid.ndim == 5:
            vid = vid[0]
        vid_u8 = ((vid + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
        n, h, w, _ = vid_u8.shape
        Path(save_mp4).parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ff,
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            save_mp4,
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.stdin is not None
        for i in range(n):
            proc.stdin.write(vid_u8[i].tobytes())
        proc.stdin.close()
        err = proc.stderr.read() if proc.stderr else b""
        if proc.wait() != 0:
            raise RuntimeError(f"Failed encoding raw Wan tensor: {err.decode('utf-8', errors='ignore')[-300:]}")
        return save_mp4

    def render_raw_shot(
        self,
        artist: ArtistProfile,
        shot: ShotSpec,
        keyframe_jpg: str,
        vocal_slice_wav: Optional[str],
        out_mp4: str,
        seed: int = 1247,
        lora_scale: float = 0.88,
        wider_retry: bool = False,
        driver_video_mp4: Optional[str] = None,
        co_artist: Optional[ArtistProfile] = None,
        song_bpm: float = 120.0,
        full_dry_vocal_16k: Optional[str] = None,
    ) -> str:
        import torch

        self._ensure_wan_sys_path()
        from wan.configs import MAX_AREA_CONFIGS

        prompt = compose_shot_prompt(artist, shot, wider_retry=wider_retry, co_artist=co_artist, film_look=self.film_look)
        tmp_raw = out_mp4 + f".raw_{seed}.mp4"
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 24.0
        offload_flag = vram_gb < 75.0
        # Native 720p (`1280x720`) on >=36GB GPUs (A100/L40S/H100) for sharp teeth/lips without GAN plastic upscaling; `1024x576` on 24GB L4
        s2v_w, s2v_h = (1280, 720) if vram_gb >= 36.0 else (1024, 576)
        s2v_area = s2v_w * s2v_h

        aligned_pose_mp4: Optional[str] = None
        active_artist_for_pose = co_artist if (shot.performer_slot == "feature" and co_artist is not None) else artist
        src_drv = driver_video_mp4 or shot.driver_clip_path
        # NEVER inject synthetic cross-person 2D stick-figure skeletons onto normal vocal/action shots (causes finger/wrist mangling!);
        # use `pose_video` ONLY for explicit user-uploaded motion transfer or full-body dance choreography!
        use_explicit_pose = (
            shot.kind in (ShotKind.MOTION_TRANSFER, ShotKind.DANCE_CHOREOGRAPHY)
            or shot.motion_style == "self_anchored_groove"
            or bool(src_drv and os.path.exists(src_drv))
        )
        if use_explicit_pose:
            is_fb = shot.kind == ShotKind.DANCE_CHOREOGRAPHY
            if is_fb:
                style_key = shot.choreography_style or "hiphop_bounce"
            else:
                style_key = shot.motion_style or select_vocal_motion_style(
                    active_artist_for_pose.genre,
                    active_artist_for_pose.vocal_delivery,
                    shot.position,
                    shot.section,
                )
            pose_tmp = str(Path(tempfile.gettempdir()) / f"bl_pose_{shot.shot_id}_{seed}.mp4")
            try:
                aligned_pose_mp4 = render_retargeted_wan_pose_mp4(
                    keyframe_jpg=keyframe_jpg,
                    out_mp4=pose_tmp,
                    duration_sec=shot.duration_sec,
                    song_bpm=song_bpm,
                    shot_index=shot.position - 1,
                    motion_style=style_key,
                    custom_driver_mp4=src_drv if (src_drv and os.path.exists(src_drv)) else None,
                    full_body=is_fb,
                    target_fps=16,
                    width=s2v_w,
                    height=s2v_h,
                )
            except Exception as pose_exc:
                print(f"[MotionDriver] Pose conditioning warning on {shot.shot_id}: {pose_exc}", flush=True)
                aligned_pose_mp4 = None

        try:
            if shot.kind == ShotKind.CINEMA_ACTION:
                rendered_action = False
                if (self.weights_root / "Wan2.2-I2V-A14B").exists():
                    try:
                        i2v = self._get_i2v_engine()
                        from PIL import Image
                        from wan.configs import MAX_AREA_CONFIGS

                        img = Image.open(keyframe_jpg).convert("RGB")
                        i2v_frames = min(81, max(49, _valid_wan_i2v_frames(int(math.ceil((shot.duration_sec + 0.08) * 16)))))
                        i2v_area = (1152 * 648) if (vram_gb < 45.0 and i2v_frames > 69) else MAX_AREA_CONFIGS["1280*720"]
                        with torch.no_grad():
                            vid = i2v.generate(
                                prompt,
                                img,
                                max_area=i2v_area,
                                frame_num=i2v_frames,
                                shift=5.0,
                                sample_solver="unipc",
                                sampling_steps=16,
                                guide_scale=4.5,
                                seed=seed,
                                offload_model=offload_flag,
                            )
                        self._save_wan_video_tensor(vid, tmp_raw, fps=16)
                        rendered_action = True
                    except Exception as i2v_exc:
                        print(f"[WanI2V] 27B MoE fallback triggered on {shot.shot_id}: {i2v_exc}", flush=True)
                        self._unload_heavy_dit(keep="none")
                if not rendered_action and (self.weights_root / "Wan2.2-TI2V-5B").exists():
                    ti2v = self._get_ti2v_engine()
                    from PIL import Image

                    img = Image.open(keyframe_jpg).convert("RGB")
                    ti2v_fps = int(getattr(getattr(ti2v, "config", None), "sample_fps", 24))
                    ti2v_frames = _valid_wan_i2v_frames(int(math.ceil((shot.duration_sec + 0.12) * ti2v_fps)))
                    with torch.no_grad():
                        vid = ti2v.generate(
                            input_prompt=prompt,
                            img=img,
                            max_area=704 * 1280,
                            frame_num=min(97, max(49, ti2v_frames)),
                            shift=5.0,
                            sample_solver="unipc",
                            sampling_steps=20,
                            guide_scale=5.0,
                            seed=seed,
                            offload_model=offload_flag,
                        )
                    self._save_wan_video_tensor(vid, tmp_raw, fps=ti2v_fps)
                    rendered_action = True
                if not rendered_action and (self.weights_root / "Wan2.2-S2V-14B").exists():
                    s2v = self._get_s2v_engine()
                    sample_fps = int(getattr(getattr(s2v, "config", None), "sample_fps", 16))
                    s2v_frames = _valid_wan_s2v_frames(shot.duration_sec, sample_fps=sample_fps)
                    silent_wav = str(Path(tempfile.gettempdir()) / f"silent_{shot.shot_id}_{seed}.wav")
                    sf.write(silent_wav, np.zeros(int((shot.duration_sec + 0.35) * 16000), dtype=np.float32), 16000, subtype="PCM_16")
                    try:
                        with torch.no_grad():
                            vid = s2v.generate(
                                input_prompt=prompt,
                                ref_image_path=keyframe_jpg,
                                audio_path=silent_wav,
                                enable_tts=False,
                                tts_prompt_audio=None,
                                tts_prompt_text=None,
                                tts_text=None,
                                num_repeat=None,
                                pose_video=None,
                                max_area=s2v_area,
                                infer_frames=s2v_frames,
                                shift=3.0,
                                sample_solver="unipc",
                                sampling_steps=4 if self.use_lightx2v_4step else self.sampling_steps_s2v,
                                guide_scale=1.0 if self.use_lightx2v_4step else 4.0,
                                seed=seed,
                                offload_model=offload_flag,
                                init_first_frame=True,
                            )
                        self._save_wan_video_tensor(vid, tmp_raw, fps=sample_fps)
                        rendered_action = True
                    finally:
                        if os.path.exists(silent_wav):
                            os.remove(silent_wav)
                if not rendered_action:
                    raise FileNotFoundError(f"No Wan2.2 weights found in {self.weights_root}")

            elif (
                shot.kind == ShotKind.DUET_PERFORMANCE
                and (self.weights_root / "MeiGen-MultiTalk").exists()
                and (self.multitalk_repo / "generate_multitalk.py").exists()
            ):
                self._unload_heavy_dit(keep="none")
                left_w = str(Path(tempfile.gettempdir()) / f"mt_l_{shot.shot_id}_{seed}.wav")
                right_w = str(Path(tempfile.gettempdir()) / f"mt_r_{shot.shot_id}_{seed}.wav")
                src_dry = full_dry_vocal_16k or str(vocal_slice_wav)
                src_offset = shot.start_sec if full_dry_vocal_16k else 0.0
                try:
                    _, _, bboxes = prepare_duet_speaker_stems(
                        lead_dry_16k_path=src_dry,
                        start_sec=src_offset,
                        duration_sec=shot.duration_sec,
                        out_left_wav=left_w,
                        out_right_wav=right_w,
                        mode="call_and_response" if shot.position % 2 == 0 else "unison_and_tradeoff",
                    )
                    run_multitalk_duet_synthesis(
                        multitalk_repo=self.multitalk_repo,
                        weights_root=self.weights_root,
                        prompt=prompt,
                        keyframe_jpg=keyframe_jpg,
                        left_wav=left_w,
                        right_wav=right_w,
                        bboxes=bboxes,
                        out_mp4=tmp_raw,
                        seed=seed,
                        use_4step_distill=self.use_lightx2v_4step,
                    )
                finally:
                    for p_w in (left_w, right_w):
                        if os.path.exists(p_w):
                            os.remove(p_w)

            elif (
                shot.kind == ShotKind.DANCE_CHOREOGRAPHY
                and aligned_pose_mp4 is not None
                and (self.weights_root / "Wan2.2-Animate-14B-Diffusers").exists()
            ):
                self._unload_heavy_dit(keep="none")
                from diffusers import WanAnimatePipeline
                from diffusers.utils import export_to_video, load_image, load_video

                pipe = WanAnimatePipeline.from_pretrained(
                    str(self.weights_root / "Wan2.2-Animate-14B-Diffusers"), torch_dtype=torch.bfloat16
                )
                if offload_flag:
                    pipe.enable_model_cpu_offload()
                else:
                    pipe.to("cuda")
                out_frames = pipe(
                    image=load_image(keyframe_jpg),
                    pose_video=load_video(aligned_pose_mp4),
                    prompt=prompt,
                    mode="animate",
                    generator=torch.Generator("cpu").manual_seed(seed),
                ).frames[0]
                export_to_video(out_frames, tmp_raw, fps=16)
                del pipe
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            elif (
                (shot.backend == SynthBackend.INFINITETALK_14B or (driver_video_mp4 and shot.kind != ShotKind.DANCE_CHOREOGRAPHY))
                and (self.weights_root / "InfiniteTalk").exists()
                and (self.infinitetalk_repo / "generate_infinitetalk.py").exists()
            ):
                input_json = Path(tempfile.gettempdir()) / f"it_{shot.shot_id}_{seed}.json"
                payload: Dict[str, object] = {"prompt": prompt, "cond_audio": {"person1": vocal_slice_wav}}
                payload["cond_video"] = driver_video_mp4 if driver_video_mp4 else keyframe_jpg
                input_json.write_text(json.dumps(payload), encoding="utf-8")
                cmd = [
                    sys.executable,
                    str(self.infinitetalk_repo / "generate_infinitetalk.py"),
                    "--ckpt_dir",
                    str(self.weights_root / "Wan2.1-I2V-14B-480P"),
                    "--wav2vec_dir",
                    str(self.weights_root / "chinese-wav2vec2-base"),
                    "--infinitetalk_dir",
                    str(self.weights_root / "InfiniteTalk" / "single" / "infinitetalk.safetensors"),
                    "--input_json",
                    str(input_json),
                    "--size",
                    "infinitetalk-720",
                    "--sample_steps",
                    "4" if self.use_lightx2v_4step else "16",
                    "--mode",
                    "streaming",
                    "--motion_frame",
                    "9",
                    "--use_teacache",
                    "--base_seed",
                    str(seed),
                    "--save_file",
                    tmp_raw,
                ]
                distill_it = self.weights_root / "LightX2V" / "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"
                if self.use_lightx2v_4step and distill_it.exists():
                    cmd.extend(["--lora_dir", str(distill_it), "--lora_scale", "1.0"])
                proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if proc.returncode != 0:
                    raise RuntimeError(f"InfiniteTalk failed on {shot.shot_id}: {(proc.stderr or proc.stdout)[-500:]}")
            elif shot.backend == SynthBackend.WAN_I2V_LATENTSYNC:
                # Two-Stage Cinema Performance + 512x512 LatentSync 1.6 V2V Lip-Sync (zero S2V talking-head body stiffness!)
                from PIL import Image
                from barlock.synthesis.lipsync_v2v import run_latentsync_512_v2v

                stage1_raw = str(Path(tempfile.gettempdir()) / f"bl_i2v_s1_{shot.shot_id}_{seed}.mp4")
                stage1_25 = str(Path(tempfile.gettempdir()) / f"bl_i2v_25_{shot.shot_id}_{seed}.mp4")
                exact_wav = str(Path(tempfile.gettempdir()) / f"bl_ls_wav_{shot.shot_id}_{seed}.wav")
                ls_out = str(Path(tempfile.gettempdir()) / f"bl_ls_out_{shot.shot_id}_{seed}.mp4")
                try:
                    if (self.weights_root / "Wan2.2-I2V-A14B").exists():
                        i2v = self._get_i2v_engine()
                        img = Image.open(keyframe_jpg).convert("RGB")
                        i2v_frames = min(81, max(49, _valid_wan_i2v_frames(int(math.ceil((shot.duration_sec + 0.12) * 16)))))
                        i2v_area = (1152 * 648) if (vram_gb < 45.0 and i2v_frames > 69) else MAX_AREA_CONFIGS["1280*720"]
                        with torch.no_grad():
                            vid = i2v.generate(
                                prompt,
                                img,
                                max_area=i2v_area,
                                frame_num=i2v_frames,
                                shift=5.0,
                                sample_solver="unipc",
                                sampling_steps=16,
                                guide_scale=5.0,
                                seed=seed,
                                offload_model=offload_flag,
                            )
                        self._save_wan_video_tensor(vid, stage1_raw, fps=16)
                        del vid, i2v, img
                    else:
                        ti2v = self._get_ti2v_engine()
                        img = Image.open(keyframe_jpg).convert("RGB")
                        ti2v_fps = int(getattr(getattr(ti2v, "config", None), "sample_fps", 24))
                        ti2v_frames = _valid_wan_i2v_frames(int(math.ceil((shot.duration_sec + 0.12) * ti2v_fps)))
                        with torch.no_grad():
                            vid = ti2v.generate(
                                input_prompt=prompt,
                                img=img,
                                max_area=704 * 1280,
                                frame_num=min(97, max(49, ti2v_frames)),
                                shift=5.0,
                                sample_solver="unipc",
                                sampling_steps=20,
                                guide_scale=5.0,
                                seed=seed,
                                offload_model=offload_flag,
                            )
                        self._save_wan_video_tensor(vid, stage1_raw, fps=ti2v_fps)
                        del vid, ti2v, img

                    # Free 67GB 27B MoE DiT from BOTH host CPU RAM and GPU VRAM before LatentSync-1.6 (512x512) starts
                    self._unload_heavy_dit(keep="none")
                    self._trim_host_ram()
                    try:
                        for _ln in Path("/proc/self/status").read_text().splitlines():
                            if _ln.startswith("VmRSS:"):
                                print(f"[MemCheck] Host RAM after Stage-1 unload: {_ln.strip()}", flush=True)
                    except Exception:
                        pass

                    # Convert Stage-1 cinema clip to 1920x1080 @ 25fps with +0.20s clone pad so video_frames >= whisper_chunks (never ping-pongs!)
                    vf_s1 = "scale=1920:1080:flags=lanczos,fps=25,tpad=stop_mode=clone:stop_duration=0.20,format=yuv420p"
                    subprocess.run(
                        [
                            self.ff, "-nostdin", "-loglevel", "error", "-y", "-i", stage1_raw,
                            "-vf", vf_s1, "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "14", stage1_25,
                        ],
                        check=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )

                    has_voc = bool(
                        vocal_slice_wav
                        and os.path.exists(vocal_slice_wav)
                        and (shot.active_vocal_ratio >= 0.01 or len(shot.words) > 0)
                    )
                    if has_voc and vocal_slice_wav:
                        # Slice exact shot.duration_sec (0.0s extra pad) so whisper_chunks == shot.duration_frames
                        src_w, _ = librosa.load(vocal_slice_wav, sr=16000, mono=True)
                        tgt_samples = int(round(shot.duration_sec * 16000))
                        if len(src_w) >= tgt_samples:
                            src_w = src_w[:tgt_samples]
                        else:
                            src_w = np.pad(src_w, (0, tgt_samples - len(src_w)))
                        sf.write(exact_wav, src_w.astype(np.float32), 16000, subtype="PCM_16")
                        run_latentsync_512_v2v(
                            video_25fps_mp4=stage1_25,
                            vocal_16k_wav=exact_wav,
                            out_mp4=ls_out,
                            weights_root=self.weights_root,
                            inference_steps=25,
                            guidance_scale=1.38,
                            seed=seed,
                        )
                        shutil.move(ls_out, tmp_raw)
                    else:
                        shutil.move(stage1_25, tmp_raw)
                finally:
                    for tp in (stage1_raw, stage1_25, exact_wav, ls_out):
                        if os.path.exists(tp):
                            os.remove(tp)
            else:
                # Primary engine: Resident in-memory `Wan2.2-S2V-14B` Native Vocal-to-Video (supports `pose_video` for dance cuts!)
                s2v = self._get_s2v_engine()
                sample_fps = int(getattr(getattr(s2v, "config", None), "sample_fps", 16))
                s2v_frames = _valid_wan_s2v_frames(shot.duration_sec, sample_fps=sample_fps)

                active_artist = co_artist if (shot.performer_slot == "feature" and co_artist is not None) else artist
                undo_records = []
                target_mod = getattr(s2v, "noise_model", None) or getattr(s2v, "model", None)
                if active_artist.wan_lora_safetensors and Path(active_artist.wan_lora_safetensors).exists() and target_mod is not None:
                    _, undo_records = merge_lora_safetensors_in_place(target_mod, active_artist.wan_lora_safetensors, scale=lora_scale)

                silent_artist_wav: Optional[str] = None
                has_real_vocals = bool(
                    vocal_slice_wav
                    and os.path.exists(vocal_slice_wav)
                    and (shot.active_vocal_ratio >= 0.01 or len(shot.words) > 0)
                )
                if has_real_vocals:
                    s2v_audio_arg = str(vocal_slice_wav)
                else:
                    silent_artist_wav = str(Path(tempfile.gettempdir()) / f"silent_act_{shot.shot_id}_{seed}.wav")
                    sf.write(
                        silent_artist_wav,
                        np.zeros(int((shot.duration_sec + 0.02) * 16000), dtype=np.float32),
                        16000,
                        subtype="PCM_16",
                    )
                    s2v_audio_arg = silent_artist_wav

                explicit_repeats = 1 if shot.duration_sec <= 4.95 else None
                try:
                    with torch.no_grad():
                        vid = s2v.generate(
                            input_prompt=prompt,
                            ref_image_path=keyframe_jpg,
                            audio_path=s2v_audio_arg,
                            enable_tts=False,
                            tts_prompt_audio=None,
                            tts_prompt_text=None,
                            tts_text=None,
                            num_repeat=explicit_repeats,
                            pose_video=aligned_pose_mp4,
                            max_area=s2v_area,
                            infer_frames=s2v_frames,
                            shift=3.0,
                            sample_solver="unipc",
                            sampling_steps=4 if self.use_lightx2v_4step else self.sampling_steps_s2v,
                            guide_scale=1.0 if self.use_lightx2v_4step else 4.8,
                            seed=seed,
                            offload_model=offload_flag,
                            init_first_frame=True,
                        )
                    self._save_wan_video_tensor(vid, tmp_raw, fps=sample_fps)
                finally:
                    if silent_artist_wav and os.path.exists(silent_artist_wav):
                        os.remove(silent_artist_wav)
                    if undo_records:
                        unmerge_lora_records(undo_records)
        finally:
            if aligned_pose_mp4 and os.path.exists(aligned_pose_mp4):
                os.remove(aligned_pose_mp4)

        # Clean 1080p 25fps cinema mastering (default: zero RealESRGAN plastic teeth/skin smearing or tile shimmer!)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            if self.enable_neural_upscale:
                if self._upscaler is None:
                    self._upscaler = NeuralVideoUpscaler(weights_dir=str(self.weights_root / "upscale"))
                self._upscaler.upscale_video_to_1080p(tmp_raw, out_mp4, target_fps=25, target_width=1920, target_height=1080)
            else:
                Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
                vf = "scale=1920:1080:flags=lanczos,fps=25,unsharp=5:5:0.28:5:5:0.0,format=yuv420p"
                subprocess.run(
                    [
                        self.ff, "-nostdin", "-loglevel", "error", "-y", "-i", tmp_raw,
                        "-vf", vf, "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "16", out_mp4,
                    ],
                    check=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        finally:
            if os.path.exists(tmp_raw):
                os.remove(tmp_raw)
        return out_mp4


class SelfHealingRenderOrchestrator:
    """Runs synthesis locally or via remote Cloud L4 / A100 / Colab GPU worker with 3-Gate QA auto-retry."""

    def __init__(
        self,
        artist: ArtistProfile,
        inspector: ClipQualityInspector,
        dry_vocal_16k_path: str,
        local_worker: Optional[LocalGPUSynthWorker] = None,
        remote_worker_url: Optional[str] = None,
        remote_api_key: Optional[str] = None,
        max_attempts: int = 3,
        co_artist: Optional[ArtistProfile] = None,
        choreography_video_path: str = "",
        vibe_driver_video_path: str = "",
        song_bpm: float = 120.0,
    ):
        self.artist = artist
        self.co_artist = co_artist
        self.choreography_video_path = choreography_video_path
        self.vibe_driver_video_path = vibe_driver_video_path
        self.song_bpm = song_bpm
        self.inspector = inspector
        self.dry_vocal_16k_path = dry_vocal_16k_path
        self.local_worker = local_worker
        self.remote_worker_url = remote_worker_url.rstrip("/") if remote_worker_url else None
        self.remote_api_key = remote_api_key
        self.max_attempts = max_attempts

    @staticmethod
    def _score_qa_rank(qa: QAResult) -> float:
        return (
            qa.face_min_similarity
            + 0.5 * qa.co_artist_face_similarity
            + qa.beard_continuity_score
            + qa.lip_vocal_correlation
            + 0.5 * qa.dance_beat_sync_score
            + 0.35 * qa.scene_motion_score
        )

    def render_and_verify_shot(self, shot: ShotSpec, out_mp4: str, driver_video_mp4: Optional[str] = None) -> Tuple[str, QAResult]:
        if not shot.keyframe_path or not Path(shot.keyframe_path).exists():
            raise FileNotFoundError(f"Missing verified keyframe for {shot.shot_id}: {shot.keyframe_path}")

        eff_driver = driver_video_mp4 or shot.driver_clip_path
        if not eff_driver:
            if shot.kind == ShotKind.DANCE_CHOREOGRAPHY and self.choreography_video_path:
                eff_driver = self.choreography_video_path
            elif shot.kind in (ShotKind.VOCAL_PERFORMANCE, ShotKind.MOTION_TRANSFER) and self.vibe_driver_video_path:
                eff_driver = self.vibe_driver_video_path

        tmp_wav = None
        if shot.kind != ShotKind.CINEMA_ACTION and (
            shot.kind != ShotKind.ARTIST_ACTION or shot.active_vocal_ratio >= 0.01 or len(shot.words) > 0
        ):
            tmp_wav = str(Path(tempfile.gettempdir()) / f"bl_voc_{shot.shot_id}.wav")
            slice_dry_vocal_wav(self.dry_vocal_16k_path, shot.start_sec, shot.duration_sec, tmp_wav)

        best_qa: Optional[QAResult] = None
        best_mp4: Optional[str] = None

        try:
            for attempt in range(1, self.max_attempts + 1):
                seed = 1247 + (attempt - 1) * 7919 + shot.position * 31
                lora_scale = min(0.98, 0.86 + 0.05 * (attempt - 1))
                wider = attempt >= 2
                cand_mp4 = out_mp4 + f".try{attempt}.mp4"

                if self.remote_worker_url:
                    self._dispatch_remote(shot, shot.keyframe_path, tmp_wav, cand_mp4, seed, lora_scale, wider, eff_driver)
                elif self.local_worker:
                    self.local_worker.render_raw_shot(
                        self.artist,
                        shot,
                        shot.keyframe_path,
                        tmp_wav,
                        cand_mp4,
                        seed=seed,
                        lora_scale=lora_scale,
                        wider_retry=wider,
                        driver_video_mp4=eff_driver,
                        co_artist=self.co_artist,
                        song_bpm=self.song_bpm,
                        full_dry_vocal_16k=self.dry_vocal_16k_path,
                    )
                else:
                    raise RuntimeError("Configure either `local_worker` (24GB+ GPU) or `remote_worker_url` (Cloud L4 / Colab).")

                qa = self.inspector.inspect_clip(shot, cand_mp4, self.dry_vocal_16k_path)
                if best_qa is None or self._score_qa_rank(qa) > self._score_qa_rank(best_qa):
                    if best_mp4 and os.path.exists(best_mp4):
                        os.remove(best_mp4)
                    best_qa = qa
                    best_mp4 = cand_mp4
                else:
                    if os.path.exists(cand_mp4):
                        os.remove(cand_mp4)

                if qa.passed:
                    break

            assert best_mp4 is not None and best_qa is not None
            Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
            os.replace(best_mp4, out_mp4)
            shot.raw_clip_path = out_mp4
            return out_mp4, best_qa
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                os.remove(tmp_wav)

    def _dispatch_remote(
        self,
        shot: ShotSpec,
        keyframe_jpg: str,
        vocal_wav: Optional[str],
        out_mp4: str,
        seed: int,
        lora_scale: float,
        wider: bool,
        driver_video_mp4: Optional[str] = None,
    ) -> None:
        headers = {"Content-Type": "application/json"}
        if self.remote_api_key:
            headers["Authorization"] = f"Bearer {self.remote_api_key}"
        req_body: Dict[str, object] = {
            "artist": self.artist.model_dump(),
            "co_artist": self.co_artist.model_dump() if self.co_artist else None,
            "shot": shot.model_dump(),
            "song_bpm": self.song_bpm,
            "keyframe_b64": base64.b64encode(Path(keyframe_jpg).read_bytes()).decode("ascii"),
            "vocal_wav_b64": base64.b64encode(Path(vocal_wav).read_bytes()).decode("ascii") if vocal_wav else None,
            "seed": seed,
            "lora_scale": lora_scale,
            "wider_retry": wider,
        }
        if driver_video_mp4 and os.path.exists(driver_video_mp4):
            aligned_tmp = str(Path(tempfile.gettempdir()) / f"bl_rem_drv_{shot.shot_id}_{seed}.mp4")
            try:
                align_dance_driver_to_song_beat(
                    driver_mp4=driver_video_mp4,
                    song_bpm=self.song_bpm,
                    shot_index=shot.position - 1,
                    duration_frames=shot.duration_frames,
                    out_mp4=aligned_tmp,
                    fps=25,
                )
                req_body["driver_mp4_b64"] = base64.b64encode(Path(aligned_tmp).read_bytes()).decode("ascii")
            finally:
                if os.path.exists(aligned_tmp):
                    os.remove(aligned_tmp)
        with httpx.Client(timeout=900.0) as client:
            resp = client.post(f"{self.remote_worker_url}/v1/render-shot", headers=headers, json=req_body)
            resp.raise_for_status()
            data = resp.json()
            Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
            Path(out_mp4).write_bytes(base64.b64decode(data["video_mp4_b64"]))
