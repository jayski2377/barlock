"""5-Stem `Mel-Band-RoFormer` + Neural De-Reverb + Center Solo Dry Lead Vocal Engine (MIT stack).

No silent fallbacks:
1. Full song separation uses `audio-separator`:
   - `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (#1 SDR vocal extractor) for raw vocals vs instrumental
   - `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` for neural room-reverb & slapback removal
   - `htdemucs_ft.yaml` on the instrumental stem for isolated `drums`, `bass`, and `other`
2. If `audio-separator` is missing and pre-split stems are not supplied, raises an explicit `RuntimeError`
   unless the caller explicitly requests `allow_dsp_fallback=True`.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

logger = logging.getLogger("barlock.audio.stems")

BS_ROFORMER_VOCAL_CKPT = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
MEL_ROFORMER_DEREVERB_CKPT = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
DEMUCS_FT_YAML = "htdemucs_ft.yaml"


def compute_vocal_activity_curve(wav_16k: np.ndarray, sr: int = 16000, hz: int = 50) -> np.ndarray:
    """Compute a `[0..1]` 50Hz vocal articulation envelope aligned to 20ms steps."""
    hop = sr // hz
    rms = librosa.feature.rms(y=wav_16k, frame_length=hop * 2, hop_length=hop, center=True)[0]
    ref = float(np.percentile(rms, 95.0)) + 1e-8
    act = np.clip(rms / ref, 0.0, 1.0).astype(np.float32)
    act[act < 0.045] = 0.0
    return act


def isolate_dry_lead_vocal(
    vocal_audio_path: str,
    out_wav_16k: str,
    out_wav_44k: str | None = None,
    use_neural_dereverb: bool = True,
    stereo_center_power: float = 2.2,
    reverb_floor_percentile: float = 18.0,
) -> Tuple[str, np.ndarray]:
    """Run neural `Mel-Band-RoFormer` De-Reverb (when installed) + M/S center solo isolation + 95Hz HPF."""
    src_for_dsp = vocal_audio_path
    out_dir = Path(out_wav_16k).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    if use_neural_dereverb:
        try:
            from audio_separator.separator import Separator  # type: ignore

            sep = Separator(output_dir=str(out_dir), output_format="WAV")
            sep.load_model(model_filename=MEL_ROFORMER_DEREVERB_CKPT)
            derev_files = sep.separate(vocal_audio_path)
            # Pick the `noreverb` / `dry` output stem produced by anvuew dereverb
            dry_cand = next(
                (f for f in derev_files if "noreverb" in f.lower() or "dry" in f.lower() or "no_reverb" in f.lower()),
                derev_files[0] if derev_files else None,
            )
            if dry_cand:
                full_cand = str(out_dir / os.path.basename(dry_cand))
                if os.path.exists(full_cand):
                    src_for_dsp = full_cand
        except ImportError:
            logger.info("audio-separator not installed locally; running M/S center + spectral de-reverb pass on %s", vocal_audio_path)

    y, _ = librosa.load(src_for_dsp, sr=44100, mono=False)
    if y.ndim == 2 and y.shape[0] == 2:
        mid = 0.5 * (y[0] + y[1])
        side = 0.5 * (y[0] - y[1])
        S_mid = librosa.stft(mid, n_fft=2048, hop_length=512)
        S_side = librosa.stft(side, n_fft=2048, hop_length=512)
        mag_m = np.abs(S_mid) + 1e-8
        mag_s = np.abs(S_side) + 1e-8
        center_mask = np.clip(mag_m / (mag_m + mag_s), 0.0, 1.0) ** stereo_center_power
        mono = librosa.istft(S_mid * center_mask, hop_length=512, length=mid.shape[-1])
    else:
        mono = y if y.ndim == 1 else np.mean(y, axis=0)

    sos_hp = signal.butter(4, 95.0, btype="highpass", fs=44100, output="sos")
    mono = signal.sosfiltfilt(sos_hp, mono).astype(np.float32)

    S = librosa.stft(mono, n_fft=2048, hop_length=441)
    mag = np.abs(S)
    phase = np.exp(1j * np.angle(S))
    reverb_est = signal.lfilter([0.06], [1.0, -0.94], mag, axis=1)
    clean_mag = np.maximum(0.0, mag - 0.48 * reverb_est)

    frame_rms = np.sqrt(np.mean(clean_mag**2, axis=0) + 1e-12)
    peak_rms = np.percentile(frame_rms, 96.0) + 1e-8
    norm_env = frame_rms / peak_rms
    floor_thr = max(0.032, float(np.percentile(norm_env, reverb_floor_percentile)) * 1.30)
    gate = np.clip((norm_env - floor_thr) / max(0.04, floor_thr * 0.9), 0.0, 1.0) ** 1.5
    gate_smooth = signal.convolve(gate, np.hanning(5) / np.sum(np.hanning(5)), mode="same")

    dry_44k = librosa.istft(clean_mag * gate_smooth[None, :] * phase, hop_length=441, length=mono.shape[-1])
    peak = float(np.max(np.abs(dry_44k)) + 1e-8)
    dry_44k = (dry_44k / peak * 0.92).astype(np.float32)

    if out_wav_44k:
        Path(out_wav_44k).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_wav_44k, dry_44k, 44100, subtype="PCM_16")

    dry_16k = librosa.resample(dry_44k, orig_sr=44100, target_sr=16000).astype(np.float32)
    sf.write(out_wav_16k, dry_16k, 16000, subtype="PCM_16")
    return out_wav_16k, compute_vocal_activity_curve(dry_16k, sr=16000, hz=50)


def separate_song_stems(
    master_audio_path: str,
    out_dir: str,
    allow_dsp_fallback: bool = False,
) -> Dict[str, str]:
    """Separate a full song mix into `vocals`, `lead_dry`, `drums`, `bass`, and `other` via `BS-RoFormer` + `Demucs`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem_paths = {
        "vocals": str(out / "vocals.wav"),
        "lead_dry": str(out / "lead_dry_16k.wav"),
        "lead_dry_44k": str(out / "lead_dry_44k.wav"),
        "drums": str(out / "drums.wav"),
        "bass": str(out / "bass.wav"),
        "other": str(out / "other.wav"),
    }

    if all(os.path.exists(stem_paths[k]) for k in ("vocals", "lead_dry", "drums", "bass")):
        return stem_paths

    try:
        from audio_separator.separator import Separator  # type: ignore

        # Stage 1: BS-RoFormer SOTA Vocal vs Instrumental split (SDR 12.97)
        sep_voc = Separator(output_dir=str(out), output_format="WAV")
        sep_voc.load_model(model_filename=BS_ROFORMER_VOCAL_CKPT)
        v_files = sep_voc.separate(master_audio_path)
        inst_wav = master_audio_path
        for f in v_files:
            fp = out / os.path.basename(f)
            low = fp.name.lower()
            if "vocal" in low:
                os.replace(fp, stem_paths["vocals"])
            elif "inst" in low or "other" in low:
                inst_target = out / "instrumental_roformer.wav"
                os.replace(fp, inst_target)
                inst_wav = str(inst_target)

        # Stage 2: Demucs-FT on the clean instrumental for Drums / Bass / Other
        sep_inst = Separator(output_dir=str(out), output_format="WAV")
        sep_inst.load_model(model_filename=DEMUCS_FT_YAML)
        d_files = sep_inst.separate(inst_wav)
        for f in d_files:
            fp = out / os.path.basename(f)
            low = fp.name.lower()
            if "drum" in low:
                os.replace(fp, stem_paths["drums"])
            elif "bass" in low:
                os.replace(fp, stem_paths["bass"])
            elif "other" in low:
                os.replace(fp, stem_paths["other"])
            elif fp.exists():
                fp.unlink(missing_ok=True)
    except Exception as exc:
        if not allow_dsp_fallback:
            raise RuntimeError(
                f"Neural stem separation failed ({exc}). Install `audio-separator[gpu]` or pass pre-split stems."
            ) from exc
        logger.warning("Running explicit DSP stem fallback because allow_dsp_fallback=True: %s", exc)
        y, _ = librosa.load(master_audio_path, sr=44100, mono=False)
        mono = y if y.ndim == 1 else np.mean(y, axis=0)
        harm, perc = librosa.effects.hpss(mono, margin=(1.4, 2.2))
        sos_bass = signal.butter(4, 150.0, btype="lowpass", fs=44100, output="sos")
        bass = signal.sosfiltfilt(sos_bass, mono).astype(np.float32)
        sos_voc = signal.butter(4, [130.0, 9500.0], btype="bandpass", fs=44100, output="sos")
        voc = signal.sosfiltfilt(sos_voc, harm).astype(np.float32)
        sf.write(stem_paths["vocals"], voc, 44100, subtype="PCM_16")
        sf.write(stem_paths["drums"], perc.astype(np.float32), 44100, subtype="PCM_16")
        sf.write(stem_paths["bass"], bass, 44100, subtype="PCM_16")
        sf.write(stem_paths["other"], (harm - 0.5 * voc).astype(np.float32), 44100, subtype="PCM_16")

    isolate_dry_lead_vocal(stem_paths["vocals"], stem_paths["lead_dry"], stem_paths["lead_dry_44k"])
    return stem_paths
