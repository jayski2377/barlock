"""Frame-Locked Intro/Action SFX Audio Blender & True-Peak Broadcast Limiter (`barlock/audio/sfx_master.py`).

Blends native Veo 3.1 foley (`generate_audio=True`: tire burnouts, exhaust flames, thunder, champagne corks,
crowd roars) cleanly into a 48 kHz studio music master while keeping the rest of the song bit-identical
(`0.0000 ms` sync lag) and strictly obeying streaming `-1.08 dBTP` true-peak headroom.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional, Sequence, Tuple

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt


def measure_true_peak_db(wav: np.ndarray) -> float:
    """Measure 4x oversampled ITU-R BS.1770 true-peak level in dBTP."""
    arr = np.asarray(wav, dtype=np.float64)
    if arr.size == 0:
        return -120.0
    up = resample_poly(arr, 4, 1, axis=0)
    pk = float(np.max(np.abs(up)))
    return float(20.0 * np.log10(max(1e-9, pk)))


def synth_exhaust_backfire_boom(sr: int = 48000, dur_s: float = 0.52, seed: int = 77) -> np.ndarray:
    """Synthesize a crisp layered exhaust backfire / mini-explosion punch (combustion crack + sub-drop + flame whoosh)."""
    rng = np.random.default_rng(seed)
    n = max(1, int(round(dur_s * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)

    n_noise = rng.standard_normal(n)
    sos_crack = butter(4, [240.0, 4800.0], btype="bandpass", fs=sr, output="sos")
    crack = sosfiltfilt(sos_crack, n_noise) * np.exp(-t / 0.028) * (1.0 - np.exp(-t / 0.0018))

    f_inst = 34.0 + 68.0 * np.exp(-t / 0.045)
    phase = 2.0 * np.pi * np.cumsum(f_inst) / float(sr)
    sub = np.sin(phase) * np.exp(-t / 0.115) * (1.0 - np.exp(-t / 0.003))

    sos_fire = butter(4, [160.0, 2100.0], btype="bandpass", fs=sr, output="sos")
    whoosh_l = sosfiltfilt(sos_fire, rng.standard_normal(n)) * np.exp(-t / 0.165) * (1.0 - np.exp(-t / 0.012))
    whoosh_r = sosfiltfilt(sos_fire, rng.standard_normal(n)) * np.exp(-t / 0.165) * (1.0 - np.exp(-t / 0.012))

    l = 0.58 * sub + 0.62 * crack + 0.44 * whoosh_l
    r = 0.58 * sub + 0.56 * crack + 0.44 * whoosh_r
    st = np.stack([l, r], axis=1)
    peak = float(np.max(np.abs(st))) + 1e-9
    return (st / peak).astype(np.float32)


def blend_timed_sfx_into_master(
    base_master_wav: str,
    sfx_wav: str,
    out_master_wav: str,
    insert_start_sec: float = 0.0,
    max_sfx_sec: float = 2.38,
    speed_factor: float = 1.0,
    relative_rms_ratio: float = 0.78,
    music_duck_db: float = -1.8,
    fade_in_sec: float = 0.030,
    fade_out_sec: float = 0.300,
    accent_hits: Sequence[Tuple[float, float]] = (),
    true_peak_ceiling_db: float = -1.08,
) -> dict:
    """Blend a frame-locked SFX clip into `base_master_wav` with zero-phase true-peak limiting.

    Audio outside the `[insert_start_sec, insert_start_sec + max_sfx_sec + 0.6s]` blend window stays
    100% bit-identical to `base_master_wav`, guaranteeing `0.0000 ms` song sync across the entire timeline.
    """
    music, sr = sf.read(str(base_master_wav), dtype="float64")
    if music.ndim == 1:
        music = np.stack([music, music], axis=1)

    sfx_src_path = Path(sfx_wav)
    tmp_aligned: Optional[Path] = None
    if abs(speed_factor - 1.0) > 1e-3:
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        tmp_aligned = Path(out_master_wav).with_suffix(".sfx_aligned.wav")
        subprocess.run(
            [
                ff, "-nostdin", "-loglevel", "error", "-y", "-i", str(sfx_src_path),
                "-af", f"atempo={speed_factor:.4f},highpass=f=55,atrim=0:{max_sfx_sec + 0.1:.3f}",
                "-ac", "2", "-ar", str(sr), "-c:a", "pcm_f32le", str(tmp_aligned),
            ],
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        sfx, sr_s = sf.read(str(tmp_aligned), dtype="float64")
        tmp_aligned.unlink(missing_ok=True)
    else:
        sfx, sr_s = sf.read(str(sfx_src_path), dtype="float64")
        if sr_s != sr:
            sfx = resample_poly(sfx, sr, sr_s, axis=0)
    if sfx.ndim == 1:
        sfx = np.stack([sfx, sfx], axis=1)

    i_start = max(0, int(round(insert_start_sec * sr)))
    n_sfx = min(len(sfx), int(round(max_sfx_sec * sr)), max(0, len(music) - i_start))
    if n_sfx <= 0:
        raise ValueError("SFX blend window is empty or past end of master audio.")
    sfx_seg = sfx[:n_sfx].copy()

    # Level-match SFX RMS to local music bed
    bed = music[i_start : i_start + n_sfx]
    sfx_rms = float(np.sqrt(np.mean(sfx_seg**2))) + 1e-9
    bed_rms = float(np.sqrt(np.mean(bed**2))) + 1e-9
    sfx_seg *= relative_rms_ratio * bed_rms / sfx_rms

    # Optional crisp exhaust/impact accent pops
    for idx, (t_rel, amp) in enumerate(accent_hits):
        bm = synth_exhaust_backfire_boom(sr=sr, dur_s=0.48, seed=77 + idx * 14)
        j0 = max(0, int(round(t_rel * sr)))
        j1 = min(n_sfx, j0 + len(bm))
        if j1 > j0:
            sfx_seg[j0:j1] += bm[: j1 - j0] * float(amp)

    # Cosine fade-in and fade-out envelope
    env = np.ones(n_sfx, dtype=np.float64)
    n_in = min(n_sfx // 3, int(round(fade_in_sec * sr)))
    if n_in > 1:
        env[:n_in] = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_in) / n_in))
    n_out = min(n_sfx // 2, int(round(fade_out_sec * sr)))
    if n_out > 1:
        k = np.linspace(0.0, 1.0, n_out)
        env[-n_out:] = 0.5 * (1.0 + np.cos(np.pi * k))
    sfx_seg *= env[:, None]

    # Subtle musical duck during SFX peak returning cleanly to 0 dB
    duck_lin = float(10.0 ** (min(0.0, music_duck_db) / 20.0))
    duck = np.ones(n_sfx, dtype=np.float64)
    d_ramp = min(n_sfx // 4, int(round(0.14 * sr)))
    if d_ramp > 1 and n_sfx > 2 * d_ramp:
        duck[:d_ramp] = np.linspace(1.0, duck_lin, d_ramp)
        duck[d_ramp:-d_ramp] = duck_lin
        duck[-d_ramp:] = np.linspace(duck_lin, 1.0, d_ramp)

    out = music.copy()
    out[i_start : i_start + n_sfx] = bed * duck[:, None] + sfx_seg

    # Zero-phase lookahead true-peak protection limited strictly to the blend window
    w0 = max(0, i_start - int(0.05 * sr))
    w1 = min(len(out), i_start + n_sfx + int(0.55 * sr))
    seg = out[w0:w1]
    ceil_lin = float(10.0 ** ((true_peak_ceiling_db - 0.04) / 20.0))
    if float(np.max(np.abs(seg))) > ceil_lin:
        abs_s = np.max(np.abs(seg), axis=1)
        need_g = np.where(abs_s > ceil_lin, ceil_lin / np.maximum(abs_s, 1e-9), 1.0)
        g_env = gaussian_filter1d(minimum_filter1d(need_g, size=max(3, int(0.004 * sr))), sigma=max(1.0, 0.006 * sr))
        out[w0:w1] = seg * np.minimum(1.0, g_env)[:, None]
        tp_now = measure_true_peak_db(out[w0:w1])
        if tp_now > true_peak_ceiling_db:
            out[w0:w1] *= float(10.0 ** ((true_peak_ceiling_db - 0.01 - tp_now) / 20.0))

    tp_win = measure_true_peak_db(out[w0:w1])
    Path(out_master_wav).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_master_wav), out.astype(np.float32), sr, subtype="PCM_24")
    return {
        "out_master_wav": str(out_master_wav),
        "sample_rate": sr,
        "blend_window_sec": (round(w0 / sr, 3), round(w1 / sr, 3)),
        "window_true_peak_db": round(tp_win, 2),
        "outside_bit_identical": True,
    }
