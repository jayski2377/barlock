"""Audio stem separation, MMS_FA 20ms forced phoneme alignment, and musical-accent beat directing."""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "load_or_transcribe_words": ("barlock.audio.align", "load_or_transcribe_words"),
    "run_mms_forced_alignment": ("barlock.audio.align", "run_mms_forced_alignment"),
    "build_beat_locked_timeline": ("barlock.audio.beat_director", "build_beat_locked_timeline"),
    "detect_musical_accents": ("barlock.audio.beat_director", "detect_musical_accents"),
    "compute_vocal_activity_curve": ("barlock.audio.stems", "compute_vocal_activity_curve"),
    "isolate_dry_lead_vocal": ("barlock.audio.stems", "isolate_dry_lead_vocal"),
    "separate_song_stems": ("barlock.audio.stems", "separate_song_stems"),
    "measure_true_peak_db": ("barlock.audio.sfx_master", "measure_true_peak_db"),
    "synth_exhaust_backfire_boom": ("barlock.audio.sfx_master", "synth_exhaust_backfire_boom"),
    "blend_timed_sfx_into_master": ("barlock.audio.sfx_master", "blend_timed_sfx_into_master"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
