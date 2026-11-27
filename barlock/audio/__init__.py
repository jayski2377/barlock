"""Audio stem separation, MMS_FA 20ms forced phoneme alignment, and musical-accent beat directing."""
from barlock.audio.align import load_or_transcribe_words, run_mms_forced_alignment
from barlock.audio.beat_director import build_beat_locked_timeline, detect_musical_accents
from barlock.audio.stems import compute_vocal_activity_curve, isolate_dry_lead_vocal, separate_song_stems

__all__ = [
    "build_beat_locked_timeline",
    "compute_vocal_activity_curve",
    "detect_musical_accents",
    "isolate_dry_lead_vocal",
    "load_or_transcribe_words",
    "run_mms_forced_alignment",
    "separate_song_stems",
]
