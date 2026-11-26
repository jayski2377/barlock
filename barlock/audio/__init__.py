"""Audio stem separation, syllable forced alignment, and musical-accent beat directing."""
from barlock.audio.align import load_or_transcribe_words, tighten_word_spans_to_dry_vocal
from barlock.audio.beat_director import build_beat_locked_timeline, detect_musical_accents
from barlock.audio.stems import compute_vocal_activity_curve, isolate_dry_lead_vocal, separate_song_stems

__all__ = [
    "build_beat_locked_timeline",
    "compute_vocal_activity_curve",
    "detect_musical_accents",
    "isolate_dry_lead_vocal",
    "load_or_transcribe_words",
    "separate_song_stems",
    "tighten_word_spans_to_dry_vocal",
]
