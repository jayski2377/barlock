"""BarLock: Open-source beat-locked, artist-locked vocal music video studio and rendering engine."""
from barlock.models import (
    ArtistProfile,
    BeatEvent,
    FramingStyle,
    ProjectManifest,
    QAResult,
    ShotKind,
    ShotSpec,
    SynthBackend,
    WardrobeLook,
    WordSpan,
)

__version__ = "0.1.0"
__all__ = [
    "ArtistProfile",
    "BeatEvent",
    "FramingStyle",
    "ProjectManifest",
    "QAResult",
    "ShotKind",
    "ShotSpec",
    "SynthBackend",
    "WardrobeLook",
    "WordSpan",
]
