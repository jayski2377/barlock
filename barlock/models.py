"""Core data contracts for BarLock projects, artist vaults, phoneme/beat timelines, and quality gates."""
from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class ShotKind(str, Enum):
    VOCAL_PERFORMANCE = "vocal_performance"
    ARTIST_ACTION = "artist_action"
    MOTION_TRANSFER = "motion_transfer"
    DANCE_CHOREOGRAPHY = "dance_choreography"
    DUET_PERFORMANCE = "duet_performance"
    CINEMA_ACTION = "cinema_action"


class FramingStyle(str, Enum):
    CHEST_UP = "chest_up"
    WAIST_UP = "waist_up"
    THREE_QUARTER = "three_quarter"
    FULL_BODY = "full_body"
    TWO_SHOT = "two_shot"
    WIDE_ACTION = "wide_action"


class SynthBackend(str, Enum):
    WAN_S2V_14B = "wan2.2-s2v-14b"
    WAN_I2V_LATENTSYNC = "wan2.2-i2v-a14b+latentsync-1.6"
    INFINITETALK_14B = "infinitetalk-14b"
    WAN_ANIMATE_14B = "wan2.2-animate-14b"
    MULTITALK_14B = "meigen-multitalk-14b"
    WAN_TI2V_5B = "wan2.2-ti2v-5b"
    WAN_I2V_14B = "wan2.2-i2v-a14b"


class WardrobeLook(BaseModel):
    look_id: str
    label: str
    headwear: str = ""
    eyewear: str = ""
    garments: str = ""
    jewelry: str = ""
    anchor_paths: List[str] = Field(default_factory=list)


class ArtistProfile(BaseModel):
    artist_id: str
    stage_name: str
    trigger_token: str
    genre: str = ""
    culture_and_era: str = ""
    vocal_delivery: str = "melodic_and_rhythmic"
    wardrobe_notes: str = ""
    hair_or_headwear_notes: str = ""
    social_links: List[str] = Field(default_factory=list)
    require_headwear: bool = False
    allowed_headwear_colors: List[str] = Field(default_factory=list)
    require_eyewear: bool = False
    eyewear_style: str = ""
    has_jawline_beard: bool = False
    facial_hair_notes: str = ""
    flux_lora_safetensors: Optional[str] = None
    wan_lora_safetensors: Optional[str] = None
    full_face_centroid_npy: Optional[str] = None
    lower_face_signature_json: Optional[str] = None
    wardrobe_looks: List[WardrobeLook] = Field(default_factory=list)


class PhonemeSpan(BaseModel):
    token: str
    kind: str  # bilabial_closure, labiodental, open_vowel, consonant
    start_sec: float
    end_sec: float
    confidence: float = 1.0


class WordSpan(BaseModel):
    word: str
    start_sec: float
    end_sec: float
    closes_lips: bool = False
    phonemes: List[PhonemeSpan] = Field(default_factory=list)


class BeatEvent(BaseModel):
    time_sec: float
    frame_idx: int
    strength: float
    kind: str  # downbeat, snare, kick, bass_drop, phrase_onset


class ReelSpec(BaseModel):
    reel_id: str
    title: str
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float


class ShotSpec(BaseModel):
    position: int
    shot_id: str
    kind: ShotKind
    backend: SynthBackend
    framing: FramingStyle
    section: str
    look_id: str = ""
    title: str
    camera_motion: str
    environment_prompt: str
    start_frame: int
    end_frame: int
    duration_frames: int
    start_sec: float
    end_sec: float
    duration_sec: float
    lyric_text: str = ""
    active_vocal_ratio: float = 0.0
    drum_energy: float = 0.5
    performer_slot: str = "lead"
    choreography_style: str = ""
    motion_style: str = ""
    cast_mode: str = "auto"
    driver_clip_path: Optional[str] = None
    words: List[WordSpan] = Field(default_factory=list)
    keyframe_path: Optional[str] = None
    raw_clip_path: Optional[str] = None
    approved: Optional[bool] = None


class QAResult(BaseModel):
    shot_id: str
    position: int
    passed: bool
    face_min_similarity: float
    face_mean_similarity: float
    co_artist_face_similarity: float = 1.0
    beard_continuity_score: float
    headwear_color_ok: bool
    lip_vocal_correlation: float
    bilabial_closure_score: float = 1.0
    dance_beat_sync_score: float = 1.0
    scene_motion_score: float = 1.0
    hand_integrity_score: float = 1.0
    silent_mouth_stillness: float
    failure_reasons: List[str] = Field(default_factory=list)


class ProjectManifest(BaseModel):
    project_id: str
    song_title: str
    produced_by: str = ""
    logo_path: str = ""
    genre: str = ""
    culture_and_era: str = ""
    film_look: str = "kodak_35mm"
    creative_brief: str = ""
    cast_mode: str = "auto"
    choreography_mode: str = "none"
    choreography_video_path: str = ""
    vibe_driver_video_path: str = ""
    beat_reactive_fx: bool = True
    burn_kinetic_lyrics: bool = False
    is_hook_preview: bool = False
    fps: int = 25
    total_frames: int
    total_duration_sec: float
    master_audio_path: str
    stems: Dict[str, str] = Field(default_factory=dict)
    artist: ArtistProfile
    co_artist: Optional[ArtistProfile] = None
    beat_events: List[BeatEvent] = Field(default_factory=list)
    shots: List[ShotSpec] = Field(default_factory=list)
    reels: List[ReelSpec] = Field(default_factory=list)
    qa_report: Dict[str, QAResult] = Field(default_factory=dict)
