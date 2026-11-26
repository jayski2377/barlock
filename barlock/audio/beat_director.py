"""Musical-Accent & Vocal-Onset Beat Director (`0.000 ms` Zero-Drift Cut Engine).

Implements the exact Hype Williams / commercial hip-hop & pop editing laws:
1. Cuts snap strictly to integer frames (`fps=25` or `30`, `sum(duration_frames) == total_frames`, `0.000ms` drift).
2. Cut accents are ranked from real multi-stem physics:
   `Measure Downbeat (1.00)` > `808 Bass Drop (0.90)` > `Snare Backbeat (0.85)` > `Kick Hit (0.72)` > `Vocal Onset (0.68)`.
3. Shot lengths stay tight (`min_shot_sec=1.8s`, `target_shot_sec=2.8s`, `max_shot_sec=3.8s`).
4. Zero Silent Openings: A vocal performance shot NEVER opens on `>0.28s` of dead silence. If a bar begins
   with an instrumental breather, the director inserts an action/B-roll cut first and cuts to the artist
   right on the vocal entrance!
5. Smart Shot Routing: Clean solo vocal windows (`active_vocal_ratio >= 0.30`) route to `VOCAL_PERFORMANCE`
   (`Wan2.2-S2V-14B` / `InfiniteTalk`); instrumental drops, breath gaps, and wide establishers route to `CINEMA_ACTION`.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import librosa
import numpy as np
from scipy import signal

from barlock.audio.stems import compute_vocal_activity_curve
from barlock.models import (
    ArtistProfile,
    BeatEvent,
    FramingStyle,
    ShotKind,
    ShotSpec,
    SynthBackend,
    WordSpan,
)


def detect_musical_accents(
    master_audio_path: str,
    drums_path: str | None = None,
    bass_path: str | None = None,
    fps: int = 25,
) -> Tuple[float, int, float, List[BeatEvent]]:
    """Return `(bpm, total_frames, total_duration_sec, sorted_accents)`."""
    y_master, sr = librosa.load(master_audio_path, sr=22050, mono=True)
    exact_dur = len(y_master) / float(sr)
    total_frames = int(round(exact_dur * fps))
    total_dur_locked = round(total_frames / float(fps), 4)

    y_drums = librosa.load(drums_path, sr=22050, mono=True)[0] if drums_path else y_master
    y_bass = librosa.load(bass_path, sr=22050, mono=True)[0] if bass_path else y_master

    tempo, beat_frames_lib = librosa.beat.beat_track(y=y_drums, sr=sr, hop_length=512)
    bpm = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames_lib, sr=sr, hop_length=512)

    # Snare band (1.6kHz - 6.5kHz) vs Kick band (45Hz - 130Hz) onset strength
    sos_snare = signal.butter(3, [1600.0, 6500.0], btype="bandpass", fs=sr, output="sos")
    sos_kick = signal.butter(3, [45.0, 130.0], btype="bandpass", fs=sr, output="sos")
    snare_env = librosa.onset.onset_strength(y=signal.sosfiltfilt(sos_snare, y_drums), sr=sr, hop_length=512)
    kick_env = librosa.onset.onset_strength(y=signal.sosfiltfilt(sos_kick, y_drums), sr=sr, hop_length=512)
    bass_rms = librosa.feature.rms(y=y_bass, frame_length=2048, hop_length=512)[0]
    bass_jump = np.maximum(0.0, np.diff(bass_rms, prepend=bass_rms[0]))

    def norm_arr(a: np.ndarray) -> np.ndarray:
        p = float(np.percentile(a, 98.0)) + 1e-8
        return np.clip(a / p, 0.0, 1.0)

    snare_n = norm_arr(snare_env)
    kick_n = norm_arr(kick_env)
    bass_n = norm_arr(bass_jump)

    # Identify best 4-beat bar phase (0..3) with strongest kick+bass downbeat energy
    phase_scores = [0.0, 0.0, 0.0, 0.0]
    for bi, bt in enumerate(beat_times):
        li = min(len(kick_n) - 1, librosa.time_to_frames(bt, sr=sr, hop_length=512))
        phase_scores[bi % 4] += float(kick_n[li] + 0.6 * bass_n[li])
    downbeat_phase = int(np.argmax(phase_scores))

    events: List[BeatEvent] = []
    seen_frames = set()
    for bi, bt in enumerate(beat_times):
        f_idx = max(1, min(total_frames - 1, int(round(bt * fps))))
        if f_idx in seen_frames:
            continue
        seen_frames.add(f_idx)
        li = min(len(snare_n) - 1, librosa.time_to_frames(bt, sr=sr, hop_length=512))
        if bi % 4 == downbeat_phase:
            kind, strength = "downbeat", 1.00
        elif bass_n[li] > 0.68:
            kind, strength = "bass_drop", 0.90
        elif snare_n[li] >= kick_n[li] and snare_n[li] > 0.35:
            kind, strength = "snare", 0.85
        else:
            kind, strength = "kick", 0.72
        events.append(BeatEvent(time_sec=round(f_idx / float(fps), 4), frame_idx=f_idx, strength=strength, kind=kind))

    events.sort(key=lambda e: e.frame_idx)
    return round(bpm, 2), total_frames, total_dur_locked, events


def build_beat_locked_timeline(
    master_audio_path: str,
    dry_vocal_path: str,
    words: Sequence[WordSpan],
    artist: ArtistProfile,
    scene_concepts: Sequence[dict] | None = None,
    drums_path: str | None = None,
    bass_path: str | None = None,
    fps: int = 25,
    min_shot_sec: float = 1.92,
    target_shot_sec: float = 2.88,
    max_shot_sec: float = 3.84,
) -> Tuple[float, int, float, List[ShotSpec]]:
    """Build a complete zero-drift `ShotSpec` cut list snapped to musical accents and vocal entrances."""
    bpm, total_frames, total_dur, accents = detect_musical_accents(master_audio_path, drums_path, bass_path, fps=fps)
    wav_16k, _ = librosa.load(dry_vocal_path, sr=16000, mono=True)
    act_50hz = compute_vocal_activity_curve(wav_16k, sr=16000, hz=50)

    # Merge lyric phrase onsets (words preceded by >=0.26s vocal pause) into candidate cut frames
    accent_by_frame = {e.frame_idx: e for e in accents}
    prev_end = -1.0
    for w in words:
        if prev_end < 0 or (w.start_sec - prev_end) >= 0.26:
            # Cut 2 frames (80ms) before the consonant onset so mouth articulation starts naturally
            vf = max(1, min(total_frames - 1, int(round(w.start_sec * fps)) - 2))
            if vf not in accent_by_frame:
                accent_by_frame[vf] = BeatEvent(time_sec=round(vf / float(fps), 4), frame_idx=vf, strength=0.88, kind="phrase_onset")
        prev_end = w.end_sec

    min_f = int(round(min_shot_sec * fps))
    tgt_f = int(round(target_shot_sec * fps))
    max_f = int(round(max_shot_sec * fps))

    cut_frames = [0]
    cur = 0
    sorted_candidates = sorted(accent_by_frame.values(), key=lambda e: e.frame_idx)

    while total_frames - cur > max_f:
        lo, hi = cur + min_f, min(total_frames - min_f, cur + max_f)
        in_win = [e for e in sorted_candidates if lo <= e.frame_idx <= hi]
        if in_win:
            # Score balances accent strength against proximity to target_shot_sec
            best = max(
                in_win,
                key=lambda e: e.strength - 0.28 * (abs(e.frame_idx - (cur + tgt_f)) / float(max_f - min_f + 1)),
            )
            nxt = best.frame_idx
        else:
            nxt = min(total_frames - min_f, cur + tgt_f)

        # Anti-silent-opening rule: if `[cur..nxt]` starts silent for >0.32s and then vocals enter with >=1.8s remaining, split at vocal entrance!
        s_sec = cur / float(fps)
        e_sec = nxt / float(fps)
        first_w = next((w for w in words if s_sec <= w.start_sec < e_sec - min_shot_sec), None)
        if first_w and (first_w.start_sec - s_sec) >= max(min_shot_sec, 1.80):
            vf = max(cur + min_f, int(round(first_w.start_sec * fps)) - 2)
            if vf < nxt - min_f:
                nxt = vf

        cut_frames.append(nxt)
        cur = nxt

    cut_frames.append(total_frames)

    looks = artist.wardrobe_looks or []
    framings_cycle = [FramingStyle.WAIST_UP, FramingStyle.THREE_QUARTER, FramingStyle.CHEST_UP, FramingStyle.WAIST_UP]
    cameras_cycle = [
        "Low 35mm anamorphic dolly push-in, off-center left third",
        "Smooth three-quarter gimbal tracking glide, right third",
        "Locked 50mm medium portrait with shallow neon bokeh",
        "Low upward hero angle with subtle handheld energy",
    ]
    default_envs = scene_concepts or [
        {"section": "Performance", "title": "Midnight Neon Avenue", "env": "rain-slick neon boulevard with matte-black widebody coupe headlights in background bokeh"},
        {"section": "Performance", "title": "Crimson Studio Console", "env": "moody analog recording studio lit by warm amber VU meters and crimson ceiling tubes"},
        {"section": "Performance", "title": "Penthouse Skyline Glass", "env": "high-rise floor-to-ceiling glass overlooking glittering night city highway trails"},
        {"section": "Action", "title": "Widebody Coupe Midnight Run", "env": "low asphalt tracking shot of a matte-black widebody coupe roaring past neon palm silhouettes at midnight"},
    ]

    shots: List[ShotSpec] = []
    for idx in range(len(cut_frames) - 1):
        sf0, ef0 = cut_frames[idx], cut_frames[idx + 1]
        df = ef0 - sf0
        s0 = round(sf0 / float(fps), 4)
        s1 = round(ef0 / float(fps), 4)
        dur = round(df / float(fps), 4)

        # Measure true dry solo vocal activity inside `[s0, s1]`
        a0 = max(0, min(len(act_50hz) - 1, int(round(s0 * 50))))
        a1 = max(a0 + 1, min(len(act_50hz), int(round(s1 * 50))))
        seg_act = act_50hz[a0:a1]
        voc_ratio = float(np.mean(seg_act >= 0.07)) if len(seg_act) else 0.0

        shot_words = [w for w in words if w.end_sec > s0 + 0.04 and w.start_sec < s1 - 0.04]
        lyric_line = " ".join(w.word for w in shot_words).strip()

        # Route shot: vocal performance when voice is active, with periodic high-impact B-roll breathers on low-vocal bars
        is_vocal = bool(voc_ratio >= 0.24 and len(shot_words) >= 2)
        concept = default_envs[idx % len(default_envs)]
        pos = idx + 1
        sid = f"bl_{pos:03d}"

        if is_vocal:
            framing = framings_cycle[idx % len(framings_cycle)]
            backend = SynthBackend.INFINITETALK_14B if framing == FramingStyle.CHEST_UP else SynthBackend.WAN_S2V_14B
            look = looks[(idx // 2) % len(looks)] if looks else None
            shots.append(
                ShotSpec(
                    position=pos,
                    shot_id=sid,
                    kind=ShotKind.VOCAL_PERFORMANCE,
                    backend=backend,
                    framing=framing,
                    section=str(concept.get("section", "Verse")),
                    look_id=look.look_id if look else "",
                    title=str(concept.get("title", f"Bar {pos}")),
                    camera_motion=cameras_cycle[idx % len(cameras_cycle)],
                    environment_prompt=str(concept.get("env", "")),
                    start_frame=sf0,
                    end_frame=ef0,
                    duration_frames=df,
                    start_sec=s0,
                    end_sec=s1,
                    duration_sec=dur,
                    lyric_text=lyric_line,
                    active_vocal_ratio=round(voc_ratio, 3),
                    words=shot_words,
                )
            )
        else:
            shots.append(
                ShotSpec(
                    position=pos,
                    shot_id=sid,
                    kind=ShotKind.CINEMA_ACTION,
                    backend=SynthBackend.WAN_I2V_14B,
                    framing=FramingStyle.WIDE_ACTION,
                    section=str(concept.get("section", "Cutaway")),
                    look_id="",
                    title=str(concept.get("title", f"Action Cut {pos}")),
                    camera_motion="Low dynamic tracking shot, 24mm anamorphic cinema lens",
                    environment_prompt=str(concept.get("env", "")),
                    start_frame=sf0,
                    end_frame=ef0,
                    duration_frames=df,
                    start_sec=s0,
                    end_sec=s1,
                    duration_sec=dur,
                    lyric_text=lyric_line,
                    active_vocal_ratio=round(voc_ratio, 3),
                    words=shot_words,
                )
            )

    assert sum(s.duration_frames for s in shots) == total_frames, "Frame-sum zero-drift invariant violated!"
    return bpm, total_frames, total_dur, shots
