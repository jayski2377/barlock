"""Musical-Accent & Vocal-Onset Beat Director (`0.000 ms` Zero-Drift Cut Engine).

Implements commercial hip-hop & pop music video editing laws:
1. Cuts snap strictly to integer frames (`fps=25` or `30`, `sum(duration_frames) == total_frames`, `0.000ms` drift).
2. Cut accents are ranked from real multi-stem physics:
   `Measure Downbeat (1.00)` > `808 Bass Drop (0.90)` > `Phrase Onset (0.88)` > `Snare Backbeat (0.85)` > `Kick Hit (0.72)`.
3. Shot lengths stay tight (`min_shot_sec=1.92s`, `target_shot_sec=2.88s`, `max_shot_sec=3.84s`).
4. Zero Silent Openings: A vocal performance shot never opens on dead silence before vocals enter.
5. Lyric-Grounded Storyboard + Auto Social Reels: Every bar receives a unique lyric-matched scene from
   `barlock.audio.storyboard.generate_lyric_storyboard`, plus 4 peak-energy `ReelSpec` windows for `9:16` Shorts.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import librosa
import numpy as np
from scipy import signal

from barlock.audio.stems import compute_vocal_activity_curve
from barlock.audio.storyboard import generate_lyric_storyboard
from barlock.models import (
    ArtistProfile,
    BeatEvent,
    FramingStyle,
    ReelSpec,
    ShotKind,
    ShotSpec,
    SynthBackend,
    WordSpan,
)
from barlock.synthesis.choreography import CHOREOGRAPHY_PRESETS, infer_choreography_preset_for_genre
from barlock.synthesis.duet import diarize_duet_windows
from barlock.synthesis.motion_library import select_vocal_motion_style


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


def select_peak_social_reels(shots: Sequence[ShotSpec], fps: int = 25, count: int = 4, target_sec: float = 22.0) -> List[ReelSpec]:
    """Select `count` non-overlapping high-vocal-density cut-aligned windows (`~18-26s` each) for `9:16` Vertical Shorts."""
    if not shots:
        return []
    total_dur = shots[-1].end_sec
    if total_dur <= target_sec * 1.25:
        return [
            ReelSpec(
                reel_id="REEL_1_FULL_HIGHLIGHT",
                title="Highlight Reel 1",
                start_frame=shots[0].start_frame,
                end_frame=shots[-1].end_frame,
                start_sec=shots[0].start_sec,
                end_sec=shots[-1].end_sec,
                duration_sec=round(shots[-1].end_sec - shots[0].start_sec, 4),
            )
        ]

    candidates: List[Tuple[float, int, int]] = []
    for i in range(len(shots)):
        j = i
        while j < len(shots) - 1 and (shots[j].end_sec - shots[i].start_sec) < target_sec:
            j += 1
        dur = shots[j].end_sec - shots[i].start_sec
        if dur < 14.0:
            continue
        win = shots[i : j + 1]
        score = sum(s.active_vocal_ratio * s.duration_sec for s in win) / max(1.0, dur)
        if any(s.section.lower() == "hook" for s in win):
            score += 0.18
        candidates.append((score, i, j))

    candidates.sort(key=lambda x: x[0], reverse=True)
    chosen: List[Tuple[int, int]] = []
    for _, i, j in candidates:
        s0, e0 = shots[i].start_sec, shots[j].end_sec
        if all(e0 <= shots[ci].start_sec + 2.0 or s0 >= shots[cj].end_sec - 2.0 for ci, cj in chosen):
            chosen.append((i, j))
        if len(chosen) >= count:
            break

    chosen.sort(key=lambda pair: shots[pair[0]].start_frame)
    reels: List[ReelSpec] = []
    for r_idx, (i, j) in enumerate(chosen, 1):
        lead_title = shots[i].title.upper().replace(" ", "_")[:24]
        lead_title = "".join(ch if ch.isalnum() or ch == "_" else "" for ch in lead_title).strip("_") or f"CUT_{r_idx}"
        reels.append(
            ReelSpec(
                reel_id=f"REEL_{r_idx}_{lead_title}",
                title=f"Reel {r_idx}: {shots[i].title}",
                start_frame=shots[i].start_frame,
                end_frame=shots[j].end_frame,
                start_sec=shots[i].start_sec,
                end_sec=shots[j].end_sec,
                duration_sec=round(shots[j].end_sec - shots[i].start_sec, 4),
            )
        )
    return reels


def build_beat_locked_timeline(
    master_audio_path: str,
    dry_vocal_path: str,
    words: Sequence[WordSpan],
    artist: ArtistProfile,
    song_title: str = "",
    creative_brief: str = "",
    genre: str = "",
    culture_and_era: str = "",
    film_look: str = "kodak_35mm",
    cast_mode: str = "auto",
    co_artist: ArtistProfile | None = None,
    choreography_mode: str = "none",
    choreography_video_path: str = "",
    vibe_driver_video_path: str = "",
    pacing_style: str = "chamuco_mix",
    out_accents: List[BeatEvent] | None = None,
    scene_concepts: Sequence[dict] | None = None,
    drums_path: str | None = None,
    bass_path: str | None = None,
    fps: int = 25,
    min_shot_sec: float = 1.92,
    target_shot_sec: float = 2.88,
    max_shot_sec: float = 3.84,
) -> Tuple[float, int, float, List[ShotSpec]]:
    """Build a complete zero-drift `ShotSpec` cut list snapped to musical accents and lyric scenes."""
    bpm, total_frames, total_dur, accents = detect_musical_accents(master_audio_path, drums_path, bass_path, fps=fps)
    if out_accents is not None:
        out_accents.clear()
        out_accents.extend(accents)
    # Adapt default shot breathing room for slower melodic genres (R&B, Country, Soul, Gospel) vs rapid rap/dance cuts
    style_blob = f"{genre} {artist.genre} {culture_and_era} {creative_brief}".lower()
    if min_shot_sec == 1.92 and any(k in style_blob for k in ("ballad", "r&b", "rnb", "soul", "country", "gospel", "acoustic", "folk")):
        min_shot_sec, target_shot_sec, max_shot_sec = 2.24, 3.36, 4.48
    wav_16k, _ = librosa.load(dry_vocal_path, sr=16000, mono=True)
    act_50hz = compute_vocal_activity_curve(wav_16k, sr=16000, hz=50)

    # Measure real 50Hz drum-groove RMS energy so quiet atmospheric intros never get fast club dancing before the beat drops!
    y_drm_e, sr_de = librosa.load(drums_path if drums_path else master_audio_path, sr=16000, mono=True)
    if not drums_path:
        sos_d = signal.butter(3, [45.0, 5000.0], btype="bandpass", fs=sr_de, output="sos")
        y_drm_e = signal.sosfiltfilt(sos_d, y_drm_e)
    drm_rms_raw = librosa.feature.rms(y=y_drm_e, frame_length=1024, hop_length=320)[0]
    drm_p95 = float(np.percentile(drm_rms_raw, 95.0)) + 1e-8
    drum_50hz = np.clip(drm_rms_raw / drm_p95, 0.0, 1.0)

    accent_by_frame = {e.frame_idx: e for e in accents}
    # Detect first sustained beat-drop transition (1.5s sparse intro -> 1.5s sustained groove) and anchor a sharp cut there
    if len(drum_50hz) >= 200:
        for di in range(75, len(drum_50hz) - 75, 5):
            pre_m = float(np.mean(drum_50hz[di - 75 : di]))
            post_m = float(np.mean(drum_50hz[di : di + 75]))
            if pre_m < 0.14 and post_m >= 0.30:
                df_cut = max(1, min(total_frames - 1, int(round((di / 50.0) * fps))))
                accent_by_frame[df_cut] = BeatEvent(time_sec=round(df_cut / float(fps), 4), frame_idx=df_cut, strength=1.12, kind="beat_drop")
                break
    prev_end = -1.0
    for w in words:
        if prev_end < 0 or (w.start_sec - prev_end) >= 0.26:
            vf = max(1, min(total_frames - 1, int(round(w.start_sec * fps)) - 2))
            if vf not in accent_by_frame:
                accent_by_frame[vf] = BeatEvent(time_sec=round(vf / float(fps), 4), frame_idx=vf, strength=0.88, kind="phrase_onset")
        prev_end = w.end_sec

    min_f = int(round(min_shot_sec * fps))
    tgt_f = int(round(target_shot_sec * fps))
    max_f = int(round(min(4.60, max_shot_sec) * fps))

    def _word_slice_penalty(f_idx: int) -> float:
        t_cut = f_idx / float(fps)
        pen = 0.0
        for w in words:
            if (w.start_sec - 0.03) < t_cut < (w.end_sec + 0.04):
                pen += 0.75
                break
        a_i = max(0, min(len(act_50hz) - 1, int(round(t_cut * 50))))
        if len(act_50hz) and float(act_50hz[a_i]) > 0.14:
            pen += 0.30
        return pen

    cut_frames = [0]
    cur = 0
    sorted_candidates = sorted(accent_by_frame.values(), key=lambda e: e.frame_idx)

    while total_frames - cur > max_f:
        lo, hi = cur + min_f, min(total_frames - min_f, cur + max_f)
        in_win = [e for e in sorted_candidates if lo <= e.frame_idx <= hi]
        if in_win:
            best = max(
                in_win,
                key=lambda e: (
                    e.strength
                    - _word_slice_penalty(e.frame_idx)
                    - 0.24 * (abs(e.frame_idx - (cur + tgt_f)) / float(max_f - min_f + 1))
                ),
            )
            nxt = best.frame_idx
        else:
            nxt = min(total_frames - min_f, cur + tgt_f)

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

    # First pass: compute exact vocal activity, lyric slice, and dynamic CHAMUCO-style shot mix (~42% vocal / ~58% lifestyle+story)
    raw_windows: List[Dict[str, object]] = []
    n_cuts = len(cut_frames) - 1
    consec_vocal = 0
    for idx in range(n_cuts):
        sf0, ef0 = cut_frames[idx], cut_frames[idx + 1]
        df = ef0 - sf0
        s0 = round(sf0 / float(fps), 4)
        s1 = round(ef0 / float(fps), 4)
        dur = round(df / float(fps), 4)

        a0 = max(0, min(len(act_50hz) - 1, int(round(s0 * 50))))
        a1 = max(a0 + 1, min(len(act_50hz), int(round(s1 * 50))))
        seg_act = act_50hz[a0:a1]
        voc_ratio = float(np.mean(seg_act >= 0.07)) if len(seg_act) else 0.0

        d0 = max(0, min(len(drum_50hz) - 1, int(round(s0 * 50))))
        d1 = max(d0 + 1, min(len(drum_50hz), int(round(s1 * 50))))
        seg_drm = drum_50hz[d0:d1]
        drum_e = float(np.mean(seg_drm)) if len(seg_drm) else 0.5

        shot_words = [w for w in words if w.end_sec > s0 + 0.02 and w.start_sec < s1 - 0.02]
        lyric_line = " ".join(w.word for w in shot_words).strip()
        peak_act = float(np.max(seg_act)) if len(seg_act) else 0.0
        has_vocals = bool(voc_ratio >= 0.14 or len(shot_words) >= 1 or peak_act >= 0.22)
        frac = idx / float(max(1, n_cuts))
        in_hook = (0.22 <= frac <= 0.36) or (0.54 <= frac <= 0.68) or (0.78 <= frac <= 0.88)

        if not has_vocals:
            w_kind = "artist_action" if (idx > 0 and idx % 3 == 1) else "cinema_action"
            consec_vocal = 0
        elif pacing_style == "vocal_heavy":
            w_kind = "vocal_performance"
            consec_vocal += 1
        else:
            # CHAMUCO dynamic pacing WITHOUT cutting away from active vocals:
            # alternate close/medium vocal performance with wide moving `artist_action` (which STILL lip-syncs active words!),
            # reserving non-artist `cinema_action` strictly for instrumental openings and breath breaks (`not has_vocals`)!
            max_consec = 2 if in_hook else 1
            if consec_vocal >= max_consec:
                w_kind = "artist_action"
                consec_vocal = 0
            else:
                w_kind = "vocal_performance"
                consec_vocal += 1

        raw_windows.append(
            {
                "sf0": sf0,
                "ef0": ef0,
                "df": df,
                "s0": s0,
                "s1": s1,
                "start_sec": s0,
                "end_sec": s1,
                "dur": dur,
                "active_vocal_ratio": round(voc_ratio, 3),
                "drum_energy": round(drum_e, 3),
                "words": shot_words,
                "lyric_text": lyric_line,
                "kind": w_kind,
            }
        )

    # Second pass: generate unique lyric-grounded storyboard scenes (zero 4-scene loop!)
    if scene_concepts and len(scene_concepts) > 0:
        planned_scenes = [dict(scene_concepts[i % len(scene_concepts)]) for i in range(len(raw_windows))]
    else:
        planned_scenes = generate_lyric_storyboard(
            raw_windows,
            artist=artist,
            song_title=song_title,
            creative_brief=creative_brief,
            genre=genre or artist.genre,
            culture_and_era=culture_and_era or artist.culture_and_era,
            film_look=film_look,
            cast_mode=cast_mode,
        )

    looks = artist.wardrobe_looks or []
    co_looks = (co_artist.wardrobe_looks if co_artist else None) or []
    framings_cycle = [FramingStyle.WAIST_UP, FramingStyle.THREE_QUARTER, FramingStyle.WAIST_UP, FramingStyle.THREE_QUARTER]

    eff_choreo = infer_choreography_preset_for_genre(
        genre or artist.genre,
        "auto" if (choreography_video_path and choreography_mode in ("", "none")) else choreography_mode,
    )
    duet_slots = diarize_duet_windows(dry_vocal_path, raw_windows, has_co_artist=(co_artist is not None))

    shots: List[ShotSpec] = []
    for idx, win in enumerate(raw_windows):
        concept = planned_scenes[idx]
        pos = idx + 1
        sid = str(concept.get("shot_id") or f"bl_{pos:03d}")
        explicit_kind = str(concept.get("kind") or "").strip().lower()
        w_kind = explicit_kind if explicit_kind in ("vocal_performance", "artist_action", "cinema_action", "dance_choreography", "duet_performance") else str(win["kind"])
        is_vocal = w_kind == "vocal_performance"
        is_artist_act = w_kind == "artist_action"
        slot = duet_slots[idx] if idx < len(duet_slots) else "lead"

        is_duet_cut = bool((is_vocal or w_kind == "duet_performance") and co_artist is not None and slot == "duet")
        is_dance_cut = bool(
            w_kind == "dance_choreography"
            or (
                eff_choreo != "none"
                and not is_duet_cut
                and ((is_vocal and (idx + 1) % 3 == 0) or (not is_vocal and idx % 2 == 1))
            )
        )

        if is_duet_cut:
            explicit_look = str(concept.get("look_id") or "")
            look = next((lk for lk in looks if lk.look_id == explicit_look), None)
            if look is None and looks:
                look = looks[(idx // 2) % len(looks)]
            base_title = str(concept.get("title", f"Bar {pos}"))
            shots.append(
                ShotSpec(
                    position=pos,
                    shot_id=sid,
                    kind=ShotKind.DUET_PERFORMANCE,
                    backend=SynthBackend.MULTITALK_14B,
                    framing=FramingStyle.TWO_SHOT,
                    section=str(concept.get("section", "Hook")),
                    look_id=look.look_id if look else "",
                    title=base_title if "duet" in base_title.lower() else f"{base_title} (Duet)",
                    camera_motion="Wide 35mm anamorphic two-shot dolly framing both singers side by side",
                    environment_prompt=str(concept.get("env", "")),
                    start_frame=int(win["sf0"]),  # type: ignore[arg-type]
                    end_frame=int(win["ef0"]),  # type: ignore[arg-type]
                    duration_frames=int(win["df"]),  # type: ignore[arg-type]
                    start_sec=float(win["s0"]),  # type: ignore[arg-type]
                    end_sec=float(win["s1"]),  # type: ignore[arg-type]
                    duration_sec=float(win["dur"]),  # type: ignore[arg-type]
                    lyric_text=str(win["lyric_text"]),
                    active_vocal_ratio=float(win["active_vocal_ratio"]),  # type: ignore[arg-type]
                    drum_energy=float(win.get("drum_energy", 0.5)),  # type: ignore[arg-type]
                    performer_slot="duet",
                    cast_mode=cast_mode,
                    words=list(win["words"]),  # type: ignore[arg-type]
                )
            )
        elif is_dance_cut:
            perf_slot = "feature" if (slot == "feature" and co_artist is not None) else "lead"
            active_looks = co_looks if perf_slot == "feature" else looks
            look = active_looks[(idx // 2) % len(active_looks)] if active_looks else None
            preset_cfg = CHOREOGRAPHY_PRESETS.get(eff_choreo, CHOREOGRAPHY_PRESETS["hiphop_bounce"])
            base_title = str(concept.get("title", f"Choreography {pos}"))
            shots.append(
                ShotSpec(
                    position=pos,
                    shot_id=sid,
                    kind=ShotKind.DANCE_CHOREOGRAPHY,
                    backend=SynthBackend.WAN_ANIMATE_14B if choreography_video_path else SynthBackend.WAN_S2V_14B,
                    framing=FramingStyle.FULL_BODY,
                    section=str(concept.get("section", "Chorus")),
                    look_id=look.look_id if look else "",
                    title=base_title,
                    camera_motion=preset_cfg["camera"],
                    environment_prompt=str(concept.get("env", "")),
                    start_frame=int(win["sf0"]),  # type: ignore[arg-type]
                    end_frame=int(win["ef0"]),  # type: ignore[arg-type]
                    duration_frames=int(win["df"]),  # type: ignore[arg-type]
                    start_sec=float(win["s0"]),  # type: ignore[arg-type]
                    end_sec=float(win["s1"]),  # type: ignore[arg-type]
                    duration_sec=float(win["dur"]),  # type: ignore[arg-type]
                    lyric_text=str(win["lyric_text"]),
                    active_vocal_ratio=float(win["active_vocal_ratio"]),  # type: ignore[arg-type]
                    drum_energy=float(win.get("drum_energy", 0.5)),  # type: ignore[arg-type]
                    performer_slot=perf_slot,
                    choreography_style=eff_choreo,
                    cast_mode=cast_mode,
                    driver_clip_path=choreography_video_path or None,
                    words=list(win["words"]),  # type: ignore[arg-type]
                )
            )
        elif is_artist_act:
            perf_slot = "feature" if (slot == "feature" and co_artist is not None) else "lead"
            active_looks = co_looks if perf_slot == "feature" else looks
            explicit_look = str(concept.get("look_id") or "")
            look = next((lk for lk in active_looks if lk.look_id == explicit_look), None)
            if look is None and active_looks:
                look = active_looks[(idx // 2) % len(active_looks)]
            shots.append(
                ShotSpec(
                    position=pos,
                    shot_id=sid,
                    kind=ShotKind.ARTIST_ACTION,
                    backend=SynthBackend.WAN_I2V_LATENTSYNC,
                    framing=FramingStyle.THREE_QUARTER,
                    section=str(concept.get("section", "Verse")),
                    look_id=look.look_id if look else "",
                    title=str(concept.get("title", f"Artist Motion {pos}")),
                    camera_motion=str(concept.get("camera_motion", "Low 28mm backward Steadicam tracking shot leading the artist")),
                    environment_prompt=str(concept.get("env", "")),
                    start_frame=int(win["sf0"]),  # type: ignore[arg-type]
                    end_frame=int(win["ef0"]),  # type: ignore[arg-type]
                    duration_frames=int(win["df"]),  # type: ignore[arg-type]
                    start_sec=float(win["s0"]),  # type: ignore[arg-type]
                    end_sec=float(win["s1"]),  # type: ignore[arg-type]
                    duration_sec=float(win["dur"]),  # type: ignore[arg-type]
                    lyric_text=str(win["lyric_text"]),
                    active_vocal_ratio=float(win["active_vocal_ratio"]),  # type: ignore[arg-type]
                    drum_energy=float(win.get("drum_energy", 0.5)),  # type: ignore[arg-type]
                    performer_slot=perf_slot,
                    cast_mode=cast_mode,
                    words=list(win["words"]),  # type: ignore[arg-type]
                )
            )
        elif is_vocal:
            perf_slot = "feature" if (slot == "feature" and co_artist is not None) else "lead"
            active_prof = co_artist if (perf_slot == "feature" and co_artist is not None) else artist
            active_looks = co_looks if perf_slot == "feature" else looks
            framing = framings_cycle[idx % len(framings_cycle)]
            sec_str = str(concept.get("section", "Verse"))
            mot_style = select_vocal_motion_style(genre or active_prof.genre, active_prof.vocal_delivery, pos, sec_str)
            explicit_look = str(concept.get("look_id") or "")
            look = next((lk for lk in active_looks if lk.look_id == explicit_look), None)
            if look is None and active_looks:
                look = active_looks[(idx // 2) % len(active_looks)]
            shots.append(
                ShotSpec(
                    position=pos,
                    shot_id=sid,
                    kind=ShotKind.VOCAL_PERFORMANCE,
                    backend=SynthBackend.WAN_I2V_LATENTSYNC,
                    framing=framing,
                    section=sec_str,
                    look_id=look.look_id if look else "",
                    title=str(concept.get("title", f"Bar {pos}")),
                    camera_motion=str(concept.get("camera_motion", "Low 35mm anamorphic dolly push-in")),
                    environment_prompt=str(concept.get("env", "")),
                    start_frame=int(win["sf0"]),  # type: ignore[arg-type]
                    end_frame=int(win["ef0"]),  # type: ignore[arg-type]
                    duration_frames=int(win["df"]),  # type: ignore[arg-type]
                    start_sec=float(win["s0"]),  # type: ignore[arg-type]
                    end_sec=float(win["s1"]),  # type: ignore[arg-type]
                    duration_sec=float(win["dur"]),  # type: ignore[arg-type]
                    lyric_text=str(win["lyric_text"]),
                    active_vocal_ratio=float(win["active_vocal_ratio"]),  # type: ignore[arg-type]
                    drum_energy=float(win.get("drum_energy", 0.5)),  # type: ignore[arg-type]
                    performer_slot=perf_slot,
                    motion_style=mot_style,
                    cast_mode=cast_mode,
                    driver_clip_path=vibe_driver_video_path or None,
                    words=list(win["words"]),  # type: ignore[arg-type]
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
                    camera_motion=str(concept.get("camera_motion", "Low dynamic tracking shot, 24mm anamorphic cinema lens")),
                    environment_prompt=str(concept.get("env", "")),
                    start_frame=int(win["sf0"]),  # type: ignore[arg-type]
                    end_frame=int(win["ef0"]),  # type: ignore[arg-type]
                    duration_frames=int(win["df"]),  # type: ignore[arg-type]
                    start_sec=float(win["s0"]),  # type: ignore[arg-type]
                    end_sec=float(win["s1"]),  # type: ignore[arg-type]
                    duration_sec=float(win["dur"]),  # type: ignore[arg-type]
                    lyric_text=str(win["lyric_text"]),
                    active_vocal_ratio=float(win["active_vocal_ratio"]),  # type: ignore[arg-type]
                    drum_energy=float(win.get("drum_energy", 0.5)),  # type: ignore[arg-type]
                    cast_mode=cast_mode,
                    words=list(win["words"]),  # type: ignore[arg-type]
                )
            )

    if eff_choreo != "none" and len(shots) >= 2 and not any(s.kind == ShotKind.DANCE_CHOREOGRAPHY for s in shots):
        cand_idx = next((i for i, s in enumerate(shots) if s.kind != ShotKind.DUET_PERFORMANCE), 0)
        preset_cfg = CHOREOGRAPHY_PRESETS.get(eff_choreo, CHOREOGRAPHY_PRESETS["hiphop_bounce"])
        shots[cand_idx].kind = ShotKind.DANCE_CHOREOGRAPHY
        shots[cand_idx].backend = SynthBackend.WAN_ANIMATE_14B if choreography_video_path else SynthBackend.WAN_S2V_14B
        shots[cand_idx].framing = FramingStyle.FULL_BODY
        shots[cand_idx].choreography_style = eff_choreo
        shots[cand_idx].driver_clip_path = choreography_video_path or None
        shots[cand_idx].camera_motion = preset_cfg["camera"]

    assert sum(s.duration_frames for s in shots) == total_frames, "Frame-sum zero-drift invariant violated!"
    return bpm, total_frames, total_dur, shots
