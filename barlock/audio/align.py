"""20ms Syllable, Word & Bilabial Lip-Closure Alignment Engine (MIT / BSD stack).

Combines `faster-whisper` word timestamps (or an existing verified JSON transcript) with
20ms vocal energy onset/offset tightening and `B/M/P` bilabial closure tagging so:
1. No vocal performance cut ever opens mid-syllable or sits on dead lead-in silence.
2. Our Quality Inspector can verify that the performer's lips physically close on `B/M/P` words.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import List

import librosa
import numpy as np

from barlock.audio.stems import compute_vocal_activity_curve
from barlock.models import WordSpan

BILABIAL_RE = re.compile(r"(?:^|[aeiouy])([bmp]|mm|bb|pp)", re.IGNORECASE)


def word_requires_lip_closure(word: str) -> bool:
    clean = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not clean:
        return False
    return bool(clean[0] in ("b", "m", "p") or clean[-1] in ("b", "m", "p") or BILABIAL_RE.search(clean))


def tighten_word_spans_to_dry_vocal(words: List[WordSpan], dry_vocal_path: str) -> List[WordSpan]:
    """Snap word start/end times to actual 20ms dry vocal energy edges so Whisper padding never leaks silence."""
    wav, _ = librosa.load(dry_vocal_path, sr=16000, mono=True)
    act = compute_vocal_activity_curve(wav, sr=16000, hz=50)
    n = len(act)
    tightened: List[WordSpan] = []

    for w in words:
        i0 = max(0, min(n - 1, int(round(w.start_sec * 50))))
        i1 = max(i0 + 1, min(n, int(round(w.end_sec * 50))))
        # Trim leading frames below 0.06 vocal activity (up to 240ms)
        trim_limit = min(i1 - 1, i0 + 12)
        while i0 < trim_limit and act[i0] < 0.06:
            i0 += 1
        # Trim trailing frames below 0.05 vocal activity
        floor_limit = max(i0 + 1, i1 - 12)
        while i1 > floor_limit and act[i1 - 1] < 0.05:
            i1 -= 1
        tightened.append(
            WordSpan(
                word=w.word,
                start_sec=round(i0 / 50.0, 3),
                end_sec=round(max(i0 + 1, i1) / 50.0, 3),
                closes_lips=word_requires_lip_closure(w.word),
            )
        )
    return tightened


def load_or_transcribe_words(
    dry_vocal_path: str,
    transcript_json_path: str | None = None,
    whisper_model: str = "medium",
) -> List[WordSpan]:
    """Load word timestamps from an existing transcript JSON or run `faster-whisper` word-level alignment."""
    raw_words: List[WordSpan] = []

    if transcript_json_path and Path(transcript_json_path).exists():
        data = json.loads(Path(transcript_json_path).read_text(encoding="utf-8"))
        # Support Whisper/Suno/custom word formats: `words` list or `segments[*].words` or `chunks`
        items = []
        if isinstance(data, dict):
            if isinstance(data.get("words"), list):
                items = data["words"]
            elif isinstance(data.get("segments"), list):
                for seg in data["segments"]:
                    if isinstance(seg.get("words"), list):
                        items.extend(seg["words"])
                    elif "start" in seg and "text" in seg:
                        # Subdivide segment evenly across whitespace words if per-word array absent
                        toks = str(seg["text"]).strip().split()
                        if toks:
                            s0, s1 = float(seg["start"]), float(seg["end"])
                            dt = max(0.04, (s1 - s0) / len(toks))
                            for k, tk in enumerate(toks):
                                items.append({"word": tk, "start": s0 + k * dt, "end": s0 + (k + 1) * dt})
            elif isinstance(data.get("chunks"), list):
                for ch in data["chunks"]:
                    ts = ch.get("timestamp") or [ch.get("start", 0.0), ch.get("end", 0.0)]
                    txt = str(ch.get("text", "")).strip()
                    if txt and ts[0] is not None:
                        s0 = float(ts[0])
                        s1 = float(ts[1]) if ts[1] is not None else s0 + 0.28
                        items.append({"word": txt, "start": s0, "end": s1})
        for it in items:
            wtxt = str(it.get("word") or it.get("text") or "").strip()
            if not wtxt:
                continue
            s0 = float(it.get("start", it.get("start_sec", 0.0)))
            s1 = float(it.get("end", it.get("end_sec", s0 + 0.22)))
            raw_words.append(WordSpan(word=wtxt, start_sec=s0, end_sec=max(s0 + 0.04, s1), closes_lips=word_requires_lip_closure(wtxt)))

    if not raw_words:
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel(whisper_model, device="auto", compute_type="int8")
        segments, _ = model.transcribe(dry_vocal_path, word_timestamps=True, vad_filter=True)
        for seg in segments:
            for w in seg.words or []:
                txt = (w.word or "").strip()
                if txt:
                    raw_words.append(
                        WordSpan(
                            word=txt,
                            start_sec=float(w.start),
                            end_sec=max(float(w.start) + 0.04, float(w.end)),
                            closes_lips=word_requires_lip_closure(txt),
                        )
                    )

    return tighten_word_spans_to_dry_vocal(raw_words, dry_vocal_path)
