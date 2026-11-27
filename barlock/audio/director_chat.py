"""Conversational Music Video Creative Director (`barlock/audio/director_chat.py`).

Powers the live 'Chat-to-Music-Video' Studio experience:
- Artists describe their song, story, genre, culture, era, wardrobe, lighting, or specific scene changes
  in plain everyday English (just like talking to a human music video director).
- Uses Google Gemini (`gemini-2.5-flash` via `google-genai` when `GEMINI_API_KEY` is configured) or an
  OpenAI-compatible endpoint (`BARLOCK_LLM_BASE_URL`), with a rich deterministic offline director fallback
  so the chat box always responds immediately with:
  1. Plain-English director reply (zero em dashes, zero developer jargon).
  2. Structured Production Treatment (`genre`, `culture_and_era`, `film_look`, `vocal_delivery`,
     `wardrobe_notes`, `hair_or_headwear_notes`, `eyewear_style`, `has_jawline_beard`, `creative_brief`).
  3. Live 4-card Storyboard Preview (`Intro`, `Verse`, `Chorus Hook`, `Cutaway B-Roll`) ready for rendering.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Dict, List, Optional, Sequence

from barlock.audio.storyboard import CAST_MODE_LABELS, detect_culture_pack_key, generate_lyric_storyboard
from barlock.models import ArtistProfile
from barlock.synthesis.choreography import CHOREOGRAPHY_PRESETS, infer_choreography_preset_for_genre

FILM_LOOK_LABELS: Dict[str, str] = {
    "kodak_35mm": "35mm Kodak Vision3 Cinema Grain",
    "gta6_vice": "GTA 6 Vice-City Stylized Luxury Cinema",
    "vintage_16mm": "16mm Warm Vintage Film",
    "golden_hour": "Sunlit Golden Hour Natural",
    "neon_noir": "High-Contrast Midnight Neon",
    "crisp_4k": "Crisp Commercial Studio 4K",
    "vhs_90s": "90s Retro Camcorder Texture",
}


def _sanitize_plain_english(txt: str) -> str:
    s = str(txt or "").replace("\u2014", ", ").replace("\u2013", " to ").replace("--", ", ")
    return re.sub(r"\s+", " ", s).strip()


def _infer_film_look(blob: str, current: str = "kodak_35mm") -> str:
    low = blob.lower()
    if any(k in low for k in ("gta6", "gta 6", "gta-style", "gta style", "vice city", "leonida", "rockstar")):
        return "gta6_vice"
    if any(k in low for k in ("16mm", "vintage", "70s", "retro film", "indie film", "grainy warm")):
        return "vintage_16mm"
    if any(k in low for k in ("90s vhs", "camcorder", "vhs", "skate tape", "lo-fi tape")):
        return "vhs_90s"
    if any(k in low for k in ("golden hour", "golden-hour", "sunset", "sunlit", "sunny", "beach", "daylight", "ranch", "summer")):
        return "golden_hour"
    if any(k in low for k in ("neon", "cyber", "midnight club", "afterhours", "noir")):
        return "neon_noir"
    if any(k in low for k in ("clean 4k", "commercial", "fashion", "white studio", "cyclorama", "glossy")):
        return "crisp_4k"
    return current or "kodak_35mm"


def _infer_genre_label(pack_key: str, current_genre: str = "") -> str:
    if current_genre and current_genre.lower() not in ("auto", "any", ""):
        return current_genre
    mapping = {
        "country": "Country & Americana",
        "latin": "Latin, Reggaeton & Urbano",
        "afrobeats": "Afrobeats & Amapiano",
        "rnb": "R&B & Neo-Soul",
        "rock": "Rock, Indie & Alternative",
        "gospel": "Gospel & Soul",
        "pop": "Pop & Dance",
        "hiphop": "Hip-Hop & Rap",
    }
    return mapping.get(pack_key, "Contemporary Music")


def _infer_vocal_delivery(pack_key: str, blob: str) -> str:
    low = blob.lower()
    if any(k in low for k in ("rap", "bars", "drill", "trap", "fast flow", "hip-hop", "hip hop")):
        return "rap"
    if any(k in low for k in ("rock", "scream", "belt", "punk", "grunge", "metal")):
        return "rock_belt"
    if pack_key in ("rnb", "country", "gospel") or any(k in low for k in ("ballad", "slow", "acoustic", "soul", "singing")):
        return "melodic_singing"
    if pack_key in ("afrobeats", "latin", "pop") or any(k in low for k in ("dance", "party", "upbeat", "groove")):
        return "dance_chant"
    return "melodic_and_rhythmic"


def _extract_wardrobe_cues(blob: str, existing: str = "") -> str:
    low = blob.lower()
    found: List[str] = []
    wardrobe_patterns = [
        r"\b(leather jacket|denim jacket|silk shirt|linen shirt|tailored suit|tuxedo|hoodie|jersey|sundress|evening gown|flannel shirt|trench coat|varsity jacket|vintage tee|cowboy boots|white tee)\b",
    ]
    for pat in wardrobe_patterns:
        for m in re.finditer(pat, low):
            item = m.group(1)
            if item not in found:
                found.append(item)
    if found:
        return ", ".join(found)
    return existing


def _infer_choreography_mode(blob: str, genre: str, current: str = "none") -> str:
    low = blob.lower()
    if any(k in low for k in ("no dance", "vocal only", "singing only", "no choreography")):
        return "none"
    for preset_key in CHOREOGRAPHY_PRESETS:
        if preset_key in low:
            return preset_key
    dance_cues = (
        "choreograph",
        "full-body dance",
        "full body dance",
        "footwork",
        "two-step",
        "two step",
        "dance break",
        "dancing",
        "dancer",
        "street bounce",
        "amapiano",
        "salsa step",
    )
    if any(k in low for k in dance_cues):
        return infer_choreography_preset_for_genre(genre, "auto")
    return current if current in CHOREOGRAPHY_PRESETS else "none"


def _infer_cast_mode(blob: str, current: str = "auto") -> str:
    low = blob.lower()
    if any(k in low for k in ("solo only", "no crowd", "empty room", "just me", "alone in")):
        return "solo_intimate"
    if any(k in low for k in ("vip", "bottle", "sparkler", "women", "girls", "yacht party", "pool party", "club party", "crew")):
        return "vip_cast_and_party"
    if any(k in low for k in ("love interest", "co-star", "costar", "leading lady", "partner story", "romance")):
        return "lead_costar_story"
    if any(k in low for k in ("concert crowd", "live band", "stage crowd", "packed venue", "audience", "choir")):
        return "crowd_and_stage"
    return current if current in CAST_MODE_LABELS else "auto"


def _extract_co_artist_hint(blob: str, existing: str = "") -> str:
    m = re.search(r"\b(?:feat\.?|featuring|duet\s+with|guest\s+vocalist|ft\.?)\s+([A-Za-z0-9][A-Za-z0-9\s&'.-]{1,26})", blob, flags=re.IGNORECASE)
    if m:
        cand = m.group(1).strip(" ,.;:!?")
        cand = re.split(r"\b(?:in|on|at|with|trading|singing|wearing|under)\b", cand, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ,.;")
        if cand:
            return cand[:32]
    if any(k in blob.lower() for k in ("duet", "two singers", "two vocalists", "featured artist", "guest verse")):
        return existing or "Featured Vocalist"
    return existing


def _build_preview_cards(
    stage_name: str,
    song_title: str,
    treatment: Dict[str, object],
) -> List[Dict[str, str]]:
    artist = ArtistProfile(
        artist_id="preview_artist",
        stage_name=stage_name or "Artist",
        trigger_token="previewartistperson",
        genre=str(treatment.get("genre") or ""),
        culture_and_era=str(treatment.get("culture_and_era") or ""),
        vocal_delivery=str(treatment.get("vocal_delivery") or "melodic_and_rhythmic"),
        wardrobe_notes=str(treatment.get("wardrobe_notes") or ""),
    )
    sample_windows = [
        {"kind": "cinema_action", "start_sec": 0.0, "end_sec": 2.8, "lyric_text": "", "active_vocal_ratio": 0.0},
        {"kind": "vocal_performance", "start_sec": 2.8, "end_sec": 6.0, "lyric_text": str(treatment.get("creative_brief") or ""), "active_vocal_ratio": 0.78},
        {"kind": "vocal_performance", "start_sec": 32.0, "end_sec": 35.2, "lyric_text": song_title, "active_vocal_ratio": 0.90},
        {"kind": "artist_action", "start_sec": 35.2, "end_sec": 38.0, "lyric_text": "", "active_vocal_ratio": 0.50},
    ]
    # Keep preview fast & deterministic unless LLM returned explicit scenes
    old_gem = os.environ.get("BARLOCK_USE_GEMINI_STORYBOARD")
    old_url = os.environ.get("BARLOCK_LLM_BASE_URL")
    try:
        os.environ["BARLOCK_USE_GEMINI_STORYBOARD"] = "0"
        os.environ["BARLOCK_LLM_BASE_URL"] = ""
        scenes = generate_lyric_storyboard(
            sample_windows,
            artist=artist,
            song_title=song_title or "Untitled Single",
            creative_brief=str(treatment.get("creative_brief") or ""),
            genre=str(treatment.get("genre") or ""),
            culture_and_era=str(treatment.get("culture_and_era") or ""),
            film_look=str(treatment.get("film_look") or "kodak_35mm"),
            cast_mode=str(treatment.get("cast_mode") or "auto"),
        )
    finally:
        if old_gem is None:
            os.environ.pop("BARLOCK_USE_GEMINI_STORYBOARD", None)
        else:
            os.environ["BARLOCK_USE_GEMINI_STORYBOARD"] = old_gem
        if old_url is None:
            os.environ.pop("BARLOCK_LLM_BASE_URL", None)
        else:
            os.environ["BARLOCK_LLM_BASE_URL"] = old_url

    role_labels = ["Opening Atmosphere Cut", "Verse 1 Vocal Performance", "Chorus Hook Performance", "Artist Lifestyle Motion"]
    choreo_mode = str(treatment.get("choreography_mode") or "none")
    co_name = str(treatment.get("co_artist_name") or "").strip()
    cards: List[Dict[str, str]] = []
    for idx, sc in enumerate(scenes[:4]):
        slot_lbl = role_labels[idx]
        title_lbl = _sanitize_plain_english(sc.get("title", f"Scene {idx+1}"))
        cam_lbl = _sanitize_plain_english(sc.get("camera_motion", ""))
        desc_lbl = _sanitize_plain_english(sc.get("env", ""))
        if idx == 2 and co_name:
            slot_lbl = "Chorus 2-Singer Duet Two-Shot"
            title_lbl = f"{title_lbl} (Duet)"
            cam_lbl = "Wide 35mm anamorphic two-shot dolly"
            desc_lbl = f"Both {stage_name or 'Lead Vocalist'} and {co_name} framed side by side trading vocal lines in {desc_lbl}."
        elif idx == 3 and choreo_mode in CHOREOGRAPHY_PRESETS:
            preset_cfg = CHOREOGRAPHY_PRESETS[choreo_mode]
            slot_lbl = "Full-Body Dance Choreography"
            title_lbl = preset_cfg["label"]
            cam_lbl = preset_cfg["camera"]
            desc_lbl = f"Head-to-shoe stage framing with {preset_cfg['motion']}."
        cards.append(
            {
                "slot": slot_lbl,
                "title": title_lbl,
                "camera": cam_lbl,
                "description": _sanitize_plain_english(desc_lbl),
            }
        )
    return cards


def chat_with_creative_director(
    message: str,
    history: Optional[Sequence[Dict[str, str]]] = None,
    current_treatment: Optional[Dict[str, object]] = None,
    stage_name: str = "",
    song_title: str = "",
    social_summary: str = "",
    allow_llm: bool = True,
) -> Dict[str, object]:
    """Process one conversational turn with the BarLock Music Video Creative Director."""
    cur = dict(current_treatment or {})
    user_msg = _sanitize_plain_english(message)
    hist_list = list(history or [])[-8:]

    sys_instruction = (
        "You are BarLock's Creative Director for music videos across every genre and culture worldwide. "
        "Speak in warm, direct, plain everyday English about the music video itself (locations, culture, outfits, "
        "era, camera movement, lighting, color grade, and story). Never use em dashes and never use developer jargon. "
        "Return ONLY valid JSON with keys: "
        "\"reply\" (2 to 4 plain sentences confirming how you shaped the video direction and inviting the artist to "
        "upload their track or run a free 15-second chorus hook preview), "
        "\"treatment\" (object with keys: \"genre\", \"culture_and_era\", \"film_look\" in "
        "[\"kodak_35mm\",\"vintage_16mm\",\"golden_hour\",\"neon_noir\",\"crisp_4k\",\"vhs_90s\"], "
        "\"vocal_delivery\" in [\"rap\",\"melodic_singing\",\"rock_belt\",\"dance_chant\",\"melodic_and_rhythmic\"], "
        "\"choreography_mode\" in [\"none\",\"afrobeats_footwork\",\"hiphop_bounce\",\"latin_urbano_step\",\"pop_stage_formation\",\"rnb_smooth_sway\",\"country_stage_step\"], "
        "\"co_artist_name\" (stage name if the artist requests a duet or featured singer, else empty string), "
        "\"wardrobe_notes\", \"hair_or_headwear_notes\", \"eyewear_style\", \"has_jawline_beard\" boolean, "
        "\"burn_kinetic_lyrics\" boolean, \"creative_brief\" 25-60 words summarizing locations, culture, lighting, and mood), "
        "and \"preview_scenes\" (array of 4 objects, each with \"slot\", \"title\", \"camera\", \"description\")."
    )

    context_payload = {
        "stage_name": stage_name or "Artist",
        "song_title": song_title or "New Single",
        "social_summary": social_summary,
        "current_treatment": cur,
        "recent_chat": hist_list,
        "artist_request": user_msg,
    }

    if allow_llm:
        for use_vertex in (False, True):
            try:
                from google import genai
                from google.genai import types

                if not use_vertex:
                    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
                    if not gemini_key:
                        continue
                    client = genai.Client(api_key=gemini_key)
                else:
                    gcp_proj = os.environ.get("GOOGLE_CLOUD_PROJECT", "gen-lang-client-0956925655").strip()
                    if not gcp_proj:
                        continue
                    client = genai.Client(vertexai=True, project=gcp_proj, location="global")

                model_id = "gemini-3.5-flash" if use_vertex else "gemini-2.5-flash"
                resp = client.models.generate_content(
                    model=model_id,
                    contents=f"{sys_instruction}\n\n{json.dumps(context_payload)}",
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.65),
                )
                parsed = json.loads(resp.text or "{}")
                if isinstance(parsed, dict) and parsed.get("reply") and isinstance(parsed.get("treatment"), dict):
                    tr = parsed["treatment"]
                    tr["creative_brief"] = _sanitize_plain_english(str(tr.get("creative_brief") or user_msg))
                    tr["choreography_mode"] = _infer_choreography_mode(
                        f"{user_msg} {tr.get('choreography_mode', '')}",
                        str(tr.get("genre") or cur.get("genre") or ""),
                        str(cur.get("choreography_mode") or "none"),
                    )
                    tr["cast_mode"] = _infer_cast_mode(
                        f"{user_msg} {tr.get('cast_mode', '')}",
                        str(cur.get("cast_mode") or "auto"),
                    )
                    tr["co_artist_name"] = _sanitize_plain_english(
                        str(tr.get("co_artist_name") or _extract_co_artist_hint(user_msg, str(cur.get("co_artist_name") or "")))
                    )
                    scenes = parsed.get("preview_scenes")
                    if not isinstance(scenes, list) or len(scenes) < 3:
                        scenes = _build_preview_cards(stage_name, song_title, tr)
                    else:
                        scenes = [
                            {
                                "slot": _sanitize_plain_english(s.get("slot", "Scene")),
                                "title": _sanitize_plain_english(s.get("title", "Cinema Shot")),
                                "camera": _sanitize_plain_english(s.get("camera", "35mm Steadicam glide")),
                                "description": _sanitize_plain_english(s.get("description", "")),
                            }
                            for s in scenes[:4]
                        ]
                    return {
                        "ok": True,
                        "engine": "gemini-vertex" if use_vertex else "gemini-api",
                        "reply": _sanitize_plain_english(str(parsed["reply"])),
                        "treatment": tr,
                        "preview_scenes": scenes,
                    }
            except Exception:
                continue

        base_url = os.environ.get("BARLOCK_LLM_BASE_URL", "").strip()
        if base_url:
            try:
                llm_model = os.environ.get("BARLOCK_LLM_MODEL", "qwen2.5:14b").strip()
                llm_key = os.environ.get("BARLOCK_LLM_API_KEY", "ollama").strip()
                body = json.dumps(
                    {
                        "model": llm_model,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": sys_instruction},
                            {"role": "user", "content": json.dumps(context_payload)},
                        ],
                        "temperature": 0.65,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{base_url.rstrip('/')}/chat/completions",
                    data=body,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {llm_key}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    raw = json.loads(r.read().decode("utf-8"))
                    parsed = json.loads(raw["choices"][0]["message"]["content"])
                    if isinstance(parsed, dict) and parsed.get("reply") and isinstance(parsed.get("treatment"), dict):
                        tr = parsed["treatment"]
                        scenes = parsed.get("preview_scenes") or _build_preview_cards(stage_name, song_title, tr)
                        return {
                            "ok": True,
                            "engine": llm_model,
                            "reply": _sanitize_plain_english(str(parsed["reply"])),
                            "treatment": tr,
                            "preview_scenes": scenes[:4],
                        }
            except Exception:
                pass

    # Deterministic offline Creative Director (instant response with zero external keys)
    combined = f"{cur.get('genre', '')} {cur.get('culture_and_era', '')} {cur.get('creative_brief', '')} {user_msg}".strip()
    pack_key = detect_culture_pack_key(str(cur.get("genre", "")), str(cur.get("culture_and_era", "")), combined)
    genre_lbl = _infer_genre_label(pack_key, str(cur.get("genre", "")))
    film_look = _infer_film_look(user_msg, str(cur.get("film_look") or "kodak_35mm"))
    delivery = _infer_vocal_delivery(pack_key, combined)
    wardrobe = _extract_wardrobe_cues(user_msg, str(cur.get("wardrobe_notes") or ""))
    lyrics_burn = bool(cur.get("burn_kinetic_lyrics", False)) or any(
        k in user_msg.lower() for k in ("lyric", "captions", "subtitles", "words on screen", "karaoke")
    )
    has_beard = bool(cur.get("has_jawline_beard", False)) or ("beard" in user_msg.lower() or "goatee" in user_msg.lower())
    choreo_mode = _infer_choreography_mode(user_msg, genre_lbl, str(cur.get("choreography_mode") or "none"))
    cast_mode = _infer_cast_mode(user_msg, str(cur.get("cast_mode") or "auto"))
    co_artist_name = _extract_co_artist_hint(user_msg, str(cur.get("co_artist_name") or ""))

    prev_brief = str(cur.get("creative_brief") or "").strip()
    merged_brief = f"{prev_brief}. {user_msg}".strip(". ") if prev_brief and user_msg not in prev_brief else (user_msg or prev_brief)
    merged_brief = merged_brief[-320:]

    treatment: Dict[str, object] = {
        "genre": genre_lbl,
        "culture_and_era": _sanitize_plain_english(str(cur.get("culture_and_era") or user_msg[:90])),
        "film_look": film_look,
        "vocal_delivery": delivery,
        "cast_mode": cast_mode,
        "choreography_mode": choreo_mode,
        "co_artist_name": co_artist_name,
        "wardrobe_notes": wardrobe,
        "hair_or_headwear_notes": str(cur.get("hair_or_headwear_notes") or ""),
        "eyewear_style": str(cur.get("eyewear_style") or ""),
        "has_jawline_beard": has_beard,
        "burn_kinetic_lyrics": lyrics_burn,
        "creative_brief": merged_brief,
    }
    cards = _build_preview_cards(stage_name, song_title, treatment)
    look_label = FILM_LOOK_LABELS.get(film_look, "35mm Cinema")
    wardrobe_sentence = f" Wardrobe is locked to {wardrobe}." if wardrobe else ""
    choreo_sentence = (
        f" Full-body {CHOREOGRAPHY_PRESETS[choreo_mode]['label']} cuts are scheduled on high-energy bars."
        if choreo_mode in CHOREOGRAPHY_PRESETS
        else ""
    )
    duet_sentence = f" Two-singer duet framing is enabled for {co_artist_name}." if co_artist_name else ""
    reply = (
        f"Locked in your {genre_lbl} direction on {look_label}.{wardrobe_sentence}{choreo_sentence}{duet_sentence} "
        f"I mapped four sample scenes below with directional lighting and beat-snapped camera movement matching your note. "
        f"Upload your song and photos (or paste your social link) to render a free 15-second chorus hook preview or full 1080p master."
    )
    return {
        "ok": True,
        "engine": "barlock-director",
        "reply": _sanitize_plain_english(reply),
        "treatment": treatment,
        "preview_scenes": cards,
    }
