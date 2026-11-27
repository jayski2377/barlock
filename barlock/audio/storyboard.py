"""Multi-Genre, Culture-Grounded Storyboard & Cinematography Director (`barlock/audio/storyboard.py`).

Generates a unique, lyric-matched location, directional lighting setup, camera lens/rig, and section arc
for every bar of a song across any genre, culture, or era via:
1. Open-source OpenAI-compatible LLM (`BARLOCK_LLM_BASE_URL`, e.g. Ollama `qwen2.5:14b` / `vLLM`).
2. Google Gemini API (`GEMINI_API_KEY` via `google-genai` when `BARLOCK_USE_GEMINI_STORYBOARD=1`).
3. Offline Culture & Genre Semantic Matcher spanning 8 genre/culture world libraries (Hip-Hop, R&B/Soul,
   Latin/Reggaeton/Corridos, Afrobeats/Amapiano, Country/Americana, Pop/Dance, Rock/Indie, Gospel/Acoustic)
   so every artist gets authentic environments and directional light physics even offline.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from barlock.models import ArtistProfile

# Default urban luxury cinema worlds (preserved for Hip-Hop/Trap and existing tests)
LYRIC_CINEMA_WORLDS: List[Dict[str, object]] = [
    {
        "keywords": {"cash", "money", "bank", "vault", "stacks", "hundred", "bands", "count", "wire", "paid", "rich"},
        "title": "Brushed-Steel Private Vault",
        "vocal_env": "inside a dim brushed-steel underground bank vault with warm overhead tungsten key light raking from the left across safety deposit boxes and banded currency stacks",
        "action_env": "macro anamorphic tracking shot gliding across neatly banded hundred-dollar stacks on dark marble under warm overhead spotlights",
    },
    {
        "keywords": {"whip", "car", "coupe", "drive", "lane", "speed", "dash", "wheel", "foreign", "benz", "rari", "lambo", "street", "road"},
        "title": "Midnight Ocean Causeway Run",
        "vocal_env": "leaning beside a matte-black widebody coupe parked on a rain-slick coastal causeway bridge with warm sodium streetlamp light from camera right and bay reflections behind",
        "action_env": "low asphalt pursuit tracking shot of a matte-black widebody coupe roaring across a coastal causeway at midnight with wet tire spray",
    },
    {
        "keywords": {"boat", "yacht", "water", "ocean", "sea", "wave", "port", "harbor", "dock", "island", "coast", "bay"},
        "title": "Deep-Water Marina Midnight Dock",
        "vocal_env": "standing on the teak aft deck of an offshore cigarette boat moored in a midnight marina with turquoise water reflections and warm cabin rim light",
        "action_env": "low water-skimming tracking shot of a twin-engine offshore boat slicing across moonlit harbor chop past downtown skyline towers",
    },
    {
        "keywords": {"top", "sky", "roof", "penthouse", "high", "view", "city", "tower", "clouds", "above", "throne", "king"},
        "title": "Penthouse Terrace Over Downtown",
        "vocal_env": "on a 50th-floor open-air penthouse terrace framed by warm travertine columns with architectural side lighting and metropolitan highway trails below",
        "action_env": "sweeping aerial cinema glide past illuminated glass skyscrapers toward a warm-lit top-floor penthouse terrace at night",
    },
    {
        "keywords": {"club", "vip", "night", "lights", "neon", "bottle", "party", "smoke", "dance", "crowd", "lounge"},
        "title": "Velvet Rope Amber VIP Lounge",
        "vocal_env": "inside a private velvet-booth VIP mezzanine lit by warm amber practical lamps on the left and hazy spotlight beams behind",
        "action_env": "slow cinema dolly push through dark crimson club haze past crystal decanters catching warm gold rim light",
    },
    {
        "keywords": {"ice", "chain", "gold", "watch", "wrist", "diamond", "shine", "drip", "freeze", "ring", "versace"},
        "title": "Obsidian Showroom Spotlight",
        "vocal_env": "inside a minimalist black-marble gallery lit by a directional overhead warm-white cinema softbox and subtle gold wall grazers",
        "action_env": "shallow depth-of-field close cinema pan across polished black marble, warm amber prism reflections, and luxury showroom glass",
    },
    {
        "keywords": {"mic", "studio", "beat", "track", "verse", "spit", "bars", "sound", "speaker", "bass", "booth"},
        "title": "Analog SSL Recording Suite",
        "vocal_env": "in front of a wide-format analog mixing console glowing with warm amber VU meters, mahogany acoustic diffusers, and directional tungsten key light",
        "action_env": "smooth lateral slider shot across glowing analog console faders and warm vacuum-tube preamps in a dark recording room",
    },
    {
        "keywords": {"palm", "miami", "vice", "south", "heat", "summer", "tropics", "boulevard", "strip", "motel"},
        "title": "Palm Art-Deco Oceanfront Strip",
        "vocal_env": "under towering royal palms along a wet art-deco oceanfront boulevard lit by coral and warm gold hotel marquee light from camera left",
        "action_env": "low tracking shot through rain-glossed palm shadows and art-deco reflections on wet asphalt",
    },
    {
        "keywords": {"jet", "fly", "tarmac", "hangar", "wing", "land", "private", "flight", "runway"},
        "title": "Private Hangar Wet Tarmac",
        "vocal_env": "standing on rain-slick private hangar tarmac beside a matte-charcoal executive jet staircase lit by warm amber hangar floodlights",
        "action_env": "wide anamorphic tracking glide past a sleek dark executive jet parked on wet midnight runway concrete with blue taxiway lights",
    },
    {
        "keywords": {"real", "life", "live", "boss", "hustle", "grind", "move", "power", "empire", "own", "win"},
        "title": "Gated Limestone Courtyard",
        "vocal_env": "in the palm-lined limestone motor court of a modern coastal estate lit by warm architectural uplights and a glowing pool behind",
        "action_env": "cinematic crane push through wrought-iron estate gates toward a warm-lit limestone villa courtyard at night",
    },
    {
        "keywords": {"shadow", "dark", "late", "midnight", "quiet", "cold", "rain", "storm", "alley", "smoke"},
        "title": "Rain-Lit Industrial Underpass",
        "vocal_env": "beneath a concrete architectural overpass where drifting steam catches warm sodium streetlamp rim light from the right and cool rain bokeh",
        "action_env": "moody 35mm dolly shot through rising street steam illuminated by warm amber headlights in wet concrete puddles",
    },
    {
        "keywords": {"burn", "tire", "drift", "spin", "intersection", "corner", "block", "side"},
        "title": "Midnight Intersection Tire Smoke",
        "vocal_env": "framed in front of swirling backlit tire smoke and warm halogen headlamp beams at a closed midnight warehouse intersection",
        "action_env": "dynamic low-angle cinema tracking shot of a dark muscle coupe carving a clean drift arc through glowing amber tire smoke",
    },
]

CULTURE_GENRE_WORLD_PACKS: Dict[str, List[Dict[str, object]]] = {
    "rnb": [
        {
            "keywords": {"love", "heart", "touch", "close", "skin", "hold", "kiss", "body", "stay", "feel"},
            "title": "Candlelit Velvet Listening Loft",
            "vocal_env": "inside a warm brick-and-mahogany vinyl listening loft lit by amber tungsten floor lamps from camera left and soft rain streaks on tall factory windows",
            "action_env": "macro 50mm cinema glide across a spinning vinyl record needle and warm candle reflections on dark walnut wood",
        },
        {
            "keywords": {"rain", "night", "window", "phone", "call", "miss", "late", "alone", "tears", "glass"},
            "title": "Rain-Streaked High-Rise Glass",
            "vocal_env": "standing beside floor-to-ceiling rain-beaded apartment glass with warm amber city lights casting soft side shadows across cheekbones",
            "action_env": "shallow focus close-up of rain droplets sliding down warm-lit penthouse glass over blurred city twilight",
        },
        {
            "keywords": {"sing", "song", "melody", "voice", "piano", "keys", "slow", "groove", "vibe"},
            "title": "Vintage Fender Rhodes Studio",
            "vocal_env": "beside a vintage suitcase electric piano and brass studio condenser mic bathed in a single overhead warm spotlight and velvet curtain shadows",
            "action_env": "slow lateral dolly across warm ivory piano keys, brass mic suspension, and drifting studio dust motes",
        },
        {
            "keywords": {"sun", "sunset", "golden", "silk", "breeze", "rooftop", "wine", "evening", "sky"},
            "title": "Amber Dusk Terrace Lounge",
            "vocal_env": "on an intimate linen-draped rooftop terrace at golden dusk with low sunset light raking from camera right and warm string bulbs behind",
            "action_env": "smooth gimbal push past linen curtains billowing in evening breeze toward a glowing amber skyline",
        },
    ],
    "country": [
        {
            "keywords": {"road", "truck", "dust", "highway", "miles", "drive", "chevy", "ford", "town", "home"},
            "title": "Golden-Hour Gravel Backroad",
            "vocal_env": "leaning by the chrome tailgate of a classic pickup truck on a dusty country two-lane road with low golden sunlight raking from camera left",
            "action_env": "low tracking shot of dusty cowboy boots stepping onto gravel beside a sunlit vintage pickup fender",
        },
        {
            "keywords": {"barn", "wood", "guitar", "strings", "porch", "whiskey", "oak", "old", "truth"},
            "title": "Sunbeam Cedar Barn Doorway",
            "vocal_env": "framed in the wide open timber doorway of an aged cedar barn where crisp afternoon sunbeams cut through floating dust motes from behind",
            "action_env": "close 35mm cinema pan across weathered acoustic guitar spruce wood and sunlit barn timber grain",
        },
        {
            "keywords": {"bar", "neon", "beer", "dance", "band", "stage", "friday", "saturday", "honky", "crowd"},
            "title": "Warm Neon Honky-Tonk Stage",
            "vocal_env": "on a scarred pine honky-tonk stage in front of vintage tweed amplifiers lit by warm amber stage spots and soft red neon rim light",
            "action_env": "tracking glide past glowing vacuum tubes on a vintage tweed guitar amp and warm barroom string lights",
        },
        {
            "keywords": {"field", "sky", "wind", "river", "creek", "sun", "free", "wild", "heart", "land"},
            "title": "Amber Pasture Fence Overlook",
            "vocal_env": "standing along a weathered split-rail ranch fence overlooking rolling golden grass hills under warm late-afternoon side sunlight",
            "action_env": "sweeping crane glide over wind-rippled golden meadow grass toward distant blue ridge hills at sunset",
        },
    ],
    "latin": [
        {
            "keywords": {"baila", "dance", "calle", "noche", "party", "fuego", "ritmo", "club", "caliente", "sol"},
            "title": "San Juan Twilight Cobblestone Plaza",
            "vocal_env": "on wet blue cobblestone streets between pastel colonial facades strung with warm overhead festoon bulbs and coral sunset rim light",
            "action_env": "fluid Steadicam glide across glistening blue cobblestones reflecting warm tungsten balcony lanterns at dusk",
        },
        {
            "keywords": {"mar", "playa", "beach", "island", "ola", "summer", "breeze", "palm", "agua", "sun"},
            "title": "Sunlit Oceanfront Coral Terraza",
            "vocal_env": "on a whitewashed stone coastal terrace overlooking turquoise Caribbean surf with crisp golden afternoon sunlight from camera right",
            "action_env": "sweeping coastal tracking shot past swaying palm fronds and turquoise waves breaking against limestone cliffs",
        },
        {
            "keywords": {"amor", "corazon", "beso", "ojos", "piel", "vida", "mujer", "contigo", "luna"},
            "title": "Terracotta Hacienda Courtyard",
            "vocal_env": "inside an open-air terracotta courtyard framed by bougainvillea arches, wrought-iron lanterns, and warm candlelit stone shadows",
            "action_env": "slow dolly push through arched hacienda colonnades lit by warm amber courtyard torches at twilight",
        },
        {
            "keywords": {"troca", "rancho", "desert", "oro", "calle", "jefe", "banda", "fierro", "camino"},
            "title": "Sonoran Sunset Desert Highway",
            "vocal_env": "beside a custom chrome-trimmed pickup parked among towering saguaro silhouettes under fiery orange desert sunset side light",
            "action_env": "low-angle cinema pan across polished chrome wheels and red desert dust glowing in golden dusk light",
        },
    ],
    "afrobeats": [
        {
            "keywords": {"vibe", "dance", "party", "move", "body", "rhythm", "drum", "shayo", "night", "groove"},
            "title": "Lagos Golden-Hour Rooftop Social",
            "vocal_env": "on a lush tropical rooftop lounge draped in woven textiles and palms with warm amber sunset key light and glowing festoon bulbs",
            "action_env": "smooth Steadicam glide past brass percussion instruments, tropical monstera leaves, and warm sunset glass reflections",
        },
        {
            "keywords": {"water", "beach", "island", "sun", "breeze", "coast", "gold", "shine", "fine"},
            "title": "Sunlit Atlantic Palm Boardwalk",
            "vocal_env": "along a sunlit timber coastal promenade lined with coconut palms and ocean spray catching bright golden-hour rim light",
            "action_env": "wide cinema tracking shot skimming golden sand and rolling Atlantic surf under warm afternoon sun",
        },
        {
            "keywords": {"love", "baby", "sweet", "queen", "king", "heart", "touch", "smile", "eyes"},
            "title": "Terracotta Courtyard & Woven Tapestry",
            "vocal_env": "in a sun-drenched modern courtyard with earth-toned plaster walls, geometric woven art, and crisp natural courtyard side shadows",
            "action_env": "close shallow-focus slider shot across rich handwoven indigo-and-ochre cloth and warm architectural plaster",
        },
        {
            "keywords": {"sound", "beat", "bass", "piano", "log", "club", "lights", "loud"},
            "title": "Amber Open-Air Sound System Courtyard",
            "vocal_env": "in front of custom birchwood hi-fi speaker stacks inside an open-air night garden lit by warm tungsten overhead spots and emerald foliage",
            "action_env": "low-angle dolly push toward towering custom wooden speaker cabinets vibrating under warm amber stage lamps",
        },
    ],
    "pop": [
        {
            "keywords": {"light", "shine", "star", "flash", "camera", "look", "fashion", "iconic", "glam"},
            "title": "Sculpted White Cyclorama Studio",
            "vocal_env": "center-frame on a seamless architectural white studio cyclorama sculpted by crisp directional key light from the left and warm gold rim light",
            "action_env": "sleek cinema crane sweep across studio fresnel lamps flaring gently over a minimalist high-fashion set",
        },
        {
            "keywords": {"dance", "floor", "mirror", "night", "beat", "heart", "electric", "neon", "pulse"},
            "title": "Mirror-Ball Prism Stage",
            "vocal_env": "under hundreds of crisp revolving mirror-ball light flecks inside a midnight theatre stage with sharp magenta and warm tungsten side beams",
            "action_env": "dynamic 35mm tracking shot through shimmering silver mirror-ball light shafts cutting across dark polished stage flooring",
        },
        {
            "keywords": {"drive", "summer", "wind", "sun", "sky", "california", "dream", "free", "fast"},
            "title": "Sunlit Pacific Cliffside Convertible",
            "vocal_env": "leaning against a vintage pastel convertible overlooking sparkling blue coastal cliffs in crisp late-afternoon golden sunlight",
            "action_env": "sweeping coastal highway tracking shot along sunlit ocean cliffs with natural lens flare",
        },
        {
            "keywords": {"room", "mirror", "glass", "alone", "think", "change", "new", "world"},
            "title": "Brutalist Glass & Concrete Gallery",
            "vocal_env": "inside a soaring architectural concrete-and-glass gallery sliced by dramatic diagonal shafts of natural afternoon window light",
            "action_env": "architectural dolly glide across geometric sunlight beams moving over raw concrete and tall mirror panels",
        },
    ],
    "rock": [
        {
            "keywords": {"loud", "scream", "amp", "burn", "break", "fire", "wire", "noise", "stage", "blood"},
            "title": "Gritty Rehearsal Amp Wall",
            "vocal_env": "in front of a towering wall of vintage tube guitar cabinets and coiled cables lit by harsh overhead industrial work lamps and dusty haze",
            "action_env": "handheld 16mm close-up panning across glowing amp pilot lights, worn fretboard steel, and vibrating drum cymbals",
        },
        {
            "keywords": {"rain", "fog", "trees", "road", "cold", "grey", "lost", "run", "hollow"},
            "title": "Misty Evergreen Two-Lane Highway",
            "vocal_env": "standing on damp asphalt bordered by towering misty pine forest with cool overcast directional sky light and warm distant headlight glow",
            "action_env": "moody 35mm tracking shot gliding past rain-soaked Douglas fir trunks and drifting mountain highway fog",
        },
        {
            "keywords": {"night", "coffee", "neon", "diner", "wait", "city", "empty", "late", "ghost"},
            "title": "Late-Night Vinyl Diner Booth",
            "vocal_env": "seated in a red-vinyl corner diner booth bathed in warm tungsten table light and rain-blurred emerald street reflections through plate glass",
            "action_env": "locked 40mm cinema shot through rain-streaked diner glass onto wet midnight crosswalk reflections",
        },
        {
            "keywords": {"sky", "roof", "edge", "wind", "fall", "rise", "alive", "wake"},
            "title": "Wind-Swept Brick Warehouse Roof",
            "vocal_env": "on a weathered brick industrial rooftop against dramatic twilight storm clouds with warm amber skylight glow rising from below",
            "action_env": "wide crane sweep across industrial rooftop water towers against fast-moving twilight clouds",
        },
    ],
    "gospel": [
        {
            "keywords": {"grace", "light", "heaven", "pray", "lord", "faith", "hope", "rise", "glory", "soul"},
            "title": "Sunbeam Stained-Glass Sanctuary",
            "vocal_env": "inside a soaring timber-and-stone sanctuary where tall morning sunbeams pour through amber stained glass from camera left",
            "action_env": "upward 35mm crane glide through golden cathedral sunbeams illuminating floating dust particles",
        },
        {
            "keywords": {"sing", "voice", "piano", "choir", "hands", "peace", "heart", "praise", "heal"},
            "title": "Mahogany Grand Piano Hall",
            "vocal_env": "beside a polished ebony concert grand piano on a warm oak hall stage lit by directional golden overhead spotlights",
            "action_env": "smooth slider pan across gleaming grand piano strings and warm oak acoustic slats",
        },
        {
            "keywords": {"morning", "new", "mountain", "river", "walk", "free", "joy", "sun"},
            "title": "Sunrise Overlook Ridge",
            "vocal_env": "standing on a quiet stone overlook ridge as crisp golden sunrise light crests the horizon behind with soft valley mist below",
            "action_env": "wide cinema aerial glide over sunlit morning valley mist breaking across green hills",
        },
    ],
}

CAMERA_RIGS_VOCAL: List[str] = [
    "Low 35mm anamorphic dolly push-in, subject framed cleanly on left third",
    "Smooth three-quarter Steadicam arc glide, shallow f/2.0 background bokeh",
    "Locked 50mm cinema portrait lens with subtle breathing handheld energy",
    "Low upward hero angle on 40mm prime lens, crisp rim light separation",
    "Slow lateral slider track across foreground shadow into sharp medium framing",
    "Gentle 35mm gimbal pull-back revealing architectural depth behind artist",
]

CAMERA_RIGS_ACTION: List[str] = [
    "Low-slung 24mm tracking shot skimming 12 inches above ground texture",
    "Sweeping 35mm anamorphic crane glide with rich natural highlights",
    "Smooth lateral cinema dolly pass with shallow foreground parallax",
    "Locked telephoto 85mm compression shot with tactile shallow depth of field",
]


def detect_culture_pack_key(genre: str = "", culture_and_era: str = "", creative_brief: str = "") -> str:
    blob = f"{genre} {culture_and_era} {creative_brief}".lower()
    if any(k in blob for k in ("country", "americana", "nashville", "western", "folk", "bluegrass", "honky")):
        return "country"
    if any(k in blob for k in ("latin", "reggaeton", "corrido", "bachata", "salsa", "urbano", "mariachi", "puerto rico", "mexico")):
        return "latin"
    if any(k in blob for k in ("afrobeat", "amapiano", "lagos", "afro", "highlife", "dancehall")):
        return "afrobeats"
    if any(k in blob for k in ("r&b", "rnb", "neo-soul", "neosoul", "ballad", "slow jam", "soul")):
        return "rnb"
    if any(k in blob for k in ("rock", "indie", "grunge", "metal", "punk", "alt", "shoegaze", "emo")):
        return "rock"
    if any(k in blob for k in ("gospel", "worship", "christian", "choir", "spiritual")):
        return "gospel"
    if any(k in blob for k in ("pop", "disco", "synthpop", "k-pop", "kpop", "hyperpop", "dance", "edm", "house")):
        return "pop"
    return "hiphop"


def _infer_song_section(idx: int, total_shots: int, vocal_ratio: float) -> str:
    frac = idx / float(max(1, total_shots))
    if frac < 0.08:
        return "Intro"
    if frac > 0.90:
        return "Outro"
    if 0.22 <= frac <= 0.36 or 0.54 <= frac <= 0.68 or 0.78 <= frac <= 0.88:
        return "Hook" if vocal_ratio >= 0.20 else "Drop"
    return "Verse" if vocal_ratio >= 0.20 else "Break"


def _match_offline_world(
    lyric_text: str,
    idx: int,
    used_recent: List[int],
    worlds: Optional[Sequence[Dict[str, object]]] = None,
) -> Tuple[int, Dict[str, object]]:
    pool = list(worlds) if worlds else LYRIC_CINEMA_WORLDS
    tokens = set(re.findall(r"[a-z0-9']+", (lyric_text or "").lower()))
    best_i = -1
    best_hits = 0
    recent_window = min(3, max(1, len(pool) - 1))
    for wi, world in enumerate(pool):
        if wi in used_recent[-recent_window:]:
            continue
        hits = len(tokens & set(world["keywords"]))  # type: ignore[arg-type]
        if hits > best_hits:
            best_hits = hits
            best_i = wi
    if best_i < 0:
        avoid = min(4, max(1, len(pool) - 1))
        candidates = [i for i in range(len(pool)) if i not in used_recent[-avoid:]]
        best_i = candidates[idx % len(candidates)] if candidates else (idx % len(pool))
    return best_i, pool[best_i]


def _try_llm_storyboard(
    windows: Sequence[Dict[str, object]],
    artist: ArtistProfile,
    song_title: str,
    creative_brief: str,
    genre: str = "",
    culture_and_era: str = "",
    film_look: str = "kodak_35mm",
) -> Optional[List[Dict[str, str]]]:
    """Call OpenAI-compatible local/cloud LLM (`BARLOCK_LLM_BASE_URL`) or Gemini (`GEMINI_API_KEY`) if configured."""
    base_url = os.environ.get("BARLOCK_LLM_BASE_URL", "").strip()
    use_gemini = os.environ.get("BARLOCK_USE_GEMINI_STORYBOARD", "0") == "1"
    if not base_url and not use_gemini:
        return None
    llm_model = os.environ.get("BARLOCK_LLM_MODEL", "qwen2.5:14b").strip()
    llm_key = os.environ.get("BARLOCK_LLM_API_KEY", "ollama").strip()

    compact_bars = [
        {
            "idx": i,
            "kind": str(w.get("kind", "vocal_performance")),
            "sec": f"{float(w.get('start_sec', w.get('s0', 0.0))):.1f}-{float(w.get('end_sec', w.get('s1', 0.0))):.1f}",
            "lyrics": str(w.get("lyric_text", "")),
        }
        for i, w in enumerate(windows)
    ]
    sys_prompt = (
        "You are an award-winning music video director across every global genre and culture. "
        "Return ONLY a JSON object {\"scenes\": [...]} with exactly one entry per input bar. "
        "Each entry must have keys: \"section\" (Intro/Verse/Hook/Bridge/Outro), \"title\" (3-5 plain words), "
        "\"camera_motion\" (specific cinema lens and physical rig movement), and \"env\" (vivid 22-36 word physical "
        "location, authentic cultural textures, and a named directional key light and rim light source matching the "
        "artist's genre, culture, era, and lyrics; for cinema_action cuts describe tactile B-roll with no singer). "
        "Never use em dashes and never include markdown fences."
    )
    user_prompt = json.dumps(
        {
            "artist": artist.stage_name,
            "song_title": song_title,
            "genre": genre or artist.genre or "Contemporary Music",
            "culture_and_era": culture_and_era or artist.culture_and_era or "Modern authentic cinema",
            "film_look": film_look,
            "wardrobe_notes": artist.wardrobe_notes,
            "creative_brief": creative_brief or "Authentic directional cinema matching the song's lyrics, genre, and culture",
            "bars": compact_bars,
        }
    )

    if base_url:
        try:
            body = json.dumps(
                {
                    "model": llm_model,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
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
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                content = raw["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                scenes = parsed.get("scenes", [])
                if isinstance(scenes, list) and len(scenes) == len(windows):
                    return scenes
        except Exception:
            pass

    if os.environ.get("BARLOCK_USE_GEMINI_STORYBOARD", "0") == "1":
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
                    contents=f"{sys_prompt}\n\n{user_prompt}",
                    config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.65),
                )
                parsed = json.loads(resp.text or "{}")
                scenes = parsed.get("scenes", [])
                if isinstance(scenes, list) and len(scenes) == len(windows):
                    return scenes
            except Exception:
                continue

    return None


def generate_lyric_storyboard(
    windows: Sequence[Dict[str, object]],
    artist: ArtistProfile,
    song_title: str = "",
    creative_brief: str = "",
    genre: str = "",
    culture_and_era: str = "",
    film_look: str = "kodak_35mm",
) -> List[Dict[str, str]]:
    """Produce one unique lyric- and culture-grounded `{section, title, camera_motion, env}` scene dict per bar."""
    eff_genre = genre or artist.genre
    eff_culture = culture_and_era or artist.culture_and_era
    llm_scenes = _try_llm_storyboard(
        windows,
        artist,
        song_title,
        creative_brief,
        genre=eff_genre,
        culture_and_era=eff_culture,
        film_look=film_look,
    )
    if llm_scenes is not None:
        return llm_scenes

    pack_key = detect_culture_pack_key(eff_genre, eff_culture, creative_brief)
    active_worlds = LYRIC_CINEMA_WORLDS if pack_key == "hiphop" else CULTURE_GENRE_WORLD_PACKS.get(pack_key, LYRIC_CINEMA_WORLDS)

    daylight_packs = {"country", "afrobeats", "latin", "pop", "gospel"}
    if pack_key in daylight_packs:
        lighting_accents = [
            "with warm golden-hour side light and crisp natural shadow falloff",
            "with directional late-afternoon sunbeams and tactile lens bokeh",
            "with warm tungsten practical lamps balanced against twilight sky glow",
            "with crisp natural window key light and subtle 35mm film halation",
        ]
    else:
        lighting_accents = [
            "with warm tungsten key light from camera left and cool rain bokeh",
            "with deep amber rim light and wet surface reflections",
            "with golden streetlamp backlight and crisp shadow contrast",
            "with moody low-key practical lamps and drifting atmospheric haze",
            "with clean overhead cinema softbox key and rich background depth",
        ]

    brief_clause = f" ({creative_brief.strip()[:90]})" if creative_brief and len(creative_brief.strip()) > 4 else ""
    results: List[Dict[str, str]] = []
    used_recent: List[int] = []
    total = len(windows)
    for idx, win in enumerate(windows):
        lyric = str(win.get("lyric_text", "") or "")
        is_vocal = str(win.get("kind", "vocal_performance")) == "vocal_performance"
        voc_ratio = float(win.get("active_vocal_ratio", 0.5) or 0.0)
        sec_label = _infer_song_section(idx, total, voc_ratio)

        wi, world = _match_offline_world(lyric, idx, used_recent, worlds=active_worlds)
        used_recent.append(wi)

        accent = lighting_accents[idx % len(lighting_accents)]
        base_env = str(world["vocal_env"] if is_vocal else world["action_env"])
        cam = (
            CAMERA_RIGS_VOCAL[idx % len(CAMERA_RIGS_VOCAL)]
            if is_vocal
            else CAMERA_RIGS_ACTION[idx % len(CAMERA_RIGS_ACTION)]
        )
        results.append(
            {
                "section": sec_label,
                "title": f"{world['title']}",
                "camera_motion": cam,
                "env": f"{base_env}, {accent}{brief_clause}",
            }
        )
    return results


def load_external_scene_manifest(manifest_path: str) -> List[Dict[str, object]]:
    """Load an authored production manifest into BarLock scene concepts."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    raw_shots = data.get("shots", data if isinstance(data, list) else [])
    out: List[Dict[str, object]] = []
    for s in raw_shots:
        out.append(
            {
                "shot_id": s.get("id") or s.get("shot_id") or "",
                "section": s.get("section", "Verse"),
                "title": s.get("title") or s.get("scene_title") or "",
                "camera_motion": s.get("camera") or s.get("camera_motion") or "",
                "env": s.get("scene") or s.get("environment_prompt") or s.get("prompt") or "",
                "look_id": s.get("look") or s.get("look_id") or "",
                "kind": s.get("type") or s.get("kind") or "",
                "start_sec": s.get("start"),
                "end_sec": s.get("end"),
            }
        )
    return out
