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
        "action_env": "low rear three-quarter chase tracking shot following behind a matte-black widebody coupe with glowing red taillights roaring forward away from the camera across a wet coastal causeway toward the midnight skyline",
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
        "vocal_env": "framed in front of thick white burnout tire smoke actively billowing, curling, and rising across a closed midnight warehouse intersection lit by warm halogen headlamp beams",
        "action_env": "dynamic low-angle cinema tracking shot of a dark muscle coupe carving a clean drift arc through billowing amber tire smoke",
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
    "Dynamic handheld 35mm performance push-in with natural concert breathing",
    "Low upward hero angle on 28mm cinema lens, crisp rim light separation",
    "Slow lateral slider track across foreground shadow into waist-up framing",
    "Fluid 35mm gimbal orbit revealing live depth and movement behind artist",
]

CAMERA_RIGS_ARTIST_ACTION: List[str] = [
    "Low 28mm backward Steadicam tracking shot leading the artist walking forward",
    "Sweeping 35mm cinema dolly arc following the artist moving through the room",
    "Handheld 35mm medium-wide lifestyle follow shot with shallow background bokeh",
    "Low-angle 24mm hero tracking glide beside the artist in motion",
]

CAMERA_RIGS_ACTION: List[str] = [
    "Low-slung 24mm tracking shot skimming 12 inches above ground texture",
    "Sweeping 35mm anamorphic crane glide with rich natural highlights",
    "Smooth lateral cinema dolly pass with shallow foreground parallax",
    "Dynamic 35mm handheld club and street tracking shot with shallow depth of field",
]

CAST_MODE_LABELS: Dict[str, str] = {
    "auto": "Smart Director Mix (Crowd & Cast on Hooks + Focused Verses)",
    "vip_cast_and_party": "VIP Party, Glamour Cast & Crew Energy",
    "crowd_and_stage": "Live Concert Stage, Crowd & Band Energy",
    "lead_costar_story": "Lead Co-Star Storyline & Cinema Chemistry",
    "solo_intimate": "Solo Intimate Performance (No Extra Cast)",
}

# Varied glamour cast clauses obeying strict complexion/hairstyle variety & natural skin texture
_GLAMOUR_CAST_VARIATIONS: List[str] = [
    "surrounded in the soft-focus background by stylish party guests and two glamorous Black women (one deep-espresso complexion with waist-length knotless box braids in a fitted gold halter dress, one warm caramel complexion with voluminous natural curls in a sleek black evening dress, slim-waisted toned hourglass silhouettes, natural dry skin texture) laughing and dancing on the beat",
    "with hyped VIP crew and glamorous women dancing in golden sparkler light behind (a rich bronze-skinned Black woman with long silk-press waves in a crimson satin two-piece and a radiant dark-skinned Black woman with a sculpted high updo in an emerald cocktail dress, slim-waisted toned hourglass poise, natural matte skin)",
    "framed ahead of an energetic lounge crowd where diverse stylish women move to the rhythm (a deep mahogany-skinned Black woman with shoulder-length twists, a golden-brown Black woman with cascading curls, and a sun-kissed Latina woman with wavy dark hair in chic tailored clubwear, slim-waisted athletic hourglass proportions, natural skin)",
    "with a lively rooftop party behind featuring stylish crew members and glamorous Black women with distinct facial features and varied braided, curly, and sleek hairstyles in designer eveningwear celebrating under warm amber festoon bulbs",
]


def build_cast_scene_clause(
    cast_mode: str,
    pack_key: str,
    shot_kind: str,
    idx: int,
    section: str = "Verse",
    drum_energy: float = 0.5,
) -> str:
    """Return a rich, culture-matched background cast/crowd/co-star description respecting section & drum energy."""
    mode = (cast_mode or "auto").strip().lower()
    if mode == "solo_intimate":
        return ""

    # HARD MUSICAL LOGIC LAW: Never put fast club dancing or jumping stage crowds over a quiet pre-drop intro or outro!
    if section in ("Intro", "Outro") or drum_energy < 0.12:
        if shot_kind == "cinema_action" and idx == 0:
            return ""
        return (
            "with stylish evening guests standing in calm unhurried anticipation under warm dusk and neon reflections, "
            "subtle slow breathing and quiet lounge poise"
        )

    if mode == "auto":
        # In `auto`, hooks, artist_action, and every 2nd cutaway get living cast/crowd energy while alternating focused verse bars
        if shot_kind == "vocal_performance" and section not in ("Hook", "Drop") and (idx % 3 != 1):
            return ""
        if pack_key in ("hiphop", "latin", "afrobeats"):
            mode = "vip_cast_and_party" if (idx % 2 == 0 or section == "Hook") else "crowd_and_stage"
        elif pack_key in ("rnb",):
            mode = "lead_costar_story" if idx % 2 == 0 else "solo_intimate"
        else:
            mode = "crowd_and_stage"

    if mode == "solo_intimate":
        return ""

    if mode == "vip_cast_and_party":
        return _GLAMOUR_CAST_VARIATIONS[idx % len(_GLAMOUR_CAST_VARIATIONS)]

    if mode == "lead_costar_story":
        if pack_key in ("hiphop", "rnb", "latin", "afrobeats"):
            return (
                "sharing subtle cinema chemistry with a charismatic glamorous Black female co-star "
                "(warm bronze skin, long natural curls, tailored silk evening look, natural dry skin texture) in soft shallow focus"
            )
        return "with an expressive co-star framed in warm shallow-focus foreground parallax"

    # `crowd_and_stage` tailored per genre pack
    crowd_by_pack = {
        "country": "backed by live rhythm guitar and pedal-steel bandmates plus a warm cheering concert crowd in soft bokeh",
        "rock": "backed by an energetic live drummer and bassist throwing stage shadows in front of a packed venue crowd",
        "gospel": "backed by a joyful swaying choir ensemble in coordinated warm earth tones under golden sunbeams",
        "afrobeats": "surrounded by stylish rooftop dancers moving in fluid sync under warm festoon lanterns",
        "latin": "surrounded by lively twilight plaza dancers and warm lantern-lit crowd energy in shallow bokeh",
        "pop": "backed by synchronized stage dancers hitting sharp formation lines in dramatic rim light",
        "rnb": "backed by a live Rhodes keyboardist and upright bass player in warm smoky spotlight bokeh",
        "hiphop": "in front of a hyped club stage crowd with raised hands and warm amber stage beams cutting through haze",
    }
    return crowd_by_pack.get(pack_key, crowd_by_pack["hiphop"])


ARTIST_ACTION_SCENES_BY_PACK: Dict[str, List[str]] = {
    "hiphop": [
        "walking confidently toward a low backward-tracking 28mm camera down wet midnight boulevard pavement beside a matte-black widebody coupe",
        "stepping out of the open driver door of a matte-black widebody muscle coupe under warm amber streetlamps while checking a gold wristwatch",
        "seated in a velvet VIP booth counting banded hundred-dollar stacks on dark marble as golden bottle sparklers flare behind",
        "walking through velvet club ropes with his crew nodding on the beat as warm crimson and gold stage beams sweep overhead",
        "standing at the bow rail of an offshore midnight boat slicing across harbor chop with downtown skyscraper reflections behind",
        "leaning over a glowing analog studio mixing console listening to playback with one hand on the faders and head nodding hard",
    ],
    "rnb": [
        "walking slowly past rain-streaked floor-to-ceiling loft windows as warm amber city lights glide across silk fabric",
        "placing a vinyl record onto a walnut turntable under warm tungsten lamp light before looking up toward the lens",
        "leaning on a candlelit rooftop terrace railing overlooking glowing city twilight in a gentle evening breeze",
    ],
    "country": [
        "walking down a sunlit golden-hour gravel backroad beside a classic chrome pickup truck with dust motes glowing behind",
        "stepping onto a weathered cedar barn porch slinging an acoustic guitar strap over one shoulder in warm afternoon sunbeams",
        "leaning against a split-rail ranch fence looking out across wind-rippled golden pasture hills at sunset",
    ],
    "latin": [
        "walking down glistening blue Old San Juan cobblestones under warm overhead string lanterns as twilight breeze moves linen fabric",
        "stepping onto an oceanfront stone terrace overlooking turquoise Caribbean surf in warm coral sunset light",
        "moving through an open-air terracotta courtyard lit by wrought-iron torches and bougainvillea shadows",
    ],
    "afrobeats": [
        "walking onto a sunlit Lagos rooftop social lounge draped in woven textiles and palms with warm golden-hour rim light",
        "grooving beside custom wooden hi-fi speaker stacks in an open-air night garden lit by warm amber lamps",
        "strolling along a palm-lined Atlantic coastal boardwalk as golden afternoon ocean spray catches the lens",
    ],
    "pop": [
        "striding confidently forward down a dramatic diagonal shaft of studio spotlight across a sleek dark mirror floor",
        "leaning on the door of a sunlit coastal cliffside convertible as warm ocean wind moves high-fashion styling",
    ],
    "rock": [
        "walking through a hazy rehearsal room past glowing vintage tube guitar amplifier stacks and coiled stage cables",
        "striding down damp misty two-lane highway asphalt framed by towering evergreens and warm headlight beams",
    ],
    "gospel": [
        "walking into tall golden morning sunbeams pouring through amber stained-glass sanctuary windows",
        "standing beside a gleaming ebony concert grand piano on a warm oak stage looking upward into golden light",
    ],
}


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


def _infer_song_section(idx: int, total_shots: int, vocal_ratio: float, drum_energy: float = 0.5) -> str:
    frac = idx / float(max(1, total_shots))
    if frac < 0.08 or (frac < 0.25 and drum_energy < 0.12):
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
    cast_mode: str = "auto",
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
    cast_rule = (
        "Include lively background cast, party energy, live bandmates, or concert crowds matching cast_mode "
        "(when describing glamorous women in urban/club/party scenes, depict 85% Black women with varied deep, caramel, "
        "and bronze skin tones, distinct faces, and varied braided, curly, and wavy hairstyles with zero clone bobs, "
        "plus 15% diverse women, slim-waisted toned hourglass silhouettes, natural dry skin, and never write 'signs glow' or 'Kodachrome'). "
        if cast_mode != "solo_intimate"
        else "Keep every frame focused on the solo artist with no background crowd. "
    )
    sys_prompt = (
        "You are an award-winning music video director across every global genre and culture. "
        "Return ONLY a JSON object {\"scenes\": [...]} with exactly one entry per input bar. "
        "Each entry must have keys: \"section\" (Intro/Verse/Hook/Outro), \"title\" (3-5 plain words), "
        "\"camera_motion\" (specific cinema lens and physical rig movement), and \"env\" (vivid 24-42 word physical "
        "location, active artist body staging, authentic cultural textures, and a named directional key light and rim light source; "
        "for vocal_performance describe the artist actively performing in the scene; for artist_action describe the artist physically "
        "walking, stepping out of a car, in VIP, or interacting with the world without singing directly at the lens; for cinema_action "
        "describe high-motion party crowd, cast dancing, vehicles, or sweeping aerial cinema). "
        + cast_rule
        + "Never use em dashes and never include markdown fences."
    )
    user_prompt = json.dumps(
        {
            "artist": artist.stage_name,
            "song_title": song_title,
            "genre": genre or artist.genre or "Contemporary Music",
            "culture_and_era": culture_and_era or artist.culture_and_era or "Modern authentic cinema",
            "film_look": film_look,
            "cast_mode": cast_mode,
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
    cast_mode: str = "auto",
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
        cast_mode=cast_mode,
    )
    if llm_scenes is not None:
        return llm_scenes

    pack_key = detect_culture_pack_key(eff_genre, eff_culture, creative_brief)
    active_worlds = LYRIC_CINEMA_WORLDS if pack_key == "hiphop" else CULTURE_GENRE_WORLD_PACKS.get(pack_key, LYRIC_CINEMA_WORLDS)
    artist_actions = ARTIST_ACTION_SCENES_BY_PACK.get(pack_key, ARTIST_ACTION_SCENES_BY_PACK["hiphop"])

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
    action_counter = 0
    for idx, win in enumerate(windows):
        lyric = str(win.get("lyric_text", "") or "")
        w_kind = str(win.get("kind", "vocal_performance"))
        is_vocal = w_kind == "vocal_performance"
        is_artist_act = w_kind == "artist_action"
        voc_ratio = float(win.get("active_vocal_ratio", 0.5) or 0.0)
        drum_e = float(win.get("drum_energy", 0.5) if win.get("drum_energy") is not None else 0.5)
        sec_label = _infer_song_section(idx, total, voc_ratio, drum_energy=drum_e)

        wi, world = _match_offline_world(lyric, idx, used_recent, worlds=active_worlds)
        used_recent.append(wi)

        accent = lighting_accents[idx % len(lighting_accents)]
        cast_clause = build_cast_scene_clause(cast_mode, pack_key, w_kind, idx, section=sec_label, drum_energy=drum_e)
        cast_suffix = f", {cast_clause}" if cast_clause else ""

        if is_artist_act:
            base_env = artist_actions[action_counter % len(artist_actions)]
            action_counter += 1
            cam = CAMERA_RIGS_ARTIST_ACTION[idx % len(CAMERA_RIGS_ARTIST_ACTION)]
            title_lbl = f"{world['title']} Motion"
        elif is_vocal:
            base_env = str(world["vocal_env"])
            cam = CAMERA_RIGS_VOCAL[idx % len(CAMERA_RIGS_VOCAL)]
            title_lbl = f"{world['title']}"
        else:
            base_env = str(world["action_env"])
            if sec_label in ("Intro", "Outro") or drum_e < 0.12:
                base_env = f"unhurried atmospheric slow-motion intro view, {base_env}"
            cam = CAMERA_RIGS_ACTION[idx % len(CAMERA_RIGS_ACTION)]
            title_lbl = f"{world['title']}"

        results.append(
            {
                "section": sec_label,
                "title": title_lbl,
                "camera_motion": cam,
                "env": f"{base_env}{cast_suffix}, {accent}{brief_clause}",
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
