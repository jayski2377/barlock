"""Public Social Media & Streaming Link Importer (`barlock/identity/social_ingest.py`).

Lets artists paste public links from Spotify, YouTube, TikTok, SoundCloud, Suno, Udio, Instagram,
or personal press pages to pre-fill stage name, song title, style cues, public reference imagery,
and public audio streams (such as Suno `og:audio` or direct `.mp3`/`.wav` links) using public oEmbed
and OpenGraph metadata with strict timeouts and clean fallbacks when a platform requires login.
"""
from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

OEMBED_ENDPOINTS: List[tuple[str, str]] = [
    ("open.spotify.com", "https://open.spotify.com/oembed?url={url}"),
    ("youtube.com", "https://www.youtube.com/oembed?format=json&url={url}"),
    ("youtu.be", "https://www.youtube.com/oembed?format=json&url={url}"),
    ("tiktok.com", "https://www.tiktok.com/oembed?url={url}"),
    ("soundcloud.com", "https://soundcloud.com/oembed?format=json&url={url}"),
]

USER_AGENT = "Mozilla/5.0 (compatible; BarLockStudio/0.3; +https://github.com/jayski2377/barlock)"


def _normalize_input_link(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if s.startswith("@") and "/" not in s:
        handle = s.lstrip("@").strip()
        return f"https://www.instagram.com/{handle}/"
    if not s.startswith(("http://", "https://")) and "." in s:
        return f"https://{s}"
    return s


def _detect_platform(url: str) -> str:
    low = url.lower()
    for key, label in (
        ("instagram.com", "instagram"),
        ("tiktok.com", "tiktok"),
        ("open.spotify.com", "spotify"),
        ("youtube.com", "youtube"),
        ("youtu.be", "youtube"),
        ("soundcloud.com", "soundcloud"),
        ("suno.com", "suno"),
        ("suno.ai", "suno"),
        ("udio.com", "udio"),
    ):
        if key in low:
            return label
    return "web"


def _extract_handle_from_url(url: str) -> str:
    try:
        parsed = urllib.parse.urlparse(url)
        parts = [p for p in parsed.path.split("/") if p]
        if not parts:
            return ""
        first = parts[0]
        if first.startswith("@"):
            return first
        if _detect_platform(url) in ("instagram", "soundcloud") and first not in ("p", "reel", "reels", "stories", "explore"):
            return f"@{first}"
    except Exception:
        pass
    return ""


def _fetch_json(url: str, timeout: float = 6.0) -> Optional[dict]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _fetch_html_meta(url: str, timeout: float = 6.0) -> Dict[str, str]:
    meta: Dict[str, str] = {}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "audio/" in ctype:
                meta["og:audio"] = url
                return meta
            if "image/" in ctype:
                meta["og:image"] = url
                return meta
            raw_html = resp.read(320_000).decode("utf-8", errors="replace")
    except Exception:
        return meta

    for m in re.finditer(r"<meta\s+[^>]*>", raw_html, flags=re.IGNORECASE):
        tag = m.group(0)
        k_m = re.search(r'(?:property|name)\s*=\s*["\']([^"\']+)["\']', tag, flags=re.IGNORECASE)
        v_m = re.search(r'content\s*=\s*["\']([^"\']+)["\']', tag, flags=re.IGNORECASE)
        if k_m and v_m:
            k = k_m.group(1).strip().lower()
            v = html.unescape(v_m.group(1).strip())
            if k and v and k not in meta:
                meta[k] = v

    if "og:title" not in meta:
        t_m = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.IGNORECASE | re.DOTALL)
        if t_m:
            meta["title"] = html.unescape(re.sub(r"\s+", " ", t_m.group(1)).strip())
    return meta


def _download_binary(url: str, dst: Path, max_bytes: int = 25_000_000, timeout: float = 10.0) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read(max_bytes + 1)
            if not data or len(data) > max_bytes:
                return False
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            return True
    except Exception:
        return False


def parse_links_list(raw_links: str | List[str]) -> List[str]:
    if isinstance(raw_links, list):
        tokens = [x for item in raw_links for x in re.split(r"[\s,;\n]+", str(item or ""))]
    else:
        tokens = re.split(r"[\s,;\n]+", str(raw_links or ""))
    out: List[str] = []
    seen = set()
    for tok in tokens:
        norm = _normalize_input_link(tok)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out[:8]


def ingest_social_and_music_links(
    raw_links: str | List[str],
    download_dir: Optional[str] = None,
    allow_network: bool = True,
) -> Dict[str, object]:
    """Inspect pasted social/music URLs via public oEmbed + OpenGraph metadata and optionally save public media."""
    urls = parse_links_list(raw_links)
    platforms: List[str] = []
    stage_name = ""
    song_title = ""
    style_hints: List[str] = []
    thumbnail_urls: List[str] = []
    saved_photos: List[str] = []
    saved_audio_path = ""
    discovered_audio_url = ""
    notes: List[str] = []

    for url in urls:
        plat = _detect_platform(url)
        if plat not in platforms:
            platforms.append(plat)
        handle = _extract_handle_from_url(url)
        if handle and not stage_name:
            stage_name = handle

        if not allow_network:
            continue

        # Direct audio or image URL check
        low_path = urllib.parse.urlparse(url).path.lower()
        if low_path.endswith((".mp3", ".wav", ".m4a", ".flac")) and not discovered_audio_url:
            discovered_audio_url = url
        elif low_path.endswith((".jpg", ".jpeg", ".png", ".webp")):
            if url not in thumbnail_urls:
                thumbnail_urls.append(url)
            continue

        # 1. Public oEmbed lookup where supported
        for host_key, tmpl in OEMBED_ENDPOINTS:
            if host_key in url.lower():
                oe = _fetch_json(tmpl.format(url=urllib.parse.quote(url, safe="")))
                if oe:
                    author = str(oe.get("author_name") or "").strip()
                    title = str(oe.get("title") or "").strip()
                    thumb = str(oe.get("thumbnail_url") or "").strip()
                    if author and not stage_name:
                        stage_name = author
                    if title and not song_title:
                        # Clean "Artist - Song" patterns
                        if " - " in title and not author:
                            a_part, s_part = title.split(" - ", 1)
                            stage_name = stage_name or a_part.strip()
                            song_title = s_part.strip()
                        else:
                            song_title = title
                    if thumb and thumb not in thumbnail_urls:
                        thumbnail_urls.append(thumb)
                break

        # 2. Public OpenGraph meta lookup (Suno, Udio, Instagram public tags, press pages)
        meta = _fetch_html_meta(url)
        og_title = meta.get("og:title") or meta.get("twitter:title") or meta.get("title") or ""
        og_desc = meta.get("og:description") or meta.get("description") or ""
        og_img = meta.get("og:image") or meta.get("twitter:image") or ""
        og_aud = meta.get("og:audio") or meta.get("og:audio:secure_url") or ""

        if og_img and og_img.startswith("http") and og_img not in thumbnail_urls:
            thumbnail_urls.append(og_img)
        if og_aud and og_aud.startswith("http") and not discovered_audio_url:
            discovered_audio_url = og_aud

        if og_title:
            clean_t = re.sub(r"\s*\|\s*(Spotify|Suno|Udio|SoundCloud|Instagram|TikTok|YouTube).*$", "", og_title, flags=re.I).strip()
            if plat in ("suno", "udio", "spotify", "soundcloud", "youtube") and not song_title and clean_t:
                if " by " in clean_t:
                    s_p, a_p = clean_t.split(" by ", 1)
                    song_title = song_title or s_p.strip(" \"'")
                    stage_name = stage_name or a_p.strip()
                else:
                    song_title = clean_t
            elif plat in ("instagram", "tiktok") and not stage_name:
                m_h = re.search(r"\(@([A-Za-z0-9._]+)\)", clean_t)
                if m_h:
                    stage_name = f"@{m_h.group(1)}"
                elif clean_t and "login" not in clean_t.lower():
                    stage_name = clean_t.split("(")[0].strip()[:40]

        if og_desc and "login" not in og_desc.lower() and len(og_desc) > 12:
            snippet = re.sub(r"\s+", " ", og_desc).strip()[:160]
            if snippet not in style_hints:
                style_hints.append(snippet)

    if download_dir and allow_network:
        base = Path(download_dir)
        photos_dir = base / "social_photos"
        for idx, img_u in enumerate(thumbnail_urls[:6], 1):
            dst = photos_dir / f"social_{idx:02d}.jpg"
            if _download_binary(img_u, dst, max_bytes=12_000_000):
                saved_photos.append(str(dst))
        if discovered_audio_url:
            ext = Path(urllib.parse.urlparse(discovered_audio_url).path).suffix.lower()
            if ext not in (".mp3", ".wav", ".m4a", ".flac"):
                ext = ".mp3"
            aud_dst = base / f"social_audio{ext}"
            if _download_binary(discovered_audio_url, aud_dst, max_bytes=40_000_000):
                saved_audio_path = str(aud_dst)

    if urls and not thumbnail_urls and allow_network:
        notes.append(
            "Saved your social links to the artist profile. Because private or login-walled feeds hide full photo galleries, "
            "upload 3 to 10 clear artist photos alongside your link for the sharpest Face Lock."
        )
    elif thumbnail_urls:
        notes.append(
            f"Pulled public artist metadata and {len(thumbnail_urls)} reference image(s) from {', '.join(platforms)}. "
            "Adding 2 to 5 extra close-up photos gives even stronger multi-angle face consistency."
        )

    return {
        "urls": urls,
        "platforms": platforms,
        "stage_name": stage_name,
        "song_title": song_title,
        "style_hints": style_hints,
        "thumbnail_urls": thumbnail_urls[:6],
        "saved_photos": saved_photos,
        "discovered_audio_url": discovered_audio_url,
        "saved_audio_path": saved_audio_path,
        "notes": notes,
    }
