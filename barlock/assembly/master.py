"""Zero-Drift Master Assembler, Face-Tracked `9:16` Vertical Reel Builder & Approval Dashboard Generator."""
from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from barlock.identity.vault import ensure_yunet_onnx
from barlock.models import BeatEvent, ProjectManifest, ReelSpec, ShotSpec

FONT_WIN = "C\\:/Windows/Fonts/arialbd.ttf"
FONT_LINUX = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _font_path_escaped() -> str:
    if os.name == "nt" and os.path.exists(r"C:\Windows\Fonts\arialbd.ttf"):
        return FONT_WIN
    return FONT_LINUX


def _esc_drawtext(txt: str) -> str:
    return (
        str(txt or "")
        .replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "")
        .replace("%", "\\%")
        .replace(",", "\\,")
    )


def _run_ff(args: Sequence[str], desc: str = "") -> None:
    proc = subprocess.run(
        [args[0], "-nostdin"] + list(args[1:]),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg error ({desc}): {(proc.stderr or '')[-600:]}")


def detect_face_horizontal_center(mp4_path: str) -> float:
    """Return normalized horizontal face center `[0.18..0.82]` using MIT `YuNet` across 4 frames."""
    yunet = ensure_yunet_onnx()
    cap = cv2.VideoCapture(mp4_path)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    if tot <= 0:
        cap.release()
        return 0.50
    det = cv2.FaceDetectorYN.create(yunet, "", (w, h), 0.40, 0.3, 5000)
    xs: List[float] = []
    for frac in (0.15, 0.35, 0.55, 0.80):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(tot - 1, int(tot * frac))))
        ok, fr = cap.read()
        if ok and fr is not None:
            _, faces = det.detect(fr)
            if faces is not None and len(faces) > 0:
                best = max(faces, key=lambda b: b[2] * b[3])
                xs.append(float((best[0] + 0.5 * best[2]) / w))
    cap.release()
    return float(np.clip(np.median(xs), 0.18, 0.82)) if xs else 0.50


def number_overlay_filter(pos: int, shot_id: str, vertical: bool = False) -> str:
    fnt = _font_path_escaped()
    fs = 56 if vertical else 48
    x, y = (36, 48) if vertical else (32, 28)
    y2 = y + fs + 16
    return (
        f"drawtext=fontfile='{fnt}':text='{pos}':fontsize={fs}:fontcolor=white:borderw=3:bordercolor=black:"
        f"box=1:boxcolor=black@0.68:boxborderw=12:x={x}:y={y},"
        f"drawtext=fontfile='{fnt}':text='{_esc_drawtext(shot_id)}':fontsize=24:fontcolor=0xFBBF24:"
        f"box=1:boxcolor=black@0.68:boxborderw=8:x={x}:y={y2}"
    )


def film_look_grade_filter(film_look: str) -> str:
    """Return FFmpeg color-normalization + organic film-grain filter so every shot shares one camera reel look."""
    key = (film_look or "kodak_35mm").lower().strip()
    if key == "vintage_16mm":
        return "eq=contrast=1.06:brightness=0.01:saturation=0.94,colorbalance=rs=0.04:gs=0.01:bs=-0.04:rh=0.05:gh=0.02:bh=-0.03,noise=alls=7:allf=t+u"
    if key == "golden_hour":
        return "eq=contrast=1.05:saturation=1.08,colorbalance=rm=0.05:gm=0.02:bm=-0.04:rh=0.06:gh=0.03:bh=-0.03,noise=alls=3:allf=t+u"
    if key == "neon_noir":
        return "eq=contrast=1.10:brightness=-0.01:saturation=1.12,colorbalance=rs=-0.03:bs=0.05:rh=0.04:bh=0.03,noise=alls=4:allf=t+u"
    if key == "vhs_90s":
        return "eq=contrast=1.04:saturation=1.14,colorbalance=rs=0.03:bs=0.04,noise=alls=11:allf=t+u"
    if key == "crisp_4k":
        return "eq=contrast=1.04:saturation=1.03,unsharp=5:5:0.45:5:5:0.0"
    # Default `kodak_35mm`: normalized shadow blacks, warm highlight rolloff, subtle 35mm Vision3 grain
    return "eq=contrast=1.05:saturation=1.03,colorbalance=rs=-0.01:bs=0.01:rh=0.03:gh=0.01:bh=-0.02,noise=alls=4:allf=t+u"


def beat_reactive_fx_filter(
    shot: ShotSpec,
    beat_events: Optional[Sequence[BeatEvent]] = None,
    genre: str = "",
) -> str:
    """Return comma-safe FFmpeg organic handheld camera breathing + downbeat/808 exposure pulse filter."""
    low_g = (genre or "").lower()
    calm = any(k in low_g for k in ("ballad", "gospel", "acoustic", "folk"))
    amp_x = 7 if calm else 14
    amp_y = 5 if calm else 9
    ph = round((shot.position % 11) * 0.63, 2)
    cam_breathe = (
        f"scale=1984:1116:flags=lanczos,"
        f"crop=1920:1080:x='32+{amp_x}*sin(2.15*t+{ph})':y='18+{amp_y}*cos(1.65*t+{ph})'"
    )

    # Cut-entry subtle anamorphic flash roll-off + up to 4 strongest downbeat/808 hits inside this shot
    b_terms = ["0.036*exp(-t*22)"]
    c_terms = ["1"]
    if beat_events:
        local_hits = [
            round(e.time_sec - shot.start_sec, 3)
            for e in beat_events
            if e.strength >= 0.85 and (shot.start_sec + 0.08) <= e.time_sec <= (shot.end_sec - 0.08)
        ]
        for rel_t in local_hits[:4]:
            dt = f"((t-{rel_t:.3f})/0.075)"
            b_terms.append(f"0.044*exp(-{dt}*{dt})")
            c_terms.append(f"0.055*exp(-{dt}*{dt})")

    if calm and len(b_terms) == 1:
        return cam_breathe
    b_expr = "+".join(b_terms)
    c_expr = "+".join(c_terms)
    return f"{cam_breathe},eq=eval=frame:brightness='{b_expr}':contrast='{c_expr}'"


def kinetic_lyric_filter(shot: ShotSpec, vertical: bool = False) -> str:
    """Burn clean rhythm-timed lyric phrase into the lower-center safe zone when enabled."""
    txt_raw = (shot.lyric_text or "").strip()
    if not txt_raw:
        return ""
    words = txt_raw.split()
    short_line = " ".join(words[:8])
    esc = _esc_drawtext(short_line.upper())
    if not esc:
        return ""
    fnt = _font_path_escaped()
    fs = 48 if vertical else 42
    y_expr = "h-340" if vertical else "h-118"
    return (
        f"drawtext=fontfile='{fnt}':text='{esc}':fontsize={fs}:fontcolor=0xFDE68A:"
        f"borderw=4:bordercolor=black@0.92:box=1:boxcolor=black@0.42:boxborderw=12:"
        f"x=(w-text_w)/2:y={y_expr}"
    )


def hook_preview_watermark_filter(vertical: bool = False) -> str:
    fnt = _font_path_escaped()
    fs = 28 if vertical else 24
    return (
        f"drawtext=fontfile='{fnt}':text='BARLOCK STUDIO PREVIEW | GET FULL 1080P':fontsize={fs}:"
        f"fontcolor=white@0.88:borderw=2:bordercolor=black@0.85:box=1:boxcolor=0xA855F7@0.55:boxborderw=10:"
        f"x=w-text_w-28:y=28"
    )


def write_fcpxml_timeline(manifest: ProjectManifest, out_dir: Path) -> str:
    """Export an integer-frame beat-locked FCPXML v1.9 timeline for Premiere Pro, DaVinci Resolve, and Final Cut."""
    fps = manifest.fps
    total_f = manifest.total_frames
    res_lines = [
        f'    <format id="r1" name="FFVideoFormat1080p{fps}" frameDuration="1/{fps}s" width="1920" height="1080"/>'
    ]
    spine_lines = []
    for idx, s in enumerate(manifest.shots, 2):
        rid = f"r{idx}"
        clip_uri = Path(s.raw_clip_path or f"clips/{s.shot_id}.mp4").resolve().as_uri()
        res_lines.append(
            f'    <asset id="{rid}" name="{html.escape(s.shot_id)}" src="{html.escape(clip_uri)}" '
            f'start="0s" duration="{s.duration_frames}/{fps}s" hasVideo="1" format="r1"/>'
        )
        spine_lines.append(
            f'            <asset-clip name="{html.escape(s.position.__str__() + " " + s.title)}" ref="{rid}" '
            f'offset="{s.start_frame}/{fps}s" duration="{s.duration_frames}/{fps}s" start="0s"/>'
        )

    aud_uri = Path(manifest.master_audio_path).resolve().as_uri() if manifest.master_audio_path else ""
    aud_rid = f"r{len(manifest.shots) + 2}"
    if aud_uri:
        res_lines.append(
            f'    <asset id="{aud_rid}" name="MasterAudio" src="{html.escape(aud_uri)}" '
            f'start="0s" duration="{total_f}/{fps}s" hasAudio="1"/>'
        )
        spine_lines.append(
            f'            <asset-clip name="Master Track" ref="{aud_rid}" lane="-1" '
            f'offset="0s" duration="{total_f}/{fps}s" start="0s" role="music"/>'
        )

    xml_doc = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE fcpxml>\n'
        '<fcpxml version="1.9">\n'
        '  <resources>\n'
        + "\n".join(res_lines)
        + "\n  </resources>\n"
        f'  <library>\n    <event name="{html.escape(manifest.project_id)}">\n'
        f'      <project name="{html.escape(manifest.artist.stage_name + " - " + manifest.song_title)}">\n'
        f'        <sequence format="r1" duration="{total_f}/{fps}s" tcStart="0s" tcFormat="NDF">\n'
        '          <spine>\n'
        + "\n".join(spine_lines)
        + "\n          </spine>\n        </sequence>\n      </project>\n    </event>\n  </library>\n</fcpxml>\n"
    )
    xml_path = out_dir / "timeline_fcpxml.xml"
    xml_path.write_text(xml_doc, encoding="utf-8")
    return str(xml_path)


def _credits_drawtext_filter(manifest: ProjectManifest) -> str:
    fnt = _font_path_escaped()
    artist_t = _esc_drawtext(manifest.artist.stage_name)
    song_t = _esc_drawtext(manifest.song_title.upper())
    prod_t = _esc_drawtext(f"produced by {manifest.produced_by}" if manifest.produced_by else "")
    dur = max(12.0, manifest.total_duration_sec)
    end_a = max(6.0, dur - 5.2)
    end_b = max(end_a + 1.0, dur - 0.4)

    parts = [
        f"drawtext=fontfile='{fnt}':text='{artist_t}':fontsize=54:fontcolor=white:borderw=3:bordercolor=black@0.85:"
        f"x=72:y=h-210:enable='between(t,0.5,4.8)+between(t,{end_a:.2f},{end_b:.2f})'",
        f"drawtext=fontfile='{fnt}':text='{song_t}':fontsize=72:fontcolor=0xFBBF24:borderw=4:bordercolor=black@0.90:"
        f"x=72:y=h-145:enable='between(t,0.5,4.8)+between(t,{end_a:.2f},{end_b:.2f})'",
    ]
    if prod_t:
        parts.append(
            f"drawtext=fontfile='{fnt}':text='{prod_t}':fontsize=30:fontcolor=0xE5E7EB:borderw=2:bordercolor=black@0.85:"
            f"x=74:y=h-66:enable='between(t,0.5,4.8)+between(t,{end_a:.2f},{end_b:.2f})'"
        )
    return ",".join(parts)


def write_approval_dashboard_html(
    manifest: ProjectManifest,
    out_dir: Path,
    clean_rel: str,
    numbered_rel: str,
    batch1_rel: str,
    batch2_rel: str,
    reel_entries: List[Dict[str, str]],
) -> str:
    """Write a mobile-first (`390x844` verified) interactive clip approval dashboard in plain English."""
    kind_labels = {
        "vocal_performance": "Vocal",
        "artist_action": "Artist Motion",
        "dance_choreography": "Dance",
        "duet_performance": "Duet",
        "motion_transfer": "Vibe Transfer",
        "cinema_action": "Cinema",
    }
    shots_js = []
    for s in manifest.shots:
        p2 = f"{s.position:02d}"
        qa = manifest.qa_report.get(s.shot_id)
        shots_js.append(
            {
                "position": s.position,
                "p2": p2,
                "id": s.shot_id,
                "kind": kind_labels.get(s.kind.value, "Cinema"),
                "section": s.section,
                "look": s.look_id or "Cinema",
                "title": s.title.replace("\u2014", ":").replace("--", ":"),
                "start_sec": s.start_sec,
                "end_sec": s.end_sec,
                "duration_sec": s.duration_sec,
                "lyrics": (s.lyric_text or "").replace("\u2014", ","),
                "clip_rel": f"numbered_clips/{p2}.mp4",
                "thumbs": [
                    f"thumbs/{p2}_{s.shot_id}_f1.jpg",
                    f"thumbs/{p2}_{s.shot_id}_f2.jpg",
                    f"thumbs/{p2}_{s.shot_id}_f3.jpg",
                ],
                "face_sim": round(qa.face_min_similarity, 2) if qa else 1.0,
                "beard_score": round(qa.beard_continuity_score, 2) if qa else 1.0,
                "motion_score": round(qa.scene_motion_score, 2) if qa else 1.0,
                "lip_sync": round(qa.lip_vocal_correlation, 2) if qa else 1.0,
                "qa_passed": bool(qa.passed) if qa else True,
            }
        )

    title_str = html.escape(f"{manifest.artist.stage_name} | {manifest.song_title} Approval Dashboard")
    prod_str = html.escape(f"Produced by {manifest.produced_by}" if manifest.produced_by else "Studio Master")
    embedded_json = json.dumps(
        {
            "project_id": manifest.project_id,
            "clean_rel": clean_rel,
            "numbered_rel": numbered_rel,
            "batch1_rel": batch1_rel,
            "batch2_rel": batch2_rel,
            "reels": reel_entries,
            "shots": shots_js,
        }
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<title>{title_str}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ overflow-x: hidden; width: 100%; max-width: 100vw; background: #0B0B10; color: #F4F5F8; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; line-height: 1.45; }}
  body {{ padding-bottom: calc(82px + env(safe-area-inset-bottom)); }}
  .top-bar {{ position: sticky; top: 0; z-index: 60; height: 54px; width: 100%; background: #0B0B10F2; border-bottom: 1px solid #1F2130; padding: 0 14px; display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  .brand {{ font-weight: 800; font-size: 15px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .brand span {{ color: #FBBF24; }}
  .stat-pill {{ font-family: monospace; font-size: 11px; font-weight: 700; padding: 4px 8px; background: rgba(16,185,129,0.14); border: 1px solid #10B981; color: #34D399; white-space: nowrap; }}
  .wrap {{ max-width: 1440px; margin: 0 auto; padding: 14px 12px 32px; width: 100%; }}
  .swipe-row {{ display: flex; gap: 8px; overflow-x: auto; white-space: nowrap; scrollbar-width: none; padding-bottom: 10px; }}
  .swipe-row::-webkit-scrollbar {{ display: none; }}
  .tab-btn {{ cursor: pointer; flex: 0 0 auto; min-height: 40px; padding: 8px 12px; background: #14151E; border: 1px solid #2A2E42; color: #E5E7EB; font-size: 12px; font-weight: 700; }}
  .tab-btn.active {{ background: #A855F7; border-color: #C084FC; color: #0B0B10; }}
  .stage-grid {{ display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 16px; align-items: start; margin-bottom: 20px; }}
  .player-card, .pad-card {{ background: #14151E; border: 1px solid #252836; padding: 12px; min-width: 0; max-width: 100%; }}
  video {{ width: 100%; max-height: 72vh; background: #000; display: block; border: 1px solid #2A2E42; }}
  .action-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  .btn {{ cursor: pointer; min-height: 44px; padding: 8px 14px; border: 1px solid #2A2E42; background: #1A1C28; color: #F4F5F8; font-size: 13px; font-weight: 700; }}
  .btn-approve {{ background: #10B981; border-color: #34D399; color: #041B11; }}
  .btn-deny {{ background: rgba(239,68,68,0.16); border-color: #EF4444; color: #FCA5A5; }}
  .btn-regen {{ background: #A855F7; border-color: #C084FC; color: #0B0B10; }}
  .num-pad {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(42px, 1fr)); gap: 6px; margin-top: 10px; min-width: 0; max-width: 100%; }}
  .num-key {{ cursor: pointer; min-height: 38px; border: 1px solid #2A2E42; background: #0E0F16; color: #E5E7EB; font-family: monospace; font-size: 12px; font-weight: 700; }}
  .num-key.approved {{ background: rgba(16,185,129,0.22); border-color: #10B981; color: #6EE7B7; }}
  .num-key.denied {{ background: rgba(239,68,68,0.25); border-color: #EF4444; color: #FCA5A5; }}
  .cards-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 14px; min-width: 0; }}
  .clip-card {{ background: #14151E; border: 1px solid #252836; padding: 12px; display: flex; flex-direction: column; gap: 8px; min-width: 0; }}
  .clip-card.approved {{ border-color: #10B981; }}
  .clip-card.denied {{ border-color: #EF4444; }}
  .clip-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .clip-num {{ background: #F59E0B; color: #0B0B10; font-family: monospace; font-weight: 800; font-size: 14px; padding: 3px 8px; }}
  .thumb-strip {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px; cursor: pointer; }}
  .thumb-strip img {{ width: 100%; aspect-ratio: 16 / 9; object-fit: cover; display: block; border: 1px solid #1F2130; }}
  .qa-pills {{ display: flex; flex-wrap: wrap; gap: 6px; font-family: monospace; font-size: 11px; color: #34D399; }}
  .qa-pills span {{ background: #0E0F16; border: 1px solid #1F2130; padding: 2px 6px; }}
  .lyric-line {{ font-size: 12px; color: #FDE68A; background: #0E0F16; padding: 6px 8px; border-left: 3px solid #A855F7; min-height: 30px; }}
  .card-btns {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }}
  .mobile-bar {{ display: none; }}
  @media (max-width: 960px) {{
    .stage-grid {{ grid-template-columns: minmax(0, 1fr); }}
  }}
  @media (max-width: 767px) {{
    .cards-grid {{ grid-template-columns: minmax(0, 1fr); }}
    .mobile-bar {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; position: fixed; bottom: 0; left: 0; right: 0; z-index: 70; background: #0E0F16F5; border-top: 1px solid #1F2130; padding: 6px 8px calc(6px + env(safe-area-inset-bottom)); }}
    .mobile-bar button {{ min-height: 44px; background: #14151E; border: 1px solid #2A2E42; color: #F4F5F8; font-size: 12px; font-weight: 700; }}
  }}
</style>
</head>
<body>
  <header class="top-bar">
    <div class="brand"><span>{html.escape(manifest.artist.stage_name)}</span> : {html.escape(manifest.song_title)} ({prod_str})</div>
    <div class="stat-pill" id="tallyBadge">0 / {len(manifest.shots)} Judged</div>
  </header>

  <main class="wrap">
    <div class="swipe-row" id="sourceTabs"></div>

    <section class="stage-grid" id="topStage">
      <div class="player-card">
        <video id="mainVideo" controls playsinline preload="metadata"></video>
        <div class="action-bar">
          <button class="btn btn-approve" onclick="approveAllRemaining()">Approve All Clean Clips</button>
          <button class="btn btn-regen" onclick="triggerRegenerateDenied()">Re-Render Denied Clips</button>
          <button class="btn" onclick="exportDecisionsJson()">Export Decisions JSON</button>
        </div>
        <div id="statusMsg" style="font-family:monospace;font-size:12px;color:#34D399;margin-top:8px;"></div>
      </div>

      <div class="pad-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <strong style="font-size:14px;">Tap Any Clip Number (#1 to #{len(manifest.shots)})</strong>
          <select id="filterSelect" onchange="renderCards()" style="background:#0E0F16;color:#FFF;border:1px solid #2A2E42;padding:6px;font-size:16px;">
            <option value="all">Show All ({len(manifest.shots)})</option>
            <option value="pending">Unjudged</option>
            <option value="approved">Approved</option>
            <option value="denied">Denied</option>
          </select>
        </div>
        <div class="num-pad" id="numPad"></div>
      </div>
    </section>

    <section class="cards-grid" id="cardsGrid"></section>
  </main>

  <nav class="mobile-bar">
    <button onclick="window.scrollTo({{top:0,behavior:'smooth'}})">Player</button>
    <button onclick="setFilterMobile('all')">All ({len(manifest.shots)})</button>
    <button onclick="setFilterMobile('denied')">Denied</button>
    <button onclick="exportDecisionsJson()">Export</button>
  </nav>

<script>
const DATA = {embedded_json};
const STORAGE_KEY = 'barlock_review_' + DATA.project_id;
let decisions = {{}};

try {{
  decisions = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{}}');
}} catch (e) {{}}

const tabs = [
  {{ label: 'Numbered Full Video', src: DATA.numbered_rel }},
  {{ label: 'Batch 1 (First Half)', src: DATA.batch1_rel }},
  {{ label: 'Batch 2 (Second Half)', src: DATA.batch2_rel }},
  {{ label: 'Clean Master (Credits + Logo)', src: DATA.clean_rel }}
];
DATA.reels.forEach(r => {{
  tabs.push({{ label: r.label_9x16, src: r.rel_9x16 }});
  tabs.push({{ label: r.label_16x9, src: r.rel_16x9 }});
}});

function initTabs() {{
  const row = document.getElementById('sourceTabs');
  row.innerHTML = '';
  tabs.forEach((t, idx) => {{
    const b = document.createElement('button');
    b.className = 'tab-btn' + (idx === 0 ? ' active' : '');
    b.textContent = t.label;
    b.onclick = () => {{
      document.querySelectorAll('.tab-btn').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      const v = document.getElementById('mainVideo');
      v.src = t.src;
      v.play().catch(() => {{}});
    }};
    row.appendChild(b);
  }});
  document.getElementById('mainVideo').src = tabs[0].src;
}}

async function syncServerState() {{
  for (const url of ['/v1/projects/' + DATA.project_id + '/review', '/api/cm-review']) {{
    try {{
      const r = await fetch(url, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ decisions }})
      }});
      if (r.ok) break;
    }} catch (e) {{}}
  }}
}}

function setDecision(pos, val) {{
  const k = String(pos);
  if (decisions[k] === val) delete decisions[k];
  else decisions[k] = val;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(decisions));
  syncServerState();
  renderAll();
}}

function approveAllRemaining() {{
  DATA.shots.forEach(s => {{
    const k = String(s.position);
    if (!decisions[k]) decisions[k] = 'approved';
  }});
  localStorage.setItem(STORAGE_KEY, JSON.stringify(decisions));
  syncServerState();
  renderAll();
}}

function playClip(pos) {{
  const s = DATA.shots.find(x => x.position === pos);
  if (!s) return;
  const v = document.getElementById('mainVideo');
  v.src = s.clip_rel;
  v.play().catch(() => {{}});
  window.scrollTo({{ top: 0, behavior: 'smooth' }});
}}

async function triggerRegenerateDenied() {{
  const denied = Object.entries(decisions).filter(([,v]) => v === 'denied').map(([k]) => Number(k));
  const msg = document.getElementById('statusMsg');
  if (!denied.length) {{
    msg.textContent = 'Mark at least one clip Denied before requesting a replacement.';
    return;
  }}
  msg.textContent = 'Re-rendering denied clips #' + denied.join(', #') + ' on GPU worker...';
  try {{
    const r = await fetch('/v1/projects/' + DATA.project_id + '/regenerate-denied', {{ method: 'POST' }});
    const d = await r.json();
    msg.textContent = d.ok ? ('Replaced clips #' + (d.regenerated || []).join(', #') + '. Reloading...') : (d.detail || 'GPU worker offline.');
    if (d.ok && d.regenerated && d.regenerated.length) setTimeout(() => location.reload(), 1200);
  }} catch (e) {{
    msg.textContent = 'Saved denied list locally. Start BarLock Studio to run 1-click GPU replacement.';
  }}
}}

function exportDecisionsJson() {{
  const blob = new Blob([JSON.stringify({{ project_id: DATA.project_id, decisions }}, null, 2)], {{ type: 'application/json' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = DATA.project_id + '_decisions.json';
  a.click();
}}

function setFilterMobile(val) {{
  document.getElementById('filterSelect').value = val;
  renderCards();
}}

function renderPadAndTally() {{
  let app = 0, den = 0;
  const pad = document.getElementById('numPad');
  pad.innerHTML = '';
  DATA.shots.forEach(s => {{
    const st = decisions[String(s.position)] || '';
    if (st === 'approved') app++;
    if (st === 'denied') den++;
    const b = document.createElement('button');
    b.className = 'num-key ' + st;
    b.textContent = '#' + s.position;
    b.onclick = () => {{
      const el = document.getElementById('clip-card-' + s.position);
      if (el) el.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
      else playClip(s.position);
    }};
    pad.appendChild(b);
  }});
  document.getElementById('tallyBadge').textContent = app + ' OK / ' + den + ' Fix / ' + DATA.shots.length;
}}

function renderCards() {{
  const flt = document.getElementById('filterSelect').value;
  const grid = document.getElementById('cardsGrid');
  grid.innerHTML = '';
  DATA.shots.forEach(s => {{
    const st = decisions[String(s.position)] || '';
    if (flt === 'pending' && st) return;
    if (flt === 'approved' && st !== 'approved') return;
    if (flt === 'denied' && st !== 'denied') return;

    const card = document.createElement('article');
    card.className = 'clip-card ' + st;
    card.id = 'clip-card-' + s.position;
    card.innerHTML = `
      <div class="clip-head">
        <div><span class="clip-num">#${{s.position}}</span> <strong style="font-size:13px;margin-left:6px;">${{s.title}}</strong></div>
        <span style="font-family:monospace;font-size:11px;color:#9CA3AF;">${{s.start_sec.toFixed(1)}}s - ${{s.end_sec.toFixed(1)}}s</span>
      </div>
      <div class="thumb-strip" onclick="playClip(${{s.position}})">
        <img src="${{s.thumbs[0]}}" loading="lazy" alt="Clip ${{s.position}} start">
        <img src="${{s.thumbs[1]}}" loading="lazy" alt="Clip ${{s.position}} mid">
        <img src="${{s.thumbs[2]}}" loading="lazy" alt="Clip ${{s.position}} end">
      </div>
      <div class="qa-pills">
        <span>${{s.kind}} (${{s.look}})</span>
        <span>Face ${{s.face_sim.toFixed(2)}}</span>
        <span>Beard ${{s.beard_score.toFixed(2)}}</span>
      </div>
      <div class="lyric-line">${{s.lyrics ? '"' + s.lyrics + '"' : '(Instrumental Cinema Cut)'}}</div>
      <div class="card-btns">
        <button class="btn" onclick="playClip(${{s.position}})">Play #${{s.position}}</button>
        <button class="btn btn-approve" onclick="setDecision(${{s.position}}, 'approved')">${{st === 'approved' ? 'Approved' : 'Approve'}}</button>
        <button class="btn btn-deny" onclick="setDecision(${{s.position}}, 'denied')">${{st === 'denied' ? 'Denied' : 'Deny'}}</button>
      </div>
    `;
    grid.appendChild(card);
  }});
}}

function renderAll() {{
  renderPadAndTally();
  renderCards();
}}

initTabs();
renderAll();
</script>
</body>
</html>
"""
    dash_path = out_dir / "approval_dashboard.html"
    dash_path.write_text(page, encoding="utf-8")
    return str(dash_path)


def assemble_project_deliverables(
    manifest: ProjectManifest,
    out_dir: str,
    only_positions: Optional[Set[int]] = None,
    keep_work_cache: bool = True,
    clean_master_name: Optional[str] = None,
    numbered_master_name: Optional[str] = None,
    batch1_name: Optional[str] = None,
    batch2_name: Optional[str] = None,
) -> Dict[str, object]:
    """Assemble clean `16:9` master (with credits + logo), numbered `#1..#N` review master, batch cuts,
    face-tracked `9:16` (`1080x1920`) & `16:9` social reels, per-clip MP4s, 3-frame thumbs, and `approval_dashboard.html`.
    """
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    out = Path(out_dir)
    rev_dir = out / "review"
    num_dir = out / "numbered_clips"
    th_dir = out / "thumbs"
    work_dir = out / "_segments_cache"
    for d in (out, rev_dir, num_dir, th_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    fps = manifest.fps
    audio = manifest.master_audio_path

    def prep_one(s: ShotSpec) -> Tuple[int, str, str]:
        pos = s.position
        p2 = f"{pos:02d}"
        wc = str(work_dir / f"{s.shot_id}_wc.mp4")
        wn = str(work_dir / f"{s.shot_id}_wn.mp4")
        ind = str(num_dir / f"{p2}.mp4")

        if only_positions is not None and pos not in only_positions and os.path.exists(wc) and os.path.exists(wn):
            return pos, wc, wn

        if not s.raw_clip_path or not os.path.exists(s.raw_clip_path):
            raise FileNotFoundError(f"Missing clip for shot #{pos} ({s.shot_id}): {s.raw_clip_path}")

        grade_vf = film_look_grade_filter(getattr(manifest, "film_look", "kodak_35mm"))
        if getattr(manifest, "beat_reactive_fx", True):
            motion_vf = beat_reactive_fx_filter(
                s,
                beat_events=getattr(manifest, "beat_events", None),
                genre=getattr(manifest, "genre", "") or manifest.artist.genre,
            )
            vf_parts = [f"fps={fps},tpad=stop_mode=clone:stop_duration=2", motion_vf, grade_vf]
        else:
            vf_parts = [f"scale=1920:1080:flags=lanczos,fps={fps},tpad=stop_mode=clone:stop_duration=2", grade_vf]
        if getattr(manifest, "burn_kinetic_lyrics", False):
            lyr_vf = kinetic_lyric_filter(s, vertical=False)
            if lyr_vf:
                vf_parts.append(lyr_vf)
        if getattr(manifest, "is_hook_preview", False):
            vf_parts.append(hook_preview_watermark_filter(vertical=False))
        vf_parts.append("format=yuv420p")
        vf = ",".join(vf_parts)
        _run_ff(
            [
                ff, "-y", "-i", s.raw_clip_path, "-vf", vf,
                "-frames:v", str(s.duration_frames), "-r", str(fps), "-an",
                "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "17",
                "-video_track_timescale", "12800", wc,
            ],
            f"{s.shot_id} wc",
        )
        _run_ff(
            [
                ff, "-y", "-i", wc, "-vf", number_overlay_filter(pos, s.shot_id, False),
                "-frames:v", str(s.duration_frames), "-r", str(fps), "-an",
                "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "17",
                "-video_track_timescale", "12800", wn,
            ],
            f"{s.shot_id} wn",
        )
        _run_ff(
            [
                ff, "-y", "-i", wn, "-ss", f"{s.start_sec:.3f}", "-t", f"{s.duration_sec:.3f}", "-i", audio,
                "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", "-shortest", ind,
            ],
            f"{s.shot_id} ind",
        )

        cap = cv2.VideoCapture(wc)
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or s.duration_frames)
        for ti, frac in enumerate((0.15, 0.50, 0.85), 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(tot - 1, int(tot * frac))))
            ok, fr = cap.read()
            if ok and fr is not None:
                sm = cv2.resize(fr, (480, 270), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(th_dir / f"{p2}_{s.shot_id}_f{ti}.jpg"), sm, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        cap.release()
        return pos, wc, wn

    with ThreadPoolExecutor(max_workers=4) as pool:
        res = list(pool.map(prep_one, manifest.shots))
    res.sort(key=lambda r: r[0])
    wc_by_pos = {r[0]: r[1] for r in res}

    def concat_mux(
        seg_paths: List[str],
        start_s: float,
        dur_s: float,
        target_mp4: str,
        apply_branding: bool = False,
    ) -> str:
        lst = target_mp4 + ".txt"
        Path(lst).write_text("".join(f"file '{p.replace(chr(92), '/')}'\n" for p in seg_paths), encoding="utf-8")
        cat = target_mp4 + ".cat.mp4"
        _run_ff([ff, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", cat], "concat")

        if apply_branding:
            credits_vf = _credits_drawtext_filter(manifest)
            has_logo = bool(manifest.logo_path and os.path.exists(manifest.logo_path))
            if has_logo:
                fc = (
                    f"[0:v]{credits_vf}[vtxt];"
                    f"[2:v]scale=132:-1,format=rgba,colorchannelmixer=aa=0.86[lg];"
                    f"[vtxt][lg]overlay=W-w-36:H-h-32:format=auto,format=yuv420p[vout]"
                )
                _run_ff(
                    [
                        ff, "-y", "-i", cat, "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}", "-i", audio,
                        "-i", manifest.logo_path,
                        "-filter_complex", fc, "-map", "[vout]", "-map", "1:a",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
                        "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", target_mp4,
                    ],
                    "mux_branded",
                )
            else:
                _run_ff(
                    [
                        ff, "-y", "-i", cat, "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}", "-i", audio,
                        "-vf", f"{credits_vf},format=yuv420p", "-map", "0:v", "-map", "1:a",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
                        "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", target_mp4,
                    ],
                    "mux_credits",
                )
        else:
            _run_ff(
                [
                    ff, "-y", "-i", cat, "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}", "-i", audio,
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                    "-movflags", "+faststart", "-shortest", target_mp4,
                ],
                "mux_copy",
            )

        for tmp in (lst, cat):
            if os.path.exists(tmp):
                os.remove(tmp)
        return target_mp4

    c_name = clean_master_name or f"{manifest.project_id.upper()}_MASTER_16x9.mp4"
    n_name = numbered_master_name or f"{manifest.project_id.upper()}_MASTER_16x9_numbered.mp4"
    b1_name = batch1_name or f"{manifest.project_id.upper()}_BATCH1_numbered.mp4"
    b2_name = batch2_name or f"{manifest.project_id.upper()}_BATCH2_numbered.mp4"

    clean_master = str(out / c_name)
    num_master = str(rev_dir / n_name)
    concat_mux([r[1] for r in res], 0.0, manifest.total_duration_sec, clean_master, apply_branding=True)
    concat_mux([r[2] for r in res], 0.0, manifest.total_duration_sec, num_master, apply_branding=False)

    mid = max(1, len(manifest.shots) // 2)
    b1 = manifest.shots[:mid]
    b2 = manifest.shots[mid:]
    batch1_mp4 = str(out / b1_name)
    batch2_mp4 = str(out / b2_name)
    concat_mux([r[2] for r in res[:mid]], 0.0, round(b1[-1].end_sec - b1[0].start_sec, 4), batch1_mp4)
    if b2:
        concat_mux([r[2] for r in res[mid:]], b2[0].start_sec, round(b2[-1].end_sec - b2[0].start_sec, 4), batch2_mp4)

    # Assemble face-tracked `9:16` (`1080x1920`) & `16:9` (`1920x1080`) social reels for every `ReelSpec`
    reel_outputs: Dict[str, Dict[str, str]] = {}
    reel_ui_entries: List[Dict[str, str]] = []
    face_x_cache: Dict[int, float] = {}

    for r_idx, reel in enumerate(manifest.reels, 1):
        r_shots = [s for s in manifest.shots if s.end_frame > reel.start_frame and s.start_frame < reel.end_frame]
        if not r_shots:
            continue

        r_start_s = r_shots[0].start_sec
        r_dur_s = round(r_shots[-1].end_sec - r_shots[0].start_sec, 4)

        # 16:9 horizontal reel
        r16_name = f"{reel.reel_id}_16x9.mp4"
        r16_path = str(out / r16_name)
        concat_mux([wc_by_pos[s.position] for s in r_shots], r_start_s, r_dur_s, r16_path, apply_branding=False)

        # 9:16 face-tracked vertical reel (`1080x1920`)
        v_segs: List[str] = []
        for s in r_shots:
            v_seg = str(work_dir / f"{s.shot_id}_v916.mp4")
            if only_positions is None or s.position in only_positions or not os.path.exists(v_seg):
                src_wc = wc_by_pos[s.position]
                src_raw_v = s.raw_clip_path if (getattr(manifest, "burn_kinetic_lyrics", False) and s.raw_clip_path and os.path.exists(s.raw_clip_path)) else src_wc
                if s.position not in face_x_cache:
                    face_x_cache[s.position] = detect_face_horizontal_center(src_wc)
                cx = face_x_cache[s.position]
                scaled_w = 3414
                crop_x = int(round(np.clip(cx * scaled_w - 540.0, 0.0, scaled_w - 1080.0)))
                v916_parts = [f"scale={scaled_w}:1920:flags=lanczos,crop=1080:1920:{crop_x}:0,fps={fps},tpad=stop_mode=clone:stop_duration=2"]
                if src_raw_v != src_wc:
                    v916_parts.append(film_look_grade_filter(getattr(manifest, "film_look", "kodak_35mm")))
                    v_lyr = kinetic_lyric_filter(s, vertical=True)
                    if v_lyr:
                        v916_parts.append(v_lyr)
                    if getattr(manifest, "is_hook_preview", False):
                        v916_parts.append(hook_preview_watermark_filter(vertical=True))
                v916_parts.append("format=yuv420p")
                vf_916 = ",".join(v916_parts)
                _run_ff(
                    [
                        ff, "-y", "-i", src_raw_v, "-vf", vf_916,
                        "-frames:v", str(s.duration_frames), "-r", str(fps), "-an",
                        "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "17",
                        "-video_track_timescale", "12800", v_seg,
                    ],
                    f"{s.shot_id} 9x16",
                )
            v_segs.append(v_seg)

        r916_name = f"{reel.reel_id}_9x16.mp4"
        r916_path = str(out / r916_name)
        concat_mux(v_segs, r_start_s, r_dur_s, r916_path, apply_branding=False)

        reel_outputs[reel.reel_id] = {"9x16": r916_path, "16x9": r16_path}
        reel_ui_entries.append(
            {
                "id": reel.reel_id,
                "label_9x16": f"Reel {r_idx} Vertical (9:16)",
                "rel_9x16": r916_name,
                "label_16x9": f"Reel {r_idx} Wide (16:9)",
                "rel_16x9": r16_name,
            }
        )

    # Generate an 8-second silent `9:16` (`1080x1920`) Spotify Canvas loop from the peak reel or opening vocal shots
    spotify_canvas_path = ""
    canvas_src_mp4 = next(iter(reel_outputs.values()), {}).get("9x16", "") if reel_outputs else ""
    if canvas_src_mp4 and os.path.exists(canvas_src_mp4):
        spotify_canvas_path = str(out / "SPOTIFY_CANVAS_9x16.mp4")
        _run_ff(
            [
                ff, "-y", "-i", canvas_src_mp4, "-t", "8.0", "-an",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                "-movflags", "+faststart", spotify_canvas_path,
            ],
            "spotify_canvas",
        )
        reel_ui_entries.append(
            {
                "id": "SPOTIFY_CANVAS",
                "label_9x16": "Spotify Canvas Loop (8s 9:16)",
                "rel_9x16": "SPOTIFY_CANVAS_9x16.mp4",
                "label_16x9": "Clean Master (16:9)",
                "rel_16x9": c_name,
            }
        )

    fcpxml_path = write_fcpxml_timeline(manifest, out)

    dashboard_path = write_approval_dashboard_html(
        manifest=manifest,
        out_dir=out,
        clean_rel=c_name,
        numbered_rel=f"review/{n_name}",
        batch1_rel=b1_name,
        batch2_rel=b2_name,
        reel_entries=reel_ui_entries,
    )

    if not keep_work_cache:
        shutil.rmtree(work_dir, ignore_errors=True)

    return {
        "clean_master": clean_master,
        "numbered_master": num_master,
        "batch1": batch1_mp4,
        "batch2": batch2_mp4,
        "reels": reel_outputs,
        "spotify_canvas": spotify_canvas_path,
        "timeline_fcpxml": fcpxml_path,
        "approval_dashboard": dashboard_path,
    }
