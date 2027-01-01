"""Commercial SaaS & Self-Hosted Studio API (`barlock/server/saas_api.py`).

Includes:
- Conversational Creative Director (`POST /v1/director/chat`) on Vertex AI `gemini-3.5-flash`.
- Social & Streaming Link Importer (`POST /v1/social/preview`) for Spotify, YouTube, TikTok, Instagram, SoundCloud, Suno, Udio.
- Universal Upload-to-Video Studio pipeline (`POST /v1/projects/upload` + live `GET /v1/jobs/{job_id}`)
  supporting Free 15-Second Chorus Hook Previews (`run_mode="hook_preview"`) and Paid Full 1080p Masters (`run_mode="full_master"`).
- Live Stripe Checkout (`POST /v1/billing/checkout`), HMAC-SHA256 Signed Webhook Fulfillment (`POST /v1/billing/webhook`),
  and Cloud Storage Paid Pass Ledger (`GET /v1/billing/pass-status`).
- Mandatory Unified Cloud SQL CRM lead & order forwarding (`leolife-intake` -> `business_slug="jcreate21"`).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from barlock.assembly.master import assemble_project_deliverables
from barlock.audio.align import load_or_transcribe_words
from barlock.audio.beat_director import build_beat_locked_timeline, select_peak_social_reels
from barlock.audio.director_chat import FILM_LOOK_LABELS, chat_with_creative_director
from barlock.audio.stems import separate_song_stems
from barlock.audio.storyboard import CAST_MODE_LABELS
from barlock.identity.lora_trainer import prepare_disentangled_lora_dataset
from barlock.identity.social_ingest import ingest_social_and_music_links
from barlock.identity.vault import build_artist_vault
from barlock.models import ArtistProfile, BeatEvent, ProjectManifest, WardrobeLook
from barlock.qa.inspector import ClipQualityInspector
from barlock.synthesis.choreography import CHOREOGRAPHY_PRESETS
from barlock.synthesis.engines import SelfHealingRenderOrchestrator
from barlock.synthesis.motion_library import PERFORMANCE_MOTION_STYLES

CRM_BASE = os.environ.get("CRM_API_BASE", "https://leolife-intake-mqwug5nm3q-uc.a.run.app")
CANONICAL_HOST = os.environ.get("CANONICAL_HOST", "").strip().lower()
PROJECTS_ROOT = Path(os.environ.get("BARLOCK_PROJECTS_ROOT", Path(__file__).resolve().parent.parent.parent / "projects"))
WEB_ROOT = Path(__file__).resolve().parent.parent / "web"
GCS_BUCKET = os.environ.get("BARLOCK_GCS_BUCKET", "").strip()
VERTEX_GPU_IMAGE = os.environ.get("BARLOCK_VERTEX_GPU_IMAGE", "").strip()
ENTITLEMENTS_FILE = PROJECTS_ROOT / "_billing_entitlements.json"
_ENTITLEMENTS_LOCK = threading.Lock()

PRICING_TIERS: Dict[str, Dict[str, object]] = {
    "single-track": {
        "label": "BarLock Single Track Pass (Full 1080p Video + 4 Vertical Reels + Spotify Canvas + Face Lock)",
        "amount_cents": 1900,
        "credits": 1,
        "mode": "payment",
        "payment_link": os.environ.get("STRIPE_LINK_SINGLE_TRACK", "https://buy.stripe.com/6oUeVfalw2hn1SOdzUgYU02"),
    },
    "three-pack": {
        "label": "BarLock 3-Single Creator Pack (3 Full 1080p Videos + Non-Expiring Credits, Save $12)",
        "amount_cents": 4500,
        "credits": 3,
        "mode": "payment",
        "payment_link": os.environ.get("STRIPE_LINK_THREE_PACK", "https://buy.stripe.com/fZubJ30KW09f0OKfI2gYU03"),
    },
    "indie-pro": {
        "label": "BarLock Indie Artist Pro (3 Full Videos/mo + Persistent Vaults + FCPXML Timeline + $0 Clip Swaps)",
        "amount_cents": 3900,
        "credits": 3,
        "mode": "subscription",
        "payment_link": os.environ.get("STRIPE_LINK_INDIE_PRO", "https://buy.stripe.com/6oU8wR8dof49gNIeDYgYU04"),
    },
    "label-roster": {
        "label": "BarLock Label & Agency Roster (15 Full Videos/mo + Unlimited Artist Vaults + Priority GPU Pool)",
        "amount_cents": 14900,
        "credits": 15,
        "mode": "subscription",
        "payment_link": os.environ.get("STRIPE_LINK_LABEL_ROSTER", "https://buy.stripe.com/5kQ9AVbpA1dj2WS2VggYU05"),
    },
    "zilla-directed": {
        "label": "Jay Zilla Productions Executive Directed Flagship Video (50% Kickoff Deposit)",
        "amount_cents": 122500,
        "credits": 1,
        "mode": "payment",
        "payment_link": os.environ.get("STRIPE_LINK_ZILLA_DIRECTED", "https://buy.stripe.com/9B64gBgJU5tzfJEcvQgYU06"),
    },
}

JOBS_STATE: Dict[str, Dict[str, object]] = {}

app = FastAPI(title="BarLock Studio & Cloud API", version="0.6.0")
if (WEB_ROOT / "assets").exists():
    app.mount("/web-assets", StaticFiles(directory=str(WEB_ROOT / "assets")), name="web-assets")


@app.middleware("http")
async def security_and_canonical_headers(request: Request, call_next):
    fwd_host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").split(",")[0].strip().lower()
    if CANONICAL_HOST and fwd_host.endswith(".run.app") and request.method in ("GET", "HEAD") and not request.url.path.startswith("/v1/"):
        q = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(url=f"https://{CANONICAL_HOST}{request.url.path}{q}", status_code=301)

    response = await call_next(request)
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


class LeadPayload(BaseModel):
    name: str
    email: str
    artist_or_label: str = ""
    tier_interest: str = "indie-pro"
    notes: str = ""
    utm_source: str = ""
    utm_medium: str = ""
    utm_campaign: str = ""


class CheckoutPayload(BaseModel):
    tier: str = "indie-pro"
    customer_email: Optional[str] = None
    project_id: Optional[str] = None
    origin_url: str = "https://barlockstudio.web.app"


class SocialPreviewPayload(BaseModel):
    links: str
    allow_network: bool = True


class DirectorChatPayload(BaseModel):
    message: str
    history: List[Dict[str, str]] = Field(default_factory=list)
    current_treatment: Dict[str, object] = Field(default_factory=dict)
    stage_name: str = ""
    song_title: str = ""
    social_summary: str = ""


class ReviewDecisionsPayload(BaseModel):
    decisions: Dict[str, str] = Field(default_factory=dict)


def _clean_text(s: str) -> str:
    txt = str(s or "").replace("\u2014", ", ").replace("\u2013", " to ").replace("--", ", ")
    return re.sub(r"\s+", " ", txt).strip()


def _slugify(s: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (s or "project").lower()).strip("_")
    return slug[:40] or "project"


def _load_entitlements() -> Dict[str, object]:
    data: Dict[str, object] = {"emails": {}, "sessions": {}}
    if GCS_BUCKET:
        try:
            from google.cloud import storage

            client = storage.Client()
            blob = client.bucket(GCS_BUCKET).blob("billing/entitlements.json")
            if blob.exists():
                raw = json.loads(blob.download_as_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
        except Exception:
            pass
    if ENTITLEMENTS_FILE.exists():
        try:
            raw = json.loads(ENTITLEMENTS_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return data


def _save_entitlements(data: Dict[str, object]) -> None:
    ENTITLEMENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2)
    ENTITLEMENTS_FILE.write_text(serialized, encoding="utf-8")
    if GCS_BUCKET:
        try:
            from google.cloud import storage

            client = storage.Client()
            client.bucket(GCS_BUCKET).blob("billing/entitlements.json").upload_from_string(
                serialized, content_type="application/json"
            )
        except Exception:
            pass


def _grant_paid_pass(session_id: str, email: str, tier: str, credits: int, amount_cents: int = 0) -> Dict[str, object]:
    norm_email = (email or "").strip().lower()
    with _ENTITLEMENTS_LOCK:
        ledger = _load_entitlements()
        sessions = ledger.setdefault("sessions", {})  # type: ignore[assignment]
        emails = ledger.setdefault("emails", {})  # type: ignore[assignment]
        if session_id and session_id in sessions:  # type: ignore[operator]
            return sessions[session_id]  # type: ignore[index,return-value]

        rec = {
            "session_id": session_id,
            "email": norm_email,
            "tier": tier,
            "credits_granted": credits,
            "credits_remaining": credits,
            "amount_cents": amount_cents,
            "granted_at": int(time.time()),
        }
        if session_id:
            sessions[session_id] = rec  # type: ignore[index]
        if norm_email:
            cur_e = emails.get(norm_email, {"credits_remaining": 0, "tier": tier, "sessions": []})  # type: ignore[union-attr]
            cur_e["credits_remaining"] = int(cur_e.get("credits_remaining", 0)) + credits
            cur_e["tier"] = tier
            cur_e["updated_at"] = int(time.time())
            s_list = list(cur_e.get("sessions", []))
            if session_id and session_id not in s_list:
                s_list.append(session_id)
            cur_e["sessions"] = s_list
            emails[norm_email] = cur_e  # type: ignore[index]
        _save_entitlements(ledger)
        return rec


def _consume_paid_credit(email: str, session_id: str) -> bool:
    norm_email = (email or "").strip().lower()
    sid = (session_id or "").strip()
    with _ENTITLEMENTS_LOCK:
        ledger = _load_entitlements()
        sessions = ledger.get("sessions", {})
        emails = ledger.get("emails", {})
        if isinstance(sessions, dict) and sid and sid in sessions:
            srec = sessions[sid]
            if int(srec.get("credits_remaining", 0)) > 0:
                srec["credits_remaining"] = int(srec["credits_remaining"]) - 1
                sem = srec.get("email", "")
                if sem and isinstance(emails, dict) and sem in emails:
                    emails[sem]["credits_remaining"] = max(0, int(emails[sem].get("credits_remaining", 1)) - 1)
                _save_entitlements(ledger)
                return True
        if isinstance(emails, dict) and norm_email and norm_email in emails:
            erec = emails[norm_email]
            if int(erec.get("credits_remaining", 0)) > 0:
                erec["credits_remaining"] = int(erec["credits_remaining"]) - 1
                _save_entitlements(ledger)
                return True
    return False


def _verify_stripe_signature(payload: bytes, sig_header: str, secret: str, tolerance_sec: int = 300) -> bool:
    if not sig_header or not secret:
        return False
    parts = [p.strip() for p in sig_header.split(",") if "=" in p]
    ts_str = next((p.split("=", 1)[1] for p in parts if p.startswith("t=")), "")
    v1_sigs = [p.split("=", 1)[1] for p in parts if p.startswith("v1=")]
    if not ts_str or not v1_sigs:
        return False
    try:
        ts_val = int(ts_str)
    except ValueError:
        return False
    if abs(int(time.time()) - ts_val) > tolerance_sec:
        return False
    signed_payload = f"{ts_val}.".encode("utf-8") + payload
    expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return any(hmac.compare_digest(expected, cand) for cand in v1_sigs)


def _build_checkout_link(tier: str, customer_email: str = "", project_id: str = "") -> str:
    tier_cfg = PRICING_TIERS.get(tier) or PRICING_TIERS["single-track"]
    base_link = str(tier_cfg.get("payment_link") or "").strip()
    if not base_link:
        return ""
    params: Dict[str, str] = {}
    if customer_email and "@" in customer_email:
        params["prefilled_email"] = customer_email.strip()
    if project_id:
        params["client_reference_id"] = re.sub(r"[^A-Za-z0-9_-]", "_", project_id)[:60]
    if not params:
        return base_link
    sep = "&" if "?" in base_link else "?"
    return f"{base_link}{sep}{urllib.parse.urlencode(params)}"


def _forward_crm_lead(lead: LeadPayload) -> Dict[str, object]:
    norm_em = _clean_text(lead.email).lower()
    if (
        os.environ.get("BARLOCK_DISABLE_CRM", "0") == "1"
        or norm_em.endswith(("@example.com", "@example.org", "@example.net", "@test.local"))
        or "cs_live_test_" in (lead.notes or "")
        or "cs_test_" in (lead.notes or "")
    ):
        return {"ok": True, "skipped_test_lead": True}

    msg_parts = [f"[BarLock SaaS Tier: {lead.tier_interest}]"]
    if lead.artist_or_label:
        msg_parts.append(f"Artist/Links: {_clean_text(lead.artist_or_label)}")
    if lead.utm_source or lead.utm_campaign:
        msg_parts.append(f"UTM={_clean_text(lead.utm_source)}/{_clean_text(lead.utm_medium)}/{_clean_text(lead.utm_campaign)}")
    if lead.notes:
        msg_parts.append(_clean_text(lead.notes))

    payload = {
        "business_slug": "jcreate21",
        "name": _clean_text(lead.name)[:120],
        "email": _clean_text(lead.email).lower()[:160],
        "company": _clean_text(lead.artist_or_label)[:140],
        "service": f"BarLock ({lead.tier_interest})",
        "msg": " | ".join(msg_parts),
    }
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{CRM_BASE}/v1/inquiries",
        data=raw,
        headers={"Content-Type": "application/json", "Origin": "https://jayzillaproductions.web.app"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


def _forward_portfolio_pulse_sale(
    *,
    session_id: str,
    product_label: str,
    amount_cents: int,
    customer_label: str,
    email: str = "",
    livemode: bool = True,
) -> None:
    pulse_key = os.environ.get("PORTFOLIO_PULSE_INGEST_KEY", "").strip()
    pulse_base = os.environ.get(
        "PORTFOLIO_PULSE_URL",
        "https://portfolio-pulse-388253982935.us-west2.run.app",
    ).strip().rstrip("/")
    norm_em = _clean_text(email).lower()
    if (
        not pulse_key
        or not pulse_base
        or livemode is False
        or session_id.startswith(("cs_test_", "cs_live_test_"))
        or norm_em.endswith(("@example.com", "@example.org", "@example.net", "@test.local"))
    ):
        return
    payload = {
        "orderRef": _clean_text(session_id)[:100] or f"STR-{int(time.time())}",
        "productName": _clean_text(product_label)[:120] or "BarLock Studio Pass",
        "amountCents": max(0, int(amount_cents)),
        "currency": "USD",
        "channel": "stripe",
        "status": "paid",
        "customerLabel": (_clean_text(customer_label) or norm_em or "Stripe Customer")[:120],
    }
    req = urllib.request.Request(
        f"{pulse_base}/api/v1/ingest/sale",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Ingest-Key": pulse_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=8) as resp:
        resp.read()


@app.get("/v1/health")
def health() -> dict:
    http_w = os.environ.get("BARLOCK_GPU_WORKER_URL", "").strip()
    vtx_img = os.environ.get("BARLOCK_VERTEX_GPU_IMAGE", "").strip()
    bkt = os.environ.get("BARLOCK_GCS_BUCKET", "").strip()
    dispatch_mode = "http-worker" if http_w else ("vertex-serverless-multi-region" if (vtx_img and bkt) else "unconfigured")
    return {
        "ok": True,
        "product": "BarLock Open-Source Music Video Studio",
        "version": "0.6.0",
        "license": "Apache-2.0",
        "canonical_url": f"https://{CANONICAL_HOST}/" if CANONICAL_HOST else "http://127.0.0.1:8795/",
        "stripe_live_checkout_ready": True,
        "stripe_webhook_configured": bool(os.environ.get("STRIPE_WEBHOOK_SECRET", "").strip()),
        "gpu_worker_configured": bool(http_w or (vtx_img and bkt)),
        "gpu_dispatch_mode": dispatch_mode,
        "director_llm_ready": bool(
            os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("BARLOCK_LLM_BASE_URL", "").strip()
        ),
        "crm_connected": True,
        "duet_multitalk_ready": True,
        "cast_modes": CAST_MODE_LABELS,
        "motion_library_styles": list(PERFORMANCE_MOTION_STYLES.keys()),
        "choreography_presets": {k: v["label"] for k, v in CHOREOGRAPHY_PRESETS.items()},
        "film_looks": FILM_LOOK_LABELS,
        "tiers": list(PRICING_TIERS.keys()),
    }


@app.get("/v1/pricing")
def get_pricing() -> dict:
    return {"ok": True, "tiers": PRICING_TIERS}


@app.get("/v1/billing/pass-status")
def get_pass_status(email: str = "", session_id: str = "") -> dict:
    ledger = _load_entitlements()
    sessions = ledger.get("sessions", {})
    emails = ledger.get("emails", {})
    sid = (session_id or "").strip()
    em = (email or "").strip().lower()
    if isinstance(sessions, dict) and sid and sid in sessions:
        srec = sessions[sid]
        return {
            "ok": True,
            "active": int(srec.get("credits_remaining", 0)) > 0,
            "credits_remaining": int(srec.get("credits_remaining", 0)),
            "tier": srec.get("tier", ""),
            "email": srec.get("email", ""),
        }
    if isinstance(emails, dict) and em and em in emails:
        erec = emails[em]
        return {
            "ok": True,
            "active": int(erec.get("credits_remaining", 0)) > 0,
            "credits_remaining": int(erec.get("credits_remaining", 0)),
            "tier": erec.get("tier", ""),
            "email": em,
        }
    return {"ok": True, "active": False, "credits_remaining": 0, "tier": "", "email": em}


@app.post("/v1/billing/webhook")
async def stripe_webhook(request: Request) -> dict:
    raw_body = await request.body()
    sig_hdr = request.headers.get("stripe-signature", "")
    wh_secret = os.environ.get("STRIPE_WEBHOOK_SECRET", "").strip()
    if not wh_secret:
        raise HTTPException(status_code=503, detail="STRIPE_WEBHOOK_SECRET not configured")
    if not _verify_stripe_signature(raw_body, sig_hdr, wh_secret):
        raise HTTPException(status_code=400, detail="Invalid Stripe webhook signature")

    event = json.loads(raw_body.decode("utf-8"))
    etype = str(event.get("type") or "")
    obj = (event.get("data") or {}).get("object") or {}

    if etype == "checkout.session.completed":
        sid = str(obj.get("id") or "")
        meta = obj.get("metadata") or {}
        if meta.get("app") and meta.get("app") != "barlock":
            return {"ok": True, "ignored": True}
        tier = str(meta.get("tier") or "single-track")
        tier_cfg = PRICING_TIERS.get(tier, PRICING_TIERS["single-track"])
        credits = int(meta.get("credits") or tier_cfg.get("credits") or 1)
        cust_details = obj.get("customer_details") or {}
        email = str(cust_details.get("email") or obj.get("customer_email") or "").strip().lower()
        name = str(cust_details.get("name") or email or "Paid BarLock Artist").strip()
        amt = int(obj.get("amount_total") or tier_cfg.get("amount_cents") or 0)
        rec = _grant_paid_pass(session_id=sid, email=email, tier=tier, credits=credits, amount_cents=amt)

        try:
            _forward_portfolio_pulse_sale(
                session_id=sid,
                product_label=str(tier_cfg.get("label") or f"BarLock {tier}"),
                amount_cents=amt,
                customer_label=name,
                email=email,
                livemode=bool(event.get("livemode", True)),
            )
        except Exception:
            pass

        if email:
            try:
                _forward_crm_lead(
                    LeadPayload(
                        name=name,
                        email=email,
                        artist_or_label=str(obj.get("client_reference_id") or ""),
                        tier_interest=f"PAID-{tier}",
                        notes=f"PAID STRIPE ORDER ${amt/100:.2f} | Tier: {tier} | Credits: {credits} | Session: {sid}",
                        utm_source="stripe_live",
                        utm_medium="webhook",
                        utm_campaign=tier,
                    )
                )
            except Exception:
                pass
        return {"ok": True, "fulfilled": True, "pass": rec}

    return {"ok": True, "event": etype}


@app.post("/v1/social/preview")
def preview_social_links(payload: SocialPreviewPayload) -> dict:
    info = ingest_social_and_music_links(payload.links, download_dir=None, allow_network=payload.allow_network)
    return {"ok": True, "social": info}


@app.post("/v1/director/chat")
def director_chat(payload: DirectorChatPayload) -> dict:
    if not payload.message or not payload.message.strip():
        raise HTTPException(status_code=400, detail="Enter a message for the Creative Director.")
    res = chat_with_creative_director(
        message=payload.message,
        history=payload.history,
        current_treatment=payload.current_treatment,
        stage_name=payload.stage_name,
        song_title=payload.song_title,
        social_summary=payload.social_summary,
    )
    return res


@app.get("/v1/projects")
def list_projects() -> dict:
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    items = []
    for pdir in sorted(PROJECTS_ROOT.iterdir()):
        mpath = pdir / "manifest.json"
        if pdir.is_dir() and mpath.exists():
            try:
                m = ProjectManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
                rendered = sum(1 for s in m.shots if s.raw_clip_path and os.path.exists(s.raw_clip_path))
                items.append(
                    {
                        "project_id": m.project_id,
                        "artist": m.artist.stage_name,
                        "co_artist": m.co_artist.stage_name if m.co_artist else "",
                        "song_title": m.song_title,
                        "genre": m.genre or m.artist.genre or "Music Video",
                        "film_look": m.film_look,
                        "choreography_mode": m.choreography_mode,
                        "is_hook_preview": m.is_hook_preview,
                        "produced_by": m.produced_by,
                        "shot_count": len(m.shots),
                        "rendered_count": rendered,
                        "duration_sec": m.total_duration_sec,
                        "has_dashboard": (pdir / "out" / "approval_dashboard.html").exists(),
                    }
                )
            except Exception:
                continue
    return {"ok": True, "projects": items}


def _persist_job_state(job_id: str, st: Dict[str, object]) -> None:
    JOBS_STATE[job_id] = st
    bkt = os.environ.get("BARLOCK_GCS_BUCKET", "").strip()
    if bkt:
        try:
            from google.cloud import storage

            storage.Client().bucket(bkt).blob(f"jobs/{job_id}.json").upload_from_string(
                json.dumps(st, indent=2), content_type="application/json"
            )
        except Exception:
            pass


def _dispatch_vertex_serverless_gpu(
    job_id: str,
    project_id: str,
    pdir: Path,
    manifest: ProjectManifest,
    is_hook_preview: bool,
) -> Optional[str]:
    """Upload planned project to GCS and launch a scale-to-zero Vertex AI A100 Custom Job across US/EU/APAC."""
    bkt_name = os.environ.get("BARLOCK_GCS_BUCKET", "").strip()
    vtx_image = os.environ.get("BARLOCK_VERTEX_GPU_IMAGE", "").strip()
    gcp_proj = os.environ.get("GOOGLE_CLOUD_PROJECT", "gen-lang-client-0956925655").strip()
    if not (bkt_name and vtx_image and gcp_proj):
        return None

    import google.auth
    import google.auth.transport.requests
    from google.cloud import storage

    client = storage.Client(project=gcp_proj)
    bucket = client.bucket(bkt_name)
    prefix = f"projects/{project_id}"

    for sub in ("vault", "vault_co", "lora_dataset", "inputs", "stems"):
        sdir = pdir / sub
        if sdir.exists():
            for fp in sdir.rglob("*"):
                if fp.is_file():
                    rel = fp.relative_to(pdir).as_posix()
                    bucket.blob(f"{prefix}/{rel}").upload_from_filename(str(fp))

    bucket.blob(f"{prefix}/manifest_cloud.json").upload_from_string(
        manifest.model_dump_json(indent=2), content_type="application/json"
    )

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    creds.refresh(google.auth.transport.requests.Request())
    token = creds.token

    lora_steps = "0" if is_hook_preview else "420"
    job_body = {
        "displayName": f"barlock-{project_id[:28]}-{job_id[:6]}",
        "jobSpec": {
            "scheduling": {"timeout": "5400s", "strategy": "SPOT"},
            "workerPoolSpecs": [
                {
                    "machineSpec": {
                        "machineType": "a2-highgpu-1g",
                        "acceleratorType": "NVIDIA_TESLA_A100",
                        "acceleratorCount": 1,
                    },
                    "replicaCount": "1",
                    "diskSpec": {"bootDiskType": "pd-ssd", "bootDiskSizeGb": 200},
                    "containerSpec": {
                        "imageUri": vtx_image,
                        "command": ["python", "-m", "deploy.vertex_batch_worker"],
                        "args": [
                            "--gcs-project-uri",
                            f"gs://{bkt_name}/{prefix}",
                            "--mode",
                            "lora-and-test",
                            "--lora-steps",
                            lora_steps,
                            "--job-id",
                            job_id,
                            "--assemble-when-done",
                        ],
                    },
                }
            ],
        },
    }

    for region in ("us-central1", "europe-west4", "asia-southeast1"):
        try:
            url = f"https://{region}-aiplatform.googleapis.com/v1/projects/{gcp_proj}/locations/{region}/customJobs"
            req = urllib.request.Request(
                url,
                data=json.dumps(job_body).encode("utf-8"),
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                rj = json.loads(resp.read().decode("utf-8"))
                return str(rj.get("name") or region)
        except Exception:
            continue
    return None


@app.get("/v1/jobs/{job_id}")
def get_job_status(job_id: str) -> dict:
    bkt = os.environ.get("BARLOCK_GCS_BUCKET", "").strip()
    if bkt:
        try:
            from google.cloud import storage

            blob = storage.Client().bucket(bkt).blob(f"jobs/{job_id}.json")
            if blob.exists():
                gcs_st = json.loads(blob.download_as_text(encoding="utf-8"))
                JOBS_STATE[job_id] = gcs_st
                return {"ok": True, "job": gcs_st}
        except Exception:
            pass
    st = JOBS_STATE.get(job_id)
    if not st:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"ok": True, "job": st}


def _slice_shots_to_chorus_hook(manifest: ProjectManifest, target_sec: float = 15.0) -> None:
    """Trim manifest shots to the highest-energy 15s chorus hook window for the Free Hook Preview funnel."""
    if not manifest.shots or manifest.total_duration_sec <= target_sec + 3.0:
        manifest.is_hook_preview = True
        return

    hook_start = manifest.reels[0].start_sec if manifest.reels else (manifest.total_duration_sec * 0.25)
    hook_end = hook_start + target_sec
    picked = [s for s in manifest.shots if s.end_sec > hook_start and s.start_sec < hook_end]
    if not picked:
        picked = manifest.shots[:5]

    cursor_f = 0
    reindexed = []
    for idx, s in enumerate(picked[:6], 1):
        sc = s.model_copy(deep=True)
        sc.position = idx
        sc.start_frame = cursor_f
        sc.end_frame = cursor_f + sc.duration_frames
        cursor_f = sc.end_frame
        reindexed.append(sc)

    manifest.shots = reindexed
    manifest.total_frames = cursor_f
    manifest.total_duration_sec = round(cursor_f / float(manifest.fps), 4)
    manifest.is_hook_preview = True


def _run_studio_upload_pipeline(
    job_id: str,
    project_id: str,
    pdir: Path,
    audio_path: Path,
    photo_paths: List[str],
    stage_name: str,
    song_title: str,
    produced_by: str,
    genre: str,
    culture_and_era: str,
    film_look: str,
    vocal_delivery: str,
    wardrobe_notes: str,
    hair_or_headwear_notes: str,
    hat_colors: List[str],
    eyewear_style: str,
    jawline_beard: bool,
    facial_hair_notes: str,
    burn_kinetic_lyrics: bool,
    social_links: List[str],
    creative_brief: str,
    run_mode: str,
    choreography_mode: str = "none",
    choreography_video_path: str = "",
    vibe_driver_video_path: str = "",
    cast_mode: str = "auto",
    beat_reactive_fx: bool = True,
    co_artist_name: str = "",
    co_artist_wardrobe: str = "",
    co_photo_paths: Optional[List[str]] = None,
) -> None:
    st = JOBS_STATE[job_id]
    try:
        if os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip() or os.environ.get("GEMINI_API_KEY", "").strip():
            os.environ.setdefault("BARLOCK_USE_GEMINI_STORYBOARD", "1")

        st["stage"] = "Separating dry lead vocal, drums, and bass stems"
        st["progress"] = 12
        _persist_job_state(job_id, st)
        stems = separate_song_stems(str(audio_path), str(pdir / "stems"), allow_dsp_fallback=True)

        st["stage"] = "Mapping 20ms mouth-sound timing across lyrics"
        st["progress"] = 30
        words = load_or_transcribe_words(stems["lead_dry"])

        st["stage"] = "Locking multi-photo Artist Face Vault"
        st["progress"] = 46
        cent_p, sig_p, _ = build_artist_vault(photo_paths, str(pdir / "vault"))
        aid = _slugify(stage_name)
        eff_beard_notes = facial_hair_notes or ("neatly defined facial hair along the jawline" if jawline_beard else "")
        headwear_look = f"{hat_colors[0]} headwear" if hat_colors else (hair_or_headwear_notes or "")
        artist = ArtistProfile(
            artist_id=aid,
            stage_name=stage_name,
            trigger_token=f"{aid}person",
            genre=genre,
            culture_and_era=culture_and_era,
            vocal_delivery=vocal_delivery or "melodic_and_rhythmic",
            wardrobe_notes=wardrobe_notes,
            hair_or_headwear_notes=hair_or_headwear_notes,
            social_links=social_links,
            require_headwear=bool(hat_colors),
            allowed_headwear_colors=hat_colors,
            require_eyewear=bool(eyewear_style),
            eyewear_style=eyewear_style,
            has_jawline_beard=jawline_beard,
            facial_hair_notes=eff_beard_notes,
            full_face_centroid_npy=cent_p,
            lower_face_signature_json=sig_p,
            wardrobe_looks=[
                WardrobeLook(
                    look_id="L1",
                    label="Primary Artist Look",
                    headwear=headwear_look,
                    eyewear=eyewear_style,
                    garments=wardrobe_notes or "authentic artist stage wardrobe",
                    jewelry="",
                    anchor_paths=photo_paths[:3],
                )
            ],
        )
        lora_meta = prepare_disentangled_lora_dataset(photo_paths, artist, str(pdir / "lora_dataset"))

        co_artist: Optional[ArtistProfile] = None
        eff_co_photos = list(co_photo_paths or [])
        if eff_co_photos or co_artist_name.strip():
            co_stage = (co_artist_name or "Featured Vocalist").strip()
            co_id = _slugify(co_stage)
            co_cent_p: Optional[str] = None
            co_sig_p: Optional[str] = None
            if eff_co_photos:
                try:
                    co_cent_p, co_sig_p, _ = build_artist_vault(eff_co_photos, str(pdir / "vault_co"))
                except Exception:
                    co_cent_p, co_sig_p = None, None
            co_artist = ArtistProfile(
                artist_id=co_id,
                stage_name=co_stage,
                trigger_token=f"{co_id}person",
                genre=genre,
                culture_and_era=culture_and_era,
                vocal_delivery=vocal_delivery or "melodic_and_rhythmic",
                wardrobe_notes=co_artist_wardrobe,
                full_face_centroid_npy=co_cent_p,
                lower_face_signature_json=co_sig_p,
                wardrobe_looks=[
                    WardrobeLook(
                        look_id="CO1",
                        label="Featured Vocalist Look",
                        garments=co_artist_wardrobe or "featured vocalist stage styling",
                        anchor_paths=eff_co_photos[:3],
                    )
                ],
            )

        st["stage"] = f"Planning zero-drift beat cuts and {genre or 'custom'} storyboard"
        st["progress"] = 62
        _persist_job_state(job_id, st)
        accents_out: List[BeatEvent] = []
        bpm, total_frames, total_dur, shots = build_beat_locked_timeline(
            master_audio_path=str(audio_path),
            dry_vocal_path=stems["lead_dry"],
            words=words,
            artist=artist,
            song_title=song_title,
            creative_brief=creative_brief,
            genre=genre,
            culture_and_era=culture_and_era,
            film_look=film_look,
            cast_mode=cast_mode,
            co_artist=co_artist,
            choreography_mode=choreography_mode,
            choreography_video_path=choreography_video_path,
            vibe_driver_video_path=vibe_driver_video_path,
            out_accents=accents_out,
            drums_path=stems.get("drums") or None,
            bass_path=stems.get("bass") or None,
            fps=25,
        )
        reels = select_peak_social_reels(shots, fps=25, count=4)
        manifest = ProjectManifest(
            project_id=project_id,
            song_title=song_title,
            produced_by=produced_by,
            genre=genre,
            culture_and_era=culture_and_era,
            film_look=film_look,
            creative_brief=creative_brief,
            cast_mode=cast_mode,
            choreography_mode=choreography_mode,
            choreography_video_path=choreography_video_path,
            vibe_driver_video_path=vibe_driver_video_path,
            beat_reactive_fx=beat_reactive_fx,
            burn_kinetic_lyrics=burn_kinetic_lyrics,
            is_hook_preview=(run_mode == "hook_preview"),
            fps=25,
            total_frames=total_frames,
            total_duration_sec=total_dur,
            master_audio_path=str(audio_path),
            stems=stems,
            artist=artist,
            co_artist=co_artist,
            beat_events=accents_out,
            shots=shots,
            reels=reels,
        )
        if run_mode == "hook_preview":
            _slice_shots_to_chorus_hook(manifest, target_sec=15.0)

        mpath = pdir / "manifest.json"
        mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        worker_url = os.environ.get("BARLOCK_GPU_WORKER_URL", "").strip().rstrip("/")
        worker_key = os.environ.get("BARLOCK_WORKER_KEY", "").strip()
        if not worker_url:
            vtx_job = _dispatch_vertex_serverless_gpu(
                job_id=job_id,
                project_id=project_id,
                pdir=pdir,
                manifest=manifest,
                is_hook_preview=manifest.is_hook_preview,
            )
            mode_lbl = "15s Chorus Hook Preview" if manifest.is_hook_preview else "Full 1080p Master"
            if vtx_job:
                st["status"] = "rendering_cloud_gpu"
                st["progress"] = 74
                st["vertex_job"] = vtx_job
                st["stage"] = (
                    f"Dispatched {len(manifest.shots)} beat-snapped cuts ({bpm} BPM, {mode_lbl}) to dedicated A100 Cloud GPU."
                )
            else:
                st["status"] = "planned_awaiting_gpu"
                st["progress"] = 72
                st["stage"] = (
                    f"Locked Artist Face Vault ({lora_meta['prepared_count']} photos) and planned "
                    f"{len(manifest.shots)} beat-snapped cuts ({bpm} BPM, {mode_lbl}). Queued for cloud GPU synthesis."
                )
            _persist_job_state(job_id, st)
            return

        headers = {"Content-Type": "application/json"}
        if worker_key:
            headers["Authorization"] = f"Bearer {worker_key}"

        st["stage"] = "Training FLUX.1-schnell Artist Character Model on GPU"
        st["progress"] = 74
        lora_imgs = []
        for item in lora_meta["items"]:  # type: ignore[union-attr]
            ip = Path(item["image"])
            lora_imgs.append(
                {
                    "filename": ip.name,
                    "jpg_b64": base64.b64encode(ip.read_bytes()).decode("ascii"),
                    "caption": item["caption"],
                }
            )
        with httpx.Client(timeout=900.0) as client:
            lr_resp = client.post(
                f"{worker_url}/v1/train-flux-lora",
                headers=headers,
                json={"artist_id": aid, "images": lora_imgs, "steps": 200, "rank": 16},
            )
            lr_resp.raise_for_status()
            lora_name = lr_resp.json()["lora_name"]

        cent_b64 = base64.b64encode(Path(cent_p).read_bytes()).decode("ascii")
        sig_obj = json.loads(Path(sig_p).read_text(encoding="utf-8"))
        anc_b64 = base64.b64encode(Path(photo_paths[0]).read_bytes()).decode("ascii")

        kf_dir = pdir / "keyframes"
        kf_dir.mkdir(parents=True, exist_ok=True)
        for idx, shot in enumerate(manifest.shots, 1):
            st["stage"] = f"Generating 3-Gate verified starting frame #{idx}/{len(manifest.shots)}"
            st["progress"] = 75 + int(9 * idx / max(1, len(manifest.shots)))
            with httpx.Client(timeout=300.0) as client:
                kresp = client.post(
                    f"{worker_url}/v1/generate-keyframe",
                    headers=headers,
                    json={
                        "artist": manifest.artist.model_dump(),
                        "shot": shot.model_dump(),
                        "centroid_npy_b64": cent_b64,
                        "lower_sig_json": sig_obj,
                        "anchor_jpg_b64": anc_b64,
                        "lora_name": lora_name,
                    },
                )
                kresp.raise_for_status()
                kf_p = kf_dir / f"{shot.shot_id}.jpg"
                kf_p.write_bytes(base64.b64decode(kresp.json()["keyframe_jpg_b64"]))
                shot.keyframe_path = str(kf_p)

        inspector = ClipQualityInspector(manifest.artist, co_artist=manifest.co_artist)
        orch = SelfHealingRenderOrchestrator(
            artist=manifest.artist,
            inspector=inspector,
            dry_vocal_16k_path=stems["lead_dry"],
            remote_worker_url=worker_url,
            remote_api_key=worker_key or None,
            co_artist=manifest.co_artist,
            choreography_video_path=manifest.choreography_video_path,
            vibe_driver_video_path=manifest.vibe_driver_video_path,
            song_bpm=bpm,
        )
        clips_dir = pdir / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)
        for idx, shot in enumerate(manifest.shots, 1):
            st["stage"] = f"Rendering & 3-Gate scoring clip #{idx}/{len(manifest.shots)} ({shot.shot_id})"
            st["progress"] = 84 + int(13 * idx / max(1, len(manifest.shots)))
            _persist_job_state(job_id, st)
            _, qa = orch.render_and_verify_shot(shot, str(clips_dir / f"{shot.shot_id}.mp4"))
            manifest.qa_report[shot.shot_id] = qa
            mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        st["stage"] = "Color grading film look, building 9:16 reels, Spotify Canvas, XML & dashboard"
        st["progress"] = 98
        _persist_job_state(job_id, st)
        outputs = assemble_project_deliverables(manifest, str(pdir / "out"))
        st["status"] = "completed"
        st["progress"] = 100
        st["stage"] = (
            "15s Chorus Hook Preview ready! Get Full 1080p Track ($19) below."
            if manifest.is_hook_preview
            else "Complete! Master video, 4 vertical reels, Spotify Canvas, XML, and review board ready."
        )
        st["outputs"] = outputs
        _persist_job_state(job_id, st)
    except Exception as exc:
        st["status"] = "failed"
        st["stage"] = f"Production error: {str(exc)[:240]}"
        _persist_job_state(job_id, st)


@app.post("/v1/projects/upload")
async def upload_new_project(
    song_file: Optional[UploadFile] = File(None),
    artist_photos: Optional[List[UploadFile]] = File(None),
    co_artist_photos: Optional[List[UploadFile]] = File(None),
    choreography_video: Optional[UploadFile] = File(None),
    vibe_video: Optional[UploadFile] = File(None),
    social_links: str = Form(""),
    stage_name: str = Form(""),
    co_artist_name: str = Form(""),
    co_artist_wardrobe: str = Form(""),
    choreography_mode: str = Form("none"),
    cast_mode: str = Form("auto"),
    beat_reactive_fx: bool = Form(True),
    song_title: str = Form(""),
    produced_by: str = Form(""),
    customer_email: str = Form(""),
    paid_session_id: str = Form(""),
    genre: str = Form(""),
    culture_and_era: str = Form(""),
    film_look: str = Form("kodak_35mm"),
    vocal_delivery: str = Form("melodic_and_rhythmic"),
    wardrobe_notes: str = Form(""),
    hair_or_headwear_notes: str = Form(""),
    hat_colors: str = Form(""),
    eyewear_style: str = Form(""),
    jawline_beard: bool = Form(False),
    facial_hair_notes: str = Form(""),
    burn_kinetic_lyrics: bool = Form(False),
    creative_brief: str = Form(""),
    run_mode: str = Form("full_master"),
) -> JSONResponse:
    # Enforce live Stripe pass gate on public Cloud Run deployments for full-length unwatermarked 1080p renders
    if run_mode == "full_master" and os.environ.get("BARLOCK_REQUIRE_PAYMENT_FOR_FULL", "0") == "1":
        if not _consume_paid_credit(customer_email, paid_session_id):
            checkout_url = _build_checkout_link("single-track", customer_email=customer_email)
            return JSONResponse(
                status_code=402,
                content={
                    "ok": False,
                    "payment_required": True,
                    "checkout_url": checkout_url,
                    "detail": (
                        "A Single Track Pass ($19) or Studio Plan is required for full-length unwatermarked 1080p renders. "
                        "Run the Free 15s Chorus Hook Preview first or complete checkout now."
                    ),
                },
            )

    temp_slug = f"{_slugify(stage_name or 'artist')}_{_slugify(song_title or 'track')}_{int(time.time()) % 10000}"
    pdir = PROJECTS_ROOT / temp_slug
    in_dir = pdir / "inputs"
    ph_dir = in_dir / "photos"
    ph_dir.mkdir(parents=True, exist_ok=True)

    social_info: Dict[str, object] = {"urls": [], "saved_photos": [], "saved_audio_path": "", "style_hints": []}
    if social_links.strip():
        social_info = ingest_social_and_music_links(social_links, download_dir=str(in_dir), allow_network=True)

    eff_stage = (stage_name or str(social_info.get("stage_name") or "") or "Artist").strip()
    eff_title = (song_title or str(social_info.get("song_title") or "") or "Untitled Single").strip()

    audio_path: Optional[Path] = None
    if song_file and song_file.filename:
        ext = Path(song_file.filename).suffix.lower() or ".mp3"
        audio_path = in_dir / f"master{ext}"
        audio_path.write_bytes(await song_file.read())
    elif social_info.get("saved_audio_path"):
        audio_path = Path(str(social_info["saved_audio_path"]))

    if audio_path is None or not audio_path.exists():
        raise HTTPException(
            status_code=400,
            detail="Upload a master audio file (.mp3/.wav/.m4a/.flac) or paste a public Suno/direct audio link.",
        )

    saved_photos: List[str] = []
    if artist_photos:
        for idx, up in enumerate(artist_photos, 1):
            if not up or not up.filename:
                continue
            raw_b = await up.read()
            if not raw_b:
                continue
            pext = Path(up.filename).suffix.lower() or ".jpg"
            pp = ph_dir / f"ref_{idx:02d}{pext}"
            pp.write_bytes(raw_b)
            saved_photos.append(str(pp))

    for sp in social_info.get("saved_photos", []):  # type: ignore[union-attr]
        if Path(str(sp)).exists():
            saved_photos.append(str(sp))

    if len(saved_photos) < 1:
        raise HTTPException(
            status_code=400,
            detail="Upload at least 1 clear artist photo (or paste a public social/music link with a visible portrait).",
        )

    saved_co_photos: List[str] = []
    if co_artist_photos:
        co_dir = in_dir / "co_photos"
        co_dir.mkdir(parents=True, exist_ok=True)
        for idx, up in enumerate(co_artist_photos, 1):
            if not up or not up.filename:
                continue
            raw_b = await up.read()
            if not raw_b:
                continue
            pext = Path(up.filename).suffix.lower() or ".jpg"
            cp = co_dir / f"co_{idx:02d}{pext}"
            cp.write_bytes(raw_b)
            saved_co_photos.append(str(cp))

    saved_choreo_video = ""
    if choreography_video and choreography_video.filename:
        raw_v = await choreography_video.read()
        if raw_v:
            vext = Path(choreography_video.filename).suffix.lower() or ".mp4"
            vp = in_dir / f"dance_driver{vext}"
            vp.write_bytes(raw_v)
            saved_choreo_video = str(vp)

    saved_vibe_video = ""
    if vibe_video and vibe_video.filename:
        raw_vb = await vibe_video.read()
        if raw_vb:
            vb_ext = Path(vibe_video.filename).suffix.lower() or ".webm"
            vbp = in_dir / f"vibe_driver{vb_ext}"
            vbp.write_bytes(raw_vb)
            saved_vibe_video = str(vbp)

    if customer_email and "@" in customer_email:
        try:
            _forward_crm_lead(
                LeadPayload(
                    name=eff_stage,
                    email=customer_email.strip(),
                    artist_or_label=social_links.strip()[:120],
                    tier_interest="hook-preview" if run_mode == "hook_preview" else "paid-full-master",
                    notes=f"Song: {eff_title} | Genre: {genre} | Look: {film_look} | Brief: {creative_brief[:120]}",
                    utm_source="barlock_studio",
                    utm_medium="upload_form",
                    utm_campaign=run_mode,
                )
            )
        except Exception:
            pass

    hints = " ".join(social_info.get("style_hints", []))  # type: ignore[arg-type]
    eff_brief = _clean_text(f"{creative_brief} {hints}".strip())
    parsed_hats = [c.strip().lower() for c in hat_colors.split(",") if c.strip()]
    job_id = uuid.uuid4().hex[:12]
    JOBS_STATE[job_id] = {
        "job_id": job_id,
        "project_id": temp_slug,
        "run_mode": run_mode,
        "status": "running",
        "progress": 4,
        "stage": f"Ingested track & {len(saved_photos)} artist photo(s) for {eff_stage}",
    }
    _persist_job_state(job_id, JOBS_STATE[job_id])

    th = threading.Thread(
        target=_run_studio_upload_pipeline,
        args=(
            job_id,
            temp_slug,
            pdir,
            audio_path,
            saved_photos,
            eff_stage,
            eff_title,
            produced_by.strip(),
            genre.strip(),
            culture_and_era.strip(),
            film_look.strip() or "kodak_35mm",
            vocal_delivery.strip() or "melodic_and_rhythmic",
            wardrobe_notes.strip(),
            hair_or_headwear_notes.strip(),
            parsed_hats,
            eyewear_style.strip(),
            jawline_beard,
            facial_hair_notes.strip(),
            burn_kinetic_lyrics,
            list(social_info.get("urls", [])),  # type: ignore[arg-type]
            eff_brief,
            run_mode,
            choreography_mode.strip() or "none",
            saved_choreo_video,
            saved_vibe_video,
            cast_mode.strip() or "auto",
            beat_reactive_fx,
            co_artist_name.strip(),
            co_artist_wardrobe.strip(),
            saved_co_photos,
        ),
        daemon=True,
    )
    th.start()
    return JSONResponse(
        status_code=200,
        content={
            "ok": True,
            "job_id": job_id,
            "project_id": temp_slug,
            "stage_name": eff_stage,
            "co_artist_name": co_artist_name.strip(),
            "choreography_mode": choreography_mode.strip() or "none",
            "song_title": eff_title,
            "photo_count": len(saved_photos),
            "co_photo_count": len(saved_co_photos),
            "run_mode": run_mode,
        },
    )


@app.post("/v1/crm/lead")
def submit_lead(lead: LeadPayload) -> dict:
    if "@" not in lead.email or "." not in lead.email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Valid email address required")
    try:
        crm_res = _forward_crm_lead(lead)
        return {"ok": True, "crm": crm_res}
    except Exception as exc:
        return {"ok": True, "queued_offline": True, "note": str(exc)[:160]}


@app.post("/v1/billing/checkout")
def create_checkout_session(body: CheckoutPayload) -> dict:
    tier_cfg = PRICING_TIERS.get(body.tier)
    if not tier_cfg:
        raise HTTPException(status_code=400, detail=f"Unknown tier: {body.tier}")

    stripe_key = os.environ.get("STRIPE_SECRET_KEY", "").strip()
    if not stripe_key:
        plink = _build_checkout_link(
            body.tier,
            customer_email=body.customer_email or "",
            project_id=body.project_id or "",
        )
        return {
            "ok": True,
            "mode": "stripe_payment_link",
            "tier": body.tier,
            "checkout_url": plink,
        }

    is_sub = tier_cfg["mode"] == "subscription"
    origin = body.origin_url.rstrip("/")
    proj_q = f"&project={urllib.parse.quote(body.project_id)}" if body.project_id else ""
    form: Dict[str, str] = {
        "mode": str(tier_cfg["mode"]),
        "success_url": f"{origin}/?paid=1&tier={urllib.parse.quote(body.tier)}{proj_q}&session_id={{CHECKOUT_SESSION_ID}}",
        "cancel_url": f"{origin}/?canceled=1&tier={urllib.parse.quote(body.tier)}{proj_q}",
        "line_items[0][quantity]": "1",
        "line_items[0][price_data][currency]": "usd",
        "line_items[0][price_data][unit_amount]": str(tier_cfg["amount_cents"]),
        "line_items[0][price_data][product_data][name]": str(tier_cfg["label"]),
        "metadata[app]": "barlock",
        "metadata[tier]": body.tier,
        "metadata[credits]": str(tier_cfg.get("credits", 1)),
    }
    if body.customer_email:
        form["customer_email"] = body.customer_email.strip()
    if is_sub:
        form["line_items[0][price_data][recurring][interval]"] = "month"

    encoded = urllib.parse.urlencode(form).encode("utf-8")
    req = urllib.request.Request(
        "https://api.stripe.com/v1/checkout/sessions",
        data=encoded,
        headers={"Authorization": f"Bearer {stripe_key}", "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as sresp:
        sjson = json.loads(sresp.read().decode("utf-8"))
        return {"ok": True, "checkout_url": sjson.get("url", "")}


@app.get("/v1/projects/{project_id}")
def get_project_manifest(project_id: str) -> dict:
    mpath = PROJECTS_ROOT / project_id / "manifest.json"
    if not mpath.exists():
        raise HTTPException(status_code=404, detail="Project manifest not found")
    manifest = ProjectManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
    state_p = PROJECTS_ROOT / project_id / "review_state.json"
    decisions = json.loads(state_p.read_text(encoding="utf-8")).get("decisions", {}) if state_p.exists() else {}
    return {"ok": True, "manifest": manifest.model_dump(), "decisions": decisions}


@app.post("/v1/projects/{project_id}/review")
def save_project_review(project_id: str, payload: ReviewDecisionsPayload) -> dict:
    pdir = PROJECTS_ROOT / project_id
    pdir.mkdir(parents=True, exist_ok=True)
    state_p = pdir / "review_state.json"
    state_p.write_text(json.dumps({"decisions": payload.decisions}, indent=2), encoding="utf-8")
    return {"ok": True, "saved_count": len(payload.decisions)}


@app.post("/v1/projects/{project_id}/regenerate-denied")
def regenerate_denied_clips(project_id: str) -> dict:
    pdir = PROJECTS_ROOT / project_id
    mpath = pdir / "manifest.json"
    state_p = pdir / "review_state.json"
    if not mpath.exists():
        raise HTTPException(status_code=404, detail="Project manifest not found")

    manifest = ProjectManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
    decisions: Dict[str, str] = json.loads(state_p.read_text(encoding="utf-8")).get("decisions", {}) if state_p.exists() else {}
    denied_positions = {int(k) for k, v in decisions.items() if v == "denied"}
    if not denied_positions:
        return {"ok": True, "regenerated": [], "message": "No denied clips selected."}

    worker_url = os.environ.get("BARLOCK_GPU_WORKER_URL", "").strip()
    if not worker_url:
        raise HTTPException(status_code=503, detail="Set BARLOCK_GPU_WORKER_URL to dispatch GPU re-renders.")

    inspector = ClipQualityInspector(manifest.artist, co_artist=manifest.co_artist)
    orch = SelfHealingRenderOrchestrator(
        artist=manifest.artist,
        inspector=inspector,
        dry_vocal_16k_path=manifest.stems["lead_dry"],
        remote_worker_url=worker_url,
        remote_api_key=os.environ.get("BARLOCK_WORKER_KEY", "").strip() or None,
        co_artist=manifest.co_artist,
        choreography_video_path=manifest.choreography_video_path,
    )

    healed: List[int] = []
    for shot in manifest.shots:
        if shot.position in denied_positions:
            out_mp4 = str(pdir / "clips" / f"{shot.shot_id}.mp4")
            _, qa = orch.render_and_verify_shot(shot, out_mp4)
            manifest.qa_report[shot.shot_id] = qa
            decisions[str(shot.position)] = "approved" if qa.passed else "denied"
            healed.append(shot.position)

    mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    state_p.write_text(json.dumps({"decisions": decisions}, indent=2), encoding="utf-8")
    outputs = assemble_project_deliverables(manifest, str(pdir / "out"), only_positions=set(healed))
    return {"ok": True, "regenerated": healed, "outputs": outputs}


@app.get("/")
def index_page() -> HTMLResponse:
    idx = WEB_ROOT / "index.html"
    if idx.exists():
        return HTMLResponse(idx.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>BarLock Studio API Online</h1>")


@app.get("/projects/{project_id}/{subpath:path}")
@app.get("/media/{project_id}/{subpath:path}")
def stream_project_media(project_id: str, subpath: str, request: Request):
    base = (PROJECTS_ROOT / project_id).resolve()
    fp = (base / subpath).resolve()
    if not str(fp).startswith(str(base)):
        raise HTTPException(status_code=404, detail="Media file not found")

    if not fp.is_file():
        bkt = os.environ.get("BARLOCK_GCS_BUCKET", "").strip()
        if bkt:
            try:
                from google.cloud import storage

                blob = storage.Client().bucket(bkt).blob(f"projects/{project_id}/{subpath}")
                if blob.exists():
                    fp.parent.mkdir(parents=True, exist_ok=True)
                    blob.download_to_filename(str(fp))
            except Exception:
                pass
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")

    rng = request.headers.get("range")
    fsize = fp.stat().st_size
    if rng and fp.suffix.lower() == ".mp4":
        m = re.match(r"bytes=(\d+)-(\d*)", rng)
        if m:
            start = int(m.group(1))
            end = min(int(m.group(2)) if m.group(2) else fsize - 1, fsize - 1)
            length = max(0, end - start + 1)

            def iter_slice():
                with open(fp, "rb") as f:
                    f.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = f.read(min(262144, rem))
                        if not chunk:
                            break
                        yield chunk
                        rem -= len(chunk)

            headers = {
                "Accept-Ranges": "bytes",
                "Content-Range": f"bytes {start}-{end}/{fsize}",
                "Content-Length": str(length),
            }
            return StreamingResponse(iter_slice(), status_code=206, media_type="video/mp4", headers=headers)

    return FileResponse(fp)
