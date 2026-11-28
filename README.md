# BarLock (`v0.5.0` | Apache 2.0)

Open-source chat-directed, beat-locked, and artist-locked vocal music video studio for every genre and culture by Jay Zilla Productions.

## Why Artists & Labels Choose BarLock Over Closed Music Video Apps

Closed apps (`Freebeat.ai`, `Hedra`, `OpenArt`, `Kling`, `Neural Frames`) fail independent artists and labels in five ways:
1. They paste blurry mouth boxes onto silent clips or start from stiff portrait cutouts, freezing the artist's torso and hands while dropping facial hair under sunglasses.
2. They force empty rooms because background crowds confuse single-box face detectors, and they cannot stage two singers side by side without swapping mouths.
3. They render isolated clips with mismatched white balance instead of unifying the entire song under one 35mm or 16mm film color grade with beat-reactive 808 camera impact.
4. They lack a song-wide Creative Director that interleaves expressive vocal bars with non-singing artist lifestyle motion, party cast, and moving-camera story cuts across R&B, Country, Latin, Afrobeats, Pop, Rock, Gospel, and Hip-Hop.
5. They burn paid credits on failed takes and force artists to re-roll entire sequences.

BarLock (`v0.5.0`) solves all five problems on 100% commercial-safe open-weight models (`Apache 2.0`, `MIT`, and `BSD`):

1. Conversational Creative Director & Social Link Intake (`Gemini` / `Ollama` + public `oEmbed`/`OpenGraph`) lets artists upload audio and photos or paste Spotify, YouTube, TikTok, Instagram, SoundCloud, or Suno links, then chat in plain English about their genre, culture, VIP party cast, wardrobe, dance choreography, or featured duet partner.
2. Five-stem dry solo vocal isolation (`BS-RoFormer`, `Mel-Band-RoFormer DeReverb`, and `Demucs-FT`) and 20ms mouth-sound alignment (`faster-whisper` and `torchaudio MMS_FA`) mark exact `M`, `B`, and `P` lip closures across the full song.
3. Two-Stage Cinema Body Motion & 512p Lip Sync (`Wan2.2-I2V-A14B` 27B MoE + `ByteDance/LatentSync-1.6` 512p + `dw-ll_ucoco_384.onnx` 133-point `AAPose` + `Wan2.2-Animate-14B`) generates active torso swagger, shoulder bounce, natural five-finger rap hand gestures, billowing background smoke, and steady cruising vehicle lights first as a pure cinema performance, then syncs the mouth and lower jaw at 512x512 resolution without stiffening the performer's body.
4. Dynamic Hit-Video Story Pacing & Dedicated 720p 24fps Action Engine (`Wan2.2-TI2V-5B` + `Wan2.2-I2V-A14B`) interleaves vocal hooks with non-singing artist lifestyle motion (walking toward tracking cameras, stepping out of cars, VIP lounges), crowd/co-star scenes, and sweeping B-roll.
5. Crowd-Safe Multi-Face Identity Lock & Multi-Singer Duet Mode (`YuNet` + `AuraFace-v1` target matching + `MeiGen-MultiTalk`) locks the artist's face, jawline beard, and headwear even inside packed club crowds, plus dual-locked `16:9` duet two-shots.
6. Neural 1080p super-resolution (`RealESRGAN_x2plus`), beat-reactive 808 & downbeat camera micro-punch and flash polish, unified master film grading (`35mm Kodak`, `16mm Vintage`, `Golden Hour`, `Neon Noir`, `Crisp 4K`), and serverless scale-to-zero multi-region A100 cloud GPU fulfillment.
7. Complete commercial release deliverables & SaaS conversion funnel: Free 15-second chorus hook preview, full `16:9` 1080p master, 4 face-centered `9:16` vertical shorts, 8-second `9:16` Spotify Canvas loop, Premiere Pro / DaVinci Resolve FCPXML timeline, Stripe checkout (`$19` Single, `$45` 3-Pack, `$39/mo` Indie Pro, `$149/mo` Label Roster), and unified CRM lead capture.

## Permissive Commercial License Stack

| Stage | Model / Library | License |
|---|---|---|
| Stem Isolation & De-Reverb | `audio-separator` (`BS-RoFormer`, `Mel-Band DeReverb`, `Demucs-FT`) | MIT |
| Transcription & 20ms Alignment | `faster-whisper` + `torchaudio.pipelines.MMS_FA` | MIT / BSD-2-Clause |
| Face Detection & Embeddings | `OpenCV YuNet` + `fal/AuraFace-v1` (`glintr100.onnx`) | MIT / Apache-2.0 |
| Character Training & Starting Frames | `unsloth/FLUX.1-schnell` + `peft` LoRA + `deeplabv3_resnet50` | Apache-2.0 / BSD-3-Clause |
| Vocal, Dance & Multi-Singer Video | `Wan-AI/Wan2.2-I2V-A14B` (27B MoE) + `ByteDance/LatentSync-1.6` (512p) + `Wan2.2-S2V-14B` + `Wan2.2-Animate-14B` + `MeiGen-MultiTalk` | Apache-2.0 |
| Neural Super-Resolution & Film Grade | `spandrel` + `RealESRGAN_x2plus.pth` + `FFmpeg` | MIT / BSD-3-Clause |

## Quickstart

```bash
pip install -e .[gpu]
barlock studio --host 127.0.0.1 --port 8795
```

### Command-Line Usage

```bash
# 1. Isolate dry lead vocal + run 20ms MMS_FA sound alignment
barlock analyze-song --audio master.mp3 --out projects/my_single

# 2. Lock 512-D AuraFace vault + train FLUX.1-schnell character model for any artist/genre
barlock ingest-artist --photos ./artist_photos --artist-id mayavance --name "Maya Vance" \
  --genre "R&B & Neo-Soul" --culture "90s Atlanta Soul Loft" --wardrobe "amber silk trench coat" \
  --train-flux-lora --out projects/my_single

# 3. Plan 0.000ms beat-locked timeline, culture-matched scenes, and 4 vertical reel windows
barlock plan-timeline --project-id my_single --song-title "MIDNIGHT RAIN" \
  --genre "R&B & Neo-Soul" --film-look kodak_35mm --burn-lyrics \
  --audio-analysis projects/my_single/audio_analysis.json \
  --artist-profile projects/my_single/artist_profile.json --out projects/my_single

# 4. Render & 3-Gate verify all cuts (locally on 24GB+ GPU or via BARLOCK_GPU_WORKER_URL)
barlock render --project projects/my_single/manifest.json

# 5. Assemble 16:9 Master, 4 Vertical Shorts, 8s Spotify Canvas, FCPXML Timeline & Review Board
barlock assemble --project projects/my_single/manifest.json --out projects/my_single/out
```
