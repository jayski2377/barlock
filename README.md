# BarLock

BarLock is an open-source (Apache 2.0) music video production engine and director studio built for real recording artists, labels, and independent creators.

## Why BarLock Beats Closed Music Video Generators

1. Full-Frame Vocal-Driven Performance Synthesis (`Wan2.2-S2V-14B` + `InfiniteTalk`)
   Closed tools either generate a silent clip and paste a small blurry mouth square on top, or lose sync when reverb and ad-libs bleed into the vocal stem. BarLock isolates a bone-dry solo lead vocal first, maps 20ms syllable closures, and drives the entire upper body, jawbone, teeth, beard, and head nod directly from the voice in one pass.

2. Multi-Photo Artist Face Lock + Sunglasses-Safe Beard Verification (`AuraFace-v1` + LoRA)
   Passing a single reference photo per shot causes face drift after a few seconds and often drops facial hair when an artist wears dark sunglasses. BarLock builds a locked artist profile from 5 to 25 real photos, trains a dedicated character LoRA, and enforces both a full-face biometric match (`>= 0.78`) and a lower-face beard and jawline continuity check across start, middle, and end frames.

3. Musical-Accent Beat Director (`1.8s` to `3.6s` Snare and Downbeat Cuts, Zero Timing Drift)
   BarLock splits songs into Lead Dry Vocal, Backing Ad-Libs, Drums, Bass, and Instruments. Every camera cut snaps to an exact integer frame on a downbeat, snare backbeat, kick transient, or vocal onset with `0.000 ms` cumulative drift over full 5-minute records. Clean solo bars route to vocal performance synthesis; breath gaps, stacked ad-libs, and wide car or crowd shots route to cinema action cuts so no shot ever opens on awkward silence.

4. Three-Gate Automated Quality Inspector + Per-Clip Approval Studio
   Every generated shot must pass three automated gates (Biometric Face Lock, Beard and Headwear Continuity, and Lip-to-Vocal Aperture Correlation) before entering the timeline. Failed clips automatically re-render with a new seed and adjusted framing, so users never pay for broken takes. In the mobile-ready Studio UI, directors inspect numbered clips (`#1` to `#N`), play any cut inline with synced audio, and re-roll individual denied clip numbers in one click.

5. 100% Commercial-Safe Permissive Stack (Apache 2.0 / MIT / BSD)
   Every component in BarLock (`Wan2.2-S2V-14B`, `InfiniteTalk`, `AuraFace-v1`, `YuNet`, `Mel-Band-RoFormer`, `faster-whisper`, `FlashVSR`) uses a commercial-safe open license. Artists keep 100% ownership of their likeness, trained LoRA weights, and finished `16:9` and `9:16` masters.

## Quick Start

```bash
pip install -e .[cpu-audit]
# On a 24GB+ L4 / RTX 4090 / A100 GPU host:
pip install -e .[gpu]

barlock analyze-song --audio track.mp3 --out project/
barlock ingest-artist --photos ./ig_photos --name "@NT" --require-hat black,red --out project/
barlock plan-timeline --project project/manifest.json
barlock render --project project/manifest.json --worker cloudrun-l4
barlock inspect-qa --project project/manifest.json --auto-heal
barlock assemble --project project/manifest.json
barlock studio --project project/manifest.json --port 8795
```

## License

Apache License 2.0. Copyright 2026 Jay Zilla Productions.
