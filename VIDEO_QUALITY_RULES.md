# Music Video Production Rules

## Lessons From CHAMUCO vs What You Wanna Say
1. Never lock the camera off in prompts. What You Wanna Say failed because its shot prompts ordered every scene to stay waist-up, front-on, and motionless so a 2D mouth-paster would not slip. Camera movement, crowd motion, low angles, and natural turns come first.
2. Start from sharp, full-resolution character photos with consistent lighting, hats, and sunglasses. Never feed tiny 230-pixel dark party crops into video generation.
3. Never use low-resolution 2D mouth-box pasters or cartoon lip models on live-action human faces. Never shift cut times after vocal rendering without re-rendering those vocal clips to match the new start times.

## Lessons From Cash Money Test Reel
1. Separate live-action photography from stylized CGI. Fast 4-step image generators (`FLUX.1 schnell`) combined with frame-by-frame GAN sharpeners (`RealESRGAN`) produce glossy GTA-style plastic skin, melted car bodies, and shimmering tile glitches. Live-action videos require full-step photographic stills (`FLUX.1 dev`, `Imagen 4`, or `Nano Banana 2.1`) and clean Lanczos scaling with natural 35mm film grain.
2. Never paste a studio head cutout onto a differently lit scene. Studio head pasting leaves a visible halo around cheeks, jawlines, and sunglasses that distorts during video motion.
3. Enforce physical travel direction on vehicles. A car with front headlights pointed at the camera must move toward the lens while background scenery passes behind it. Front headlights moving away toward a distant skyline makes the car drive backwards.
4. Frame elbows and hands inside the shot for active rap gestures. Close chest crops with a giant hand jammed near the lens cut off the elbow, break arm tracking, and freeze the hand in place while the mouth moves. Use medium waist-up or three-quarter framing with full arm room so hands and shoulders move naturally with the beat.
5. Cut strictly on musical downbeats and breath gaps between phrases. Cutting in the middle of a spoken word resets the mouth to a closed still frame while the word is still playing on the track.
6. Feed live vocal audio to every shot where the artist appears during any spoken ad-lib or verse line. Never drop vocal audio on an artist shot just because most of that bar is instrumental.
7. Render vocal performance clips at higher native resolution (`1280x720`) and higher step counts (`16-20` steps) without GAN sharpening so teeth and lips stay crisp rather than slightly rubbery.
8. Block assembly when quality checks fail. Any clip that fails face likeness, motion, or lip-sync checks must be fixed before assembling a review cut.
