```javascript
/**
 * Principal Graphics & Animation Engineer - Modular Scene Implementation
 * Scene: The Sentinel's Guidance (Upgraded)
 * Duration: 10.0s | Resolution: 1920x1080
 */

export function renderCustomScene(ctx, t, dur, api) {
  const { W, H, lerp, clamp, ease, drawRadialGlow } = api;
  const progress = t / dur;

  // Camera movement: Dramatic tilt-up reveal
  // 0s-4s: Low angle focus | 4s-10s: Sweeping upward pan to stars
  const cameraRevealProgress = ease('easeInOutCubic', clamp((progress - 0.4) / 0.6, 0, 1));
  const cameraTilt = cameraRevealProgress * 0.25;
  const cameraYOffset = cameraRevealProgress * (H * 0.7);

  ctx.save();
  // Apply global transformation for the "tilt-up" effect
  ctx.translate(W / 2, H / 2);
  ctx.rotate(-cameraTilt);
  ctx.translate(-W / 2, -H / 2 + cameraYOffset);

  // 1. Background: Deep Starry Sky (Drawn first to be the furthest layer)
  drawStarrySky(ctx, W, H, progress);

  // 2. Parallax Forest Layers (Silhouettes with depth)
  drawParallaxForest(ctx, W, H, progress, 0.15, '#050810'); // Far
  drawParallaxForest(ctx, W, H, progress, 0.4, '#0a1220');  // Mid

  // 3. The Stream (Reflective surface with dynamic light interaction)
  const lanternPos = getLanternPath(W, H, progress);
  drawReflectingStream(ctx, W, H, t, lanternPos);

  // 4. The Protagonist: Articulated Mossy Stone Owl
  const owlPos = { x: W * 0.45, y: H * 0.75 };
  drawMossyStoneOwl(ctx, owlPos, progress);

  // 5. The Lantern & Dynamic Lighting (Cast onto owl and stream)
  drawFireflyLanternAndLight(ctx, lanternPos, progress);

  // 6. Atmospheric Effects: Mist & Firefly Trails
  drawMistAndFireflies(ctx, W, H, t, progress, lanternPos);

  ctx.restore();
}

function drawStarrySky(ctx, W, H, progress) {
  const grad = ctx.createLinearGradient(0, -H, 0, H);
  grad.addColorStop(0, '#020408');
  grad.addColorStop(1, '#0f172a');
  ctx.fillStyle = grad;
  ctx.fillRect(-W, -H, W * 3, H * 3);

  // Twinkling stars with varying intensities
  for (let i = 0; i < 200; i++) {
    const x = (Math.sin(i * 123.4) * 0.5 + 0.5) * W;
    const y = (Math.cos(i * 567.8) * 0.5 + 0.5) * H;
    // Use a deterministic pseudo-random twinkle based on time and index
    const twinkle = Math.abs(Math.sin(progress * 2 + i * 0.5));
    const size = (twinkle > 0.7) ? 1.2 : 0.6;
    ctx.fillStyle = `rgba(255, 255, 255, ${lerp(0.1, 1, twinkle)})`;
    ctx.beginPath();