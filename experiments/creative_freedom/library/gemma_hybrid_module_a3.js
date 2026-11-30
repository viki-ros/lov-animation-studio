```javascript
/**
 * Principal Graphics & Animation Engineer - Modular Scene Implementation
 * Scene: The Sentinel's Guidance (High-Fidelity Upgrade)
 * Focus: Multi-tone shading, Bezier feather articulation, and dynamic light interaction.
 */

export function renderCustomScene(ctx, t, dur, api) {
  const { W, H, lerp, clamp, ease, drawRadialGlow } = api;
  const progress = t / dur;

  // Camera movement: Dramatic tilt-up reveal
  // 0s-4s: Low angle focus | 4s-10s: Sweeping upward pan to stars
  const cameraRevealProgress = ease('easeInOutCubic', clamp((progress - 0.3) / 0.7, 0, 1));
  const cameraTilt = cameraRevealProgress * (Math.PI / 18); // ~10 degrees tilt
  const cameraYOffset = cameraRevealProgress * (H * 0.6);

  ctx.save();
  // Apply global transformation for the "tilt-up" effect
  ctx.translate(W / 2, H / 2);
  ctx.rotate(-cameraTilt);
  ctx.translate(-W / 2, -H / 2 + cameraYOffset);

  // 1. Background: Deep Starry Sky (Drawn first to be the furthest layer)
  drawStarrySky(ctx, W, H, progress);

  // 2. Parallax Forest Layers (Silhouettes with depth and rim lighting)
  drawParallaxForest(ctx, W, H, progress, 0.15, '#03060a', 1.2); // Far
  drawParallaxForest(ctx, W, H, progress, 0.4, '#070d1a', 1.0);  // Mid

  // 3. The Stream (Reflective surface with dynamic light interaction)
  const lanternPos = getLanternPath(W, H, progress);
  drawReflectingStream(ctx, W, H, t, lanternPos);

  // 4. The Protagonist: Articulated Mossy Stone Owl
  const owlPos = { x: W * 0.5, y: H * 0.72 };
  drawMossyStoneOwl(ctx, owlPos, progress, lanternPos);

  // 5. Atmospheric Effects: Mist & Firefly Trails (Rendered before lantern to allow glow overlap)
  drawMistAndFireflies(ctx, W, H, t, progress, lanternPos);

  // 6. The Lantern & Dynamic Lighting (Final light pass)
  drawFireflyLanternAndLight(ctx, lanternPos, progress);

  ctx.restore();
}

function drawStarrySky(ctx, W, H, progress) {
  const grad = ctx.createLinearGradient(0, -H * 2, 0, H * 2);
  grad.addColorStop(0, '#010308');
  grad.addColorStop(0.5, '#0a1428');
  grad.addColorStop(1, '#1a2a4a');
  ctx.fillStyle = grad;
  ctx.fillRect(-W * 2, -H * 2, W * 4, H * 4);

  // Twinkling stars with varying intensities and sizes
  for (let i = 0; i < 150; i++) {
    const seed = i * 137.5; // Golden angle-ish distribution
    const x = ((Math.sin(seed) * 0.5 + 0.5) * W * 2) - W;
    const y = ((Math.cos(seed * 0.8) * 0.5 + 0.5) * H * 2) - H;
    const twinkle = Math.abs(Math.sin(progress * 3 + seed));
    const alpha = lerp(0.1, 0.9, twinkle);
    ctx.fillStyle = `rgba(220, 240, 255, ${alpha})`;
    ctx.beginPath();
    ctx.arc(x, y, (twinkle > 0.8 ? 1.5 : 0.7), 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawParallaxForest(ctx, W, H, progress, speed, color, scale) {
  ctx.save();
  ctx.translate(W / 2, H / 2);
  const drift = (progress * W * speed) % (W * 2);
  ctx.translate(-drift + W/2, 0);

  ctx.fillStyle = color;
  for (let i = -1; i < 3; i++) {
    const xBase = i * W * 0.75;
    // Draw jagged tree silhouettes
    ctx.beginPath();
    ctx.moveTo(xBase, H);
    for (let j = 0; j < 10; j++) {
      const tx = xBase + (j * 100) * scale;
      const ty = H - (Math.sin(j * 0.5) * 200 + Math.cos(j * 0.3) * 100 + 400) * scale;
      ctx.lineTo(tx, ty);
    }
    ctx.lineTo(xBase + W * 0.75 * scale, H);
    ctx.fill();
  }
  ctx.restore();
}

function drawReflectingStream(ctx, W, H, t, lanternPos) {
  const streamY = H * 0.85;
  const streamH = H * 0.15;

  // Base water color
  const grad = ctx.createLinearGradient(0, streamY, 0, streamY + streamH);
  grad.addColorStop(0, '#0a1a2f');
  grad.addColorStop(1, '#050c17');
  ctx.fillStyle = grad;
  ctx.fillRect(0, streamY, W, streamH);

  // Procedural sine-wave reflections
  ctx.save();
  ctx.globalCompositeOperation = 'screen';
  for (let i = 0; i < 5; i++) {
    const waveOffset = t * 0.05 + i;
    ctx.beginPath();
    ctx.strokeStyle = `rgba(100, 200, 255, ${0.1 - i * 0.02})`;
    ctx.lineWidth = 2;
    for (let x = 0; x <= W; x += 20) {
      const y = streamY + (streamH * 0.5) + Math.sin(x * 0.01 + waveOffset) * 5;
      if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Lantern reflection on water
  const reflectAlpha = lerp(0.1, 0.4, Math.sin(t * 0.02));
  const reflectGrad = ctx.createRadialGradient(lanternPos.x, streamY + (streamY - lanternPos.y) * 0.5, 0, lanternPos.x, streamY + (streamY - lanternPos.y) * 0.5, 150);
  reflectGrad.addColorStop(0, `rgba(255, 200, 100, ${reflectAlpha})`);
  reflectGrad.addColorStop(1, 'rgba(255, 200, 100, 0)');
  ctx.fillStyle = reflectGrad;
  ctx.fillRect(0, streamY, W, streamH);
  ctx.restore();
}

function drawMossyStoneOwl(ctx, pos, progress, lanternPos) {
  const { x, y } = pos;
  const wingFlap = Math.sin(progress * Math.PI * 4) * 0.2;
  const distToLight = Math.hypot(x - lanternPos.x, y - lanternPos.y);
  const lightIntensity = clamp(1 - distToLight / 600, 0, 1);

  ctx.save();
  ctx.translate(x, y);

  // 1. Body (Stone Texture)
  const bodyGrad = ctx.createRadialGradient(-20, -20, 10, 0, 0, 80);
  bodyGrad.addColorStop(0, '#4a5568'); // Base stone
  bodyGrad.addColorStop(1, '#1a202c');
  ctx.fillStyle = bodyGrad;
  
  // Draw main oval body
  ctx.beginPath();
  ctx.ellipse(0, 0, 60, 80, 0, 0, Math.PI * 2);
  ctx.fill();

  // Mossy speckles (Procedural)
  ctx.fillStyle = '#2d4a22';
  for (let i = 0; i < 30; i++) {
    const mx = Math.sin(i * 54.3) * 50;
    const my = Math.cos(i * 23.1) * 70;
    ctx.beginPath();
    ctx.arc(mx, my, 3 + Math.sin(i) * 2, 0, Math.PI * 2);
    ctx.fill();
  }

  // Rim lighting from lantern
  if (lightIntensity > 0) {
    ctx.globalCompositeOperation = 'overlay';
    const rimGrad = ctx.createRadialGradient(lanternPos.x - x, lanternPos.y - y, 10, lanternPos.x - x, lanternPos.y - y, 300);
    rimGrad.addColorStop(0, `rgba(255, 200, 100, ${lightIntensity * 0.8})`);
    rimGrad.addColorStop(1, 'transparent');
    ctx.fillStyle = rimGrad;
    ctx.beginPath();
    ctx.ellipse(0, 0, 65, 85, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // 2. Articulated Wings (Bezier paths)
  const drawWing = (side) => {
    ctx.save();
    ctx.scale(side, 1);
    ctx.rotate(wingFlap * side);
    
    // Feather Layers
    for (let f = 0; f < 5; f++) {
      const featherY = -40 + (f * 25);
      const featherWidth = 70 - (f * 10);
      ctx.fillStyle = `rgba(60, 70, 80, ${0.8 - f * 0.1})`;
      ctx.beginPath();
      ctx.moveTo(0, featherY);
      // Bezier curve for organic feather shape
      ctx.bezierCurveTo(40, featherY - 20, 100, featherY + 20, 120, featherY + 60);
      ctx.lineTo(featherWidth, featherY + 30);
      ctx.closePath();
      ctx.fill();
      // Feather edge highlight
      ctx