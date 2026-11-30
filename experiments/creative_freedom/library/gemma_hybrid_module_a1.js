/**
 * Principal Graphics & Animation Engineer - Modular Scene Implementation
 * Scene: The Sentinel's Guidance
 * Duration: 10.0s | Resolution: 1920x1080
 */

export function renderCustomScene(ctx, t, dur, api) {
  const { W, H, lerp, clamp, ease, drawRadialGlow } = api;
  const progress = t / dur; // 0.0 to 1.0

  // Camera movement: Tilt up from stream level to starry sky
  // 0s-4s: Low angle (stream/owl focus) | 4s-10s: Tilting up
  const cameraTilt = ease('easeInOutQuad', clamp(progress - 0.4, 0, 1)) * 0.3;
  const cameraYOffset = ease('easeInOutQuad', clamp(progress - 0.4, 0, 1)) * (H * 0.5);

  ctx.save();
  // Apply global camera tilt/pan simulation via transform
  ctx.translate(W / 2, H / 2);
  ctx.rotate(-cameraTilt);
  ctx.translate(-W / 2, -H / 2 + cameraYOffset);

  // 1. Background: Starry Sky & Mist (Deepest Layer)
  drawStarrySky(ctx, W, H, progress);

  // 2. Parallax Forest Layers
  drawParallaxForest(ctx, W, H, progress, 0.2); // Far trees
  drawParallaxForest(ctx, W, H, progress, 0.5); // Mid trees

  // 3. The Stream (Reflective Surface)
  drawReflectingStream(ctx, W, H, t, progress);

  // 4. The Protagonist: Mossy Stone Owl
  const owlPos = { x: W * 0.4, y: H * 0.7 };
  drawMossyStoneOwl(ctx, owlPos, progress);

  // 5. The Lantern (Dynamic Light Source)
  // Path: Floats down stream (0-5s), then rises with owl's wings (5-10s)
  const lanternPath = getLanternPath(W, H, progress);
  drawFireflyLantern(ctx, lanternPos(lanternPath, progress), progress);

  // 6. Atmospheric Effects: Mist & Firefly Trails
  drawMistAndFireflies(ctx, W, H, t, progress, lanternPath);

  ctx.restore();
}

function drawStarrySky(ctx, W, H, progress) {
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, '#02040a');
  grad.addColorStop(1, '#0f172a');
  ctx.fillStyle = grad;
  ctx.fillRect(0, -H, W, H * 2);

  // Twinkling stars
  ctx.fillStyle = "white";
  for (let i = 0; i < 150; i++) {
    const x = (Math.sin(i * 123.4) * 0.5 + 0.5) * W;
    const y = (Math.cos(i * 567.8) * 0.5 + 0.5) * H;
    const twinkle = Math.abs(Math.sin(Date.now() * 0.001 + i));
    if (twinkle > 0.3) {
      ctx.globalAlpha = twinkle;
      ctx.beginPath();
      ctx.arc(x, y, 0.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1.0;
}

function drawParallaxForest(ctx, W, H, progress, depth) {
  const offset = (progress * W * depth) % W;
  ctx.fillStyle = `rgba(10, 20, 30, ${depth})`;
  
  for (let i = -1; i < 3; i++) {
    const x = (i * W / depth) - offset;
    // Procedural silhouette trees
    ctx.beginPath();
    ctx.moveTo(x, H);
    ctx.lineTo(x + 50, H - 400 * depth);
    ctx.lineTo(x + 100, H);
    ctx.fill();
  }
}

function drawReflectingStream(ctx, W, H, t, progress) {
  const streamY = H * 0.85;
  const grad = ctx.createLinearGradient(0, streamY, 0, H);
  grad.addColorStop(0, '#1e293b');
  grad.addColorStop(1, '#0f172a');
  ctx.fillStyle = grad;
  ctx.fillRect(0, streamY, W, H - streamY);

  // Sine-wave water reflections
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
  ctx.lineWidth = 2;
  for (let i = 0; i < 5; i++) {
    ctx.beginPath();
    const yOffset = streamY + (i * 30);
    for (let x = 0; x <= W; x += 20) {
      const wave = Math.sin(x * 0.01 + t * 0.005 + i) * 5;
      ctx.lineTo(x, yOffset + wave);
    }
    ctx.stroke();
  }
}

function drawMossyStoneOwl(ctx, pos, progress) {
  const { x, y } = pos;
  // Owl wakes up at progress 0.4
  const wakeProgress = Math.max(0, (progress - 0.4) / 0.3); // 0 to 1 over 3s
  const wingSpread = wakeProgress * 1.2;

  ctx.save();
  ctx.translate(x, y);

  // Body: Stone texture via speckles
  ctx.fillStyle = '#475569';
  ctx.beginPath();
  ctx.ellipse(0, 0, 50, 70, 0, 0, Math.PI * 2);
  ctx.fill();

  // Mossy speckles
  ctx.fillStyle = '#3f6212';
  for (let i = 0; i < 20; i++) {
    const sx = Math.sin(i) * 40;
    const sy = Math.cos(i * 1.5) * 60;
    ctx.beginPath();
    ctx.arc(sx, sy, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Wings: Multi-feather Bezier curves
  ctx.fillStyle = '#334155';
  [ -1, 1 ].forEach(side => {
    ctx.save();
    ctx.scale(side, 1);
    ctx.beginPath();
    ctx.moveTo(20, 0);
    // Dynamic wing shape based on wakeProgress
    const wingTipX = 80 + (wingSpread * 40);
    const wingTipY = -50 - (wingSpread * 60);
    ctx.bezierCurveTo(40, -20, wingTipX, -40, wingTipX, wingTipY);
    ctx.bezierCurveTo(wingTipX - 20, wingTipY + 20, 30, 40, 20, 20);
    ctx.fill();
    ctx.restore();
  });

  // Eyes: Glowing
  const eyeGlow = wakeProgress > 0.5 ? 1 : 0;
  ctx.fillStyle = '#fbbf24';
  ctx.beginPath(); ctx.arc(-15, -30, 6, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(15, -30, 6, 0, Math.PI * 2); ctx.fill();
  if (eyeGlow > 0) {
    ctx.shadowBlur = 15;
    ctx.shadowColor = '#fbbf24';
    ctx.beginPath(); ctx.arc(-15, -30, 8, 0, Math.PI * 2); ctx.fill();
    ctx.beginPath(); ctx.arc(15, -30, 8, 0, Math.PI * 2); ctx.fill();
  }

  ctx.restore();
}

function drawFireflyLantern(ctx, pos, progress) {
  const { x, y } = pos;
  // Dynamic surface lighting cast on owl/stream (simulated via global composite)
  ctx.save();
  ctx.globalCompositeOperation = 'screen';
  // Light cast onto environment
  const lightGrad = ctx.createRadialGradient(x, y, 0, x, y, 300);
  lightGrad.addColorStop(0, 'rgba(253, 224, 71, 0.3)');
  lightGrad.addColorStop(1, 'rgba(253, 224, 71, 0)');
  ctx.fillStyle = lightGrad;
  ctx.fillRect(x - 300, y - 300, 600, 600);
  ctx.restore();

  // The Lantern itself
  ctx.save();
  ctx.translate(x, y);
  ctx.shadowBlur = 20;
  ctx.shadowColor = '#fde047';
  ctx.fillStyle = '#fef08a';
  ctx.beginPath();
  ctx.arc(0, 0, 12, 0, Math.PI * 2);
  ctx.fill();
  // Lantern structure
  ctx.strokeStyle = '#451a03';
  ctx.lineWidth = 2;
  ctx.strokeRect(-14, -14, 28, 28);
  ctx.restore();
}

function getLanternPath(W, H, progress) {
  if (progress < 0.5) {
    // Floating down stream: Sine wave movement horizontally
    return {
      x: W * 0.3 + Math.sin(progress * 10) * 50,
      y: H * 0.6 + progress * (H * 0.25) // Moves from top to stream level
    };
  } else {
    // Rising upward: Linear ascent
    const riseProgress = (progress - 0.5) / 0.5;
    return {
      x: W * 0.5 + Math.sin(riseProgress * 5) * 20,
      y: H * 0.85 - riseProgress * (H * 0.7) // Moves from stream to sky
    };
  }
}

function lanternPos(path, progress) { return path; }

function drawMistAndFireflies(ctx, W, H, t, progress, lanternPath) {
  // Mist layers
  ctx.fillStyle = 'rgba(255, 255, 255, 0.03)';
  for (let i = 0; i < 3; i++) {
    const drift = (t * 0.01 + i * 100) % W;
    ctx.beginPath();
    ctx.ellipse(drift, H * 0.8, 400, 150, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Firefly trails (following lantern)
  if (progress > 0.5) {
    ctx.strokeStyle = 'rgba(253, 224, 71, 0.4)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(lanternPath.x, lanternPath.y);
    // Draw a short trail behind
    ctx.lineTo(lanternPath.x + 20, lanternPath.y + 20);
    ctx.stroke();
  }

  // Random fireflies
  for (let i = 0; i < 15; i++) {
    const fx = (Math.sin(i * 456) * 0.5 + 0.5) * W;
    const fy = (Math.cos(i * 789) * 0.5 + 0.5) * H;
    const flicker = Math.abs(Math.sin(t * 0.005 + i));
    if (flicker > 0.5) {
      ctx.fillStyle = '#fde047';
      ctx.beginPath();
      ctx.arc(fx, fy, 1.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}