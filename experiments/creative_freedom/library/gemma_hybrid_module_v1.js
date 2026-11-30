/**
 * Principal Graphics & Animation Engineer - Modular Scene Module
 * Render Engine: 2D Canvas API Extension
 */

export function renderCustomScene(ctx, t, dur, api) {
  const { W, H, lerp, clamp, ease, drawRadialGlow } = api;
  const progress = t / dur; // 0.0 to 1.0

  // Camera Logic: Tilt up from forest floor to starry sky
  // Progress 0-0.4: Forest/Owl focus | 0.4-1.0: Sky transition
  const cameraTilt = ease(progress, 0, 0.4, 0, 1);
  const viewYOffset = lerp(0, -H * 0.7, cameraTilt);

  ctx.save();
  // Apply Camera Tilt/Pan
  ctx.translate(0, viewYOffset);

  // 1. Background: Starry Sky (appears as we tilt up)
  drawStarrySky(ctx, W, H, progress);

  // 2. Layered Parallax Forest & Stream
  drawParallaxForest(ctx, W, H, progress);
  drawReflectingStream(ctx, W, H, progress);

  // 3. The Protagonist: Mossy Stone Owl
  const owlPos = { x: W * 0.5, y: H * 0.7 };
  drawMossyStoneOwl(ctx, owlPos, progress);

  // 4. The Catalyst: Firefly Lantern
  // Path: Floats down stream (0-0.5), then guided up (0.5-1.0)
  const lanternPos = getLanternPath(W, H, progress);
  drawFireflyLantern(ctx, lanternPos, progress);

  // 5. Dynamic Lighting: Lantern cast onto Owl and Stream
  applyDynamicLighting(ctx, lanternPos, owlPos, progress);

  // 6. Atmosphere: Mist & Firefly Trails
  drawMistAndFireflies(ctx, W, H, progress);

  ctx.restore();
}

function drawStarrySky(ctx, W, H, progress) {
  const skyAlpha = ease(progress, 0, 0.4, 0, 1);
  const grad = ctx.createLinearGradient(0, -H, 0, H);
  grad.addColorStop(0, `rgba(5, 10, 25, ${skyAlpha})`);
  grad.addColorStop(1, `rgba(20, 30, 50, ${skyAlpha * 0.5})`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, -H * 2, W, H * 3);

  // Twinkling Stars
  ctx.fillStyle = `rgba(255, 255, 255, ${skyAlpha})`;
  for (let i = 0; i < 100; i++) {
    const x = (Math.sin(i * 123.4) * 0.5 + 0.5) * W;
    const y = (Math.cos(i * 567.8) * 0.5 + 0.5) * H - (H * 0.5);
    const twinkle = Math.sin(Date.now() * 0.002 + i) * 0.5 + 0.5;
    ctx.globalAlpha = twinkle * skyAlpha;
    ctx.beginPath();
    ctx.arc(x, y, 1, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1.0;
}

function drawParallaxForest(ctx, W, H, progress) {
  // Far background trees (darker, slower)
  const depthFactor = ease(progress, 0, 0.4, 1, 0.5);
  ctx.fillStyle = `rgba(10, 20, 10, ${depthFactor})`;
  for (let i = 0; i < 6; i++) {
    const x = (i * W / 5) - (progress * 50);
    drawTreeSilhouette(ctx, x, H * 0.8, 0.4 * depthFactor);
  }
}

function drawTreeSilhouette(ctx, x, y, scale) {
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(x - (50 * scale), y);
  ctx.lineTo(x, y - (300 * scale));
  ctx.lineTo(x + (50 * scale), y);
  ctx.fill();
}

function drawReflectingStream(ctx, W, H, progress) {
  const streamY = H * 0.85;
  const grad = ctx.createLinearGradient(0, streamY, 0, H);
  grad.addColorStop(0, '#1a3a4a');
  grad.addColorStop(1, '#0a1a2a');
  ctx.fillStyle = grad;
  ctx.fillRect(0, streamY, W, H - streamY);

  // Procedural Sine-wave Water Reflections
  ctx.strokeStyle = 'rgba(100, 200, 255, 0.2)';
  ctx.lineWidth = 2;
  for (let i = 0; i < 15; i++) {
    const yPos = streamY + (i * 15);
    const offset = Math.sin(progress * 20 + i) * 10;
    ctx.beginPath();
    ctx.moveTo(0, yPos);
    for (let x = 0; x < W; x += 40) {
      ctx.lineTo(x, yPos + Math.sin((x + offset) * 0.02) * 5);
    }
    ctx.stroke();
  }
}

function drawMossyStoneOwl(ctx, pos, progress) {
  const owlScale = 1.0;
  const wingSpread = ease(progress, 0, 0.4, 0, 1) * ease(progress, 0.6, 1, 0, 1);
  const isAwake = progress > 0.3;

  ctx.save();
  ctx.translate(pos.x, pos.y);

  // Body (Stone texture via speckles)
  ctx.fillStyle = '#555';
  ctx.beginPath();
  ctx.ellipse(0, 0, 60 * owlScale, 80 * owlScale, 0, 0, Math.PI * 2);
  ctx.fill();

  // Mossy Speckles
  ctx.fillStyle = '#3a5f0b';
  for (let i = 0; i < 40; i++) {
    const sx = Math.sin(i) * 50;
    const sy = Math.cos(i * 1.5) * 70;
    ctx.beginPath();
    ctx.arc(sx, sy, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Articulated Wings (Bezier curves)
  ctx.fillStyle = '#444';
  const wingY = -20;
  [ -1, 1 ].forEach(side => {
    ctx.save();
    ctx.scale(side, 1);
    ctx.beginPath();
    ctx.moveTo(30, wingY);
    // Wing shape using Bezier for "feathered" look
    ctx.bezierCurveTo(
      150 * wingSpread, -150 + (wingSpread * 50), 
      200 * wingSpread, 50, 
      40, 40
    );
    ctx.fill();
    ctx.restore();
  });

  // Glowing Eyes
  const eyeGlow = isAwake ? 1 : 0;
  ctx.fillStyle = `rgba(255, 255, 100, ${eyeGlow})`;
  ctx.shadowBlur = 15 * eyeGlow;
  ctx.shadowColor = 'yellow';
  ctx.beginPath();
  ctx.arc(-25, -30, 8, 0, Math.PI * 2);
  ctx.arc(25, -30, 8, 0, Math.PI * 2);
  ctx.fill();
  ctx.shadowBlur = 0;

  ctx.restore();
}

function getLanternPath(W, H, progress) {
  if (progress < 0.5) {
    // Floating down the stream
    const t = progress * 2;
    return {
      x: W * 0.3 + Math.sin(t * 5) * 30,
      y: H * 0.7 + (t * (H * 0.15))
    };
  } else {
    // Guided upward
    const t = (progress - 0.5) * 2;
    return {
      x: W * 0.5 + Math.sin(t * 3) * 20,
      y: H * 0.85 - (t * (H * 1.2))
    };
  }
}

function drawFireflyLantern(ctx, pos, progress) {
  // The Lantern Core
  const pulse = Math.sin(Date.now() * 0.01) * 0.2 + 0.8;
  ctx.save();
  ctx.translate(pos.x, pos.y);

  // Glow effect
  ctx.shadowBlur = 30 * pulse;
  ctx.shadowColor = 'rgba(255, 255, 150, 0.8)';
  
  // Lantern Body
  const grad = ctx.createRadialGradient(0, 0, 2, 0, 0, 15);
  grad.addColorStop(0, '#fff');
  grad.addColorStop(1, 'rgba(255, 200, 50, 0.6)');
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(0, 0, 12, 0, Math.PI * 2);
  ctx.fill();

  // Lantern Frame (Simple lines)
  ctx.strokeStyle = '#332211';
  ctx.lineWidth = 2;
  ctx.strokeRect(-14, -14, 28, 28);

  ctx.restore();
}

function applyDynamicLighting(ctx, lanternPos, owlPos, progress) {
  // Light cast onto Owl
  const distToOwl = Math.hypot(lanternPos.x - owlPos.x, lanternPos.y - owlPos.y);
  const lightIntensity = clamp(1 - (distToOwl / 500), 0, 1) * ease(progress, 0, 0.5, 0, 1);

  if (lightIntensity > 0) {
    ctx.save();
    ctx.globalCompositeOperation = 'overlay';
    const grad = ctx.createRadialGradient(lanternPos.x, lanternPos.y, 10, lanternPos.x, lanternPos.y, 400);
    grad.addColorStop(0, `rgba(255, 255, 200, ${lightIntensity * 0.6})`);
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 1920, 1080);
    ctx.restore();
  }
}

function drawMistAndFireflies(ctx, W, H, progress) {
  // Drifting Mist
  ctx.fillStyle = 'rgba(200, 220, 255, 0.05)';
  for (let i = 0; i < 5; i++) {
    const mx = (Math.sin(Date.now() * 0.0001 + i) * W * 0.5) + W * 0.5;
    const my = H * 0.7 + (i * 40);
    ctx.beginPath();
    ctx.ellipse(mx, my, 300, 100, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Firefly Trails
  ctx.lineWidth = 1;
  for (let i = 0; i < 15; i++) {
    const fx = (Math.sin(i + Date.now() * 0.001) * W * 0.4) + W * 0.5;
    const fy = (Math.cos(i * 0.5 + Date.now() * 0.0005) * H * 0.4) + H * 0.5;
    
    const trailGrad = ctx.createRadialGradient(fx, fy, 0, fx, fy, 20);
    trailGrad.addColorStop(0, 'rgba(200, 255, 100, 0.4)');
    trailGrad.addColorStop(1, 'rgba(200, 255, 100, 0)');
    ctx.fillStyle = trailGrad;
    ctx.beginPath();
    ctx.arc(fx, fy, 20, 0, Math.PI * 2);
    ctx.fill();
  }
}