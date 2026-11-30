/**
 * LOV Animation Studio — PixiJS v8 Deterministic Shot Renderer.
 * Consumes WorldSpec + RigSpecs + ShotSpec JSON; exposes window.__LOV_INIT & window.__LOV_SEEK.
 * Zero hardcoding to any story or character — works across sci-fi, fantasy, underwater, historical.
 */
import * as PIXI from "./node_modules/pixi.js/dist/pixi.mjs";

function hexToRgbNorm(hex) {
  const n = hexToInt(hex);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function createDirectionalRimFilter(keyColorHex, shadowColorHex, keyAngleDeg = 35, rimStrength = 0.55) {
  const rad = (keyAngleDeg * Math.PI) / 180;
  const lx = Math.sin(rad);
  const ly = -Math.cos(rad);
  const rimRgb = hexToRgbNorm(keyColorHex || "#FFD58B");
  const shRgb = hexToRgbNorm(shadowColorHex || "#162C50");

  const fragment = `
    in vec2 vTextureCoord;
    out vec4 finalColor;
    uniform sampler2D uTexture;
    uniform vec2 uLightDir;
    uniform vec3 uRimColor;
    uniform vec3 uShadowColor;
    uniform float uRimStrength;

    void main(void) {
      vec4 c = texture(uTexture, vTextureCoord);
      if (c.a < 0.02) {
        finalColor = vec4(0.0);
        return;
      }
      // Sample alpha slightly in light direction & opposite direction to detect true silhouette edges
      vec2 stepUv = uLightDir * 0.0085;
      float aLight = texture(uTexture, vTextureCoord + stepUv).a;
      float aDark  = texture(uTexture, vTextureCoord - stepUv).a;
      float rimEdge = clamp(c.a - aLight, 0.0, 1.0);
      float shEdge  = clamp(c.a - aDark,  0.0, 1.0);

      // Subtle directional surface wrap shading + warm rim highlight + cool shadow-side falloff
      vec3 lit = c.rgb;
      lit = mix(lit, lit * (0.76 + 0.24 * uShadowColor), shEdge * 0.65 + 0.08);
      lit += uRimColor * rimEdge * uRimStrength * c.a;
      finalColor = vec4(clamp(lit, 0.0, 1.0), c.a);
    }
  `;

  try {
    return PIXI.Filter.from({
      gl: {
        vertex: PIXI.defaultFilterVert,
        fragment,
      },
      resources: {
        rimUniforms: {
          uLightDir: { value: new Float32Array([lx, ly]), type: "vec2<f32>" },
          uRimColor: { value: new Float32Array(rimRgb), type: "vec3<f32>" },
          uShadowColor: { value: new Float32Array(shRgb), type: "vec3<f32>" },
          uRimStrength: { value: rimStrength, type: "f32" },
        },
      },
    });
  } catch (e) {
    console.warn("Rim filter fallback:", e);
    return null;
  }
}

function hexToInt(hex) {
  return parseInt(String(hex || "#FFFFFF").replace("#", ""), 16);
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function easeInOut(t) {
  return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
}

function sampleTrack(track, t, key, fallback) {
  if (!track || track.length === 0) return fallback;
  if (t <= track[0].t) return track[0][key] ?? fallback;
  const last = track[track.length - 1];
  if (t >= last.t) return last[key] ?? fallback;
  for (let i = 0; i < track.length - 1; i++) {
    const a = track[i];
    const b = track[i + 1];
    if (t >= a.t && t <= b.t) {
      const f = (t - a.t) / Math.max(1e-5, b.t - a.t);
      return lerp(a[key] ?? fallback, b[key] ?? fallback, easeInOut(f));
    }
  }
  return fallback;
}

async function loadImageTexture(absPath) {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.src = "/asset?p=" + encodeURIComponent(absPath);
  await img.decode();
  return PIXI.Texture.from(img);
}

async function svgPartToTexture(part, overridePath = null) {
  if (part.image_path && !overridePath) {
    const tex = await loadImageTexture(part.image_path);
    const [bx, by, bw, bh] = part.bounds || [0, 0, tex.width, tex.height];
    return { texture: tex, offsetX: bx, offsetY: by, width: bw, height: bh };
  }
  const pathD = overridePath || part.svg_path || "";
  const [bx, by, bw, bh] = part.bounds || [-80, -80, 160, 160];
  const pad = Math.ceil((part.stroke_width || 4) * 2 + 8);
  const w = Math.max(16, Math.ceil(bw + pad * 2));
  const h = Math.max(16, Math.ceil(bh + pad * 2));
  const vx = bx - pad;
  const vy = by - pad;

  const inner = part.svg_markup
    ? part.svg_markup
    : `<path d="${pathD}" fill="${part.fill || "#78BA8A"}" stroke="${part.stroke || "#1C1F2B"}" stroke-width="${part.stroke_width ?? 4.5}" stroke-linecap="round" stroke-linejoin="round" />`;

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="${vx} ${vy} ${w} ${h}">${inner}</svg>`;
  const dataUrl = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
  const img = new Image();
  img.src = dataUrl;
  await img.decode();
  const tex = PIXI.Texture.from(img);
  return { texture: tex, offsetX: vx, offsetY: vy, width: w, height: h };
}

function buildRadialLightTexture(colorHex, radius) {
  const size = Math.max(64, Math.round(radius * 2));
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0.0, colorHex + "EE");
  g.addColorStop(0.35, colorHex + "66");
  g.addColorStop(1.0, colorHex + "00");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  return PIXI.Texture.from(c);
}

function buildSkyTexture(w, h, topHex, midHex, botHex) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0.0, topHex);
  g.addColorStop(0.58, midHex);
  g.addColorStop(1.0, botHex);
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);
  return PIXI.Texture.from(c);
}

class LovAnimEngine {
  constructor() {
    this.app = null;
    this.world = null;
    this.shot = null;
    this.rigs = {};
    this.actors = [];
    this.props = [];
    this.particles = [];
    this.pointLightSprites = [];
    this.layers = {};
    this.camera = { x: 0, y: 0, zoom: 1.0 };
    this.lightMood = null;
    this.w = 1920;
    this.h = 1080;
  }

  async init(payload) {
    this.world = payload.world;
    this.shot = payload.shot;
    this.rigs = payload.rigs || {};
    this.w = (this.world.resolution && this.world.resolution[0]) || 1920;
    this.h = (this.world.resolution && this.world.resolution[1]) || 1080;
    this.lightMood =
      (this.world.light_moods || []).find((m) => m.name === this.shot.light_mood) ||
      (this.world.light_moods && this.world.light_moods[0]) || {
        key_angle_deg: 35,
        key_color: "#FFD58B",
        key_intensity: 0.85,
        ambient_color: "#28625E",
        ambient_intensity: 0.35,
        rim_color: "#FFF5BC",
        bloom_strength: 0.25,
        shadow_opacity: 0.35,
      };

    this.app = new PIXI.Application();
    await this.app.init({
      width: this.w,
      height: this.h,
      backgroundColor: hexToInt(this.world.palette.primary),
      antialias: true,
      preserveDrawingBuffer: true,
      autoStart: false,
    });
    document.body.innerHTML = "";
    document.body.appendChild(this.app.canvas);

    this.root = new PIXI.Container();
    this.app.stage.addChild(this.root);

    await this._buildEnvironmentLayers();
    await this._buildProps();
    await this._buildActors();
    this._buildLightingAndFX();
    this.seek(0, this.world.render_fps || 30);
    return { ok: true, width: this.w, height: this.h };
  }

  async _buildEnvironmentLayers() {
    const pal = this.world.palette;
    const W = this.w;
    const H = this.h;
    const painted = (this.shot.environment_layers || []).slice().sort((a, b) => a.z_order - b.z_order);

    const skyCont = new PIXI.Container();
    const farCont = new PIXI.Container();
    const midCont = new PIXI.Container();
    const stageCont = new PIXI.Container();
    const fgCont = new PIXI.Container();

    if (painted.length > 0) {
      // Phase B: Multi-layer painted Z-Image-Turbo + BiRefNet parallax environment!
      for (const lay of painted) {
        const tex = await loadImageTexture(lay.image_path);
        const sp = new PIXI.Sprite(tex);
        const fitScale = Math.max((W + 260) / tex.width, (H + 140) / tex.height) * (lay.scale || 1.0);
        sp.scale.set(fitScale);
        sp.anchor.set(0.5);
        sp.x = W / 2;
        sp.y = H / 2 + (lay.y_offset || 0);
        sp.alpha = lay.alpha ?? 1.0;
        if (lay.blur && lay.blur > 0) {
          sp.filters = [new PIXI.BlurFilter({ strength: lay.blur })];
        }
        if (lay.parallax <= 0.25) skyCont.addChild(sp);
        else if (lay.parallax <= 0.55) farCont.addChild(sp);
        else if (lay.parallax <= 0.95) midCont.addChild(sp);
        else fgCont.addChild(sp);
      }
      // Subtle atmospheric depth haze + cinematic depth-of-field on closeups & reverse angles
      const shotType = this.shot.shot_type || "medium";
      if (shotType === "closeup" || shotType === "over_shoulder_reverse") {
        skyCont.filters = [new PIXI.BlurFilter({ strength: 4.5 })];
        farCont.filters = [new PIXI.BlurFilter({ strength: 3.5 })];
        midCont.filters = [new PIXI.BlurFilter({ strength: 2.2 })];
      }
      const haze = new PIXI.Graphics();
      haze.rect(-400, 0, W + 800, H);
      haze.fill({ color: hexToInt(this.lightMood.ambient_color || pal.secondary), alpha: 0.16 });
      midCont.addChild(haze);
    } else {
      // Procedural fallback environment (Phase A compatibility)
      const skySprite = new PIXI.Sprite(buildSkyTexture(W + 320, H + 180, pal.primary, pal.secondary, pal.shadow_tint));
      skySprite.x = -160;
      skySprite.y = -90;
      skyCont.addChild(skySprite);

      const farG = new PIXI.Graphics();
      farG.moveTo(-300, H);
      for (let x = -300; x <= W + 400; x += 180) {
        const hillY = H * 0.62 - Math.sin(x * 0.0045 + 1.1) * 110 - Math.cos(x * 0.009) * 45;
        farG.lineTo(x, hillY);
      }
      farG.lineTo(W + 400, H);
      farG.closePath();
      farG.fill({ color: hexToInt(pal.shadow_tint), alpha: 0.65 });
      farCont.addChild(farG);

      const midG = new PIXI.Graphics();
      midG.moveTo(-300, H);
      for (let x = -300; x <= W + 400; x += 140) {
        const y = H * 0.74 - Math.sin(x * 0.0065 + 2.4) * 65;
        midG.lineTo(x, y);
      }
      midG.lineTo(W + 400, H);
      midG.closePath();
      midG.fill({ color: hexToInt(pal.secondary), alpha: 0.72 });
      midCont.addChild(midG);

      const ground = new PIXI.Graphics();
      ground.rect(-400, H * 0.78, W + 800, H * 0.35);
      ground.fill({ color: hexToInt(pal.shadow_tint), alpha: 0.92 });
      stageCont.addChild(ground);
    }

    this.layers = { skyCont, farCont, midCont, stageCont, fgCont };
    this.root.addChild(skyCont, farCont, midCont, stageCont, fgCont);
  }

  async _buildProps() {
    for (const p of this.shot.props || []) {
      const c = new PIXI.Container();
      c.x = p.x ?? this.w * 0.65;
      c.y = p.y ?? this.h * 0.78;
      // Ground contact shadow under prop
      const psh = new PIXI.Graphics();
      psh.ellipse(0, 6, 46, 12);
      psh.fill({ color: hexToInt(this.world.palette.shadow_tint), alpha: 0.45 });
      c.addChild(psh);
      if (p.image_path) {
        const tex = await loadImageTexture(p.image_path);
        const sp = new PIXI.Sprite(tex);
        sp.anchor.set(0.5, 0.9);
        const targetH = p.height || 135;
        sp.scale.set(targetH / Math.max(1, tex.height));
        c.addChild(sp);
      } else {
        const g = new PIXI.Graphics();
        const col = hexToInt(p.color || this.world.palette.accent);
        const out = hexToInt(this.world.palette.outline_dark);
        g.circle(0, -28, 26);
        g.fill({ color: col });
        g.stroke({ color: out, width: 4 });
        c.addChild(g);
      }
      this.layers.stageCont.addChild(c);
      this.props.push({ id: p.prop_id || "prop_1", container: c, baseX: c.x, baseY: c.y, def: p });
    }
  }

  async _buildActors() {
    for (const placement of this.shot.actors || []) {
      const rig = this.rigs[placement.rig_id];
      if (!rig) continue;

      const actorRoot = new PIXI.Container();
      actorRoot.x = placement.start_x;
      actorRoot.y = placement.start_y;
      actorRoot.scale.set(placement.scale * placement.facing, placement.scale);

      // Grounded contact shadow + directional cast shadow under feet
      const contactShadow = new PIXI.Graphics();
      contactShadow.ellipse(0, 148, 84, 18);
      contactShadow.fill({ color: hexToInt(this.world.palette.shadow_tint), alpha: 0.52 });
      contactShadow.filters = [new PIXI.BlurFilter({ strength: 5 })];
      actorRoot.addChild(contactShadow);

      const castShadow = new PIXI.Graphics();
      castShadow.ellipse(0, 0, 96, 28);
      castShadow.fill({ color: hexToInt(this.world.palette.shadow_tint), alpha: this.lightMood.shadow_opacity || 0.36 });
      castShadow.y = 152;
      castShadow.filters = [new PIXI.BlurFilter({ strength: 9 })];
      actorRoot.addChild(castShadow);
      const shadow = castShadow;

      // Apply surface-aware GLSL directional rim-light + world ambient shading to character
      const bodyWrap = new PIXI.Container();
      const rimFilter = createDirectionalRimFilter(
        this.lightMood.rim_color || this.world.palette.accent,
        this.lightMood.ambient_color || this.world.palette.shadow_tint,
        this.lightMood.key_angle_deg || 35,
        this.lightMood.rim_intensity || 0.55
      );
      if (rimFilter) {
        bodyWrap.filters = [rimFilter];
      }
      actorRoot.addChild(bodyWrap);

      // Build hierarchical bone containers
      const boneMap = {};
      for (const b of rig.bones) {
        const bc = new PIXI.Container();
        bc.x = b.x;
        bc.y = b.y;
        bc.rotation = (b.rotation_deg * Math.PI) / 180;
        bc.scale.set(b.scale_x, b.scale_y);
        boneMap[b.bone_id] = { def: b, container: bc, baseX: b.x, baseY: b.y, baseRot: bc.rotation };
      }
      for (const b of rig.bones) {
        if (b.parent_id && boneMap[b.parent_id]) {
          boneMap[b.parent_id].container.addChild(boneMap[b.bone_id].container);
        } else {
          bodyWrap.addChild(boneMap[b.bone_id].container);
        }
      }

      // Attach seamless weighted MeshPlane (Phase B.3) OR segmented parts + mouth visemes
      const mouthSprites = {};
      const eyeContainers = [];
      let meshRig = null;
      for (const part of rig.parts) {
        const targetBone = boneMap[part.part_id] || boneMap[rig.root_bone];
        if (part.part_id === "mesh_body" && part.image_path) {
          const built = await svgPartToTexture(part);
          const vx = 13;
          const vy = 21;
          const plane = new PIXI.MeshPlane({ texture: built.texture, verticesX: vx, verticesY: vy });
          plane.x = built.offsetX;
          plane.y = built.offsetY;
          targetBone.container.addChild(plane);
          const posBuf = plane.geometry.getBuffer("aPosition");
          const basePos = new Float32Array(posBuf.data);
          const lm = (rig.expressions && rig.expressions._landmarks) || { neck_v: 0.34, hip_v: 0.66, cx_u: 0.5 };
          const poseTexMap = { default: built.texture };
          for (const [pk, pPath] of Object.entries(placement.pose_textures || {})) {
            if (pPath) {
              try {
                poseTexMap[pk] = await loadImageTexture(pPath);
              } catch (e) {
                console.warn("pose_texture load skip:", pk, e);
              }
            }
          }
          meshRig = { plane, posBuf, basePos, vx, vy, width: built.width, height: built.height, lm, poseTexMap };
        } else if (part.part_id.includes("mouth")) {
          for (const [vKey, vPath] of Object.entries(rig.viseme_mouths || { X: part.svg_path })) {
            const built = await svgPartToTexture(part, vPath);
            const sp = new PIXI.Sprite(built.texture);
            sp.x = built.offsetX;
            sp.y = built.offsetY;
            sp.visible = vKey === "X";
            targetBone.container.addChild(sp);
            mouthSprites[vKey] = sp;
          }
        } else {
          const built = await svgPartToTexture(part);
          const sp = new PIXI.Sprite(built.texture);
          sp.x = built.offsetX;
          sp.y = built.offsetY;
          targetBone.container.addChild(sp);
          if (part.part_id.includes("eye")) {
            eyeContainers.push(targetBone.container);
          }
        }
      }

      this.layers.stageCont.addChild(actorRoot);
      this.actors.push({
        placement,
        rig,
        root: actorRoot,
        shadow,
        boneMap,
        mouthSprites,
        eyeContainers,
        meshRig,
      });
    }
  }

  _buildLightingAndFX() {
    this.fxCont = new PIXI.Container();
    this.root.addChild(this.fxCont);

    // Point lights (additive radial glow)
    for (const pl of this.shot.point_lights || []) {
      const tex = buildRadialLightTexture(pl.color || this.lightMood.key_color, pl.radius || 320);
      const sp = new PIXI.Sprite(tex);
      sp.anchor.set(0.5);
      sp.x = pl.x;
      sp.y = pl.y;
      sp.alpha = Math.min(1.0, (pl.intensity || 0.8) * 0.65);
      sp.blendMode = "add";
      this.fxCont.addChild(sp);
      this.pointLightSprites.push({ def: pl, sprite: sp });
    }

    // Seeded procedural particles (fireflies, bubbles, embers, snow)
    let seed = 1337;
    const rand = () => {
      seed = (seed * 16807) % 2147483647;
      return (seed - 1) / 2147483646;
    };
    for (const cue of this.shot.fx || []) {
      if (cue.fx_type === "particles" || cue.fx_type === "volumetric_rays") {
        const count = cue.count || 36;
        for (let k = 0; k < count; k++) {
          const g = new PIXI.Graphics();
          const r = 3 + rand() * 7;
          g.circle(0, 0, r);
          g.fill({ color: hexToInt(cue.color || this.world.palette.highlight), alpha: 0.85 });
          g.blendMode = "add";
          this.fxCont.addChild(g);
          this.particles.push({
            g,
            bx: rand() * this.w,
            by: rand() * this.h * 0.85,
            ampX: 25 + rand() * 55,
            ampY: 18 + rand() * 45,
            phase: rand() * Math.PI * 2,
            speed: (0.6 + rand() * 1.1) * (cue.speed || 1.0),
          });
        }
      }
    }
  }

  seek(frameIdx, fps = 30) {
    const t = frameIdx / Math.max(1, fps);
    const dur = Math.max(0.1, this.shot.duration_s);
    const frac = Math.min(1, t / dur);
    // 12 fps stepped character acting time inside smooth 30 fps camera/lighting
    const charFps = this.world.character_fps || 12;
    const tChar = Math.floor(t * charFps) / charFps;

    // 1. Camera track + 5-layer parallax
    const camX = sampleTrack(this.shot.camera_track, t, "x", 0);
    const camY = sampleTrack(this.shot.camera_track, t, "y", 0);
    const camZ = sampleTrack(this.shot.camera_track, t, "zoom", 1.0);
    this.root.pivot.set(this.w / 2, this.h / 2);
    this.root.position.set(this.w / 2, this.h / 2);
    this.root.scale.set(camZ);

    this.layers.skyCont.x = -camX * 0.1;
    this.layers.skyCont.y = -camY * 0.08;
    this.layers.farCont.x = -camX * 0.25;
    this.layers.farCont.y = -camY * 0.2;
    this.layers.midCont.x = -camX * 0.55;
    this.layers.midCont.y = -camY * 0.45;
    this.layers.stageCont.x = -camX * 1.0;
    this.layers.stageCont.y = -camY * 1.0;
    this.layers.fgCont.x = -camX * 1.35;
    this.layers.fgCont.y = -camY * 1.15;

    // 2. Animate actors with world-space ground-plane foot planting + gaze + anticipation/follow-through
    const gp = this.shot.ground_plane || { y_far: 840, y_near: 1015, scale_far: 0.72, scale_near: 1.18 };
    for (const act of this.actors) {
      const p = act.placement;
      const moveFrac = easeInOut(frac);
      const zDepth = p.z_depth ?? 0.72;
      const perspScale = lerp(gp.scale_far, gp.scale_near, zDepth) * (p.scale || 1.0);
      const footGroundY = lerp(gp.y_far, gp.y_near, zDepth);
      // Pin foot sole (y=+148 in local rig space) mathematically to the world ground plane!
      const plantedRootY = footGroundY - 148 * perspScale;

      act.root.x = p.end_x != null ? lerp(p.start_x, p.end_x, moveFrac) : p.start_x;
      act.root.y = p.end_y != null ? lerp(plantedRootY, p.end_y, moveFrac) : plantedRootY;

      // Turn / facing flip with subtle squash-stretch anticipation
      let facing = p.facing;
      let turnScaleX = 1.0;
      if (p.flip_at_t != null && tChar >= p.flip_at_t) {
        const dt = tChar - p.flip_at_t;
        if (dt < 0.25) {
          turnScaleX = Math.max(0.2, Math.abs(Math.cos((dt / 0.25) * Math.PI)));
          facing = dt < 0.125 ? p.facing : -p.facing;
        } else {
          facing = -p.facing;
        }
      }
      act.root.scale.set(perspScale * facing * turnScaleX, perspScale);
      act.curFacing = facing;
      act.curScale = perspScale;

      // Motion primitives
      const isWalk = p.motion_id === "walk";
      const isInteract = p.motion_id === "interact";
      const walkPhase = tChar * 6.2;
      const breath = Math.sin(tChar * 2.4);

      // Dynamic directional cast shadow driven by key light angle (rotates smoothly if cast_shadow_angle_end_deg is set)
      const startDeg = this.lightMood.key_angle_deg || 35;
      const endDeg = this.shot.cast_shadow_angle_end_deg ?? startDeg;
      const curDeg = lerp(startDeg, endDeg, frac);
      const keyRad = (curDeg * Math.PI) / 180;
      act.shadow.x = Math.sin(keyRad) * 68 * facing;
      act.shadow.skew.x = Math.sin(keyRad) * 0.55;
      act.shadow.scale.x = 1.15 + Math.abs(Math.sin(keyRad)) * 0.45;

      // Lip-sync viseme lookup from DialogueCue (computed before head animation so head nods while talking!)
      let activeViseme = "X";
      for (const dlg of this.shot.dialogue || []) {
        if (dlg.actor_id === p.actor_id) {
          for (const vc of dlg.visemes || []) {
            if (t >= vc.start_s && t <= vc.end_s) {
              activeViseme = vc.viseme;
              break;
            }
          }
        }
      }

      // Phase B.3: Seamless Weighted-Mesh Deformation + Narrative Performance Beats!
      if (act.meshRig) {
        const beats = p.performance_beats || [];
        let curBeat = null;
        let beatFrac = 0;
        let prevX = p.start_x;
        for (const b of beats) {
          if (t >= b.t_start && t <= b.t_end) {
            curBeat = b;
            beatFrac = (t - b.t_start) / Math.max(0.05, b.t_end - b.t_start);
            break;
          }
          if (t > b.t_end && b.target_x != null) {
            prevX = b.target_x;
          }
        }
        if (!curBeat && beats.length > 0) {
          curBeat = beats[beats.length - 1];
          beatFrac = 1.0;
        }

        const pose = curBeat ? curBeat.pose : p.motion_id;
        const emotion = curBeat ? curBeat.emotion : p.expression;
        if (act.meshRig.poseTexMap) {
          const desiredTex = act.meshRig.poseTexMap[emotion] || act.meshRig.poseTexMap[pose] || act.meshRig.poseTexMap.default;
          if (desiredTex && act.meshRig.plane.texture !== desiredTex) {
            act.meshRig.plane.texture = desiredTex;
          }
        }
        const leanRad = (((curBeat ? curBeat.lean_deg : 0) || 0) * Math.PI) / 180;
        const armEnergy = curBeat ? curBeat.arm_energy ?? 0.5 : 0.4;
        const squashY = curBeat ? curBeat.squash_y ?? 1.0 : 1.0;
        const jumpH = curBeat ? curBeat.jump_height ?? 0.0 : 0.0;

        // Horizontal trajectory + parabolic leap arc
        if (curBeat && curBeat.target_x != null) {
          act.root.x = lerp(prevX, curBeat.target_x, easeInOut(beatFrac));
        }
        const arcLift = jumpH > 0 ? Math.sin(beatFrac * Math.PI) * jumpH : 0;
        act.root.y = plantedRootY - arcLift;
        // Keep shadow grounded on the ground plane while actor jumps!
        act.shadow.y = 152 + arcLift / Math.max(0.2, perspScale);
        act.shadow.alpha = Math.max(0.14, (this.lightMood.shadow_opacity || 0.42) * (1.0 - arcLift / 480));

        // Volume-conserving squash & stretch
        const squashX = 1.0 / Math.sqrt(Math.max(0.5, squashY));
        act.root.scale.set(perspScale * facing * turnScaleX * squashX, perspScale * squashY);

        // Smooth Gaussian weighted 2D mesh vertex deformation (ZERO torn shoulder/limb seams!)
        const { posBuf, basePos, vx, vy, width, height, lm } = act.meshRig;
        const data = posBuf.data;
        const neckV = lm.neck_v || 0.34;
        const hipV = lm.hip_v || 0.66;
        const cxU = lm.cx_u || 0.5;
        const runFreq = pose === "sprint_run" ? 11.5 : 6.2;
        const stride = pose === "sprint_run" ? 28 : pose === "walk" ? 16 : 0;
        const slipAmt = pose === "slip_fall" ? Math.sin(Math.min(1, beatFrac * 1.4) * Math.PI * 0.65) : 0;
        const sadSlump = pose === "slumped_sad" ? 1.0 : pose === "realization_lift" ? 1.0 - easeInOut(beatFrac) : 0.0;
        const joyBounce = pose === "excited_joy" ? Math.abs(Math.sin(tChar * 7.5)) : 0.0;
        const crouchAmt = pose === "crouch_anticipate" ? Math.sin(beatFrac * Math.PI * 0.85) : pose === "land_squash" ? Math.sin((1 - beatFrac) * Math.PI * 0.7) : 0;
        const talkBounce = activeViseme !== "X" ? Math.sin(t * 10.5) * 4.5 : 0;

        for (let j = 0; j < vy; j++) {
          const v = j / (vy - 1);
          for (let i = 0; i < vx; i++) {
            const u = i / (vx - 1);
            const idx = (j * vx + i) * 2;
            const bx = basePos[idx];
            const by = basePos[idx + 1];

            let dx = 0;
            let dy = 0;

            // 1. Spine bend & lean (anchored smoothly at feet v=1)
            const upW = Math.pow(Math.max(0, 1.0 - v), 1.35);
            dx += Math.sin(leanRad) * upW * height * 0.32;
            dy += (1.0 - Math.cos(leanRad)) * upW * height * 0.14;

            // 2. Emotional posture: Sad slump vs Excited joy lift
            const headW = Math.exp(-Math.pow((v - neckV * 0.55) / 0.22, 2));
            dy += sadSlump * headW * 24 - joyBounce * upW * 16 + talkBounce * headW;
            dx += sadSlump * headW * 14;

            // 3. Crouch anticipation / landing compression
            const midW = Math.exp(-Math.pow((v - 0.52) / 0.28, 2));
            dy += crouchAmt * (1.0 - v) * 46;
            dx += crouchAmt * midW * (u - cxU) * 34;

            // 4. Physical comedy slip fall (feet kick forward, torso tilts back, arms flail up!)
            if (slipAmt > 0.01) {
              const legW = Math.max(0, (v - hipV) / (1.0 - hipV));
              dx += slipAmt * legW * 78 - slipAmt * upW * 64;
              dy -= slipAmt * legW * 42;
            }

            // 5. Smooth running / walking leg stride + airborne tuck
            if (stride > 0) {
              const legW = Math.max(0, (v - hipV) / (1.0 - hipV));
              const sideSign = u < cxU ? -1 : 1;
              dx += Math.sin(tChar * runFreq) * sideSign * legW * stride;
              dy -= Math.max(0, Math.cos(tChar * runFreq * sideSign)) * legW * (stride * 0.45);
            }
            if (pose === "airborne_leap") {
              const legW = Math.max(0, (v - hipV) / (1.0 - hipV));
              dy -= legW * 38;
              dx -= legW * 22;
            }

            // 6. Arm & cloth secondary motion (smooth Gaussian on outer lateral bands)
            const armW =
              Math.exp(-Math.pow((v - (neckV + 0.16)) / 0.18, 2)) *
              Math.min(1.0, Math.max(0.0, (Math.abs(u - cxU) - 0.14) / 0.22));
            const side = u < cxU ? -1 : 1;
            const flail = (pose === "slip_fall" || pose === "excited_joy") ? -34 * armEnergy : 0;
            dy += armW * (flail + Math.sin(tChar * (runFreq * 0.9) + side) * 18 * armEnergy);
            dx += armW * Math.cos(tChar * 3.8 + side) * 12 * armEnergy;

            data[idx] = bx + dx;
            data[idx + 1] = by + dy;
          }
        }
        posBuf.update();
      } else {
        // Legacy segmented bone-tree animation (Phase B.1/B.2 backwards compatibility)
        for (const [bid, bObj] of Object.entries(act.boneMap)) {
          const lid = bid.toLowerCase();
          if (lid === "root" || lid === "torso" || lid === "body") {
            bObj.container.y = bObj.baseY + (isWalk ? Math.abs(Math.sin(walkPhase)) * -10 : breath * 3.0);
            bObj.container.rotation = bObj.baseRot + (isWalk ? Math.sin(walkPhase) * 0.035 : breath * 0.015);
            bObj.container.scale.y = isWalk ? 1.0 + Math.sin(walkPhase * 2) * 0.018 : 1.0 + breath * 0.008;
          } else if (lid.includes("head")) {
            const talkNod = activeViseme !== "X" ? Math.sin(t * 9.5) * 0.035 : 0;
            bObj.container.rotation = bObj.baseRot + Math.sin(tChar * 1.8 + 0.4) * 0.045 + talkNod;
          } else if (lid.includes("leg_l") || lid.includes("foot_l")) {
            bObj.container.rotation = bObj.baseRot + (isWalk ? Math.sin(walkPhase) * 0.24 : 0);
          } else if (lid.includes("leg_r") || lid.includes("foot_r")) {
            bObj.container.rotation = bObj.baseRot + (isWalk ? -Math.sin(walkPhase) * 0.24 : 0);
          } else if (lid.includes("arm_l") || lid.includes("fin_l")) {
            bObj.container.rotation = bObj.baseRot + (isWalk ? -Math.sin(walkPhase) * 0.22 : breath * 0.05);
          } else if (lid.includes("arm_r") || lid.includes("fin_r")) {
            const reach = isInteract && p.interact_at_t != null && tChar >= p.interact_at_t ? -0.45 : 0;
            bObj.container.rotation = bObj.baseRot + reach + (isWalk ? Math.sin(walkPhase) * 0.22 : -breath * 0.05);
          } else if (bObj.def.secondary_sway > 0) {
            bObj.container.rotation = bObj.baseRot + Math.sin(tChar * 3.0 + 1.2) * 0.14 * bObj.def.secondary_sway;
          }
        }
      }

      // Natural blinking every ~3.1s
      const blinkCycle = tChar % 3.1;
      const eyeScaleY = blinkCycle > 2.95 ? 0.12 : 1.0;
      for (const ec of act.eyeContainers) {
        ec.scale.y = eyeScaleY;
      }

      // Apply viseme sprite visibility
      for (const [vk, sp] of Object.entries(act.mouthSprites)) {
        sp.visible = vk === activeViseme;
      }

      // Object pickup interaction
      if (p.interact_prop_id && p.interact_at_t != null && tChar >= p.interact_at_t) {
        const prop = this.props.find((pr) => pr.id === p.interact_prop_id);
        if (prop) {
          const lift = Math.min(1, (tChar - p.interact_at_t) / 0.5);
          prop.container.x = lerp(prop.baseX, act.root.x + 78 * facing, easeInOut(lift));
          prop.container.y = lerp(prop.baseY, act.root.y + 12, easeInOut(lift));
        }
      }
    }

    // 2b. Hand-socket prop ownership & physical handoff transfer (zero floating props!)
    const getHandSocket = (actorId) => {
      const a = this.actors.find((ac) => ac.placement.actor_id === actorId);
      if (!a) return null;
      const f = a.curFacing || a.placement.facing || 1;
      const sc = a.curScale || a.placement.scale || 1.0;
      const armBone = a.boneMap["arm_r"] || a.boneMap["torso"];
      const armRot = armBone ? armBone.container.rotation : 0;
      return {
        x: a.root.x + (74 + Math.sin(-armRot) * 42) * sc * f,
        y: a.root.y + (34 - Math.sin(-armRot) * 26) * sc,
      };
    };

    for (const pr of this.props) {
      const d = pr.def || {};
      if (d.owner_actor_id) {
        const sA = getHandSocket(d.owner_actor_id);
        const sB = d.transfer_to_actor_id ? getHandSocket(d.transfer_to_actor_id) : null;
        if (sA && sB && d.transfer_at_t != null && t >= d.transfer_at_t) {
          const tf = Math.min(1, (t - d.transfer_at_t) / 0.55);
          const arcY = -Math.sin(tf * Math.PI) * 28;
          pr.container.x = lerp(sA.x, sB.x, easeInOut(tf));
          pr.container.y = lerp(sA.y, sB.y, easeInOut(tf)) + arcY;
        } else if (sA) {
          pr.container.x = sA.x;
          pr.container.y = sA.y;
        }
      }
    }

    // 3. Restrained point lights (never wash out characters!) & 30 fps smooth particles
    for (const pl of this.pointLightSprites) {
      if (pl.def.attach_to_actor) {
        const sock = getHandSocket(pl.def.attach_to_actor);
        if (sock) {
          pl.sprite.x = sock.x + this.layers.stageCont.x;
          pl.sprite.y = sock.y + this.layers.stageCont.y - 36;
        }
      }
      const flick = pl.def.flicker ? Math.sin(t * 11.3) * pl.def.flicker * 0.14 : 0;
      pl.sprite.alpha = Math.max(0.05, Math.min(0.36, (pl.def.intensity || 0.7) * 0.30 + flick));
    }

    for (const pt of this.particles) {
      pt.g.x = pt.bx + Math.sin(t * pt.speed + pt.phase) * pt.ampX - camX * 0.7;
      pt.g.y = pt.by + Math.cos(t * pt.speed * 0.8 + pt.phase) * pt.ampY - camY * 0.7;
      pt.g.alpha = 0.35 + 0.55 * (0.5 + 0.5 * Math.sin(t * 2.8 + pt.phase));
    }

    this.app.renderer.render(this.app.stage);
  }
}

const engine = new LovAnimEngine();
window.__LOV_INIT = (payload) => engine.init(payload);
window.__LOV_SEEK = (frameIdx, fps) => engine.seek(frameIdx, fps);
window.__LOV_READY = true;
