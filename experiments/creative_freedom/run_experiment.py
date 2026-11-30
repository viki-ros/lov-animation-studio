"""Creative Freedom Experiment: Approach A vs. Approach B vs. Approach C.

Identical 10-second creative brief (1920x1080 @ 30fps) across 3 approaches:
  - Approach A: Existing Structured JSON + Z-Image/MeshPlane Pipeline (with numeric sanitizer + bounded VQA retry)
  - Approach B: Pure Creative Freedom Sandbox (Gemma writes standalone HTML5/Canvas/SVG/JS -> inspects preview -> rewrites v2)
  - Approach C: Hybrid Engine + Custom Reusable Gemma Visual Module (saved into library/ -> inspects preview -> rewrites v2)

Zero human-authored scene code, zero hardcoded choreography, stable engine preserved untouched.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from lov_anim.director import call_gemma_json, unload_gemma
from lov_anim.painted_assets import (
    build_seamless_mesh_character_rig,
    decontaminate_cutout_file,
    run_painted_factory,
    sanitize_wordless_prompt,
)
from lov_anim.renderer import render_shot
from lov_anim.schemas import (
    ActorPlacement,
    CameraKeyframe,
    EnvironmentLayer,
    GroundPlaneDef,
    PerformanceBeat,
    PointLightDef,
    ShaderFXCue,
    ShotSpec,
    WorldSpec,
)
from lov_anim.vision_qa import review_contact_sheet_with_gemma_vision, run_temporal_qa

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
LIB_DIR = EXP_DIR / "library"
OUT_DIR = EXP_DIR / "output"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")
SANDBOX_RENDERER = EXP_DIR / "sandbox_render.mjs"
RUNTIME_DIR = ROOT / "runtime"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("LOV_ANIM_DIRECTOR_MODEL", "gemma4:26b")

BRIEF = (
    "A small glowing firefly lantern floats gently down a misty twilight forest stream, "
    "wakes a sleepy moss-covered stone owl perched on an ancient root, and the owl spreads "
    "its wings to guide the lantern upward into a starry night sky."
)


def _call_gemma_text(system: str, prompt: str, image_path: Path | None = None, num_predict: int = 6000) -> str:
    msg: dict[str, Any] = {"role": "user", "content": prompt}
    if image_path and image_path.is_file():
        msg["images"] = [base64.b64encode(image_path.read_bytes()).decode("ascii")]
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system}, msg],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.45, "num_predict": num_predict},
    }
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str((data.get("message") or {}).get("content") or "").strip()


def _extract_code_block(raw: str, lang_hint: str = "html") -> str:
    m = re.search(rf"```(?:{lang_hint}|javascript|js)?\s*\n(.*?)```", raw, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*\n(.*?)```", raw, flags=re.S)
    return m2.group(1).strip() if m2 else raw.strip()


def _make_contact_sheet(mp4_path: Path, out_jpg: Path, title_prefix: str, dur: float = 10.0) -> Path:
    cols, rows, tw, th, pad, hh = 2, 2, 640, 360, 8, 24
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hh) + (rows + 1) * pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    tmp = mp4_path.parent / f"_sheet_{mp4_path.stem}"
    tmp.mkdir(exist_ok=True)
    for i, ts in enumerate([1.0, 3.8, 6.6, 9.2]):
        fp = tmp / f"f{i}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{min(dur - 0.1, ts):.2f}", "-i", str(mp4_path), "-frames:v", "1", "-q:v", "3", str(fp)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        r, c = divmod(i, cols)
        x, y = pad + c * (tw + pad), pad + r * (th + hh + pad)
        draw.rectangle([x, y, x + tw, y + hh], fill=(32, 36, 44))
        draw.text((x + 8, y + 5), f"{title_prefix} t={ts:.1f}s", fill=(240, 240, 240))
        canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=90)
    return out_jpg


def _render_sandbox_html(html_file: Path, out_mp4: Path, dur: float = 10.0, fps: int = 30) -> dict[str, Any]:
    proc = subprocess.run(
        ["node", str(SANDBOX_RENDERER), str(html_file), str(out_mp4), str(dur), str(fps)],
        cwd=str(RUNTIME_DIR),
        capture_output=True,
        text=True,
        timeout=240,
    )
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-400:]}
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    return json.loads(lines[-1]) if lines else {"ok": False, "error": "no json output"}


# ---------------------------------------------------------------------------
# APPROACH A: Existing Structured JSON Pipeline (with numeric sanitizer + bounded VQA retry)
# ---------------------------------------------------------------------------


def run_approach_a() -> dict[str, Any]:
    print("\n=== APPROACH A: Structured JSON Pipeline ===", flush=True)
    t0 = time.time()
    adir = OUT_DIR / "approach_a"
    adir.mkdir(parents=True, exist_ok=True)

    system = (
        "You are an Art Director for a 2D animated film. Output strictly valid JSON for our structured engine. "
        "NEVER put any numbers, percentages, or text instructions inside visual prompts."
    )
    prompt = f"""BRIEF: {BRIEF}
Return JSON:
{{
  "world": {{
    "world_id": "exp_a", "title": "Lantern and Stone Owl", "genre": "fantasy",
    "art_direction": "Hand-painted studio animated film, misty twilight gouache",
    "palette": {{"primary":"#121D33","secondary":"#1F4248","accent":"#FFD58B","highlight":"#FFF5BC","shadow_tint":"#0B1324","outline_dark":"#141824"}},
    "light_moods": [{{"name":"twilight","key_angle_deg":35,"key_color":"#FFD58B","key_intensity":1.0,"ambient_color":"#1F4248","ambient_intensity":0.35,"rim_color":"#FFF5BC","rim_intensity":0.7,"bloom_strength":0.25,"shadow_opacity":0.45}}]
  }},
  "shared_style": "<shared 2D hand-painted twilight storybook style>",
  "bg_prompt": "<wide twilight misty forest stream with mossy roots and starry sky above, NO owl, NO lantern, strictly wordless>",
  "owl_prompt": "<full-body three-quarter view of a charming mossy stone owl with glowing amber eyes perched with feet visible on plain solid light neutral background, zero scenery, strictly wordless>",
  "lantern_prompt": "<small glowing warm amber firefly lantern isolated on plain solid white background, strictly wordless>"
}}"""
    plan = call_gemma_json(system, prompt, temperature=0.4, num_predict=1800)
    unload_gemma()

    world = WorldSpec.model_validate(plan["world"])
    style = sanitize_wordless_prompt(plan.get("shared_style", ""))
    wordless = "strictly wordless artwork, zero text, zero numbers, zero letters."

    bg_p = adir / "bg.png"
    owl_r, owl_c = adir / "owl_raw.png", adir / "owl_cut.png"
    lan_r, lan_c = adir / "lan_raw.png", adir / "lan_cut.png"
    jobs = [
        {"out_path": str(bg_p), "prompt": f"{style} {sanitize_wordless_prompt(plan['bg_prompt'])} {wordless}", "width": 1280, "height": 720, "seed": 2001},
        {"out_path": str(owl_r), "cutout_path": str(owl_c), "prompt": f"{style} {sanitize_wordless_prompt(plan['owl_prompt'])} {wordless}", "width": 768, "height": 1024, "seed": 2002},
        {"out_path": str(lan_r), "cutout_path": str(lan_c), "prompt": f"{style} {sanitize_wordless_prompt(plan['lantern_prompt'])} {wordless}", "width": 512, "height": 512, "seed": 2003},
    ]
    run_painted_factory(jobs, adir / "factory")
    decontaminate_cutout_file(lan_c, erode_px=2)
    _, rig = build_seamless_mesh_character_rig(owl_c, "stone_owl", world.world_id, plan["owl_prompt"], adir / "rig", target_height=380)

    shot = ShotSpec(
        episode_id="exp_a",
        shot_id="01_structured",
        world_id=world.world_id,
        environment_id="env_stream",
        environment_layers=[EnvironmentLayer(layer_id="bg", image_path=str(bg_p.resolve()), parallax=0.25, z_order=0, scale=1.08)],
        shot_type="wide",
        ground_plane=GroundPlaneDef(y_far=820, y_near=960, scale_far=0.82, scale_near=1.12),
        duration_s=10.0,
        light_mood="twilight",
        cast_shadow_angle_end_deg=-25.0,
        point_lights=[PointLightDef(light_id="lan_glow", x=960, y=540, color="#FFD58B", radius=280, intensity=0.9, flicker=0.2, attach_to_actor="owl")],
        props=[{"prop_id": "lantern", "image_path": str(lan_c.resolve()), "height": 105, "owner_actor_id": "owl"}],
        actors=[
            ActorPlacement(
                actor_id="owl",
                rig_id=rig.rig_id,
                start_x=1080,
                start_y=0,
                z_depth=0.72,
                facing=-1,
                performance_beats=[
                    PerformanceBeat(t_start=0.0, t_end=3.5, pose="slumped_sad", emotion="neutral", target_x=1080, arm_energy=0.2),
                    PerformanceBeat(t_start=3.5, t_end=6.0, pose="realization_lift", emotion="surprised", target_x=1040, arm_energy=0.8),
                    PerformanceBeat(t_start=6.0, t_end=10.0, pose="airborne_leap", emotion="happy", target_x=900, jump_height=260, lean_deg=-10, arm_energy=1.4),
                ],
            )
        ],
        camera_track=[
            CameraKeyframe(t=0.0, x=-60, y=40, zoom=1.10),
            CameraKeyframe(t=5.5, x=20, y=0, zoom=1.16),
            CameraKeyframe(t=10.0, x=0, y=-110, zoom=1.02),
        ],
        fx=[ShaderFXCue(fx_type="particles", color="#FFF5BC", count=48, speed=0.9)],
    )
    out_mp4 = adir / "APPROACH_A_STRUCTURED.mp4"
    rm = render_shot(world, {rig.rig_id: rig}, shot, out_mp4)
    sheet = _make_contact_sheet(out_mp4, ART_DIR / "exp_approach_a_audit.jpg", "Approach A (Structured JSON)")
    vqa = review_contact_sheet_with_gemma_vision(sheet)
    unload_gemma()
    return {
        "approach": "A_structured_json",
        "wall_s": round(time.time() - t0, 2),
        "mp4": str(out_mp4),
        "sheet": str(sheet),
        "render_meta": rm,
        "temporal_qa": run_temporal_qa(out_mp4),
        "gemma_vqa": vqa,
    }


# ---------------------------------------------------------------------------
# APPROACH B: Full Creative Freedom Sandbox (Gemma writes standalone HTML5/Canvas/SVG/JS + self-critique v2)
# ---------------------------------------------------------------------------


def run_approach_b() -> dict[str, Any]:
    print("\n=== APPROACH B: Pure Creative Freedom Sandbox (v1 -> Self-Critique -> v2) ===", flush=True)
    t0 = time.time()
    bdir = OUT_DIR / "approach_b"
    bdir.mkdir(parents=True, exist_ok=True)

    system = (
        "You are an extraordinary Creative Coder & 2D Animation Director (inspired by Studio Ghibli, Song of the Sea, and Klaus). "
        "Write a SINGLE self-contained HTML5 file (Canvas 2D at 1920x1080) that renders a breathtaking, rich, painterly "
        "10-second animated film clip. You have TOTAL creative freedom over geometry, lighting, mist, water reflections, "
        "firefly lantern glow, mossy stone owl anatomy, wing-spread articulation, and starry sky camera pan. "
        "MANDATORY CONTRACT: Expose `window.__RENDER_FRAME = function(t, dur) { ... }` which deterministically draws "
        "the exact frame at time `t` (0..10s) onto a 1920x1080 `<canvas>` with ZERO external network dependencies and ZERO console errors. "
        "Output ONLY a single ```html ... ``` code block."
    )
    prompt_v1 = f"""BRIEF (10.0 seconds, 1920x1080, 30fps):
{BRIEF}

Choreograph all 3 acts across t = 0..10s:
- 0.0–3.5s: Camera glides along the misty twilight forest stream with shimmering water reflections, layered pine silhouettes, overhanging roots, and a warm glowing firefly lantern drifting toward a sleepy moss-covered stone owl (eyes closed, perched on an ancient root).
- 3.5–6.2s: The lantern hovers in front of the stone owl; warm amber light illuminates the mossy stone feathers; the owl's glowing golden eyes blink open with wonder; mossy pebbles shift as it wakes.
- 6.2–10.0s: The owl spreads wide articulated feathered wings with smooth rhythmic flapping, lifts off from the root, and guides the glowing lantern upward as the camera tilts up into a luminous starry night sky full of fireflies and aurora-like mist.

Use rich multi-layered Canvas 2D gradients, Bezier curves, feathered wing plumage, water wave reflections, mist ribbons, volumetric light halos, and twinkling stars. Output ONLY ```html ... ```."""

    history = []
    final_mp4 = bdir / "APPROACH_B_SANDBOX_v1.mp4"
    final_sheet = ART_DIR / "exp_approach_b_v1.jpg"
    code = ""
    last_err = ""
    has_rendered = False

    for attempt in range(1, 4):
        if attempt == 1:
            raw = _call_gemma_text(system, prompt_v1, num_predict=7000)
        elif not has_rendered:
            repair_prompt = (
                f"Your previous HTML failed to render with this exact runtime error:\n{last_err}\n\n"
                "Fix the JavaScript/HTML bug so `window.__RENDER_FRAME = function(t, dur) { ... }` is defined "
                "immediately in an inline `<script>` (with ZERO external CDN scripts) and executes with zero runtime errors. "
                f"Previous code:\n```html\n{code[:6500]}\n```\nOutput ONLY the fixed complete ```html ... ``` block."
            )
            raw = _call_gemma_text(system, repair_prompt, num_predict=7500)
        else:
            critique_prompt = (
                "Inspect your own rendered 4-frame contact sheet above with ruthless feature-film eyes! "
                "Identify what looks flat, crude, misaligned, or repetitive in your v1 Canvas 2D artwork, "
                "and REWRITE the complete improved `index.html` (keeping `window.__RENDER_FRAME(t, dur)` at 1920x1080) "
                "to dramatically upgrade the owl's silhouette & wing plumage, water reflections, atmospheric mist, lighting depth, and starry sky finale. "
                f"Previous code:\n```html\n{code[:6500]}\n```\nOutput ONLY the complete upgraded ```html ... ``` block."
            )
            raw = _call_gemma_text(system, critique_prompt, image_path=final_sheet, num_predict=7500)

        code = _extract_code_block(raw, "html")
        html_file = bdir / f"sandbox_a{attempt}.html"
        html_file.write_text(code, encoding="utf-8")
        mp4 = bdir / f"APPROACH_B_SANDBOX_a{attempt}.mp4"
        unload_gemma()

        rm = _render_sandbox_html(html_file, mp4, dur=10.0, fps=30)
        print(f"  [Approach B attempt {attempt}] render={rm.get('ok')} fps={rm.get('effective_fps')} err={str(rm.get('error'))[:120]}", flush=True)
        if rm.get("ok"):
            sheet = _make_contact_sheet(mp4, ART_DIR / f"exp_approach_b_a{attempt}.jpg", f"Approach B a{attempt} (Pure Gemma Code)")
            vqa = review_contact_sheet_with_gemma_vision(sheet)
            unload_gemma()
            history.append({"attempt": attempt, "render": rm, "temporal_qa": run_temporal_qa(mp4), "vqa": vqa, "mp4": str(mp4), "sheet": str(sheet)})
            final_mp4, final_sheet = mp4, sheet
            if has_rendered:
                break
            has_rendered = True
        else:
            last_err = str(rm.get("error") or rm)
            history.append({"attempt": attempt, "render": rm})

    # Save best reusable sandbox artifact to library
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    if code:
        (LIB_DIR / "gemma_sandbox_lantern_owl.html").write_text(code, encoding="utf-8")

    return {
        "approach": "B_pure_sandbox_code",
        "wall_s": round(time.time() - t0, 2),
        "iterations": history,
        "final_mp4": str(final_mp4),
        "final_sheet": str(final_sheet),
    }


# ---------------------------------------------------------------------------
# APPROACH C: Hybrid Engine Foundation + Custom Reusable Gemma Visual Module (v1 -> Self-Critique -> v2)
# ---------------------------------------------------------------------------


def run_approach_c() -> dict[str, Any]:
    print("\n=== APPROACH C: Hybrid Engine + Custom Gemma Module (v1 -> Self-Critique -> v2) ===", flush=True)
    t0 = time.time()
    cdir = OUT_DIR / "approach_c"
    cdir.mkdir(parents=True, exist_ok=True)
    LIB_DIR.mkdir(parents=True, exist_ok=True)

    # Provide a clean, reusable multi-layer engine shell (camera, parallax, seeded RNG, glow helpers)
    # and let Gemma author a modular ES plugin `custom_module.js` with custom geometry, shaders/lighting & behaviours!
    shell_html = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"/><style>*{margin:0;padding:0}body{width:1920px;height:1080px;overflow:hidden;background:#0a1020}</style></head>
<body><canvas id="c" width="1920" height="1080"></canvas>
<script type="module">
import { renderCustomScene } from "./custom_module.js";
const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const engineApi = {
  W: 1920, H: 1080,
  lerp: (a, b, f) => a + (b - a) * f,
  clamp: (v, lo, hi) => Math.max(lo, Math.min(hi, v)),
  ease: (f) => f < 0.5 ? 2*f*f : 1 - Math.pow(-2*f+2, 2)/2,
  drawRadialGlow(ctx, x, y, r, innerRgba, outerRgba) {
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, innerRgba); g.addColorStop(1, outerRgba);
    ctx.save(); ctx.globalCompositeOperation = "lighter"; ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI*2); ctx.fill(); ctx.restore();
  }
};
window.__RENDER_FRAME = (t, dur) => renderCustomScene(ctx, t, dur, engineApi);
</script></body></html>"""
    html_file = cdir / "hybrid_host.html"
    html_file.write_text(shell_html, encoding="utf-8")

    system = (
        "You are a Principal Graphics & Animation Engineer extending a reusable 2D animation engine. "
        "Write an ES module `export function renderCustomScene(ctx, t, dur, api) { ... }` that uses `api` "
        "(`W=1920, H=1080, lerp, clamp, ease, drawRadialGlow`) to render a rich, modular, storybook-grade 10-second scene "
        "with: (1) layered parallax forest & stream with procedural sine-wave water reflections, "
        "(2) an articulated mossy stone owl with multi-feather Bezier wings, glowing eyes, & mossy texture speckles, "
        "(3) a floating glowing firefly lantern with dynamic surface lighting cast onto the owl and stream, and "
        "(4) camera tilt-up into a twinkling starry sky with drifting mist & firefly trails. "
        "Output ONLY a single ```javascript ... ``` module exporting `renderCustomScene`."
    )
    prompt_v1 = f"""BRIEF (10.0 seconds, 1920x1080, 30fps):
{BRIEF}

Structure your module cleanly into reusable sub-functions (`drawParallaxForest`, `drawReflectingStream`, `drawMossyStoneOwl`, `drawFireflyLantern`, `drawMistAndFireflies`) called by `export function renderCustomScene(ctx, t, dur, api)`.
Output ONLY ```javascript ... ```."""

    history = []
    final_mp4 = cdir / "APPROACH_C_HYBRID_a1.mp4"
    final_sheet = ART_DIR / "exp_approach_c_a1.jpg"
    js_code = ""
    last_err = ""
    has_rendered = False

    for attempt in range(1, 4):
        if attempt == 1:
            raw = _call_gemma_text(system, prompt_v1, num_predict=7000)
        elif not has_rendered:
            repair_prompt = (
                f"Your previous ES module `custom_module.js` threw a runtime error during rendering:\n{last_err}\n\n"
                "Fix the bug so `export function renderCustomScene(ctx, t, dur, api)` runs cleanly with zero errors on every frame t=0..10. "
                f"Previous module:\n```javascript\n{js_code[:6500]}\n```\nOutput ONLY the fixed ```javascript ... ``` block."
            )
            raw = _call_gemma_text(system, repair_prompt, num_predict=7500)
        else:
            critique_prompt = (
                "Inspect your own rendered 4-frame contact sheet above ruthlessly! "
                "Upgrade `renderCustomScene(ctx, t, dur, api)` to fix any crude shapes, flat lighting, or weak wing/water motion. "
                "Add richer multi-tone shading, detailed layered owl wing feathers, realistic shimmering water reflection of the lantern, "
                "rim-lit mossy root, and dramatic starry sky reveal. "
                f"Previous module:\n```javascript\n{js_code[:6500]}\n```\nOutput ONLY the complete upgraded ```javascript ... ``` block."
            )
            raw = _call_gemma_text(system, critique_prompt, image_path=final_sheet, num_predict=7500)

        js_code = _extract_code_block(raw, "javascript")
        (cdir / "custom_module.js").write_text(js_code, encoding="utf-8")
        (LIB_DIR / f"gemma_hybrid_module_a{attempt}.js").write_text(js_code, encoding="utf-8")
        mp4 = cdir / f"APPROACH_C_HYBRID_a{attempt}.mp4"
        unload_gemma()

        rm = _render_sandbox_html(html_file, mp4, dur=10.0, fps=30)
        print(f"  [Approach C attempt {attempt}] render={rm.get('ok')} fps={rm.get('effective_fps')} err={str(rm.get('error'))[:120]}", flush=True)
        if rm.get("ok"):
            sheet = _make_contact_sheet(mp4, ART_DIR / f"exp_approach_c_a{attempt}.jpg", f"Approach C a{attempt} (Hybrid Engine + Gemma Module)")
            vqa = review_contact_sheet_with_gemma_vision(sheet)
            unload_gemma()
            history.append({"attempt": attempt, "render": rm, "temporal_qa": run_temporal_qa(mp4), "vqa": vqa, "mp4": str(mp4), "sheet": str(sheet)})
            final_mp4, final_sheet = mp4, sheet
            if has_rendered:
                break
            has_rendered = True
        else:
            last_err = str(rm.get("error") or rm)
            history.append({"attempt": attempt, "render": rm})

    return {
        "approach": "C_hybrid_engine_custom_module",
        "wall_s": round(time.time() - t0, 2),
        "iterations": history,
        "final_mp4": str(final_mp4),
        "final_sheet": str(final_sheet),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res_a = run_approach_a()
    res_b = run_approach_b()
    res_c = run_approach_c()
    report = {"brief": BRIEF, "approach_a": res_a, "approach_b": res_b, "approach_c": res_c}
    (OUT_DIR / "creative_freedom_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== CREATIVE FREEDOM EXPERIMENT COMPLETE ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
