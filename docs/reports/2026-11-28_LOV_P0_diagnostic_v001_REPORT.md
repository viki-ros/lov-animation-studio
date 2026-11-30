# LOV P0 Diagnostic Report

**Human verdict: P0 candidate FAILED visual review. No fix was attempted during this diagnostic.**

Date: 2026-11-28. Repo: `/home/viki/.gemini/antigravity/scratch/lov_animation_studio`. Base Git HEAD: `166665fc5db99f61af90a3e03d218066955d10f2`. Uncommitted P0 implementation was inspected read-only. All diagnostic scripts, replay masks and contact strips were written outside the repo and existing assets under `/home/viki/Documents/Codex/2026-11-26/h/work/lov_p0_diagnostic/`. No GPU jobs, extraction, motion regeneration, source rerender overwrite, tests with repo caches, or pipeline edits occurred. The only Drive write is this report.

Candidate: [1080p render](https://drive.google.com/file/d/16XqdHMoCGHWU_owj6DrMl9mz3vT88yLv/view). [P0 comparison](https://drive.google.com/file/d/1rv-IcO0OF1x7dT7wxATRRzisTwfxC9Ba/view). Comparison parent was read back as `0AH7ujSsoOwWHUk9PVA`; this report is uploaded to that same parent.

## Main findings

1. **Clip stitching remains a dissolve, not pose alignment.** The 0.08s overlap simultaneously draws two independently generated poses. The code comment “Pose-Locked 2-Frame Seams / Zero Ghosting” is not supported by the implementation or inspected frames. No pixel correspondence, foot correspondence, landing-phase detection or seam optimization is performed.
2. **The scene has seven clip joins, zero actual loop wraps, and zero repeated primary sprite frame indices.** The observed resets are joins between reused action clips, not modulo loops. Optical-flow cadence repair cannot make those poses compatible.
3. **Canonical source scale does not match action phase or foot contact.** A shared source-pixel conversion leaves per-action silhouette changes and source lateral motion intact. In stationary mode, source foot drift is intentionally retained under a constant anchor.
4. **The bridge was generated from the full walk ending, but the candidate leaves the walk early.** At the 2.3s boundary the source-time target is 2.875s; its 57-frame 16fps source ends at 3.500s. The bridge start was extracted from the full source last frame. Pip hop variants also end before the full 3.5s source action; this can cut before landing. These facts establish endpoint mismatch risk, not a guarantee that every source must play to its end.
5. **Midground and character have identical camera transforms, but the far layer still contains the complete ground artwork.** Midground repeats part of that artwork at a different zoom/parallax. A visible floor feature need not be exclusively on the mid plane. Grounding is further weakened by broad procedural shadows and source foot motion.

## Measurement definitions and limitations

- Render: 1920×1080, 24fps, 240 frames; frame `n` is sampled at `n/24`, from 0 through 9.958333s. All reported screen deltas are final 1080p units, not the 960×540 comparison panels.
- Frame selection, roots and active opacity layers were evaluated from the **actual current compositor JavaScript** using Node. A second read-only Chrome replay loaded the original HTML and RGBA files and drew diagnostic actor-only alpha coverage on a temporary canvas using the same transforms, active opacities and foreground destination-out occlusion. This provides exact Canvas coverage rasterization, not a color-based segmentation of the compressed MP4. Decorative shadows, warm glow and prop are excluded from silhouette masks. Actual MP4 frames were used for visual strips.
- Silhouette threshold: alpha≥128. Foot/contact proxy: median X of opaque silhouette pixels in its lowest 3% of height (minimum 2px band), Y=max opaque Y. It is **not an anatomical left/right foot label**. Switching the dominant lowest foot can produce a large X jump without a body teleport. Alpha fade/foreground occlusion can change this proxy. Height is opaque bounding-box height; IoU uses unaligned screen masks.
- Boundary velocity: `v_before=p[t-1]-p[t-2]`, `v_after=p[t]-p[t-1]`, jump=`v_after-v_before`, in px/frame. This discrete second difference includes normal acceleration and camera movement.
- Duplicate ratio: consecutive full-resolution decoded **8-bit luma** pairs; exact=mean absolute difference (MAD) 0, near=MAD≤0.5. Lossy H.264 can make intended repeats differ at pixel level; near ratio includes intended holds and a mostly static background. Neither ratio proves content-deduplication nor character-local stillness.
- Native PNGs were not regenerated. 57 frames for four Barnaby actions is backed by existing benchmark JSON; Pip scripts request 57; bridge requests 29. Actual encoded files and the exact `fps=16` resampling output were counted. “Native” below means that provenance, not reconstruction of the original lossless PNG identities.
- Ground-contact labels are not stored by this pipeline. Walk plant measurements therefore use explicitly defined, provisional toe-feature candidates, rather than claiming certified stance phases.

## 1. Exact P0 candidate implementation

### Cadence and optical flow

**No content-adaptive deduplicator is used.** `fps=16` is applied first to the encoded 24fps sources. It selects frames on a uniform 16fps time grid; it does not compare image content, use `mpdecimate`, validate original duplicate phase, or recover the raw Wan PNGs. Thus 86 encoded frames become 57 time-sampled frames, and 44 become 29, before retiming. Near-repeat residuals are measured below.

FFmpeg version: `6.1.1-3ubuntu5`. Optical flow is FFmpeg motion-compensated interpolation, **not RIFE or a neural model**. Exact filter builder:

```python
"""Fixed-source registration and cadence preparation for painted RGBA motion clips."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter


def prepare_cadence(
    source: Path,
    output: Path,
    *,
    native_fps: float = 16,
    fps: float = 24,
    speed: float = 1,
    duration_s: float | None = None,
) -> float:
    """Recover the known Wan cadence, then motion-interpolate at the exact requested speed.

    Interpolate studio RGB before matting. Never interpolate straight-alpha sprites
    or use alpha crossfades as a substitute for in-between animation.
    """
    if min(native_fps, fps, speed) <= 0:
        raise ValueError("Frame rates and playback speed must be positive")
    if duration_s is None:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(source)],
            capture_output=True,
            text=True,
            check=True,
        )
        duration_s = (
            round(float(json.loads(probe.stdout)["format"]["duration"]) * native_fps) / native_fps / speed
        )
    if duration_s <= 0:
        raise ValueError("Motion duration must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    filters = [
        f"fps={native_fps}",
        "tpad=stop_mode=clone:stop_duration=0.25",
        "settb=AVTB",
        f"setpts=PTS/{speed:.12g}",
        f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1",
        "tpad=stop_mode=clone:stop_duration=0.25",
    ]
    if duration_s is not None:
        filters.append(f"trim=end_frame={math.ceil(duration_s * fps) + 1}")
    filters.append("setpts=PTS-STARTPTS")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-i",
            str(source),
            "-vf",
            ",".join(filters),
            "-an",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            str(output),
        ],
        check=True,
    )
    return duration_s


```

`mc_mode=aobmc` selects adaptive overlapped block motion compensation; `vsbmc=1` enables variable-size block motion compensation. Other FFmpeg filter parameters use installed-version defaults. The first `tpad` supplies endpoint clones; the second supplies terminal frames, so interpolation does not guarantee new motion at padded endpoints. The `trim` keeps `ceil(duration*24)+1` presentation frames, including a guard sample. FFV1 intermediates are RGB/video-color data before BiRefNet; stored sprites are never motion-interpolated.

**Reproducibility caveat:** current preparer SHA256 `dab4150378c641c4ab463c97a77e71f1100096fc879e2038a7041f86dc9df8aa`; stored preparation receipt SHA(s) `82841a9b0f47988fc746415ea423eaef03aac4153f9f8f5451142b35467f05c0`. They differ. The current checkout is not a byte-identical snapshot of every source file at candidate preparation time. Exact existing frame counts and stored scene/metadata are authoritative for this report; current source is quoted as current source, not falsely certified as historical bytes. The prior run included a later metadata-duration/default-duration adjustment; no archived full historical preparer source is present in these receipts.

### Output index → sprite frame

The renderer calls `window.renderFrame(n / fps)` for `n=0..239`. The exact runtime mapping is:
```javascript
function sampleClip(clip, t) {
  const dur = Math.max(0.05, clip.end_s - clip.start_s);
  const u = clamp((t - clip.start_s) / dur, 0, 1);
  // Linear root velocity during walks (zero sliding!), smoothstep on short moves
  let x = lerp(clip.x_start, clip.x_end, u);
  const y = clip.y_ground;
  const asset = SCENE.assets[clip.asset_id];
  const frames = ASSET_FRAMES[clip.asset_id] || [];
  const fps = (asset && asset.fps) || 24;
  const reg = asset && asset.registration;
  const registered = reg && reg.version === 2;
  const clock = Math.max(0, t-clip.start_s) * (registered ? (clip.clock_rate ?? 1) : (clip.speed || 1));
  const sample = clamp(clock * fps, 0, Math.max(0, frames.length-1));
  const rawIdx = Math.floor(sample+1e-8);
  const fIdx = clamp(rawIdx, 0, Math.max(0, frames.length - 1));
  const fMeta = (asset && asset.frames && asset.frames[fIdx]) || { lift_px: 0 };
  const sock = (asset && asset.hand_socket_norm) || [0.18, -0.36];
  const drawSz = 520 * (clip.scale || 1.0);
  const facing = (clip.facing || 1) >= 0 ? 1 : -1;
  let anchorX = drawSz*0.5, anchorY = drawSz*0.92;
  let spriteW = drawSz, spriteH = drawSz;
  let lift = fMeta.lift_px || 0;
  if (registered && frames[fIdx]) {
    const unit = reg.display_height_px/reg.canonical_height_px*(clip.scale || 1);
    const i = Math.floor(sample), j = Math.min(i+1, asset.frames.length-1);
    const root = lerp(asset.frames[i].root_x_px, asset.frames[j].root_x_px, sample-i);
    const first = asset.frames[0].root_x_px;
    x = clip.x_start + (reg.root_mode === "walk" ? facing*unit*(root-first) : 0);
    anchorX = (reg.root_mode === "stationary" ? reg.anchor_px[0] : root)*unit;
    anchorY = reg.anchor_px[1]*unit;
    spriteW = frames[fIdx].width*unit; spriteH = frames[fIdx].height*unit;
    lift = (fMeta.lift_source_px || 0)*unit/(clip.scale || 1);
  }
  return {
    img: frames[fIdx], anchorX, anchorY, spriteW, spriteH,
    x, y,
    scale: clip.scale || 1.0,
    facing,
    drawSz,
    lift_px: lift,
    handX: x + facing * sock[0] * drawSz,
    handY: y + sock[1] * drawSz - lift * (clip.scale || 1.0),
  };
}

```

For v2: `clock=max(0,n/24-start_s)*(clock_rate??1)`; `sample=clamp(clock*asset.fps,0,N-1)`; `fIdx=floor(sample+1e-8)`. Here fps=24 and clock_rate=1; `clip.speed` is already baked into prepared RGB. Non-grid starts (e.g. 2.3s) produce a fractional initial sample, then advance one index per scene frame. Root X interpolates at fractional `sample` while the image is floored. There is **no modulo**, and no automatic clip looping. Frames clamp after N−1. In this 240-frame scene no primary image index repeats.

### Extraction, root and seam behavior

Registration uses an alpha>8 union with 8px padding; source alpha>80 measures feet and initial heights. Root filter is Savitzky–Golay (`window=round(fps*.25)|1`, 7 at24fps; polynomial order2). Anchor X is median foot X; ground Y is the85th percentile bottom Y. Stationary mode keeps that anchor constant. Walk/in_place smooth X; Y root remains constant (smoothed source Y only controls lift/shadow/socket metadata). Canonical height is median **first-frame silhouette height** over jobs sharing an actor, not a per-pose geometric calibration. Pip=255px, Barnaby=286px.

The candidate runner clones old action timings, speed variants and environment, applies source-tracked root paths and reuses old hand sockets. It does not run a new pose-seam optimizer; it bypasses timeline generation by applying roots to the old scene directly. Walk endpoints therefore change, while clip boundaries remain fixed. The bridge uses `in_place` and removes smoothed source translation; other stationary clips retain source lateral motion. Matting still runs per frame; alpha is eroded5×5, blurred3×3, with Telea RGB bleed. Fixed union crops do not imply temporally identical silhouettes.

### Exact changes and source snapshot

#### `scripts/extract_motion_assets.py`

```diff
diff --git a/scripts/extract_motion_assets.py b/scripts/extract_motion_assets.py
index 13eb0d2..f50020c 100644
--- a/scripts/extract_motion_assets.py
+++ b/scripts/extract_motion_assets.py
@@ -17,10 +17,7 @@ from pathlib import Path
 
 import cv2
 import numpy as np
-import torch
 from PIL import Image
-from torchvision import transforms
-from transformers import AutoModelForImageSegmentation
 
 
 def _decontaminate_rgba(rgb: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
@@ -38,31 +35,34 @@ def _decontaminate_rgba(rgb: np.ndarray, alpha_u8: np.ndarray) -> np.ndarray:
     return np.dstack([clean_rgb, soft_a])
 
 
-def _extract_one(model, tfm, inp_dtype, mp4_path: Path, out_dir: Path, max_frames: int = 84) -> dict:
-    t0 = time.time()
-    out_dir.mkdir(parents=True, exist_ok=True)
+def _segment_one(model, tfm, inp_dtype, mp4_path: Path, max_frames: int | None = None) -> dict:
     cap = cv2.VideoCapture(str(mp4_path))
-    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
-    frames_rgb: list[np.ndarray] = []
-    while len(frames_rgb) < max_frames:
-        ok, fr = cap.read()
+    fps = cap.get(cv2.CAP_PROP_FPS)
+    frames_rgb = []
+    while max_frames is None or len(frames_rgb) < max_frames:
+        ok, frame = cap.read()
         if not ok:
             break
-        frames_rgb.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
+        frames_rgb.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
     cap.release()
-    if not frames_rgb:
-        raise RuntimeError(f"No frames read from {mp4_path}")
-
+    if not frames_rgb or fps <= 0:
+        raise RuntimeError(f"No valid frames read from {mp4_path}")
     h, w = frames_rgb[0].shape[:2]
+    import torch
+
     raw_alphas: list[np.ndarray] = []
     for rgb in frames_rgb:
         im = Image.fromarray(rgb)
         inp = tfm(im).unsqueeze(0).to("cuda", dtype=inp_dtype)
         with torch.no_grad():
             pred = model(inp)[-1].sigmoid().float().cpu()[0, 0].numpy()
-        a_u8 = np.clip(cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR) * 255.0, 0, 255).astype(np.uint8)
+        a_u8 = np.clip(cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR) * 255.0, 0, 255).astype(
+            np.uint8
+        )
         # Keep only largest connected foreground component (eliminates stray studio shadow specks!)
-        num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats((a_u8 > 90).astype(np.uint8), connectivity=8)
+        num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(
+            (a_u8 > 90).astype(np.uint8), connectivity=8
+        )
         if num_lbl > 1:
             areas = stats[1:, cv2.CC_STAT_AREA]
             best_lbl = 1 + int(np.argmax(areas))
@@ -71,104 +71,104 @@ def _extract_one(model, tfm, inp_dtype, mp4_path: Path, out_dir: Path, max_frame
             a_u8 = cv2.bitwise_and(a_u8, keep)
         raw_alphas.append(a_u8)
 
-    # Temporal alpha stabilization: 3-frame weighted average (0.20, 0.60, 0.20) suppresses edge chatter!
-    n = len(raw_alphas)
-    stab_alphas: list[np.ndarray] = []
-    alpha_deltas: list[float] = []
-    for i in range(n):
-        a_prev = raw_alphas[max(0, i - 1)].astype(np.float32)
-        a_curr = raw_alphas[i].astype(np.float32)
-        a_next = raw_alphas[min(n - 1, i + 1)].astype(np.float32)
-        blended = np.clip(0.20 * a_prev + 0.60 * a_curr + 0.20 * a_next, 0, 255).astype(np.uint8)
-        stab_alphas.append(blended)
-        if i > 0:
-            alpha_deltas.append(float(np.mean(np.abs(blended.astype(np.float32) - stab_alphas[i - 1].astype(np.float32)))))
-
-    # Compute per-frame foot anchor & save tightly cropped, foot-normalized 440x440 RGBA frames!
-    canvas_sz = 440
-    meta_frames = []
-    # Smooth foot_y across clip so grounded contact doesn't micro-jitter (preserve real jump lifts!)
-    raw_feet = []
-    for a_u8 in stab_alphas:
-        ys, xs = np.where(a_u8 > 80)
-        if len(xs) > 50:
-            x0, x1 = int(xs.min()), int(xs.max())
-            y0, y1 = int(ys.min()), int(ys.max())
-            # Foot center X = median X of bottom 15% of character silhouette
-            bot_mask = ys >= (y1 - max(8, int((y1 - y0) * 0.15)))
-            fx = float(np.median(xs[bot_mask])) if np.any(bot_mask) else (x0 + x1) * 0.5
-            raw_feet.append((fx, float(y1), x0, y0, x1, y1))
-        else:
-            raw_feet.append((w * 0.5, h * 0.85, 0, 0, w - 1, h - 1))
-
-    # Ground baseline = 85th percentile of foot Y (lowest on screen = standing on ground)
-    ground_ref_y = float(np.percentile([f[1] for f in raw_feet], 85))
-    char_ref_h = float(np.median([max(40, f[5] - f[3]) for f in raw_feet]))
-    scale = (canvas_sz * 0.72) / max(1.0, char_ref_h)
-
-    for i, (rgb, a_u8, (fx, fy, x0, y0, x1, y1)) in enumerate(zip(frames_rgb, stab_alphas, raw_feet)):
-        rgba = _decontaminate_rgba(rgb, a_u8)
-        crop = Image.fromarray(rgba[y0 : y1 + 1, x0 : x1 + 1], mode="RGBA")
-        nw = max(1, int(round(crop.width * scale)))
-        nh = max(1, int(round(crop.height * scale)))
-        resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
-
-        # Place character on 440x440 canvas with foot center horizontally at x=220
-        # and vertically lifted above ground_ref_y (so jumps naturally rise & landings sit at y=405!)
-        tile = Image.new("RGBA", (canvas_sz, canvas_sz), (0, 0, 0, 0))
-        foot_in_crop_x = (fx - x0) * scale
-        lift_px = max(0.0, (ground_ref_y - fy) * scale)
-        px = int(round(canvas_sz * 0.5 - foot_in_crop_x))
-        py = int(round(canvas_sz * 0.92 - nh - lift_px))
-        tile.paste(resized, (px, py), resized)
-        fname = f"f_{i:04d}.png"
-        tile.save(out_dir / fname)
-        meta_frames.append({
-            "file": fname,
-            "src_foot_x_norm": round(fx / w, 4),
-            "src_foot_y_norm": round(fy / h, 4),
-            "lift_px": round(lift_px, 1),
-        })
+    return {"rgb": frames_rgb, "alphas": raw_alphas, "fps": fps}
+
+
+def _save_registered(segmented: dict, job: dict, canonical_height: float) -> dict:
+    from lov_anim.motion_assets import registration_plan
 
+    out_dir = Path(job["out_dir"])
+    out_dir.mkdir(parents=True, exist_ok=True)
+    alphas, rgbs, fps = segmented["alphas"], segmented["rgb"], segmented["fps"]
+    registration, frames = registration_plan(
+        alphas, fps, canonical_height, job.get("root_mode", "stationary")
+    )
+    x0, y0, x1, y1 = registration["union_box"]
+    for i, (rgb, alpha) in enumerate(zip(rgbs, alphas, strict=True)):
+        rgba = _decontaminate_rgba(rgb, alpha)
+        name = f"f_{i:04d}.png"
+        # Direct RGBA save: pasting with its own alpha would square transparency.
+        Image.fromarray(rgba[y0:y1, x0:x1]).save(out_dir / name)
+        frames[i].update(file=name, source_time_s=i / fps * float(job.get("playback_speed", 1)))
     meta = {
         "asset_id": out_dir.name,
-        "source_mp4": str(mp4_path),
-        "fps": round(fps, 2),
-        "num_frames": n,
-        "duration_s": round(n / fps, 3),
-        "canvas_size": canvas_sz,
-        "foot_anchor_norm": [0.5, 0.92],
-        "mean_temporal_alpha_delta": round(float(np.mean(alpha_deltas)) if alpha_deltas else 0.0, 2),
-        "extract_wall_s": round(time.time() - t0, 2),
-        "frames": meta_frames,
+        "source_mp4": job.get("source_mp4", job["mp4_path"]),
+        "prepared_mp4": job["mp4_path"],
+        "source_fps": float(job.get("native_fps", 16)),
+        "fps": fps,
+        "num_frames": len(frames),
+        "duration_s": float(job.get("duration_s", len(frames) / fps)),
+        "playback_speed": float(job.get("playback_speed", 1)),
+        "registration": registration,
+        "frames": frames,
     }
-    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
-    print(f"[EXTRACT] {out_dir.name}: {n} RGBA frames in {meta['extract_wall_s']}s (alpha_delta={meta['mean_temporal_alpha_delta']})", flush=True)
+    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
+    print(
+        f"[EXTRACT] {out_dir.name}: {len(frames)} fixed-union RGBA frames; canonical_h={canonical_height:.2f}",
+        flush=True,
+    )
     return meta
 
 
 def main() -> None:
+    import torch
+    from torchvision import transforms
+    from transformers import AutoModelForImageSegmentation
+
+    from lov_anim.director import unload_gemma
+    from lov_anim.motion_assets import measure_silhouette, prepare_cadence
+
     jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
+    for job in jobs:
+        if not job.get("prepared_cadence"):
+            source = Path(job["mp4_path"])
+            prepared = Path(job["out_dir"]).parent / "prepared" / (Path(job["out_dir"]).name + ".mkv")
+            span = prepare_cadence(
+                source,
+                prepared,
+                native_fps=float(job.get("native_fps", 16)),
+                speed=float(job.get("playback_speed", 1)),
+                duration_s=job.get("duration_s"),
+            )
+            job.update(source_mp4=str(source), mp4_path=str(prepared), prepared_cadence=True, duration_s=span)
+    unload_gemma()  # Mandatory before model loading; never share the 16GB budget.
     print(f"[EXTRACT_WORKER] Loading BiRefNet for {len(jobs)} motion assets...", flush=True)
     model = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True)
     model.to("cuda").eval()
     inp_dtype = next(model.parameters()).dtype
-    tfm = transforms.Compose([
-        transforms.Resize((1024, 1024)),
-        transforms.ToTensor(),
-        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
-    ])
-    results = []
+    tfm = transforms.Compose(
+        [
+            transforms.Resize((1024, 1024)),
+            transforms.ToTensor(),
+            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
+        ]
+    )
+    segmented = []
+    t0 = time.time()
     try:
-        for j in jobs:
-            meta = _extract_one(model, tfm, inp_dtype, Path(j["mp4_path"]), Path(j["out_dir"]), int(j.get("max_frames", 84)))
-            results.append(meta)
+        for job in jobs:
+            segmented.append(
+                _segment_one(model, tfm, inp_dtype, Path(job["mp4_path"]), job.get("max_frames"))
+            )
     finally:
         del model
         gc.collect()
         torch.cuda.empty_cache()
-    Path(sys.argv[2]).write_text(json.dumps(results, indent=2), encoding="utf-8")
+    # One character scale, measured from initial reference poses across its clips.
+    heights = {}
+    for job, clip in zip(jobs, segmented, strict=True):
+        actor = job.get("actor", Path(job["out_dir"]).name)
+        m = measure_silhouette(clip["alphas"][0])
+        heights.setdefault(actor, []).append(m[5] - m[3] + 1)
+    results = []
+    for job, clip in zip(jobs, segmented, strict=True):
+        actor = job.get("actor", Path(job["out_dir"]).name)
+        height = float(job.get("canonical_height_px") or np.median(heights[actor]))
+        results.append(_save_registered(clip, job, height))
+    Path(sys.argv[2]).write_text(json.dumps(results, indent=2))
+    print(f"[EXTRACT_WORKER] Completed in {time.time() - t0:.2f}s", flush=True)
 
 
 if __name__ == "__main__":
+    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
     main()
```

#### `src/lov_anim/engines/motion_graph.py`

```diff
diff --git a/src/lov_anim/engines/motion_graph.py b/src/lov_anim/engines/motion_graph.py
index 58f03e3..149c0d4 100644
--- a/src/lov_anim/engines/motion_graph.py
+++ b/src/lov_anim/engines/motion_graph.py
@@ -12,9 +12,11 @@ Replaces naive crossfades between incompatible poses with:
 from __future__ import annotations
 
 import json
-from dataclasses import asdict, dataclass
+import math
+from collections.abc import Callable
+from dataclasses import dataclass
 from pathlib import Path
-from typing import Any, Callable
+from typing import Any
 
 
 @dataclass
@@ -31,6 +33,8 @@ class MotionNode:
     is_transition: bool
     dir_path: str
     frames: list[dict[str, Any]]
+    registration: dict[str, Any] | None = None
+    playback_speed: float = 1.0
 
     def to_runtime_dict(self) -> dict[str, Any]:
         return {
@@ -42,6 +46,9 @@ class MotionNode:
             "end_pose": self.end_pose,
             "hand_socket_norm": self.hand_socket_norm,
             "frames": self.frames,
+            "registration": self.registration,
+            "playback_speed": self.playback_speed,
+            "duration_s": self.duration_s,
         }
 
 
@@ -68,7 +75,20 @@ class MotionGraph:
         fps = float(meta["fps"])
 
         # Auto-derive root horizontal velocity from tracked source foot displacement
-        if override_vx_px_s is not None:
+        registration = meta.get("registration")
+        if registration and registration.get("version") == 2:
+            unit = float(registration["display_height_px"]) / float(registration["canonical_height_px"])
+            travel = float(frames[-1]["root_x_px"]) - float(frames[0]["root_x_px"])
+            vx = (
+                travel * unit / max(1 / fps, (len(frames) - 1) / fps)
+                if registration["root_mode"] == "walk"
+                else 0.0
+            )
+            if override_vx_px_s is not None and not math.isclose(float(override_vx_px_s), vx, abs_tol=0.1):
+                raise ValueError(
+                    "Root velocity override would slide a registered sprite; retime/re-stage it instead"
+                )
+        elif override_vx_px_s is not None:
             vx = float(override_vx_px_s)
         elif len(frames) >= 2:
             dx_norm = abs(float(frames[-1]["src_foot_x_norm"]) - float(frames[0]["src_foot_x_norm"]))
@@ -90,10 +110,59 @@ class MotionGraph:
             is_transition=is_transition,
             dir_path=str(adir),
             frames=frames,
+            registration=registration,
+            playback_speed=float(meta.get("playback_speed", 1)),
         )
         self.nodes[asset_id] = node
         return node
 
+    @staticmethod
+    def root_x_at(node: MotionNode, time_s: float) -> float:
+        index = max(0.0, min(len(node.frames) - 1, time_s * node.fps))
+        i = math.floor(index)
+        j = min(i + 1, len(node.frames) - 1)
+        u = index - i
+        return float(node.frames[i]["root_x_px"]) * (1 - u) + float(node.frames[j]["root_x_px"]) * u
+
+    def apply_tracked_root(
+        self,
+        clip: dict[str, Any],
+        node: MotionNode,
+        x_start: float,
+        x_bounds: tuple[float, float] | None = None,
+    ) -> None:
+        reg = node.registration
+        if not reg or reg.get("version") != 2:
+            raise ValueError("Tracked root requires fixed-union registration metadata")
+        requested = float(clip.get("speed", 1))
+        if not math.isclose(requested, node.playback_speed, abs_tol=1e-6):
+            raise ValueError(
+                "Prepare RGB at this exact playback speed before matting; fractional frame skipping is disabled"
+            )
+        clip["clock_rate"] = 1.0
+        clip["root_policy"] = reg["root_mode"]
+        clip["x_start"] = x_start
+        unit = float(reg["display_height_px"]) / float(reg["canonical_height_px"]) * float(clip["scale"])
+        direction = 1 if clip.get("facing", 1) >= 0 else -1
+        initial = self.root_x_at(node, 0)
+        span = float(clip["end_s"]) - float(clip["start_s"])
+        end = self.root_x_at(node, span)
+        delta = direction * unit * (end - initial) if reg["root_mode"] == "walk" else 0.0
+        clip["x_end"] = x_start + delta
+        if x_bounds:
+            positions = (
+                [
+                    x_start + direction * unit * (self.root_x_at(node, min(span, i / node.fps)) - initial)
+                    for i in range(min(len(node.frames), math.ceil(span * node.fps) + 1))
+                ]
+                if reg["root_mode"] == "walk"
+                else [x_start]
+            )
+            if min(positions) < x_bounds[0] or max(positions) > x_bounds[1]:
+                raise ValueError(
+                    "Tracked walk leaves stage bounds; restage instead of clamping/sliding the feet"
+                )
+
     def find_transition(self, actor: str, from_pose: str, to_pose: str) -> MotionNode | None:
         for n in self.nodes.values():
             if n.actor == actor and n.is_transition and n.start_pose == from_pose and n.end_pose == to_pose:
@@ -128,17 +197,24 @@ class MotionGraph:
             node = self.nodes[aid]
             step_facing = int(step.get("facing", facing))
             speed = float(step.get("speed", 1.0))
-            dur = float(step.get("duration_s", node.duration_s / max(0.25, speed)))
+            default_duration = node.duration_s if node.registration else node.duration_s / max(0.25, speed)
+            dur = float(step.get("duration_s", default_duration))
+            if node.actor != actor or speed <= 0 or dur <= 0:
+                raise ValueError("Motion action needs a matching actor, positive duration and positive speed")
 
             # Check pose compatibility with previous node!
             if prev_node is not None:
                 if prev_node.end_pose == node.start_pose:
-                    trans_log.append({
-                        "actor": actor, "t": round(cur_t, 2),
-                        "from": prev_node.asset_id, "to": node.asset_id,
-                        "poses": f"{prev_node.end_pose} -> {node.start_pose}",
-                        "method": "pose_locked_seam_2f",
-                    })
+                    trans_log.append(
+                        {
+                            "actor": actor,
+                            "t": round(cur_t, 2),
+                            "from": prev_node.asset_id,
+                            "to": node.asset_id,
+                            "poses": f"{prev_node.end_pose} -> {node.start_pose}",
+                            "method": "pose_locked_seam_2f",
+                        }
+                    )
                 else:
                     # Incompatible poses! Look up cached transition clip first
                     t_node = self.find_transition(actor, prev_node.end_pose, node.start_pose)
@@ -152,27 +228,37 @@ class MotionGraph:
                         method = "fallback_crossfade"
 
                     if t_node is not None:
-                        t_dur = min(1.2, t_node.duration_s)
-                        compiled.append({
-                            "asset_id": t_node.asset_id,
-                            "start_s": round(cur_t, 3),
-                            "end_s": round(cur_t + t_dur, 3),
-                            "x_start": round(cur_x, 1),
-                            "x_end": round(cur_x, 1),
-                            "y_ground": round(y_clamped, 1),
-                            "scale": round(scale, 3),
-                            "facing": step_facing,
-                            "speed": round(t_node.duration_s / max(0.2, t_dur), 3),
-                            "seam_s": 0.08,
-                            "is_transition": True,
-                        })
-                        trans_log.append({
-                            "actor": actor, "t": round(cur_t, 2),
-                            "from": prev_node.asset_id, "to": node.asset_id,
-                            "bridge": t_node.asset_id,
-                            "poses": f"{prev_node.end_pose} -> {node.start_pose}",
-                            "method": method,
-                        })
+                        t_dur = t_node.duration_s if t_node.registration else min(1.2, t_node.duration_s)
+                        compiled.append(
+                            {
+                                "asset_id": t_node.asset_id,
+                                "start_s": round(cur_t, 3),
+                                "end_s": round(cur_t + t_dur, 3),
+                                "x_start": round(cur_x, 1),
+                                "x_end": round(cur_x, 1),
+                                "y_ground": round(y_clamped, 1),
+                                "scale": round(scale, 3),
+                                "facing": step_facing,
+                                "speed": t_node.playback_speed
+                                if t_node.registration
+                                else round(t_node.duration_s / max(0.2, t_dur), 3),
+                                "seam_s": 0.08,
+                                "is_transition": True,
+                            }
+                        )
+                        if t_node.registration:
+                            self.apply_tracked_root(compiled[-1], t_node, cur_x, x_bounds)
+                        trans_log.append(
+                            {
+                                "actor": actor,
+                                "t": round(cur_t, 2),
+                                "from": prev_node.asset_id,
+                                "to": node.asset_id,
+                                "bridge": t_node.asset_id,
+                                "poses": f"{prev_node.end_pose} -> {node.start_pose}",
+                                "method": method,
+                            }
+                        )
                         cur_t += t_dur
 
             # Root velocity matching: advance x by exact asset foot travel velocity (zero foot sliding!)
@@ -180,19 +266,26 @@ class MotionGraph:
             dx = step_facing * vx * dur * scale
             next_x = max(x_bounds[0], min(x_bounds[1], cur_x + dx))
 
-            compiled.append({
-                "asset_id": node.asset_id,
-                "start_s": round(cur_t, 3),
-                "end_s": round(cur_t + dur, 3),
-                "x_start": round(cur_x, 1),
-                "x_end": round(next_x, 1),
-                "y_ground": round(y_clamped, 1),
-                "scale": round(scale, 3),
-                "facing": step_facing,
-                "speed": round(speed, 3),
-                "seam_s": 0.08,  # Tight 2-frame pose-locked seam (ZERO ghost crossfades!)
-                "is_transition": False,
-            })
+            compiled.append(
+                {
+                    "asset_id": node.asset_id,
+                    "start_s": round(cur_t, 3),
+                    "end_s": round(cur_t + dur, 3),
+                    "x_start": round(cur_x, 1),
+                    "x_end": round(next_x, 1),
+                    "y_ground": round(y_clamped, 1),
+                    "scale": round(scale, 3),
+                    "facing": step_facing,
+                    "speed": round(speed, 3),
+                    "seam_s": 0.08,  # Tight 2-frame pose-locked seam (ZERO ghost crossfades!)
+                    "is_transition": False,
+                }
+            )
+            if node.registration:
+                if "vx_override" in step:
+                    raise ValueError("Registered motion cannot override tracked velocity")
+                self.apply_tracked_root(compiled[-1], node, cur_x, x_bounds)
+                next_x = compiled[-1]["x_end"]
             cur_t += dur
             cur_x = next_x
             prev_node = node
```

#### `runtime/motion_graph_compositor.html`

```diff
diff --git a/runtime/motion_graph_compositor.html b/runtime/motion_graph_compositor.html
index b663adf..465c4cd 100644
--- a/runtime/motion_graph_compositor.html
+++ b/runtime/motion_graph_compositor.html
@@ -83,26 +83,44 @@ function sampleClip(clip, t) {
   const dur = Math.max(0.05, clip.end_s - clip.start_s);
   const u = clamp((t - clip.start_s) / dur, 0, 1);
   // Linear root velocity during walks (zero sliding!), smoothstep on short moves
-  const x = lerp(clip.x_start, clip.x_end, u);
+  let x = lerp(clip.x_start, clip.x_end, u);
   const y = clip.y_ground;
   const asset = SCENE.assets[clip.asset_id];
   const frames = ASSET_FRAMES[clip.asset_id] || [];
   const fps = (asset && asset.fps) || 24;
-  const rawIdx = Math.floor((t - clip.start_s) * fps * (clip.speed || 1.0));
+  const reg = asset && asset.registration;
+  const registered = reg && reg.version === 2;
+  const clock = Math.max(0, t-clip.start_s) * (registered ? (clip.clock_rate ?? 1) : (clip.speed || 1));
+  const sample = clamp(clock * fps, 0, Math.max(0, frames.length-1));
+  const rawIdx = Math.floor(sample+1e-8);
   const fIdx = clamp(rawIdx, 0, Math.max(0, frames.length - 1));
   const fMeta = (asset && asset.frames && asset.frames[fIdx]) || { lift_px: 0 };
   const sock = (asset && asset.hand_socket_norm) || [0.18, -0.36];
   const drawSz = 520 * (clip.scale || 1.0);
   const facing = (clip.facing || 1) >= 0 ? 1 : -1;
+  let anchorX = drawSz*0.5, anchorY = drawSz*0.92;
+  let spriteW = drawSz, spriteH = drawSz;
+  let lift = fMeta.lift_px || 0;
+  if (registered && frames[fIdx]) {
+    const unit = reg.display_height_px/reg.canonical_height_px*(clip.scale || 1);
+    const i = Math.floor(sample), j = Math.min(i+1, asset.frames.length-1);
+    const root = lerp(asset.frames[i].root_x_px, asset.frames[j].root_x_px, sample-i);
+    const first = asset.frames[0].root_x_px;
+    x = clip.x_start + (reg.root_mode === "walk" ? facing*unit*(root-first) : 0);
+    anchorX = (reg.root_mode === "stationary" ? reg.anchor_px[0] : root)*unit;
+    anchorY = reg.anchor_px[1]*unit;
+    spriteW = frames[fIdx].width*unit; spriteH = frames[fIdx].height*unit;
+    lift = (fMeta.lift_source_px || 0)*unit/(clip.scale || 1);
+  }
   return {
-    img: frames[fIdx],
+    img: frames[fIdx], anchorX, anchorY, spriteW, spriteH,
     x, y,
     scale: clip.scale || 1.0,
     facing,
     drawSz,
-    lift_px: fMeta.lift_px || 0,
+    lift_px: lift,
     handX: x + facing * sock[0] * drawSz,
-    handY: y + sock[1] * drawSz - (fMeta.lift_px || 0) * (clip.scale || 1.0),
+    handY: y + sock[1] * drawSz - lift * (clip.scale || 1.0),
   };
 }
 
@@ -131,7 +149,7 @@ function drawSpriteWithEnvLight(st, alpha, lighting) {
   ctx.translate(st.x, st.y);
   ctx.scale(st.facing, 1);
   if (lighting && lighting.sprite_filter) ctx.filter = lighting.sprite_filter;
-  ctx.drawImage(st.img, -st.drawSz * 0.5, -st.drawSz * 0.92, st.drawSz, st.drawSz);
+  ctx.drawImage(st.img, -st.anchorX, -st.anchorY, st.spriteW, st.spriteH);
   ctx.restore();
 
   // 3. Subtle Warm Environmental Key Rim Halo (unifies sprite into twilight/sunset lighting!)
@@ -205,6 +223,13 @@ function drawAtmosphere(lighting, cam, t) {
 }
 
 window.loadScene = async function(scene) {
+  for (const actor of scene.actors || []) for (const clip of actor.clips || []) {
+    const asset = scene.assets[clip.asset_id];
+    if (asset.registration?.version === 2 &&
+        (Math.abs(asset.fps-scene.fps)>1e-6 || Math.abs((clip.speed ?? 1)-asset.playback_speed)>1e-6)) {
+      throw new Error("Registered motion requires exact-speed presentation frames at scene FPS");
+    }
+  }
   SCENE = scene;
   const loads = [];
   const env = scene.environment || {};
```

#### New untracked file `scripts/run_motion_jitter_comparison.py` — complete current logic

```python
"""Controlled P0 comparison. Reads the frozen V1 scene; never overwrites its cache/video."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

from lov_anim.director import unload_gemma
from lov_anim.motion_assets import prepare_cadence

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "output" / "motion_jitter_p0"
BASELINE = ROOT.parent / "output" / "motion_graph_benchmark"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare() -> tuple[dict, list[dict]]:
    scene = json.loads((BASELINE / "mg_v1_spec.json").read_text())
    jobs = {}
    for actor in scene["actors"]:
        for clip in actor["clips"]:
            aid, speed = clip["asset_id"], clip.get("speed", 1)
            variant = f"{aid}__speed_{speed:g}"
            asset = scene["assets"][aid]
            meta = json.loads((Path(asset["dir_url"][7:]) / "meta.json").read_text())
            duration = clip["end_s"] - clip["start_s"]
            moving = abs(clip["x_end"] - clip["x_start"]) > 1
            job = {
                "actor": actor["actor_id"],
                "original_asset": aid,
                "source_mp4": meta["source_mp4"],
                "mp4_path": str(OUTPUT / "prepared" / f"{variant}.mkv"),
                "out_dir": str(OUTPUT / "assets" / variant),
                "native_fps": 16,
                "playback_speed": speed,
                "duration_s": duration,
                "root_mode": "walk" if moving else "in_place" if clip.get("is_transition") else "stationary",
                "prepared_cadence": True,
            }
            if variant in jobs:
                job["duration_s"] = max(duration, jobs[variant]["duration_s"])
            jobs[variant] = job
            clip["asset_id"] = variant
    for job in jobs.values():
        output = Path(job["mp4_path"])
        receipt = output.with_suffix(".receipt.json")
        signature = {
            "source_sha256": digest(Path(job["source_mp4"])),
            "speed": job["playback_speed"],
            "duration_s": job["duration_s"],
            "target_fps": scene["fps"],
            "native_fps": 16,
            "preparer_sha256": digest(ROOT / "src/lov_anim/motion_assets.py"),
        }
        if not output.exists() or not receipt.exists() or json.loads(receipt.read_text()) != signature:
            print(
                f"[CADENCE] {output.stem}: native16 -> exact speed {job['playback_speed']} -> optical-flow24",
                flush=True,
            )
            prepare_cadence(
                Path(job["source_mp4"]),
                output,
                speed=job["playback_speed"],
                fps=scene["fps"],
                duration_s=job["duration_s"],
            )
            receipt.write_text(json.dumps(signature, indent=2))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "extract_jobs.json").write_text(json.dumps(list(jobs.values()), indent=2))
    (OUTPUT / "candidate_plan.json").write_text(json.dumps(scene, indent=2))
    return scene, list(jobs.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    scene, jobs = prepare()
    if args.prepare_only:
        return
    if not args.skip_extract:
        from lov_anim.painted_assets import YTA_STUDIO_PY

        unload_gemma()
        subprocess.run(
            [
                str(YTA_STUDIO_PY),
                str(ROOT / "scripts/extract_motion_assets.py"),
                str(OUTPUT / "extract_jobs.json"),
                str(OUTPUT / "extract_results.json"),
            ],
            cwd=ROOT,
            check=True,
        )
    from lov_anim.engines.motion_graph import MotionGraph

    graph = MotionGraph(OUTPUT / "assets")
    old_scene = json.loads((BASELINE / "mg_v1_spec.json").read_text())
    for job in jobs:
        variant = Path(job["out_dir"]).name
        old = old_scene["assets"][job["original_asset"]]
        graph.register_cached_asset(
            variant,
            job["actor"],
            old["start_pose"],
            old["end_pose"],
            hand_socket_norm=old["hand_socket_norm"],
            is_transition=job["root_mode"] == "in_place",
        )
    for actor in scene["actors"]:
        old_clips = actor["clips"]
        x = old_clips[0]["x_start"]
        for clip in old_clips:
            node = graph.nodes[clip["asset_id"]]
            graph.apply_tracked_root(clip, node, x)
            x = clip["x_end"]
    scene["assets"] = graph.export_runtime_assets()
    scene["title"] = "P0 candidate: fixed registration, optical-flow cadence, tracked root"
    spec = OUTPUT / "candidate_scene.json"
    spec.write_text(json.dumps(scene, indent=2))
    after = OUTPUT / "mg_bench_10s_jitter_candidate.mp4"
    subprocess.run(
        ["node", "render_motion_graph.mjs", str(spec), str(after)], cwd=ROOT / "runtime", check=True
    )
    comparison = OUTPUT / "jitter_fix_before_vs_after.mp4"
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    filters = (
        f"[0:v]scale=960:540,drawtext=fontfile={font}:text='BEFORE - existing V1':x=20:y=20:"
        "fontsize=25:fontcolor=white:box=1:boxcolor=black@0.7[a];"
        f"[1:v]scale=960:540,drawtext=fontfile={font}:text='AFTER - P0 candidate - review required':x=20:y=20:"
        "fontsize=23:fontcolor=white:box=1:boxcolor=black@0.7[b];[a][b]hstack=inputs=2[v]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(BASELINE / "mg_bench_10s_v1.mp4"),
            "-i",
            str(after),
            "-filter_complex",
            filters,
            "-map",
            "[v]",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-t",
            str(scene["duration_s"]),
            str(comparison),
        ],
        check=True,
    )
    report = {
        "human_approved": False,
        "status": "awaiting_human_visual_review",
        "baseline": str(BASELINE / "mg_bench_10s_v1.mp4"),
        "baseline_sha256": digest(BASELINE / "mg_bench_10s_v1.mp4"),
        "candidate": str(after),
        "comparison": str(comparison),
        "wall_s": time.time() - t0,
        "controls": "Same source clips, camera, environment, lighting, action boundaries, speeds, actor starting positions and prop timing.",
        "changes": "Fixed union crop, canonical actor scale, optical-flow RGB retiming before segmentation, source root trajectory. No diffusion generation.",
        "limitations": "Optical-flow disocclusions and generated pose seams still require human review. Root travel intentionally follows source, not the old linear endpoint.",
    }
    (OUTPUT / "comparison_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
```

#### New untracked file `src/lov_anim/motion_assets.py` — complete current logic

```python
"""Fixed-source registration and cadence preparation for painted RGBA motion clips."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter


def prepare_cadence(
    source: Path,
    output: Path,
    *,
    native_fps: float = 16,
    fps: float = 24,
    speed: float = 1,
    duration_s: float | None = None,
) -> float:
    """Recover the known Wan cadence, then motion-interpolate at the exact requested speed.

    Interpolate studio RGB before matting. Never interpolate straight-alpha sprites
    or use alpha crossfades as a substitute for in-between animation.
    """
    if min(native_fps, fps, speed) <= 0:
        raise ValueError("Frame rates and playback speed must be positive")
    if duration_s is None:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(source)],
            capture_output=True,
            text=True,
            check=True,
        )
        duration_s = (
            round(float(json.loads(probe.stdout)["format"]["duration"]) * native_fps) / native_fps / speed
        )
    if duration_s <= 0:
        raise ValueError("Motion duration must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)
    filters = [
        f"fps={native_fps}",
        "tpad=stop_mode=clone:stop_duration=0.25",
        "settb=AVTB",
        f"setpts=PTS/{speed:.12g}",
        f"minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1",
        "tpad=stop_mode=clone:stop_duration=0.25",
    ]
    if duration_s is not None:
        filters.append(f"trim=end_frame={math.ceil(duration_s * fps) + 1}")
    filters.append("setpts=PTS-STARTPTS")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-i",
            str(source),
            "-vf",
            ",".join(filters),
            "-an",
            "-c:v",
            "ffv1",
            "-level",
            "3",
            str(output),
        ],
        check=True,
    )
    return duration_s


def measure_silhouette(alpha: np.ndarray) -> tuple[float, float, int, int, int, int]:
    ys, xs = np.where(alpha > 80)
    if len(xs) < 50:
        raise ValueError("Missing foreground silhouette; refusing a full-frame anchor fallback")
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bottom = ys >= y1 - max(8, round((y1 - y0) * 0.15))
    return float(np.median(xs[bottom])), float(y1), x0, y0, x1, y1


def smooth_root(values: list[float], fps: float) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    window = max(3, round(fps * 0.25) | 1)
    window = min(window, len(data) if len(data) % 2 else len(data) - 1)
    return savgol_filter(data, window, min(2, window - 1), mode="interp") if window >= 3 else data


def registration_plan(
    alphas: list[np.ndarray], fps: float, canonical_height: float, mode: str = "stationary"
) -> tuple[dict, list[dict]]:
    if mode not in {"walk", "stationary", "in_place"} or canonical_height <= 0 or not alphas:
        raise ValueError("Invalid root registration configuration")
    measurements = [measure_silhouette(a) for a in alphas]
    h, w = alphas[0].shape
    boxes = []
    for alpha in alphas:
        yy, xx = np.where(alpha > 8)
        boxes.append((int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1))
    # One padded crop for the entire clip; no per-frame crop, resize or rounded paste.
    x0, y0 = max(0, min(b[0] for b in boxes) - 8), max(0, min(b[1] for b in boxes) - 8)
    x1, y1 = min(w, max(b[2] for b in boxes) + 8), min(h, max(b[3] for b in boxes) + 8)
    fx = smooth_root([m[0] for m in measurements], fps)
    fy = smooth_root([m[1] for m in measurements], fps)
    constant_x = float(np.median([m[0] for m in measurements]))
    ground_y = float(np.percentile([m[1] for m in measurements], 85))
    registration = {
        "version": 2,
        "source_size": [w, h],
        "union_box": [x0, y0, x1, y1],
        "canonical_height_px": canonical_height,
        "display_height_px": 374.4,
        "root_mode": mode,
        "anchor_px": [constant_x - x0, ground_y - y0],
        "canvas_size": [x1 - x0, y1 - y0],
    }
    frames = []
    for i, m in enumerate(measurements):
        frames.append(
            {
                "root_x_px": float(fx[i] - x0) if mode != "stationary" else constant_x - x0,
                "root_y_px": ground_y - y0,
                "lift_source_px": max(0, float(ground_y - fy[i])),
                "src_foot_x_norm": m[0] / w,
                "src_foot_y_norm": m[1] / h,
            }
        )
    return registration, frames
```

The source encoder also removed `-r 24` for **future** Wan saves; this candidate reused old24fps files:
```diff
diff --git a/scripts/run_char_anim_benchmark.py b/scripts/run_char_anim_benchmark.py
index bf8d2e5..e1d7b3b 100644
--- a/scripts/run_char_anim_benchmark.py
+++ b/scripts/run_char_anim_benchmark.py
@@ -285,7 +285,7 @@ def _run_wan_job(
     subprocess.run(
         [
             "ffmpeg", "-y", "-framerate", "16", "-i", str(tmp_seq / "f_%04d.png"),
-            "-vf", "scale=832:480:flags=lanczos", "-r", "24",
+            "-vf", "scale=832:480:flags=lanczos",
             "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
             str(out_mp4),
         ],
```

## 2. Every clip and endpoint audit

Each row is one actual scene occurrence and one distinct speed-prepared cache. No clips are loop-enabled. Endpoint metrics are supplied for all caches as **hypothetical reset risk**, not falsely described as executed loop seams. Dedup16 count means exact `fps=16` time sampling, not content deduplication. All retimed/RGBA assets are24fps.

| Asset | Scene seconds | Native fps / count¹ | Encoded fps / count | fps16 count | Retimed / RGBA N | Union W×H | anchor crop px (fx,fy) | canonical factor / actor stage factor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pip_offer__speed_1 | 0–2.8 | 16 / 57 | 24 / 86 | 57 | 69 / 69 | 311×298 | (160.00, 288.00) | 1.468235 / 1.262682 |
| pip_hop__speed_1.1 | 2.8–5.2 | 16 / 57 | 24 / 86 | 57 | 59 / 59 | 309×361 | (163.00, 351.00) | 1.468235 / 1.262682 |
| pip_offer__speed_1.05 | 5.2–7.6 | 16 / 57 | 24 / 86 | 57 | 59 / 59 | 307×298 | (160.00, 288.00) | 1.468235 / 1.262682 |
| pip_hop__speed_1.05 | 7.6–10 | 16 / 57 | 24 / 86 | 57 | 59 / 59 | 311×363 | (167.50, 353.00) | 1.468235 / 1.262682 |
| barnaby_walk__speed_1.25 | 0–2.3 | 16 / 57 | 24 / 86 | 57 | 57 / 57 | 594×308 | (184.00, 298.00) | 1.309091 / 1.374545 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 2.3–3.5 | 16 / 29 | 24 / 44 | 29 | 30 / 30 | 354×307 | (118.50, 297.00) | 1.309091 / 1.374545 |
| barnaby_emotion__speed_1.15 | 3.5–5.7 | 16 / 57 | 24 / 86 | 57 | 54 / 54 | 300×313 | (138.50, 303.00) | 1.309091 / 1.374545 |
| barnaby_jump__speed_1.25 | 5.7–7.8 | 16 / 57 | 24 / 86 | 57 | 52 / 52 | 373×387 | (179.00, 377.00) | 1.309091 / 1.374545 |
| barnaby_turn__speed_1.2 | 7.8–10 | 16 / 57 | 24 / 86 | 57 | 54 / 54 | 255×306 | (118.50, 296.00) | 1.309091 / 1.374545 |

¹ Provenance as defined above. Anchor values are union-crop coordinates. Source anchor=`anchor+union_box origin`. For walks and bridge, per-frame X replaces constant anchor X. Canonical factor=374.4/canonical_height, actor stage factor=canonical factor×clip.scale; final screen factor adds camera zoom. Union origin and all root samples are in stored metadata quoted by the source logic and measured source table.

| Asset | Source exact / near dup pairs | After fps16 exact / near | Retimed exact / near |
| --- | --- | --- | --- |
| pip_offer__speed_1 | 0/85 (0.0%) / 29/85 (34.1%) | 0/56 (0.0%) / 0/56 (0.0%) | 0/68 (0.0%) / 1/68 (1.5%) |
| pip_hop__speed_1.1 | 0/85 (0.0%) / 32/85 (37.6%) | 0/56 (0.0%) / 3/56 (5.4%) | 0/58 (0.0%) / 5/58 (8.6%) |
| pip_offer__speed_1.05 | 0/85 (0.0%) / 29/85 (34.1%) | 0/56 (0.0%) / 0/56 (0.0%) | 0/58 (0.0%) / 1/58 (1.7%) |
| pip_hop__speed_1.05 | 0/85 (0.0%) / 32/85 (37.6%) | 0/56 (0.0%) / 3/56 (5.4%) | 0/58 (0.0%) / 7/58 (12.1%) |
| barnaby_walk__speed_1.25 | 0/85 (0.0%) / 32/85 (37.6%) | 0/56 (0.0%) / 3/56 (5.4%) | 0/56 (0.0%) / 4/56 (7.1%) |
| barnaby_side_profile_to_front_3q__speed_1.528 | 0/43 (0.0%) / 24/43 (55.8%) | 0/28 (0.0%) / 9/28 (32.1%) | 1/29 (3.4%) / 10/29 (34.5%) |
| barnaby_emotion__speed_1.15 | 0/85 (0.0%) / 38/85 (44.7%) | 0/56 (0.0%) / 9/56 (16.1%) | 0/53 (0.0%) / 16/53 (30.2%) |
| barnaby_jump__speed_1.25 | 0/85 (0.0%) / 31/85 (36.5%) | 0/56 (0.0%) / 2/56 (3.6%) | 0/51 (0.0%) / 3/51 (5.9%) |
| barnaby_turn__speed_1.2 | 0/85 (0.0%) / 52/85 (61.2%) | 0/56 (0.0%) / 23/56 (41.1%) | 0/53 (0.0%) / 27/53 (50.9%) |

All encoded intended repeats have small codec differences, so zero exact pairs must not be read as absence of original duplication. The relatively high near-repeat rate of turn/emotion can include genuine stillness.

| Asset | Endpoint foot Δ crop source px | Endpoint bbox height Δ source px | First/last silhouette IoU |
| --- | --- | --- | --- |
| pip_offer__speed_1 | (-0.50, 1.00) | -6 | 0.6462 |
| pip_hop__speed_1.1 | (0.00, -10.00) | 33 | 0.4629 |
| pip_offer__speed_1.05 | (-0.50, 1.00) | 23 | 0.5644 |
| pip_hop__speed_1.05 | (3.00, -64.00) | 1 | 0.3130 |
| barnaby_walk__speed_1.25 | (341.00, -1.00) | 0 | 0.0000 |
| barnaby_side_profile_to_front_3q__speed_1.528 | (-161.50, 5.00) | 8 | 0.2012 |
| barnaby_emotion__speed_1.15 | (-9.00, 0.00) | 8 | 0.7797 |
| barnaby_jump__speed_1.25 | (79.50, -5.00) | -2 | 0.7201 |
| barnaby_turn__speed_1.2 | (20.00, 2.00) | -7 | 0.7333 |

These endpoint masks use threshold128 after erosion/decontamination. They are unaligned union-crop masks; a travelling walk has near-zero IoU because it moves across the source canvas. This is not a loop suitability test after motion compensation. Pip hop1.05 finishes64 source px above its initial foot bottom; the scene ends on that action before source landing.

## 3. Every transition boundary in the10s scene

Seven joins: Pip2.8,5.2,7.6s; Barnaby2.3,3.5,5.7,7.8s. To avoid hiding crossfade effects, the table includes the first incoming sample, outgoing-end crossing/fade stage, and dominance/fade removal for each join:21 frame events. No actual loop wraps exist. Times below are sampled frame times rather than nominal clip-boundary times.

| Actor; frame; time | Event | foot(t−1)→foot(t) screen px | Δfoot px | Δheight px / % | v_before→v_after px/f | Δv px/f | IoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pip; 68; 2.833333 | outgoing end crossed; clip starts pip_hop__speed_1.1 | (574.00, 918.00)→(573.50, 917.00) | (-0.50, -1.00) | -18 / -5.08% | (0.50, 1.00)→(-0.50, -1.00) | (-1.00, -2.00) | 0.7924 |
| pip; 69; 2.875000 | primary switches | (573.50, 917.00)→(572.50, 918.00) | (-1.00, 1.00) | +14 / +4.17% | (-0.50, -1.00)→(-1.00, 1.00) | (-0.50, 2.00) | 0.6657 |
| pip; 70; 2.916667 | outgoing fade removed | (572.50, 918.00)→(572.50, 918.00) | (0.00, 0.00) | +1 / +0.29% | (-1.00, 1.00)→(0.00, 0.00) | (1.00, -1.00) | 0.9885 |
| pip; 125; 5.208333 | outgoing end crossed; clip starts pip_offer__speed_1.05 | (578.00, 867.00)→(580.00, 906.00) | (2.00, 39.00) | +14 / +3.57% | (-7.00, 43.00)→(2.00, 39.00) | (9.00, -4.00) | 0.6929 |
| pip; 126; 5.250000 | primary switches | (580.00, 906.00)→(583.50, 921.00) | (3.50, 15.00) | -52 / -12.81% | (2.00, 39.00)→(3.50, 15.00) | (1.50, -24.00) | 0.4532 |
| pip; 127; 5.291667 | outgoing fade removed | (583.50, 921.00)→(583.50, 923.00) | (0.00, 2.00) | +8 / +2.26% | (3.50, 15.00)→(0.00, 2.00) | (-3.50, -13.00) | 0.9697 |
| pip; 183; 7.625000 | outgoing end crossed; clip starts pip_hop__speed_1.05 | (596.00, 914.00)→(596.00, 913.00) | (0.00, -1.00) | -2 / -0.54% | (1.00, 0.00)→(0.00, -1.00) | (-1.00, -1.00) | 0.9307 |
| pip; 184; 7.666667 | primary switches | (596.00, 913.00)→(595.00, 913.00) | (-1.00, 0.00) | -29 / -7.86% | (0.00, -1.00)→(-1.00, 0.00) | (-1.00, 1.00) | 0.5756 |
| pip; 185; 7.708333 | outgoing fade removed | (595.00, 913.00)→(595.00, 913.00) | (0.00, 0.00) | +0 / +0.00% | (-1.00, 0.00)→(0.00, 0.00) | (1.00, 0.00) | 0.9906 |
| barnaby; 56; 2.333333 | outgoing end crossed; clip starts bridge1.528 | (1106.50, 931.00)→(1108.00, 930.00) | (1.50, -1.00) | -2 / -0.48% | (0.50, 0.00)→(1.50, -1.00) | (1.00, -1.00) | 0.8949 |
| barnaby; 57; 2.375000 | primary switches | (1108.00, 930.00)→(1014.00, 928.00) | (-94.00, -2.00) | -4 / -0.96% | (1.50, -1.00)→(-94.00, -2.00) | (-95.50, -1.00) | 0.9265 |
| barnaby; 58; 2.416667 | outgoing fade removed | (1014.00, 928.00)→(1053.00, 931.00) | (39.00, 3.00) | +7 / +1.69% | (-94.00, -2.00)→(39.00, 3.00) | (133.00, 5.00) | 0.8796 |
| barnaby; 84; 3.500000 | clip starts barnaby_emotion__speed_1.15 | (1161.00, 939.00)→(1162.00, 939.00) | (1.00, 0.00) | +1 / +0.23% | (0.00, 0.00)→(1.00, 0.00) | (1.00, 0.00) | 0.9854 |
| barnaby; 85; 3.541667 | outgoing end crossed; primary switches | (1162.00, 939.00)→(1163.00, 940.00) | (1.00, 1.00) | +0 / +0.00% | (1.00, 0.00)→(1.00, 1.00) | (0.00, 1.00) | 0.9919 |
| barnaby; 86; 3.583333 | outgoing fade removed | (1163.00, 940.00)→(1162.00, 941.00) | (-1.00, 1.00) | +0 / +0.00% | (1.00, 1.00)→(-1.00, 1.00) | (-2.00, 0.00) | 0.9908 |
| barnaby; 137; 5.708333 | outgoing end crossed; clip starts barnaby_jump__speed_1.25 | (1182.00, 941.00)→(1182.00, 941.00) | (0.00, 0.00) | -1 / -0.22% | (-1.00, 0.00)→(0.00, 0.00) | (1.00, 0.00) | 0.9950 |
| barnaby; 138; 5.750000 | primary switches | (1182.00, 941.00)→(1169.00, 940.00) | (-13.00, -1.00) | -12 / -2.68% | (0.00, 0.00)→(-13.00, -1.00) | (-13.00, -1.00) | 0.7926 |
| barnaby; 139; 5.791667 | outgoing fade removed | (1169.00, 940.00)→(1168.00, 941.00) | (-1.00, 1.00) | +0 / +0.00% | (-13.00, -1.00)→(-1.00, 1.00) | (12.00, 2.00) | 0.9860 |
| barnaby; 188; 7.833333 | outgoing end crossed; clip starts barnaby_turn__speed_1.2 | (1032.00, 924.00)→(1037.00, 923.00) | (5.00, -1.00) | -24 / -5.54% | (8.00, 3.00)→(5.00, -1.00) | (-3.00, -4.00) | 0.8423 |
| barnaby; 189; 7.875000 | primary switches | (1037.00, 923.00)→(1160.00, 928.00) | (123.00, 5.00) | +6 / +1.47% | (5.00, -1.00)→(123.00, 5.00) | (118.00, 6.00) | 0.7168 |
| barnaby; 190; 7.916667 | outgoing fade removed | (1160.00, 928.00)→(1160.00, 928.00) | (0.00, 0.00) | +0 / +0.00% | (123.00, 5.00)→(0.00, 0.00) | (-123.00, -5.00) | 0.9978 |

The large X jumps at Barnaby57 and189 reflect the lowest-foot support proxy changing during a pose dissolve; they are not evidence that his root translated by94/123px. His prescribed root stays continuous. Pip126 is an actual silhouette-height contraction during the hop→offer dissolve. Opacity union measurements can change abruptly at alpha128 even while individual layer opacity varies smoothly; that is why final MP4 close-ups were inspected as separate evidence.

## 4. Environment fit, camera lock, grounding and edges

### Exact transform equations

Let `C=(960,540)`, camera `(cx,cy,z)`, source/world point `p=(px,py)`. Canvas applies calls in this order:

```text
far: Zf = 1.04 * [1 + 0.55*(z-1)]
     sx = 960 + Zf*(px-960-0.30*cx)
     sy = 540 + Zf*(py-540-0.30*cy)
mid: sx = 960 + z*(px-960-cx)
     sy = 540 + z*(py-540-cy)
fore: Zo = 1.03 * [1 + 1.15*(z-1)]
      sx = 960 + Zo*(px-960-1.32*cx)
      sy = 540 + Zo*(py-540-1.20*cy)
sprite: worldX = st.x + facing*(u*sourceCropX-anchorX)
        worldY = st.y + u*sourceCropY-anchorY
        screen = mid(worldX,worldY)
        u = display_height_px/canonical_height_px*clip.scale
walk root: st.x = clip.x_start + facing*u*(root(sample)-root(0))
stationary/in_place root: st.x = clip.x_start; st.y = clip.y_ground
shadow: shDx = (0.5-keyX)*44
        shScale = clamp(1-(lift_px*scale)/210,0.32,1)
        centerWorld = (st.x+0.4*shDx, st.y+4)
        centerScreen = mid(centerWorld)
        radiiScreen = (z*drawSz*0.29*shScale, z*17*shScale)
        drawSz=520*clip.scale
```

The exact Canvas calls are quoted in the compositor diff above: far/mid/fore translate→scale→translate; sprite translate→facing scale→drawImage. Shadow uses the mid CTM, a circular radial gradient radius `drawSz*.25*shScale` clipped by the elliptical path. With keyX=.48, shDx=.88 and center offset=.352 world px. This is not toe-aware contact geometry. During fades each active sprite draws its own shadow and glow. The warm screen-composited glow has radius `drawSz*.48` (about215px Pip /262px Barnaby before camera zoom), distinct from a narrow matting halo.

### Camera-lock result

For a fixed **world** foot point, `mid(foot)-mid(the same background world pixel)=0.000000px` analytically at every camera sample. Stationary root X/Y ranges are zero; the code has no independent camera offset between the sprite and mid layer. A correctly planted foot feature would therefore remain locked to that pixel if its world position were actually fixed. The pipeline does not enforce that condition on per-toe source pixels.

| Asset | Sample frames (seam trimmed) | root world range (x,y) | silhouette foot world range (x,y) | foot_world_vs_midground_drift_px RMS / max step / endpoint |
| --- | --- | --- | --- | --- |
| pip_offer__speed_1 | [2, 67] | (0.00, 0.00) | (1.26, 1.26) | 0.525 / 1.496 / 0.000 |
| pip_hop__speed_1.1 | [70, 124] | (0.00, 0.00) | (80.81, 97.23) | 28.573 / 92.421 / 56.013 |
| pip_offer__speed_1.05 | [127, 182] | (0.00, 0.00) | (1.26, 1.26) | 0.545 / 1.584 / 0.682 |
| pip_hop__speed_1.05 | [185, 239] | (0.00, 0.00) | (89.65, 97.23) | 27.022 / 93.702 / 123.876 |
| barnaby_walk__speed_1.25 | [2, 55] | (439.59, 0.00) | (468.72, 12.37) | 25.697 / 107.465 / 510.058 |
| barnaby_side_profile_to_front_3q__speed_1.528 | [58, 83] | (0.00, 0.00) | (79.83, 4.12) | 7.537 / 27.735 / 87.949 |
| barnaby_emotion__speed_1.15 | [86, 136] | (0.00, 0.00) | (13.06, 0.00) | 1.074 / 4.700 / 13.959 |
| barnaby_jump__speed_1.25 | [139, 187] | (0.00, 0.00) | (186.94, 105.84) | 31.473 / 199.654 / 121.438 |
| barnaby_turn__speed_1.2 | [190, 239] | (0.00, 0.00) | (42.61, 2.75) | 2.269 / 7.249 / 37.278 |

These world-foot ranges are derived from the primary sprite silhouette before foreground occlusion, in mid coordinates. Screen-equivalent residual is world displacement×current camera zoom. Jump/hop/walk silhouette motion in this table is often intentional, and median-foot X can switch between paws; it is **not** all sliding. Emotion and turn nevertheless show source lateral foot drift while their root is stationary.

### Provisional planted walk toe tracking

Lucas–Kanade tracks actual RGB features in the lowest16 source pixels of the opaque walk silhouette (`goodFeaturesToTrack(maxCorners=20,quality=.03,minDistance=3)`; LK win15×15,maxLevel2). Retain LK error≤15, source vertical step≤0.6px, and previous feature within22 world px of the prescribed ground line. This is a **plant-candidate filter**, not human-labelled gait phase; swing pixels can pass it. Multiple features at a frame are correlated.

250 accepted toe-feature pairs across 40 frame intervals: screen-equivalent `foot_world_vs_midground_drift_px` median=0.151, p95=3.755, max=19.168px/frame. This includes tracking errors/false stance candidates; max is not a certified anatomical foot-slip distance. It does show that root cancellation alone does not establish toe planting. Full accepted pairs follow.

| frame | toe source before→after | world Δ(x,y) | screen-equivalent residual px/f | LK error |
| --- | --- | --- | --- | --- |
| 1 | (66.00, 293.00)→(65.81, 293.12) | (0.26, 0.17) | 0.3189 | 4.233 |
| 1 | (65.00, 285.00)→(64.87, 284.97) | (0.19, -0.04) | 0.1968 | 2.479 |
| 1 | (91.00, 290.00)→(91.03, 290.03) | (-0.05, 0.04) | 0.0639 | 1.378 |
| 1 | (70.00, 283.00)→(69.96, 282.97) | (0.05, -0.04) | 0.0670 | 1.587 |
| 1 | (87.00, 293.00)→(87.04, 293.05) | (-0.06, 0.06) | 0.0870 | 1.366 |
| 1 | (92.00, 286.00)→(91.98, 286.01) | (0.03, 0.02) | 0.0328 | 0.943 |
| 1 | (181.00, 290.00)→(180.98, 289.95) | (0.02, -0.07) | 0.0732 | 2.026 |
| 1 | (74.00, 291.00)→(74.03, 291.08) | (-0.04, 0.11) | 0.1211 | 2.002 |
| 1 | (177.00, 289.00)→(176.99, 288.95) | (0.02, -0.07) | 0.0732 | 2.187 |
| 2 | (66.00, 293.00)→(65.86, 293.00) | (0.19, -0.00) | 0.1996 | 1.939 |
| 2 | (65.00, 285.00)→(64.87, 284.97) | (0.18, -0.04) | 0.1917 | 2.040 |
| 2 | (91.00, 290.00)→(91.00, 290.00) | (0.00, -0.00) | 0.0013 | 0.344 |
| 2 | (86.00, 293.00)→(86.03, 293.06) | (-0.05, 0.08) | 0.0949 | 1.110 |
| 2 | (70.00, 283.00)→(69.76, 283.05) | (0.32, 0.06) | 0.3445 | 1.378 |
| 2 | (147.00, 282.00)→(146.99, 282.00) | (0.01, -0.00) | 0.0100 | 0.422 |
| 2 | (75.00, 291.00)→(75.18, 291.06) | (-0.24, 0.09) | 0.2682 | 1.438 |
| 2 | (181.00, 290.00)→(181.00, 290.00) | (0.00, -0.00) | 0.0034 | 0.526 |
| 3 | (66.00, 293.00)→(66.03, 293.03) | (-0.04, 0.04) | 0.0587 | 1.078 |
| 3 | (65.00, 286.00)→(65.03, 286.07) | (-0.04, 0.10) | 0.1060 | 1.310 |
| 3 | (86.00, 293.00)→(85.98, 293.04) | (0.03, 0.06) | 0.0699 | 0.928 |
| 3 | (147.00, 282.00)→(146.98, 281.97) | (0.03, -0.04) | 0.0456 | 0.383 |
| 3 | (70.00, 283.00)→(69.98, 282.98) | (0.03, -0.03) | 0.0447 | 0.608 |
| 3 | (91.00, 290.00)→(90.96, 290.01) | (0.05, 0.01) | 0.0558 | 0.665 |
| 3 | (75.00, 291.00)→(75.08, 291.02) | (-0.11, 0.03) | 0.1129 | 0.848 |
| 3 | (181.00, 290.00)→(181.16, 290.07) | (-0.22, 0.10) | 0.2505 | 2.369 |
| 4 | (66.00, 293.00)→(66.01, 293.03) | (-0.02, 0.04) | 0.0451 | 0.941 |
| 4 | (65.00, 286.00)→(65.00, 286.05) | (-0.01, 0.08) | 0.0788 | 1.131 |
| 4 | (86.00, 293.00)→(85.98, 292.98) | (0.02, -0.02) | 0.0346 | 1.073 |
| 4 | (91.00, 288.00)→(91.01, 287.98) | (-0.01, -0.03) | 0.0367 | 0.755 |
| 4 | (70.00, 283.00)→(69.98, 282.97) | (0.03, -0.04) | 0.0453 | 0.698 |
| 4 | (147.00, 282.00)→(146.97, 281.98) | (0.04, -0.03) | 0.0491 | 0.502 |
| 4 | (75.00, 291.00)→(74.98, 290.98) | (0.03, -0.02) | 0.0385 | 0.979 |
| 4 | (181.00, 290.00)→(180.96, 290.03) | (0.06, 0.05) | 0.0777 | 1.668 |
| 4 | (88.00, 283.00)→(88.01, 282.99) | (-0.01, -0.02) | 0.0225 | 0.553 |
| 4 | (177.00, 289.00)→(176.74, 289.00) | (0.35, 0.01) | 0.3667 | 2.046 |
| 4 | (70.00, 290.00)→(69.99, 290.00) | (0.01, 0.01) | 0.0127 | 0.648 |
| 5 | (66.00, 293.00)→(66.00, 293.01) | (0.00, 0.02) | 0.0168 | 0.511 |
| 5 | (65.00, 286.00)→(64.99, 286.00) | (0.01, 0.00) | 0.0092 | 0.388 |
| 5 | (86.00, 293.00)→(86.00, 293.01) | (0.00, 0.01) | 0.0081 | 0.282 |
| 5 | (91.00, 288.00)→(91.00, 288.01) | (-0.00, 0.01) | 0.0083 | 0.314 |
| 5 | (70.00, 283.00)→(69.99, 282.99) | (0.01, -0.01) | 0.0157 | 0.359 |
| 5 | (147.00, 282.00)→(146.73, 281.75) | (0.37, -0.34) | 0.5227 | 2.720 |
| 5 | (75.00, 291.00)→(75.00, 291.00) | (-0.01, -0.00) | 0.0052 | 0.086 |
| 5 | (181.00, 290.00)→(181.00, 290.00) | (0.00, 0.00) | 0.0025 | 0.182 |
| 5 | (89.00, 283.00)→(89.00, 283.00) | (-0.00, 0.01) | 0.0072 | 0.226 |
| 5 | (81.00, 283.00)→(81.00, 283.00) | (0.00, -0.00) | 0.0036 | 0.203 |
| 5 | (70.00, 290.00)→(70.00, 290.01) | (-0.00, 0.01) | 0.0080 | 0.221 |
| 6 | (66.00, 293.00)→(65.96, 292.99) | (0.05, -0.02) | 0.0604 | 0.872 |
| 6 | (65.00, 286.00)→(64.95, 285.99) | (0.07, -0.02) | 0.0736 | 1.402 |
| 6 | (86.00, 293.00)→(85.96, 293.05) | (0.06, 0.07) | 0.0952 | 1.477 |
| 6 | (91.00, 288.00)→(90.97, 288.00) | (0.04, 0.01) | 0.0415 | 0.961 |
| 6 | (70.00, 284.00)→(69.96, 283.97) | (0.06, -0.04) | 0.0717 | 0.926 |
| 6 | (75.00, 291.00)→(75.10, 291.05) | (-0.14, 0.07) | 0.1649 | 1.361 |
| 6 | (147.00, 282.00)→(146.57, 281.45) | (0.59, -0.75) | 0.9940 | 4.268 |
| 6 | (181.00, 290.00)→(181.01, 290.00) | (-0.01, 0.01) | 0.0104 | 0.394 |
| 6 | (89.00, 283.00)→(88.99, 282.97) | (0.01, -0.04) | 0.0430 | 1.118 |
| 6 | (81.00, 283.00)→(81.03, 283.02) | (-0.04, 0.03) | 0.0542 | 1.463 |
| 6 | (70.00, 290.00)→(69.98, 289.99) | (0.03, -0.01) | 0.0346 | 0.578 |
| 7 | (66.00, 293.00)→(66.04, 293.00) | (-0.06, 0.00) | 0.0592 | 1.037 |
| 7 | (65.00, 286.00)→(65.04, 286.01) | (-0.06, 0.01) | 0.0646 | 1.230 |
| 7 | (86.00, 293.00)→(85.95, 293.02) | (0.07, 0.03) | 0.0743 | 0.736 |
| 7 | (91.00, 288.00)→(90.97, 288.02) | (0.03, 0.03) | 0.0487 | 0.594 |
| 7 | (181.00, 290.00)→(181.00, 290.00) | (0.01, -0.00) | 0.0071 | 0.188 |
| 7 | (75.00, 291.00)→(75.02, 290.99) | (-0.02, -0.01) | 0.0260 | 0.556 |
| 7 | (70.00, 284.00)→(70.06, 284.06) | (-0.08, 0.08) | 0.1131 | 0.892 |
| 7 | (89.00, 283.00)→(88.99, 283.00) | (0.01, 0.00) | 0.0081 | 0.500 |
| 7 | (81.00, 283.00)→(81.03, 283.01) | (-0.05, 0.01) | 0.0505 | 0.647 |
| 7 | (70.00, 290.00)→(70.04, 290.00) | (-0.05, -0.00) | 0.0567 | 0.785 |
| 7 | (156.00, 283.00)→(156.06, 283.00) | (-0.08, -0.00) | 0.0831 | 0.636 |
| 7 | (177.00, 289.00)→(176.99, 289.00) | (0.01, -0.00) | 0.0087 | 0.188 |
| 8 | (66.00, 293.00)→(65.99, 293.01) | (0.01, 0.02) | 0.0240 | 0.735 |
| 8 | (65.00, 286.00)→(65.00, 286.00) | (0.00, 0.01) | 0.0072 | 0.429 |
| 8 | (86.00, 293.00)→(85.97, 292.91) | (0.04, -0.12) | 0.1300 | 1.349 |
| 8 | (91.00, 288.00)→(91.01, 287.96) | (-0.02, -0.05) | 0.0595 | 0.623 |
| 8 | (181.00, 290.00)→(180.92, 290.03) | (0.11, 0.04) | 0.1245 | 1.698 |
| 8 | (75.00, 291.00)→(74.91, 290.93) | (0.13, -0.10) | 0.1705 | 1.514 |
| 8 | (70.00, 284.00)→(70.01, 284.00) | (-0.01, 0.01) | 0.0125 | 0.455 |
| 8 | (89.00, 283.00)→(89.00, 283.00) | (0.00, -0.00) | 0.0045 | 0.466 |
| 8 | (81.00, 283.00)→(81.03, 282.99) | (-0.04, -0.02) | 0.0436 | 0.613 |
| 8 | (70.00, 290.00)→(69.97, 290.01) | (0.03, 0.01) | 0.0373 | 0.862 |
| 8 | (177.00, 289.00)→(176.98, 289.00) | (0.03, 0.01) | 0.0287 | 0.552 |
| 9 | (66.00, 293.00)→(66.00, 293.00) | (-0.00, -0.00) | 0.0036 | 0.159 |
| 9 | (65.00, 286.00)→(65.00, 286.00) | (-0.00, 0.01) | 0.0069 | 0.346 |
| 9 | (86.00, 293.00)→(86.00, 293.00) | (-0.00, -0.00) | 0.0018 | 0.075 |
| 9 | (91.00, 288.00)→(91.00, 288.00) | (-0.00, -0.00) | 0.0039 | 0.210 |
| 9 | (181.00, 290.00)→(181.04, 289.99) | (-0.05, -0.01) | 0.0532 | 1.086 |
| 9 | (75.00, 291.00)→(75.02, 291.00) | (-0.02, -0.00) | 0.0224 | 0.177 |
| 9 | (70.00, 284.00)→(70.02, 284.02) | (-0.02, 0.02) | 0.0318 | 0.459 |
| 9 | (89.00, 283.00)→(89.01, 283.00) | (-0.01, -0.00) | 0.0122 | 0.367 |
| 9 | (81.00, 283.00)→(81.03, 283.01) | (-0.04, 0.01) | 0.0439 | 0.472 |
| 9 | (70.00, 290.00)→(70.01, 290.00) | (-0.01, 0.00) | 0.0155 | 0.301 |
| 9 | (177.00, 289.00)→(177.23, 289.03) | (-0.31, 0.04) | 0.3273 | 2.445 |
| 10 | (66.00, 293.00)→(65.96, 293.02) | (0.05, 0.02) | 0.0583 | 1.346 |
| 10 | (65.00, 286.00)→(64.98, 285.93) | (0.02, -0.10) | 0.1023 | 1.263 |
| 10 | (86.00, 293.00)→(86.00, 293.00) | (-0.00, 0.00) | 0.0054 | 0.355 |
| 10 | (91.00, 288.00)→(90.99, 287.90) | (0.01, -0.13) | 0.1394 | 1.019 |
| 10 | (181.00, 290.00)→(181.02, 290.00) | (-0.03, 0.00) | 0.0293 | 0.522 |
| 10 | (75.00, 291.00)→(74.99, 291.03) | (0.02, 0.04) | 0.0466 | 0.721 |
| 10 | (70.00, 284.00)→(69.98, 283.96) | (0.03, -0.06) | 0.0692 | 0.723 |
| 10 | (89.00, 283.00)→(88.99, 282.95) | (0.01, -0.07) | 0.0744 | 0.762 |
| 10 | (82.00, 283.00)→(82.05, 282.96) | (-0.07, -0.06) | 0.0985 | 0.759 |
| 10 | (70.00, 290.00)→(69.97, 290.02) | (0.04, 0.02) | 0.0461 | 0.893 |
| 10 | (177.00, 289.00)→(177.02, 288.98) | (-0.03, -0.02) | 0.0397 | 0.976 |
| 11 | (66.00, 293.00)→(65.93, 292.98) | (0.10, -0.02) | 0.1064 | 1.886 |
| 11 | (65.00, 286.00)→(65.02, 285.78) | (-0.03, -0.30) | 0.3181 | 2.699 |
| 11 | (86.00, 293.00)→(86.00, 293.00) | (-0.00, -0.00) | 0.0035 | 0.442 |
| 11 | (91.00, 288.00)→(91.00, 288.00) | (-0.01, -0.00) | 0.0066 | 0.666 |
| 11 | (181.00, 290.00)→(180.98, 290.01) | (0.03, 0.01) | 0.0287 | 0.913 |
| 11 | (75.00, 291.00)→(74.91, 291.02) | (0.12, 0.02) | 0.1270 | 1.099 |
| 11 | (70.00, 284.00)→(69.95, 283.89) | (0.06, -0.15) | 0.1736 | 1.405 |
| 11 | (89.00, 283.00)→(89.03, 283.00) | (-0.04, -0.00) | 0.0450 | 0.961 |
| 11 | (82.00, 283.00)→(82.04, 282.98) | (-0.06, -0.03) | 0.0636 | 1.137 |
| 11 | (70.00, 290.00)→(69.94, 290.01) | (0.09, 0.01) | 0.0928 | 1.293 |
| 11 | (74.00, 282.00)→(73.91, 281.95) | (0.12, -0.08) | 0.1469 | 1.351 |
| 11 | (147.00, 283.00)→(146.96, 282.94) | (0.05, -0.09) | 0.1030 | 1.834 |
| 12 | (66.00, 293.00)→(65.91, 292.93) | (0.13, -0.10) | 0.1707 | 2.328 |
| 12 | (86.00, 293.00)→(85.82, 293.08) | (0.25, 0.11) | 0.2852 | 2.279 |
| 12 | (65.00, 286.00)→(64.98, 285.75) | (0.03, -0.34) | 0.3557 | 2.645 |
| 12 | (91.00, 288.00)→(90.69, 288.08) | (0.43, 0.11) | 0.4655 | 2.808 |
| 12 | (181.00, 290.00)→(181.03, 290.01) | (-0.04, 0.02) | 0.0439 | 0.810 |
| 12 | (75.00, 291.00)→(74.97, 291.00) | (0.04, 0.00) | 0.0416 | 0.974 |
| 12 | (70.00, 283.00)→(70.03, 282.84) | (-0.04, -0.21) | 0.2272 | 1.362 |
| 12 | (89.00, 283.00)→(88.59, 283.10) | (0.56, 0.14) | 0.5978 | 2.665 |
| 12 | (147.00, 283.00)→(146.96, 282.94) | (0.05, -0.08) | 0.1008 | 1.323 |
| 12 | (83.00, 283.00)→(83.13, 282.92) | (-0.18, -0.11) | 0.2162 | 1.437 |
| 12 | (70.00, 290.00)→(70.00, 289.97) | (-0.00, -0.04) | 0.0455 | 1.482 |
| 12 | (177.00, 289.00)→(176.97, 289.00) | (0.04, -0.00) | 0.0442 | 0.656 |
| 13 | (66.00, 293.00)→(65.88, 292.99) | (0.17, -0.02) | 0.1737 | 1.930 |
| 13 | (86.00, 293.00)→(85.93, 292.90) | (0.10, -0.13) | 0.1726 | 1.631 |
| 13 | (65.00, 286.00)→(65.01, 285.71) | (-0.02, -0.40) | 0.4169 | 3.194 |
| 13 | (181.00, 290.00)→(181.04, 289.99) | (-0.05, -0.02) | 0.0555 | 1.106 |
| 13 | (66.00, 283.00)→(65.97, 282.70) | (0.04, -0.42) | 0.4389 | 2.921 |
| 13 | (75.00, 291.00)→(74.99, 290.97) | (0.01, -0.05) | 0.0497 | 0.638 |
| 13 | (70.00, 283.00)→(69.94, 282.99) | (0.09, -0.02) | 0.0932 | 1.091 |
| 13 | (89.00, 283.00)→(88.96, 282.97) | (0.05, -0.04) | 0.0663 | 1.246 |
| 13 | (70.00, 289.00)→(69.94, 288.99) | (0.08, -0.01) | 0.0847 | 1.064 |
| 13 | (82.00, 283.00)→(81.99, 283.05) | (0.01, 0.07) | 0.0713 | 1.056 |
| 13 | (177.00, 289.00)→(177.22, 289.01) | (-0.30, 0.01) | 0.3164 | 2.072 |
| 14 | (66.00, 293.00)→(66.06, 292.99) | (-0.08, -0.01) | 0.0799 | 1.144 |
| 14 | (86.00, 293.00)→(85.85, 293.00) | (0.20, -0.01) | 0.2109 | 1.574 |
| 14 | (64.00, 284.00)→(64.15, 283.84) | (-0.21, -0.21) | 0.3108 | 2.937 |
| 14 | (181.00, 290.00)→(180.97, 289.99) | (0.04, -0.01) | 0.0413 | 1.221 |
| 14 | (75.00, 291.00)→(75.01, 290.99) | (-0.02, -0.01) | 0.0193 | 0.626 |
| 14 | (70.00, 283.00)→(70.21, 282.84) | (-0.30, -0.22) | 0.3858 | 1.697 |
| 14 | (70.00, 289.00)→(70.10, 288.98) | (-0.14, -0.03) | 0.1490 | 1.274 |
| 14 | (89.00, 283.00)→(88.71, 282.97) | (0.40, -0.04) | 0.4177 | 3.066 |
| 14 | (148.00, 283.00)→(148.06, 282.97) | (-0.08, -0.04) | 0.0913 | 1.328 |
| 14 | (177.00, 289.00)→(176.96, 289.01) | (0.05, 0.02) | 0.0561 | 1.249 |
| 15 | (66.00, 293.00)→(65.92, 293.02) | (0.11, 0.03) | 0.1186 | 2.469 |
| 15 | (65.00, 285.00)→(64.99, 284.74) | (0.02, -0.35) | 0.3702 | 3.147 |
| 15 | (86.00, 293.00)→(85.88, 292.99) | (0.17, -0.02) | 0.1744 | 1.348 |
| 15 | (181.00, 290.00)→(181.00, 290.01) | (0.01, 0.01) | 0.0119 | 0.734 |
| 15 | (75.00, 291.00)→(75.02, 291.02) | (-0.02, 0.03) | 0.0369 | 1.285 |
| 15 | (70.00, 283.00)→(69.88, 282.62) | (0.17, -0.52) | 0.5720 | 2.066 |
| 15 | (70.00, 289.00)→(69.89, 289.00) | (0.15, 0.00) | 0.1526 | 2.374 |
| 16 | (66.00, 293.00)→(65.84, 292.91) | (0.21, -0.12) | 0.2547 | 4.623 |
| 16 | (86.00, 293.00)→(85.31, 293.03) | (0.95, 0.04) | 0.9944 | 4.403 |
| 16 | (65.00, 285.00)→(64.86, 284.53) | (0.19, -0.65) | 0.7054 | 5.716 |
| 16 | (181.00, 290.00)→(180.95, 289.96) | (0.07, -0.05) | 0.0899 | 2.520 |
| 16 | (75.00, 290.00)→(75.21, 290.07) | (-0.28, 0.09) | 0.3125 | 2.280 |
| 16 | (70.00, 289.00)→(69.81, 288.92) | (0.26, -0.12) | 0.2995 | 3.156 |
| 17 | (86.00, 293.00)→(85.58, 292.81) | (0.58, -0.26) | 0.6671 | 6.058 |
| 17 | (181.00, 290.00)→(180.93, 290.01) | (0.09, 0.01) | 0.0973 | 2.968 |
| 17 | (75.00, 290.00)→(75.59, 289.69) | (-0.81, -0.43) | 0.9607 | 3.190 |
| 17 | (70.00, 289.00)→(70.25, 288.45) | (-0.34, -0.76) | 0.8675 | 4.273 |
| 18 | (77.00, 294.00)→(78.59, 293.74) | (-2.19, -0.35) | 2.3197 | 4.635 |
| 18 | (86.00, 293.00)→(85.63, 292.76) | (0.51, -0.33) | 0.6344 | 6.089 |
| 18 | (181.00, 290.00)→(181.00, 289.94) | (-0.00, -0.09) | 0.0928 | 2.283 |
| 18 | (75.00, 290.00)→(76.80, 289.55) | (-2.48, -0.62) | 2.6724 | 4.385 |
| 19 | (181.00, 290.00)→(180.91, 289.89) | (0.12, -0.15) | 0.2028 | 3.142 |
| 21 | (181.00, 290.00)→(180.93, 289.93) | (0.09, -0.09) | 0.1379 | 2.959 |
| 21 | (181.00, 287.00)→(180.93, 286.93) | (0.10, -0.09) | 0.1422 | 3.271 |
| 21 | (150.00, 282.00)→(149.93, 282.09) | (0.10, 0.12) | 0.1646 | 2.515 |
| 21 | (157.00, 283.00)→(157.16, 283.00) | (-0.22, -0.00) | 0.2283 | 1.066 |
| 21 | (96.00, 290.00)→(109.28, 290.09) | (-18.26, 0.12) | 19.1680 | 3.809 |
| 21 | (172.00, 286.00)→(171.89, 285.97) | (0.16, -0.04) | 0.1686 | 1.777 |
| 22 | (181.00, 287.00)→(180.51, 287.27) | (0.67, 0.37) | 0.8051 | 8.521 |
| 23 | (180.00, 288.00)→(180.22, 288.03) | (-0.31, 0.05) | 0.3284 | 12.182 |
| 26 | (171.00, 290.00)→(176.50, 290.10) | (-7.56, 0.13) | 7.9774 | 5.885 |
| 26 | (166.00, 287.00)→(169.12, 287.00) | (-4.29, 0.00) | 4.5201 | 6.304 |
| 27 | (175.00, 289.00)→(178.64, 288.55) | (-5.00, -0.62) | 5.3197 | 6.037 |
| 27 | (177.00, 284.00)→(183.61, 283.69) | (-9.08, -0.42) | 9.5993 | 3.981 |
| 27 | (165.00, 286.00)→(170.73, 286.04) | (-7.88, 0.05) | 8.3203 | 2.704 |
| 27 | (170.00, 288.00)→(176.21, 287.89) | (-8.53, -0.15) | 9.0076 | 4.972 |
| 29 | (182.00, 290.00)→(182.72, 290.19) | (-0.99, 0.27) | 1.0894 | 8.037 |
| 29 | (197.00, 285.00)→(199.73, 284.91) | (-3.76, -0.13) | 3.9780 | 2.329 |
| 29 | (202.00, 288.00)→(204.64, 287.93) | (-3.63, -0.10) | 3.8415 | 1.833 |
| 29 | (194.00, 282.00)→(197.93, 282.06) | (-5.40, 0.08) | 5.7152 | 3.888 |
| 30 | (208.00, 287.00)→(210.48, 287.34) | (-3.41, 0.47) | 3.6485 | 3.049 |
| 31 | (227.00, 295.00)→(227.11, 295.16) | (-0.15, 0.23) | 0.2898 | 3.488 |
| 31 | (211.00, 286.00)→(211.39, 286.11) | (-0.54, 0.15) | 0.5899 | 1.910 |
| 31 | (197.00, 283.00)→(197.85, 282.62) | (-1.17, -0.52) | 1.3601 | 3.172 |
| 31 | (201.00, 288.00)→(201.37, 287.81) | (-0.51, -0.26) | 0.6022 | 1.574 |
| 31 | (207.00, 286.00)→(207.55, 285.89) | (-0.75, -0.15) | 0.8101 | 1.915 |
| 31 | (211.00, 283.00)→(211.60, 282.94) | (-0.82, -0.09) | 0.8749 | 2.493 |
| 32 | (228.00, 295.00)→(228.21, 294.87) | (-0.28, -0.18) | 0.3586 | 6.048 |
| 32 | (202.00, 288.00)→(202.90, 287.71) | (-1.24, -0.40) | 1.3803 | 1.977 |
| 32 | (217.00, 284.00)→(218.57, 283.96) | (-2.16, -0.05) | 2.2962 | 5.654 |
| 32 | (210.00, 285.00)→(211.13, 284.86) | (-1.55, -0.19) | 1.6570 | 1.909 |
| 32 | (206.00, 287.00)→(207.03, 286.78) | (-1.41, -0.30) | 1.5291 | 1.932 |
| 32 | (218.00, 288.00)→(219.64, 287.94) | (-2.25, -0.08) | 2.3881 | 6.644 |
| 32 | (222.00, 291.00)→(223.45, 290.80) | (-2.00, -0.27) | 2.1409 | 7.218 |
| 33 | (228.00, 295.00)→(227.30, 295.22) | (0.97, 0.30) | 1.0755 | 5.243 |
| 33 | (202.00, 287.00)→(202.28, 286.94) | (-0.39, -0.09) | 0.4257 | 1.178 |
| 33 | (207.00, 287.00)→(207.32, 286.98) | (-0.44, -0.02) | 0.4647 | 1.134 |
| 33 | (200.00, 282.00)→(200.84, 281.80) | (-1.15, -0.27) | 1.2568 | 2.649 |
| 33 | (192.00, 290.00)→(192.40, 289.85) | (-0.55, -0.21) | 0.6293 | 4.758 |
| 33 | (213.00, 285.00)→(213.65, 284.86) | (-0.90, -0.19) | 0.9744 | 1.872 |
| 33 | (218.00, 290.00)→(218.46, 290.25) | (-0.64, 0.35) | 0.7705 | 4.489 |
| 34 | (228.00, 295.00)→(228.15, 295.00) | (-0.21, 0.00) | 0.2181 | 2.184 |
| 34 | (202.00, 287.00)→(202.58, 286.61) | (-0.80, -0.54) | 1.0226 | 2.014 |
| 34 | (205.00, 288.00)→(205.53, 287.66) | (-0.73, -0.47) | 0.9220 | 1.990 |
| 34 | (209.00, 287.00)→(209.49, 286.68) | (-0.67, -0.44) | 0.8519 | 1.987 |
| 34 | (201.00, 282.00)→(202.41, 281.55) | (-1.94, -0.62) | 2.1675 | 3.577 |
| 34 | (213.00, 286.00)→(213.30, 285.87) | (-0.41, -0.18) | 0.4736 | 1.598 |
| 34 | (216.00, 286.00)→(217.15, 285.80) | (-1.58, -0.28) | 1.7031 | 3.002 |
| 34 | (214.00, 283.00)→(214.95, 282.74) | (-1.31, -0.36) | 1.4421 | 2.796 |
| 35 | (213.00, 285.00)→(214.09, 284.53) | (-1.50, -0.64) | 1.7368 | 2.440 |
| 35 | (226.00, 293.00)→(226.72, 293.26) | (-0.99, 0.36) | 1.1267 | 5.023 |
| 35 | (212.00, 282.00)→(213.47, 281.69) | (-2.02, -0.43) | 2.1967 | 2.932 |
| 36 | (205.00, 286.00)→(205.68, 285.52) | (-0.93, -0.66) | 1.2131 | 2.289 |
| 36 | (202.00, 286.00)→(202.69, 285.46) | (-0.95, -0.74) | 1.2873 | 2.328 |
| 36 | (214.00, 285.00)→(214.64, 284.82) | (-0.88, -0.25) | 0.9785 | 2.047 |
| 36 | (220.00, 290.00)→(221.01, 290.23) | (-1.39, 0.31) | 1.5235 | 2.981 |
| 36 | (222.00, 283.00)→(223.09, 283.41) | (-1.50, 0.56) | 1.7054 | 3.152 |
| 37 | (220.00, 290.00)→(221.10, 289.71) | (-1.51, -0.39) | 1.6629 | 4.671 |
| 37 | (221.00, 284.00)→(222.08, 284.03) | (-1.48, 0.05) | 1.5813 | 4.062 |
| 37 | (227.00, 293.00)→(227.69, 293.01) | (-0.94, 0.01) | 1.0071 | 4.738 |
| 38 | (224.00, 284.00)→(224.95, 284.06) | (-1.30, 0.09) | 1.3935 | 3.872 |
| 45 | (303.00, 285.00)→(305.89, 284.68) | (-3.97, -0.44) | 4.3074 | 8.151 |
| 45 | (316.00, 285.00)→(318.76, 284.66) | (-3.79, -0.46) | 4.1116 | 6.517 |
| 51 | (428.00, 293.00)→(431.26, 293.36) | (-4.48, 0.50) | 4.8926 | 9.869 |
| 51 | (412.00, 282.00)→(414.19, 282.11) | (-3.01, 0.15) | 3.2730 | 1.691 |
| 51 | (414.00, 286.00)→(416.06, 286.13) | (-2.83, 0.17) | 3.0782 | 1.324 |
| 51 | (440.00, 293.00)→(440.00, 293.43) | (0.00, 0.59) | 0.6425 | 14.218 |
| 51 | (419.00, 286.00)→(421.11, 286.12) | (-2.89, 0.17) | 3.1485 | 1.423 |
| 52 | (416.00, 286.00)→(416.97, 285.94) | (-1.34, -0.08) | 1.4582 | 1.274 |
| 52 | (414.00, 283.00)→(415.34, 282.89) | (-1.85, -0.16) | 2.0165 | 1.797 |
| 52 | (424.00, 285.00)→(425.08, 284.95) | (-1.49, -0.06) | 1.6179 | 1.467 |
| 53 | (416.00, 286.00)→(417.78, 285.68) | (-2.45, -0.43) | 2.7101 | 1.574 |
| 53 | (415.00, 283.00)→(417.04, 282.63) | (-2.81, -0.50) | 3.1066 | 2.366 |
| 53 | (421.00, 286.00)→(422.78, 285.68) | (-2.45, -0.44) | 2.7116 | 1.592 |
| 53 | (436.00, 290.00)→(437.00, 290.12) | (-1.38, 0.17) | 1.5080 | 4.181 |
| 54 | (448.00, 292.00)→(448.03, 292.26) | (-0.05, 0.36) | 0.3909 | 3.582 |
| 54 | (419.00, 285.00)→(419.31, 284.75) | (-0.43, -0.34) | 0.5966 | 2.644 |
| 54 | (418.00, 282.00)→(418.45, 281.56) | (-0.62, -0.60) | 0.9442 | 3.399 |
| 55 | (419.00, 285.00)→(420.25, 284.49) | (-1.72, -0.70) | 2.0230 | 3.197 |
| 55 | (427.00, 285.00)→(427.19, 284.95) | (-0.26, -0.07) | 0.2924 | 3.198 |
| 55 | (416.00, 287.00)→(417.23, 286.49) | (-1.69, -0.70) | 1.9964 | 2.798 |
| 55 | (423.00, 283.00)→(424.27, 282.49) | (-1.75, -0.70) | 2.0542 | 3.689 |

### Ground exists in more than one parallax layer

Local inspection of `env_main_layer_far.png` confirms a complete painted scene including floor/stones; `env_main_layer_mid.png` repeats a masked portion of the same floor. Therefore a fixed visible stone can have two differently transformed copies, unlike a clean disjoint depth decomposition. At the actor foot world positions the geometric separation of the **same source pixel** under far and mid transforms is:

| Actor ground location | min separation px | median px | max px |
| --- | --- | --- | --- |
| pip | 13.717 | 15.658 | 30.342 |
| barnaby | 13.950 | 16.104 | 48.918 |

This is a transform-overlap diagnostic, not proof that both copies are equally visible at every pixel (mid alpha varies). It explains why algebraic mid-lock alone cannot certify environment fit. Background-only f21 was inspected with actors omitted only in memory, exposing repeated/misaligned foliage/depth seams. No layer asset was changed.

### Alpha-edge flicker and halo width

Three different quantities must not be conflated:

1. **Source outer alpha-band width**: distance outside alpha128 contour to nonzero-ish alpha9..127 pixels (Euclidean source pixels). This measures soft matte fringe, not RGB cream contamination.
2. **Source motion-compensated alpha-edge MAD**: backward Farneback current→previous RGB flow (`pyr_scale=.5,levels=3,winsize=15,iterations=3,poly_n=5,poly_sigma=1.2,flags=0`), remap previous alpha to current and compute normalized abs residual on a5×5 contour band. Occlusions, flow errors, real fur/wing deformation and mask instability all contribute. No GPU or production flow model was run.
3. **Final screen edge MAD / band width**: diagnostic Chrome actor coverage after opacity overlaps and foreground occlusion. MAD is unaligned screen-space temporal difference on7×7 contour band, so it includes camera motion. Near50% fades can leave broad ghost alpha with little128 core; huge “widths” there indicate dissolves, not a100px BiRefNet halo.

RGB color-halo thickness cannot be uniquely recovered from alpha alone or from the compressed composite over textured foliage. It is **not certified** by these width measurements. Local inspection found soft pale toe patches and broad procedural contact shadows; assigning their entire extent to BiRefNet would be unsupported.

| Asset | Source outer-band p95 median / max px | Flow-compensated edge MAD median / p95 |
| --- | --- | --- |
| pip_offer__speed_1 | 3.197 / 13.788 | 0.1711 / 0.2310 |
| pip_hop__speed_1.1 | 3.197 / 9.394 | 0.1212 / 0.2272 |
| pip_offer__speed_1.05 | 3.197 / 14.591 | 0.1682 / 0.2266 |
| pip_hop__speed_1.05 | 3.197 / 13.000 | 0.1248 / 0.2403 |
| barnaby_walk__speed_1.25 | 2.197 / 4.997 | 0.0590 / 0.1044 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 2.197 / 4.394 | 0.0369 / 0.0988 |
| barnaby_emotion__speed_1.15 | 2.197 / 2.197 | 0.0237 / 0.0588 |
| barnaby_jump__speed_1.25 | 2.197 / 3.197 | 0.0604 / 0.1024 |
| barnaby_turn__speed_1.2 | 2.197 / 3.000 | 0.0152 / 0.0882 |

Every used frame is listed in Appendix A; complete per-cache-frame edge measurements are in Appendix B. A thresholded silhouette residual is a diagnostic, not an artistic QA pass.

## 5. Local visual inspection

Temporary local contact strips were generated from the **existing candidate MP4**, not a replacement render. No old output was overwritten. Top3 switch events were ranked by `(1-screenIoU)+footProxyJump/100` among actual dominance switches; this favors contact discontinuities and is not a perceptual quality score. Each row contains t−2,t−1,t,t+1.

- **Barnaby frame189 (7.875s), frames187–190:** raised-arm jump/cheer pose at187 dissolves into arms-down resting/turn pose. At188, two faces/eye positions, shoulder contours, apron outlines and arms coexist transparently; background shows through the torso. At189 the raised arms disappear. Foot support changes abruptly; the shadow remains a broad horizontal oval rather than a crisp toe-attached contact. Measured contact-proxy jump≈123px mainly reflects support-foot/pose change, not root teleportation.
- **Barnaby frame57 (2.375s), frames55–58:** walk side-profile transfers into a separate side-profile bridge with a different leg stance and silhouette placement. Frame56 shows doubled apron/back contour and translucent paws; by57 the leading/trailing feet have reset. Root path stops while the pose changes. The bridge endpoint was authored against a later source walk frame than the scene uses.
- **Pip frame126 (5.25s), frames124–127:** arms-up airborne/cheering silhouette dissolves to arms-down offer pose. Wing angles, head/face position and body height change together; a transparent raised wing remains over the incoming pose at126. The body visibly settles/snaps lower, rather than completing a coherent landing. Background foliage shines through the overlap.
- **Walk foot close-ups at frames19–22 (0.7917–0.9167s) and25–28 (1.0417–1.1667s):** toe tips smear/change silhouette against the bright stone pattern; one pale rectangular-ish toe patch appears at27 beneath the apron edge. The long soft dark contact oval continues beneath the moving stance rather than forming distinct weighted toe contacts. These stills show contact ambiguity/softness; they do not independently prove that every high LK residual is real slipping.
- **Environment layers / actor-free f21:** ground/stone artwork is present in far and mid; some foliage/depth cutouts leave visible mismatched or straight-ish patch boundaries under differential parallax. The camera maths is consistent for mid and sprites, but the floor is not a single clean projected plane with foot-specific occlusion.
- **RGBA checker inspection (walk sprite21):** painterly silhouette is largely preserved on a checkerboard, with no obvious full rectangular studio background. Remaining grounding failure is not adequately explained by a simple opaque sticker rectangle.

| Temporary inspected artifact | SHA256 |
| --- | --- |
| worst_seams_contact_strip.jpg | 61cd83bf96d10c9e2a95538c92ac5f4256bc2bc802aa68ace9c33d44e00603d6 |
| walk_feet_strip.jpg | 8a5c22ecb40648530ae7ac3a8ebcaf11cde70d616093c451fc2132efc26a6da5 |
| planted_walk_sequence.jpg | a429c264b653c9dfea3f0a51ab61ebc4dc1dd8cf595a5a796d5fd2a9bcbc7f80 |
| walk_asset_checker.jpg | 4fbfb8938d19115f988b2b4452ae41eb08da58fabbd76bfaaecf5455c30183e7 |
| bg_only_f21.png | 6b4e0f88f7a7bd8556005ab98e07cc0be7b7da2ee31834145eed1995942a1e03 |
| layer_far_url.jpg | 92c29e5902d4220d67f0e14e0ad8d4377f68bd7a1ce419dac13f61c8486cdd6e |
| layer_mid_url.jpg | 015e4ac5be5737229141f636e25df792c6dcbc50171caeee1f479f7304fe0ece |
| layer_fore_url.jpg | a4ea29f362568c83b302f52f1d9710465634713406a2b6db8c210705179e27a3 |

The strips remain local and temporary, as requested. This single Markdown report is the only new Drive artifact. No fixes, model experiments or architecture expansion were started.

## Appendix A — Every rendered frame: alpha-edge diagnostic

One row per actor per output frame. `sprite` is primary image index; during fades coverage includes both active images. Screen alpha-edge MAD is0..1; outer width is p95/max in final screen pixels. Source-flow edge residual is taken from that primary cache frame, with source outer width converted by the actual source→screen scale. `—` means no previous cache frame.

| frame | seconds | actor | asset | sprite | screen edge MAD | screen alpha width p95/max px | source flow-edge MAD | source fringe p95→screen px |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.000000 | pip | pip_offer__speed_1 | 0 | 0.0000 | 5.00/28.78 | — | 4.72 |
| 0 | 0.000000 | barnaby | barnaby_walk__speed_1.25 | 0 | 0.0000 | 9.79/23.39 | — | 3.14 |
| 1 | 0.041667 | pip | pip_offer__speed_1 | 1 | 0.2290 | 4.20/27.98 | 0.0475 | 4.36 |
| 1 | 0.041667 | barnaby | barnaby_walk__speed_1.25 | 1 | 0.0144 | 9.79/23.39 | 0.0134 | 3.14 |
| 2 | 0.083333 | pip | pip_offer__speed_1 | 2 | 0.0697 | 4.20/27.98 | 0.0296 | 4.20 |
| 2 | 0.083333 | barnaby | barnaby_walk__speed_1.25 | 2 | 0.0142 | 9.79/23.80 | 0.0089 | 3.14 |
| 3 | 0.125000 | pip | pip_offer__speed_1 | 3 | 0.2643 | 4.39/27.98 | 0.0511 | 4.20 |
| 3 | 0.125000 | barnaby | barnaby_walk__speed_1.25 | 3 | 0.0162 | 9.79/23.80 | 0.0063 | 3.14 |
| 4 | 0.166667 | pip | pip_offer__speed_1 | 4 | 0.2500 | 4.20/27.98 | 0.0375 | 4.20 |
| 4 | 0.166667 | barnaby | barnaby_walk__speed_1.25 | 4 | 0.0195 | 9.79/23.80 | 0.0088 | 3.14 |
| 5 | 0.208333 | pip | pip_offer__speed_1 | 5 | 0.2577 | 18.99/36.36 | 0.1232 | 12.34 |
| 5 | 0.208333 | barnaby | barnaby_walk__speed_1.25 | 5 | 0.0277 | 9.79/24.19 | 0.0087 | 3.14 |
| 6 | 0.250000 | pip | pip_offer__speed_1 | 6 | 0.2955 | 3.60/18.79 | 0.1710 | 3.68 |
| 6 | 0.250000 | barnaby | barnaby_walk__speed_1.25 | 6 | 0.0334 | 9.79/23.80 | 0.0204 | 3.14 |
| 7 | 0.291667 | pip | pip_offer__speed_1 | 7 | 0.2011 | 5.00/18.79 | 0.1317 | 5.26 |
| 7 | 0.291667 | barnaby | barnaby_walk__speed_1.25 | 7 | 0.0613 | 9.79/24.19 | 0.0358 | 3.14 |
| 8 | 0.333333 | pip | pip_offer__speed_1 | 8 | 0.2075 | 4.20/18.79 | 0.1878 | 3.95 |
| 8 | 0.333333 | barnaby | barnaby_walk__speed_1.25 | 8 | 0.0551 | 9.79/23.80 | 0.0250 | 3.15 |
| 9 | 0.375000 | pip | pip_offer__speed_1 | 9 | 0.2672 | 4.39/27.98 | 0.1373 | 3.95 |
| 9 | 0.375000 | barnaby | barnaby_walk__speed_1.25 | 9 | 0.1082 | 9.79/23.99 | 0.0358 | 3.15 |
| 10 | 0.416667 | pip | pip_offer__speed_1 | 10 | 0.2488 | 5.00/27.98 | 0.1116 | 3.95 |
| 10 | 0.416667 | barnaby | barnaby_walk__speed_1.25 | 10 | 0.1079 | 9.79/24.17 | 0.0496 | 3.15 |
| 11 | 0.458333 | pip | pip_offer__speed_1 | 11 | 0.3098 | 6.00/27.38 | 0.1756 | 4.74 |
| 11 | 0.458333 | barnaby | barnaby_walk__speed_1.25 | 11 | 0.1204 | 9.79/24.38 | 0.0390 | 3.15 |
| 12 | 0.500000 | pip | pip_offer__speed_1 | 12 | 0.3162 | 4.20/27.78 | 0.1433 | 3.69 |
| 12 | 0.500000 | barnaby | barnaby_walk__speed_1.25 | 12 | 0.2144 | 9.79/24.19 | 0.0577 | 3.15 |
| 13 | 0.541667 | pip | pip_offer__speed_1 | 13 | 0.1288 | 4.39/27.78 | 0.0793 | 3.95 |
| 13 | 0.541667 | barnaby | barnaby_walk__speed_1.25 | 13 | 0.1723 | 9.88/24.19 | 0.0333 | 3.15 |
| 14 | 0.583333 | pip | pip_offer__speed_1 | 14 | 0.2215 | 7.00/27.18 | 0.1570 | 5.54 |
| 14 | 0.583333 | barnaby | barnaby_walk__speed_1.25 | 14 | 0.2409 | 9.80/24.38 | 0.0460 | 3.15 |
| 15 | 0.625000 | pip | pip_offer__speed_1 | 15 | 0.3531 | 4.54/27.78 | 0.1876 | 3.70 |
| 15 | 0.625000 | barnaby | barnaby_walk__speed_1.25 | 15 | 0.2160 | 9.80/23.99 | 0.0498 | 3.16 |
| 16 | 0.666667 | pip | pip_offer__speed_1 | 16 | 0.3129 | 5.00/18.79 | 0.1547 | 4.75 |
| 16 | 0.666667 | barnaby | barnaby_walk__speed_1.25 | 16 | 0.2189 | 9.79/24.17 | 0.0543 | 3.16 |
| 17 | 0.708333 | pip | pip_offer__speed_1 | 17 | 0.2983 | 5.00/27.98 | 0.1897 | 3.96 |
| 17 | 0.708333 | barnaby | barnaby_walk__speed_1.25 | 17 | 0.2711 | 9.79/23.97 | 0.0609 | 3.16 |
| 18 | 0.750000 | pip | pip_offer__speed_1 | 18 | 0.3036 | 5.02/27.98 | 0.1625 | 3.70 |
| 18 | 0.750000 | barnaby | barnaby_walk__speed_1.25 | 18 | 0.2279 | 9.39/23.77 | 0.0327 | 3.16 |
| 19 | 0.791667 | pip | pip_offer__speed_1 | 19 | 0.2051 | 6.39/27.78 | 0.1018 | 4.76 |
| 19 | 0.791667 | barnaby | barnaby_walk__speed_1.25 | 19 | 0.3268 | 10.00/19.98 | 0.0590 | 3.17 |
| 20 | 0.833333 | pip | pip_offer__speed_1 | 20 | 0.3108 | 10.55/27.78 | 0.1860 | 8.21 |
| 20 | 0.833333 | barnaby | barnaby_walk__speed_1.25 | 20 | 0.3418 | 9.39/25.37 | 0.0822 | 4.04 |
| 21 | 0.875000 | pip | pip_offer__speed_1 | 21 | 0.3578 | 4.48/27.78 | 0.1978 | 2.91 |
| 21 | 0.875000 | barnaby | barnaby_walk__speed_1.25 | 21 | 0.2924 | 7.19/13.39 | 0.0689 | 4.61 |
| 22 | 0.916667 | pip | pip_offer__speed_1 | 22 | 0.2385 | 4.20/27.78 | 0.1276 | 3.71 |
| 22 | 0.916667 | barnaby | barnaby_walk__speed_1.25 | 22 | 0.2926 | 5.79/10.60 | 0.0523 | 5.20 |
| 23 | 0.958333 | pip | pip_offer__speed_1 | 23 | 0.2407 | 6.20/27.38 | 0.1530 | 5.31 |
| 23 | 0.958333 | barnaby | barnaby_walk__speed_1.25 | 23 | 0.3664 | 4.20/9.39 | 0.0562 | 5.20 |
| 24 | 1.000000 | pip | pip_offer__speed_1 | 24 | 0.3520 | 4.39/27.78 | 0.2227 | 3.72 |
| 24 | 1.000000 | barnaby | barnaby_walk__speed_1.25 | 24 | 0.3443 | 3.60/8.79 | 0.0473 | 4.05 |
| 25 | 1.041667 | pip | pip_offer__speed_1 | 25 | 0.2755 | 12.07/28.58 | 0.1616 | 7.18 |
| 25 | 1.041667 | barnaby | barnaby_walk__speed_1.25 | 25 | 0.4302 | 5.00/9.79 | 0.0702 | 4.20 |
| 26 | 1.083333 | pip | pip_offer__speed_1 | 26 | 0.2605 | 5.20/27.98 | 0.1767 | 4.26 |
| 26 | 1.083333 | barnaby | barnaby_walk__speed_1.25 | 26 | 0.3731 | 5.00/10.59 | 0.0478 | 4.35 |
| 27 | 1.125000 | pip | pip_offer__speed_1 | 27 | 0.2765 | 5.00/27.78 | 0.1429 | 3.73 |
| 27 | 1.125000 | barnaby | barnaby_walk__speed_1.25 | 27 | 0.3880 | 6.39/12.60 | 0.1577 | 5.80 |
| 28 | 1.166667 | pip | pip_offer__speed_1 | 28 | 0.3197 | 6.00/26.18 | 0.1766 | 5.86 |
| 28 | 1.166667 | barnaby | barnaby_walk__speed_1.25 | 28 | 0.4201 | 4.20/11.20 | 0.1727 | 3.19 |
| 29 | 1.208333 | pip | pip_offer__speed_1 | 29 | 0.2382 | 10.19/28.17 | 0.1810 | 6.94 |
| 29 | 1.208333 | barnaby | barnaby_walk__speed_1.25 | 29 | 0.3879 | 3.60/9.80 | 0.0433 | 3.19 |
| 30 | 1.250000 | pip | pip_offer__speed_1 | 30 | 0.2313 | 5.00/27.98 | 0.1096 | 3.74 |
| 30 | 1.250000 | barnaby | barnaby_walk__speed_1.25 | 30 | 0.4330 | 3.20/6.00 | 0.0670 | 3.20 |
| 31 | 1.291667 | pip | pip_offer__speed_1 | 31 | 0.3691 | 9.79/33.77 | 0.2406 | 8.03 |
| 31 | 1.291667 | barnaby | barnaby_walk__speed_1.25 | 31 | 0.3860 | 3.60/10.59 | 0.0473 | 4.08 |
| 32 | 1.333333 | pip | pip_offer__speed_1 | 32 | 0.2985 | 9.39/40.94 | 0.2136 | 10.17 |
| 32 | 1.333333 | barnaby | barnaby_walk__speed_1.25 | 32 | 0.4223 | 5.60/10.19 | 0.0645 | 6.12 |
| 33 | 1.375000 | pip | pip_offer__speed_1 | 33 | 0.2943 | 4.00/18.79 | 0.1965 | 4.02 |
| 33 | 1.375000 | barnaby | barnaby_walk__speed_1.25 | 33 | 0.4136 | 3.20/6.39 | 0.0579 | 3.21 |
| 34 | 1.416667 | pip | pip_offer__speed_1 | 34 | 0.2932 | 14.53/29.38 | 0.1774 | 10.47 |
| 34 | 1.416667 | barnaby | barnaby_walk__speed_1.25 | 34 | 0.4096 | 6.40/9.39 | 0.0919 | 6.42 |
| 35 | 1.458333 | pip | pip_offer__speed_1 | 35 | 0.2520 | 3.60/28.17 | 0.2070 | 2.95 |
| 35 | 1.458333 | barnaby | barnaby_walk__speed_1.25 | 35 | 0.4300 | 5.00/14.00 | 0.1093 | 4.68 |
| 36 | 1.500000 | pip | pip_offer__speed_1 | 36 | 0.2472 | 3.60/18.79 | 0.1529 | 3.77 |
| 36 | 1.500000 | barnaby | barnaby_walk__speed_1.25 | 36 | 0.3963 | 3.60/8.59 | 0.0489 | 3.22 |
| 37 | 1.541667 | pip | pip_offer__speed_1 | 37 | 0.2945 | 4.20/19.59 | 0.2107 | 4.31 |
| 37 | 1.541667 | barnaby | barnaby_walk__speed_1.25 | 37 | 0.4424 | 5.00/13.00 | 0.0831 | 4.69 |
| 38 | 1.583333 | pip | pip_offer__speed_1 | 38 | 0.2826 | 7.54/28.17 | 0.1948 | 5.66 |
| 38 | 1.583333 | barnaby | barnaby_walk__speed_1.25 | 38 | 0.4052 | 5.39/14.19 | 0.0690 | 5.87 |
| 39 | 1.625000 | pip | pip_offer__speed_1 | 39 | 0.1981 | 4.39/28.17 | 0.1493 | 3.78 |
| 39 | 1.625000 | barnaby | barnaby_walk__speed_1.25 | 39 | 0.4340 | 5.79/12.39 | 0.1028 | 6.17 |
| 40 | 1.666667 | pip | pip_offer__speed_1 | 40 | 0.2948 | 5.20/27.98 | 0.1917 | 4.32 |
| 40 | 1.666667 | barnaby | barnaby_walk__speed_1.25 | 40 | 0.4270 | 6.40/13.59 | 0.0805 | 6.18 |
| 41 | 1.708333 | pip | pip_offer__speed_1 | 41 | 0.2597 | 11.01/43.96 | 0.1736 | 11.63 |
| 41 | 1.708333 | barnaby | barnaby_walk__speed_1.25 | 41 | 0.3963 | 4.00/9.59 | 0.0622 | 4.13 |
| 42 | 1.750000 | pip | pip_offer__speed_1 | 42 | 0.2733 | 5.20/27.57 | 0.1517 | 4.07 |
| 42 | 1.750000 | barnaby | barnaby_walk__speed_1.25 | 42 | 0.4404 | 3.20/9.39 | 0.0707 | 3.24 |
| 43 | 1.791667 | pip | pip_offer__speed_1 | 43 | 0.2487 | 9.29/28.97 | 0.1558 | 6.80 |
| 43 | 1.791667 | barnaby | barnaby_walk__speed_1.25 | 43 | 0.4280 | 6.00/14.19 | 0.0502 | 6.20 |
| 44 | 1.833333 | pip | pip_offer__speed_1 | 44 | 0.1914 | 4.20/18.79 | 0.1710 | 4.34 |
| 44 | 1.833333 | barnaby | barnaby_walk__speed_1.25 | 44 | 0.4562 | 7.00/14.39 | 0.0864 | 7.39 |
| 45 | 1.875000 | pip | pip_offer__speed_1 | 45 | 0.2497 | 3.60/18.79 | 0.1502 | 4.08 |
| 45 | 1.875000 | barnaby | barnaby_walk__speed_1.25 | 45 | 0.4594 | 6.00/13.40 | 0.0826 | 6.22 |
| 46 | 1.916667 | pip | pip_offer__speed_1 | 46 | 0.2784 | 4.39/28.17 | 0.1789 | 4.09 |
| 46 | 1.916667 | barnaby | barnaby_walk__speed_1.25 | 46 | 0.4521 | 4.00/7.39 | 0.0803 | 4.45 |
| 47 | 1.958333 | pip | pip_offer__speed_1 | 47 | 0.2629 | 9.00/28.17 | 0.1970 | 7.09 |
| 47 | 1.958333 | barnaby | barnaby_walk__speed_1.25 | 47 | 0.4234 | 4.20/11.98 | 0.0597 | 4.16 |
| 48 | 2.000000 | pip | pip_offer__speed_1 | 48 | 0.2216 | 5.00/27.98 | 0.1384 | 3.82 |
| 48 | 2.000000 | barnaby | barnaby_walk__speed_1.25 | 48 | 0.4481 | 3.00/6.59 | 0.0757 | 3.27 |
| 49 | 2.041667 | pip | pip_offer__speed_1 | 49 | 0.3246 | 18.00/43.35 | 0.1911 | 9.57 |
| 49 | 2.041667 | barnaby | barnaby_walk__speed_1.25 | 49 | 0.4153 | 3.60/6.39 | 0.0590 | 3.27 |
| 50 | 2.083333 | pip | pip_offer__speed_1 | 50 | 0.2855 | 4.27/28.17 | 0.1712 | 3.83 |
| 50 | 2.083333 | barnaby | barnaby_walk__speed_1.25 | 50 | 0.4415 | 5.00/8.79 | 0.0590 | 4.77 |
| 51 | 2.125000 | pip | pip_offer__speed_1 | 51 | 0.1793 | 5.00/28.17 | 0.1021 | 4.11 |
| 51 | 2.125000 | barnaby | barnaby_walk__speed_1.25 | 51 | 0.4142 | 5.00/12.79 | 0.0679 | 4.77 |
| 52 | 2.166667 | pip | pip_offer__speed_1 | 52 | 0.2496 | 6.00/28.78 | 0.1764 | 4.39 |
| 52 | 2.166667 | barnaby | barnaby_walk__speed_1.25 | 52 | 0.4162 | 7.00/14.00 | 0.0817 | 7.47 |
| 53 | 2.208333 | pip | pip_offer__speed_1 | 53 | 0.2778 | 7.00/28.37 | 0.2110 | 4.39 |
| 53 | 2.208333 | barnaby | barnaby_walk__speed_1.25 | 53 | 0.4199 | 5.20/15.20 | 0.0673 | 5.38 |
| 54 | 2.250000 | pip | pip_offer__speed_1 | 54 | 0.2577 | 5.14/28.17 | 0.1449 | 4.13 |
| 54 | 2.250000 | barnaby | barnaby_walk__speed_1.25 | 54 | 0.4102 | 3.60/6.59 | 0.0671 | 3.29 |
| 55 | 2.291667 | pip | pip_offer__speed_1 | 55 | 0.2631 | 8.00/28.78 | 0.2018 | 5.78 |
| 55 | 2.291667 | barnaby | barnaby_walk__speed_1.25 | 55 | 0.4394 | 4.20/12.99 | 0.0915 | 4.50 |
| 56 | 2.333333 | pip | pip_offer__speed_1 | 56 | 0.2470 | 7.59/28.37 | 0.1683 | 5.79 |
| 56 | 2.333333 | barnaby | barnaby_walk__speed_1.25 | 56 | 0.3997 | 13.78/22.00 | 0.0523 | 4.21 |
| 57 | 2.375000 | pip | pip_offer__speed_1 | 57 | 0.2013 | 5.10/28.37 | 0.0927 | 3.87 |
| 57 | 2.375000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 1 | 0.2469 | 12.00/17.18 | 0.0669 | 3.30 |
| 58 | 2.416667 | pip | pip_offer__speed_1 | 58 | 0.2858 | 9.39/28.78 | 0.1899 | 6.91 |
| 58 | 2.416667 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 2 | 0.4154 | 5.00/10.39 | 0.1054 | 4.52 |
| 59 | 2.458333 | pip | pip_offer__speed_1 | 59 | 0.2866 | 22.97/52.79 | 0.2515 | 19.10 |
| 59 | 2.458333 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 3 | 0.4039 | 5.79/13.78 | 0.0490 | 5.42 |
| 60 | 2.500000 | pip | pip_offer__speed_1 | 60 | 0.3154 | 4.00/19.59 | 0.2608 | 4.16 |
| 60 | 2.500000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 4 | 0.4364 | 3.20/8.59 | 0.0846 | 3.32 |
| 61 | 2.541667 | pip | pip_offer__speed_1 | 61 | 0.0715 | 5.39/28.78 | 0.0589 | 4.17 |
| 61 | 2.541667 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 5 | 0.2819 | 3.20/10.20 | 0.0629 | 3.32 |
| 62 | 2.583333 | pip | pip_offer__speed_1 | 62 | 0.2668 | 5.79/29.57 | 0.2279 | 5.00 |
| 62 | 2.583333 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 6 | 0.4331 | 3.60/12.79 | 0.0620 | 3.32 |
| 63 | 2.625000 | pip | pip_offer__speed_1 | 63 | 0.2786 | 5.00/28.78 | 0.2119 | 3.90 |
| 63 | 2.625000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 7 | 0.3861 | 6.40/16.78 | 0.0633 | 6.66 |
| 64 | 2.666667 | pip | pip_offer__speed_1 | 64 | 0.2543 | 6.39/28.78 | 0.1495 | 5.01 |
| 64 | 2.666667 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 8 | 0.4298 | 4.00/12.99 | 0.0720 | 4.25 |
| 65 | 2.708333 | pip | pip_offer__speed_1 | 65 | 0.2713 | 5.00/29.57 | 0.2327 | 4.19 |
| 65 | 2.708333 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 9 | 0.3516 | 5.00/14.39 | 0.0870 | 5.46 |
| 66 | 2.750000 | pip | pip_offer__speed_1 | 66 | 0.2847 | 5.00/28.97 | 0.1826 | 3.07 |
| 66 | 2.750000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 10 | 0.2824 | 3.20/10.79 | 0.0964 | 3.34 |
| 67 | 2.791667 | pip | pip_offer__speed_1 | 67 | 0.0989 | 4.39/29.57 | 0.0688 | 3.07 |
| 67 | 2.791667 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 11 | 0.3432 | 3.60/6.59 | 0.1005 | 3.34 |
| 68 | 2.833333 | pip | pip_offer__speed_1 | 68 | 0.3307 | 43.77/58.18 | 0.1784 | 10.92 |
| 68 | 2.833333 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 12 | 0.2690 | 3.60/7.00 | 0.0550 | 3.35 |
| 69 | 2.875000 | pip | pip_hop__speed_1.1 | 1 | 0.2382 | 23.59/31.96 | 0.0214 | 5.61 |
| 69 | 2.875000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 13 | 0.2802 | 3.20/6.40 | 0.0683 | 3.35 |
| 70 | 2.916667 | pip | pip_hop__speed_1.1 | 2 | 0.0759 | 4.39/30.78 | 0.0285 | 5.05 |
| 70 | 2.916667 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 14 | 0.2568 | 3.20/7.59 | 0.0369 | 3.36 |
| 71 | 2.958333 | pip | pip_hop__speed_1.1 | 3 | 0.1102 | 4.39/30.58 | 0.0323 | 4.49 |
| 71 | 2.958333 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 15 | 0.2404 | 3.60/7.39 | 0.0480 | 3.36 |
| 72 | 3.000000 | pip | pip_hop__speed_1.1 | 4 | 0.1400 | 4.39/30.58 | 0.0273 | 4.50 |
| 72 | 3.000000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 16 | 0.1642 | 3.20/7.00 | 0.0283 | 3.36 |
| 73 | 3.041667 | pip | pip_hop__speed_1.1 | 5 | 0.0587 | 5.00/29.98 | 0.0139 | 4.50 |
| 73 | 3.041667 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 17 | 0.1572 | 3.20/7.00 | 0.0262 | 3.37 |
| 74 | 3.083333 | pip | pip_hop__speed_1.1 | 6 | 0.0374 | 4.39/30.58 | 0.0108 | 4.51 |
| 74 | 3.083333 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 18 | 0.1227 | 3.20/7.80 | 0.0154 | 3.37 |
| 75 | 3.125000 | pip | pip_hop__speed_1.1 | 7 | 0.0355 | 5.00/30.58 | 0.0128 | 4.51 |
| 75 | 3.125000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 19 | 0.1137 | 3.60/8.59 | 0.0148 | 3.38 |
| 76 | 3.166667 | pip | pip_hop__speed_1.1 | 8 | 0.0393 | 4.20/29.79 | 0.0090 | 4.52 |
| 76 | 3.166667 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 20 | 0.1027 | 3.20/7.00 | 0.0126 | 3.38 |
| 77 | 3.208333 | pip | pip_hop__speed_1.1 | 9 | 0.0925 | 4.39/30.58 | 0.0220 | 4.89 |
| 77 | 3.208333 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 21 | 0.0971 | 3.20/7.80 | 0.0104 | 3.38 |
| 78 | 3.250000 | pip | pip_hop__speed_1.1 | 10 | 0.1594 | 4.39/29.98 | 0.0442 | 4.53 |
| 78 | 3.250000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 22 | 0.0970 | 3.20/7.00 | 0.0087 | 3.39 |
| 79 | 3.291667 | pip | pip_hop__speed_1.1 | 11 | 0.3236 | 5.20/29.18 | 0.0561 | 3.97 |
| 79 | 3.291667 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 23 | 0.0955 | 3.20/7.00 | 0.0109 | 3.39 |
| 80 | 3.333333 | pip | pip_hop__speed_1.1 | 12 | 0.0684 | 4.20/28.58 | 0.0310 | 4.26 |
| 80 | 3.333333 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 24 | 0.0786 | 3.20/7.00 | 0.0101 | 3.39 |
| 81 | 3.375000 | pip | pip_hop__speed_1.1 | 13 | 0.3211 | 4.00/27.98 | 0.0721 | 4.06 |
| 81 | 3.375000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 25 | 0.1065 | 3.20/7.00 | 0.0125 | 3.40 |
| 82 | 3.416667 | pip | pip_hop__speed_1.1 | 14 | 0.3348 | 4.20/26.38 | 0.0840 | 4.26 |
| 82 | 3.416667 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 26 | 0.1207 | 3.20/6.40 | 0.0095 | 3.40 |
| 83 | 3.458333 | pip | pip_hop__speed_1.1 | 15 | 0.4142 | 4.20/25.18 | 0.0854 | 3.12 |
| 83 | 3.458333 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 27 | 0.1334 | 3.60/7.80 | 0.0112 | 3.40 |
| 84 | 3.500000 | pip | pip_hop__speed_1.1 | 16 | 0.4079 | 4.18/23.78 | 0.1053 | 4.13 |
| 84 | 3.500000 | barnaby | barnaby_side_profile_to_front_3q__speed_1.528 | 28 | 0.1507 | 3.60/7.80 | 0.0069 | 3.40 |
| 85 | 3.541667 | pip | pip_hop__speed_1.1 | 17 | 0.2969 | 3.60/23.58 | 0.0543 | 3.99 |
| 85 | 3.541667 | barnaby | barnaby_emotion__speed_1.15 | 1 | 0.1297 | 4.00/7.59 | 0.0164 | 3.41 |
| 86 | 3.583333 | pip | pip_hop__speed_1.1 | 18 | 0.2396 | 4.39/22.98 | 0.1586 | 4.56 |
| 86 | 3.583333 | barnaby | barnaby_emotion__speed_1.15 | 2 | 0.1297 | 3.20/7.00 | 0.0110 | 3.41 |
| 87 | 3.625000 | pip | pip_hop__speed_1.1 | 19 | 0.4126 | 3.60/21.58 | 0.1937 | 3.13 |
| 87 | 3.625000 | barnaby | barnaby_emotion__speed_1.15 | 3 | 0.0769 | 3.20/7.00 | 0.0087 | 3.41 |
| 88 | 3.666667 | pip | pip_hop__speed_1.1 | 20 | 0.3327 | 7.59/20.98 | 0.1387 | 7.70 |
| 88 | 3.666667 | barnaby | barnaby_emotion__speed_1.15 | 4 | 0.0712 | 3.60/7.00 | 0.0079 | 3.42 |
| 89 | 3.708333 | pip | pip_hop__speed_1.1 | 21 | 0.3460 | 9.59/21.78 | 0.2022 | 9.42 |
| 89 | 3.708333 | barnaby | barnaby_emotion__speed_1.15 | 5 | 0.0700 | 3.60/7.00 | 0.0059 | 3.42 |
| 90 | 3.750000 | pip | pip_hop__speed_1.1 | 22 | 0.4068 | 6.59/21.78 | 0.2550 | 6.28 |
| 90 | 3.750000 | barnaby | barnaby_emotion__speed_1.15 | 6 | 0.0707 | 3.60/7.00 | 0.0087 | 3.42 |
| 91 | 3.791667 | pip | pip_hop__speed_1.1 | 23 | 0.4107 | 4.20/23.18 | 0.2091 | 4.57 |
| 91 | 3.791667 | barnaby | barnaby_emotion__speed_1.15 | 7 | 0.0678 | 3.60/7.00 | 0.0066 | 3.42 |
| 92 | 3.833333 | pip | pip_hop__speed_1.1 | 24 | 0.2266 | 4.20/23.78 | 0.0937 | 4.58 |
| 92 | 3.833333 | barnaby | barnaby_emotion__speed_1.15 | 8 | 0.0652 | 3.60/7.00 | 0.0116 | 3.42 |
| 93 | 3.875000 | pip | pip_hop__speed_1.1 | 25 | 0.3309 | 5.00/23.78 | 0.2268 | 5.15 |
| 93 | 3.875000 | barnaby | barnaby_emotion__speed_1.15 | 9 | 0.0946 | 3.60/6.59 | 0.0237 | 3.43 |
| 94 | 3.916667 | pip | pip_hop__speed_1.1 | 26 | 0.3506 | 5.00/23.37 | 0.2125 | 4.58 |
| 94 | 3.916667 | barnaby | barnaby_emotion__speed_1.15 | 10 | 0.1906 | 3.60/7.00 | 0.0696 | 3.43 |
| 95 | 3.958333 | pip | pip_hop__speed_1.1 | 27 | 0.3263 | 7.20/22.38 | 0.1185 | 7.17 |
| 95 | 3.958333 | barnaby | barnaby_emotion__speed_1.15 | 11 | 0.1097 | 3.60/6.40 | 0.0380 | 3.43 |
| 96 | 4.000000 | pip | pip_hop__speed_1.1 | 28 | 0.3076 | 9.94/23.99 | 0.1870 | 10.05 |
| 96 | 4.000000 | barnaby | barnaby_emotion__speed_1.15 | 12 | 0.0885 | 3.60/6.20 | 0.0309 | 3.43 |
| 97 | 4.041667 | pip | pip_hop__speed_1.1 | 29 | 0.2584 | 4.00/20.98 | 0.1868 | 4.31 |
| 97 | 4.041667 | barnaby | barnaby_emotion__speed_1.15 | 13 | 0.2511 | 3.20/5.60 | 0.0618 | 3.43 |
| 98 | 4.083333 | pip | pip_hop__speed_1.1 | 30 | 0.0381 | 4.20/21.17 | 0.0316 | 4.34 |
| 98 | 4.083333 | barnaby | barnaby_emotion__speed_1.15 | 14 | 0.1804 | 3.60/7.00 | 0.0280 | 3.44 |
| 99 | 4.125000 | pip | pip_hop__speed_1.1 | 31 | 0.2919 | 11.39/26.17 | 0.1982 | 11.50 |
| 99 | 4.125000 | barnaby | barnaby_emotion__speed_1.15 | 15 | 0.1070 | 3.60/7.19 | 0.0217 | 3.44 |
| 100 | 4.166667 | pip | pip_hop__speed_1.1 | 32 | 0.3131 | 13.71/30.39 | 0.2297 | 13.50 |
| 100 | 4.166667 | barnaby | barnaby_emotion__speed_1.15 | 16 | 0.0910 | 3.20/6.40 | 0.0228 | 3.44 |
| 101 | 4.208333 | pip | pip_hop__speed_1.1 | 33 | 0.3111 | 5.39/21.17 | 0.1929 | 5.17 |
| 101 | 4.208333 | barnaby | barnaby_emotion__speed_1.15 | 17 | 0.0374 | 3.20/6.20 | 0.0171 | 3.44 |
| 102 | 4.250000 | pip | pip_hop__speed_1.1 | 34 | 0.3216 | 5.04/22.97 | 0.0922 | 4.39 |
| 102 | 4.250000 | barnaby | barnaby_emotion__speed_1.15 | 18 | 0.1051 | 3.20/5.60 | 0.0287 | 3.44 |
| 103 | 4.291667 | pip | pip_hop__speed_1.1 | 35 | 0.0741 | 5.00/22.98 | 0.0769 | 4.60 |
| 103 | 4.291667 | barnaby | barnaby_emotion__speed_1.15 | 19 | 0.0909 | 3.20/5.39 | 0.0243 | 3.44 |
| 104 | 4.333333 | pip | pip_hop__speed_1.1 | 36 | 0.2458 | 4.39/23.39 | 0.1020 | 4.32 |
| 104 | 4.333333 | barnaby | barnaby_emotion__speed_1.15 | 20 | 0.0436 | 3.20/5.60 | 0.0260 | 3.44 |
| 105 | 4.375000 | pip | pip_hop__speed_1.1 | 37 | 0.3253 | 3.60/13.98 | 0.1239 | 3.16 |
| 105 | 4.375000 | barnaby | barnaby_emotion__speed_1.15 | 21 | 0.0689 | 3.20/5.60 | 0.0273 | 3.44 |
| 106 | 4.416667 | pip | pip_hop__speed_1.1 | 38 | 0.4014 | 7.20/38.75 | 0.1396 | 8.64 |
| 106 | 4.416667 | barnaby | barnaby_emotion__speed_1.15 | 22 | 0.0539 | 3.20/5.60 | 0.0269 | 3.44 |
| 107 | 4.458333 | pip | pip_hop__speed_1.1 | 39 | 0.4014 | 3.60/9.20 | 0.1585 | 4.03 |
| 107 | 4.458333 | barnaby | barnaby_emotion__speed_1.15 | 23 | 0.0264 | 3.20/5.79 | 0.0156 | 3.44 |
| 108 | 4.500000 | pip | pip_hop__speed_1.1 | 40 | 0.3717 | 5.00/16.58 | 0.1409 | 5.18 |
| 108 | 4.500000 | barnaby | barnaby_emotion__speed_1.15 | 24 | 0.0345 | 3.20/5.39 | 0.0171 | 3.44 |
| 109 | 4.541667 | pip | pip_hop__speed_1.1 | 41 | 0.1609 | 9.20/36.36 | 0.1014 | 10.36 |
| 109 | 4.541667 | barnaby | barnaby_emotion__speed_1.15 | 25 | 0.0930 | 3.60/6.00 | 0.0275 | 3.44 |
| 110 | 4.583333 | pip | pip_hop__speed_1.1 | 42 | 0.4573 | 10.79/43.35 | 0.2205 | 12.09 |
| 110 | 4.583333 | barnaby | barnaby_emotion__speed_1.15 | 26 | 0.2919 | 3.20/6.39 | 0.0480 | 3.44 |
| 111 | 4.625000 | pip | pip_hop__speed_1.1 | 43 | 0.4472 | 4.20/23.99 | 0.2031 | 4.03 |
| 111 | 4.625000 | barnaby | barnaby_emotion__speed_1.15 | 27 | 0.3434 | 3.60/5.39 | 0.0644 | 3.44 |
| 112 | 4.666667 | pip | pip_hop__speed_1.1 | 44 | 0.4256 | 5.79/28.39 | 0.1611 | 5.76 |
| 112 | 4.666667 | barnaby | barnaby_emotion__speed_1.15 | 28 | 0.2516 | 3.20/5.20 | 0.0417 | 3.44 |
| 113 | 4.708333 | pip | pip_hop__speed_1.1 | 45 | 0.4206 | 6.59/29.18 | 0.1939 | 7.39 |
| 113 | 4.708333 | barnaby | barnaby_emotion__speed_1.15 | 29 | 0.1923 | 3.60/5.20 | 0.0326 | 3.44 |
| 114 | 4.750000 | pip | pip_hop__speed_1.1 | 46 | 0.0785 | 4.20/29.79 | 0.0484 | 5.17 |
| 114 | 4.750000 | barnaby | barnaby_emotion__speed_1.15 | 30 | 0.3176 | 3.20/5.00 | 0.0567 | 3.32 |
| 115 | 4.791667 | pip | pip_hop__speed_1.1 | 47 | 0.3329 | 5.00/20.79 | 0.2197 | 5.17 |
| 115 | 4.791667 | barnaby | barnaby_emotion__speed_1.15 | 31 | 0.2980 | 3.20/5.79 | 0.0471 | 3.44 |
| 116 | 4.833333 | pip | pip_hop__speed_1.1 | 48 | 0.3770 | 3.60/20.18 | 0.2026 | 3.16 |
| 116 | 4.833333 | barnaby | barnaby_emotion__speed_1.15 | 32 | 0.2674 | 3.60/6.39 | 0.0519 | 3.44 |
| 117 | 4.875000 | pip | pip_hop__speed_1.1 | 49 | 0.1744 | 4.00/27.78 | 0.0478 | 4.03 |
| 117 | 4.875000 | barnaby | barnaby_emotion__speed_1.15 | 33 | 0.1752 | 3.20/5.39 | 0.0487 | 3.44 |
| 118 | 4.916667 | pip | pip_hop__speed_1.1 | 50 | 0.1908 | 4.39/27.78 | 0.1015 | 4.60 |
| 118 | 4.916667 | barnaby | barnaby_emotion__speed_1.15 | 34 | 0.0696 | 3.20/6.39 | 0.0236 | 3.44 |
| 119 | 4.958333 | pip | pip_hop__speed_1.1 | 51 | 0.2669 | 3.60/11.98 | 0.1478 | 3.16 |
| 119 | 4.958333 | barnaby | barnaby_emotion__speed_1.15 | 35 | 0.2001 | 3.60/6.59 | 0.0450 | 3.44 |
| 120 | 5.000000 | pip | pip_hop__speed_1.1 | 52 | 0.3090 | 5.20/28.99 | 0.1114 | 5.17 |
| 120 | 5.000000 | barnaby | barnaby_emotion__speed_1.15 | 36 | 0.1270 | 3.60/6.20 | 0.0294 | 3.44 |
| 121 | 5.041667 | pip | pip_hop__speed_1.1 | 53 | 0.0565 | 5.87/29.18 | 0.0386 | 7.18 |
| 121 | 5.041667 | barnaby | barnaby_emotion__speed_1.15 | 37 | 0.0569 | 3.60/6.40 | 0.0238 | 3.43 |
| 122 | 5.083333 | pip | pip_hop__speed_1.1 | 54 | 0.3794 | 3.20/16.79 | 0.1419 | 3.15 |
| 122 | 5.083333 | barnaby | barnaby_emotion__speed_1.15 | 38 | 0.0883 | 3.60/5.60 | 0.0275 | 3.43 |
| 123 | 5.125000 | pip | pip_hop__speed_1.1 | 55 | 0.3936 | 3.60/12.59 | 0.1863 | 3.15 |
| 123 | 5.125000 | barnaby | barnaby_emotion__speed_1.15 | 39 | 0.0286 | 3.60/5.79 | 0.0179 | 3.43 |
| 124 | 5.166667 | pip | pip_hop__speed_1.1 | 56 | 0.4270 | 3.20/13.79 | 0.2036 | 3.15 |
| 124 | 5.166667 | barnaby | barnaby_emotion__speed_1.15 | 40 | 0.0421 | 3.60/6.20 | 0.0166 | 3.43 |
| 125 | 5.208333 | pip | pip_hop__speed_1.1 | 57 | 0.4682 | 45.94/67.56 | 0.2825 | 10.60 |
| 125 | 5.208333 | barnaby | barnaby_emotion__speed_1.15 | 41 | 0.0244 | 3.60/6.39 | 0.0127 | 3.43 |
| 126 | 5.250000 | pip | pip_offer__speed_1.05 | 1 | 0.3646 | 69.40/86.33 | 0.0477 | 4.58 |
| 126 | 5.250000 | barnaby | barnaby_emotion__speed_1.15 | 42 | 0.0260 | 3.60/6.00 | 0.0138 | 3.43 |
| 127 | 5.291667 | pip | pip_offer__speed_1.05 | 2 | 0.1974 | 4.39/30.78 | 0.0309 | 4.58 |
| 127 | 5.291667 | barnaby | barnaby_emotion__speed_1.15 | 43 | 0.0267 | 3.60/6.39 | 0.0112 | 3.43 |
| 128 | 5.333333 | pip | pip_offer__speed_1.05 | 3 | 0.2645 | 4.39/30.18 | 0.0509 | 4.58 |
| 128 | 5.333333 | barnaby | barnaby_emotion__speed_1.15 | 44 | 0.0208 | 3.60/6.20 | 0.0103 | 3.42 |
| 129 | 5.375000 | pip | pip_offer__speed_1.05 | 4 | 0.2733 | 4.39/30.18 | 0.0531 | 4.57 |
| 129 | 5.375000 | barnaby | barnaby_emotion__speed_1.15 | 45 | 0.0742 | 3.60/5.79 | 0.0180 | 3.42 |
| 130 | 5.416667 | pip | pip_offer__speed_1.05 | 5 | 0.3118 | 25.17/69.18 | 0.1924 | 15.15 |
| 130 | 5.416667 | barnaby | barnaby_emotion__speed_1.15 | 46 | 0.0994 | 3.60/6.20 | 0.0263 | 3.42 |
| 131 | 5.458333 | pip | pip_offer__speed_1.05 | 6 | 0.2874 | 4.00/19.79 | 0.1755 | 4.29 |
| 131 | 5.458333 | barnaby | barnaby_emotion__speed_1.15 | 47 | 0.1318 | 3.60/6.20 | 0.0318 | 3.42 |
| 132 | 5.500000 | pip | pip_offer__speed_1.05 | 7 | 0.2057 | 4.00/19.79 | 0.0972 | 4.26 |
| 132 | 5.500000 | barnaby | barnaby_emotion__speed_1.15 | 48 | 0.1258 | 3.60/6.40 | 0.0379 | 3.42 |
| 133 | 5.541667 | pip | pip_offer__speed_1.05 | 8 | 0.2794 | 5.70/34.00 | 0.1563 | 5.91 |
| 133 | 5.541667 | barnaby | barnaby_emotion__speed_1.15 | 49 | 0.0837 | 3.60/6.39 | 0.0237 | 3.41 |
| 134 | 5.583333 | pip | pip_offer__speed_1.05 | 9 | 0.2342 | 4.20/19.79 | 0.1305 | 4.28 |
| 134 | 5.583333 | barnaby | barnaby_emotion__speed_1.15 | 50 | 0.0487 | 3.60/6.39 | 0.0179 | 3.41 |
| 135 | 5.625000 | pip | pip_offer__speed_1.05 | 10 | 0.2758 | 5.00/29.98 | 0.1034 | 4.23 |
| 135 | 5.625000 | barnaby | barnaby_emotion__speed_1.15 | 51 | 0.0413 | 3.60/6.59 | 0.0118 | 3.41 |
| 136 | 5.666667 | pip | pip_offer__speed_1.05 | 11 | 0.3186 | 8.95/29.98 | 0.1340 | 7.12 |
| 136 | 5.666667 | barnaby | barnaby_emotion__speed_1.15 | 52 | 0.0696 | 3.60/6.59 | 0.0198 | 3.41 |
| 137 | 5.708333 | pip | pip_offer__speed_1.05 | 12 | 0.2550 | 6.18/29.38 | 0.1353 | 4.27 |
| 137 | 5.708333 | barnaby | barnaby_emotion__speed_1.15 | 53 | 0.0724 | 34.95/51.15 | 0.0132 | 3.41 |
| 138 | 5.750000 | pip | pip_offer__speed_1.05 | 13 | 0.1471 | 4.20/29.38 | 0.1680 | 3.98 |
| 138 | 5.750000 | barnaby | barnaby_jump__speed_1.25 | 1 | 0.3124 | 46.00/66.55 | 0.0167 | 3.40 |
| 139 | 5.791667 | pip | pip_offer__speed_1.05 | 14 | 0.3654 | 6.40/29.38 | 0.1933 | 4.55 |
| 139 | 5.791667 | barnaby | barnaby_jump__speed_1.25 | 2 | 0.1715 | 3.20/7.00 | 0.0133 | 3.40 |
| 140 | 5.833333 | pip | pip_offer__speed_1.05 | 15 | 0.2929 | 4.20/19.79 | 0.1683 | 4.26 |
| 140 | 5.833333 | barnaby | barnaby_jump__speed_1.25 | 3 | 0.0254 | 3.20/7.00 | 0.0095 | 3.40 |
| 141 | 5.875000 | pip | pip_offer__speed_1.05 | 16 | 0.2922 | 4.20/19.79 | 0.1476 | 4.54 |
| 141 | 5.875000 | barnaby | barnaby_jump__speed_1.25 | 4 | 0.0285 | 3.60/7.19 | 0.0058 | 3.40 |
| 142 | 5.916667 | pip | pip_offer__speed_1.05 | 17 | 0.3171 | 5.20/30.18 | 0.1376 | 3.97 |
| 142 | 5.916667 | barnaby | barnaby_jump__speed_1.25 | 5 | 0.0323 | 3.46/7.00 | 0.0088 | 3.39 |
| 143 | 5.958333 | pip | pip_offer__speed_1.05 | 18 | 0.2130 | 5.39/29.18 | 0.1313 | 4.53 |
| 143 | 5.958333 | barnaby | barnaby_jump__speed_1.25 | 6 | 0.0545 | 3.60/7.59 | 0.0223 | 3.39 |
| 144 | 6.000000 | pip | pip_offer__speed_1.05 | 19 | 0.3007 | 5.39/29.18 | 0.1723 | 4.53 |
| 144 | 6.000000 | barnaby | barnaby_jump__speed_1.25 | 7 | 0.2266 | 3.60/7.99 | 0.0367 | 3.39 |
| 145 | 6.041667 | pip | pip_offer__speed_1.05 | 20 | 0.3582 | 5.00/29.38 | 0.1742 | 3.11 |
| 145 | 6.041667 | barnaby | barnaby_jump__speed_1.25 | 8 | 0.2272 | 3.60/7.80 | 0.0290 | 3.38 |
| 146 | 6.083333 | pip | pip_offer__speed_1.05 | 21 | 0.2218 | 6.20/29.18 | 0.0983 | 4.52 |
| 146 | 6.083333 | barnaby | barnaby_jump__speed_1.25 | 9 | 0.2963 | 4.00/7.39 | 0.0730 | 4.62 |
| 147 | 6.125000 | pip | pip_offer__speed_1.05 | 22 | 0.2886 | 14.79/58.80 | 0.1910 | 16.10 |
| 147 | 6.125000 | barnaby | barnaby_jump__speed_1.25 | 10 | 0.3058 | 3.60/7.39 | 0.0646 | 3.38 |
| 148 | 6.166667 | pip | pip_offer__speed_1.05 | 23 | 0.3428 | 3.60/19.79 | 0.2140 | 3.95 |
| 148 | 6.166667 | barnaby | barnaby_jump__speed_1.25 | 11 | 0.2900 | 3.60/6.39 | 0.0549 | 3.47 |
| 149 | 6.208333 | pip | pip_offer__speed_1.05 | 24 | 0.2873 | 15.20/29.38 | 0.1533 | 10.71 |
| 149 | 6.208333 | barnaby | barnaby_jump__speed_1.25 | 12 | 0.3722 | 3.20/6.00 | 0.1005 | 3.37 |
| 150 | 6.250000 | pip | pip_offer__speed_1.05 | 25 | 0.2903 | 5.00/29.98 | 0.2006 | 4.23 |
| 150 | 6.250000 | barnaby | barnaby_jump__speed_1.25 | 13 | 0.3334 | 3.60/6.00 | 0.0544 | 3.37 |
| 151 | 6.291667 | pip | pip_offer__speed_1.05 | 26 | 0.2873 | 4.24/29.98 | 0.1806 | 3.94 |
| 151 | 6.291667 | barnaby | barnaby_jump__speed_1.25 | 14 | 0.3070 | 3.60/6.39 | 0.0604 | 3.37 |
| 152 | 6.333333 | pip | pip_offer__speed_1.05 | 27 | 0.3086 | 4.00/19.79 | 0.1483 | 4.22 |
| 152 | 6.333333 | barnaby | barnaby_jump__speed_1.25 | 15 | 0.2153 | 3.60/7.00 | 0.0579 | 3.36 |
| 153 | 6.375000 | pip | pip_offer__speed_1.05 | 28 | 0.2362 | 5.39/28.20 | 0.1738 | 5.62 |
| 153 | 6.375000 | barnaby | barnaby_jump__speed_1.25 | 16 | 0.1860 | 3.60/6.20 | 0.0398 | 3.36 |
| 154 | 6.416667 | pip | pip_offer__speed_1.05 | 29 | 0.2525 | 7.39/19.59 | 0.1994 | 7.57 |
| 154 | 6.416667 | barnaby | barnaby_jump__speed_1.25 | 17 | 0.2354 | 3.20/6.20 | 0.0432 | 3.36 |
| 155 | 6.458333 | pip | pip_offer__speed_1.05 | 30 | 0.3453 | 4.00/20.59 | 0.2283 | 3.93 |
| 155 | 6.458333 | barnaby | barnaby_jump__speed_1.25 | 18 | 0.1339 | 3.60/7.00 | 0.0275 | 3.35 |
| 156 | 6.500000 | pip | pip_offer__speed_1.05 | 31 | 0.2921 | 5.39/28.78 | 0.2019 | 4.48 |
| 156 | 6.500000 | barnaby | barnaby_jump__speed_1.25 | 19 | 0.1604 | 3.20/6.40 | 0.0290 | 3.35 |
| 157 | 6.541667 | pip | pip_offer__speed_1.05 | 32 | 0.2752 | 9.79/28.78 | 0.2107 | 7.00 |
| 157 | 6.541667 | barnaby | barnaby_jump__speed_1.25 | 20 | 0.1568 | 3.60/6.59 | 0.0281 | 3.35 |
| 158 | 6.583333 | pip | pip_offer__speed_1.05 | 33 | 0.2640 | 3.60/19.79 | 0.1715 | 3.92 |
| 158 | 6.583333 | barnaby | barnaby_jump__speed_1.25 | 21 | 0.1374 | 3.60/8.00 | 0.0412 | 3.35 |
| 159 | 6.625000 | pip | pip_offer__speed_1.05 | 34 | 0.2412 | 3.60/19.79 | 0.1171 | 3.91 |
| 159 | 6.625000 | barnaby | barnaby_jump__speed_1.25 | 22 | 0.2334 | 4.20/7.99 | 0.0445 | 4.26 |
| 160 | 6.666667 | pip | pip_offer__speed_1.05 | 35 | 0.3211 | 5.00/27.17 | 0.2263 | 5.02 |
| 160 | 6.666667 | barnaby | barnaby_jump__speed_1.25 | 23 | 0.3370 | 3.60/6.39 | 0.0635 | 3.34 |
| 161 | 6.708333 | pip | pip_offer__speed_1.05 | 36 | 0.2950 | 5.00/28.78 | 0.1983 | 4.18 |
| 161 | 6.708333 | barnaby | barnaby_jump__speed_1.25 | 24 | 0.2258 | 3.20/5.79 | 0.0386 | 3.34 |
| 162 | 6.750000 | pip | pip_offer__speed_1.05 | 37 | 0.1827 | 4.20/28.78 | 0.0953 | 4.04 |
| 162 | 6.750000 | barnaby | barnaby_jump__speed_1.25 | 25 | 0.3760 | 3.20/5.39 | 0.0613 | 3.33 |
| 163 | 6.791667 | pip | pip_offer__speed_1.05 | 38 | 0.2923 | 4.20/28.78 | 0.2053 | 4.18 |
| 163 | 6.791667 | barnaby | barnaby_jump__speed_1.25 | 26 | 0.3697 | 3.20/6.59 | 0.0442 | 3.33 |
| 164 | 6.833333 | pip | pip_offer__speed_1.05 | 39 | 0.2777 | 20.79/40.36 | 0.1991 | 10.28 |
| 164 | 6.833333 | barnaby | barnaby_jump__speed_1.25 | 27 | 0.4206 | 4.20/11.59 | 0.0619 | 4.54 |
| 165 | 6.875000 | pip | pip_offer__speed_1.05 | 40 | 0.2694 | 4.00/19.79 | 0.1431 | 4.17 |
| 165 | 6.875000 | barnaby | barnaby_jump__speed_1.25 | 28 | 0.4146 | 4.00/19.39 | 0.0889 | 4.23 |
| 166 | 6.916667 | pip | pip_offer__speed_1.05 | 41 | 0.2463 | 6.00/28.78 | 0.1424 | 4.99 |
| 166 | 6.916667 | barnaby | barnaby_jump__speed_1.25 | 29 | 0.4158 | 3.20/6.20 | 0.0731 | 3.32 |
| 167 | 6.958333 | pip | pip_offer__speed_1.05 | 42 | 0.1934 | 13.81/30.58 | 0.1689 | 7.48 |
| 167 | 6.958333 | barnaby | barnaby_jump__speed_1.25 | 30 | 0.4272 | 3.00/5.39 | 0.0743 | 3.02 |
| 168 | 7.000000 | pip | pip_offer__speed_1.05 | 43 | 0.2555 | 5.00/28.78 | 0.1543 | 4.15 |
| 168 | 7.000000 | barnaby | barnaby_jump__speed_1.25 | 31 | 0.3626 | 3.20/6.39 | 0.0514 | 3.31 |
| 169 | 7.041667 | pip | pip_offer__speed_1.05 | 44 | 0.2880 | 4.20/28.78 | 0.1492 | 3.87 |
| 169 | 7.041667 | barnaby | barnaby_jump__speed_1.25 | 32 | 0.3892 | 4.20/8.00 | 0.0725 | 4.52 |
| 170 | 7.083333 | pip | pip_offer__speed_1.05 | 45 | 0.1757 | 5.00/28.17 | 0.1432 | 4.15 |
| 170 | 7.083333 | barnaby | barnaby_jump__speed_1.25 | 33 | 0.3395 | 4.20/9.20 | 0.0713 | 4.51 |
| 171 | 7.125000 | pip | pip_offer__speed_1.05 | 46 | 0.2558 | 4.39/18.79 | 0.1840 | 4.97 |
| 171 | 7.125000 | barnaby | barnaby_jump__speed_1.25 | 34 | 0.2872 | 4.20/9.20 | 0.0909 | 4.21 |
| 172 | 7.166667 | pip | pip_offer__speed_1.05 | 47 | 0.3265 | 5.39/28.78 | 0.2218 | 4.41 |
| 172 | 7.166667 | barnaby | barnaby_jump__speed_1.25 | 35 | 0.3387 | 4.00/8.79 | 0.1043 | 4.20 |
| 173 | 7.208333 | pip | pip_offer__speed_1.05 | 48 | 0.2244 | 4.91/28.78 | 0.1062 | 4.13 |
| 173 | 7.208333 | barnaby | barnaby_jump__speed_1.25 | 36 | 0.2749 | 3.20/6.40 | 0.0583 | 3.29 |
| 174 | 7.250000 | pip | pip_offer__speed_1.05 | 49 | 0.2288 | 19.59/32.37 | 0.1883 | 20.08 |
| 174 | 7.250000 | barnaby | barnaby_jump__speed_1.25 | 37 | 0.3540 | 3.60/6.40 | 0.0744 | 4.20 |
| 175 | 7.291667 | pip | pip_offer__speed_1.05 | 50 | 0.2628 | 5.01/28.78 | 0.1880 | 3.85 |
| 175 | 7.291667 | barnaby | barnaby_jump__speed_1.25 | 38 | 0.2606 | 3.60/7.19 | 0.0833 | 3.29 |
| 176 | 7.333333 | pip | pip_offer__speed_1.05 | 51 | 0.2353 | 12.19/28.97 | 0.1418 | 10.16 |
| 176 | 7.333333 | barnaby | barnaby_jump__speed_1.25 | 39 | 0.2712 | 3.60/8.00 | 0.0709 | 3.28 |
| 177 | 7.375000 | pip | pip_offer__speed_1.05 | 52 | 0.2764 | 6.20/28.78 | 0.2164 | 4.39 |
| 177 | 7.375000 | barnaby | barnaby_jump__speed_1.25 | 40 | 0.3588 | 5.00/8.39 | 0.0669 | 4.77 |
| 178 | 7.416667 | pip | pip_offer__speed_1.05 | 53 | 0.2911 | 4.20/28.78 | 0.1956 | 3.84 |
| 178 | 7.416667 | barnaby | barnaby_jump__speed_1.25 | 41 | 0.4153 | 4.00/8.79 | 0.0995 | 4.18 |
| 179 | 7.458333 | pip | pip_offer__speed_1.05 | 54 | 0.2231 | 4.39/28.17 | 0.1010 | 3.83 |
| 179 | 7.458333 | barnaby | barnaby_jump__speed_1.25 | 42 | 0.4545 | 3.60/7.00 | 0.0986 | 3.27 |
| 180 | 7.500000 | pip | pip_offer__speed_1.05 | 55 | 0.2513 | 5.79/28.17 | 0.1682 | 4.92 |
| 180 | 7.500000 | barnaby | barnaby_jump__speed_1.25 | 43 | 0.3879 | 3.60/6.40 | 0.0522 | 3.27 |
| 181 | 7.541667 | pip | pip_offer__speed_1.05 | 56 | 0.2676 | 10.37/28.17 | 0.2398 | 7.10 |
| 181 | 7.541667 | barnaby | barnaby_jump__speed_1.25 | 44 | 0.4077 | 4.39/11.20 | 0.0731 | 4.75 |
| 182 | 7.583333 | pip | pip_offer__speed_1.05 | 57 | 0.3032 | 4.39/18.79 | 0.2615 | 4.36 |
| 182 | 7.583333 | barnaby | barnaby_jump__speed_1.25 | 45 | 0.3705 | 3.60/9.20 | 0.0792 | 4.16 |
| 183 | 7.625000 | pip | pip_offer__speed_1.05 | 58 | 0.2749 | 52.00/72.39 | 0.1213 | 4.09 |
| 183 | 7.625000 | barnaby | barnaby_jump__speed_1.25 | 46 | 0.3367 | 3.60/8.20 | 0.0576 | 4.16 |
| 184 | 7.666667 | pip | pip_hop__speed_1.05 | 1 | 0.2464 | 52.34/63.71 | 0.0205 | 5.45 |
| 184 | 7.666667 | barnaby | barnaby_jump__speed_1.25 | 47 | 0.3785 | 3.60/6.00 | 0.0604 | 3.26 |
| 185 | 7.708333 | pip | pip_hop__speed_1.05 | 2 | 0.0938 | 5.00/29.38 | 0.0256 | 4.87 |
| 185 | 7.708333 | barnaby | barnaby_jump__speed_1.25 | 48 | 0.4525 | 3.20/9.00 | 0.0816 | 3.25 |
| 186 | 7.750000 | pip | pip_hop__speed_1.05 | 3 | 0.1078 | 4.39/29.38 | 0.0322 | 4.89 |
| 186 | 7.750000 | barnaby | barnaby_jump__speed_1.25 | 49 | 0.4475 | 3.60/9.79 | 0.0667 | 4.14 |
| 187 | 7.791667 | pip | pip_hop__speed_1.05 | 4 | 0.1376 | 4.91/30.18 | 0.0268 | 4.15 |
| 187 | 7.791667 | barnaby | barnaby_jump__speed_1.25 | 50 | 0.4387 | 4.20/7.99 | 0.1175 | 4.43 |
| 188 | 7.833333 | pip | pip_hop__speed_1.05 | 5 | 0.0506 | 4.20/29.18 | 0.0157 | 4.83 |
| 188 | 7.833333 | barnaby | barnaby_jump__speed_1.25 | 51 | 0.4286 | 35.00/53.13 | 0.1398 | 4.13 |
| 189 | 7.875000 | pip | pip_hop__speed_1.05 | 6 | 0.0382 | 5.00/29.18 | 0.0131 | 2.98 |
| 189 | 7.875000 | barnaby | barnaby_turn__speed_1.2 | 1 | 0.2369 | 96.89/119.33 | 0.0152 | 3.24 |
| 190 | 7.916667 | pip | pip_hop__speed_1.05 | 7 | 0.0239 | 4.39/29.18 | 0.0129 | 4.33 |
| 190 | 7.916667 | barnaby | barnaby_turn__speed_1.2 | 2 | 0.0381 | 3.20/6.40 | 0.0097 | 3.24 |
| 191 | 7.958333 | pip | pip_hop__speed_1.05 | 8 | 0.0269 | 4.20/29.18 | 0.0095 | 4.32 |
| 191 | 7.958333 | barnaby | barnaby_turn__speed_1.2 | 3 | 0.0329 | 3.20/6.59 | 0.0079 | 3.23 |
| 192 | 8.000000 | pip | pip_hop__speed_1.05 | 9 | 0.0406 | 4.73/29.38 | 0.0137 | 4.32 |
| 192 | 8.000000 | barnaby | barnaby_turn__speed_1.2 | 4 | 0.0351 | 3.20/7.00 | 0.0073 | 3.23 |
| 193 | 8.041667 | pip | pip_hop__speed_1.05 | 10 | 0.0874 | 5.00/29.18 | 0.0246 | 5.07 |
| 193 | 8.041667 | barnaby | barnaby_turn__speed_1.2 | 5 | 0.0336 | 3.20/7.00 | 0.0070 | 3.23 |
| 194 | 8.083333 | pip | pip_hop__speed_1.05 | 11 | 0.3223 | 5.00/27.78 | 0.0560 | 4.85 |
| 194 | 8.083333 | barnaby | barnaby_turn__speed_1.2 | 6 | 0.0335 | 3.20/7.00 | 0.0078 | 3.22 |
| 195 | 8.125000 | pip | pip_hop__speed_1.05 | 12 | 0.1274 | 4.39/27.78 | 0.0478 | 4.31 |
| 195 | 8.125000 | barnaby | barnaby_turn__speed_1.2 | 7 | 0.0324 | 3.00/7.00 | 0.0046 | 3.22 |
| 196 | 8.166667 | pip | pip_hop__speed_1.05 | 13 | 0.0532 | 3.72/27.78 | 0.0256 | 4.04 |
| 196 | 8.166667 | barnaby | barnaby_turn__speed_1.2 | 8 | 0.0335 | 3.00/7.00 | 0.0041 | 3.22 |
| 197 | 8.208333 | pip | pip_hop__speed_1.05 | 14 | 0.3324 | 3.60/25.78 | 0.0901 | 3.86 |
| 197 | 8.208333 | barnaby | barnaby_turn__speed_1.2 | 9 | 0.0327 | 3.00/7.00 | 0.0055 | 3.22 |
| 198 | 8.250000 | pip | pip_hop__speed_1.05 | 15 | 0.3778 | 4.00/24.98 | 0.0999 | 4.03 |
| 198 | 8.250000 | barnaby | barnaby_turn__speed_1.2 | 10 | 0.0335 | 3.00/6.59 | 0.0055 | 3.21 |
| 199 | 8.291667 | pip | pip_hop__speed_1.05 | 16 | 0.3868 | 4.20/23.78 | 0.1097 | 3.76 |
| 199 | 8.291667 | barnaby | barnaby_turn__speed_1.2 | 11 | 0.0419 | 3.00/7.00 | 0.0136 | 3.21 |
| 200 | 8.333333 | pip | pip_hop__speed_1.05 | 17 | 0.4048 | 3.60/22.18 | 0.1304 | 3.75 |
| 200 | 8.333333 | barnaby | barnaby_turn__speed_1.2 | 12 | 0.0800 | 3.20/6.20 | 0.0236 | 3.21 |
| 201 | 8.375000 | pip | pip_hop__speed_1.05 | 18 | 0.1020 | 3.60/22.18 | 0.0423 | 4.02 |
| 201 | 8.375000 | barnaby | barnaby_turn__speed_1.2 | 13 | 0.0982 | 3.20/7.00 | 0.0331 | 3.20 |
| 202 | 8.416667 | pip | pip_hop__speed_1.05 | 19 | 0.2921 | 4.39/21.58 | 0.1672 | 4.81 |
| 202 | 8.416667 | barnaby | barnaby_turn__speed_1.2 | 14 | 0.2036 | 3.00/6.39 | 0.0446 | 3.20 |
| 203 | 8.458333 | pip | pip_hop__speed_1.05 | 20 | 0.4038 | 3.20/20.18 | 0.2127 | 3.74 |
| 203 | 8.458333 | barnaby | barnaby_turn__speed_1.2 | 15 | 0.2511 | 3.00/7.00 | 0.0564 | 3.20 |
| 204 | 8.500000 | pip | pip_hop__speed_1.05 | 21 | 0.3345 | 7.19/19.99 | 0.1225 | 7.21 |
| 204 | 8.500000 | barnaby | barnaby_turn__speed_1.2 | 16 | 0.2847 | 3.20/7.00 | 0.0631 | 3.20 |
| 205 | 8.541667 | pip | pip_hop__speed_1.05 | 22 | 0.3468 | 9.00/20.18 | 0.2036 | 8.80 |
| 205 | 8.541667 | barnaby | barnaby_turn__speed_1.2 | 17 | 0.2260 | 3.60/7.00 | 0.0487 | 3.19 |
| 206 | 8.583333 | pip | pip_hop__speed_1.05 | 23 | 0.4049 | 5.00/20.38 | 0.2543 | 5.34 |
| 206 | 8.583333 | barnaby | barnaby_turn__speed_1.2 | 18 | 0.2350 | 3.60/7.19 | 0.0671 | 4.07 |
| 207 | 8.625000 | pip | pip_hop__speed_1.05 | 24 | 0.4075 | 4.39/21.58 | 0.2415 | 4.79 |
| 207 | 8.625000 | barnaby | barnaby_turn__speed_1.2 | 19 | 0.3184 | 4.00/9.39 | 0.0841 | 4.35 |
| 208 | 8.666667 | pip | pip_hop__speed_1.05 | 25 | 0.2854 | 4.20/21.97 | 0.1100 | 4.26 |
| 208 | 8.666667 | barnaby | barnaby_turn__speed_1.2 | 20 | 0.3110 | 3.00/5.39 | 0.0722 | 2.90 |
| 209 | 8.708333 | pip | pip_hop__speed_1.05 | 26 | 0.2506 | 17.39/26.58 | 0.1717 | 17.30 |
| 209 | 8.708333 | barnaby | barnaby_turn__speed_1.2 | 21 | 0.2116 | 3.00/6.00 | 0.0501 | 3.18 |
| 210 | 8.750000 | pip | pip_hop__speed_1.05 | 27 | 0.3772 | 3.82/21.78 | 0.2249 | 3.99 |
| 210 | 8.750000 | barnaby | barnaby_turn__speed_1.2 | 22 | 0.2772 | 3.60/7.00 | 0.0811 | 4.05 |
| 211 | 8.791667 | pip | pip_hop__speed_1.05 | 28 | 0.3323 | 3.60/20.77 | 0.2402 | 3.72 |
| 211 | 8.791667 | barnaby | barnaby_turn__speed_1.2 | 23 | 0.1754 | 3.20/5.39 | 0.0748 | 3.18 |
| 212 | 8.833333 | pip | pip_hop__speed_1.05 | 29 | 0.1882 | 6.40/20.38 | 0.1668 | 6.64 |
| 212 | 8.833333 | barnaby | barnaby_turn__speed_1.2 | 24 | 0.1866 | 3.20/5.39 | 0.0458 | 3.18 |
| 213 | 8.875000 | pip | pip_hop__speed_1.05 | 30 | 0.3161 | 4.20/18.98 | 0.1878 | 4.24 |
| 213 | 8.875000 | barnaby | barnaby_turn__speed_1.2 | 25 | 0.2439 | 3.00/5.20 | 0.0685 | 3.17 |
| 214 | 8.916667 | pip | pip_hop__speed_1.05 | 31 | 0.0362 | 4.20/18.98 | 0.0295 | 3.99 |
| 214 | 8.916667 | barnaby | barnaby_turn__speed_1.2 | 26 | 0.1104 | 3.20/5.39 | 0.0554 | 3.17 |
| 215 | 8.958333 | pip | pip_hop__speed_1.05 | 32 | 0.2654 | 7.00/28.99 | 0.2105 | 7.42 |
| 215 | 8.958333 | barnaby | barnaby_turn__speed_1.2 | 27 | 0.1367 | 3.20/5.79 | 0.0563 | 3.17 |
| 216 | 9.000000 | pip | pip_hop__speed_1.05 | 33 | 0.3142 | 4.20/19.58 | 0.2413 | 3.97 |
| 216 | 9.000000 | barnaby | barnaby_turn__speed_1.2 | 28 | 0.0685 | 3.00/6.00 | 0.0395 | 3.17 |
| 217 | 9.041667 | pip | pip_hop__speed_1.05 | 34 | 0.3182 | 15.38/21.77 | 0.1861 | 15.34 |
| 217 | 9.041667 | barnaby | barnaby_turn__speed_1.2 | 29 | 0.0811 | 3.00/5.00 | 0.0443 | 3.16 |
| 218 | 9.083333 | pip | pip_hop__speed_1.05 | 35 | 0.2862 | 4.00/19.77 | 0.1613 | 3.97 |
| 218 | 9.083333 | barnaby | barnaby_turn__speed_1.2 | 30 | 0.0382 | 3.00/5.00 | 0.0164 | 3.16 |
| 219 | 9.125000 | pip | pip_hop__speed_1.05 | 36 | 0.2461 | 4.20/20.98 | 0.1398 | 3.97 |
| 219 | 9.125000 | barnaby | barnaby_turn__speed_1.2 | 31 | 0.0245 | 3.00/5.00 | 0.0115 | 2.88 |
| 220 | 9.166667 | pip | pip_hop__speed_1.05 | 37 | 0.0487 | 4.20/20.78 | 0.0420 | 4.22 |
| 220 | 9.166667 | barnaby | barnaby_turn__speed_1.2 | 32 | 0.0182 | 3.00/5.00 | 0.0068 | 2.88 |
| 221 | 9.208333 | pip | pip_hop__speed_1.05 | 38 | 0.2992 | 3.20/13.79 | 0.1202 | 2.90 |
| 221 | 9.208333 | barnaby | barnaby_turn__speed_1.2 | 33 | 0.0171 | 3.00/5.00 | 0.0056 | 2.87 |
| 222 | 9.250000 | pip | pip_hop__speed_1.05 | 39 | 0.3253 | 3.60/10.98 | 0.1527 | 3.69 |
| 222 | 9.250000 | barnaby | barnaby_turn__speed_1.2 | 34 | 0.0190 | 3.00/5.00 | 0.0057 | 2.87 |
| 223 | 9.291667 | pip | pip_hop__speed_1.05 | 40 | 0.3962 | 9.00/39.35 | 0.1356 | 9.49 |
| 223 | 9.291667 | barnaby | barnaby_turn__speed_1.2 | 35 | 0.0166 | 3.00/5.00 | 0.0056 | 2.87 |
| 224 | 9.333333 | pip | pip_hop__speed_1.05 | 41 | 0.4304 | 3.00/7.20 | 0.1549 | 2.90 |
| 224 | 9.333333 | barnaby | barnaby_turn__speed_1.2 | 36 | 0.0167 | 3.00/5.00 | 0.0069 | 2.87 |
| 225 | 9.375000 | pip | pip_hop__speed_1.05 | 42 | 0.3431 | 8.00/32.76 | 0.1203 | 4.74 |
| 225 | 9.375000 | barnaby | barnaby_turn__speed_1.2 | 37 | 0.0150 | 3.00/5.00 | 0.0046 | 3.15 |
| 226 | 9.416667 | pip | pip_hop__speed_1.05 | 43 | 0.1928 | 8.00/32.16 | 0.1271 | 9.43 |
| 226 | 9.416667 | barnaby | barnaby_turn__speed_1.2 | 38 | 0.0149 | 3.00/5.00 | 0.0042 | 2.87 |
| 227 | 9.458333 | pip | pip_hop__speed_1.05 | 44 | 0.4540 | 9.83/39.54 | 0.2170 | 11.06 |
| 227 | 9.458333 | barnaby | barnaby_turn__speed_1.2 | 39 | 0.0148 | 3.00/5.00 | 0.0048 | 2.87 |
| 228 | 9.500000 | pip | pip_hop__speed_1.05 | 45 | 0.4417 | 5.00/23.20 | 0.2074 | 4.73 |
| 228 | 9.500000 | barnaby | barnaby_turn__speed_1.2 | 40 | 0.0136 | 3.00/5.00 | 0.0048 | 2.87 |
| 229 | 9.541667 | pip | pip_hop__speed_1.05 | 46 | 0.4231 | 7.39/17.39 | 0.1739 | 7.62 |
| 229 | 9.541667 | barnaby | barnaby_turn__speed_1.2 | 41 | 0.0130 | 3.00/5.00 | 0.0066 | 3.09 |
| 230 | 9.583333 | pip | pip_hop__speed_1.05 | 47 | 0.4219 | 8.52/26.99 | 0.1968 | 8.62 |
| 230 | 9.583333 | barnaby | barnaby_turn__speed_1.2 | 42 | 0.0114 | 3.00/5.00 | 0.0054 | 2.86 |
| 231 | 9.625000 | pip | pip_hop__speed_1.05 | 48 | 0.1503 | 3.60/26.99 | 0.1005 | 4.55 |
| 231 | 9.625000 | barnaby | barnaby_turn__speed_1.2 | 43 | 0.0103 | 3.00/5.00 | 0.0038 | 2.96 |
| 232 | 9.666667 | pip | pip_hop__speed_1.05 | 49 | 0.2850 | 8.20/26.38 | 0.1860 | 8.66 |
| 232 | 9.666667 | barnaby | barnaby_turn__speed_1.2 | 44 | 0.0101 | 3.00/5.00 | 0.0048 | 3.14 |
| 233 | 9.708333 | pip | pip_hop__speed_1.05 | 50 | 0.3800 | 4.39/26.19 | 0.1900 | 2.89 |
| 233 | 9.708333 | barnaby | barnaby_turn__speed_1.2 | 45 | 0.0108 | 3.00/5.00 | 0.0052 | 2.86 |
| 234 | 9.750000 | pip | pip_hop__speed_1.05 | 51 | 0.1663 | 17.41/27.38 | 0.0419 | 3.94 |
| 234 | 9.750000 | barnaby | barnaby_turn__speed_1.2 | 46 | 0.0265 | 3.00/5.00 | 0.0151 | 3.14 |
| 235 | 9.791667 | pip | pip_hop__speed_1.05 | 52 | 0.1573 | 4.34/24.58 | 0.1332 | 4.20 |
| 235 | 9.791667 | barnaby | barnaby_turn__speed_1.2 | 47 | 0.0354 | 3.00/5.00 | 0.0169 | 3.14 |
| 236 | 9.833333 | pip | pip_hop__speed_1.05 | 53 | 0.2389 | 7.20/23.97 | 0.1064 | 7.48 |
| 236 | 9.833333 | barnaby | barnaby_turn__speed_1.2 | 48 | 0.0530 | 3.00/5.00 | 0.0283 | 3.14 |
| 237 | 9.875000 | pip | pip_hop__speed_1.05 | 54 | 0.3122 | 3.20/10.59 | 0.1084 | 2.89 |
| 237 | 9.875000 | barnaby | barnaby_turn__speed_1.2 | 49 | 0.1122 | 3.00/5.00 | 0.0541 | 3.14 |
| 238 | 9.916667 | pip | pip_hop__speed_1.05 | 55 | 0.1099 | 5.94/26.38 | 0.0655 | 6.64 |
| 238 | 9.916667 | barnaby | barnaby_turn__speed_1.2 | 50 | 0.2056 | 3.20/5.00 | 0.0944 | 3.14 |
| 239 | 9.958333 | pip | pip_hop__speed_1.05 | 56 | 0.1654 | 3.00/19.59 | 0.1125 | 2.88 |
| 239 | 9.958333 | barnaby | barnaby_turn__speed_1.2 | 51 | 0.1431 | 3.00/5.00 | 0.0688 | 3.14 |

## Appendix B — Every cache-frame alpha measurement

| asset | cache f | union alpha MAD | prev silhouette IoU | flow-edge MAD | outer alpha width p95 / max source px |
| --- | --- | --- | --- | --- | --- |
| pip_offer__speed_1 | 0 | 0.00000 | 1.0000 | — | 3.597 / 21.581 |
| pip_offer__speed_1 | 1 | 0.01415 | 0.9557 | 0.04753 | 3.317 / 21.581 |
| pip_offer__speed_1 | 2 | 0.00404 | 0.9873 | 0.02961 | 3.197 / 20.784 |
| pip_offer__speed_1 | 3 | 0.02017 | 0.9384 | 0.05110 | 3.197 / 20.784 |
| pip_offer__speed_1 | 4 | 0.01831 | 0.9428 | 0.03751 | 3.197 / 20.784 |
| pip_offer__speed_1 | 5 | 0.04114 | 0.8732 | 0.12317 | 9.391 / 27.763 |
| pip_offer__speed_1 | 6 | 0.07845 | 0.7638 | 0.17101 | 2.800 / 13.591 |
| pip_offer__speed_1 | 7 | 0.03544 | 0.8842 | 0.13173 | 4.000 / 13.591 |
| pip_offer__speed_1 | 8 | 0.04025 | 0.8667 | 0.18781 | 3.000 / 13.591 |
| pip_offer__speed_1 | 9 | 0.04466 | 0.8591 | 0.13734 | 3.000 / 13.591 |
| pip_offer__speed_1 | 10 | 0.01910 | 0.9402 | 0.11158 | 3.000 / 13.591 |
| pip_offer__speed_1 | 11 | 0.05024 | 0.8447 | 0.17556 | 3.597 / 13.591 |
| pip_offer__speed_1 | 12 | 0.05708 | 0.8277 | 0.14325 | 2.800 / 13.591 |
| pip_offer__speed_1 | 13 | 0.01286 | 0.9598 | 0.07928 | 3.000 / 14.394 |
| pip_offer__speed_1 | 14 | 0.04614 | 0.8554 | 0.15700 | 4.200 / 15.981 |
| pip_offer__speed_1 | 15 | 0.08012 | 0.7603 | 0.18761 | 2.800 / 14.394 |
| pip_offer__speed_1 | 16 | 0.06864 | 0.7872 | 0.15471 | 3.597 / 14.394 |
| pip_offer__speed_1 | 17 | 0.05896 | 0.8029 | 0.18968 | 3.000 / 14.394 |
| pip_offer__speed_1 | 18 | 0.05941 | 0.8100 | 0.16248 | 2.800 / 14.394 |
| pip_offer__speed_1 | 19 | 0.01705 | 0.9438 | 0.10180 | 3.597 / 14.394 |
| pip_offer__speed_1 | 20 | 0.04484 | 0.8571 | 0.18601 | 6.197 / 16.994 |
| pip_offer__speed_1 | 21 | 0.06337 | 0.8076 | 0.19785 | 2.197 / 14.394 |
| pip_offer__speed_1 | 22 | 0.02046 | 0.9355 | 0.12765 | 2.800 / 13.591 |
| pip_offer__speed_1 | 23 | 0.05696 | 0.8175 | 0.15305 | 4.000 / 13.591 |
| pip_offer__speed_1 | 24 | 0.08866 | 0.7260 | 0.22272 | 2.800 / 14.394 |
| pip_offer__speed_1 | 25 | 0.05556 | 0.8195 | 0.16162 | 5.394 / 17.591 |
| pip_offer__speed_1 | 26 | 0.04607 | 0.8462 | 0.17668 | 3.197 / 14.394 |
| pip_offer__speed_1 | 27 | 0.03928 | 0.8746 | 0.14293 | 2.800 / 14.394 |
| pip_offer__speed_1 | 28 | 0.04375 | 0.8604 | 0.17655 | 4.394 / 19.788 |
| pip_offer__speed_1 | 29 | 0.04324 | 0.8581 | 0.18097 | 5.197 / 19.384 |
| pip_offer__speed_1 | 30 | 0.03652 | 0.8806 | 0.10961 | 2.800 / 14.394 |
| pip_offer__speed_1 | 31 | 0.09257 | 0.7069 | 0.24064 | 6.000 / 25.975 |
| pip_offer__speed_1 | 32 | 0.06798 | 0.7637 | 0.21356 | 7.591 / 31.166 |
| pip_offer__speed_1 | 33 | 0.07044 | 0.7724 | 0.19652 | 3.000 / 13.591 |
| pip_offer__speed_1 | 34 | 0.06344 | 0.7867 | 0.17738 | 7.797 / 21.388 |
| pip_offer__speed_1 | 35 | 0.05021 | 0.8261 | 0.20702 | 2.197 / 13.591 |
| pip_offer__speed_1 | 36 | 0.04191 | 0.8606 | 0.15293 | 2.800 / 13.591 |
| pip_offer__speed_1 | 37 | 0.03973 | 0.8733 | 0.21073 | 3.197 / 13.591 |
| pip_offer__speed_1 | 38 | 0.05906 | 0.8149 | 0.19480 | 4.197 / 15.788 |
| pip_offer__speed_1 | 39 | 0.03608 | 0.8796 | 0.14927 | 2.800 / 13.591 |
| pip_offer__speed_1 | 40 | 0.07525 | 0.7556 | 0.19173 | 3.197 / 16.181 |
| pip_offer__speed_1 | 41 | 0.04974 | 0.8245 | 0.17360 | 8.591 / 32.757 |
| pip_offer__speed_1 | 42 | 0.05150 | 0.8276 | 0.15171 | 3.000 / 13.591 |
| pip_offer__speed_1 | 43 | 0.04758 | 0.8373 | 0.15575 | 5.010 / 21.172 |
| pip_offer__speed_1 | 44 | 0.02913 | 0.8961 | 0.17103 | 3.197 / 13.591 |
| pip_offer__speed_1 | 45 | 0.03993 | 0.8662 | 0.15025 | 3.000 / 13.591 |
| pip_offer__speed_1 | 46 | 0.03307 | 0.8930 | 0.17886 | 3.000 / 13.591 |
| pip_offer__speed_1 | 47 | 0.05888 | 0.8104 | 0.19698 | 5.197 / 13.591 |
| pip_offer__speed_1 | 48 | 0.04760 | 0.8413 | 0.13837 | 2.800 / 13.591 |
| pip_offer__speed_1 | 49 | 0.08650 | 0.7180 | 0.19112 | 7.000 / 31.757 |
| pip_offer__speed_1 | 50 | 0.06707 | 0.7750 | 0.17119 | 2.800 / 13.591 |
| pip_offer__speed_1 | 51 | 0.01416 | 0.9510 | 0.10206 | 3.000 / 13.591 |
| pip_offer__speed_1 | 52 | 0.02376 | 0.9200 | 0.17644 | 3.197 / 13.591 |
| pip_offer__speed_1 | 53 | 0.04568 | 0.8482 | 0.21097 | 3.197 / 13.591 |
| pip_offer__speed_1 | 54 | 0.04178 | 0.8606 | 0.14493 | 3.000 / 13.591 |
| pip_offer__speed_1 | 55 | 0.02672 | 0.9128 | 0.20183 | 4.197 / 14.581 |
| pip_offer__speed_1 | 56 | 0.03867 | 0.8745 | 0.16834 | 4.198 / 13.591 |
| pip_offer__speed_1 | 57 | 0.02690 | 0.9100 | 0.09274 | 2.800 / 13.591 |
| pip_offer__speed_1 | 58 | 0.06941 | 0.7708 | 0.18988 | 4.997 / 20.181 |
| pip_offer__speed_1 | 59 | 0.07610 | 0.7284 | 0.25149 | 13.788 / 37.800 |
| pip_offer__speed_1 | 60 | 0.10174 | 0.6691 | 0.26078 | 3.000 / 13.591 |
| pip_offer__speed_1 | 61 | 0.00262 | 0.9902 | 0.05886 | 3.000 / 13.591 |
| pip_offer__speed_1 | 62 | 0.04452 | 0.8466 | 0.22791 | 3.597 / 14.000 |
| pip_offer__speed_1 | 63 | 0.05753 | 0.8088 | 0.21192 | 2.800 / 13.591 |
| pip_offer__speed_1 | 64 | 0.04254 | 0.8548 | 0.14950 | 3.597 / 13.591 |
| pip_offer__speed_1 | 65 | 0.04809 | 0.8304 | 0.23273 | 3.000 / 13.591 |
| pip_offer__speed_1 | 66 | 0.07076 | 0.7723 | 0.18259 | 2.197 / 13.591 |
| pip_offer__speed_1 | 67 | 0.00588 | 0.9801 | 0.06880 | 2.197 / 13.591 |
| pip_offer__speed_1 | 68 | 0.06242 | 0.7937 | 0.17844 | 7.797 / 20.784 |
| pip_hop__speed_1.1 | 0 | 0.00000 | 1.0000 | — | 4.197 / 22.378 |
| pip_hop__speed_1.1 | 1 | 0.00088 | 0.9964 | 0.02139 | 4.000 / 22.184 |
| pip_hop__speed_1.1 | 2 | 0.00264 | 0.9904 | 0.02845 | 3.597 / 21.388 |
| pip_hop__speed_1.1 | 3 | 0.00490 | 0.9810 | 0.03230 | 3.197 / 21.388 |
| pip_hop__speed_1.1 | 4 | 0.00635 | 0.9760 | 0.02730 | 3.197 / 21.194 |
| pip_hop__speed_1.1 | 5 | 0.00203 | 0.9918 | 0.01390 | 3.197 / 20.591 |
| pip_hop__speed_1.1 | 6 | 0.00067 | 0.9975 | 0.01084 | 3.197 / 21.194 |
| pip_hop__speed_1.1 | 7 | 0.00072 | 0.9974 | 0.01278 | 3.197 / 21.194 |
| pip_hop__speed_1.1 | 8 | 0.00060 | 0.9975 | 0.00896 | 3.197 / 20.591 |
| pip_hop__speed_1.1 | 9 | 0.00292 | 0.9887 | 0.02197 | 3.457 / 21.194 |
| pip_hop__speed_1.1 | 10 | 0.00642 | 0.9760 | 0.04422 | 3.197 / 21.194 |
| pip_hop__speed_1.1 | 11 | 0.01779 | 0.9346 | 0.05612 | 2.800 / 13.591 |
| pip_hop__speed_1.1 | 12 | 0.00196 | 0.9929 | 0.03097 | 3.000 / 20.591 |
| pip_hop__speed_1.1 | 13 | 0.02228 | 0.9190 | 0.07209 | 2.860 / 18.588 |
| pip_hop__speed_1.1 | 14 | 0.02672 | 0.9041 | 0.08402 | 3.000 / 18.588 |
| pip_hop__speed_1.1 | 15 | 0.04660 | 0.8363 | 0.08536 | 2.197 / 14.394 |
| pip_hop__speed_1.1 | 16 | 0.05118 | 0.8179 | 0.10532 | 2.900 / 16.994 |
| pip_hop__speed_1.1 | 17 | 0.01754 | 0.9329 | 0.05428 | 2.800 / 15.788 |
| pip_hop__speed_1.1 | 18 | 0.02004 | 0.9247 | 0.15856 | 3.197 / 16.391 |
| pip_hop__speed_1.1 | 19 | 0.06694 | 0.7653 | 0.19372 | 2.197 / 14.581 |
| pip_hop__speed_1.1 | 20 | 0.03498 | 0.8635 | 0.13871 | 5.394 / 14.991 |
| pip_hop__speed_1.1 | 21 | 0.03905 | 0.8498 | 0.20218 | 6.591 / 15.184 |
| pip_hop__speed_1.1 | 22 | 0.06386 | 0.7692 | 0.25496 | 4.394 / 14.991 |
| pip_hop__speed_1.1 | 23 | 0.05693 | 0.7930 | 0.20908 | 3.197 / 15.788 |
| pip_hop__speed_1.1 | 24 | 0.01269 | 0.9499 | 0.09370 | 3.197 / 15.981 |
| pip_hop__speed_1.1 | 25 | 0.04400 | 0.8298 | 0.22678 | 3.597 / 15.981 |
| pip_hop__speed_1.1 | 26 | 0.06337 | 0.7653 | 0.21247 | 3.197 / 15.981 |
| pip_hop__speed_1.1 | 27 | 0.02870 | 0.8915 | 0.11846 | 5.000 / 15.184 |
| pip_hop__speed_1.1 | 28 | 0.04881 | 0.8111 | 0.18697 | 7.000 / 16.391 |
| pip_hop__speed_1.1 | 29 | 0.04917 | 0.8078 | 0.18681 | 3.000 / 14.388 |
| pip_hop__speed_1.1 | 30 | 0.00123 | 0.9946 | 0.03157 | 3.020 / 14.388 |
| pip_hop__speed_1.1 | 31 | 0.05763 | 0.7809 | 0.19816 | 8.000 / 18.575 |
| pip_hop__speed_1.1 | 32 | 0.05866 | 0.7585 | 0.22971 | 9.394 / 21.388 |
| pip_hop__speed_1.1 | 33 | 0.06653 | 0.7435 | 0.19286 | 3.597 / 14.388 |
| pip_hop__speed_1.1 | 34 | 0.02346 | 0.9078 | 0.09217 | 3.049 / 15.788 |
| pip_hop__speed_1.1 | 35 | 0.00349 | 0.9856 | 0.07689 | 3.197 / 15.788 |
| pip_hop__speed_1.1 | 36 | 0.01388 | 0.9434 | 0.10204 | 3.000 / 16.197 |
| pip_hop__speed_1.1 | 37 | 0.02464 | 0.9025 | 0.12387 | 2.197 / 8.197 |
| pip_hop__speed_1.1 | 38 | 0.03463 | 0.8693 | 0.13958 | 6.000 / 26.966 |
| pip_hop__speed_1.1 | 39 | 0.04391 | 0.8382 | 0.15846 | 2.800 / 6.394 |
| pip_hop__speed_1.1 | 40 | 0.03498 | 0.8709 | 0.14093 | 3.597 / 11.588 |
| pip_hop__speed_1.1 | 41 | 0.00890 | 0.9660 | 0.10145 | 7.197 / 24.575 |
| pip_hop__speed_1.1 | 42 | 0.08914 | 0.6909 | 0.22048 | 8.398 / 30.363 |
| pip_hop__speed_1.1 | 43 | 0.07257 | 0.7239 | 0.20308 | 2.800 / 21.797 |
| pip_hop__speed_1.1 | 44 | 0.06876 | 0.7469 | 0.16108 | 4.000 / 19.394 |
| pip_hop__speed_1.1 | 45 | 0.05212 | 0.8121 | 0.19389 | 5.138 / 20.591 |
| pip_hop__speed_1.1 | 46 | 0.00320 | 0.9876 | 0.04840 | 3.597 / 20.591 |
| pip_hop__speed_1.1 | 47 | 0.05651 | 0.7821 | 0.21973 | 3.597 / 13.591 |
| pip_hop__speed_1.1 | 48 | 0.06382 | 0.7558 | 0.20264 | 2.197 / 13.788 |
| pip_hop__speed_1.1 | 49 | 0.00778 | 0.9694 | 0.04776 | 2.800 / 18.781 |
| pip_hop__speed_1.1 | 50 | 0.00901 | 0.9638 | 0.10149 | 3.197 / 18.781 |
| pip_hop__speed_1.1 | 51 | 0.02750 | 0.8929 | 0.14780 | 2.197 / 6.394 |
| pip_hop__speed_1.1 | 52 | 0.03023 | 0.8847 | 0.11136 | 3.597 / 19.988 |
| pip_hop__speed_1.1 | 53 | 0.00280 | 0.9883 | 0.03856 | 5.000 / 20.181 |
| pip_hop__speed_1.1 | 54 | 0.03301 | 0.8754 | 0.14195 | 2.197 / 11.394 |
| pip_hop__speed_1.1 | 55 | 0.04407 | 0.8351 | 0.18630 | 2.197 / 8.394 |
| pip_hop__speed_1.1 | 56 | 0.05486 | 0.8013 | 0.20364 | 2.197 / 9.591 |
| pip_hop__speed_1.1 | 57 | 0.08687 | 0.6946 | 0.28253 | 7.394 / 17.197 |
| pip_hop__speed_1.1 | 58 | 0.03108 | 0.8772 | 0.13551 | 4.197 / 24.969 |
| pip_offer__speed_1.05 | 0 | 0.00000 | 1.0000 | — | 3.597 / 21.581 |
| pip_offer__speed_1.05 | 1 | 0.01457 | 0.9550 | 0.04768 | 3.197 / 21.581 |
| pip_offer__speed_1.05 | 2 | 0.00618 | 0.9807 | 0.03087 | 3.197 / 20.784 |
| pip_offer__speed_1.05 | 3 | 0.01877 | 0.9434 | 0.05093 | 3.197 / 20.784 |
| pip_offer__speed_1.05 | 4 | 0.02419 | 0.9260 | 0.05314 | 3.197 / 20.784 |
| pip_offer__speed_1.05 | 5 | 0.08660 | 0.7381 | 0.19239 | 10.597 / 38.597 |
| pip_offer__speed_1.05 | 6 | 0.08778 | 0.7315 | 0.17554 | 3.000 / 13.591 |
| pip_offer__speed_1.05 | 7 | 0.02782 | 0.9127 | 0.09719 | 2.980 / 13.591 |
| pip_offer__speed_1.05 | 8 | 0.03848 | 0.8736 | 0.15629 | 4.138 / 23.788 |
| pip_offer__speed_1.05 | 9 | 0.04852 | 0.8479 | 0.13050 | 3.000 / 13.591 |
| pip_offer__speed_1.05 | 10 | 0.02545 | 0.9206 | 0.10343 | 2.970 / 13.591 |
| pip_offer__speed_1.05 | 11 | 0.03614 | 0.8907 | 0.13404 | 5.000 / 13.591 |
| pip_offer__speed_1.05 | 12 | 0.03614 | 0.8904 | 0.13532 | 3.000 / 13.591 |
| pip_offer__speed_1.05 | 13 | 0.03038 | 0.9043 | 0.16796 | 2.800 / 13.591 |
| pip_offer__speed_1.05 | 14 | 0.07577 | 0.7799 | 0.19329 | 3.197 / 15.788 |
| pip_offer__speed_1.05 | 15 | 0.05375 | 0.8297 | 0.16828 | 3.000 / 17.788 |
| pip_offer__speed_1.05 | 16 | 0.06453 | 0.8033 | 0.14761 | 3.197 / 14.394 |
| pip_offer__speed_1.05 | 17 | 0.04677 | 0.8572 | 0.13759 | 2.800 / 14.394 |
| pip_offer__speed_1.05 | 18 | 0.02725 | 0.9093 | 0.13134 | 3.197 / 14.394 |
| pip_offer__speed_1.05 | 19 | 0.03765 | 0.8807 | 0.17226 | 3.197 / 13.591 |
| pip_offer__speed_1.05 | 20 | 0.06462 | 0.8100 | 0.17419 | 2.197 / 14.394 |
| pip_offer__speed_1.05 | 21 | 0.01576 | 0.9510 | 0.09826 | 3.197 / 13.591 |
| pip_offer__speed_1.05 | 22 | 0.08380 | 0.7410 | 0.19099 | 11.394 / 41.591 |
| pip_offer__speed_1.05 | 23 | 0.09955 | 0.6938 | 0.21402 | 2.800 / 14.394 |
| pip_offer__speed_1.05 | 24 | 0.04811 | 0.8487 | 0.15331 | 7.591 / 16.378 |
| pip_offer__speed_1.05 | 25 | 0.05055 | 0.8345 | 0.20061 | 3.000 / 14.394 |
| pip_offer__speed_1.05 | 26 | 0.06043 | 0.8131 | 0.18063 | 2.800 / 14.394 |
| pip_offer__speed_1.05 | 27 | 0.03876 | 0.8814 | 0.14825 | 3.000 / 14.394 |
| pip_offer__speed_1.05 | 28 | 0.03039 | 0.9044 | 0.17376 | 4.000 / 19.197 |
| pip_offer__speed_1.05 | 29 | 0.05969 | 0.8048 | 0.19939 | 5.394 / 14.394 |
| pip_offer__speed_1.05 | 30 | 0.08203 | 0.7396 | 0.22831 | 2.800 / 14.394 |
| pip_offer__speed_1.05 | 31 | 0.06804 | 0.7814 | 0.20191 | 3.197 / 14.394 |
| pip_offer__speed_1.05 | 32 | 0.04955 | 0.8254 | 0.21071 | 5.000 / 18.378 |
| pip_offer__speed_1.05 | 33 | 0.06908 | 0.7737 | 0.17151 | 2.800 / 13.591 |
| pip_offer__speed_1.05 | 34 | 0.01767 | 0.9412 | 0.11708 | 2.800 / 13.591 |
| pip_offer__speed_1.05 | 35 | 0.07070 | 0.7716 | 0.22626 | 3.597 / 19.575 |
| pip_offer__speed_1.05 | 36 | 0.08305 | 0.7415 | 0.19831 | 3.000 / 13.591 |
| pip_offer__speed_1.05 | 37 | 0.01602 | 0.9482 | 0.09533 | 2.900 / 13.591 |
| pip_offer__speed_1.05 | 38 | 0.08569 | 0.7267 | 0.20533 | 3.000 / 13.591 |
| pip_offer__speed_1.05 | 39 | 0.06319 | 0.7800 | 0.19906 | 7.394 / 29.163 |
| pip_offer__speed_1.05 | 40 | 0.05486 | 0.8193 | 0.14308 | 3.000 / 13.591 |
| pip_offer__speed_1.05 | 41 | 0.04303 | 0.8548 | 0.14242 | 3.597 / 13.591 |
| pip_offer__speed_1.05 | 42 | 0.02923 | 0.8945 | 0.16892 | 5.394 / 21.388 |
| pip_offer__speed_1.05 | 43 | 0.06096 | 0.8017 | 0.15434 | 3.000 / 13.591 |
| pip_offer__speed_1.05 | 44 | 0.03025 | 0.9040 | 0.14919 | 2.800 / 13.591 |
| pip_offer__speed_1.05 | 45 | 0.03940 | 0.8736 | 0.14321 | 3.000 / 13.591 |
| pip_offer__speed_1.05 | 46 | 0.04807 | 0.8390 | 0.18395 | 3.597 / 13.591 |
| pip_offer__speed_1.05 | 47 | 0.09762 | 0.6990 | 0.22179 | 3.197 / 13.591 |
| pip_offer__speed_1.05 | 48 | 0.02291 | 0.9224 | 0.10618 | 3.000 / 13.591 |
| pip_offer__speed_1.05 | 49 | 0.04312 | 0.8539 | 0.18833 | 14.591 / 23.369 |
| pip_offer__speed_1.05 | 50 | 0.04390 | 0.8532 | 0.18800 | 2.800 / 13.591 |
| pip_offer__speed_1.05 | 51 | 0.02182 | 0.9259 | 0.14176 | 7.394 / 17.181 |
| pip_offer__speed_1.05 | 52 | 0.05328 | 0.8245 | 0.21644 | 3.197 / 13.591 |
| pip_offer__speed_1.05 | 53 | 0.07333 | 0.7676 | 0.19559 | 2.800 / 13.591 |
| pip_offer__speed_1.05 | 54 | 0.01915 | 0.9379 | 0.10103 | 2.800 / 13.591 |
| pip_offer__speed_1.05 | 55 | 0.06008 | 0.8022 | 0.16820 | 3.597 / 13.591 |
| pip_offer__speed_1.05 | 56 | 0.07218 | 0.7560 | 0.23975 | 5.197 / 16.378 |
| pip_offer__speed_1.05 | 57 | 0.10745 | 0.6682 | 0.26153 | 3.197 / 13.591 |
| pip_offer__speed_1.05 | 58 | 0.01896 | 0.9339 | 0.12130 | 3.000 / 13.591 |
| pip_hop__speed_1.05 | 0 | 0.00000 | 1.0000 | — | 4.197 / 22.378 |
| pip_hop__speed_1.05 | 1 | 0.00083 | 0.9966 | 0.02048 | 4.000 / 22.184 |
| pip_hop__speed_1.05 | 2 | 0.00220 | 0.9919 | 0.02557 | 3.577 / 21.388 |
| pip_hop__speed_1.05 | 3 | 0.00481 | 0.9807 | 0.03217 | 3.597 / 21.388 |
| pip_hop__speed_1.05 | 4 | 0.00624 | 0.9765 | 0.02679 | 3.059 / 20.591 |
| pip_hop__speed_1.05 | 5 | 0.00188 | 0.9921 | 0.01567 | 3.557 / 21.194 |
| pip_hop__speed_1.05 | 6 | 0.00121 | 0.9955 | 0.01308 | 2.197 / 14.591 |
| pip_hop__speed_1.05 | 7 | 0.00075 | 0.9973 | 0.01289 | 3.197 / 20.591 |
| pip_hop__speed_1.05 | 8 | 0.00054 | 0.9979 | 0.00953 | 3.197 / 20.591 |
| pip_hop__speed_1.05 | 9 | 0.00101 | 0.9957 | 0.01371 | 3.197 / 20.591 |
| pip_hop__speed_1.05 | 10 | 0.00329 | 0.9876 | 0.02463 | 3.758 / 21.194 |
| pip_hop__speed_1.05 | 11 | 0.01770 | 0.9344 | 0.05604 | 3.597 / 19.988 |
| pip_hop__speed_1.05 | 12 | 0.00559 | 0.9788 | 0.04781 | 3.197 / 19.988 |
| pip_hop__speed_1.05 | 13 | 0.00172 | 0.9934 | 0.02561 | 3.000 / 20.591 |
| pip_hop__speed_1.05 | 14 | 0.03010 | 0.8911 | 0.09014 | 2.870 / 18.588 |
| pip_hop__speed_1.05 | 15 | 0.03124 | 0.8874 | 0.09986 | 3.000 / 17.984 |
| pip_hop__speed_1.05 | 16 | 0.04165 | 0.8503 | 0.10967 | 2.800 / 14.591 |
| pip_hop__speed_1.05 | 17 | 0.05454 | 0.8039 | 0.13039 | 2.800 / 15.788 |
| pip_hop__speed_1.05 | 18 | 0.00434 | 0.9830 | 0.04233 | 3.000 / 15.788 |
| pip_hop__speed_1.05 | 19 | 0.02716 | 0.8989 | 0.16720 | 3.597 / 16.391 |
| pip_hop__speed_1.05 | 20 | 0.05911 | 0.7892 | 0.21273 | 2.800 / 14.581 |
| pip_hop__speed_1.05 | 21 | 0.03501 | 0.8632 | 0.12250 | 5.394 / 14.991 |
| pip_hop__speed_1.05 | 22 | 0.03807 | 0.8522 | 0.20360 | 6.591 / 15.184 |
| pip_hop__speed_1.05 | 23 | 0.06037 | 0.7785 | 0.25431 | 4.000 / 14.991 |
| pip_hop__speed_1.05 | 24 | 0.05463 | 0.7994 | 0.24147 | 3.597 / 15.788 |
| pip_hop__speed_1.05 | 25 | 0.02023 | 0.9207 | 0.11002 | 3.197 / 15.981 |
| pip_hop__speed_1.05 | 26 | 0.02282 | 0.9089 | 0.17175 | 13.000 / 19.772 |
| pip_hop__speed_1.05 | 27 | 0.05531 | 0.7965 | 0.22487 | 3.000 / 15.981 |
| pip_hop__speed_1.05 | 28 | 0.04995 | 0.8089 | 0.24016 | 2.800 / 15.378 |
| pip_hop__speed_1.05 | 29 | 0.03608 | 0.8544 | 0.16680 | 5.000 / 15.184 |
| pip_hop__speed_1.05 | 30 | 0.02792 | 0.8919 | 0.18776 | 3.197 / 14.581 |
| pip_hop__speed_1.05 | 31 | 0.00107 | 0.9955 | 0.02953 | 3.010 / 14.388 |
| pip_hop__speed_1.05 | 32 | 0.05633 | 0.7765 | 0.21045 | 5.600 / 21.991 |
| pip_hop__speed_1.05 | 33 | 0.07259 | 0.7218 | 0.24134 | 3.000 / 14.388 |
| pip_hop__speed_1.05 | 34 | 0.04994 | 0.8057 | 0.18612 | 11.591 / 16.181 |
| pip_hop__speed_1.05 | 35 | 0.02636 | 0.8911 | 0.16126 | 3.000 / 14.991 |
| pip_hop__speed_1.05 | 36 | 0.01600 | 0.9355 | 0.13975 | 3.000 / 15.788 |
| pip_hop__speed_1.05 | 37 | 0.00303 | 0.9873 | 0.04204 | 3.197 / 15.788 |
| pip_hop__speed_1.05 | 38 | 0.01845 | 0.9255 | 0.12024 | 2.197 / 10.591 |
| pip_hop__speed_1.05 | 39 | 0.02283 | 0.9101 | 0.15269 | 2.800 / 8.591 |
| pip_hop__speed_1.05 | 40 | 0.03637 | 0.8618 | 0.13562 | 7.197 / 29.560 |
| pip_hop__speed_1.05 | 41 | 0.04965 | 0.8178 | 0.15488 | 2.197 / 4.394 |
| pip_hop__speed_1.05 | 42 | 0.02508 | 0.9045 | 0.12026 | 3.597 / 11.588 |
| pip_hop__speed_1.05 | 43 | 0.01260 | 0.9512 | 0.12711 | 7.158 / 24.575 |
| pip_hop__speed_1.05 | 44 | 0.08855 | 0.6906 | 0.21699 | 8.398 / 30.363 |
| pip_hop__speed_1.05 | 45 | 0.07134 | 0.7249 | 0.20741 | 3.597 / 17.984 |
| pip_hop__speed_1.05 | 46 | 0.06855 | 0.7445 | 0.17394 | 5.794 / 13.197 |
| pip_hop__speed_1.05 | 47 | 0.05891 | 0.7848 | 0.19678 | 6.551 / 20.591 |
| pip_hop__speed_1.05 | 48 | 0.01005 | 0.9591 | 0.10047 | 3.457 / 20.591 |
| pip_hop__speed_1.05 | 49 | 0.02787 | 0.8907 | 0.18599 | 6.591 / 20.591 |
| pip_hop__speed_1.05 | 50 | 0.04716 | 0.8211 | 0.19000 | 2.197 / 13.788 |
| pip_hop__speed_1.05 | 51 | 0.00778 | 0.9689 | 0.04195 | 3.000 / 21.388 |
| pip_hop__speed_1.05 | 52 | 0.01933 | 0.9204 | 0.13318 | 3.197 / 18.781 |
| pip_hop__speed_1.05 | 53 | 0.03047 | 0.8785 | 0.10637 | 5.697 / 18.781 |
| pip_hop__speed_1.05 | 54 | 0.01995 | 0.9239 | 0.10835 | 2.197 / 8.394 |
| pip_hop__speed_1.05 | 55 | 0.00649 | 0.9742 | 0.06554 | 5.059 / 19.988 |
| pip_hop__speed_1.05 | 56 | 0.00890 | 0.9644 | 0.11253 | 2.197 / 15.394 |
| pip_hop__speed_1.05 | 57 | 0.03589 | 0.8650 | 0.13822 | 3.197 / 12.591 |
| pip_hop__speed_1.05 | 58 | 0.06098 | 0.7714 | 0.19742 | 4.000 / 12.197 |
| barnaby_walk__speed_1.25 | 0 | 0.00000 | 1.0000 | — | 2.197 / 4.394 |
| barnaby_walk__speed_1.25 | 1 | 0.00031 | 0.9986 | 0.01340 | 2.197 / 3.597 |
| barnaby_walk__speed_1.25 | 2 | 0.00017 | 0.9993 | 0.00887 | 2.197 / 4.000 |
| barnaby_walk__speed_1.25 | 3 | 0.00014 | 0.9992 | 0.00629 | 2.197 / 4.200 |
| barnaby_walk__speed_1.25 | 4 | 0.00024 | 0.9991 | 0.00884 | 2.197 / 4.200 |
| barnaby_walk__speed_1.25 | 5 | 0.00040 | 0.9982 | 0.00873 | 2.197 / 4.200 |
| barnaby_walk__speed_1.25 | 6 | 0.00052 | 0.9974 | 0.02038 | 2.197 / 4.200 |
| barnaby_walk__speed_1.25 | 7 | 0.00148 | 0.9936 | 0.03583 | 2.197 / 4.200 |
| barnaby_walk__speed_1.25 | 8 | 0.00140 | 0.9939 | 0.02499 | 2.197 / 4.997 |
| barnaby_walk__speed_1.25 | 9 | 0.00394 | 0.9824 | 0.03582 | 2.197 / 5.000 |
| barnaby_walk__speed_1.25 | 10 | 0.00348 | 0.9840 | 0.04959 | 2.197 / 4.394 |
| barnaby_walk__speed_1.25 | 11 | 0.00404 | 0.9821 | 0.03899 | 2.197 / 4.197 |
| barnaby_walk__speed_1.25 | 12 | 0.00876 | 0.9610 | 0.05773 | 2.197 / 4.394 |
| barnaby_walk__speed_1.25 | 13 | 0.00561 | 0.9744 | 0.03326 | 2.197 / 4.997 |
| barnaby_walk__speed_1.25 | 14 | 0.00939 | 0.9575 | 0.04598 | 2.197 / 4.200 |
| barnaby_walk__speed_1.25 | 15 | 0.00816 | 0.9633 | 0.04985 | 2.197 / 4.000 |
| barnaby_walk__speed_1.25 | 16 | 0.00759 | 0.9655 | 0.05430 | 2.197 / 4.000 |
| barnaby_walk__speed_1.25 | 17 | 0.01243 | 0.9433 | 0.06091 | 2.197 / 3.597 |
| barnaby_walk__speed_1.25 | 18 | 0.00813 | 0.9625 | 0.03267 | 2.197 / 3.597 |
| barnaby_walk__speed_1.25 | 19 | 0.01588 | 0.9266 | 0.05903 | 2.197 / 4.197 |
| barnaby_walk__speed_1.25 | 20 | 0.01626 | 0.9247 | 0.08223 | 2.800 / 4.394 |
| barnaby_walk__speed_1.25 | 21 | 0.01489 | 0.9285 | 0.06885 | 3.197 / 8.394 |
| barnaby_walk__speed_1.25 | 22 | 0.01407 | 0.9323 | 0.05229 | 3.597 / 8.400 |
| barnaby_walk__speed_1.25 | 23 | 0.01849 | 0.9110 | 0.05621 | 3.597 / 8.400 |
| barnaby_walk__speed_1.25 | 24 | 0.01290 | 0.9368 | 0.04734 | 2.800 / 8.594 |
| barnaby_walk__speed_1.25 | 25 | 0.02405 | 0.8850 | 0.07024 | 2.900 / 7.000 |
| barnaby_walk__speed_1.25 | 26 | 0.01523 | 0.9254 | 0.04781 | 3.000 / 5.197 |
| barnaby_walk__speed_1.25 | 27 | 0.02004 | 0.9054 | 0.15769 | 4.000 / 8.591 |
| barnaby_walk__speed_1.25 | 28 | 0.02764 | 0.8716 | 0.17269 | 2.197 / 5.000 |
| barnaby_walk__speed_1.25 | 29 | 0.01809 | 0.9113 | 0.04333 | 2.197 / 3.597 |
| barnaby_walk__speed_1.25 | 30 | 0.03481 | 0.8385 | 0.06699 | 2.197 / 4.000 |
| barnaby_walk__speed_1.25 | 31 | 0.01720 | 0.9165 | 0.04728 | 2.800 / 7.394 |
| barnaby_walk__speed_1.25 | 32 | 0.03091 | 0.8545 | 0.06452 | 4.197 / 7.000 |
| barnaby_walk__speed_1.25 | 33 | 0.02481 | 0.8834 | 0.05793 | 2.197 / 4.197 |
| barnaby_walk__speed_1.25 | 34 | 0.02496 | 0.8827 | 0.09193 | 4.394 / 6.394 |
| barnaby_walk__speed_1.25 | 35 | 0.03887 | 0.8259 | 0.10931 | 3.197 / 9.994 |
| barnaby_walk__speed_1.25 | 36 | 0.02163 | 0.8979 | 0.04886 | 2.197 / 5.794 |
| barnaby_walk__speed_1.25 | 37 | 0.04257 | 0.8080 | 0.08313 | 3.197 / 9.000 |
| barnaby_walk__speed_1.25 | 38 | 0.02351 | 0.8886 | 0.06896 | 4.000 / 9.800 |
| barnaby_walk__speed_1.25 | 39 | 0.03178 | 0.8534 | 0.10277 | 4.197 / 8.400 |
| barnaby_walk__speed_1.25 | 40 | 0.03411 | 0.8406 | 0.08051 | 4.197 / 9.197 |
| barnaby_walk__speed_1.25 | 41 | 0.02373 | 0.8855 | 0.06216 | 2.800 / 6.394 |
| barnaby_walk__speed_1.25 | 42 | 0.04296 | 0.8010 | 0.07069 | 2.197 / 6.197 |
| barnaby_walk__speed_1.25 | 43 | 0.02351 | 0.8827 | 0.05021 | 4.197 / 9.394 |
| barnaby_walk__speed_1.25 | 44 | 0.03819 | 0.8202 | 0.08635 | 4.997 / 9.591 |
| barnaby_walk__speed_1.25 | 45 | 0.04465 | 0.7960 | 0.08262 | 4.200 / 8.594 |
| barnaby_walk__speed_1.25 | 46 | 0.03727 | 0.8291 | 0.08034 | 3.000 / 4.997 |
| barnaby_walk__speed_1.25 | 47 | 0.02720 | 0.8704 | 0.05973 | 2.800 / 7.797 |
| barnaby_walk__speed_1.25 | 48 | 0.04390 | 0.7994 | 0.07567 | 2.197 / 5.197 |
| barnaby_walk__speed_1.25 | 49 | 0.02494 | 0.8803 | 0.05905 | 2.197 / 4.197 |
| barnaby_walk__speed_1.25 | 50 | 0.03768 | 0.8227 | 0.05896 | 3.197 / 5.394 |
| barnaby_walk__speed_1.25 | 51 | 0.02980 | 0.8570 | 0.06790 | 3.197 / 8.400 |
| barnaby_walk__speed_1.25 | 52 | 0.03015 | 0.8542 | 0.08167 | 4.997 / 9.197 |
| barnaby_walk__speed_1.25 | 53 | 0.03657 | 0.8272 | 0.06731 | 3.597 / 10.197 |
| barnaby_walk__speed_1.25 | 54 | 0.02364 | 0.8844 | 0.06711 | 2.197 / 4.200 |
| barnaby_walk__speed_1.25 | 55 | 0.04477 | 0.7951 | 0.09154 | 3.000 / 8.788 |
| barnaby_walk__speed_1.25 | 56 | 0.02753 | 0.8713 | 0.05232 | 2.800 / 6.197 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 0 | 0.00000 | 1.0000 | — | 2.197 / 4.000 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 1 | 0.08493 | 0.7761 | 0.06686 | 2.197 / 9.391 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 2 | 0.12305 | 0.6893 | 0.10541 | 3.000 / 6.397 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 3 | 0.06122 | 0.8327 | 0.04897 | 3.597 / 8.788 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 4 | 0.09547 | 0.7511 | 0.08456 | 2.197 / 5.394 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 5 | 0.04700 | 0.8705 | 0.06294 | 2.197 / 7.000 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 6 | 0.06241 | 0.8334 | 0.06205 | 2.197 / 8.197 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 7 | 0.03374 | 0.9079 | 0.06329 | 4.394 / 10.984 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 8 | 0.03423 | 0.9055 | 0.07201 | 2.800 / 8.591 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 9 | 0.02281 | 0.9364 | 0.08699 | 3.597 / 9.994 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 10 | 0.01360 | 0.9616 | 0.09639 | 2.197 / 7.000 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 11 | 0.02756 | 0.9257 | 0.10047 | 2.197 / 4.000 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 12 | 0.01582 | 0.9576 | 0.05501 | 2.197 / 4.200 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 13 | 0.01685 | 0.9553 | 0.06834 | 2.197 / 3.597 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 14 | 0.01325 | 0.9651 | 0.03694 | 2.197 / 5.394 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 15 | 0.01074 | 0.9725 | 0.04796 | 2.197 / 4.997 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 16 | 0.00582 | 0.9843 | 0.02832 | 2.197 / 4.997 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 17 | 0.00489 | 0.9875 | 0.02621 | 2.197 / 5.000 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 18 | 0.00202 | 0.9949 | 0.01538 | 2.197 / 5.000 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 19 | 0.00205 | 0.9942 | 0.01481 | 2.197 / 5.000 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 20 | 0.00148 | 0.9963 | 0.01264 | 2.197 / 4.997 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 21 | 0.00051 | 0.9988 | 0.01039 | 2.197 / 4.394 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 22 | 0.00032 | 0.9992 | 0.00873 | 2.197 / 4.997 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 23 | 0.00049 | 0.9986 | 0.01088 | 2.197 / 4.997 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 24 | 0.00053 | 0.9986 | 0.01006 | 2.197 / 4.997 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 25 | 0.00060 | 0.9986 | 0.01254 | 2.197 / 4.997 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 26 | 0.00047 | 0.9987 | 0.00954 | 2.197 / 4.200 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 27 | 0.00052 | 0.9988 | 0.01121 | 2.197 / 4.997 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 28 | 0.00028 | 0.9995 | 0.00688 | 2.197 / 4.997 |
| barnaby_side_profile_to_front_3q__speed_1.528 | 29 | 0.00000 | 1.0000 | 0.00000 | 2.197 / 4.997 |
| barnaby_emotion__speed_1.15 | 0 | 0.00000 | 1.0000 | — | 2.197 / 4.997 |
| barnaby_emotion__speed_1.15 | 1 | 0.00072 | 0.9992 | 0.01639 | 2.197 / 4.997 |
| barnaby_emotion__speed_1.15 | 2 | 0.00048 | 0.9989 | 0.01101 | 2.197 / 4.997 |
| barnaby_emotion__speed_1.15 | 3 | 0.00027 | 0.9995 | 0.00866 | 2.197 / 4.394 |
| barnaby_emotion__speed_1.15 | 4 | 0.00025 | 0.9994 | 0.00789 | 2.197 / 4.394 |
| barnaby_emotion__speed_1.15 | 5 | 0.00016 | 0.9997 | 0.00588 | 2.197 / 4.394 |
| barnaby_emotion__speed_1.15 | 6 | 0.00033 | 0.9993 | 0.00871 | 2.197 / 4.200 |
| barnaby_emotion__speed_1.15 | 7 | 0.00033 | 0.9991 | 0.00662 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 8 | 0.00049 | 0.9990 | 0.01164 | 2.197 / 4.000 |
| barnaby_emotion__speed_1.15 | 9 | 0.00264 | 0.9938 | 0.02370 | 2.197 / 4.200 |
| barnaby_emotion__speed_1.15 | 10 | 0.01332 | 0.9692 | 0.06960 | 2.197 / 4.394 |
| barnaby_emotion__speed_1.15 | 11 | 0.00567 | 0.9874 | 0.03804 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 12 | 0.00362 | 0.9920 | 0.03094 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 13 | 0.01905 | 0.9576 | 0.06181 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 14 | 0.00951 | 0.9788 | 0.02803 | 2.197 / 4.394 |
| barnaby_emotion__speed_1.15 | 15 | 0.00529 | 0.9879 | 0.02173 | 2.197 / 4.394 |
| barnaby_emotion__speed_1.15 | 16 | 0.00409 | 0.9910 | 0.02278 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 17 | 0.00108 | 0.9971 | 0.01705 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 18 | 0.00495 | 0.9891 | 0.02871 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 19 | 0.00408 | 0.9907 | 0.02429 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 20 | 0.00190 | 0.9959 | 0.02595 | 2.197 / 4.000 |
| barnaby_emotion__speed_1.15 | 21 | 0.00311 | 0.9930 | 0.02732 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 22 | 0.00227 | 0.9948 | 0.02686 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 23 | 0.00102 | 0.9976 | 0.01564 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 24 | 0.00142 | 0.9964 | 0.01707 | 2.197 / 3.197 |
| barnaby_emotion__speed_1.15 | 25 | 0.00496 | 0.9890 | 0.02748 | 2.197 / 4.000 |
| barnaby_emotion__speed_1.15 | 26 | 0.02318 | 0.9481 | 0.04801 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 27 | 0.03650 | 0.9204 | 0.06436 | 2.197 / 3.197 |
| barnaby_emotion__speed_1.15 | 28 | 0.01727 | 0.9619 | 0.04173 | 2.197 / 3.197 |
| barnaby_emotion__speed_1.15 | 29 | 0.01068 | 0.9763 | 0.03256 | 2.197 / 4.000 |
| barnaby_emotion__speed_1.15 | 30 | 0.03214 | 0.9300 | 0.05671 | 2.118 / 3.000 |
| barnaby_emotion__speed_1.15 | 31 | 0.02475 | 0.9461 | 0.04714 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 32 | 0.01915 | 0.9585 | 0.05186 | 2.197 / 4.000 |
| barnaby_emotion__speed_1.15 | 33 | 0.00988 | 0.9786 | 0.04865 | 2.197 / 4.000 |
| barnaby_emotion__speed_1.15 | 34 | 0.00323 | 0.9931 | 0.02362 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 35 | 0.01161 | 0.9741 | 0.04500 | 2.197 / 4.200 |
| barnaby_emotion__speed_1.15 | 36 | 0.00673 | 0.9849 | 0.02939 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 37 | 0.00272 | 0.9935 | 0.02378 | 2.197 / 4.200 |
| barnaby_emotion__speed_1.15 | 38 | 0.00435 | 0.9906 | 0.02747 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 39 | 0.00130 | 0.9974 | 0.01792 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 40 | 0.00183 | 0.9961 | 0.01664 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 41 | 0.00106 | 0.9977 | 0.01274 | 2.197 / 3.597 |
| barnaby_emotion__speed_1.15 | 42 | 0.00123 | 0.9972 | 0.01375 | 2.197 / 4.000 |
| barnaby_emotion__speed_1.15 | 43 | 0.00077 | 0.9983 | 0.01116 | 2.197 / 4.000 |
| barnaby_emotion__speed_1.15 | 44 | 0.00050 | 0.9991 | 0.01031 | 2.197 / 4.000 |
| barnaby_emotion__speed_1.15 | 45 | 0.00338 | 0.9921 | 0.01804 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 46 | 0.00532 | 0.9882 | 0.02632 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 47 | 0.00857 | 0.9810 | 0.03178 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 48 | 0.00733 | 0.9834 | 0.03794 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 49 | 0.00483 | 0.9892 | 0.02368 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 50 | 0.00205 | 0.9951 | 0.01789 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 51 | 0.00112 | 0.9976 | 0.01181 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 52 | 0.00256 | 0.9941 | 0.01984 | 2.197 / 4.197 |
| barnaby_emotion__speed_1.15 | 53 | 0.00068 | 0.9986 | 0.01321 | 2.197 / 4.200 |
| barnaby_jump__speed_1.25 | 0 | 0.00000 | 1.0000 | — | 2.197 / 4.997 |
| barnaby_jump__speed_1.25 | 1 | 0.00045 | 0.9986 | 0.01673 | 2.197 / 4.997 |
| barnaby_jump__speed_1.25 | 2 | 0.00040 | 0.9988 | 0.01327 | 2.197 / 4.997 |
| barnaby_jump__speed_1.25 | 3 | 0.00025 | 0.9990 | 0.00950 | 2.197 / 4.394 |
| barnaby_jump__speed_1.25 | 4 | 0.00016 | 0.9995 | 0.00583 | 2.197 / 4.394 |
| barnaby_jump__speed_1.25 | 5 | 0.00029 | 0.9990 | 0.00882 | 2.197 / 4.394 |
| barnaby_jump__speed_1.25 | 6 | 0.00109 | 0.9961 | 0.02232 | 2.197 / 4.997 |
| barnaby_jump__speed_1.25 | 7 | 0.00741 | 0.9740 | 0.03669 | 2.197 / 4.997 |
| barnaby_jump__speed_1.25 | 8 | 0.00709 | 0.9749 | 0.02900 | 2.197 / 5.000 |
| barnaby_jump__speed_1.25 | 9 | 0.01243 | 0.9567 | 0.07299 | 3.000 / 4.997 |
| barnaby_jump__speed_1.25 | 10 | 0.01570 | 0.9471 | 0.06459 | 2.197 / 4.394 |
| barnaby_jump__speed_1.25 | 11 | 0.01244 | 0.9574 | 0.05485 | 2.257 / 4.394 |
| barnaby_jump__speed_1.25 | 12 | 0.02510 | 0.9159 | 0.10053 | 2.197 / 4.000 |
| barnaby_jump__speed_1.25 | 13 | 0.01737 | 0.9417 | 0.05442 | 2.197 / 4.000 |
| barnaby_jump__speed_1.25 | 14 | 0.01278 | 0.9560 | 0.06036 | 2.197 / 4.197 |
| barnaby_jump__speed_1.25 | 15 | 0.00931 | 0.9682 | 0.05788 | 2.197 / 4.394 |
| barnaby_jump__speed_1.25 | 16 | 0.00625 | 0.9785 | 0.03982 | 2.197 / 4.197 |
| barnaby_jump__speed_1.25 | 17 | 0.00881 | 0.9698 | 0.04319 | 2.197 / 4.997 |
| barnaby_jump__speed_1.25 | 18 | 0.00407 | 0.9854 | 0.02750 | 2.197 / 4.997 |
| barnaby_jump__speed_1.25 | 19 | 0.00534 | 0.9812 | 0.02901 | 2.197 / 4.197 |
| barnaby_jump__speed_1.25 | 20 | 0.00500 | 0.9828 | 0.02805 | 2.197 / 4.200 |
| barnaby_jump__speed_1.25 | 21 | 0.00501 | 0.9825 | 0.04121 | 2.197 / 5.394 |
| barnaby_jump__speed_1.25 | 22 | 0.01255 | 0.9570 | 0.04446 | 2.800 / 5.394 |
| barnaby_jump__speed_1.25 | 23 | 0.02500 | 0.9164 | 0.06353 | 2.197 / 4.197 |
| barnaby_jump__speed_1.25 | 24 | 0.01385 | 0.9528 | 0.03856 | 2.197 / 4.197 |
| barnaby_jump__speed_1.25 | 25 | 0.03159 | 0.8969 | 0.06128 | 2.197 / 4.000 |
| barnaby_jump__speed_1.25 | 26 | 0.02097 | 0.9299 | 0.04420 | 2.197 / 4.000 |
| barnaby_jump__speed_1.25 | 27 | 0.04244 | 0.8656 | 0.06194 | 3.000 / 7.797 |
| barnaby_jump__speed_1.25 | 28 | 0.05559 | 0.8305 | 0.08889 | 2.800 / 12.394 |
| barnaby_jump__speed_1.25 | 29 | 0.05869 | 0.8257 | 0.07308 | 2.197 / 4.197 |
| barnaby_jump__speed_1.25 | 30 | 0.05460 | 0.8409 | 0.07426 | 2.000 / 3.197 |
| barnaby_jump__speed_1.25 | 31 | 0.02559 | 0.9235 | 0.05144 | 2.197 / 4.197 |
| barnaby_jump__speed_1.25 | 32 | 0.04674 | 0.8653 | 0.07254 | 3.000 / 5.000 |
| barnaby_jump__speed_1.25 | 33 | 0.03366 | 0.9023 | 0.07131 | 3.000 / 6.000 |
| barnaby_jump__speed_1.25 | 34 | 0.02568 | 0.9245 | 0.09090 | 2.800 / 6.197 |
| barnaby_jump__speed_1.25 | 35 | 0.03118 | 0.9087 | 0.10433 | 2.800 / 5.794 |
| barnaby_jump__speed_1.25 | 36 | 0.01976 | 0.9413 | 0.05834 | 2.197 / 4.200 |
| barnaby_jump__speed_1.25 | 37 | 0.03152 | 0.9065 | 0.07438 | 2.800 / 4.394 |
| barnaby_jump__speed_1.25 | 38 | 0.01743 | 0.9473 | 0.08330 | 2.197 / 4.997 |
| barnaby_jump__speed_1.25 | 39 | 0.01274 | 0.9608 | 0.07086 | 2.197 / 5.794 |
| barnaby_jump__speed_1.25 | 40 | 0.01820 | 0.9449 | 0.06690 | 3.197 / 5.794 |
| barnaby_jump__speed_1.25 | 41 | 0.03690 | 0.8925 | 0.09955 | 2.800 / 6.197 |
| barnaby_jump__speed_1.25 | 42 | 0.06867 | 0.8094 | 0.09864 | 2.197 / 4.394 |
| barnaby_jump__speed_1.25 | 43 | 0.03348 | 0.9037 | 0.05218 | 2.197 / 4.197 |
| barnaby_jump__speed_1.25 | 44 | 0.04186 | 0.8807 | 0.07313 | 3.197 / 7.394 |
| barnaby_jump__speed_1.25 | 45 | 0.02951 | 0.9156 | 0.07923 | 2.800 / 6.000 |
| barnaby_jump__speed_1.25 | 46 | 0.02051 | 0.9397 | 0.05756 | 2.800 / 5.000 |
| barnaby_jump__speed_1.25 | 47 | 0.02947 | 0.9147 | 0.06041 | 2.197 / 4.000 |
| barnaby_jump__speed_1.25 | 48 | 0.07141 | 0.8019 | 0.08162 | 2.197 / 6.000 |
| barnaby_jump__speed_1.25 | 49 | 0.06131 | 0.8258 | 0.06669 | 2.800 / 7.197 |
| barnaby_jump__speed_1.25 | 50 | 0.07982 | 0.7772 | 0.11753 | 3.000 / 5.600 |
| barnaby_jump__speed_1.25 | 51 | 0.05310 | 0.8465 | 0.13979 | 2.800 / 6.197 |
| barnaby_turn__speed_1.2 | 0 | 0.00000 | 1.0000 | — | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 1 | 0.00083 | 0.9988 | 0.01521 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 2 | 0.00047 | 0.9992 | 0.00973 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 3 | 0.00034 | 0.9994 | 0.00792 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 4 | 0.00030 | 0.9993 | 0.00731 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 5 | 0.00027 | 0.9996 | 0.00700 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 6 | 0.00032 | 0.9996 | 0.00776 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 7 | 0.00017 | 0.9997 | 0.00460 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 8 | 0.00014 | 0.9996 | 0.00413 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 9 | 0.00021 | 0.9996 | 0.00554 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 10 | 0.00021 | 0.9995 | 0.00553 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 11 | 0.00090 | 0.9981 | 0.01361 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 12 | 0.00301 | 0.9944 | 0.02361 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 13 | 0.00412 | 0.9924 | 0.03313 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 14 | 0.01073 | 0.9789 | 0.04464 | 2.197 / 4.200 |
| barnaby_turn__speed_1.2 | 15 | 0.01392 | 0.9733 | 0.05636 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 16 | 0.01795 | 0.9644 | 0.06306 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 17 | 0.01316 | 0.9737 | 0.04869 | 2.197 / 4.997 |
| barnaby_turn__speed_1.2 | 18 | 0.01586 | 0.9684 | 0.06707 | 2.800 / 4.997 |
| barnaby_turn__speed_1.2 | 19 | 0.02653 | 0.9473 | 0.08413 | 3.000 / 6.000 |
| barnaby_turn__speed_1.2 | 20 | 0.02581 | 0.9479 | 0.07219 | 2.000 / 4.000 |
| barnaby_turn__speed_1.2 | 21 | 0.01307 | 0.9730 | 0.05013 | 2.197 / 4.197 |
| barnaby_turn__speed_1.2 | 22 | 0.01828 | 0.9622 | 0.08107 | 2.800 / 4.997 |
| barnaby_turn__speed_1.2 | 23 | 0.01026 | 0.9786 | 0.07481 | 2.197 / 4.000 |
| barnaby_turn__speed_1.2 | 24 | 0.01084 | 0.9776 | 0.04578 | 2.197 / 4.000 |
| barnaby_turn__speed_1.2 | 25 | 0.01598 | 0.9671 | 0.06847 | 2.197 / 4.000 |
| barnaby_turn__speed_1.2 | 26 | 0.00580 | 0.9879 | 0.05542 | 2.197 / 4.000 |
| barnaby_turn__speed_1.2 | 27 | 0.00713 | 0.9851 | 0.05629 | 2.197 / 4.000 |
| barnaby_turn__speed_1.2 | 28 | 0.00339 | 0.9929 | 0.03950 | 2.197 / 4.000 |
| barnaby_turn__speed_1.2 | 29 | 0.00378 | 0.9917 | 0.04431 | 2.197 / 3.197 |
| barnaby_turn__speed_1.2 | 30 | 0.00123 | 0.9974 | 0.01639 | 2.197 / 3.597 |
| barnaby_turn__speed_1.2 | 31 | 0.00054 | 0.9988 | 0.01154 | 2.000 / 3.197 |
| barnaby_turn__speed_1.2 | 32 | 0.00029 | 0.9994 | 0.00684 | 2.000 / 3.197 |
| barnaby_turn__speed_1.2 | 33 | 0.00021 | 0.9995 | 0.00562 | 2.000 / 3.197 |
| barnaby_turn__speed_1.2 | 34 | 0.00026 | 0.9996 | 0.00569 | 2.000 / 3.197 |
| barnaby_turn__speed_1.2 | 35 | 0.00027 | 0.9994 | 0.00559 | 2.000 / 3.197 |
| barnaby_turn__speed_1.2 | 36 | 0.00034 | 0.9993 | 0.00688 | 2.000 / 3.197 |
| barnaby_turn__speed_1.2 | 37 | 0.00017 | 0.9997 | 0.00457 | 2.197 / 3.597 |
| barnaby_turn__speed_1.2 | 38 | 0.00013 | 0.9997 | 0.00421 | 2.000 / 3.597 |
| barnaby_turn__speed_1.2 | 39 | 0.00021 | 0.9994 | 0.00483 | 2.000 / 3.597 |
| barnaby_turn__speed_1.2 | 40 | 0.00018 | 0.9998 | 0.00478 | 2.000 / 3.597 |
| barnaby_turn__speed_1.2 | 41 | 0.00024 | 0.9996 | 0.00657 | 2.158 / 3.597 |
| barnaby_turn__speed_1.2 | 42 | 0.00018 | 0.9996 | 0.00541 | 2.000 / 3.597 |
| barnaby_turn__speed_1.2 | 43 | 0.00010 | 0.9998 | 0.00383 | 2.069 / 3.597 |
| barnaby_turn__speed_1.2 | 44 | 0.00016 | 0.9997 | 0.00479 | 2.197 / 3.597 |
| barnaby_turn__speed_1.2 | 45 | 0.00023 | 0.9996 | 0.00524 | 2.000 / 3.597 |
| barnaby_turn__speed_1.2 | 46 | 0.00122 | 0.9975 | 0.01506 | 2.197 / 3.597 |
| barnaby_turn__speed_1.2 | 47 | 0.00171 | 0.9964 | 0.01689 | 2.197 / 3.597 |
| barnaby_turn__speed_1.2 | 48 | 0.00275 | 0.9943 | 0.02827 | 2.197 / 3.597 |
| barnaby_turn__speed_1.2 | 49 | 0.00629 | 0.9867 | 0.05407 | 2.197 / 3.597 |
| barnaby_turn__speed_1.2 | 50 | 0.01324 | 0.9721 | 0.09435 | 2.197 / 4.000 |
| barnaby_turn__speed_1.2 | 51 | 0.00790 | 0.9832 | 0.06881 | 2.197 / 4.000 |
| barnaby_turn__speed_1.2 | 52 | 0.01646 | 0.9663 | 0.11072 | 2.800 / 4.000 |
| barnaby_turn__speed_1.2 | 53 | 0.01680 | 0.9657 | 0.10269 | 2.800 / 4.197 |

## Appendix C — Read-only integrity and asset provenance

Before/after SHA256 verification: **5274 repo/source/candidate files checked; 0 changed**. Git status already contained the previous P0 uncommitted implementation and docs changes before this diagnostic; this diagnostic did not create or alter them. Temporary replay code did not modify the HTML or scene JSON on disk.

| File | SHA256 |
| --- | --- |
| /home/viki/.gemini/antigravity/scratch/output/motion_jitter_p0/candidate_scene.json | e32396253d09c4d51c51c64d77b3e20b0245cc10be38885be7be55d244fc1d50 |
| /home/viki/.gemini/antigravity/scratch/output/motion_jitter_p0/mg_bench_10s_jitter_candidate.mp4 | 493ec38055d743cde3d407fbd489cf8af9885451c676335c9753c84c76ac2c17 |
| /home/viki/.gemini/antigravity/scratch/output/motion_graph_benchmark/mg_bench_10s_v1.mp4 | 86ca8270a40989bc90ec458d96fbc6f0ae33a2b83232c55fb1c527e1ce5d7bb3 |

| asset | union origin / box | source path | source SHA256 |
| --- | --- | --- | --- |
| pip_offer__speed_1 | [269, 128, 580, 426] | /home/viki/.gemini/antigravity/scratch/output/reusable_motion_cache/raw_studio_clips/pip_flutter_offer.mp4 | 9f9dc50d416a6e09ff2012de368d5abfdb28c704af23bdd899b1da81cd71a709 |
| pip_hop__speed_1.1 | [267, 65, 576, 426] | /home/viki/.gemini/antigravity/scratch/output/reusable_motion_cache/raw_studio_clips/pip_joy_hop.mp4 | d3aee5a119dcfcab5e4d481fd5acb3763fa7bff7d20679f103fca03ebf92f035 |
| pip_offer__speed_1.05 | [269, 128, 576, 426] | /home/viki/.gemini/antigravity/scratch/output/reusable_motion_cache/raw_studio_clips/pip_flutter_offer.mp4 | 9f9dc50d416a6e09ff2012de368d5abfdb28c704af23bdd899b1da81cd71a709 |
| pip_hop__speed_1.05 | [262, 63, 573, 426] | /home/viki/.gemini/antigravity/scratch/output/reusable_motion_cache/raw_studio_clips/pip_joy_hop.mp4 | d3aee5a119dcfcab5e4d481fd5acb3763fa7bff7d20679f103fca03ebf92f035 |
| barnaby_walk__speed_1.25 | [116, 123, 710, 431] | /home/viki/.gemini/antigravity/scratch/output/char_anim_benchmark/walk_C_wan_direct.mp4 | fa431a7f9985661b066cead5f142e42953d33eb063be22b1227f829c71d6277d |
| barnaby_side_profile_to_front_3q__speed_1.528 | [478, 125, 832, 432] | /home/viki/.gemini/antigravity/scratch/output/motion_graph_benchmark/generated_transitions/barnaby_side_profile_to_front_3q.mp4 | 71ae394db30c72da7a98c65e707806e5beb512d04b636a1428776b3314ca6626 |
| barnaby_emotion__speed_1.15 | [275, 118, 575, 431] | /home/viki/.gemini/antigravity/scratch/output/char_anim_benchmark/05_emotion_C.mp4 | b8f547168668642cfb7f4aa4a85d2db388ad94c8b0e0f767c0dc33caa1f0c315 |
| barnaby_jump__speed_1.25 | [235, 44, 608, 431] | /home/viki/.gemini/antigravity/scratch/output/char_anim_benchmark/03_jump_C.mp4 | f9ada2fa221c6b5bb64c58003ab4c5e2ffc4f66fc1a060bf9d53e35cb1a47d44 |
| barnaby_turn__speed_1.2 | [301, 127, 556, 433] | /home/viki/.gemini/antigravity/scratch/output/char_anim_benchmark/02_turn_C.mp4 | b6be6654c018653342e8fa88357a40bb7b29b55c6316054e1391634bbd3c6051 |

**Stop state:** diagnostic complete; candidate remains human-rejected. Await further direction. No fix started.
