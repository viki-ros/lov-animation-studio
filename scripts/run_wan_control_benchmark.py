"""LOV Studio — Wan 2.2 Character Animation Control Benchmark (4 Independent Capability Tests).

Freezes the existing mesh-based engine untouched as a fallback. Validates Wan 2.2 Direct I2V
independently across four production-critical control capabilities using existing Barnaby, Pip,
and Whispering Willow Grove assets:
  - Test 1: Background preservation (Barnaby walking in Whispering Willow Grove)
  - Test 2: Two-character interaction (Pip hands Barnaby a small glowing lantern)
  - Test 3: Facial performance & lip-sync (4s close-up of Barnaby speaking 1 Orpheus sentence,
            native painted facial acting with zero generic mouth overlays + AV sync measurement)
  - Test 4: Cross-shot continuity (3 consecutive chained shots of Barnaby with lantern prop)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from lov_anim.engines.voice_engine import synthesize_voice_line
from lov_anim.wan22_backend import extract_last_frame

# Reuse our clean single-session ComfyUI Wan helper from the isolated benchmark
from scripts.run_char_anim_benchmark import (
    _concat_mp4s,
    _make_comparison_sheet,
    _run_wan_job,
    _start_comfy,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT.parent / "output" / "wan_control_benchmark"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

PIP_RGBA = Path("/home/viki/.gemini/antigravity/scratch/output/engines_v3/engine1_characters/char_a_canonical.png")
BARNABY_RGBA = Path("/home/viki/.gemini/antigravity/scratch/output/engines_v3/engine1_characters/char_b_canonical.png")
GROVE_1080P = Path("/home/viki/.gemini/antigravity/scratch/output/engines_v3/engine2_environment/env_main_1080p.png")

YTA_SRC = "/home/viki/.gemini/antigravity/scratch/yt_autopilot/src"
if YTA_SRC not in sys.path:
    sys.path.append(YTA_SRC)

BARNABY_DESC = (
    "the 2D hand-painted gouache cartoon badger Barnaby wearing a worn brown leather gardener apron "
    "over mossy green-brown fur with black and white badger face stripes and warm ink outlines"
)
PIP_DESC = (
    "the tiny 2D hand-painted gouache fairy sprite Pip wearing a chunky knit teal turtleneck sweater "
    "with large translucent glowing golden moth wings and warm rosy cheeks"
)
GROVE_DESC = (
    "inside the exact hand-painted indigo and violet twilight Whispering Willow Grove with glowing golden "
    "pebbles on the forest path, soft-edged ferns, and hanging bioluminescent willow blossoms"
)


def _draw_glowing_lantern(canvas_rgba: Image.Image, cx: int, cy: int, scale: float = 1.0) -> None:
    """Paints a warm storybook golden brass lantern with soft glow onto an RGBA plate."""
    overlay = Image.new("RGBA", canvas_rgba.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    r_glow = int(38 * scale)
    od.ellipse([cx - r_glow, cy - r_glow, cx + r_glow, cy + r_glow], fill=(255, 224, 120, 125))
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=int(14 * scale)))
    canvas_rgba.alpha_composite(overlay)

    d = ImageDraw.Draw(canvas_rgba)
    rw, rh = int(11 * scale), int(15 * scale)
    # Brass handle arc
    d.arc([cx - rw, cy - rh - int(10 * scale), cx + rw, cy - rh + int(6 * scale)], 180, 360, fill=(92, 62, 34, 255), width=max(2, int(2.5 * scale)))
    # Glowing lantern body
    d.rounded_rectangle([cx - rw, cy - rh, cx + rw, cy + rh], radius=int(5 * scale), fill=(255, 232, 130, 255), outline=(82, 54, 30, 255), width=max(2, int(2.5 * scale)))
    # Top cap & base
    d.rectangle([cx - rw - 2, cy - rh - 3, cx + rw + 2, cy - rh + 3], fill=(108, 72, 38, 255), outline=(62, 40, 24, 255))
    d.rectangle([cx - rw - 2, cy + rh - 3, cx + rw + 2, cy + rh + 3], fill=(108, 72, 38, 255), outline=(62, 40, 24, 255))


def _place_char_in_grove(
    bg_rgba: Image.Image,
    char_rgba_path: Path,
    x_norm: float,
    feet_y_norm: float,
    height_norm: float,
    flip_h: bool = False,
) -> tuple[int, int, int]:
    """Composites a character into the twilight grove with grounded soft shadow & warm rim tint."""
    w, h = bg_rgba.size
    ch = Image.open(char_rgba_path).convert("RGBA")
    if flip_h:
        ch = ch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    ch_h = int(h * height_norm)
    ch = ch.resize((ch_h, ch_h), Image.Resampling.LANCZOS)

    cx = int(w * x_norm)
    fy = int(h * feet_y_norm)

    # Soft grounded twilight contact shadow
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    rx, ry = int(ch_h * 0.25), int(ch_h * 0.048)
    sd.ellipse([cx - rx, fy - ry, cx + rx, fy + ry], fill=(18, 20, 32, 165))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=6))
    bg_rgba.alpha_composite(sh)

    px = cx - ch_h // 2
    py = fy - int(ch_h * 0.94)
    bg_rgba.alpha_composite(ch, (px, py))
    return cx, fy, ch_h


def _make_plate_test1(out_png: Path, w: int = 832, h: int = 480) -> Path:
    bg = Image.open(GROVE_1080P).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
    _place_char_in_grove(bg, BARNABY_RGBA, x_norm=0.28, feet_y_norm=0.87, height_norm=0.52)
    bg.convert("RGB").save(out_png)
    return out_png


def _make_plate_test2(out_png: Path, w: int = 832, h: int = 480) -> Path:
    bg = Image.open(GROVE_1080P).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
    cx_p, fy_p, h_p = _place_char_in_grove(bg, PIP_RGBA, x_norm=0.38, feet_y_norm=0.86, height_norm=0.45)
    _place_char_in_grove(bg, BARNABY_RGBA, x_norm=0.63, feet_y_norm=0.87, height_norm=0.54, flip_h=True)
    # Place small glowing lantern right at Pip's leading hand!
    _draw_glowing_lantern(bg, cx_p + int(h_p * 0.22), fy_p - int(h_p * 0.34), scale=0.88)
    bg.convert("RGB").save(out_png)
    return out_png


def _make_plate_test3_closeup(out_png: Path, w: int = 832, h: int = 480) -> Path:
    """Creates a lush shallow-DOF close-up plate of Barnaby in Whispering Willow Grove."""
    bg = Image.open(GROVE_1080P).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
    # Gentle bokeh blur on distant background for authentic close-up depth of field
    bg = bg.filter(ImageFilter.GaussianBlur(radius=3.5))
    # Place Barnaby large (head & shoulders filling center-frame!)
    ch = Image.open(BARNABY_RGBA).convert("RGBA")
    ch_h = int(h * 1.48)
    ch = ch.resize((ch_h, ch_h), Image.Resampling.LANCZOS)
    px = int(w * 0.50) - ch_h // 2
    py = int(h * 0.04)
    bg.alpha_composite(ch, (px, py))
    bg.convert("RGB").save(out_png)
    return out_png


def _make_plate_test4_shot1(out_png: Path, w: int = 832, h: int = 480) -> Path:
    bg = Image.open(GROVE_1080P).convert("RGBA").resize((w, h), Image.Resampling.LANCZOS)
    cx, fy, ch_h = _place_char_in_grove(bg, BARNABY_RGBA, x_norm=0.35, feet_y_norm=0.87, height_norm=0.52)
    _draw_glowing_lantern(bg, cx + int(ch_h * 0.28), fy - int(ch_h * 0.38), scale=0.92)
    bg.convert("RGB").save(out_png)
    return out_png


def _crop_closeup_from_frame(frame_png: Path, out_png: Path, w: int = 832, h: int = 480) -> Path:
    """Crops a tight 1.55x medium-close-up centered on Barnaby's upper body & lantern for Shot 3 cut."""
    im = Image.open(frame_png).convert("RGB")
    iw, ih = im.size
    cw, ch = int(iw / 1.55), int(ih / 1.55)
    cx = int(iw * 0.52)
    cy = int(ih * 0.54)
    x0 = max(0, min(iw - cw, cx - cw // 2))
    y0 = max(0, min(ih - ch, cy - ch // 2))
    im.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.LANCZOS).save(out_png)
    return out_png


def _measure_bg_preservation(start_png: Path, mp4_path: Path) -> dict[str, float]:
    """Measures background stability (mean abs diff & correlation) on upper/side border regions."""
    ref = cv2.imread(str(start_png)).astype(np.float32)
    cap = cv2.VideoCapture(str(mp4_path))
    h, w = ref.shape[:2]
    # Border mask: top 25% + far left 15% + far right 15% (pure background outside Barnaby's walk band)
    mask = np.zeros((h, w), dtype=bool)
    mask[: int(h * 0.25), :] = True
    mask[:, : int(w * 0.14)] = True
    mask[:, int(w * 0.86) :] = True

    diffs = []
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % 4 == 0:
            if fr.shape[:2] != (h, w):
                fr = cv2.resize(fr, (w, h))
            d = float(np.mean(np.abs(fr.astype(np.float32)[mask] - ref[mask])))
            diffs.append(d)
        idx += 1
    cap.release()
    mean_mad = float(np.mean(diffs)) if diffs else 0.0
    max_mad = float(np.max(diffs)) if diffs else 0.0
    return {"border_mean_abs_diff": round(mean_mad, 2), "border_max_abs_diff": round(max_mad, 2)}


def _measure_lipsync_correlation(mp4_path: Path, wav_path: Path) -> dict[str, float]:
    """Measures real correlation between painted mouth-ROI motion energy and Orpheus audio RMS."""
    cap = cv2.VideoCapture(str(mp4_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    prev = None
    mot = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        # Barnaby's mouth/jaw ROI in close-up center-upper frame
        roi = cv2.cvtColor(fr[int(h * 0.25) : int(h * 0.52), int(w * 0.36) : int(w * 0.66)], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            mot.append(float(np.mean(np.abs(roi - prev))))
        prev = roi
    cap.release()

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if not mot or len(raw) < sr * 0.2:
        return {"pearson_r": 0.0, "mean_mouth_motion": 0.0}

    hop = max(1, int(round(sr / fps)))
    aud = []
    for i in range(len(mot)):
        seg = raw[i * hop : min(len(raw), (i + 1) * hop)]
        aud.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
    m_arr = np.array(mot, dtype=np.float32)
    a_arr = np.array(aud, dtype=np.float32)
    r = float(np.corrcoef(m_arr, a_arr)[0, 1]) if (np.std(m_arr) > 1e-5 and np.std(a_arr) > 1e-5) else 0.0
    return {"pearson_r": round(r, 3), "mean_mouth_motion": round(float(np.mean(m_arr)), 2)}


def main() -> None:
    t0_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("\n=== LOV STUDIO: WAN 2.2 CHARACTER ANIMATION CONTROL BENCHMARK (4 TESTS) ===", flush=True)

    # 1. Prepare all start plates & Orpheus 3B voice line for Test 3 BEFORE starting ComfyUI (clean VRAM!)
    p_t1 = _make_plate_test1(OUT_DIR / "plate_test1_bg_walk.png")
    p_t2 = _make_plate_test2(OUT_DIR / "plate_test2_handoff.png")
    p_t3 = _make_plate_test3_closeup(OUT_DIR / "plate_test3_closeup.png")
    p_t4_s1 = _make_plate_test4_shot1(OUT_DIR / "plate_test4_shot1.png")

    print("[TEST 3 VOICE] Synthesizing Barnaby's 1-sentence Orpheus 3B line...", flush=True)
    vr = synthesize_voice_line(
        line_id="t3_barnaby",
        speaker="barnaby",
        voice="orpheus:dan",
        text="Goodness, Pip! Look how the whole grove glows tonight!",
        out_wav=OUT_DIR / "test3_barnaby_voice.wav",
        emotion="warm",
        nonverbal="chuckle",
        start_s=0.15,
    )
    print(f"[TEST 3 VOICE] Synthesized ({vr.duration_s:.2f}s, rms={vr.rms_db}dB): {vr.delivered_text}", flush=True)

    # 2. Launch single warm ComfyUI Wan 2.2 session for all 4 control tests!
    comfy_proc = _start_comfy(port=8192)
    metrics: dict[str, Any] = {}
    try:
        # TEST 1: Background Preservation
        print("\n[TEST 1] Background preservation — Barnaby walking through Whispering Willow Grove...", flush=True)
        m1 = _run_wan_job(
            8192, p_t1, OUT_DIR / "test1_bg_preservation.mp4",
            f"2D hand-painted cartoon animation, {BARNABY_DESC} turns toward the right and walks naturally "
            f"from left to right along the glowing golden pebble path {GROVE_DESC}, feet stepping firmly on the pebbles "
            "with bouncy weight transfer and arm swing, background trees ferns and hanging willow blossoms remain completely "
            "unchanged and stationary, locked-off fixed static camera, zero camera movement",
            length=57, seed=1101,
        )
        m1["bg_stability"] = _measure_bg_preservation(p_t1, Path(m1["out_mp4"]))
        metrics["test1_bg_preservation"] = m1
        print("[TEST 1] Done:", m1, flush=True)

        # TEST 2: Two-Character Interaction
        print("\n[TEST 2] Two-character interaction — Pip hands Barnaby the glowing lantern...", flush=True)
        m2 = _run_wan_job(
            8192, p_t2, OUT_DIR / "test2_two_char_handoff.mp4",
            f"2D hand-painted cartoon animation {GROVE_DESC}, {PIP_DESC} on the left gently flutters her golden wings "
            f"and extends both hands forward to hand the small glowing golden lantern to {BARNABY_DESC} on the right; "
            "Barnaby reaches both paws forward, carefully receives the glowing lantern, holds it warmly against his chest, "
            "and beams with a joyful smile while Pip nods happily; both characters strictly keep their exact original faces, "
            "outfits, proportions, and painted gouache style, locked-off fixed static camera",
            length=65, seed=1202,
        )
        metrics["test2_two_char_handoff"] = m2
        print("[TEST 2] Done:", m2, flush=True)

        # TEST 3: Facial Performance & Lip-Sync (Native Painted Acting, Zero Generic Mouth Overlays!)
        print("\n[TEST 3] Facial performance & lip-sync — 4s expressive close-up of Barnaby speaking...", flush=True)
        t3_silent = OUT_DIR / "test3_facial_silent.mp4"
        m3 = _run_wan_job(
            8192, p_t3, t3_silent,
            f"2D hand-painted cartoon animation close-up portrait of {BARNABY_DESC} {GROVE_DESC}, "
            "Barnaby speaks warmly and expressively directly toward his friend off-screen, opening and closing his painted mouth "
            "in clear natural speaking rhythm with expressive jaw movement, animated eyebrows lifting on emphasis, natural eye blinks, "
            "subtle warm head nods, and ending with a heartwarming chuckling smile, zero text, locked-off fixed static camera",
            length=65, seed=1303,
        )
        # Mux Barnaby's Orpheus 3B voice line cleanly onto Test 3!
        t3_final = OUT_DIR / "test3_facial_lipsync.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(t3_silent), "-i", str(vr.wav_path),
                "-filter_complex", "[1:a]adelay=150|150,apad[aout]",
                "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(t3_final),
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        m3["out_mp4"] = str(t3_final)
        m3["voice_line"] = vr.delivered_text
        m3["voice_duration_s"] = vr.duration_s
        m3["lipsync_telemetry"] = _measure_lipsync_correlation(t3_final, Path(vr.wav_path))
        metrics["test3_facial_lipsync"] = m3
        print("[TEST 3] Done:", m3, flush=True)

        # TEST 4: Cross-Shot Continuity (3 Consecutive Chained Shots!)
        print("\n[TEST 4] Cross-shot continuity — 3 consecutive chained shots of Barnaby with lantern...", flush=True)
        t4_s1 = OUT_DIR / "test4_shot1.mp4"
        m4_1 = _run_wan_job(
            8192, p_t4_s1, t4_s1,
            f"2D hand-painted cartoon animation, {BARNABY_DESC} holding the small glowing golden lantern in his right paw "
            f"{GROVE_DESC} looks ahead with warm curiosity and walks steadily to the center of the glowing pebble clearing, "
            "locked-off fixed static camera",
            length=49, seed=1401,
        )
        # Extract exact final frame of Shot 1 -> feeds Shot 2!
        s1_end_png = extract_last_frame(t4_s1, OUT_DIR / "test4_shot1_end.png")
        t4_s2 = OUT_DIR / "test4_shot2.mp4"
        m4_2 = _run_wan_job(
            8192, s1_end_png, t4_s2,
            f"2D hand-painted cartoon animation continuing seamlessly, {BARNABY_DESC} pauses in the center of the glowing clearing "
            f"{GROVE_DESC}, gently lifts the small glowing golden lantern higher with both paws to illuminate the weeping willow blossoms "
            "above him, gazing upward in quiet wonder, locked-off fixed static camera",
            length=49, seed=1402,
        )
        # Extract exact final frame of Shot 2 -> crop cleanly to medium close-up cut -> feeds Shot 3!
        s2_end_png = extract_last_frame(t4_s2, OUT_DIR / "test4_shot2_end.png")
        s3_start_cu = _crop_closeup_from_frame(s2_end_png, OUT_DIR / "test4_shot3_start_cu.png")
        t4_s3 = OUT_DIR / "test4_shot3.mp4"
        m4_3 = _run_wan_job(
            8192, s3_start_cu, t4_s3,
            f"2D hand-painted cartoon animation close-up continuing seamlessly, {BARNABY_DESC} lowers the glowing golden lantern "
            f"gently toward his chest {GROVE_DESC}, chuckles warmly with crinkled happy eyes and a gentle contented nod as soft golden "
            "fireflies drift past, locked-off fixed static camera",
            length=49, seed=1403,
        )
        t4_concat = _concat_mp4s([t4_s1, t4_s2, t4_s3], OUT_DIR / "test4_cross_shot_3cuts.mp4")
        metrics["test4_cross_shot"] = {
            "shot1": m4_1, "shot2": m4_2, "shot3": m4_3,
            "concat_mp4": str(t4_concat),
            "total_wall_s": round(m4_1["wall_s"] + m4_2["wall_s"] + m4_3["wall_s"], 2),
            "peak_vram_mb": max(m4_1["peak_vram_mb"], m4_2["peak_vram_mb"], m4_3["peak_vram_mb"]),
        }
        print("[TEST 4] Done:", metrics["test4_cross_shot"]["total_wall_s"], "s", flush=True)
    finally:
        comfy_proc.terminate()
        try:
            comfy_proc.wait(timeout=10)
        except Exception:
            comfy_proc.kill()

    # 3. Build crisp visual audit sheets for human review!
    sheet_t123 = _make_comparison_sheet(
        [
            ("Test 1: BG Preservation", Path(metrics["test1_bg_preservation"]["out_mp4"])),
            ("Test 2: 2-Char Handoff", Path(metrics["test2_two_char_handoff"]["out_mp4"])),
            ("Test 3: Facial Close-Up", Path(metrics["test3_facial_lipsync"]["out_mp4"])),
        ],
        ART_DIR / "wan_control_tests_1_2_3_audit.jpg",
        n_cols=5,
    )
    sheet_t4 = _make_comparison_sheet(
        [
            ("Test 4 Shot 1 (Walk)", Path(metrics["test4_cross_shot"]["shot1"]["out_mp4"])),
            ("Test 4 Shot 2 (Raise Lantern)", Path(metrics["test4_cross_shot"]["shot2"]["out_mp4"])),
            ("Test 4 Shot 3 (CU Reaction)", Path(metrics["test4_cross_shot"]["shot3"]["out_mp4"])),
        ],
        ART_DIR / "wan_control_test4_continuity_audit.jpg",
        n_cols=5,
    )

    # 4. Upload all individual MP4s & visual audits to Google Drive
    from yt_autopilot.clients.gdrive import upload_to_drive
    from yt_autopilot.config import GDRIVE_FOLDERS

    uploads: dict[str, str] = {}
    for key, fpath in [
        ("test1_bg_preservation", Path(metrics["test1_bg_preservation"]["out_mp4"])),
        ("test2_two_char_handoff", Path(metrics["test2_two_char_handoff"]["out_mp4"])),
        ("test3_facial_lipsync", Path(metrics["test3_facial_lipsync"]["out_mp4"])),
        ("test4_cross_shot_3cuts", Path(metrics["test4_cross_shot"]["concat_mp4"])),
        ("test4_shot1", Path(metrics["test4_cross_shot"]["shot1"]["out_mp4"])),
        ("test4_shot2", Path(metrics["test4_cross_shot"]["shot2"]["out_mp4"])),
        ("test4_shot3", Path(metrics["test4_cross_shot"]["shot3"]["out_mp4"])),
        ("audit_tests_1_2_3", sheet_t123),
        ("audit_test4_continuity", sheet_t4),
    ]:
        did = upload_to_drive(fpath, GDRIVE_FOLDERS["queue"])
        uploads[key] = f"https://drive.google.com/file/d/{did}/view"
        time.sleep(0.8)

    summary = {
        "total_wall_s": round(time.time() - t0_all, 2),
        "metrics": metrics,
        "audit_sheets": {"tests_1_2_3": str(sheet_t123), "test4_continuity": str(sheet_t4)},
        "drive_links": uploads,
    }
    (OUT_DIR / "wan_control_benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== WAN CONTROL BENCHMARK (ALL 4 TESTS) COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
