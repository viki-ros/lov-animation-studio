"""LOV Studio — Performance & Acting Upgrade (Controlled Before-and-After Benchmark).

Reuses the exact validated Pip, Barnaby & Whispering Willow Grove assets from Engines 1 & 2,
and upgrades:
  1. Autonomous Semantic Character Decomposition (head, torso, arms, legs, appendages + clean mouth)
  2. Hierarchical Articulation + Local Painted Head Mesh Deformation (real jaw drop + cheek lift)
  3. Phoneme-Level Speech Alignment & Coarticulation via `faster-whisper-base.en`
  4. Expressive Gestures, Eye Contact, Weight Shifts & Active Listener Reactions
  5. Multi-Cut Cinematic Shot Selection (Medium Two-Shot, Speaker A Close-Up, Speaker B Close-Up, Finale)
  6. Separate Exported Audio Stems (`stem_dialogue.wav`, `stem_music.wav`, `stem_ambience.wav`, `stem_foley.wav`)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from lov_anim.engines.character_animation import compile_character_performance
from lov_anim.engines.facial_performance import extract_phoneme_aligned_track
from lov_anim.engines.music_engine import compose_original_score
from lov_anim.engines.semantic_rig import decompose_character_semantically
from lov_anim.engines.sound_design import mix_episode_audio
from lov_anim.vision_qa import run_temporal_qa

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "runtime"
BASE_OUT = ROOT.parent / "output" / "engines_v3"
OUT_DIR = ROOT.parent / "output" / "perf_upgrade_v4"
ART_DIR = Path("/home/viki/.gemini/antigravity/brain/0fa0e980-4e64-4fa8-81f8-42b9b003c91b")

YTA_SRC = "/home/viki/.gemini/antigravity/scratch/yt_autopilot/src"
if YTA_SRC not in sys.path:
    sys.path.append(YTA_SRC)


def _wav_duration_s(wav_p: Path) -> float:
    import wave
    with wave.open(str(wav_p), "rb") as wf:
        return round(wf.getnframes() / max(1, wf.getframerate()), 3)


def _make_side_by_side_rig_audit(rigs: list, out_jpg: Path) -> Path:
    tile, pad, hh = 640, 14, 38
    canvas = Image.new("RGB", (len(rigs) * tile + (len(rigs) + 1) * pad, tile + hh + pad * 2), (20, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for i, r in enumerate(rigs):
        x = pad + i * (tile + pad)
        draw.rectangle([x, pad, x + tile, pad + hh], fill=(32, 36, 46))
        draw.text((x + 10, pad + 10), f"AUTONOMOUS RIG: {r.name} | parts={list(r.parts.keys())}", fill=(242, 242, 242))
        im = Image.open(r.audit_card_path).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(im, (x, pad + hh))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=92)
    return out_jpg


def _make_audit_sheet(mp4_path: Path, out_jpg: Path, labels: list[tuple[float, str]]) -> Path:
    cols = 4
    rows = (len(labels) + cols - 1) // cols
    tw, th, pad, hh = 460, 259, 8, 24
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hh) + (rows + 1) * pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    tmp = mp4_path.parent / f"_grid_{mp4_path.stem}"
    tmp.mkdir(exist_ok=True)
    for i, (ts, lbl) in enumerate(labels):
        fp = tmp / f"f_{i:02d}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(mp4_path), "-frames:v", "1", "-q:v", "2", str(fp)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        r, c = divmod(i, cols)
        x, y = pad + c * (tw + pad), pad + r * (th + hh + pad)
        draw.rectangle([x, y, x + tw, y + hh], fill=(30, 34, 44))
        draw.text((x + 8, y + 5), f"t={ts:4.1f}s | {lbl}", fill=(242, 242, 242))
        canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=93)
    return out_jpg


def _camera_for_closeup(char_x: float, ground_y: float, render_h: float, zoom: float = 1.92) -> dict[str, float]:
    """Computes clean cinematic close-up camera framing centered on any character's upper body & face."""
    head_y = ground_y - render_h * 0.66
    return {
        "x": round(char_x - 960.0, 1),
        "y": round(head_y - 540.0, 1),
        "zoom": zoom,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((BASE_OUT / "visual_engines_manifest.json").read_text(encoding="utf-8"))
    chars = manifest["characters"]
    env = manifest["environment"]
    title = manifest["project_title"]
    print(f"\n=== LOV PERFORMANCE & ACTING UPGRADE BENCHMARK: '{title}' ===", flush=True)

    # 1. Autonomous Semantic Character Decomposition (Zero manual rigging!)
    rigs = []
    for c in chars:
        rig = decompose_character_semantically(
            char_id=c["char_id"],
            name=c["name"],
            rgba_path=Path(c["rgba_path"]),
            out_dir=OUT_DIR / "semantic_rigs",
            existing_landmarks=c.get("landmarks"),
        )
        rigs.append(rig)
        print(f"[SEMANTIC RIG] {rig.name}: parts={list(rig.parts.keys())}, landmarks={rig.landmarks}", flush=True)

    rig_audit_jpg = _make_side_by_side_rig_audit(rigs, ART_DIR / "perf_upgrade_semantic_rig_audit.jpg")

    # 2. Controlled Dialogue Reuse (exact same 3 Orpheus 3B lines from before-benchmark!)
    voice_dir = BASE_OUT / "engine5_voices"
    lines = [
        {"id": "l1", "speaker": chars[0]["char_id"], "emotion": "warm", "wav": voice_dir / f"l1_{chars[0]['char_id']}.wav"},
        {"id": "l2", "speaker": chars[1]["char_id"], "emotion": "surprised", "wav": voice_dir / f"l2_{chars[1]['char_id']}.wav"},
        {"id": "l3", "speaker": chars[0]["char_id"], "emotion": "delighted", "wav": voice_dir / f"l3_{chars[0]['char_id']}.wav"},
    ]
    cursor_s = 1.4
    dlg_events = []
    for ln in lines:
        dur = _wav_duration_s(ln["wav"])
        ln["start_s"] = round(cursor_s, 3)
        ln["duration_s"] = dur
        dlg_events.append({
            "wav_path": str(ln["wav"]),
            "start_s": ln["start_s"],
            "pan": -0.22 if ln["speaker"] == chars[0]["char_id"] else 0.22,
        })
        cursor_s += dur + 0.65
    total_duration_s = round(max(13.5, min(16.0, cursor_s + 1.6)), 2)

    # 3. Phoneme-Level Speech Alignment & Coarticulation via faster-whisper-base.en
    facial_tracks: dict[str, list[dict[str, Any]]] = {c["char_id"]: [] for c in chars}
    aligned_words_all: dict[str, list[dict[str, Any]]] = {}
    for ln in lines:
        frames, wmeta = extract_phoneme_aligned_track(
            ln["wav"], offset_s=ln["start_s"], fps=30, emotion=ln["emotion"]
        )
        facial_tracks[ln["speaker"]].extend(frames)
        aligned_words_all[ln["id"]] = wmeta
        print(f"[PHONEME ALIGN] {ln['id']} ({ln['speaker']}): {len(wmeta)} aligned words, {len(frames)} coarticulated frames", flush=True)

    # 4. Hierarchical Acting Performance + Active Listener Reactions
    ground_y_px = round(float(env.get("ground_y_norm", 0.85)) * 1080.0, 1)
    t_l1, d_l1 = lines[0]["start_s"], lines[0]["duration_s"]
    t_l2, d_l2 = lines[1]["start_s"], lines[1]["duration_s"]
    t_l3, d_l3 = lines[2]["start_s"], lines[2]["duration_s"]

    beats_a = [
        {"t_start": 0.0, "t_end": t_l1 + 0.15, "verb": "walk_in", "x_start": 500, "x_end": 725, "facing": 1, "emotion": "warm"},
        {"t_start": t_l1 + 0.15, "t_end": t_l2 - 0.1, "verb": "gentle_lean", "x_start": 725, "x_end": 740, "facing": 1, "emotion": "warm"},
        {"t_start": t_l2 - 0.1, "t_end": t_l3 - 0.1, "verb": "listen_react", "x_start": 740, "x_end": 740, "facing": 1, "emotion": "delighted"},
        {"t_start": t_l3 - 0.1, "t_end": total_duration_s, "verb": "celebrate", "x_start": 740, "x_end": 755, "facing": 1, "emotion": "delighted"},
    ]
    beats_b = [
        {"t_start": 0.0, "t_end": t_l1 + 0.2, "verb": "listen_react", "x_start": 1205, "x_end": 1195, "facing": -1, "emotion": "curious"},
        {"t_start": t_l1 + 0.2, "t_end": t_l2 - 0.15, "verb": "listen_react", "x_start": 1195, "x_end": 1185, "facing": -1, "emotion": "warm"},
        {"t_start": t_l2 - 0.15, "t_end": t_l3 - 0.15, "verb": "surprised_recoil", "x_start": 1185, "x_end": 1175, "facing": -1, "emotion": "surprised"},
        {"t_start": t_l3 - 0.15, "t_end": total_duration_s, "verb": "hop_joy", "x_start": 1175, "x_end": 1165, "facing": -1, "emotion": "delighted"},
    ]
    kfs_a, sfx_a = compile_character_performance(beats_a, ground_y_px)
    kfs_b, sfx_b = compile_character_performance(beats_b, ground_y_px)
    all_sfx = sfx_a + sfx_b + [
        {"t": round(t_l2 + 0.08, 3), "kind": "sparkle_chime", "pan": 0.22, "gain": 0.65},
        {"t": round(t_l3 + 0.35, 3), "kind": "sparkle_chime", "pan": 0.0, "gain": 0.72},
    ]

    # 5. Music Engine + Sound Design Engine with SEPARATE AUDIO STEMS EXPORT!
    music_res = compose_original_score(
        out_wav=OUT_DIR / "music_raw.wav",
        duration_s=total_duration_s,
        key="G",
        mode="lydian",
        tempo_bpm=92.0,
        accents=[
            {"t": round(t_l2, 2), "kind": "comedic_pop"},
            {"t": round(t_l3 + 0.3, 2), "kind": "sparkle_gliss"},
        ],
    )
    stems_dir = OUT_DIR / "audio_stems"
    mix_res = mix_episode_audio(
        out_wav=OUT_DIR / "master_mix_16lufs.wav",
        duration_s=total_duration_s,
        dialogue_events=dlg_events,
        music_wav=Path(music_res.wav_path),
        sfx_events=all_sfx,
        ambience_mood="twilight_forest",
        stems_dir=stems_dir,
    )

    # 6. Multi-Cut Cinematic Shot Selection (Medium -> Speaker A Close-Up -> Speaker B Close-Up -> Finale!)
    h_a, h_b = 470, 445
    cu_a = _camera_for_closeup(735, ground_y_px, h_a, zoom=1.92)
    cu_b = _camera_for_closeup(1180, ground_y_px, h_b, zoom=1.88)
    t_cut1 = round(t_l1 + 0.85, 2)
    t_cut2 = round(t_l2 - 0.10, 2)
    t_cut3 = round(t_l3 - 0.15, 2)

    shots = [
        {
            "shot_id": "s1_medium_establish",
            "t_start": 0.0,
            "t_end": t_cut1,
            "camera": [
                {"t": 0.0, "x": -40, "y": 14, "zoom": 1.04},
                {"t": round(t_cut1, 2), "x": -10, "y": 24, "zoom": 1.12},
            ],
        },
        {
            "shot_id": "s2_closeup_speaker_a",
            "t_start": t_cut1,
            "t_end": t_cut2,
            "camera": [
                {"t": 0.0, "x": cu_a["x"], "y": cu_a["y"], "zoom": cu_a["zoom"]},
                {"t": round(t_cut2 - t_cut1, 2), "x": cu_a["x"] + 12, "y": cu_a["y"] - 6, "zoom": cu_a["zoom"] + 0.06},
            ],
        },
        {
            "shot_id": "s3_closeup_speaker_b",
            "t_start": t_cut2,
            "t_end": t_cut3,
            "camera": [
                {"t": 0.0, "x": cu_b["x"], "y": cu_b["y"], "zoom": cu_b["zoom"]},
                {"t": round(t_cut3 - t_cut2, 2), "x": cu_b["x"] - 10, "y": cu_b["y"] - 8, "zoom": cu_b["zoom"] + 0.06},
            ],
        },
        {
            "shot_id": "s4_finale_medium",
            "t_start": t_cut3,
            "t_end": total_duration_s,
            "camera": [
                {"t": 0.0, "x": 0, "y": 26, "zoom": 1.16},
                {"t": round(total_duration_s - t_cut3, 2), "x": 0, "y": 10, "zoom": 1.04},
            ],
        },
    ]

    def _pack_parts(rig_obj) -> dict[str, Any]:
        out = {}
        for pk, pv in rig_obj.parts.items():
            entry = {"url": "file://" + pv["path"], "pivot": pv["pivot"], "box": pv["box"]}
            if pv.get("clean_mouth_path"):
                entry["clean_mouth_url"] = "file://" + pv["clean_mouth_path"]
            out[pk] = entry
        return out

    scene_spec = {
        "fps": 30,
        "duration_s": total_duration_s,
        "title": title,
        "environment": {
            "layer_far_url": "file://" + env["layer_far_path"],
            "layer_mid_url": "file://" + env["layer_mid_path"],
            "layer_fore_url": "file://" + env["layer_fore_path"],
            "lighting": env["lighting"],
        },
        "shots": shots,
        "characters": [
            {
                "char_id": chars[0]["char_id"],
                "name": chars[0]["name"],
                "render_height": h_a,
                "native_facing": rigs[0].landmarks.get("facing", "front"),
                "phase": 0.0,
                "parts": _pack_parts(rigs[0]),
                "landmarks": rigs[0].landmarks,
                "face_fill_rgb": chars[0]["face_fill_rgb"],
                "ink_outline_rgb": chars[0]["ink_outline_rgb"],
                "keyframes": kfs_a,
                "facial_track": facial_tracks[chars[0]["char_id"]],
            },
            {
                "char_id": chars[1]["char_id"],
                "name": chars[1]["name"],
                "render_height": h_b,
                "native_facing": rigs[1].landmarks.get("facing", "front"),
                "phase": 1.5,
                "parts": _pack_parts(rigs[1]),
                "landmarks": rigs[1].landmarks,
                "face_fill_rgb": chars[1]["face_fill_rgb"],
                "ink_outline_rgb": chars[1]["ink_outline_rgb"],
                "keyframes": kfs_b,
                "facial_track": facial_tracks[chars[1]["char_id"]],
            },
        ],
    }
    spec_p = OUT_DIR / "scene_perf_upgrade_v4.json"
    spec_p.write_text(json.dumps(scene_spec, indent=2), encoding="utf-8")

    # 7. Render 1920x1080 @ 30fps via Hierarchical Compositor V4 & Mux with -16 LUFS Audio
    silent_mp4 = OUT_DIR / "perf_upgrade_silent.mp4"
    proc = subprocess.run(
        ["node", str(RUNTIME_DIR / "render_compositor_v4.mjs"), str(spec_p), str(silent_mp4)],
        cwd=str(RUNTIME_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    render_metrics = json.loads(proc.stdout.strip().splitlines()[-1])
    print("[COMPOSITOR V4 RENDER]", json.dumps(render_metrics), flush=True)

    final_mp4 = OUT_DIR / "LOV_PERF_UPGRADE_BENCHMARK.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(silent_mp4),
            "-i", str(mix_res.master_wav),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(final_mp4),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )

    # 8. Build 8-Frame Close-Up & Medium Audit Sheet + Temporal QA
    audit_labels = [
        (0.8, "S1 Medium Walk-In"),
        (1.8, "S1 Medium Speak+Listen"),
        (round(t_cut1 + 0.55, 1), "S2 Pip Close-Up Viseme"),
        (round(t_cut1 + 1.55, 1), "S2 Pip Close-Up Jaw/Wing"),
        (round(t_cut2 + 0.45, 1), "S3 Barnaby Close-Up Gasp"),
        (round(t_cut2 + 2.10, 1), "S3 Barnaby Close-Up Talk"),
        (round(t_cut3 + 1.20, 1), "S4 Finale Laugh+Hop"),
        (round(total_duration_s - 0.8, 1), "S4 Finale Warm Ending"),
    ]
    audit_jpg = _make_audit_sheet(final_mp4, ART_DIR / "perf_upgrade_benchmark_audit.jpg", audit_labels)
    tqa = run_temporal_qa(final_mp4, expect_audio=True)

    # 9. Write Engineering Report & Upload MP4 + ALL 4 SEPARATE AUDIO STEMS + Report to Google Drive
    report_md_path = OUT_DIR / "LOV_PERF_UPGRADE_REPORT.md"
    word_rows = "\n".join(
        f"- **`{lid}`:** " + ", ".join(f"`{w['word']}` ({w['start_s']:.2f}s→{w['end_s']:.2f}s: `{'-'.join(w['visemes'])}`)" for w in wlist[:10])
        for lid, wlist in aligned_words_all.items()
    )
    report_md = f"""# LOV Studio — Performance & Acting Upgrade (Controlled Before-and-After Report)

**Title:** *{title}* (Reusing Pip, Barnaby & Whispering Willow Grove)
**Duration:** `{total_duration_s}s` (`{render_metrics['frames']} frames @ 1920×1080 30fps`)
**Zero Manual Rigging · Zero Story-Specific Hardcoding**

## 1. Upgrades Implemented
1. **Autonomous Semantic Decomposition (`semantic_rig.py`):** Gemma 4 Vision decomposed both painted characters into independently articulated `head`, `torso`, `left_arm`, `right_arm`, `left_leg`, `right_leg`, plus character-specific appendages (`left_appendage`/`right_appendage` wings on Pip) and Telea-inpainted neutral-mouth head bases (`head_clean_mouth.png`).
2. **Hierarchical Articulation + Local Head Mesh Deformation (`cinematic_compositor_v4.html`):** Replaced global mesh-only warp with hierarchical hip/shoulder/neck/wing pivots + local `6×8` head mesh deformation driving real jaw-drop and cheek-lift during speech.
3. **Phoneme-Level Speech Alignment & Coarticulation (`faster-whisper-base.en`):** Aligned spoken words to Preston Blair visemes (`B/F/G/E/D/C/X`) with `66ms` anticipatory lip rounding and RMS vocal energy modulation.
4. **Cinematic Multi-Cut Shot Selection:** Medium Establishing Two-Shot → `1.92×` Close-Up on Pip → `1.88×` Close-Up/Reaction on Barnaby → Medium Finale.
5. **Independent Audio Stems Exported:** `stem_dialogue.wav`, `stem_music.wav`, `stem_ambience.wav`, `stem_foley.wav` + `-16 LUFS` stereo master (`rms={mix_res.rms_db}dB`, `peak={mix_res.peak_db}dB`).

## 2. Phoneme-Level Word Alignment Evidence (`faster-whisper-base.en`)
{word_rows}

## 3. Technical Metrics
- **Compositor V4 Render:** `{render_metrics['wall_s']}s` (`{render_metrics['render_fps']} FPS`)
- **Temporal QA:** `passed={tqa.get('passed')}`, `duration={tqa.get('duration_s')}s`, `has_audio={tqa.get('has_audio')}`, `mean_motion_delta={tqa.get('mean_motion_delta')}`
"""
    report_md_path.write_text(report_md, encoding="utf-8")

    from yt_autopilot.clients.gdrive import upload_to_drive
    from yt_autopilot.config import GDRIVE_FOLDERS

    uploads: dict[str, str] = {}
    for label, fpath in [
        ("mp4", final_mp4),
        ("stem_dialogue", stems_dir / "stem_dialogue.wav"),
        ("stem_music", stems_dir / "stem_music.wav"),
        ("stem_ambience", stems_dir / "stem_ambience.wav"),
        ("stem_foley", stems_dir / "stem_foley.wav"),
        ("report", report_md_path),
    ]:
        did = upload_to_drive(fpath, GDRIVE_FOLDERS["queue"])
        uploads[label] = f"https://drive.google.com/file/d/{did}/view"
        time.sleep(0.8)  # gentle pacing to avoid Drive burst rate limit

    summary = {
        "title": title,
        "duration_s": total_duration_s,
        "total_wall_s": round(time.time() - t0, 2),
        "render_metrics": render_metrics,
        "temporal_qa": tqa,
        "rig_audit_sheet": str(rig_audit_jpg),
        "benchmark_audit_sheet": str(audit_jpg),
        "drive_links": uploads,
    }
    (OUT_DIR / "perf_upgrade_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PERFORMANCE & ACTING UPGRADE COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
