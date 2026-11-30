"""Autonomous Gemma 4 Vision QA Critic — evaluates rendered shots against professional 2D film standards."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
VISION_MODEL = os.environ.get("LOV_ANIM_VISION_MODEL", "gemma4:26b")


def run_temporal_qa(mp4_path: Path, expect_audio: bool = False) -> dict[str, Any]:
    """Deterministic temporal QA: verifies duration, audio stream, non-blank frames, and real motion energy."""
    mp4_path = Path(mp4_path)
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(mp4_path)]
        ).decode("utf-8")
    )
    dur = float(probe.get("format", {}).get("duration", 0.0))
    streams = probe.get("streams", [])
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    tmp = mp4_path.parent / f"_tqa_{mp4_path.stem}"
    tmp.mkdir(exist_ok=True)
    imgs = []
    for idx, frac in enumerate([0.15, 0.50, 0.85]):
        fp = tmp / f"f{idx}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{dur * frac:.2f}", "-i", str(mp4_path), "-frames:v", "1", "-q:v", "4", str(fp)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        imgs.append(np.array(Image.open(fp).convert("RGB"), dtype=np.float32))
    diffs = [float(np.mean(np.abs(imgs[i + 1] - imgs[i]))) for i in range(len(imgs) - 1)]
    mean_motion = round(sum(diffs) / max(1, len(diffs)), 2)
    passed = has_video and dur >= 1.0 and mean_motion >= 1.2 and (not expect_audio or has_audio)
    return {
        "passed": passed,
        "duration_s": round(dur, 2),
        "has_video": has_video,
        "has_audio": has_audio,
        "mean_motion_delta": mean_motion,
    }


def build_continuity_seam_sheet(shot_mp4s: list[Path], out_jpg: Path) -> Path:
    """Extracts last frame of Shot N and first frame of Shot N+1 side-by-side to audit cross-backend continuity."""
    pairs = max(1, len(shot_mp4s) - 1)
    tw, th, pad, hh = 560, 315, 8, 24
    canvas = Image.new("RGB", (2 * tw + 3 * pad, pairs * (th + hh) + (pairs + 1) * pad), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    tmp = out_jpg.parent / f"_seams_{out_jpg.stem}"
    tmp.mkdir(parents=True, exist_ok=True)
    for r in range(len(shot_mp4s) - 1):
        a_mp4, b_mp4 = shot_mp4s[r], shot_mp4s[r + 1]
        fa, fb = tmp / f"s{r}_end.jpg", tmp / f"s{r+1}_start.jpg"
        subprocess.run(["ffmpeg", "-y", "-sseof", "-0.12", "-i", str(a_mp4), "-frames:v", "1", "-q:v", "3", str(fa)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        subprocess.run(["ffmpeg", "-y", "-ss", "0.08", "-i", str(b_mp4), "-frames:v", "1", "-q:v", "3", str(fb)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        y = pad + r * (th + hh + pad)
        for c, (fp, lbl) in enumerate([(fa, f"CUT {r+1} OUT: {a_mp4.stem} (end)"), (fb, f"CUT {r+1} IN: {b_mp4.stem} (start)")]):
            x = pad + c * (tw + pad)
            draw.rectangle([x, y, x + tw, y + hh], fill=(32, 36, 44))
            draw.text((x + 8, y + 5), lbl, fill=(240, 240, 240))
            canvas.paste(Image.open(fp).resize((tw, th), Image.Resampling.LANCZOS), (x, y + hh))
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_jpg, quality=88)
    return out_jpg


def review_contact_sheet_with_gemma_vision(contact_sheet_jpg: Path) -> dict[str, Any]:
    """Sends a rendered contact sheet to Gemma 4 Vision for ruthless professional 2D animation critique."""
    img_b64 = base64.b64encode(Path(contact_sheet_jpg).read_bytes()).decode("ascii")
    prompt = (
        "You are a Supervising Animation Director reviewing a contact sheet from an animated film. "
        "Judge strictly against professional 2D animated feature standards (NOT prototypes or placeholders). "
        "Rate 1-10 on: character_design, joint_continuity, environment_depth, lighting_shadows, composition_framing. "
        "List concrete visual defects and specific actionable fixes. Return ONLY JSON:\n"
        '{"scores": {"character_design": 0, "joint_continuity": 0, "environment_depth": 0, '
        '"lighting_shadows": 0, "composition_framing": 0}, "overall": 0, '
        '"verdict": "PASS|NEEDS_POLISH|FAIL", "defects": ["..."], "fixes": ["..."]}'
    )
    payload = {
        "model": VISION_MODEL,
        "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
        "format": "json",
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2, "num_predict": 1200},
    }
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str((data.get("message") or {}).get("content") or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S).strip()
    s, e = raw.find("{"), raw.rfind("}")
    if s != -1 and e > s:
        raw = raw[s : e + 1]
    return json.loads(raw)
