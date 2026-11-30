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
