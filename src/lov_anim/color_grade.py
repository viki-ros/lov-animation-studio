"""Shared Scene Lighting & Colour Management across all rendering backends.

Computes a canonical CIE-Lab colour profile from an anchor establishing frame and generates
a deterministic per-shot 3D `.cube` LUT (Reinhard Lab transfer blended at configurable strength)
applied via FFmpeg `lut3d` so PixiJS and Wan 2.2 shots share one unified colour space.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def rgb01_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Converts sRGB [0..1] array (..., 3) to CIE-Lab (D65)."""
    lin = _srgb_to_linear(np.clip(rgb, 0.0, 1.0))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = np.where(x > eps, np.cbrt(x), (kappa * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(y), (kappa * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(z), (kappa * z + 16.0) / 116.0)

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1)


def lab_to_rgb01(lab: np.ndarray) -> np.ndarray:
    """Converts CIE-Lab (D65) array (..., 3) back to sRGB [0..1]."""
    L, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + (a / 500.0)
    fz = fy - (b_ch / 200.0)

    eps = 0.008856
    kappa = 903.3
    x = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kappa) * 0.95047
    y = np.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa) * 1.00000
    z = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kappa) * 1.08883

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return _linear_to_srgb(np.stack([r, g, b], axis=-1))


def extract_lab_profile(image_path: Path) -> dict[str, Any]:
    """Extracts canonical scene lighting & colour profile (Lab mean & std) from an anchor frame."""
    im = Image.open(image_path).convert("RGB").resize((320, 180), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    lab = rgb01_to_lab(arr).reshape(-1, 3)
    mean = lab.mean(axis=0)
    std = np.maximum(lab.std(axis=0), 1e-3)
    return {
        "anchor_image": str(image_path),
        "lab_mean": [round(float(v), 3) for v in mean],
        "lab_std": [round(float(v), 3) for v in std],
    }


def extract_video_midframe(mp4_path: Path, out_jpg: Path) -> Path:
    """Extracts a representative frame (t=1.2s) from a rendered shot clip."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-ss", "1.2", "-i", str(mp4_path), "-frames:v", "1", "-q:v", "3", str(out_jpg)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return out_jpg


def build_reinhard_cube_lut(
    src_profile: dict[str, Any],
    anchor_profile: dict[str, Any],
    out_cube: Path,
    strength: float = 0.58,
    size: int = 17,
) -> Path:
    """Builds a 17x17x17 `.cube` 3D LUT harmonizing `src_profile` toward `anchor_profile` in CIE-Lab."""
    s_mean = np.array(src_profile["lab_mean"], dtype=np.float32)
    s_std = np.array(src_profile["lab_std"], dtype=np.float32)
    t_mean = np.array(anchor_profile["lab_mean"], dtype=np.float32)
    t_std = np.array(anchor_profile["lab_std"], dtype=np.float32)

    # Clamp scale ratio to prevent over-stretching low-contrast shots
    scale = np.clip(t_std / s_std, 0.72, 1.35)
    # Keep luminance gentle (L at 60% of chroma transfer) so bright magical highlights stay vivid
    blend = np.array([strength * 0.55, strength, strength], dtype=np.float32)

    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    # Standard .cube order: R fastest, then G, then B
    b_g, g_g, r_g = np.meshgrid(grid, grid, grid, indexing="ij")
    rgb_in = np.stack([r_g, g_g, b_g], axis=-1).reshape(-1, 3)

    lab_in = rgb01_to_lab(rgb_in)
    lab_matched = (lab_in - s_mean) * scale + t_mean
    lab_out = lab_in * (1.0 - blend) + lab_matched * blend
    lab_out[:, 0] = np.clip(lab_out[:, 0], 0.0, 100.0)
    rgb_out = np.clip(lab_to_rgb01(lab_out), 0.0, 1.0)

    lines = [
        'TITLE "LOV Shared Scene Lighting LUT"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    for r, g, b in rgb_out:
        lines.append(f"{r:.6f} {g:.6f} {b:.6f}")

    out_cube.parent.mkdir(parents=True, exist_ok=True)
    out_cube.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_cube


def harmonize_shot_color(
    in_mp4: Path,
    anchor_profile: dict[str, Any],
    out_mp4: Path,
    strength: float = 0.58,
) -> dict[str, Any]:
    """Applies shared scene lighting & colour management to a rendered shot MP4 via FFmpeg `lut3d`."""
    tmp_jpg = out_mp4.parent / f"_grade_{in_mp4.stem}.jpg"
    cube_p = out_mp4.parent / f"_grade_{in_mp4.stem}.cube"
    extract_video_midframe(in_mp4, tmp_jpg)
    src_prof = extract_lab_profile(tmp_jpg)
    delta_before = float(np.linalg.norm(np.array(src_prof["lab_mean"]) - np.array(anchor_profile["lab_mean"])))

    build_reinhard_cube_lut(src_prof, anchor_profile, cube_p, strength=strength)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Escape path for FFmpeg lut3d filter
    lut_str = str(cube_p).replace("\\", "/").replace(":", "\\:")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(in_mp4),
            "-vf", f"lut3d=file='{lut_str}'",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            str(out_mp4),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    after_jpg = out_mp4.parent / f"_grade_{in_mp4.stem}_after.jpg"
    extract_video_midframe(out_mp4, after_jpg)
    after_prof = extract_lab_profile(after_jpg)
    delta_after = float(np.linalg.norm(np.array(after_prof["lab_mean"]) - np.array(anchor_profile["lab_mean"])))
    return {
        "shot": in_mp4.stem,
        "lab_delta_before": round(delta_before, 2),
        "lab_delta_after": round(delta_after, 2),
        "lut_path": str(cube_p),
        "out_mp4": str(out_mp4),
    }


def harmonize_image_to_profile(
    in_image: Path,
    anchor_profile: dict[str, Any],
    out_image: Path,
    strength: float = 0.50,
) -> Path:
    """Harmonizes a still painted backdrop or keyframe directly toward the canonical scene Lab profile."""
    im = Image.open(in_image).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    lab = rgb01_to_lab(arr)
    s_mean = lab.reshape(-1, 3).mean(axis=0)
    s_std = np.maximum(lab.reshape(-1, 3).std(axis=0), 1e-3)
    t_mean = np.array(anchor_profile["lab_mean"], dtype=np.float32)
    t_std = np.array(anchor_profile["lab_std"], dtype=np.float32)
    scale = np.clip(t_std / s_std, 0.75, 1.30)
    blend = np.array([strength * 0.50, strength, strength], dtype=np.float32)
    lab_matched = (lab - s_mean) * scale + t_mean
    lab_out = lab * (1.0 - blend) + lab_matched * blend
    lab_out[..., 0] = np.clip(lab_out[..., 0], 0.0, 100.0)
    rgb_out = np.clip(lab_to_rgb01(lab_out) * 255.0, 0, 255).astype(np.uint8)
    out_image.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_out).save(out_image)
    return out_image
