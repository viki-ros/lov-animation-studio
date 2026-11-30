"""Independent encoded P03/P04 measurements on unchanged source-defined material masks."""

from __future__ import annotations

import csv
import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts.experiments.appearance_core import lab, likelihoods
from scripts.render_p03_stress import contact
from scripts.run_p02_stitch_grounding_test import mid_matrix
from scripts.run_p04_appearance_test import BASE, CAM, OUT, PREFIX


def main():
    started = time.perf_counter()
    contract = json.loads((OUT / f"{PREFIX}_CANONICAL_CONTRACT.json").read_text())
    profile = contract["main"]["materials"]
    prototypes = np.array([p["canonical_lab"] for p in profile], np.float32)
    rows = list(csv.DictReader((BASE / "2026-11-28_LOV_P03_v001_FRAME_AUDIT.csv").open()))
    paths = [
        BASE / "2026-11-28_LOV_P03_v001_30s_1080p16_UNAPPROVED.mp4",
        OUT / f"{PREFIX}_30s_1080p16_UNAPPROVED.mp4",
    ]
    caps = [cv2.VideoCapture(str(p)) for p in paths]
    boundaries = [n for n in range(1, 480) if rows[n]["clip"] != rows[n - 1]["clip"]]
    indices = sorted(set(range(0, 480, 8)) | {k for n in boundaries for k in [n - 1, n]} | {479})
    measurements = []
    texture = []
    for n in indices:
        row = rows[n]
        key = row["clip"]
        i = int(row["source_frame"])
        source = np.array(Image.open(BASE / f"registered/{key}/f_{i:04}.png"))
        meta = json.loads((BASE / f"registered/{key}/meta.json").read_text())
        unit = meta["unit"]
        foot = contact(source[:, :, 3])
        world = np.array([float(row["world_foot_x"]), float(row["world_foot_y"])])
        m = np.array([[unit, 0, world[0] - unit * foot[0]], [0, unit, world[1] - unit * foot[1]], [0, 0, 1]])
        ct = (np.vstack([mid_matrix(CAM), [0, 0, 1]]) @ m)[:2].astype(np.float32)
        p, conf = likelihoods(source, prototypes)
        h, w = source.shape[:2]
        valid = cv2.warpAffine(np.ones((1080, 1920), np.uint8), cv2.invertAffineTransform(ct), (w, h)) > 0
        valid &= cv2.erode((source[:, :, 3] > 245).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        frames = []
        for cap in caps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"missing encoded frame{n}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(cv2.warpAffine(rgb, cv2.invertAffineTransform(ct), (w, h)))
        values = [lab(im) for im in frames]
        if np.count_nonzero(valid) > 200:
            hp = [v[:, :, 0] - cv2.GaussianBlur(v[:, :, 0], (0, 0), 2) for v in values]
            corr = float(np.corrcoef(hp[0][valid], hp[1][valid])[0, 1])
            texture.append({"frame": n, "highpass_L_correlation": corr})
        for j, material in enumerate(profile):
            mask = valid & (p[:, :, j] > 0.58) & (conf > 0.6)
            if np.count_nonzero(mask) < 24:
                continue
            med = [np.median(v[mask], axis=0) for v in values]
            measurements.append(
                {
                    "frame": n,
                    "seconds": n / 16,
                    "clip": key,
                    "material": material["material"],
                    "pixels": int(np.count_nonzero(mask)),
                    "before_lab": med[0].tolist(),
                    "after_lab": med[1].tolist(),
                    "before_deltaE76": float(np.linalg.norm(med[0] - prototypes[j])),
                    "after_deltaE76": float(np.linalg.norm(med[1] - prototypes[j])),
                }
            )
    for cap in caps:
        cap.release()
    groups = {}
    for material in ["fur", "apron", "skin"]:
        r = [x for x in measurements if x["material"] == material]
        before = np.array([x["before_lab"] for x in r])
        after = np.array([x["after_lab"] for x in r])
        groups[material] = {
            "observations": len(r),
            "before_median_deltaE76": float(np.median([x["before_deltaE76"] for x in r])),
            "after_median_deltaE76": float(np.median([x["after_deltaE76"] for x in r])),
            "before_L_std": float(before[:, 0].std()),
            "after_L_std": float(after[:, 0].std()),
            "before_ab_std": before[:, 1:].std(axis=0).tolist(),
            "after_ab_std": after[:, 1:].std(axis=0).tolist(),
        }
    seams = []
    for n in boundaries:
        for material in ["fur", "apron", "skin"]:
            r = [
                next((x for x in measurements if x["frame"] == i and x["material"] == material), None)
                for i in [n - 1, n]
            ]
            if all(r):
                seams.append(
                    {
                        "frame": n,
                        "material": material,
                        "before_jump_deltaE76": float(
                            np.linalg.norm(np.array(r[1]["before_lab"]) - r[0]["before_lab"])
                        ),
                        "after_jump_deltaE76": float(
                            np.linalg.norm(np.array(r[1]["after_lab"]) - r[0]["after_lab"])
                        ),
                    }
                )
    probes = {
        p.name: json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)]
            )
        )
        for p in OUT.glob(f"{PREFIX}*.mp4")
    }
    manifest = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            *paths,
            BASE / "2026-11-28_LOV_P03_v001_FRAME_AUDIT.csv",
            Path(__file__),
            Path("scripts/experiments/appearance_core.py"),
            Path("scripts/run_p04_appearance_test.py"),
        ]
    }
    summary = {
        "evaluated_encoded_frames": len(indices),
        "material_summary": groups,
        "texture_highpass_L_correlation_median_p05_min": np.percentile(
            [x["highpass_L_correlation"] for x in texture], [50, 5, 0]
        ).tolist(),
        "seams": seams,
        "measurements": measurements,
        "texture_samples": texture,
        "ffprobe": probes,
        "source_hashes": manifest,
        "audit_wall_s": time.perf_counter() - started,
        "audit_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "limitations": [
            "Material masks are source-color likelihoods, not independent semantic ground truth.",
            "Luminance/chroma variation includes pose and legitimate painted shading.",
            "Canonical DeltaE76 is a studio-reference consistency metric, not scene-light realism or identity validation.",
            "Highpass correlation can remain high despite unchanged incorrect anatomy.",
            "Human structural drift feedback blocks production eligibility; no generative repair performed.",
        ],
    }
    sheet = Image.new("RGB", (1600, 9 * 330), "#202020")
    d = ImageDraw.Draw(sheet)
    before = cv2.VideoCapture(str(paths[0]))
    for j, n in enumerate(boundaries):
        xs = [float(rows[k]["screen_foot_x"]) for k in [n - 1, n]]
        ys = [float(rows[k]["screen_foot_y"]) for k in [n - 1, n]]
        cx, cy = np.mean(xs), max(ys)
        for col, (frame, variant) in enumerate([(n - 1, "P03"), (n, "P03"), (n - 1, "P04"), (n, "P04")]):
            if variant == "P03":
                before.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, bgr = before.read()
                assert ok
                im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            else:
                im = Image.open(OUT / f"frames/f_{frame:04}.jpg")
            im = im.crop((int(cx - 200), int(cy - 480), int(cx + 200), int(cy + 25)))
            im.thumbnail((400, 300))
            sheet.paste(im, (col * 400, j * 330 + 24))
            d.text((col * 400 + 5, j * 330 + 5), f"{variant} f{frame} {rows[frame]['clip']}", fill="white")
    before.release()
    sheet.save(OUT / f"{PREFIX}_SEAM_COLOR_AUDIT.jpg", quality=94)
    grid = Image.new("RGB", (1920, 2100), "#202020")
    gd = ImageDraw.Draw(grid)
    caps = [cv2.VideoCapture(str(path)) for path in paths]
    for second in range(30):
        x, y = (second % 3) * 640, (second // 3) * 210
        for col, cap in enumerate(caps):
            cap.set(cv2.CAP_PROP_POS_FRAMES, second * 16)
            ok, bgr = cap.read()
            if not ok:
                raise ValueError("Missing grid frame")
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((320, 180))
            grid.paste(im, (x + col * 320, y + 24))
            gd.text((x + col * 320 + 4, y + 4), f"{second}s {'P03' if col == 0 else 'P04'}", fill="white")
    for cap in caps:
        cap.release()
    grid.save(OUT / f"{PREFIX}_30_FRAME_MATCHED_GRID.jpg", quality=94)
    summary["audit_wall_s"] = time.perf_counter() - started
    summary["audit_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (OUT / f"{PREFIX}_ENCODED_AUDIT.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps(
            {
                "material_summary": groups,
                "texture": summary["texture_highpass_L_correlation_median_p05_min"],
                "audit_wall_s": summary["audit_wall_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
