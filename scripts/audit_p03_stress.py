"""Read-only P0.3 media/metrics audit; writes new experiment evidence only."""

import csv
import hashlib
import itertools
import json
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from scripts.render_p03_stress import PREFIX, contact
from scripts.run_p02_stitch_grounding_test import alpha_iou, edge_mad, mid_matrix, silhouette
from scripts.run_p03_stress_test import OUT


def main():
    rows = list(csv.DictReader((OUT / f"{PREFIX}_FRAME_AUDIT.csv").open()))
    video = OUT / f"{PREFIX}_30s_1080p16_UNAPPROVED.mp4"
    cap = cv2.VideoCapture(str(video))

    def frame(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(n)
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    selected = [
        0,
        16,
        32,
        48,
        56,
        71,
        85,
        110,
        142,
        166,
        199,
        224,
        248,
        273,
        297,
        314,
        330,
        350,
        375,
        387,
        412,
        444,
        461,
        479,
    ]
    overview = Image.new("RGB", (1920, 6 * 294), "#202020")
    draw = ImageDraw.Draw(overview)
    for j, n in enumerate(selected):
        x, y = j % 4 * 480, j // 4 * 294
        overview.paste(frame(n).resize((480, 270)), (x, y + 24))
        draw.text((x + 4, y + 5), f"f{n} {n / 16:.3f}s {rows[n]['clip']}", fill="white")
    overview.save(OUT / f"{PREFIX}_STORY_CONTACT_SHEET.jpg", quality=94)
    # Fixed world/screen windows per action, never stabilize a different crop on every frame.
    panels = []
    for key in ["walk", "pickup", "carry", "pivot", "setdown", "jump", "emotion", "idle"]:
        indices = [int(r["frame"]) for r in rows if r["clip"] == key]
        ix = np.linspace(0, len(indices) - 1, 8).astype(int)
        ns = [indices[i] for i in ix]
        cx = np.mean([float(rows[n]["screen_foot_x"]) for n in ns])
        cy = max(float(rows[n]["screen_foot_y"]) for n in ns)
        sheet = Image.new("RGB", (1920, 500), "#202020")
        d = ImageDraw.Draw(sheet)
        for j, n in enumerate(ns):
            x = j % 4 * 480
            y = j // 4 * 250
            im = frame(n).crop((int(cx - 240), int(cy - 200), int(cx + 240), int(cy + 24)))
            sheet.paste(im, (x, y + 24))
            d.text((x + 5, y + 5), f"{key} f{n} {n / 16:.3f}s", fill="white")
        panels.append(sheet)
    big = Image.new("RGB", (1920, 500 * len(panels)), "#202020")
    for j, p in enumerate(panels):
        big.paste(p, (0, j * 500))
    big.save(OUT / f"{PREFIX}_FOOT_OBJECT_AUDIT.jpg", quality=94)
    # Supplementary Pip screen-space seam, using actual recorded world contacts.
    masks, info = [], []
    for n in (444, 445):
        key, i = rows[n]["pip_source"].split(":")
        a = np.array(Image.open(OUT / f"registered/{key}/f_{int(i):04}.png"))[:, :, 3]
        meta = json.loads((OUT / f"registered/{key}/meta.json").read_text())
        u = meta["unit"]
        foot = contact(a)
        wf = np.array([float(rows[n]["pip_world_foot_x"]), float(rows[n]["pip_world_foot_y"])])
        m = np.array([[u, 0, wf[0] - u * foot[0]], [0, u, wf[1] - u * foot[1]], [0, 0, 1]])
        cm = np.vstack([mid_matrix({"x": 0, "y": 0, "zoom": 1.04}), [0, 0, 1]])
        mask = cv2.warpAffine(a, (cm @ m)[:2].astype(np.float32), (1920, 1080))
        masks.append(mask)
        info.append(silhouette(mask))
    pip = {
        "boundary_frame": 445,
        "screen_foot_delta_px": (np.array(info[1]["foot"]) - info[0]["foot"]).tolist(),
        "screen_height_delta_px": info[1]["height"] - info[0]["height"],
        "screen_mask_iou": alpha_iou(*masks),
    }
    # Record alpha-edge residual per source frame. Flow is used only for measurement,
    # never to create or retime output RGB frames.
    edges = {}
    for key in sorted({r["clip"] for r in rows} | {"pip_hop", "pip_offer"}):
        images = [np.array(Image.open(p)) for p in sorted((OUT / f"registered/{key}").glob("f_*.png"))]
        edges[key] = edge_mad([a[:, :, :3] for a in images], [a[:, :, 3] for a in images])
    supplementary = {
        "pip_transition": pip,
        "alpha_edge_flow_compensated_mad": edges,
        "limitations": [
            "Foot contact labels are candidate geometric tests, not force-plate truth.",
            "LK samples are short local tracks selected by vertical stability, not full planted-foot trajectories.",
            "Zero floor separation follows the single-painting constant-camera construction; no moving-camera validation.",
            "No reliable hand socket ground truth; object grip and shared gaze require visual review.",
        ],
    }
    (OUT / f"{PREFIX}_SUPPLEMENTARY_AUDIT.json").write_text(json.dumps(supplementary, indent=2))
    cap.release()
    source_metrics = {}
    for path in sorted((OUT / "segments").glob("*.npz")):
        z = np.load(path)
        hashes = [hashlib.sha256(a.tobytes()).hexdigest() for a in z["rgb"]]
        duplicate_pairs = sum(a == b for a, b in itertools.pairwise(hashes))
        source_metrics[path.stem] = {
            "native_fps": 16,
            "native_frames": len(hashes),
            "exact_duplicate_pairs": duplicate_pairs,
            "consecutive_duplicate_ratio": duplicate_pairs / max(1, len(hashes) - 1),
            "cache_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    probes = {}
    for path in sorted(OUT.glob(f"{PREFIX}*.mp4")):
        probes[path.name] = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
            )
        )
    (OUT / f"{PREFIX}_SOURCE_AND_ENCODE_AUDIT.json").write_text(
        json.dumps({"sources": source_metrics, "encodes": probes}, indent=2)
    )
    print(json.dumps(pip))


if __name__ == "__main__":
    main()
