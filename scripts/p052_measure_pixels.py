"""Independent encoded/alpha image observations; explicitly limited physical semantics."""

import json
import time

import cv2
import numpy as np
from PIL import Image

from scripts.audit_p052_controls import decode, stats
from scripts.p052_asset_annotations import ASSETS, OUT, PREFIX


def run():
    start = time.perf_counter()
    result = {
        "method": "Pixel observations, never used by the rig driver; not anatomical/contact ground truth",
        "tests": {},
    }
    for k, name in [("A", "barnaby"), ("B", "pip"), ("C", "barnaby")]:
        source = cv2.resize(
            np.array(Image.open(ASSETS[name]["path"]).convert("RGBA")),
            (512, 512),
            interpolation=cv2.INTER_AREA,
        )
        initial = np.array(Image.open(OUT / f"{k}_rgba_f000.png").convert("RGBA"))
        ref = source[:, :, 3] > 128
        mask = initial[:, :, 3] > 128
        common = ref & mask
        interior = cv2.erode(common.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        error = np.abs(source[:, :, :3].astype(float) - initial[:, :, :3])[interior]
        gradient = []
        for image in [source, initial]:
            gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2GRAY).astype(float)
            gradient.append(
                np.hypot(cv2.Sobel(gray, cv2.CV_64F, 1, 0), cv2.Sobel(gray, cv2.CV_64F, 0, 1))[
                    interior
                ].mean()
            )
        frames = decode(OUT / f"{PREFIX}_{k}_4p5s_1080p16_UNAPPROVED.mp4")
        gray = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY)
        # Annotation chooses the measurement ROI only, no points are fed back to performance.
        footmask = np.zeros_like(gray)
        alpha = initial[:, :, 3].copy()
        alpha[:430] = 0
        projected = cv2.warpAffine(alpha, np.float32([[1.44, 0, 600], [0, 1.44, 242.44]]), (1920, 1080))
        footmask[(projected > 200) & (np.indices(gray.shape)[0] > 870)] = 255
        points = cv2.goodFeaturesToTrack(gray, maxCorners=40, qualityLevel=0.03, minDistance=5, mask=footmask)
        origin = points.copy()
        displacements = []
        validcount = []
        for frame in frames[1:]:
            current = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            new, status, _ = cv2.calcOpticalFlowPyrLK(
                gray, current, points, None, winSize=(15, 15), maxLevel=2
            )
            valid = status[:, 0] > 0
            validcount.append(int(valid.sum()))
            displacements.extend(np.linalg.norm(new[:, 0] - origin[:, 0], axis=1)[valid].tolist())
            points = new
            gray = current
        spec = json.loads((OUT / f"compiled_assets/{name}/spec.json").read_text())
        result["tests"][k] = {
            "rest_reference_alpha_IoU": float((ref & mask).sum() / (ref | mask).sum()),
            "rest_common_eroded_foreground_RGB_MAE_0to255": float(error.mean()),
            "rest_gradient_magnitude_ratio_vs_reference": float(gradient[1] / gradient[0]),
            "rest_pixels_compared": int(interior.sum()),
            "LK_foot_texture_cumulative_displacement_screen_px": stats(displacements),
            "LK_min_valid_features": min(validcount),
            "LK_initial_features": len(origin),
            "unknown_reconstructed_working_pixels": spec["hidden_reconstruction_pixels"],
            "confounds": [
                "Single-view approximate reference decomposition",
                "LK can include outline/background-edge features; no stance or weight-transfer validation",
                "Rest pose comparison includes intended mesh/resampling changes; not a full identity or texture quality score",
            ],
        }
    result["wall_s"] = time.perf_counter() - start
    (OUT / f"{PREFIX}_INDEPENDENT_PIXEL_AUDIT.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run()
