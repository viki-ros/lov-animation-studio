"""Unabridged encoded-candidate review, including every within-clip failure."""

import json
import time

import cv2

from scripts.audit_p05_performance import panel
from scripts.experiments.p05_paths import OUT, PREFIX
from scripts.experiments.resource_monitor import ResourceMonitor
from scripts.render_p03_stress import write_movie


def main():
    started = time.perf_counter()
    cap = cv2.VideoCapture(str(OUT / f"{PREFIX}_26s_1080p16_UNAPPROVED.mp4"))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != 416:
        raise ValueError("Incomplete candidate decode")
    with ResourceMonitor(OUT / "full_review_resources.json") as monitor:
        monitor.stage = "full_normal_then_slow_review"

        def sequence():
            for repeats in [1, 2]:
                for n, rgb in enumerate(frames):
                    image = panel(
                        rgb,
                        f"P05 FAILED PERFORMANCE / {'1.0x' if repeats == 1 else '0.5x'} / f{n} {n / 16:.4f}s",
                        "Unabridged candidate; no cuts. Human/gift intrusion in Pip action and prop errors intentionally retained for diagnosis.",
                    )
                    for _ in range(repeats):
                        yield image

        write_movie(OUT / f"{PREFIX}_FULL_INTERACTION_NORMAL_THEN_SLOW_v002.mp4", sequence())
    (OUT / "full_review_timing.json").write_text(
        json.dumps(
            {"wall_s": time.perf_counter() - started, "frames": 1248, "fps": 16, "duration_s": 78}, indent=2
        )
    )


if __name__ == "__main__":
    main()
