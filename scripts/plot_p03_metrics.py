"""Plot archived P0.3 measurements using the preinstalled system matplotlib."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "benchmarks/2026-11-28_P03_v001"
PREFIX = "2026-11-28_LOV_P03_v001"


def main():
    rows = list(csv.DictReader((OUT / f"{PREFIX}_FRAME_AUDIT.csv").open()))
    fig, axes = plt.subplots(3, 1, figsize=(15, 9), constrained_layout=True)
    t = [int(r["frame"]) / 16 for r in rows]
    axes[0].plot(t, [float(r["screen_foot_x"]) for r in rows], label="contact X")
    axes[0].plot(t, [float(r["screen_foot_y"]) for r in rows], label="contact Y")
    axes[0].legend()
    axes[0].set_ylabel("screen px")
    axes[1].plot(t, [float(r["screen_vx_px_frame"]) for r in rows], label="vx")
    axes[1].plot(t, [float(r["screen_vy_px_frame"]) for r in rows], label="vy")
    axes[1].legend()
    axes[1].set_ylabel("px/native frame")
    for s in json.loads((OUT / f"{PREFIX}_TRANSITIONS.json").read_text()):
        for ax in axes[:2]:
            ax.axvline(s["seconds"], alpha=0.3, color="red")
    for name in ["generation", "render"]:
        samples = json.loads((OUT / f"vram_{name}_samples.json").read_text())
        axes[2].plot([x["elapsed_s"] for x in samples], [x["used_mib"] for x in samples], label=name)
    axes[2].axhline(16376, color="red", linestyle="--", label="device capacity")
    axes[2].legend()
    axes[2].set_ylabel("whole-device MiB")
    axes[2].set_xlabel("seconds per stage run")
    fig.suptitle("P0.3 geometric diagnostics — no artistic approval implied")
    fig.savefig(OUT / f"{PREFIX}_DIAGNOSTICS.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
