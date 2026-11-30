"""Measured P05 diagnostic plots; standard plotting, no visual-quality score."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "benchmarks/2026-11-28_P05_v001"
PREFIX = "2026-11-28_LOV_P05_v001"
rows = list(csv.DictReader((OUT / f"{PREFIX}_FRAME_AUDIT.csv").open()))
metrics = json.loads((OUT / f"{PREFIX}_METRICS.json").read_text())
objects = json.loads((OUT / f"{PREFIX}_OBJECT_AUDIT.json").read_text())
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
for role in ["main", "partner"]:
    r = [x for x in rows if x["actor"] == role]
    t = [float(x["seconds"]) for x in r]
    axes[0].plot(t, [float(x["world_root_x"]) for x in r], label=role)
    axes[1].plot(t, [float(x["ground_gap_world_px"]) for x in r], label=role)
axes[0].set_ylabel("Torso-root proxy X\nworld px")
axes[0].legend()
axes[1].set_ylabel("Ground minus foot\nworld px")
axes[1].axhline(0, color="k", lw=0.5)
r = [x for x in rows if x["actor"] == "main" and x["contact_LK_median_world_px"]]
axes[2].scatter([float(x["seconds"]) for x in r], [float(x["contact_LK_median_world_px"]) for x in r], s=6)
axes[2].set_ylabel("LK contact candidate\nmedian world px/frame")
axes[3].plot([x["frame"] / 16 for x in objects], [x["world_center"][0] for x in objects], label="pot X")
axes[3].plot([x["frame"] / 16 for x in objects], [x["world_center"][1] for x in objects], label="pot Y")
axes[3].set_ylabel("Independent object\nworld px")
axes[3].legend()
axes[3].set_xlabel("Scene seconds")
for ax in axes:
    for seam in metrics["seams"]:
        if seam["actor"] == "main":
            ax.axvline(seam["frame"] / 16, color="#aa3333", lw=0.5, alpha=0.5)
    ax.axvspan(273 / 16, 322 / 16, color="red", alpha=0.08)
    ax.grid(alpha=0.2)
fig.suptitle(
    "P05 FAILED interaction: red band contains human/gift intrusion; numeric proxies do not validate acting"
)
fig.tight_layout()
fig.savefig(OUT / f"{PREFIX}_DIAGNOSTICS.png", dpi=160)
