"""Plot archived P0.4 diagnostics with preinstalled system matplotlib."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "benchmarks/2026-11-28_P04_v001"
PREFIX = "2026-11-28_LOV_P04_v001"


def main():
    data = json.loads((OUT / f"{PREFIX}_ENCODED_AUDIT.json").read_text())
    fig, axes = plt.subplots(4, 1, figsize=(14, 11), constrained_layout=True)
    for ax, key in zip(axes, ["fur", "apron", "skin"], strict=False):
        rows = [x for x in data["measurements"] if x["material"] == key]
        t = [r["seconds"] for r in rows]
        ax.plot(t, [r["before_lab"][0] for r in rows], label="P03 encoded", color="#c57c29")
        ax.plot(t, [r["after_lab"][0] for r in rows], label="P04 encoded", color="#238682")
        ax.set_ylabel(f"{key} median Lab L")
        ax.legend()
        for n in [57, 86, 143, 200, 249, 298, 331, 388, 445]:
            ax.axvline(n / 16, color="black", alpha=0.12)
    v = json.loads((OUT / f"{PREFIX}_VRAM.json").read_text())
    axes[3].plot([x["elapsed_s"] for x in v], [x["whole_device_mib"] for x in v])
    axes[3].set_ylabel("Whole-device VRAM MiB")
    axes[3].set_xlabel("Sampler elapsed seconds (CPU-only processing; desktop GPU allocation included)")
    axes[3].set_ylim(0, 16376)
    fig.suptitle("P0.4 sampled material appearance — pose-dependent masks; no artistic approval implied")
    fig.savefig(OUT / f"{PREFIX}_DIAGNOSTICS.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
