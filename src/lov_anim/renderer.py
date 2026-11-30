"""Shot-by-Shot Deterministic Renderer, Auto-Recovery, and FFmpeg Episode Assembly."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from lov_anim.schemas import RigSpec, ShotSpec, WorldSpec
from lov_anim.store import StudioStore

RUNTIME_DIR = Path(__file__).resolve().parents[2] / "runtime"
RENDER_SCRIPT = RUNTIME_DIR / "render_shot.mjs"


def render_shot(
    world: WorldSpec,
    rigs: dict[str, RigSpec],
    shot: ShotSpec,
    out_mp4: Path,
    store: StudioStore | None = None,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Renders a single isolated shot via PixiJS v8 + Playwright -> FFmpeg with automatic retry recovery."""
    out_mp4 = Path(out_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    payload_path = out_mp4.with_suffix(".payload.json")
    payload = {
        "world": world.model_dump(),
        "rigs": {k: v.model_dump() for k, v in rigs.items()},
        "shot": shot.model_dump(),
    }
    payload_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if store:
        store.save_shot(shot, status="rendering")

    last_err = ""
    for attempt in range(max_retries + 1):
        try:
            proc = subprocess.run(
                ["node", str(RENDER_SCRIPT), str(payload_path), str(out_mp4)],
                cwd=str(RUNTIME_DIR),
                capture_output=True,
                text=True,
                timeout=180,
                check=True,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            meta = json.loads(lines[-1])
            meta["retries"] = attempt
            if store:
                store.record_shot_result(
                    episode_id=shot.episode_id,
                    shot_id=shot.shot_id,
                    status="done",
                    mp4_path=str(out_mp4),
                    render_fps=float(meta.get("effective_fps", 0.0)),
                    wall_s=float(meta.get("wall_s", 0.0)),
                    retries=attempt,
                )
            return meta
        except Exception as exc:
            last_err = str(exc)
            if isinstance(exc, subprocess.CalledProcessError):
                last_err = (exc.stderr or exc.stdout or str(exc))[-400:]

    if store:
        store.record_shot_result(
            episode_id=shot.episode_id,
            shot_id=shot.shot_id,
            status="failed",
            retries=max_retries,
            error_msg=last_err,
        )
    raise RuntimeError(f"Shot {shot.shot_id} failed after {max_retries + 1} attempts: {last_err}")


def assemble_episode(shot_mp4s: list[Path], out_mp4: Path) -> Path:
    """Concatenates rendered shot MP4s into one seamless 1080p @ 30fps episode via FFmpeg."""
    out_mp4 = Path(out_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    concat_txt = out_mp4.with_suffix(".concat.txt")
    concat_txt.write_text(
        "\n".join(f"file '{Path(p).resolve()}'" for p in shot_mp4s) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return out_mp4
