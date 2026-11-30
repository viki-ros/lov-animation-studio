"""Necessary P0.5 native motion skills using existing models and exact existing pose plates."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image

from scripts.experiments.p05_paths import BASE, COMFY, GPU_PY, OUT, ROOT
from scripts.experiments.resource_monitor import ResourceMonitor
from scripts.run_p02_stitch_grounding_test import silhouette
from scripts.run_p03_stress_test import actor_alpha

UNIT = 374.4 / 285 * 1.05
SPECS = {
    "approach": {
        "frames": 65,
        "action": "Notice a friend to the right, then WALK to the RIGHT toward the exact final position, with visibly alternating planted footsteps. Accelerate gently, take several purposeful steps, decelerate and fully STOP at the final pose. Turn body naturally to the final slight three-quarter orientation. No sliding or running.",
        "start": ("bridge", -1),
        "end": ("pickup", 0),
        "travel_world": 390,
    },
    "carry_to": {
        "frames": 65,
        "action": "WALK to the RIGHT while securely carrying the SAME tiny terracotta flowerpot in both paws. Keep its exact size and shape, with fingers wrapped around it. Travel all the way to the exact endpoint, take alternating grounded steps, decelerate and STOP with both feet planted. Keep the torso and gaze oriented toward the friend on the right.",
        "start": ("pickup", -1),
        "end": ("pickup", -1),
        "travel_world": 320,
    },
    "place": {
        "frames": 57,
        "action": "Look DOWN toward the floor on your RIGHT. Anticipate, bend naturally and reach both paws down to set the SAME terracotta pot on the floor to the RIGHT of your feet. Release only after contact, keep the pot there, then stand and look toward your friend on the right. No spin, no left turn, no object shrinking.",
        "start": ("pickup", -1),
        "end": ("emotion", 0),
        "travel_world": 0,
        "floor_prop": True,
    },
    "shared_idle": {
        "frames": 49,
        "action": "Quiet attentive idle. Relaxed breathing, a natural blink and tiny friendly head inclination toward the right. Keep planted feet, exact face, costume and body shape. No talking, no big gesture, no new objects. Return to the exact starting pose gently.",
        "start": ("idle", -1),
        "end": ("idle", -1),
        "travel_world": 0,
    },
    "partner_idle": {
        "frames": 65,
        "action": "Quiet listening fairy idle. Look attentively toward a friend in the empty space on the RIGHT. Soft breathing, one natural blink, small gentle wing flutter. Feet stay at the exact same floor position. No walking, no hop, no flying across frame, no talking. Return to exact start pose.",
        "start": ("pip_offer", 0),
        "end": ("pip_offer", 0),
        "travel_world": 0,
    },
    "partner_react": {
        "frames": 49,
        "action": "Notice your friend in the empty space to the RIGHT offering a gift. Look right, lean forward slightly with anticipation, give one warm welcoming open-palm gesture toward the RIGHT and smile appreciatively. Settle gently to the exact starting pose. Keep feet planted, identical face, wings and costume. No talking or flight.",
        "start": ("pip_offer", 0),
        "end": ("pip_offer", 0),
        "travel_world": 0,
    },
}


def source(key, index):
    z = np.load(BASE / f"segments/{key}.npz")
    return z["rgb"][index], z["alpha"][index]


def plate(key, index, x, with_prop=False):
    rgb, alpha = source(key, index)
    body = actor_alpha(alpha)
    # Held props are part of the source foreground; detached floor prop is separate.
    if key in {"pickup"} and index == -1:
        body = alpha
    foot = np.array(silhouette(actor_alpha(alpha))["foot"])
    shift = np.array([[1, 0, x - foot[0]], [0, 1, 420 - foot[1]]], np.float32)
    a = cv2.warpAffine(body.astype(np.float32) / 255, shift, (832, 480))
    rgbp = cv2.warpAffine(rgb.astype(np.float32) / 255 * (body[:, :, None] / 255), shift, (832, 480))
    background = np.median(rgb.astype(np.float32), axis=1)[:, None, :] / 255
    background = np.broadcast_to(background, (480, 832, 3)).copy()
    image = rgbp + background * (1 - a[:, :, None])
    if with_prop:
        obj = np.array(Image.open(BASE / "detached_object.png").convert("RGBA"))
        oy, ox = np.where(obj[:, :, 3] > 128)
        center = np.array([(ox.min() + ox.max()) / 2, oy.max()])
        om = np.array([[1, 0, x + 78 - center[0]], [0, 1, 420 - center[1]]], np.float32)
        oa = cv2.warpAffine(obj[:, :, 3].astype(np.float32) / 255, om, (832, 480))
        op = cv2.warpAffine(obj[:, :, :3].astype(np.float32) / 255 * (obj[:, :, 3:4] / 255), om, (832, 480))
        image = op + image * (1 - oa[:, :, None])
    return np.clip(image * 255, 0, 255).astype(np.uint8)


def api(path, data=None):
    req = urllib.request.Request(
        "http://127.0.0.1:8198/" + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    raw = urllib.request.urlopen(req, timeout=30).read()
    return json.loads(raw) if raw.strip() else {}


def main():
    from lov_anim.director import unload_gemma
    from scripts.run_char_anim_benchmark import _build_wan_workflow

    OUT.mkdir(parents=True, exist_ok=True)
    runtime = OUT / "comfy_runtime"
    for name in ["input", "output", "temp", "user", "custom_nodes"]:
        (runtime / name).mkdir(parents=True, exist_ok=True)
    node = runtime / "custom_nodes/ComfyUI-GGUF"
    if not node.exists():
        node.symlink_to(COMFY / "custom_nodes/ComfyUI-GGUF", target_is_directory=True)
    # Create endpoint plates from existing poses, never generatively redraw a key pose.
    for key, s in SPECS.items():
        first_x = 210 if s["travel_world"] else 380
        start = plate(*s["start"], first_x)
        end = plate(*s["end"], first_x + s["travel_world"] / UNIT, with_prop=s.get("floor_prop", False))
        Image.fromarray(start).save(runtime / f"input/{key}_start.png")
        Image.fromarray(end).save(runtime / f"input/{key}_end.png")
    (OUT / "generation_specs.json").write_text(json.dumps(SPECS, indent=2))
    unload_gemma()
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=f"{ROOT}:{ROOT / 'src'}",
    )
    log = (OUT / "comfy.log").open("a")
    proc = subprocess.Popen(
        [
            str(GPU_PY),
            str(COMFY / "main.py"),
            "--base-directory",
            str(runtime),
            "--models-directory",
            str(COMFY / "models"),
            "--input-directory",
            str(runtime / "input"),
            "--output-directory",
            str(runtime / "output"),
            "--temp-directory",
            str(runtime / "temp"),
            "--user-directory",
            str(runtime / "user"),
            "--listen",
            "127.0.0.1",
            "--port",
            "8198",
            "--offline",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "--reserve-vram",
            "1.5",
        ],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    costs_path = OUT / "generation_costs.json"
    results = json.loads(costs_path.read_text()) if costs_path.exists() else []
    try:
        with ResourceMonitor(OUT / "generation_resources.json") as monitor:
            for _ in range(90):
                try:
                    api("system_stats")
                    break
                except OSError:
                    if proc.poll() is not None:
                        raise RuntimeError("Isolated Comfy failed; see log")
                    time.sleep(1)
            else:
                raise TimeoutError("Isolated server startup")
            for order, (key, spec) in enumerate(SPECS.items()):
                dest = OUT / f"segments/{key}.npz"
                dest.parent.mkdir(exist_ok=True)
                if dest.exists():
                    continue
                prompt = (
                    "2D hand-painted gouache animated film, the exact same character and costume as the two reference images, identical facial anatomy, head/body proportions and painted texture. "
                    + spec["action"]
                    + " Fixed locked camera, full body and feet remain visible on the same plain warm cream studio background with beige floor. No text, no cuts, no fade, no camera motion, no extra objects."
                )
                prefix = f"p05_{key}_v001"
                workflow = _build_wan_workflow(
                    f"{key}_start.png",
                    prompt,
                    832,
                    480,
                    spec["frames"],
                    5100 + order,
                    prefix,
                    end_name=f"{key}_end.png",
                )
                (OUT / f"{key}_workflow.json").write_text(json.dumps(workflow, indent=2))
                movie = OUT / f"{key}_native16.mp4"
                if movie.exists():
                    diffusion_s = None
                    pid = None
                    images = sorted((runtime / "output").glob(f"{prefix}_*.png"))
                else:
                    unload_gemma()
                    monitor.stage = f"diffusion_{key}"
                    t0 = time.perf_counter()
                    pid = api("prompt", {"prompt": workflow})["prompt_id"]
                    for _ in range(600):
                        h = api(f"history/{pid}")
                        if pid in h:
                            if h[pid].get("status", {}).get("status_str") == "error":
                                raise RuntimeError(str(h[pid]["status"]))
                            break
                        time.sleep(1)
                    else:
                        raise TimeoutError(key)
                    images = sorted((runtime / "output").glob(f"{prefix}_*.png"))
                    if len(images) != spec["frames"]:
                        raise ValueError("Unexpected frame count")
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-n",
                            "-framerate",
                            "16",
                            "-pattern_type",
                            "glob",
                            "-i",
                            str(runtime / f"output/{prefix}_*.png"),
                            "-c:v",
                            "libx264",
                            "-crf",
                            "16",
                            "-pix_fmt",
                            "yuv420p",
                            str(movie),
                        ],
                        check=True,
                    )
                    diffusion_s = time.perf_counter() - t0
                api("free", {"unload_models": True, "free_memory": True})
                unload_gemma()
                monitor.stage = f"segmentation_{key}"
                t1 = time.perf_counter()
                jobs = OUT / f"{key}_segmentation_job.json"
                jobs.write_text(json.dumps([{"key": key, "source": str(movie), "npz": str(dest)}]))
                subprocess.run(
                    [str(GPU_PY), str(ROOT / "scripts/run_p03_stress_test.py"), "--worker", str(jobs)],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )
                results.append(
                    {
                        "key": key,
                        "native_frames": len(images),
                        "fps": 16,
                        "diffusion_encode_wall_s": diffusion_s,
                        "segmentation_wall_s": time.perf_counter() - t1,
                        "seed": 5100 + order,
                        "prompt_id": pid,
                    }
                )
                (OUT / "generation_costs.json").write_text(json.dumps(results, indent=2))
                print(
                    f"[P05] complete {key}: {diffusion_s} diffusion/encode seconds (None=reused saved attempt)",
                    flush=True,
                )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


if __name__ == "__main__":
    main()
