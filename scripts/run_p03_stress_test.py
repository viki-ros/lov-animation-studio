"""P0.3 isolated native16 stress experiment. No production engine mutation or model downloads."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.run_p02_stitch_grounding_test import (
    silhouette,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "output"
OUT = ROOT / "benchmarks/2026-11-28_P03_v001"
GPU_PY = ROOT.parent / "yt_autopilot/.studio_ai_venv/bin/python"
COMFY = ROOT.parent / "yt_autopilot/ComfyUI"
FPS = 16
SOURCES = {
    "walk": DATA / "char_anim_benchmark/walk_C_wan_direct.mp4",
    "bridge": DATA / "motion_graph_benchmark/generated_transitions/barnaby_side_profile_to_front_3q.mp4",
    "turn": DATA / "char_anim_benchmark/02_turn_C.mp4",
    "pickup": DATA / "char_anim_benchmark/04_pickup_C.mp4",
    "jump": DATA / "char_anim_benchmark/03_jump_C.mp4",
    "emotion": DATA / "char_anim_benchmark/05_emotion_C.mp4",
    "pip_offer": DATA / "reusable_motion_cache/raw_studio_clips/pip_flutter_offer.mp4",
    "pip_hop": DATA / "reusable_motion_cache/raw_studio_clips/pip_joy_hop.mp4",
}
MISSING = {
    "carry": {
        "frames": 49,
        "action": "Walk naturally to the right for several grounded steps while securely holding the SAME small terracotta flower pot in BOTH paws at belly height. The exact pot remains consistently visible and gripped with fingers in front of it. Keep its shape and size unchanged. Stop walking gently at the end.",
    },
    "pivot": {
        "frames": 49,
        "action": "Keep holding the SAME terracotta flower pot in both paws. Plant the feet, physically turn the entire body around to face LEFT, and take two small grounded steps to the LEFT carrying the pot. Never mirror or flip instantly. Finish balanced with the pot held securely.",
    },
    "setdown": {
        "frames": 33,
        "action": "Bend knees and torso naturally and carefully place the SAME terracotta pot down on the studio floor beside the feet. Release it only after it rests on the floor, then stand back upright with empty relaxed paws, matching the final reference pose. The pot stays stationary on the floor.",
    },
    "idle": {
        "frames": 37,
        "action": "Settle from the happy gesture into a warm expressive idle: soft breathing, a small head tilt, relaxed paws and a natural blink. Keep feet grounded, identity and body proportions unchanged. No talking or lip-sync, no walking, no new objects.",
    },
}


class Telemetry:
    """Whole-device VRAM samples; bounded sampler is not a hardware instantaneous peak."""

    def __init__(self):
        self.stage = "startup"
        self.samples = []
        self.stop = threading.Event()
        self.start = time.perf_counter()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            try:
                text = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=4,
                )
                self.samples.append(
                    {
                        "elapsed_s": time.perf_counter() - self.start,
                        "stage": self.stage,
                        "used_mib": float(text.splitlines()[0]),
                    }
                )
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self.stop.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=5)
        (OUT / "vram_samples.json").write_text(json.dumps(self.samples, indent=2))


def command(args):
    subprocess.run([str(x) for x in args], check=True)


def read_native(path):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            "fps=16",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    return np.frombuffer(raw, np.uint8).reshape(-1, 480, 832, 3).copy()


def actor_alpha(alpha):
    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha >= 128).astype(np.uint8), 8)
    if n <= 1:
        raise ValueError("No character foreground")
    keep = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((9, 9), np.uint8))
    return alpha * keep


def recover_small_props(rgb, alpha):
    """Generic per-row studio background key for tiny detached objects missed by BiRefNet."""
    body = actor_alpha(alpha)
    foot = silhouette(body)["foot"]
    image = rgb.astype(np.float32)
    background = np.median(image, axis=1)[:, None, :]
    distance = np.linalg.norm(image - background, axis=2)
    chroma = image / (image.sum(2, keepdims=True) + 1)
    bg_chroma = background / (background.sum(2, keepdims=True) + 1)
    chroma_distance = np.linalg.norm(chroma - bg_chroma, axis=2) * 255
    outside = cv2.dilate((body > 8).astype(np.uint8), np.ones((13, 13), np.uint8)) == 0
    candidate = ((distance > 45) & (chroma_distance > 8) & outside).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    add = np.zeros_like(alpha)
    body_area = np.count_nonzero(body > 128)
    for i in range(1, n):
        _, y, _, h, area = stats[i]
        if 25 <= area < body_area * 0.15 and abs(y + h - foot[1]) <= 25:
            add[labels == i] = 255
    add = cv2.GaussianBlur(add, (3, 3), 0.5)
    return np.maximum(alpha, add)


def segment_worker(path):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    from lov_anim.director import unload_gemma

    unload_gemma()
    model = (
        AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet", local_files_only=True, trust_remote_code=True
        )
        .to("cuda")
        .eval()
    )
    tfm = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    try:
        for job in json.loads(Path(path).read_text()):
            dest = Path(job["npz"])
            if dest.exists():
                continue
            rgb = read_native(Path(job["source"]))
            masks = []
            for im in rgb:
                inp = tfm(Image.fromarray(im)).unsqueeze(0).to("cuda", dtype=next(model.parameters()).dtype)
                with torch.no_grad():
                    pred = model(inp)[-1].sigmoid().float().cpu()[0, 0].numpy()
                alpha = (
                    (cv2.resize(pred, (832, 480), interpolation=cv2.INTER_LINEAR) * 255)
                    .clip(0, 255)
                    .astype(np.uint8)
                )
                # Preserve all foreground objects, including the detached pickup pot.
                count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 90).astype(np.uint8), 8)
                keep = np.zeros_like(alpha)
                for label in range(1, count):
                    if stats[label, cv2.CC_STAT_AREA] >= 25:
                        keep[labels == label] = 255
                keep = cv2.dilate(keep, np.ones((9, 9), np.uint8))
                masks.append(recover_small_props(im, cv2.bitwise_and(alpha, keep)))
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dest, rgb=rgb, alpha=np.array(masks))
            print(f"[P03] segmented {job['key']}: {len(rgb)} native frames", flush=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def segment(jobs):
    from lov_anim.director import unload_gemma

    unload_gemma()
    path = OUT / "segmentation_jobs.json"
    path.write_text(json.dumps(jobs, indent=2))
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=f"{ROOT}:{ROOT / 'src'}",
    )
    subprocess.run([str(GPU_PY), str(Path(__file__)), "--worker", str(path)], env=env, cwd=ROOT, check=True)


def prepare_existing():
    jobs = []
    for key, source in SOURCES.items():
        dest = OUT / "segments" / f"{key}.npz"
        dest.parent.mkdir(exist_ok=True)
        cached = DATA / f"motion_p02_stitch_grounding_v1/{key}_segmentation.npz"
        if key in {"walk", "bridge", "emotion"} and cached.exists() and not dest.exists():
            shutil.copy2(cached, dest)
        if not dest.exists():
            jobs.append({"key": key, "source": str(source), "npz": str(dest)})
    if jobs:
        segment(jobs)
    pickup = OUT / "segments/pickup.npz"
    marker = OUT / "pickup_prop_recovered.json"
    if not marker.exists():
        z = np.load(pickup)
        rgb = z["rgb"].copy()
        masks = np.array([recover_small_props(im, a) for im, a in zip(rgb, z["alpha"], strict=True)])
        np.savez(pickup, rgb=rgb, alpha=masks)
        marker.write_text(
            json.dumps({"method": "adaptive studio chroma residual; no hand-entered coordinates"})
        )


def isolate_object():
    """Discover a detached near-ground object component from the actual pickup input."""
    clip = np.load(OUT / "segments/pickup.npz")
    rgb, alpha = clip["rgb"][0], clip["alpha"][0]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha >= 128).astype(np.uint8), 8)
    primary = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    feet = silhouette(actor_alpha(alpha))["foot"]
    options = []
    for i in range(1, n):
        if i == primary or stats[i, cv2.CC_STAT_AREA] < 25:
            continue
        x, y, w, h, area = stats[i]
        if abs(y + h - feet[1]) <= 25 and area < stats[primary, cv2.CC_STAT_AREA] * 0.15:
            options.append((abs(x + w / 2 - feet[0]), i))
    if not options:
        raise ValueError("No reliable detached object mask; refuse to invent a hand socket")
    label = min(options)[1]
    keep = cv2.dilate((labels == label).astype(np.uint8), np.ones((5, 5), np.uint8))
    rgba = np.dstack([rgb, alpha * keep])
    Image.fromarray(rgba).save(OUT / "detached_object.png")
    ys, xs = np.where(rgba[:, :, 3] > 8)
    return rgba, [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def generate_missing(telemetry):
    from lov_anim.director import unload_gemma
    from scripts.run_char_anim_benchmark import _build_wan_workflow

    runtime = OUT / "comfy_runtime"
    for name in ["input", "output", "temp", "user", "custom_nodes"]:
        (runtime / name).mkdir(parents=True, exist_ok=True)
    node = runtime / "custom_nodes/ComfyUI-GGUF"
    if not node.exists():
        node.symlink_to(COMFY / "custom_nodes/ComfyUI-GGUF", target_is_directory=True)
    unload_gemma()
    log = (OUT / "comfy.log").open("a")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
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
            "8197",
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
    results = []
    try:
        for _ in range(90):
            try:
                urllib.request.urlopen("http://127.0.0.1:8197/system_stats", timeout=2).read()
                break
            except OSError:
                if proc.poll() is not None:
                    raise RuntimeError("Isolated Comfy failed; see comfy.log")
                time.sleep(1)
        else:
            raise TimeoutError("Comfy startup")
        obj, _ = isolate_object()
        jump = np.load(OUT / "segments/jump.npz")["rgb"][0].copy()
        # Generic condition-plate composition, never manual pose or frame editing.
        a = obj[:, :, 3:4].astype(np.float32) / 255
        end_setdown = (jump * (1 - a) + obj[:, :, :3] * a).astype(np.uint8)
        Image.fromarray(end_setdown).save(runtime / "input/setdown_end.png")
        for order, (key, spec) in enumerate(MISSING.items()):
            dest = OUT / "segments" / f"{key}.npz"
            if dest.exists():
                continue
            if key == "carry":
                start = np.load(OUT / "segments/pickup.npz")["rgb"][-1]
            elif key == "pivot":
                start = np.load(OUT / "segments/carry.npz")["rgb"][-1]
            elif key == "setdown":
                start = np.load(OUT / "segments/pivot.npz")["rgb"][-1]
            else:
                start = np.load(OUT / "segments/emotion.npz")["rgb"][-1]
            Image.fromarray(start).save(runtime / f"input/{key}_start.png")
            prefix = f"p03_{key}_v001"
            prompt = (
                "2D hand-painted gouache cartoon animation of the exact same badger character in the reference, "
                "wearing the same worn brown gardener apron, identical warm ink outlines and proportions. "
                + spec["action"]
                + " Plain warm cream studio background with a flat beige floor. Full body always visible; locked fixed camera, "
                "no camera movement, no text, no extra objects, no fades or cuts."
            )
            workflow = _build_wan_workflow(
                f"{key}_start.png",
                prompt,
                832,
                480,
                spec["frames"],
                2300 + order,
                prefix,
                end_name="setdown_end.png" if key == "setdown" else None,
            )
            (OUT / f"{key}_workflow.json").write_text(json.dumps(workflow, indent=2))
            telemetry.stage = f"diffusion_{key}"
            t0 = time.perf_counter()
            req = urllib.request.Request(
                "http://127.0.0.1:8197/prompt",
                data=json.dumps({"prompt": workflow}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                pid = json.loads(response.read())["prompt_id"]
            for _ in range(300):
                with urllib.request.urlopen(f"http://127.0.0.1:8197/history/{pid}", timeout=10) as response:
                    history = json.loads(response.read())
                if pid in history:
                    if history[pid].get("status", {}).get("status_str") == "error":
                        raise RuntimeError(str(history[pid]["status"]))
                    break
                time.sleep(1)
            else:
                raise TimeoutError(f"Wan {key}")
            images = sorted((runtime / "output").glob(f"{prefix}_*.png"))
            if len(images) != spec["frames"]:
                raise ValueError("Unexpected generated frame count")
            rgb = np.array([np.array(Image.open(p).convert("RGB")) for p in images])
            np.savez(OUT / f"{key}_rgb.npz", rgb=rgb)
            movie = OUT / f"{key}_native16.mp4"
            command(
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
                    runtime / f"output/{prefix}_*.png",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    movie,
                ]
            )
            results.append(
                {"key": key, "frames": len(rgb), "wall_s": time.perf_counter() - t0, "prompt_id": pid}
            )
            (OUT / "generation_times.json").write_text(json.dumps(results, indent=2))
            # Release diffusion before segmentation; restart only when another new clip is needed.
            request = urllib.request.Request(
                "http://127.0.0.1:8197/free",
                data=b'{"unload_models":true,"free_memory":true}',
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(request, timeout=30).read()
            telemetry.stage = f"segmentation_{key}"
            segment([{"key": key, "source": str(movie), "npz": str(dest)}])
            print(
                f"[P03] generated {key}: {spec['frames']} frames in {results[-1]['wall_s']:.2f}s", flush=True
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.worker:
        segment_worker(args.worker)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with Telemetry() as t:
        t.stage = "segmentation_existing"
        prepare_existing()
        generate_missing(t)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))
    main()
