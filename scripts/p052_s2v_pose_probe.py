"""One installed-checkpoint 2D pose-conditioning probe; no audio or lip sync.

Unreviewed arbitrary cartoon skeleton is out-of-distribution, not proven OpenPose control.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image

from lov_anim.director import unload_gemma
from lov_anim.wan22_backend import COMFY_DIR, STUDIO_PYTHON, T5_CLIP_NAME, VAE_NAME
from scripts.experiments.p051.monitor import StageMonitor
from scripts.p052_asset_annotations import OUT
from scripts.p052_compile_assets import compile_asset
from scripts.run_p052_control_tests import pose_layers


def request(url, data=None):
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode() if data is not None else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main():
    start = time.perf_counter()
    tag = "lov_p052_pose_v001"
    folder = OUT / "s2v_pose_probe"
    folder.mkdir(exist_ok=True)
    canonical, parts, spec = compile_asset("barnaby")
    inputs = COMFY_DIR / "input" / tag
    inputs.mkdir(exist_ok=True)
    reference = Image.new("RGBA", (512, 512), "#ddd9cc")
    reference.alpha_composite(Image.fromarray(canonical))
    reference.convert("RGB").save(inputs / "reference.png")
    workflow = {
        "1": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": T5_CLIP_NAME, "type": "wan", "device": "cpu"},
        },
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_NAME}},
        "3": {"class_type": "LoadImage", "inputs": {"image": tag + "/reference.png"}},
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["1", 0],
                "text": "One original painted cartoon badger wearing an apron performs the exact controlled arm gesture in the pose video. Preserve character anatomy, proportions, painted texture and planted feet. Static camera, neutral background.",
            },
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "clip": ["1", 0],
                "text": "extra character, human, props, anatomy corruption, text, 3D render, camera cuts",
            },
        },
        "10": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-S2V-14B-Q4_K_M.gguf"}},
        "11": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["10", 0], "shift": 8.0}},
        "12": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["11", 0],
                "seed": 2101,
                "steps": 8,
                "cfg": 3.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "positive": ["9", 0],
                "negative": ["9", 1],
                "latent_image": ["9", 2],
                "denoise": 1.0,
            },
        },
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["2", 0]}},
        "14": {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": tag}},
    }
    last = None
    for i in range(49):
        t = i / 16
        targets, _socket, _ = pose_layers(parts, spec, t, "C", 0)
        points = targets["body"]
        arm = targets["reach_arm"]
        head = targets["head"][0]
        canvas = np.zeros((512, 512, 3), np.uint8)
        for a, b, color in [
            (points[0], points[2], (255, 80, 0)),
            (points[1], points[2], (0, 180, 255)),
            (points[2], points[3], (255, 0, 150)),
            (points[3], head, (60, 255, 60)),
            (arm[0], arm[1], (255, 255, 0)),
            (arm[1], arm[2], (0, 255, 255)),
        ]:
            cv2.line(canvas, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), color, 4)
        Image.fromarray(canvas).save(inputs / f"pose_{i:03}.png")
        Image.fromarray(canvas).save(folder / f"pose_{i:03}.png")
        key = str(100 + i)
        workflow[key] = {"class_type": "LoadImage", "inputs": {"image": tag + f"/pose_{i:03}.png"}}
        if last is None:
            last = [key, 0]
        else:
            batch = str(200 + i)
            workflow[batch] = {"class_type": "ImageBatch", "inputs": {"image1": last, "image2": [key, 0]}}
            last = [batch, 0]
    workflow["9"] = {
        "class_type": "WanSoundImageToVideo",
        "inputs": {
            "positive": ["4", 0],
            "negative": ["5", 0],
            "vae": ["2", 0],
            "width": 512,
            "height": 512,
            "length": 49,
            "batch_size": 1,
            "ref_image": ["3", 0],
            "control_video": last,
        },
    }
    (folder / "workflow.json").write_text(json.dumps(workflow, indent=2))
    status = {
        "fixed_seed": 2101,
        "steps": 8,
        "cfg": 3.0,
        "fps": 16,
        "frames": 49,
        "audio": False,
        "lip_sync": False,
        "downloads": 0,
        "skeleton_schema": "arbitrary annotated2D graph, not certified training-pose encoding",
        "human_approval": False,
    }
    log = (folder / "comfy.log").open("w")
    proc = None
    try:
        unload_gemma()
        memory = float(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
            ).splitlines()[0]
        )
        status["preflight_whole_device_vram_mib"] = memory
        if memory > 4096:
            raise RuntimeError(
                "Shared GPU occupied after unload; do not interfere or start diffusion. Retry only after review and exclusive scheduling."
            )
        with StageMonitor(folder / "resources.json") as monitor:
            monitor.stage = "installed_s2v_pose_probe"
            proc = subprocess.Popen(
                [
                    str(STUDIO_PYTHON),
                    "main.py",
                    "--listen",
                    "127.0.0.1",
                    "--port",
                    "8197",
                    "--disable-auto-launch",
                ],
                cwd=COMFY_DIR,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 90
            while True:
                try:
                    request("http://127.0.0.1:8197/system_stats")
                    break
                except (OSError, ValueError):
                    if time.monotonic() > deadline:
                        raise RuntimeError("Comfy start timeout")
                    time.sleep(1)
            pid = request("http://127.0.0.1:8197/prompt", {"prompt": workflow})["prompt_id"]
            status["prompt_id"] = pid
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                h = request("http://127.0.0.1:8197/history/" + pid)
                if pid in h:
                    (folder / "history.json").write_text(json.dumps(h, indent=2))
                    entry = h[pid]
                    if entry.get("status", {}).get("status_str") == "error":
                        raise RuntimeError(str(entry.get("status")))
                    images = []
                    for output in entry.get("outputs", {}).values():
                        images += output.get("images", [])
                    for i, item in enumerate(images):
                        shutil.copy2(
                            COMFY_DIR / "output" / item.get("subfolder", "") / item["filename"],
                            folder / f"output_{i:03}.png",
                        )
                    status["status"] = "rendered_unreviewed"
                    status["output_frames"] = len(images)
                    break
                time.sleep(2)
            else:
                raise RuntimeError("Fixed probe time budget exceeded")
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        status.update(status="failed", error=str(error))
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.close()
        status["wall_s"] = time.perf_counter() - start
        (folder / "RESULT.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    main()
