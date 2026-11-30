"""Sample whole-device VRAM and process-tree RSS; maxima are sampled, not instantaneous."""

import json
import os
import subprocess
import threading
import time
from pathlib import Path


class ResourceMonitor:
    def __init__(self, output):
        self.output = Path(output)
        self.stage = "startup"
        self.samples = []
        self.stop = threading.Event()
        self.start = time.perf_counter()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            try:
                gpu = float(
                    subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        text=True,
                        timeout=3,
                    ).splitlines()[0]
                )
                raw = subprocess.check_output(["ps", "-eo", "pid,ppid,rss", "--no-headers"], text=True)
                tree = [tuple(map(int, line.split())) for line in raw.splitlines()]
                pids = {os.getpid()}
                for _ in range(8):
                    pids |= {pid for pid, parent, rss in tree if parent in pids}
                rss = sum(rss for pid, parent, rss in tree if pid in pids)
                self.samples.append(
                    {
                        "elapsed_s": time.perf_counter() - self.start,
                        "stage": self.stage,
                        "whole_device_vram_mib": gpu,
                        "process_tree_rss_kib": rss,
                    }
                )
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
            self.stop.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(5)
        self.output.write_text(json.dumps(self.samples, indent=2))
