"""Includes separate Ollama server RSS because that daemon is not a client descendant."""

import os
import subprocess
import time

from scripts.experiments.resource_monitor import ResourceMonitor


class StageMonitor(ResourceMonitor):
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
                raw = subprocess.check_output(["ps", "-eo", "pid,ppid,rss,args", "--no-headers"], text=True)
                processes = [line.split(maxsplit=3) for line in raw.splitlines()]
                tree = [(int(p), int(parent), int(rss), args) for p, parent, rss, args in processes]
                pids = {os.getpid()}
                for _ in range(8):
                    pids |= {pid for pid, parent, rss, args in tree if parent in pids}
                self.samples.append(
                    {
                        "elapsed_s": time.perf_counter() - self.start,
                        "stage": self.stage,
                        "whole_device_vram_mib": gpu,
                        "process_tree_rss_kib": sum(rss for pid, parent, rss, args in tree if pid in pids),
                        "external_ollama_model_rss_kib": sum(
                            rss
                            for pid, parent, rss, args in tree
                            if "ollama/llama-server" in args or "/ollama runner" in args
                        ),
                    }
                )
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
            self.stop.wait(0.5)
