"""Isolated benchmark locations; no production engine imports this configuration."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/2026-11-28_P05_v001"
BASE = ROOT / "benchmarks/2026-11-28_P03_v001"
P04 = ROOT / "benchmarks/2026-11-28_P04_v001"
DATA = ROOT.parent / "output"
GPU_PY = ROOT.parent / "yt_autopilot/.studio_ai_venv/bin/python"
COMFY = ROOT.parent / "yt_autopilot/ComfyUI"
PREFIX = "2026-11-28_LOV_P05_v001"
