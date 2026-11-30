"""Real Local Orpheus 3B Dialogue Synthesis, Preston Blair Viseme Extraction, and FFmpeg Audio Muxing."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from lov_anim.director import unload_gemma
from lov_anim.schemas import VisemeCue

YTA_ROOT = Path("/home/viki/.gemini/antigravity/scratch/yt_autopilot")
ORPHEUS_PYTHON = YTA_ROOT / ".qwen_tts_venv" / "bin" / "python"
ORPHEUS_WORKER = YTA_ROOT / "scripts" / "orpheus_worker.py"


def synthesize_orpheus_dialogue(text: str, voice: str, out_wav: Path) -> tuple[Path, float]:
    """Synthesizes expressive character dialogue using local Orpheus 3B + SNAC."""
    out_wav = Path(out_wav).resolve()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.is_file() and out_wav.stat().st_size > 10_000:
        return out_wav, _wav_duration(out_wav)

    unload_gemma()
    voice_name = voice.split(":")[-1].strip().lower() or "jess"
    req_json = out_wav.with_suffix(".orpheus_jobs.json")
    res_json = out_wav.with_suffix(".orpheus_res.json")
    req_json.write_text(
        json.dumps(
            {
                "voice": voice_name,
                "out_dir": str(out_wav.parent),
                "jobs": [{"beat_id": 1, "text": text, "voice": voice_name}],
            }
        ),
        encoding="utf-8",
    )
    subprocess.run(
        [str(ORPHEUS_PYTHON), str(ORPHEUS_WORKER), "--jobs", str(req_json), "--result", str(res_json)],
        cwd=str(YTA_ROOT),
        check=True,
    )
    res_data = json.loads(res_json.read_text(encoding="utf-8"))
    gen_wav = Path(res_data["1"]["wav_path"])
    if gen_wav != out_wav:
        gen_wav.replace(out_wav)
    return out_wav, _wav_duration(out_wav)


def _wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.getnframes() / max(1, wf.getframerate())


def extract_visemes_from_wav(wav_path: Path, offset_s: float = 0.0) -> list[VisemeCue]:
    """Deterministic Preston Blair A-H + X viseme extractor from real WAV energy & spectral centroid."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)

    win = max(1, int(sr * 0.055))  # 55ms syllable-rate windows
    n_win = max(1, len(samples) // win)
    rms_vals = []
    for i in range(n_win):
        seg = samples[i * win : (i + 1) * win]
        rms_vals.append(float(np.sqrt(np.mean(seg * seg) + 1e-10)))
    peak = max(rms_vals) if rms_vals else 1.0
    if peak < 1e-4:
        return []

    cues: list[VisemeCue] = []
    for i in range(n_win):
        seg = samples[i * win : (i + 1) * win]
        rel = rms_vals[i] / peak
        t0 = round(offset_s + i * (win / sr), 3)
        t1 = round(offset_s + (i + 1) * (win / sr), 3)
        if rel < 0.09:
            v = "X"
        else:
            # Zero-crossing rate approximates high-frequency fricatives vs open vowels
            zcr = float(np.mean(np.abs(np.diff(np.sign(seg)))) * 0.5)
            if rel > 0.62:
                v = "D"  # Wide open vowel ("ah")
            elif rel > 0.42:
                v = "C" if zcr < 0.14 else "E"
            elif zcr > 0.22:
                v = "F"  # Fricative ("f/v/s")
            elif rel > 0.22:
                v = "B"
            else:
                v = "A"
        if cues and cues[-1].viseme == v:
            cues[-1].end_s = t1
        else:
            cues.append(VisemeCue(start_s=t0, end_s=t1, viseme=v))  # type: ignore[arg-type]
    return cues


def mux_dialogue_and_ambience(
    video_mp4: Path,
    dialogue_tracks: list[tuple[Path, float]],
    out_mp4: Path,
    total_dur_s: float,
) -> Path:
    """Muxes character Orpheus dialogue WAVs at exact timestamps + warm ambient bed into final MP4."""
    out_mp4 = Path(out_mp4).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-i", str(video_mp4)]
    # Gentle synthesized warm forest/twilight breeze bed (low-passed pink noise @ -30 dB)
    cmd.extend(["-f", "lavfi", "-t", f"{total_dur_s:.2f}", "-i", "anoisesrc=color=pink:amplitude=0.018:sample_rate=48000"])
    filter_parts = ["[1:a]lowpass=f=420,highpass=f=80,volume=0.55[amb]"]
    mix_inputs = ["[amb]"]
    for idx, (wav_p, start_s) in enumerate(dialogue_tracks, start=2):
        cmd.extend(["-i", str(wav_p)])
        ms = max(0, int(round(start_s * 1000)))
        filter_parts.append(f"[{idx}:a]aresample=48000,adelay={ms}|{ms},volume=1.35[d{idx}]")
        mix_inputs.append(f"[d{idx}]")

    filter_parts.append(
        f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=2:normalize=0,"
        "loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
    )
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out_mp4),
        ]
    )
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_mp4
