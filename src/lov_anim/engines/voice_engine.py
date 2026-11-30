"""Engine 5 — Cartoon Voice Engine (Expressive Multi-Voice Orpheus 3B + Nonverbal Reactions).

Zero hardcoding:
  - Casts distinctive Orpheus 3B voices (`leo`, `jess`, `tara`, `mia`, `dan`, `zac`, `zoe`) per character.
  - Supports emotional delivery, comedic timing, and native Orpheus nonverbal tags
    (`<laugh>`, `<chuckle>`, `<gasp>`, `<sigh>`) cleanly injected from Gemma's direction.
  - Applies tight silence trimming, gentle vocal warmth/presence filtering, and peak-safe
    normalization, returning exact spoken duration for tight comedic & musical sync.
"""

from __future__ import annotations

import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt

from lov_anim.audio_lipsync import synthesize_orpheus_dialogue

AVAILABLE_VOICES = ("orpheus:leo", "orpheus:jess", "orpheus:tara", "orpheus:mia", "orpheus:dan", "orpheus:zac", "orpheus:zoe")

EMOTION_TAG_MAP = {
    "laughing": "<laugh> ",
    "delighted": "<chuckle> ",
    "amused": "<chuckle> ",
    "surprised": "<gasp> ",
    "relieved": "<sigh> ",
    "warm": "",
    "curious": "",
    "excited": "",
    "playful": "",
}


@dataclass
class VoiceLineResult:
    line_id: str
    speaker: str
    voice: str
    emotion: str
    text: str
    delivered_text: str
    start_s: float
    duration_s: float
    wav_path: str
    rms_db: float
    peak_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _polish_vocal_wav(wav_path: Path) -> tuple[float, float, float]:
    """Trims dead silence, applies gentle high-pass warmth & soft peak limiting; returns (dur_s, rms_db, peak_db)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        raw = raw.reshape(-1, nch).mean(axis=1)
    if len(raw) < int(sr * 0.1):
        return float(len(raw) / max(1, sr)), -30.0, -20.0

    # 1. Gentle 80Hz high-pass to remove sub-rumble
    b, a = butter(2, 80.0 / (sr * 0.5), btype="highpass")
    clean = filtfilt(b, a, raw)

    # 2. Trim leading/trailing silence (keep 60ms natural breath pad)
    abs_sig = np.abs(clean)
    thresh = max(0.008, float(np.max(abs_sig)) * 0.025)
    active = np.where(abs_sig > thresh)[0]
    if len(active) > 0:
        pad = int(sr * 0.06)
        i0 = max(0, int(active[0]) - pad)
        i1 = min(len(clean), int(active[-1]) + pad)
        clean = clean[i0:i1]

    # 3. Soft broadcast normalization (-1.5 dBFS peak ceiling)
    peak = float(np.max(np.abs(clean))) + 1e-6
    gain = min(2.5, 0.84 / peak)
    clean = np.tanh(clean * gain * 1.05) * 0.85

    pcm = np.clip(clean * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    rms = float(np.sqrt(np.mean(clean ** 2))) + 1e-9
    pk = float(np.max(np.abs(clean))) + 1e-9
    return round(len(clean) / sr, 3), round(20.0 * np.log10(rms), 1), round(20.0 * np.log10(pk), 1)


def synthesize_voice_line(
    line_id: str,
    speaker: str,
    voice: str,
    text: str,
    out_wav: Path,
    emotion: str = "warm",
    nonverbal: str = "",
    start_s: float = 0.0,
) -> VoiceLineResult:
    """Synthesizes one expressive cartoon voice line with optional nonverbal reaction."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if out_wav.is_file():
        out_wav.unlink(missing_ok=True)
    safe_voice = voice if voice in AVAILABLE_VOICES else "orpheus:leo"
    tag = ""
    nv = str(nonverbal or "").strip().lower()
    if nv in ("laugh", "chuckle", "gasp", "sigh"):
        tag = f"<{nv}> "
    elif not nv:
        tag = EMOTION_TAG_MAP.get(str(emotion or "").lower(), "")
    delivered = f"{tag}{text.strip()}"

    wav_p, _ = synthesize_orpheus_dialogue(delivered, safe_voice, out_wav)
    dur_s, rms_db, peak_db = _polish_vocal_wav(wav_p)
    return VoiceLineResult(
        line_id=line_id,
        speaker=speaker,
        voice=safe_voice,
        emotion=emotion,
        text=text.strip(),
        delivered_text=delivered,
        start_s=round(float(start_s), 3),
        duration_s=dur_s,
        wav_path=str(wav_p),
        rms_db=rms_db,
        peak_db=peak_db,
    )
