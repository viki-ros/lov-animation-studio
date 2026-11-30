"""Engine 6 — Music Engine (Original Story-Driven Orchestral/Whimsical Cartoon Scoring).

Zero hardcoding:
  - Composes original multi-layered stereo 48kHz cartoon scores from a Gemma-authored musical
    brief (key, scale/mode, tempo, mood, character motifs, and frame-synced accent hits).
  - Synthesizes warm acoustic-style instrumentation: celesta/glockenspiel lead, Karplus-Strong
    plucked harp/pizzicato arpeggios, warm woodwind/flute counter-motif, soft upright cello/bass
    foundation, and synchronized musical swells/glissandos through a warm stereo hall reverb.
"""

from __future__ import annotations

import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt

SR = 48000

NOTE_BASE_HZ = {
    "C": 261.63, "C#": 277.18, "Db": 277.18, "D": 293.66, "Eb": 311.13,
    "E": 329.63, "F": 349.23, "F#": 369.99, "G": 392.00, "Ab": 415.30,
    "A": 440.00, "Bb": 466.16, "B": 493.88,
}

SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11, 12, 14, 16],
    "lydian": [0, 2, 4, 6, 7, 9, 11, 12, 14, 16],
    "pentatonic": [0, 2, 4, 7, 9, 12, 14, 16, 19, 21],
    "waltz_major": [0, 2, 4, 5, 7, 9, 11, 12, 14, 16],
    "gentle_minor": [0, 2, 3, 5, 7, 8, 10, 12, 14, 15],
}


@dataclass
class MusicScoreResult:
    wav_path: str
    duration_s: float
    key: str
    mode: str
    tempo_bpm: float
    num_accents: int
    rms_db: float
    peak_db: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _degree_to_hz(root_hz: float, scale: list[int], degree: int, octave_shift: int = 0) -> float:
    idx = degree % len(scale)
    oct_extra = degree // len(scale) + octave_shift
    semi = scale[idx] + 12 * oct_extra
    return root_hz * (2.0 ** (semi / 12.0))


def _synth_celesta(freq: float, dur_s: float, vel: float = 0.6) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n, dtype=np.float32) / SR
    env = (1.0 - np.exp(-t * 140.0)) * np.exp(-t * (2.8 + 0.002 * freq))
    sig = (
        1.00 * np.sin(2 * np.pi * freq * t)
        + 0.32 * np.sin(2 * np.pi * freq * 2.0 * t) * np.exp(-t * 6.0)
        + 0.14 * np.sin(2 * np.pi * freq * 3.0 * t) * np.exp(-t * 11.0)
        + 0.06 * np.sin(2 * np.pi * freq * 5.0 * t) * np.exp(-t * 18.0)
    )
    return (sig * env * vel * 0.35).astype(np.float32)


def _synth_plucked_harp(freq: float, dur_s: float, vel: float = 0.5) -> np.ndarray:
    """Karplus-Strong physical-modeling plucked string for lush storybook harp/pizzicato."""
    n = max(1, int(dur_s * SR))
    period = max(8, int(round(SR / max(45.0, freq))))
    rng = np.random.default_rng(int(freq * 100) % 99991)
    buf = rng.uniform(-1.0, 1.0, period).astype(np.float32)
    # Soften initial pluck burst for warm nylon/harp tone
    buf = np.convolve(buf, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
    out = np.zeros(n, dtype=np.float32)
    decay = 0.9965
    for i in range(n):
        idx = i % period
        val = buf[idx]
        out[i] = val
        buf[idx] = decay * 0.5 * (val + buf[(idx + 1) % period])
    t = np.arange(n, dtype=np.float32) / SR
    fade = np.minimum(1.0, t / 0.008) * np.minimum(1.0, (dur_s - t) / 0.04)
    return (out * np.clip(fade, 0.0, 1.0) * vel * 0.32).astype(np.float32)


def _synth_warm_flute(freq: float, dur_s: float, vel: float = 0.45) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n, dtype=np.float32) / SR
    vib = 1.0 + 0.005 * np.sin(2 * np.pi * 5.2 * t)
    phase = 2 * np.pi * np.cumsum(freq * vib) / SR
    env = np.minimum(1.0, t / 0.09) * np.minimum(1.0, (dur_s - t) / 0.14)
    sig = 0.85 * np.sin(phase) + 0.18 * np.sin(2 * phase) + 0.05 * np.sin(3 * phase)
    return (sig * np.clip(env, 0.0, 1.0) * vel * 0.26).astype(np.float32)


def _synth_warm_bass(freq: float, dur_s: float, vel: float = 0.5) -> np.ndarray:
    n = max(1, int(dur_s * SR))
    t = np.arange(n, dtype=np.float32) / SR
    env = np.minimum(1.0, t / 0.06) * np.exp(-t * 1.4)
    sig = 0.85 * np.sin(2 * np.pi * freq * t) + 0.28 * np.sin(2 * np.pi * freq * 2.0 * t)
    return (sig * env * vel * 0.34).astype(np.float32)


def _add_stereo(stereo: np.ndarray, mono: np.ndarray, start_s: float, pan: float = 0.0) -> None:
    i0 = int(round(start_s * SR))
    if i0 < 0 or i0 >= stereo.shape[0]:
        return
    i1 = min(stereo.shape[0], i0 + len(mono))
    seg = mono[: i1 - i0]
    p = float(np.clip(pan, -1.0, 1.0))
    l_gain = np.sqrt(0.5 * (1.0 - p))
    r_gain = np.sqrt(0.5 * (1.0 + p))
    stereo[i0:i1, 0] += seg * l_gain
    stereo[i0:i1, 1] += seg * r_gain


def _apply_warm_hall_reverb(stereo: np.ndarray, wet: float = 0.24) -> np.ndarray:
    """Lightweight stereo multi-tap warm concert-hall reverb."""
    out = stereo.copy()
    taps_l = [(0.029, 0.34), (0.053, 0.24), (0.089, 0.16), (0.142, 0.10)]
    taps_r = [(0.037, 0.34), (0.067, 0.24), (0.107, 0.16), (0.163, 0.10)]
    rev = np.zeros_like(stereo)
    for d_s, g in taps_l:
        d = int(d_s * SR)
        if d < len(stereo):
            rev[d:, 0] += stereo[:-d, 0] * g + stereo[:-d, 1] * (g * 0.35)
    for d_s, g in taps_r:
        d = int(d_s * SR)
        if d < len(stereo):
            rev[d:, 1] += stereo[:-d, 1] * g + stereo[:-d, 0] * (g * 0.35)
    b, a = butter(2, 4200.0 / (SR * 0.5), btype="lowpass")
    rev[:, 0] = filtfilt(b, a, rev[:, 0])
    rev[:, 1] = filtfilt(b, a, rev[:, 1])
    out = out * (1.0 - wet) + rev * wet
    return out


def compose_original_score(
    out_wav: Path,
    duration_s: float = 14.0,
    key: str = "F",
    mode: str = "lydian",
    tempo_bpm: float = 104.0,
    motif_a: list[int] | None = None,
    motif_b: list[int] | None = None,
    accents: list[dict[str, Any]] | None = None,
) -> MusicScoreResult:
    """Composes and renders a lush original stereo cartoon score synced to story beats."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration_s * SR))
    stereo = np.zeros((n_samples, 2), dtype=np.float32)

    root_hz = NOTE_BASE_HZ.get(str(key).strip(), 349.23)
    scale = SCALES.get(str(mode).strip().lower(), SCALES["lydian"])
    bpm = float(np.clip(tempo_bpm, 76.0, 148.0))
    beat_s = 60.0 / bpm

    m_a = [int(x) for x in (motif_a or [0, 2, 4, 7, 6, 4, 2, 4])]
    m_b = [int(x) for x in (motif_b or [4, 5, 7, 9, 7, 4, 2, 0])]
    chords = [[0, 2, 4], [3, 5, 7], [4, 6, 8], [0, 2, 4]]

    t = 0.0
    beat_idx = 0
    while t < duration_s - 0.25:
        bar = beat_idx // 4
        beat_in_bar = beat_idx % 4
        chord = chords[bar % len(chords)]

        # 1. Warm bass foundation on beats 0 and 2
        if beat_in_bar in (0, 2):
            deg = chord[0] if beat_in_bar == 0 else chord[2]
            hz = _degree_to_hz(root_hz, scale, deg, octave_shift=-2)
            _add_stereo(stereo, _synth_warm_bass(hz, beat_s * 1.9, vel=0.52), t, pan=-0.12)

        # 2. Flowing Karplus-Strong harp arpeggio every half-beat
        for sub in (0, 1):
            sub_t = t + sub * (beat_s * 0.5)
            if sub_t >= duration_s - 0.2:
                break
            arp_deg = chord[(beat_in_bar * 2 + sub) % len(chord)]
            hz = _degree_to_hz(root_hz, scale, arp_deg, octave_shift=0)
            _add_stereo(stereo, _synth_plucked_harp(hz, beat_s * 1.4, vel=0.38), sub_t, pan=0.28)

        # 3. Celesta melody motif A (first half) & warm flute counter-motif B (second half)
        if t < duration_s * 0.55:
            deg = m_a[beat_idx % len(m_a)]
            hz = _degree_to_hz(root_hz, scale, deg, octave_shift=1)
            _add_stereo(stereo, _synth_celesta(hz, beat_s * 1.35, vel=0.50), t, pan=-0.22)
        else:
            deg = m_b[beat_idx % len(m_b)]
            hz = _degree_to_hz(root_hz, scale, deg, octave_shift=1)
            _add_stereo(stereo, _synth_warm_flute(hz, beat_s * 1.45, vel=0.48), t, pan=0.18)
            if beat_in_bar in (0, 2):
                _add_stereo(stereo, _synth_celesta(hz, beat_s * 1.2, vel=0.32), t, pan=-0.26)

        t += beat_s
        beat_idx += 1

    # 4. Synchronized musical accents (shimmering harp glissandos / playful stingers on story beats!)
    acc_list = accents or []
    for acc in acc_list:
        at = float(acc.get("t", 0.0))
        kind = str(acc.get("kind", "sparkle_gliss")).lower()
        if at < 0.0 or at >= duration_s - 0.15:
            continue
        if kind == "comedic_pop":
            for k, deg in enumerate([4, 7, 9]):
                hz = _degree_to_hz(root_hz, scale, deg, octave_shift=1)
                _add_stereo(stereo, _synth_celesta(hz, 0.35, vel=0.72), at + k * 0.06, pan=-0.15 + k * 0.15)
        else:
            # Ascending magical harp + celesta glissando swell
            for k, deg in enumerate([0, 2, 4, 6, 7, 9, 11]):
                hz = _degree_to_hz(root_hz, scale, deg, octave_shift=1)
                _add_stereo(stereo, _synth_plucked_harp(hz, 0.9, vel=0.45), at + k * 0.045, pan=-0.35 + k * 0.12)
                _add_stereo(stereo, _synth_celesta(hz, 0.7, vel=0.38), at + k * 0.045, pan=0.35 - k * 0.12)

    # Smooth fade-in (0.4s) & gentle warm finale fade-out (1.2s)
    fi = min(int(0.4 * SR), n_samples)
    fo = min(int(1.2 * SR), n_samples)
    stereo[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    stereo[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    stereo = _apply_warm_hall_reverb(stereo, wet=0.26)
    peak = float(np.max(np.abs(stereo))) + 1e-6
    stereo = np.tanh(stereo / max(peak, 0.65) * 0.82) * 0.85

    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    rms = float(np.sqrt(np.mean(stereo ** 2))) + 1e-9
    pk = float(np.max(np.abs(stereo))) + 1e-9
    return MusicScoreResult(
        wav_path=str(out_wav),
        duration_s=round(duration_s, 2),
        key=key,
        mode=mode,
        tempo_bpm=bpm,
        num_accents=len(acc_list),
        rms_db=round(20.0 * np.log10(rms), 1),
        peak_db=round(20.0 * np.log10(pk), 1),
    )
