#!/usr/bin/env python3
"""Generate a realistic 44.1 kHz 16-bit stereo latex balloon pop WAV asset."""

from pathlib import Path
import wave
import numpy as np


SAMPLE_RATE = 44100
DURATION_SEC = 0.42
OUTPUT_PATH = Path(__file__).resolve().parents[2] / "app/src/main/assets/audio/balloon_pop.wav"


def one_pole_lowpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = dt / (rc + dt)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += alpha * (x[i] - acc)
        y[i] = acc
    return y


def one_pole_highpass(x: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    return x - one_pole_lowpass(x, cutoff_hz, sr)


def synthesize_balloon_pop() -> np.ndarray:
    rng = np.random.default_rng(20261224)
    n = int(SAMPLE_RATE * DURATION_SEC)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Tiny 0.25 ms lead-in so sample 0 is strictly 0 while feeling instantaneous
    onset_sec = 0.00025
    tau = np.maximum(t - onset_sec, 0.0)
    active = (t >= onset_sec).astype(np.float64)
    lead_env = np.clip((t - onset_sec) / 0.00035, 0.0, 1.0)

    # 1. Friedlander / N-wave pressure shockwave (signature acoustic impulse of a balloon burst)
    t_pos = 0.0014
    friedlander = (1.0 - tau / t_pos) * np.exp(-tau / 0.0022) * active * lead_env
    shockwave = 1.15 * friedlander

    # 2. Cavity air pressure thump (rapid downward Helmholtz pitch sweep 295 Hz -> 68 Hz)
    freq_inst = 68.0 + 227.0 * np.exp(-tau / 0.0065)
    phase = 2.0 * np.pi * np.cumsum(freq_inst) / SAMPLE_RATE
    thump_env = np.exp(-tau / 0.0155) * lead_env
    thump = 0.72 * np.sin(phase) * thump_env

    # 3. Supersonic latex rupture crack (broadband noise burst with fast + medium decay)
    white = rng.standard_normal(n)
    crack_band = one_pole_highpass(one_pole_lowpass(white, 9200.0, SAMPLE_RATE), 420.0, SAMPLE_RATE)
    crack_env = (0.85 * np.exp(-tau / 0.0038) + 0.35 * np.exp(-tau / 0.0145)) * lead_env
    crack = 1.25 * crack_band * crack_env

    # 4. Rubber membrane snap flutter (tight mid-high resonant pop character)
    snap_noise = rng.standard_normal(n)
    snap_band = one_pole_highpass(one_pole_lowpass(snap_noise, 3400.0, SAMPLE_RATE), 1150.0, SAMPLE_RATE)
    snap_env = np.exp(-tau / 0.0075) * lead_env
    snap = 0.58 * snap_band * snap_env

    # Combine dry pop source and apply gentle analog-style soft saturation
    dry_raw = shockwave + thump + crack + snap
    dry = np.tanh(dry_raw * 1.15)

    # 5. Realistic living-room stereo early reflections + short warm indoor decay tail
    left = dry.copy()
    right = dry.copy()

    # Discrete stereo early reflections (delay_ms, gain_L, gain_R)
    early_taps = [
        (6.8, 0.24, 0.17),
        (11.4, -0.15, 0.22),
        (17.9, 0.16, -0.13),
        (24.5, -0.11, -0.14),
        (33.2, 0.10, 0.08),
        (44.1, -0.07, 0.09),
        (58.0, 0.05, -0.06),
    ]
    damped_dry = one_pole_lowpass(dry, 3600.0, SAMPLE_RATE)
    for delay_ms, g_l, g_r in early_taps:
        d = int(delay_ms * 0.001 * SAMPLE_RATE)
        if d < n:
            left[d:] += damped_dry[: n - d] * g_l
            right[d:] += damped_dry[: n - d] * g_r

    # Short diffuse room tail (low-passed decorrelated noise triggered after the initial transient)
    tail_onset = np.clip((t - 0.006) / 0.012, 0.0, 1.0)
    tail_decay = np.exp(-np.maximum(t - 0.006, 0.0) / 0.075)
    tail_l = one_pole_highpass(one_pole_lowpass(rng.standard_normal(n), 2600.0, SAMPLE_RATE), 180.0, SAMPLE_RATE)
    tail_r = one_pole_highpass(one_pole_lowpass(rng.standard_normal(n), 2600.0, SAMPLE_RATE), 180.0, SAMPLE_RATE)
    left += 0.14 * tail_l * tail_onset * tail_decay
    right += 0.14 * tail_r * tail_onset * tail_decay

    # Smooth fade-out over the last 45 ms so ending samples hit exact zero
    fade_samples = int(0.045 * SAMPLE_RATE)
    fade_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_samples)))
    left[-fade_samples:] *= fade_out
    right[-fade_samples:] *= fade_out

    # Ensure exact zero at very first and very last samples
    left[0] = 0.0
    right[0] = 0.0
    left[-1] = 0.0
    right[-1] = 0.0

    # Normalize stereo pair to 0.88 peak (punchy, zero clipping)
    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0.0:
        stereo = stereo * (0.88 / peak)

    return stereo


def write_stereo_wav(path: Path, stereo: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(np.round(stereo * 32767.0), -32766, 32766).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


if __name__ == "__main__":
    audio = synthesize_balloon_pop()
    write_stereo_wav(OUTPUT_PATH, audio, SAMPLE_RATE)
    peak = float(np.max(np.abs(audio)))
    print(f"Wrote {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size} bytes, peak={peak:.3f})")
