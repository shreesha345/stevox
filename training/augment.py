"""Make one clean recording sound like many real ones: quiet, whispered, noisy, too loud, phone-like.

Every training clip is changed by one of these "conditions", then passed through the SAME level
normalizer the app uses (stevox.pipeline.normalize_level). So the model learns on exactly what the app
will feed it: after normalizing, a quiet clip is no longer quiet, but its noise floor is louder, a whisper
has no voice pitch, and a clipped clip stays distorted.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import butter, lfilter, sosfilt

from stevox.pipeline import SR, normalize_level

# condition -> share of training clips
TRAIN_MIX = {"clean": 0.22, "quiet": 0.14, "very_quiet": 0.10, "whisper": 0.20, "noisy": 0.16,
             "loud_clipped": 0.09, "phone": 0.09}
EVAL_CONDITIONS = ["clean", "quiet", "very_quiet", "whisper", "noisy", "loud_clipped"]


def _rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def set_level(x, db):
    """Scale so the clip's loudness (RMS) is `db` dB below full scale."""
    return x * (10 ** ((db - _rms_db(x)) / 20))


def _noise(n, kind, rng):
    w = rng.standard_normal(n)
    if kind == "white":
        return w
    if kind == "pink":  # 1/f noise: like fans and room hiss
        f = np.fft.rfft(w)
        f /= np.sqrt(np.maximum(np.arange(len(f)), 1))
        return np.fft.irfft(f, n)
    if kind == "hum":   # mains hum + harmonics + a little hiss
        t = np.arange(n) / SR
        base = rng.choice([50, 60])
        return sum(np.sin(2 * np.pi * base * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 6)) + 0.1 * w
    raise ValueError(kind)


def add_noise_at(x, noise_db, rng, kind=None):
    """Add background noise at an absolute level (dBFS), like a mic's own hiss or a room."""
    kind = kind or rng.choice(["white", "pink", "pink", "hum"])
    nz = _noise(len(x), kind, rng)
    return x + set_level(nz, noise_db)


def add_noise_snr(x, snr_db, rng):
    return add_noise_at(x, _rms_db(x) - snr_db, rng)


def whisperize(x, rng, order=18, frame=400, hop=160):
    """Turn voiced speech into a whisper: keep the mouth shape (LPC envelope), replace the voice buzz with noise."""
    x = x.astype(np.float64)
    win = np.hanning(frame)
    out = np.zeros(len(x) + frame)
    norm = np.zeros(len(x) + frame)
    for s in range(0, max(1, len(x) - frame), hop):
        seg = x[s:s + frame] * win
        r = np.correlate(seg, seg, "full")[frame - 1:frame + order]
        if r[0] < 1e-10:
            continue
        r[0] *= 1.0001
        try:
            a = solve_toeplitz(r[:order], r[1:order + 1])
        except Exception:
            continue
        err = max(r[0] - np.dot(a, r[1:order + 1]), 1e-12)
        exc = rng.standard_normal(frame) * np.sqrt(err / frame)
        y = lfilter([1.0], np.concatenate(([1.0], -a)), exc)  # all-pole filter 1 / A(z)
        if not np.all(np.isfinite(y)) or np.abs(y).max() > 1e3 * (np.abs(seg).max() + 1e-9):
            continue  # unstable frame: skip it
        out[s:s + frame] += y * win
        norm[s:s + frame] += win ** 2
    y = out[:len(x)] / np.maximum(norm[:len(x)], 1e-3)
    sos = butter(4, [250, 7000], "bandpass", fs=SR, output="sos")  # whispers have little low-frequency energy
    return sosfilt(sos, y)


def phone_band(x):
    return sosfilt(butter(4, [300, 3400], "bandpass", fs=SR, output="sos"), x)


def mic_color(x, rng):
    """Small random tone change, like different laptop / headset mics."""
    hp = butter(2, rng.uniform(60, 250), "highpass", fs=SR, output="sos")
    lp = butter(2, rng.uniform(5500, 7800), "lowpass", fs=SR, output="sos")
    return sosfilt(lp, sosfilt(hp, x))


def augment(x: np.ndarray, cond: str, rng: np.random.Generator) -> np.ndarray:
    """Return the clip as a microphone would record it under `cond` (before the app's normalizer)."""
    x = x.astype(np.float64)
    if cond != "clean" and rng.random() < 0.7:
        x = mic_color(x, rng)
    if cond == "clean":
        y = set_level(x, rng.uniform(-30, -18))
        if rng.random() < 0.5:
            y = add_noise_at(y, rng.uniform(-80, -65), rng)
    elif cond == "quiet":        # soft voice / far from the mic
        y = add_noise_at(set_level(x, rng.uniform(-46, -38)), rng.uniform(-76, -64), rng)
    elif cond == "very_quiet":   # barely audible
        y = add_noise_at(set_level(x, rng.uniform(-56, -48)), rng.uniform(-78, -68), rng)
    elif cond == "whisper":
        y = add_noise_at(set_level(whisperize(x, rng), rng.uniform(-50, -36)), rng.uniform(-78, -66), rng)
    elif cond == "noisy":
        y = add_noise_snr(set_level(x, rng.uniform(-30, -20)), rng.uniform(3, 15), rng)
    elif cond == "loud_clipped":  # shouting / mic gain too high
        y = np.clip(set_level(x, rng.uniform(-14, -6)) * rng.uniform(1.5, 4.0), -1, 1)
    elif cond == "phone":
        y = add_noise_snr(set_level(phone_band(x), rng.uniform(-34, -22)), rng.uniform(12, 25), rng)
    else:
        raise ValueError(cond)
    return np.clip(y, -1, 1).astype(np.float32)


def app_input(x: np.ndarray, cond: str, rng: np.random.Generator) -> np.ndarray:
    """What the model actually receives in the app for this condition: augment, then the app's normalizer."""
    return normalize_level(augment(x, cond, rng))


def pick_condition(rng: np.random.Generator) -> str:
    names = list(TRAIN_MIX)
    return names[rng.choice(len(names), p=np.array(list(TRAIN_MIX.values())) / sum(TRAIN_MIX.values()))]
