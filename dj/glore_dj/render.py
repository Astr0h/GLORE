"""Playing the plan: each deck's edit (bar slices + loops) at the master tempo with key lock, through a
DJ-mixer channel (3-band EQ, filter, echo, fader, trim), summed and limited. Sample-accurate on the grid."""
from __future__ import annotations

import numpy as np
from scipy import signal

from .analyse import bar_time
from .audio import SR
from .mix import KILL

XF = int(0.004 * SR)       # 4 ms crossfade at loop joins


def _interp(kf: list, bars: np.ndarray, default: float) -> np.ndarray:
    """Keyframes [[bar, value], ...] -> value at each bar position. Two keyframes at one bar = a jump.
    Before the first keyframe the control holds the first keyframe's value."""
    if not kf:
        return np.full(len(bars), default, np.float32)
    xs = np.array([k[0] for k in kf], np.float64) + np.arange(len(kf)) * 1e-7
    ys = np.array([k[1] for k in kf], np.float64)
    return np.interp(bars, xs, ys).astype(np.float32)


def edit_audio(x: np.ndarray, a: dict, segments: list[dict], tail: bool = False, sr: int = SR) -> np.ndarray:
    """Concatenate bar ranges of a track (native tempo). tail: keep the audio after the last full bar."""
    parts = []
    for i, s in enumerate(segments):
        t0 = bar_time(a, s["src"])
        t1 = bar_time(a, s["src"] + s["bars"])
        i0, i1 = int(round(t0 * sr)), int(round(t1 * sr))
        if tail and i == len(segments) - 1 and not s["loop"]:
            i1 = x.shape[1]
        seg = np.zeros((2, i1 - i0), np.float32)
        lo, hi = max(0, i0), min(x.shape[1], i1)
        if hi > lo:
            seg[:, lo - i0:hi - i0] = x[:, lo:hi]
        parts.append(seg)
    if not parts:
        return np.zeros((2, 0), np.float32)
    h = XF // 2
    ramp = np.linspace(0, 1, h, dtype=np.float32)
    for i in range(len(parts) - 1):       # a 2 ms dip at every join: no clicks, the length stays bar-exact
        if parts[i].shape[1] > h and parts[i + 1].shape[1] > h:
            parts[i][:, -h:] *= ramp[::-1]
            parts[i + 1][:, :h] *= ramp
    return np.concatenate(parts, 1)


def stretch(x: np.ndarray, ratio: float, sr: int = SR) -> np.ndarray:
    """Tempo change with the key kept (like Master Tempo / key lock)."""
    if abs(ratio - 1) < 1e-4:
        return x
    import pedalboard
    return pedalboard.time_stretch(x, sr, stretch_factor=float(ratio), high_quality=True).astype(np.float32)


def bands(x: np.ndarray, sr: int = SR):
    """Split into low / mid / high (they add back to the original exactly)."""
    lo = signal.sosfiltfilt(signal.butter(2, 200, "low", fs=sr, output="sos"), x, axis=1).astype(np.float32)
    hi = signal.sosfiltfilt(signal.butter(2, 3000, "high", fs=sr, output="sos"), x, axis=1).astype(np.float32)
    return lo, x - lo - hi, hi


def _db_gain(v: np.ndarray) -> np.ndarray:
    g = (10 ** (v / 20)).astype(np.float32)
    g[v <= KILL + 0.01] = 0.0
    return g


def sweep_filter(x: np.ndarray, amount: np.ndarray, sr: int = SR, block: int = 1024) -> np.ndarray:
    """A DJ filter knob: amount 0 = off, >0 high-pass, <0 low-pass, per sample (applied per block)."""
    if not np.any(np.abs(amount) > 0.02):
        return x
    y = x.copy()
    zi = None
    kind = None
    for i in range(0, x.shape[1], block):
        a = float(amount[i])
        if abs(a) <= 0.02:
            zi = None
            continue
        k = "high" if a > 0 else "low"
        fc = 20 * 400 ** a if a > 0 else 20000 / 400 ** (-a)
        fc = float(np.clip(fc, 20, sr * 0.45))
        sos = signal.butter(2, fc, k, fs=sr, output="sos")
        if zi is None or k != kind:
            zi = np.zeros((sos.shape[0], x.shape[0], 2))
            kind = k
        out, zf = signal.sosfilt(sos, x[:, i:i + block], axis=1, zi=zi)
        y[:, i:i + block] = out
        zi = zf
    return y


def echo_out(x: np.ndarray, start: int, stop: int, beat_s: float, sr: int = SR, fb: float = 0.55, n: int = 10):
    """Beat FX echo (¾ beat): what goes in between start and stop keeps repeating after the fader closes."""
    d = int(round(0.75 * beat_s * sr))
    src = np.zeros_like(x)
    src[:, start:stop] = x[:, start:stop]
    wet = np.zeros((2, x.shape[1] + d * n), np.float32)
    for k in range(1, n + 1):
        wet[:, k * d:k * d + x.shape[1]] += src * (fb ** k)
    return wet


def render(plan: dict, audio: dict[str, np.ndarray], analyses: dict[str, dict], sr: int = SR,
           progress=print) -> tuple[np.ndarray, dict]:
    """audio/analyses keyed by track id. Returns (mix (2, n), report)."""
    bar_s = plan["bar_seconds"]
    bar_n = bar_s * sr
    total = int(round(plan["bars"] * bar_n)) + int(20 * sr)
    mix = np.zeros((2, total), np.float32)
    report = {"tracks": []}
    for D in plan["tracks"]:
        a = analyses[D["id"]]
        progress(f"  deck {D['deck']}: {D['title']} ({D['pitch_pct']:+.1f}%)")
        ed = edit_audio(audio[D["id"]], a, D["segments"], tail=D.get("tail", False), sr=sr)
        ed = stretch(ed, D["ratio"], sr)
        n = ed.shape[1]
        start = int(round(D["start"] * bar_n))
        bars_at = D["start"] + np.arange(n) / bar_n            # master bar of every sample
        au = D["auto"]
        g = {c: _interp(au[c], bars_at, 0.0) for c in ("low", "mid", "high")}
        fader = _interp(au["fader"], bars_at, 1.0)
        filt = _interp(au["filter"], bars_at, 0.0)
        lo, mi, hi = bands(ed, sr)
        y = lo * _db_gain(g["low"]) + mi * _db_gain(g["mid"]) + hi * _db_gain(g["high"])
        y = sweep_filter(y, filt, sr)
        y *= 10 ** (D["trim_db"] / 20)
        wets = []
        for e0, e1 in au.get("echo", []):
            i0, i1 = int(round((e0 - D["start"]) * bar_n)), int(round((e1 - D["start"]) * bar_n))
            wets.append(echo_out(y * fader, max(0, i0), min(n, i1), bar_s / 4, sr))
        y = y * fader
        m = min(n, total - start)
        mix[:, start:start + m] += y[:, :m]
        for wet in wets:
            m2 = min(wet.shape[1], total - start)
            mix[:, start:start + m2] += wet[:, :m2]
        report["tracks"].append({"id": D["id"], "start_sample": start, "samples": n})
    # trim the silence at the end, then the master limiter
    nz = np.nonzero(np.abs(mix).max(0) > 1e-4)[0]
    mix = mix[:, : (nz[-1] + 1 if len(nz) else 1)]
    import pedalboard
    board = pedalboard.Pedalboard([pedalboard.Limiter(threshold_db=-1.0, release_ms=120)])
    mix = board(mix, sr).astype(np.float32)
    peak = float(np.abs(mix).max()) or 1.0
    if peak > 0.98:
        mix *= 0.98 / peak
    report["seconds"] = round(mix.shape[1] / sr, 2)
    return mix, report
