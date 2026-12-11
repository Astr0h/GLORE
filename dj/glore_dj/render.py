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
    """Tempo change with the key kept (like Master Tempo / key lock). ratio > 1 = faster."""
    if abs(ratio - 1) < 1e-5:
        return x
    import pedalboard
    return pedalboard.time_stretch(x, sr, stretch_factor=float(ratio), high_quality=True).astype(np.float32)


def stretch_bars(x: np.ndarray, in_bar: float, factors: list[float], sr: int = SR) -> np.ndarray:
    """A tempo that changes bar by bar (a DJ's tempo glide), with every bar landing exactly on the grid.
    x: audio whose bar k starts at k*in_bar samples. factors[k]: speed of bar k (the last also covers any tail).
    Output bar k starts at sum(in_bar / factors[j] for j < k).

    One continuous key-locked stretch (no seams), then a grid snap: the stretcher drifts a few ms around tempo
    changes, so every bar line is found again in its output (by lining up the onsets) and the output is re-timed
    to put it exactly where it belongs - a correction of a fraction of a percent, far below anything audible."""
    n = x.shape[1]
    nb = len(factors)
    if max(factors) - min(factors) < 1e-7:
        return stretch(x, factors[0], sr)
    import pedalboard
    idx = np.minimum((np.arange(n) / in_bar).astype(int), nb - 1)
    farr = np.asarray(factors, np.float64)[idx]
    y = pedalboard.time_stretch(x.astype(np.float32), sr, stretch_factor=farr, high_quality=True).astype(np.float32)
    knots_in = [min(n, int(round(k * in_bar))) for k in range(nb)] + [n]
    target = [0.0]
    for k in range(nb):
        target.append(target[-1] + (knots_in[k + 1] - knots_in[k]) / factors[k])
    found = _find_knots(x, y, knots_in, target, factors, sr)
    out_n = int(round(target[-1]))
    return _warp(y, np.array(target), np.array(found), out_n)


def _find_knots(x, y, knots_in, target, factors, sr, hop: int = 64) -> list[float]:
    """Where each input bar line really ended up in y (starting from where it should be)."""
    ex, ey = _env(x, sr, hop), _env(y, sr, hop)
    found = [0.0]
    drift = 0.0
    maxlag = int(0.06 * sr / hop)
    for k in range(1, len(knots_in) - 1):
        f = factors[min(k, len(factors) - 1)]
        fp = factors[k - 1]
        # one bar each side, on y's clock
        g = target[k] + drift
        half = int((knots_in[k + 1] - knots_in[k - 1]) / 2 / hop)
        jy = np.arange(int(g / hop) - half, int(g / hop) + half)
        jy = jy[(jy >= 0) & (jy < len(ey))]
        if len(jy) < 16:
            found.append(target[k] + drift)
            continue
        # x frame for each y frame, assuming the bar line sits at g
        t_out = jy * hop
        t_in = np.where(t_out < g, knots_in[k] - (g - t_out) * fp, knots_in[k] + (t_out - g) * f)
        xs = np.interp(t_in / hop, np.arange(len(ex)), ex, left=0, right=0)
        seg = ey[max(0, jy[0] - maxlag):min(len(ey), jy[-1] + maxlag + 1)]
        cc = signal.correlate(seg, xs, mode="valid", method="fft")
        if len(cc) < 3 or xs.max() <= 0:
            found.append(target[k] + drift)
            continue
        base = jy[0] - max(0, jy[0] - maxlag)       # index in cc meaning "no shift"
        k_ = int(np.argmax(cc))
        lag = k_ - base
        if 0 < k_ < len(cc) - 1:
            a_, b_, c_ = cc[k_ - 1], cc[k_], cc[k_ + 1]
            den = a_ - 2 * b_ + c_
            lag += 0.5 * (a_ - c_) / den if den else 0
        if abs(lag) >= maxlag - 1:                      # nothing to lock onto (silence, a breakdown): keep the drift
            lag = 0
        drift += lag * hop
        found.append(target[k] + drift)
    found.append(float(y.shape[1]))
    return found


def _warp(y: np.ndarray, target: np.ndarray, found: np.ndarray, n: int) -> np.ndarray:
    """Re-time y so that found[k] in y lands on target[k] in the output (cubic-spline interpolation)."""
    from scipy.ndimage import map_coordinates
    found = np.maximum.accumulate(found)
    out = np.zeros((y.shape[0], n), np.float32)
    step = 1 << 20
    for s0 in range(0, n, step):
        t = np.arange(s0, min(n, s0 + step), dtype=np.float64)
        pos = np.interp(t, target, found)
        for ch in range(y.shape[0]):
            out[ch, s0:s0 + len(t)] = map_coordinates(y[ch], [pos], order=3, mode="nearest", prefilter=True)
    return out


def _env(x: np.ndarray, sr: int, hop: int = 64) -> np.ndarray:
    """Onset envelope of the kick/bass band (what DJs line up), one value per hop."""
    m = x.mean(0) if x.ndim == 2 else x
    m = signal.sosfilt(signal.butter(4, 150, "low", fs=sr, output="sos"), m)
    e = signal.sosfiltfilt(signal.butter(2, 40, "low", fs=sr, output="sos"), np.abs(m))[::hop]
    d = np.diff(e, prepend=e[0])
    d[d < 0] = 0
    return d / (d.max() + 1e-12)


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
    from .mix import bpm_at
    tempo = plan.get("tempo") or [[0, plan["bpm"]]]
    times = np.array(plan.get("bar_times") or [b * plan["bar_seconds"] for b in range(plan["bars"] + 1)])
    bar_pos = times * sr                                        # mix sample where each master bar starts
    total = int(round(bar_pos[-1])) + int(20 * sr)
    mix = np.zeros((2, total), np.float32)
    report = {"tracks": []}
    for D in plan["tracks"]:
        a = analyses[D["id"]]
        pr = D.get("pitch_range") or [D.get("pitch_pct", 0)] * 2
        progress(f"  deck {D['deck']}: {D['title']} ({pr[0]:+.1f}%" + (f" → {pr[1]:+.1f}%)" if pr[1] != pr[0] else ")"))
        ed = edit_audio(audio[D["id"]], a, D["segments"], tail=D.get("tail", False), sr=sr)
        in_bar = a["bar_seconds"] * sr
        nb = max(1, int(np.ceil(ed.shape[1] / in_bar)))
        factors = [a["bar_seconds"] * bpm_at(tempo, D["start"] + k + 0.5) / 240.0 for k in range(nb)]
        ed = stretch_bars(ed, in_bar, factors, sr)
        n = ed.shape[1]
        start = int(round(bar_pos[D["start"]]))
        # master bar of every output sample (the tempo map, inverted)
        bars_at = np.interp(start + np.arange(n), bar_pos, np.arange(len(bar_pos)), right=np.nan)
        over = np.isnan(bars_at)
        if over.any():
            last_bar_n = bar_pos[-1] - bar_pos[-2]
            bars_at[over] = len(bar_pos) - 1 + (start + np.nonzero(over)[0] - bar_pos[-1]) / last_bar_n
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
            i0 = int(round(np.interp(e0, np.arange(len(bar_pos)), bar_pos))) - start
            i1 = int(round(np.interp(e1, np.arange(len(bar_pos)), bar_pos))) - start
            wets.append(echo_out(y * fader, max(0, i0), min(n, i1), 60.0 / bpm_at(tempo, e0), sr))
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
