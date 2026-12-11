"""Listening to one track the way a DJ does: tempo and a fixed beat grid, where bars start, the key,
the phrases (8/16/32-bar blocks), where the beat plays, and the intro/outro a DJ mixes over.

House and techno keep one tempo for the whole track, so the grid is a single straight line:
first downbeat + n * (60 / bpm). Everything else hangs off that grid."""
from __future__ import annotations

import numpy as np
from scipy import signal

from .audio import SR, db, mono

A_SR = 22050       # analysis rate
HOP = 128          # onset envelope hop (5.8 ms) - fine enough to place the grid
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
CAMELOT_MINOR = {8: "1A", 3: "2A", 10: "3A", 5: "4A", 0: "5A", 7: "6A", 2: "7A", 9: "8A", 4: "9A", 11: "10A", 6: "11A", 1: "12A"}
CAMELOT_MAJOR = {11: "1B", 6: "2B", 1: "3B", 8: "4B", 3: "5B", 10: "6B", 5: "7B", 0: "8B", 7: "9B", 2: "10B", 9: "11B", 4: "12B"}
# Krumhansl-Kessler key profiles
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == A_SR:
        return x.astype(np.float32)
    from math import gcd
    g = gcd(sr, A_SR)
    return signal.resample_poly(x, A_SR // g, sr // g).astype(np.float32)


def _flux(y: np.ndarray) -> np.ndarray:
    """Onset envelope (rise in log energy), one value per HOP samples."""
    n = len(y) // HOP
    e = np.add.reduceat(y[: n * HOP].astype(np.float64) ** 2, np.arange(0, n * HOP, HOP))
    e = np.convolve(e, np.ones(4) / 4, "same")           # ~23 ms window
    le = np.log(e + 1e-9)
    d = np.diff(le, prepend=le[0])
    d[d < 0] = 0
    return d.astype(np.float32)


def _grid_score(env: np.ndarray, bpm: float, bins: int = 96) -> tuple[float, float]:
    """How sharply the onsets pile up when folded on one beat period. Returns (score, phase seconds)."""
    period = 60.0 / bpm * A_SR / HOP
    ph = (np.arange(len(env)) % period) / period
    h = np.bincount(np.minimum((ph * bins).astype(int), bins - 1), weights=env, minlength=bins)
    h = np.convolve(np.r_[h[-2:], h, h[:2]], [0.25, 0.5, 1, 0.5, 0.25], "valid")
    k = int(np.argmax(h))
    # sub-bin peak (parabola)
    a, b, c = h[k - 1], h[k], h[(k + 1) % bins]
    off = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    phase = ((k + off + 0.5) / bins) * period * HOP / A_SR + 0.007   # the smoothed envelope peaks ~7 ms early
    return float(h.max() / (h.mean() + 1e-9)), float(phase % (period * HOP / A_SR))


def beat_grid(y: np.ndarray) -> tuple[float, float, float]:
    """(bpm, first beat time, confidence) for a constant-tempo track. y: mono at A_SR."""
    sos = signal.butter(4, 150, "low", fs=A_SR, output="sos")
    low = signal.sosfilt(sos, y)
    e_low, e_all = _flux(low), _flux(y)
    env = e_low / (e_low.mean() + 1e-9) + 0.5 * e_all / (e_all.mean() + 1e-9)
    # coarse: every tempo a DJ would play, 0.05 BPM apart
    cands = np.arange(85.0, 180.0, 0.05)
    sc = np.array([_grid_score(env, b, 48)[0] for b in cands])
    # prefer the 115-150 range dance music lives in when a half/double reading scores close
    best = float(cands[int(np.argmax(sc))])
    for alt in (best * 2, best / 2, best * 1.5, best / 1.5):
        if 112 <= alt <= 152 and not (112 <= best <= 152):
            i = int(np.argmin(np.abs(cands - alt)))
            if sc[i] > 0.8 * sc.max():
                best = float(cands[i])
    # fine: 0.002 BPM steps
    fine = np.arange(best - 0.08, best + 0.08, 0.002)
    fs = np.array([_grid_score(env, b)[0] for b in fine])
    bpm = float(fine[int(np.argmax(fs))])
    if abs(bpm - round(bpm)) < 0.04:     # produced tracks almost always sit on a whole BPM
        bpm = float(round(bpm))
    score, phase = _grid_score(env, bpm, 192)
    conf = float(np.clip((score - 1.5) / 4.0, 0, 1))
    return bpm, phase, conf


def _stft_bands(y: np.ndarray):
    import librosa
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    H, P = librosa.decompose.hpss(S, kernel_size=31)
    f = librosa.fft_frequencies(sr=A_SR, n_fft=2048)
    return S, H, P, f


def _per_beat(frames_val: np.ndarray, beats: np.ndarray, beat: float) -> np.ndarray:
    """Mean of a per-STFT-frame value over each beat."""
    t = np.arange(len(frames_val)) * 512 / A_SR
    idx = np.searchsorted(beats, t, side="right") - 1
    ok = (idx >= 0) & (idx < len(beats))
    out = np.bincount(idx[ok], weights=frames_val[ok], minlength=len(beats))
    cnt = np.bincount(idx[ok], minlength=len(beats))
    return out / np.maximum(cnt, 1)


def key_of(H: np.ndarray, f: np.ndarray) -> tuple[str, str, float, np.ndarray]:
    """Key from the harmonic part's pitch-class profile. Returns (name, camelot, confidence, chroma)."""
    import librosa
    band = (f > 60) & (f < 5000)
    C = librosa.feature.chroma_stft(S=H ** 2, sr=A_SR, n_fft=2048, tuning=0.0)
    del band
    prof = C.mean(1)
    prof = prof / (prof.sum() + 1e-9)
    scores = []
    for r in range(12):
        scores.append((np.corrcoef(np.roll(MAJ, r), prof)[0, 1], r, "major"))
        scores.append((np.corrcoef(np.roll(MIN, r), prof)[0, 1], r, "minor"))
    scores.sort(reverse=True)
    s0, r, mode = scores[0]
    conf = float(np.clip((s0 - scores[1][0]) * 5 + (s0 - 0.5), 0, 1))
    cam = (CAMELOT_MAJOR if mode == "major" else CAMELOT_MINOR)[r]
    return f"{NOTES[r]} {mode}", cam, conf, prof


def _segments(feat: np.ndarray, n_bars: int, unit: int = 8) -> list[int]:
    """Phrase boundaries (bar numbers) where the arrangement changes, on an 8-bar grid."""
    bounds = [0]
    if n_bars <= unit:
        return [0, n_bars]
    z = (feat - feat.mean(0)) / (feat.std(0) + 1e-6)
    nov = []
    for b in range(unit, n_bars - 1, unit // 2):
        a = z[max(0, b - 4):b].mean(0)
        c = z[b:min(n_bars, b + 4)].mean(0)
        nov.append((b, float(np.linalg.norm(a - c))))
    if not nov:
        return [0, n_bars]
    vals = np.array([v for _, v in nov])
    thr = max(0.8, float(np.median(vals) + 0.5 * vals.std()))
    # strongest changes first (phrase starts on 8-bar lines get a nudge), at least 8 bars apart
    ranked = sorted(nov, key=lambda bv: -bv[1] * (1.15 if bv[0] % 8 == 0 else 1.0))
    picked = []
    for b, v in ranked:
        if v < thr:
            break
        if all(abs(b - p) >= 8 for p in picked) and b >= 8 and n_bars - b >= 4:
            picked.append(b)
    bounds = [0] + sorted(picked)
    if n_bars - bounds[-1] < 4 and len(bounds) > 1:
        bounds.pop()
    bounds.append(n_bars)
    return bounds


def analyse(x: np.ndarray, sr: int = SR, title: str = "") -> dict:
    """Everything the mixer needs to know about one track."""
    y = _resample(mono(x), sr)
    dur = len(y) / A_SR
    bpm, phase, conf = beat_grid(y)
    beat = 60.0 / bpm
    beats = np.arange(phase, dur, beat)
    S, H, P, f = _stft_bands(y)
    lowb, midb, highb = f < 150, (f >= 150) & (f < 4000), f >= 4000
    kick_f = (P[lowb] ** 2).sum(0)
    hat_f = (P[highb] ** 2).sum(0)
    harm_f = (H[midb] ** 2).sum(0)
    all_f = (S ** 2).sum(0)
    bass_f = (H[lowb] ** 2).sum(0)
    # where bars start: try the 4 ways of grouping beats; bars start where the music changes and where it starts
    import librosa
    chroma = librosa.feature.chroma_stft(S=H ** 2, sr=A_SR, n_fft=2048, tuning=0.0)
    cb = np.stack([_per_beat(chroma[i], beats, beat) for i in range(12)], 1)
    eb = np.log(_per_beat(all_f, beats, beat) + 1e-9)
    kb = _per_beat(kick_f, beats, beat)
    cn = np.r_[0, np.linalg.norm(np.diff(cb / (cb.sum(1, keepdims=True) + 1e-9), axis=0), axis=1)]
    en = np.r_[0, np.abs(np.diff(eb))]
    nov = cn / (cn.mean() + 1e-9) + en / (en.mean() + 1e-9)
    loud = eb > (eb.max() - 30)
    first = int(np.argmax(loud)) if loud.any() else 0
    dscore = []
    for k in range(4):
        idx = np.arange(k, len(beats), 4)
        s = float(nov[idx].mean()) if len(idx) else 0.0
        # 16-bar phrase changes weigh double
        idx16 = np.arange(k, len(beats), 64)
        s += 0.5 * float(nov[idx16].mean()) if len(idx16) else 0.0
        if (first - k) % 4 == 0:          # the music starts on a downbeat more often than not
            s += 0.15 * float(nov.mean() + 1)
        # kick accents: in most dance tracks beat 1 of the bar carries the strongest kick/crash
        s += 0.2 * float(kb[idx].mean() / (kb.mean() + 1e-9)) if len(idx) else 0.0
        dscore.append(s)
    k0 = int(np.argmax(dscore))
    down0 = float(beats[k0]) if len(beats) > k0 else float(phase)
    # bar 0 = the first full bar; a bar of pickup before it can still exist (bar -1)
    bar = 4 * beat
    n_bars = int((dur - down0) // bar)
    bar_t = down0 + np.arange(n_bars + 1) * bar

    def per_bar(v):
        t = np.arange(len(v)) * 512 / A_SR
        idx = np.searchsorted(bar_t, t, side="right") - 1
        ok = (idx >= 0) & (idx < n_bars)
        s = np.bincount(idx[ok], weights=v[ok], minlength=n_bars)
        c = np.bincount(idx[ok], minlength=n_bars)
        return s / np.maximum(c, 1)

    E, K, Hh, Hm, B = (per_bar(v) for v in (all_f, kick_f, hat_f, harm_f, bass_f))
    Edb = 10 * np.log10(E + 1e-12)
    peak = np.percentile(Edb, 95) if n_bars else 0
    energy = np.clip((Edb - (peak - 24)) / 24, 0, 1)
    kref = np.percentile(K, 90) if n_bars else 1
    kick = K > 0.15 * kref
    feat = np.stack([Edb, 10 * np.log10(K + 1e-12), 10 * np.log10(Hh + 1e-12), 10 * np.log10(Hm + 1e-12),
                     10 * np.log10(B + 1e-12)], 1) if n_bars else np.zeros((0, 5))
    bounds = _segments(feat, n_bars)
    sections = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        sections.append({"start": int(a), "end": int(b), "energy": round(float(energy[a:b].mean()), 3),
                         "kick": bool(kick[a:b].mean() > 0.5),
                         "harmony": round(float(np.clip((10 * np.log10(Hm[a:b].mean() + 1e-12) - 10 * np.log10(np.percentile(Hm, 95) + 1e-12) + 24) / 24, 0, 1)), 3)})
    # label: main = the loud full sections; intro before the first, outro after the last; breakdowns = no kick between
    top = max((s["energy"] for s in sections), default=0)
    htop = max((s["harmony"] for s in sections), default=0)
    # main = the full arrangement: loud, beat on, and the chords/bass in (an intro is often as loud, but drums only)
    mains = [i for i, s in enumerate(sections) if s["energy"] >= top - 0.2 and s["kick"] and s["harmony"] >= htop - 0.25]
    if not mains and sections:
        mains = [int(np.argmax([s["energy"] + s["harmony"] for s in sections]))]
    for i, s in enumerate(sections):
        if mains and i < mains[0]:
            s["label"] = "intro"
        elif mains and i > mains[-1]:
            s["label"] = "outro"
        elif not s["kick"]:
            s["label"] = "breakdown"
        elif i in mains:
            s["label"] = "main"
        else:
            s["label"] = "groove"
    intro_end = sections[mains[0]]["start"] if mains else 0
    outro_start = sections[mains[-1]]["end"] if mains else n_bars
    # a 'mixable' intro/outro: bars from the edge where the beat plays and the harmony is light
    mix_in = 0
    while mix_in < n_bars and not kick[mix_in]:
        mix_in += 1
    mix_in = (mix_in // 4) * 4 if mix_in < intro_end else 0
    tonal_H = H
    key, cam, kconf, prof = key_of(tonal_H, f)
    # loudness: RMS of the loudest half of the bars (what a DJ matches with the trim knob)
    bar_ms = []
    for j in range(n_bars):
        i0, i1 = int(bar_t[j] * A_SR), int(bar_t[j + 1] * A_SR)
        seg = y[i0:i1]
        bar_ms.append(float(np.mean(seg.astype(np.float64) ** 2)) if len(seg) else 0.0)
    bar_ms = np.sort(np.array(bar_ms or [1e-6]))[len(bar_ms) // 2:]
    loudness = float(10 * np.log10(np.mean(bar_ms) + 1e-12))
    rms_full = db(float(np.sqrt(np.mean(mono(x) ** 2))))
    return {
        "title": title, "duration": round(dur, 3), "bpm": round(bpm, 3), "grid_confidence": round(conf, 3),
        "first_beat": round(float(phase), 4), "first_downbeat": round(down0, 4), "bar_seconds": round(bar, 6),
        "bars": n_bars, "key": key, "camelot": cam, "key_confidence": round(kconf, 3),
        "loudness_db": round(loudness, 2), "rms_db": round(rms_full, 2),
        "energy": [round(float(v), 2) for v in energy], "kick": [bool(v) for v in kick],
        "sections": sections, "intro_end": int(intro_end), "outro_start": int(outro_start), "mix_in": int(mix_in),
        "profile": [round(float(v), 4) for v in prof],
    }


def bar_time(a: dict, bar: float) -> float:
    """Seconds into the original file where (fractional) bar `bar` starts."""
    return a["first_downbeat"] + bar * a["bar_seconds"]


def camelot_distance(a: str, b: str) -> int:
    """0 = same key, 1 = a neighbour on the Camelot wheel (mixes cleanly), higher = clash."""
    na, la, nb, lb = int(a[:-1]), a[-1], int(b[:-1]), b[-1]
    d = min((na - nb) % 12, (nb - na) % 12)
    return d + (0 if la == lb else 1) if not (d == 0 and la != lb) else 1
