"""Fit meter: does the music go with the vocal? Three things that can be measured without taste.

    f = fit(vocal, music, sr)      # (2, n) or (n,) arrays, same timeline
    f["score"]                     # 0..100, plus the parts and the worst moments

harmony   what the music plays at each moment agrees with the note being sung (unison, thirds, fifths)
          rather than rubbing against it (a semitone away, a tritone)
rhythm    the vocal's syllables land on the music's own grid (16ths of its beat), not between them
answer    the music's activity responds to the vocal: it fills when the singer rests, makes room when they sing
"""

from __future__ import annotations

import numpy as np

SR = 22050
HOP = 512
CONSONANT = (0, 3, 4, 5, 7, 8, 9)   # relative to the sung note
CLASH = (1, 6, 11)


def _mono(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    m = (x.mean(0) if x.ndim == 2 else x).astype(np.float32)
    return librosa.resample(m, orig_sr=sr, target_sr=SR) if sr != SR else m


def sung_pitch(v: np.ndarray):
    import librosa
    return librosa.pyin(v, fmin=70, fmax=1100, sr=SR, hop_length=HOP, frame_length=2048)


def harmony(v: np.ndarray, m: np.ndarray, pitch=None) -> tuple[float, np.ndarray]:
    """Per frame where a note is sung: (consonant - clashing) share of the music's pitch content, -1..1."""
    import librosa
    f0, voiced, prob = pitch if pitch is not None else sung_pitch(v)
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(m, margin=3), sr=SR, hop_length=HOP)
    n = min(len(f0), chroma.shape[1])
    mrms = librosa.feature.rms(y=m, hop_length=HOP)[0][:n]
    ok = voiced[:n] & (prob[:n] > 0.5) & (mrms > 0.05 * (mrms.max() + 1e-9))
    if ok.sum() < 20:
        return float("nan"), np.full(n, np.nan)
    pc = np.round(librosa.hz_to_midi(f0[:n][ok])).astype(int) % 12
    c = chroma[:, :n][:, ok] ** 2          # the notes actually being played, not the smear around them
    c = c / (c.sum(0, keepdims=True) + 1e-9)
    idx = lambda rel: (pc[None, :] + np.array(rel)[:, None]) % 12
    cons = np.take_along_axis(c, idx(CONSONANT), 0).sum(0)
    clash = np.take_along_axis(c, idx(CLASH), 0).sum(0)
    per = np.full(n, np.nan)
    per[np.where(ok)[0]] = (cons - clash) / (cons + clash + 1e-9)
    return float(np.nanmean(per)), per


def rhythm(v: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """Do the syllables land where the music puts its own accents? Both are placed on the music's 16th grid
    and compared by phase, so it doesn't matter whether the beat finder locked on the beat or the offbeat.
    1 = the vocal sits exactly in the music's pocket, 0 = no relation, below 0 = against it."""
    import librosa
    tempo, beats = librosa.beat.beat_track(y=m, sr=SR, hop_length=HOP, units="time")
    tempo = float(np.atleast_1d(tempo)[0])
    if len(beats) < 8 or tempo <= 0:
        return float("nan"), tempo

    def phase_vec(times):
        times = times[(times > beats[0]) & (times < beats[-1])]
        if len(times) < 10:
            return None
        j = np.clip(np.searchsorted(beats, times) - 1, 0, len(beats) - 2)
        ph = (times - beats[j]) / (beats[j + 1] - beats[j])
        return np.mean(np.exp(2j * np.pi * 4 * ph))
    pv = phase_vec(librosa.onset.onset_detect(y=v, sr=SR, hop_length=HOP, units="time"))
    pm = phase_vec(librosa.onset.onset_detect(y=m, sr=SR, hop_length=HOP, units="time"))
    if pv is None or pm is None or abs(pm) < 1e-6:
        return float("nan"), tempo
    return float(abs(pv) * np.cos(np.angle(pv) - np.angle(pm))), tempo


def answer(v: np.ndarray, m: np.ndarray, tempo: float) -> float:
    """Correlation, bar by bar, between how much the vocal rests and how busy the music is: > 0 = it answers."""
    import librosa
    if not tempo or not np.isfinite(tempo):
        return float("nan")
    bar = int(4 * 60.0 / tempo * SR)
    nb = min(len(v), len(m)) // bar
    if nb < 8:
        return float("nan")
    vr = np.array([np.sqrt(np.mean(v[b * bar:(b + 1) * bar] ** 2)) for b in range(nb)])
    onset = librosa.onset.onset_strength(y=m, sr=SR, hop_length=HOP)
    per = bar / HOP
    busy = np.array([onset[int(b * per):int((b + 1) * per)].mean() for b in range(nb)])
    rest = 1 - vr / (vr.max() + 1e-9)
    if np.std(rest) < 1e-6 or np.std(busy) < 1e-6:
        return float("nan")
    return float(np.corrcoef(rest, busy)[0, 1])


def fit(vocal: np.ndarray, music: np.ndarray, sr: int) -> dict:
    v, m = _mono(vocal, sr), _mono(music, sr)
    n = min(len(v), len(m))
    v, m = v[:n], m[:n]
    h, per = harmony(v, m)
    r, tempo = rhythm(v, m)
    a = answer(v, m, tempo)
    worst = []
    if np.isfinite(h):  # the 5 worst 2-second stretches for harmony
        w = int(2 * SR / HOP)
        k = len(per) // w
        seg = [(np.nanmean(per[i * w:(i + 1) * w]) if np.isfinite(per[i * w:(i + 1) * w]).sum() > w // 4 else np.nan, i)
               for i in range(k)]
        worst = [{"at_s": round(i * w * HOP / SR, 1), "harmony": round(float(s), 2)}
                 for s, i in sorted((s, i) for s, i in seg if np.isfinite(s))[:5]]
    parts = {"harmony": h, "rhythm": r}
    # 0..100: harmony -1..1 -> 0..1, rhythm 0..1, averaged (answer is reported, not scored: it varies by style)
    vals = [((h + 1) / 2) if np.isfinite(h) else None, r if np.isfinite(r) else None]
    vals = [x for x in vals if x is not None]
    return {"score": round(100 * float(np.mean(vals)), 1) if vals else None,
            "harmony": None if not np.isfinite(h) else round(h, 3),
            "rhythm": None if not np.isfinite(r) else round(r, 3),
            "answer": None if not np.isfinite(a) else round(a, 3),
            "music_tempo": round(tempo, 1), "worst_moments": worst, "seconds": round(n / SR, 1)}


def harmony_by_track(vocal: np.ndarray, tracks: dict[str, np.ndarray], sr: int) -> dict[str, float | None]:
    """The vocal's pitch is read once; each track is scored against it (None = nothing to compare)."""
    v = _mono(vocal, sr)
    pitch = sung_pitch(v)
    out = {}
    for name, x in tracks.items():
        m = _mono(x, sr)
        n = min(len(v), len(m))
        if float(np.sqrt(np.mean(m[:n] ** 2))) < 1e-4:
            out[name] = None
            continue
        h, _ = harmony(v[:n], m[:n], tuple(a[: n // HOP + 1] for a in pitch))
        out[name] = None if not np.isfinite(h) else round(h, 3)
    return out
