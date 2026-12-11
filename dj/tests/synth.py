"""Synthetic house tracks with known answers (tempo, grid, key, structure) for the tests."""
from __future__ import annotations

import numpy as np

SR = 44100
DEFAULT = [("intro", 32, "kh"), ("build", 16, "khcb"), ("main", 32, "khcbp"), ("breakdown", 16, "p"),
           ("main", 32, "khcbp"), ("outro", 32, "kh")]


def _env(n, a, d):
    t = np.arange(n) / SR
    return np.minimum(1, t / a) * np.exp(-t / d)


def make_track(bpm=124.0, root=9, minor=True, structure=None, lead_in=0.37, seed=0, tail=1.0, sr=SR):
    """root: pitch class of the key (9 = A). structure: [(label, bars, parts)], parts letters:
    k kick, h hats, c clap, b bass, p pads/chords. Returns ((2, n) audio, truth dict)."""
    rng = np.random.default_rng(seed)
    structure = structure or DEFAULT
    beat = 60.0 / bpm
    bars = sum(b for _, b, _ in structure)
    n = int((lead_in + bars * 4 * beat + tail) * sr)
    x = np.zeros(n, np.float32)
    # one-shots
    kn = int(0.35 * sr)
    tk = np.arange(kn) / sr
    kick = np.sin(2 * np.pi * (50 * tk + 90 * (1 - np.exp(-tk * 30)) / 30)) * np.exp(-tk * 9)
    hn = int(0.05 * sr)
    hat = rng.standard_normal(hn) * np.exp(-np.arange(hn) / sr * 80)
    hat = np.diff(np.r_[0, hat]) * 0.25
    cn = int(0.2 * sr)
    clap = rng.standard_normal(cn) * np.exp(-np.arange(cn) / sr * 25) * 0.25
    # chords: i VI III VII in minor / I V vi IV in major
    prog = [(0, True), (8, False), (3, False), (10, False)] if minor else [(0, False), (7, False), (9, True), (5, False)]

    def tone(f, length, amp):
        t = np.arange(length) / sr
        w = sum(np.sin(2 * np.pi * f * h * t) / h for h in (1, 2, 3))
        return (w * amp * _env(length, 0.02, length / sr)).astype(np.float32)

    def add(sig, at):
        i = int(round(at * sr))
        if i >= n:
            return
        m = min(len(sig), n - i)
        x[i:i + m] += sig[:m]

    bar0 = 0
    for label, nb, parts in structure:
        for b in range(bar0, bar0 + nb):
            t0 = lead_in + b * 4 * beat
            deg, is_min = prog[b % 4]
            croot = (root + (deg if minor else deg)) % 12
            for q in range(4):
                tb = t0 + q * beat
                if "k" in parts:
                    add(kick * (1.0 if q == 0 else 0.85), tb)
                if "h" in parts:
                    add(hat, tb + beat / 2)
                if "c" in parts and q in (1, 3):
                    add(clap, tb)
                if "b" in parts:
                    f = 440 * 2 ** ((croot + 12 * 3 - 57 + 12) / 12) / 2   # around 55-110 Hz
                    add(tone(f, int(beat * 0.45 * sr), 0.35), tb + beat / 2)
            if "p" in parts:
                third = 3 if is_min else 4
                for iv in (0, third, 7):
                    f = 440 * 2 ** ((croot + iv + 60 - 69) / 12)
                    add(tone(f, int(4 * beat * sr), 0.07), t0)
        bar0 += nb
    x = x / (np.abs(x).max() + 1e-9) * 0.8
    st = np.stack([x, x]).astype(np.float32)
    truth = {"bpm": bpm, "first_downbeat": lead_in, "bars": bars,
             "sections": [(l, b) for l, b, _ in structure]}
    return st, truth
