"""The producer's ears: one compact description of a song that a producer (human or AI) can plan from.

    m = build(vocal, sr, bpm, key, offset, music={"drums": d, "bass": b, "other": o})

Everything is in bars on the vocal's own grid (bar 0 = `offset` seconds). The map says what is where:
sections (verse / chorus / instrumental) with their energy, every sung phrase, the hook, the chorus
melody, the best held notes for sampling, how the vocal is delivered (sung or rapped) and, for a full
song, the original's chords and energy.
"""

from __future__ import annotations

import numpy as np

from . import chops


def _sections(act: np.ndarray, regions: list[tuple[int, int]], energy: np.ndarray) -> list[dict]:
    n = len(act)
    lab = ["instrumental"] * n
    for b in range(n):
        if act[b] > 0.25:
            lab[b] = "chorus" if any(a <= b < e for a, e in regions) else "verse"
    # absorb 1-bar blips into their neighbours
    for b in range(1, n - 1):
        if lab[b] != lab[b - 1] and lab[b] != lab[b + 1] and lab[b - 1] == lab[b + 1]:
            lab[b] = lab[b - 1]
    out, s = [], 0
    counts: dict[str, int] = {}
    for b in range(1, n + 1):
        if b == n or lab[b] != lab[s]:
            counts[lab[s]] = counts.get(lab[s], 0) + 1
            out.append({"name": f"{lab[s]} {counts[lab[s]]}", "kind": lab[s], "start": s, "bars": b - s,
                        "energy": round(float(energy[s:b].mean()), 2), "vocal": round(float(act[s:b].mean()), 2)})
            s = b
    return out


def build(vocal: np.ndarray, sr: int, bpm: float, key: str | None, offset: float = 0.0,
          music: dict[str, np.ndarray] | None = None, max_phrases: int = 70, chords: list[int] | None = None) -> dict:
    import librosa
    bar_s = 240.0 / bpm
    beat = 60.0 / bpm
    n_bars = max(1, int(np.ceil((vocal.shape[1] / sr - offset) / bar_s)))
    y = chops._mono(vocal, sr)
    act = chops.vocal_activity(vocal.mean(0), sr, bpm, offset, n_bars)
    full = None
    if music:
        full = sum(music.values())
        k = min(full.shape[1], vocal.shape[1])
        full = full[:, :k] + vocal[:, :k]
    struct = chops._mono(full, sr) if full is not None else y
    regions, _ = chops.find_chorus(struct, bpm, offset, n_bars, act)
    _, loud = chops.bar_features(struct, bpm, offset, n_bars)
    energy = np.clip(loud / (np.percentile(loud, 95) + 1e-9), 0, 1)
    to_bar = lambda t: round((t - offset) / bar_s, 3)

    iv = librosa.effects.split(y, top_db=34, frame_length=2048, hop_length=512)
    merged: list[list[float]] = []
    for s, e in iv:
        s, e = s / chops.ASR, e / chops.ASR
        if merged and s - merged[-1][1] < beat / 2:
            merged[-1][1] = e
        elif e - s > 0.12:
            merged.append([s, e])
    peak = max((float(np.sqrt(np.mean(y[int(s * chops.ASR):int(e * chops.ASR)] ** 2))) for s, e in merged), default=1.0) or 1.0
    in_chorus = lambda b: any(a <= b < e for a, e in regions)
    phrases = [{"bar": to_bar(s), "bars": round((e - s) / bar_s, 3),
                "loud": round(float(np.sqrt(np.mean(y[int(s * chops.ASR):int(e * chops.ASR)] ** 2))) / peak, 2),
                "chorus": bool(in_chorus(to_bar(s)))} for s, e in merged]
    if len(phrases) > max_phrases:  # keep the loudest, in order
        keep = sorted(sorted(range(len(phrases)), key=lambda i: -phrases[i]["loud"])[:max_phrases])
        phrases = [phrases[i] for i in keep]

    notes = chops.find_notes(y)
    sung_ratio, _ = chops.delivery(y)
    chorus_s = [(offset + a * bar_s, offset + b * bar_s) for a, b in regions]
    hook = chops.find_hook(y, bpm, chorus_s)
    for n in notes:
        n.in_chorus = any(a <= n.start < b for a, b in chorus_s)
    e_max = max((n.energy for n in notes), default=1.0) or 1.0
    best = sorted(notes, key=lambda n: -(min(n.end - n.start, 1.5) ** 0.5) * min(n.stability, 4) * (n.energy / e_max)
                  * (2.0 if n.in_chorus else 1.0))[:6]
    m = {"bpm": round(float(bpm), 2), "key": key, "bars": n_bars, "bar_seconds": round(bar_s, 3),
         "kind": "song" if music else "vocal",
         "delivery": {"sung": round(float(sung_ratio), 2), "style": "sung" if sung_ratio >= 0.3 else "rapped"},
         "sections": _sections(act, regions, energy),
         "vocal_per_bar": [round(float(a), 1) for a in act],
         "phrases": phrases,
         "hook": {"bar": to_bar(hook[0]), "bars": round((hook[1] - hook[0]) / bar_s, 3)} if hook else None,
         "held_notes": [{"bar": to_bar(n.start), "bars": round((n.end - n.start) / bar_s, 3), "midi": int(round(n.midi)),
                         "chorus": n.in_chorus} for n in sorted(best, key=lambda n: n.start)],
         "sung_notes": sorted({int(round(n.midi)) % 12 for n in notes})}
    first_chorus = regions[0][0] if regions else 0
    if chords is not None:   # chosen beforehand (choose_chords: whichever reading fits the vocal best)
        chords_pb = (list(chords) + [chords[-1]] * n_bars)[:n_bars] if chords else [9 + 12] * n_bars
        roots = [c % 12 for c in chords_pb]
    else:
        roots = bar_roots(music.get("bass") if music else None, notes, sr, bpm, offset, n_bars, key)
        harm = sum(v for k, v in music.items() if k not in ("drums", "bass")) if music else None
        chords_pb = bar_chords(roots, harm, sr, bpm, offset, key)
    m["roots"] = roots
    m["root_cycle"] = roots[first_chorus:first_chorus + 4] or roots[:4]
    m["chords_per_bar"] = [chops.NOTES[c % 12] + ("m" if c >= 12 else "") for c in chords_pb]
    m["_chords"] = chords_pb
    m["_chord_cycle"] = chords_pb[first_chorus:first_chorus + 4] or chords_pb[:4]
    m["bass_notes"] = "roots per bar as pitch classes (0 = C); the kit.bass line follows them wherever the lead plays"
    if music:
        harm = sum(v for k, v in music.items() if k != "drums")
        ch = chops.chord_track(harm, sr, bpm, offset, n_bars, key)
        m["original"] = {"chords": [chops.NOTES[r] + q for r, q in ch],
                         "energy_per_bar": [round(float(e), 1) for e in energy]}
    return m


def bar_roots(bass: np.ndarray | None, vocal_notes: list, sr: int, bpm: float, offset: float, n_bars: int,
              key: str | None) -> list[int | None]:
    """The harmony's root for each bar (pitch class): read from the original's bassline if there is one,
    otherwise the in-key chord that best fits what is sung in that stretch."""
    bar_s = 240.0 / bpm
    roots: list[int | None] = [None] * n_bars
    if bass is not None and float(np.max(np.abs(bass))) > 1e-4:
        import librosa
        y = chops._mono(bass, sr)
        f0, voiced, _ = librosa.pyin(y, fmin=30, fmax=220, sr=chops.ASR, hop_length=1024, frame_length=4096)
        rms = librosa.feature.rms(y=y, hop_length=1024, frame_length=4096)[0][:len(f0)]
        fps = chops.ASR / 1024
        for b in range(n_bars):
            a, e = int((offset + b * bar_s) * fps), int((offset + (b + 1) * bar_s) * fps)
            v = voiced[a:e]
            if v.sum() >= 3:
                pcs = np.round(librosa.hz_to_midi(f0[a:e][v])).astype(int) % 12
                w = np.bincount(pcs, weights=rms[a:e][v], minlength=12)
                roots[b] = int(np.argmax(w))
    else:
        dia = chops.diatonic_triads(key)
        tonic = chops.parse_key(key)[0]
        for b0 in range(0, n_bars, 2):                       # a chord per 2 bars
            t0, t1 = offset + b0 * bar_s, offset + (b0 + 2) * bar_s
            w = np.zeros(12)
            for n in vocal_notes:
                ov = min(n.end, t1) - max(n.start, t0)
                if ov > 0:
                    w[int(round(n.midi)) % 12] += ov
            if w.sum() > 0:
                best = max(dia, key=lambda c: sum(w[(c[0] + iv) % 12] for iv in chops.TRIADS[c[1]]) + (0.15 * w.sum() if c[0] == tonic else 0))
                roots[b0:b0 + 2] = [best[0]] * len(roots[b0:b0 + 2])
    last = next((r for r in roots if r is not None), chops.parse_key(key)[0])
    for i, r in enumerate(roots):                           # hold the last root through gaps
        if r is None:
            roots[i] = last
        last = roots[i]
    return roots


def bar_chords(roots: list[int], harmony: np.ndarray | None, sr: int, bpm: float, offset: float,
               key: str | None) -> list[int]:
    """Each bar's chord as root + 12 if minor. With the original's instruments, major/minor is heard from
    them (no key needed); otherwise it's taken from the key's own chords."""
    bar_s = 240.0 / bpm
    if harmony is not None and float(np.max(np.abs(harmony))) > 1e-4:
        import librosa
        y = chops._mono(harmony, sr)
        chroma = librosa.feature.chroma_cqt(y=y, sr=chops.ASR, hop_length=512)
        fps = chops.ASR / 512
        out = []
        for b, r in enumerate(roots):
            a, e = int((offset + b * bar_s) * fps), int((offset + (b + 1) * bar_s) * fps)
            c = chroma[:, a:e].mean(1) if e > a and a < chroma.shape[1] else np.ones(12)
            out.append(r + (12 if c[(r + 3) % 12] > c[(r + 4) % 12] else 0))
        return out
    dia = dict(chops.diatonic_triads(key))
    return [r + (12 if dia.get(r, "m" if chops.parse_key(key)[1] == "minor" else "") == "m" else 0) for r in roots]


def best_downbeat(harmony: np.ndarray, sr: int, bpm: float, offset: float) -> int:
    """Which of the 4 beats is bar 1: the one where the harmony changes at bar lines, not inside bars."""
    import librosa
    y = chops._mono(harmony, sr)
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y, margin=3), sr=chops.ASR, hop_length=512)
    fps, beat = chops.ASR / 512, 60.0 / bpm
    nb = int((len(y) / chops.ASR - offset) / beat) - 1
    vecs = []
    for i in range(nb):
        a, e = int((offset + i * beat) * fps), int((offset + (i + 1) * beat) * fps)
        v = chroma[:, a:e].mean(1)
        vecs.append(v / (np.linalg.norm(v) + 1e-9))
    vecs = np.array(vecs)
    if len(vecs) < 16:
        return 0
    change = 1 - (vecs[1:] * vecs[:-1]).sum(1)   # change[i] = between beat i and i+1
    score = [change[[i for i in range(k - 1, len(change), 4) if i >= 0]].mean() for k in range(4)]
    return int(np.argmax(score))


def triads_from_chroma(harmony: np.ndarray, sr: int, bpm: float, offset: float, n: int, per_bar: float = 1.0,
                       bass: np.ndarray | None = None) -> list[int]:
    """The best of the 24 major/minor triads for each stretch (bar or half bar), read from the instruments,
    root weighted towards the bassline's note. No key involved. Returns root + 12 if minor."""
    import librosa
    y = chops._mono(harmony, sr)
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y, margin=3), sr=chops.ASR, hop_length=512)
    bchroma = None
    if bass is not None and float(np.max(np.abs(bass))) > 1e-4:
        bchroma = librosa.feature.chroma_cqt(y=chops._mono(bass, sr), sr=chops.ASR, hop_length=512)
    fps, span = chops.ASR / 512, 240.0 / bpm * per_bar
    out, last = [], 9 + 12
    for i in range(n):
        a, e = int((offset + i * span) * fps), int((offset + (i + 1) * span) * fps)
        if e <= a or a >= chroma.shape[1]:
            out.append(last)
            continue
        c = chroma[:, a:e].mean(1)
        bc = bchroma[:, a:e].mean(1) if bchroma is not None and a < bchroma.shape[1] else np.zeros(12)
        if c.max() < 1e-3:
            out.append(last)
            continue
        best, bs = last, -1e9
        for r in range(12):
            for minor in (0, 1):
                tones = (0, 3 if minor else 4, 7)
                sc = sum(c[(r + t) % 12] for t in tones) - 0.5 * sum(c[(r + t) % 12] for t in range(12) if t not in tones) / 3
                sc += 0.8 * bc[r] / (bc.max() + 1e-9) if bc.max() > 0 else 0
                if sc > bs:
                    best, bs = r + 12 * minor, sc
        out.append(best)
        last = best
    return out


def plan_roots(plan: dict, roots: list[int], default_cycle: list[int] | None = None) -> list[int]:
    """Roots for every OUTPUT bar: wherever the lead vocal plays, the root from its source bar; elsewhere,
    the chorus's own chord cycle keeps going."""
    n = int(plan["bars"]) + 1
    out: list[int | None] = [None] * n
    for t in plan["tracks"]:
        if not t.get("guide"):
            continue
        for c in t["clips"]:
            if c["bars"] < 1 or c["src"] != "vocal":
                continue
            for b in range(int(np.floor(c["at"])), int(np.ceil(c["at"] + c["bars"]))):
                sb = int(np.floor(b - c["at"] + c["from"]))
                if 0 <= b < n and 0 <= sb < len(roots):
                    out[b] = roots[sb]
    cycle = default_cycle or (roots[:4] if roots else [9])
    return [r if r is not None else cycle[b % len(cycle)] for b, r in enumerate(out)]


def riff_loop(vocal: np.ndarray, sr: int, bpm: float, key: str | None, offset: float = 0.0, style: str = "house",
              seed: int = 0, bars: int = 4) -> np.ndarray | None:
    """The vocal-chop riff (the song's own melody, sampler-style) as a loop the producer can place anywhere."""
    bar = int(round(240.0 / bpm * sr))
    off = int(round(offset * sr))
    n_bars = int(np.ceil((vocal.shape[1] - off) / bar))
    padded = np.zeros((2, off + (n_bars + bars + 6) * bar), dtype=np.float32)
    padded[:, :vocal.shape[1]] = vocal
    layer, info = chops.make_chops(padded, sr, bpm, key, style=style, seed=seed, offset=offset, duck_under_vocal=0.0)
    start = off + (n_bars + (n_bars % 2) + 2) * bar      # an even bar, clear of the vocal's tail
    loop = layer[:, start:start + bars * bar]
    return loop.astype(np.float32) if float(np.max(np.abs(loop))) > 1e-4 else None


def choose_chords(vocal: np.ndarray, music: dict[str, np.ndarray] | None, sr: int, bpm: float, offset: float,
                  key: str | None, log=print) -> dict:
    """Read the chords several ways and keep the reading whose bass + pad agree best with the vocal
    (the fit meter decides, not a rule). Returns {offset, chords, method, score, tried}."""
    from . import fitmeter, fxrack
    beat = 60.0 / bpm
    n = vocal.shape[1]
    nbars = int(np.ceil((n / sr - offset) / (4 * beat))) + 2
    notes = chops.find_notes(chops._mono(vocal, sr))
    # judge on the ~48 s where the voice is busiest (the whole song is too slow to score 14 times)
    fs = fitmeter.SR
    bar_n = int(round(4 * beat * fs))
    win_bars = max(1, int(round(48.0 / (4 * beat))))
    vm = fitmeter._mono(vocal, sr)
    energy = np.array([float(np.mean(vm[int(offset * fs) + b * bar_n:int(offset * fs) + (b + 1) * bar_n] ** 2) or 0)
                       for b in range(nbars)])
    if len(energy) > win_bars:
        sums = np.convolve(np.nan_to_num(energy), np.ones(win_bars), "valid")
        b0 = int(np.argmax(sums))
    else:
        b0 = 0
    win_s = int(round((offset + b0 * 4 * beat) * fs))
    win_e = min(len(vm), win_s + win_bars * bar_n)
    vw = vm[win_s:win_e]
    pitch = fitmeter.sung_pitch(vw)
    cands = []
    ks = [0]
    if music:
        harm = sum(v for k, v in music.items() if k != "drums")
        try:
            kb = best_downbeat(harm, sr, bpm, offset)
            ks = sorted({0, kb})
        except Exception:
            pass
        for k in ks:
            o = offset + k * beat
            if "bass" in music:
                r = bar_roots(music["bass"], notes, sr, bpm, o, nbars, key)
                other = sum(v for kk, v in music.items() if kk not in ("drums", "bass"))
                cands.append((f"bassline, bar on beat {k + 1}", o, bar_chords(r, other, sr, bpm, o, key)))
            cands.append((f"all instruments, bar on beat {k + 1}", o,
                          triads_from_chroma(harm, sr, bpm, o, nbars, 1.0, bass=music.get("bass"))))
    for k in ks:
        o = offset + k * beat
        r = bar_roots(None, notes, sr, bpm, o, nbars, key)
        cands.append((f"from the sung melody, bar on beat {k + 1}", o, bar_chords(r, None, sr, bpm, o, key)))
    tried = []

    def score(name, o, ch):
        # bars of this reading that overlap the window, rendered and laid where they fall
        bs = max(0, int(np.floor((win_s / fs - o) / (4 * beat))))
        be = bs + win_bars + 2
        seg = list(ch[bs:be]) or [ch[-1] if ch else 21]
        mus = fxrack.make_chords(seg, "house", sr, bpm, "pad") * 3 + fxrack.make_bass([c % 12 for c in seg], "house", sr, bpm)
        mm = fitmeter._mono(mus, sr)
        start = int(round((o + bs * 4 * beat) * fs)) - win_s    # where the rendered bars start, relative to the window
        x = np.zeros(len(vw), dtype=np.float32)
        a, b = max(0, start), min(len(vw), start + len(mm))
        if b > a:
            x[a:b] = mm[a - start:b - start]
        h, _ = fitmeter.harmony(vw, x, pitch)
        tried.append({"method": name, "offset": o, "chords": list(ch), "score": None if not np.isfinite(h) else round(float(h), 3)})
        log(f"  chords {name}: fits {tried[-1]['score']}")
        return tried[-1]

    for name, o, ch in cands:
        score(name, o, ch)
    # a key read a tone off sounds fine on its own and wrong under the voice: try the best readings nudged
    heard0 = sorted([t for t in tried if t["score"] is not None and not t["method"].startswith("from the sung")],
                    key=lambda t: -t["score"])[:2]
    for t in heard0:
        for st in (-2, -1, 1, 2):
            score(f"{t['method']}, moved {st:+d} semitones", t["offset"],
                  [(c % 12 + st) % 12 + (12 if c >= 12 else 0) for c in t["chords"]])
    ok = [t for t in tried if t["score"] is not None]
    # the melody reading is a fallback: one chord droning under a voice always "fits", but it isn't the song
    heard = [t for t in ok if not t["method"].startswith("from the sung")]
    if heard and max(t["score"] for t in heard) >= 0.3:
        ok = heard
    best = max(ok, key=lambda t: t["score"]) if ok else tried[0]
    import re
    m = re.search(r"moved ([+-]\d+) semitones", best["method"])
    return {**best, "shift": int(m.group(1)) if m else 0,
            "tried": [{k: t[k] for k in ("method", "score")} for t in tried]}


def choose_tonic(vocal: np.ndarray, sr: int, bpm: float, offset: float, candidates=None, log=print) -> int:
    """The note to tune the kick (and transition sounds) to: a tuned kick is loud and long, so the vocal
    decides which of the 12 notes sits under it best (on the busiest 48 s)."""
    from . import fitmeter, fxrack
    fs = fitmeter.SR
    beat = 60.0 / bpm
    vm = fitmeter._mono(vocal, sr)
    bar_n = int(round(4 * beat * fs))
    win_bars = max(1, int(round(48.0 / (4 * beat))))
    o = int(offset * fs)
    nb = max(1, (len(vm) - o) // bar_n)
    e = np.array([float(np.mean(vm[o + b * bar_n:o + (b + 1) * bar_n] ** 2)) for b in range(nb)])
    b0 = int(np.argmax(np.convolve(e, np.ones(win_bars), "valid"))) if nb > win_bars else 0
    ws = o + b0 * bar_n
    vw = vm[ws:ws + win_bars * bar_n]
    pitch = fitmeter.sung_pitch(vw)
    scores = {}
    for r in (candidates if candidates is not None else range(12)):
        k = fxrack.make_kit("house", win_bars, sr, bpm, root=int(r))["kick"]
        km = fitmeter._mono(k, sr)[:len(vw)]
        x = np.zeros(len(vw), np.float32)
        x[:len(km)] = km
        h, _ = fitmeter.harmony(vw, x, pitch)
        scores[int(r)] = float(h) if np.isfinite(h) else -9.0
    best = max(scores, key=scores.get)
    log(f"  kick tuned to {chops.NOTES[best]} (fits {scores[best]:.2f}; " +
        ", ".join(f"{chops.NOTES[k]} {v:.2f}" for k, v in sorted(scores.items(), key=lambda kv: -kv[1])[:4]) + ")")
    return best
