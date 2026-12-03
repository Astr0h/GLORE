"""The fit meter tells a vocal over its own music from the same vocal over broken music."""

import sys
from pathlib import Path

import numpy as np
import pedalboard as pb

sys.path.insert(0, str(Path(__file__).parent))
import song_fixture as s  # noqa: E402

from glore_engine import fitmeter, fxrack  # noqa: E402


def test_fit_meter_tells_good_from_broken():
    SR, n = s.SR, len(s.voc)
    bars = int(np.ceil(n / SR / s.BAR))
    kit = fxrack.make_kit("house", bars, SR, s.BPM)["full"][:, :n] * 1.5
    tonal = (fxrack.make_bass([9, 5, 0, 7] * bars, "house", SR, s.BPM)[:, :n] + np.stack([s.harm, s.harm])).astype(np.float32)
    v = np.stack([s.voc, s.voc])
    good = fitmeter.fit(v, kit + tonal, SR)
    up = pb.time_stretch(np.ascontiguousarray(tonal), SR, 1.0, pitch_shift_in_semitones=1.0)[:, :n]
    semitone = fitmeter.fit(v, kit + up, SR)
    late = fitmeter.fit(np.pad(v, ((0, 0), (int(s.BEAT / 3 * SR), 0)))[:, :n], kit + tonal, SR)
    assert good["harmony"] > semitone["harmony"] + 0.2
    assert good["rhythm"] > late["rhythm"] + 0.25
    assert good["score"] > max(semitone["score"], late["score"]) + 5
    assert len(good["worst_moments"]) == 5


def test_chop_riff_snaps_to_the_chords_and_synths_are_tuned():
    import librosa
    from glore_engine import fxrack
    assert fxrack.snap_to_chord(61, 9 + 12) == 60      # C# over A minor -> C
    assert fxrack.snap_to_chord(66, 5) == 65           # F# over F major -> F
    sr, bpm = 22050, 120
    t = np.arange(int(0.6 * sr)) / sr
    vowel = np.stack([0.3 * np.sin(2 * np.pi * 220 * t)] * 2).astype(np.float32)   # A3, held
    motif = [{"step": s_, "midi": m} for s_, m in ((0, 69), (4, 70), (8, 73), (16, 66), (20, 68))]
    x = fxrack.make_chop_riff(vowel, 57, motif, [21, 5, 21, 5], sr, bpm, "house")
    y = x.mean(0)
    f0, vo, _ = librosa.pyin(y, fmin=200, fmax=2000, sr=sr, hop_length=256)
    bar = len(f0) // 4
    pcs = lambda a, b: np.round(librosa.hz_to_midi(f0[a:b][vo[a:b]])).astype(int) % 12
    assert np.isin(pcs(0, bar), [9, 0, 4]).mean() > 0.85 and np.isin(pcs(bar, 2 * bar), [5, 9, 0]).mean() > 0.85
    # pitched transition sounds land on the song's root
    s = fxrack.make_synth("sub_drop", 1, sr, bpm, root=7)            # G
    spec = np.abs(np.fft.rfft(s.mean(0)[int(1.5 * sr):]))
    f = np.fft.rfftfreq(len(s.mean(0)[int(1.5 * sr):]), 1 / sr)[np.argmax(spec)]
    assert round(librosa.hz_to_midi(f)) % 12 == 7


def test_choose_chords_keeps_the_reading_that_fits_the_vocal():
    from glore_engine import songmap
    SR, n = s.SR, len(s.voc)
    v = np.stack([s.voc, s.voc])
    rng = np.random.default_rng(3)
    bad_bass = (rng.standard_normal(n) * 0.05).astype(np.float32)   # a song with no real bassline
    music = {"other": np.stack([s.harm, s.harm]), "bass": np.stack([bad_bass, bad_bass]),
             "drums": np.zeros((2, n), np.float32)}
    pick = songmap.choose_chords(v, music, SR, s.BPM, 0.0, "A minor", log=lambda m: None)
    assert pick["method"].startswith("all instruments")
    assert pick["score"] > 0.5 and len(pick["tried"]) >= 3
    assert [c for c in pick["chords"][:4]] == [21, 5, 0, 7]   # Am F C G, read from the instruments


def test_choose_chords_fixes_a_key_read_a_tone_off():
    from glore_engine import songmap
    import librosa
    SR, n = s.SR, len(s.voc)
    v = np.stack([s.voc, s.voc])
    low = librosa.effects.pitch_shift(s.harm, sr=SR, n_steps=-2).astype(np.float32)   # instruments read 2 low
    music = {"other": np.stack([low, low]), "drums": np.zeros((2, n), np.float32)}
    pick = songmap.choose_chords(v, music, SR, s.BPM, 0.0, "G minor", log=lambda m: None)
    assert pick["shift"] == 2, pick["tried"]
    assert pick["chords"][:4] == [21, 5, 0, 7]
