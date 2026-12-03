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
