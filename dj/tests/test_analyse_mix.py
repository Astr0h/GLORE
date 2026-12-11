import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synth import make_track  # noqa: E402

from glore_dj.analyse import analyse, camelot_distance  # noqa: E402
from glore_dj.export import rekordbox_xml, sheet_html  # noqa: E402
from glore_dj.mix import plan_mix  # noqa: E402
from glore_dj.render import render  # noqa: E402

S1 = [("intro", 16, "kh"), ("main", 64, "khcbp"), ("breakdown", 16, "p"), ("main", 32, "khcbp"), ("outro", 16, "kh")]
S2 = [("intro", 32, "kh"), ("main", 64, "khcbp"), ("outro", 8, "kh")]


@pytest.fixture(scope="module")
def three():
    out, aud = [], {}
    for i, (bpm, root, minor, st) in enumerate([(124, 9, True, S1), (126, 4, True, S2), (125, 9, True, None)]):
        x, truth = make_track(bpm, root, minor, st, seed=i)
        a = analyse(x, title=f"T{i}")
        a["id"] = f"t{i}"
        out.append((a, truth))
        aud[a["id"]] = x
    return out, aud


def test_grid_key_and_structure(three):
    (a0, t0), (a1, t1), (a2, t2) = three[0]
    for a, t in ((a0, t0), (a1, t1), (a2, t2)):
        assert a["bpm"] == t["bpm"]
        assert abs(a["first_downbeat"] - t["first_downbeat"]) < 0.004
        assert a["bars"] == t["bars"]
    assert a0["key"] == "A minor" and a0["camelot"] == "8A"
    assert a1["camelot"][:-1] == "9"         # E minor or its relative G major: same Camelot number, mixes the same
    assert (a0["intro_end"], a0["outro_start"]) == (16, 128)
    assert (a1["intro_end"], a1["outro_start"]) == (32, 96)
    assert [s["label"] for s in a0["sections"]].count("breakdown") == 1


def test_camelot():
    assert camelot_distance("8A", "8A") == 0
    assert camelot_distance("8A", "9A") == 1 and camelot_distance("8A", "8B") == 1 and camelot_distance("12A", "1A") == 1
    assert camelot_distance("8A", "3B") >= 3


def test_plan_is_phrase_aligned_and_extends_short_parts(three):
    ans = [a for a, _ in three[0]]
    p = plan_mix(ans, bars=32)
    assert p["bpm"] == 124 and p["bpm_range"] == [124, 126]      # each track at its own speed
    t0, t1, t2 = p["tracks"]
    assert t0["post"] and t0["post"]["times"] == 2            # 16-bar outro looped to cover 32 bars
    assert t1["start"] == t0["start"] + t0["length"] - 32
    for tr in p["transitions"]:
        assert tr["at"] % 8 == 0 and tr["kind"] == "bass_swap"
    swaps = [m for m in p["moves"] if m["control"] == "low"]
    assert len(swaps) == 4 and swaps[0]["t"] == swaps[1]["t"]
    assert all(p["moves"][i]["t"] <= p["moves"][i + 1]["t"] for i in range(len(p["moves"]) - 1))


def test_render_keeps_the_beat_and_the_level(three):
    ans = [a for a, _ in three[0]][:2]
    p = plan_mix(ans, bars=16)
    mix, rep = render(p, three[1], {a["id"]: a for a in ans}, progress=lambda m: None)
    bn = p["bar_seconds"] * 44100
    r = np.array([np.sqrt(np.mean(mix[:, int(b * bn):int((b + 1) * bn)] ** 2)) for b in range(int(mix.shape[1] // bn))])
    db = 20 * np.log10(r + 1e-9)
    tr = p["transitions"][0]["at"]
    around = db[tr - 2:tr + 18]
    assert around.max() - around.min() < 4          # no hole, no pile-up through the handover
    a = analyse(mix)
    assert abs(a["bpm"] - p["bpm"]) < 0.05 and a["grid_confidence"] > 0.8


def test_exports(three):
    ans = [a for a, _ in three[0]]
    p = plan_mix(ans)
    m = {"name": "Set", "plan": p}
    xml = rekordbox_xml(m, {a["id"]: a for a in ans}, {a["id"]: f"{a['title']}.mp3" for a in ans}, "C:/Users/seosa/Music/GLORE")
    assert xml.count("<TRACK TrackID") == 3 and 'Num="0"' in xml and 'Type="4"' in xml
    assert "file://localhost/C:/Users/seosa/Music/GLORE/T0.mp3" in xml
    import xml.etree.ElementTree as ET
    ET.fromstring(xml)
    assert "BASS SWAP" in sheet_html(m)


def test_tempo_glides_between_tracks_and_keeps_the_grid():
    from glore_dj.mix import bpm_at
    from glore_dj.render import stretch_bars
    import scipy.signal as ss
    S = [("intro", 16, "kh"), ("main", 32, "khcbp"), ("outro", 16, "kh")]
    an = []
    for i, bpm in enumerate([122, 128]):
        x, _ = make_track(bpm, 9, True, S, seed=i)
        a = analyse(x, title=f"G{i}")
        a["id"] = f"g{i}"
        an.append(a)
    p = plan_mix(an, bars=16)
    tr = p["transitions"][0]
    assert tr["tempo"]["from_bpm"] == 122 and tr["tempo"]["to_bpm"] == 128
    assert tr["tempo"]["to_bar"] == tr["at"] + tr["bars"]                  # done as the old track leaves
    assert tr["tempo"]["to_bar"] - tr["tempo"]["from_bar"] == 48           # 6 BPM: ~8 bars per BPM
    assert bpm_at(p["tempo"], 0) == 122 and bpm_at(p["tempo"], p["bars"]) == 128
    assert any(m["control"] == "tempo" and "122 → 128" in m["text"] for m in p["moves"])
    assert p["tracks"][1]["pitch_pct"] < 0                                  # deck 2 comes in synced, slowed down
    # a steep glide on its own: every beat still on the grid
    x, _ = make_track(124, 9, True, [("m", 40, "khcbp")], lead_in=0.0, seed=1)
    sr = 44100
    in_bar = 240 / 124 * sr
    f = [1.0] * 8 + list(np.linspace(1, 1.05, 24)) + [1.05] * 8
    y = stretch_bars(x, in_bar, f)
    env = np.abs(ss.sosfilt(ss.butter(4, 120, "low", fs=sr, output="sos"), y.mean(0)))
    ref = np.abs(ss.sosfilt(ss.butter(4, 120, "low", fs=sr, output="sos"), x.mean(0)))
    w0 = ref[int(in_bar * 4) - 1500:int(in_bar * 4) + 1500]
    bias = np.argmax(w0 > 0.3 * w0.max()) - 1500
    outb = np.concatenate([[0], np.cumsum([in_bar / v for v in f])])
    err = []
    for b in range(1, 39):
        for q in range(4):
            i = int(outb[b] + q * in_bar / 4 / f[b])
            w = env[i - 1500:i + 1500]
            err.append((np.argmax(w > 0.3 * w.max()) - 1500 - bias) / sr * 1000)
    assert np.percentile(np.abs(err), 95) < 4 and np.abs(err).max() < 8
