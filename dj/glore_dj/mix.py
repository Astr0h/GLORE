"""Planning a mix: running order, one master tempo, where each track comes in and goes out (always on phrase
lines), how long the overlap is, which transition fits, which loops extend a short intro/outro, the
fader/EQ/filter automation, and the list of moves a DJ makes on the decks - with times.

Units: bars of the *master* tempo for the timeline, bars of the *track* for positions inside a track."""
from __future__ import annotations

import math
from statistics import median

from .analyse import bar_time, camelot_distance

KILL = -26.0          # dB: a DJ mixer's EQ fully left
TRANSITIONS = ("bass_swap", "filter", "echo_out")
LOUD_TARGET = -13.0   # dB: every track's loud parts brought to the same level (like Auto Gain)


def master_bpm(tracks: list[dict], want: float | None = None) -> float:
    if want:
        return float(want)
    return float(round(median(fold(t["bpm"], median(x["bpm"] for x in tracks)) for t in tracks), 1))


def fold(bpm: float, around: float) -> float:
    """A 64 BPM reading of a 128 track, or 174 vs 87: bring it next to the others."""
    while bpm < around / 1.5:
        bpm *= 2
    while bpm > around * 1.5:
        bpm /= 2
    return bpm


def auto_order(tracks: list[dict]) -> list[dict]:
    """Keep the first track; then each next one is the closest in key (Camelot), tempo and energy."""
    if len(tracks) < 3:
        return list(tracks)
    left = list(tracks[1:])
    out = [tracks[0]]
    while left:
        a = out[-1]

        def cost(b):
            d = camelot_distance(a["camelot"], b["camelot"]) if min(a["key_confidence"], b["key_confidence"]) > 0.15 else 1
            return 2.0 * max(0, d - 1) + d * 0.3 + abs(a["bpm"] - b["bpm"]) / 3.0
        nxt = min(left, key=cost)
        out.append(nxt)
        left.remove(nxt)
    return out


def _harmony(a: dict, b0: int, b1: int) -> float:
    vals = []
    for s in a["sections"]:
        lo, hi = max(b0, s["start"]), min(b1, s["end"])
        if hi > lo:
            vals += [s["harmony"]] * (hi - lo)
    return sum(vals) / len(vals) if vals else 0.0


def _out_point(a: dict, n: int) -> int:
    """Track bar where the outgoing track starts handing over (start of its outro, on a phrase line)."""
    if a["bars"] - a["outro_start"] >= 8:
        return int(a["outro_start"])
    p = max(a["intro_end"] + 8, a["bars"] - n)
    return max(0, (p // 8) * 8 if a["bars"] - (p // 8) * 8 >= 8 else p)


def _in_point(b: dict) -> int:
    """Track bar where the incoming track should be fully in (its first main part)."""
    return int(b["intro_end"]) if b["intro_end"] >= 8 else 0


def choose_transition(a: dict, b: dict, a_from: int, a_to: int, b_from: int, b_to: int) -> tuple[str, str]:
    conf = min(a.get("key_confidence", 1), b.get("key_confidence", 1))
    d = camelot_distance(a["camelot"], b["camelot"]) if conf > 0.15 else 0
    ha, hb = _harmony(a, a_from, a_to), _harmony(b, b_from, b_to)
    keys = f"{a['camelot']} → {b['camelot']}"
    if d <= 1:
        return "bass_swap", f"keys mix ({keys})"
    if min(ha, hb) < 0.3:
        return "bass_swap", f"keys differ ({keys}) but one side is drums only, so nothing clashes"
    if d == 2:
        return "filter", f"keys are two steps apart ({keys}): filter the old track away quickly"
    return "echo_out", f"keys clash ({keys}): short overlap, echo the old track out"


def plan_mix(tracks: list[dict], bars: int = 32, order: str = "given", bpm: float | None = None,
             style: str = "house") -> dict:
    """tracks: analyses (each with an 'id'). Returns the plan the renderer and the deck guide both follow."""
    if not tracks:
        raise ValueError("no tracks")
    tracks = auto_order(tracks) if order == "auto" else list(tracks)
    mb = master_bpm(tracks, bpm)
    bar_s = 240.0 / mb
    warnings = []
    decks = []
    for i, t in enumerate(tracks):
        nat = fold(t["bpm"], mb)
        ratio = mb / nat
        if abs(ratio - 1) > 0.08:
            warnings.append(f"{t['title']}: {nat:.1f} BPM played at {mb:g} ({(ratio - 1) * 100:+.1f}%) will sound stretched")
        decks.append({"id": t["id"], "title": t["title"], "deck": 1 + i % 2, "bpm": t["bpm"], "native_bpm": nat,
                      "ratio": ratio, "pitch_pct": round((ratio - 1) * 100, 2), "key": t["key"], "camelot": t["camelot"],
                      "trim_db": round(LOUD_TARGET - t["loudness_db"], 1), "a": t,
                      "first": 0, "last": t["bars"], "pre": None, "post": None, "tail": i == len(tracks) - 1})
    transitions = []
    # decide every handover first (it fixes where each track starts and ends)
    for i in range(len(decks) - 1):
        A, B = decks[i], decks[i + 1]
        a, b = A["a"], B["a"]
        n = int(bars)
        a_out = _out_point(a, n)
        b_in = _in_point(b)
        kind, why = choose_transition(a, b, a_out, a_out + n, max(0, b_in - n), b_in)
        if kind == "echo_out":
            n = 8
        elif kind == "filter":
            n = min(n, 16)
        a_end = a_out + n
        b_start = b_in - n
        transitions.append({"from": i, "to": i + 1, "kind": kind, "why": why, "bars": n,
                            "a_out": a_out, "a_end": a_end, "b_start": b_start, "b_in": b_in})
        A["last"] = a_end
        B["first"] = b_start
    # the edits: which track bars play, in order; loops stretch a short intro/outro (on real decks: a saved loop)
    for D in decks:
        a = D["a"]
        segs = []
        first, last = D["first"], D["last"]
        if first < 0:
            need = -first
            unit = 8 if need % 8 == 0 and _in_point(a) >= 8 else 4
            reps = math.ceil(need / unit)
            segs += [{"src": 0, "bars": unit, "loop": True} for _ in range(reps)]
            extra = reps * unit - need       # (only if the intro isn't on a 4-bar line) start that far into the loop
            if extra:
                segs[0] = {"src": extra, "bars": unit - extra, "loop": True}
            D["pre"] = {"src": 0, "bars": unit, "times": reps, "total": need}
            first = 0
        body_end = min(last, a["bars"])
        before = sum(sg["bars"] for sg in segs)
        segs.append({"src": first, "bars": body_end - first, "loop": False})
        D["body_rel_end"] = before + body_end - first      # track-relative bar where the body ends
        if last > a["bars"]:
            need = last - a["bars"]
            unit = 8 if need % 8 == 0 and a["bars"] >= 16 else 4
            reps = math.ceil(need / unit)
            for r in range(reps):
                segs.append({"src": a["bars"] - unit, "bars": unit if r < reps - 1 else need - unit * (reps - 1), "loop": True})
            D["post"] = {"src": a["bars"] - unit, "bars": unit, "times": reps}
        D["segments"] = [s for s in segs if s["bars"] > 0]
        D["length"] = sum(s["bars"] for s in D["segments"])
    # place on the master timeline
    t0 = 0
    for i, D in enumerate(decks):
        D["start"] = t0
        if i < len(transitions):
            t0 = D["start"] + D["length"] - transitions[i]["bars"]
    for tr in transitions:
        tr["at"] = decks[tr["to"]]["start"]
    total_bars = decks[-1]["start"] + decks[-1]["length"]
    _automate(decks, transitions)
    moves = _moves(decks, transitions, bar_s)
    for D in decks:
        D["start_s"] = round(D["start"] * bar_s, 3)
        D["end_s"] = round((D["start"] + D["length"]) * bar_s, 3)
    return {"bpm": mb, "bar_seconds": bar_s, "bars": total_bars, "style": style,
            "seconds": round(total_bars * bar_s, 1), "warnings": warnings,
            "tracks": [{k: v for k, v in D.items() if k != "a"} for D in decks],
            "transitions": transitions, "moves": moves}


def _automate(decks, transitions):
    """Fader / EQ / filter / echo keyframes, [master bar, value], for every deck."""
    for D in decks:
        D["auto"] = {"fader": [], "low": [], "mid": [], "high": [], "filter": [], "echo": []}
    first = decks[0]["auto"]
    first["fader"] += [[0, 1.0]]
    for tr in transitions:
        A, B = decks[tr["from"]], decks[tr["to"]]
        s, n, k = tr["at"], tr["bars"], tr["kind"]
        a, b = A["auto"], B["auto"]
        if k == "echo_out":
            b["low"] += [[s, KILL]]
            b["fader"] += [[s, 0.0], [s + n / 2, 1.0]]
            b["low"] += [[s + n, KILL], [s + n, 0.0]]
            a["echo"] += [[s + n - 1, s + n]]               # echo on for the last bar, then the fader closes
            a["fader"] += [[s + n, 1.0], [s + n, 0.0]]
            a["low"] += [[s + n - 2, 0.0], [s + n - 1, KILL]]
        else:
            q = n / 4
            b["low"] += [[s, KILL]]
            b["mid"] += [[s, -6.0 if k == "filter" else 0.0]]
            b["fader"] += [[s, 0.0], [s + q, 1.0]]
            b["low"] += [[s + 2 * q, KILL], [s + 2 * q, 0.0]]          # the bass swap, on a phrase line
            a["low"] += [[s + 2 * q, 0.0], [s + 2 * q, KILL]]
            if k == "filter":
                a["filter"] += [[s + q, 0.0], [s + 3 * q, 0.6]]
                b["mid"] += [[s + 2 * q, -6.0], [s + 3 * q, 0.0]]
            else:
                a["high"] += [[s + 3 * q, 0.0], [s + n, -12.0]]
            a["fader"] += [[s + 3 * q, 1.0], [s + n, 0.0]]
    for D in decks:
        for c, kf in D["auto"].items():
            if c != "echo":
                kf.sort(key=lambda p: p[0])


def _clock(sec: float) -> str:
    sec = max(0.0, sec)
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


def deck_pos(D: dict, master_bar: float) -> float:
    """Seconds into the deck's own file at a master bar (what the deck display shows)."""
    rel = max(0.0, master_bar - D["start"])
    acc = 0.0
    for seg in D["segments"]:
        if rel < acc + seg["bars"] or seg is D["segments"][-1]:
            return round(bar_time(D["a"], seg["src"] + (rel - acc)), 3)
        acc += seg["bars"]
    return 0.0


def _moves(decks, transitions, bar_s) -> list[dict]:
    """What to do on the decks and when. t = seconds into the mix; dur = how long the move takes."""
    mv = []

    def add(bar, deck, control, text, value=None, dur_bars=0.0, start_val=None, D=None, group=None):
        mv.append({"t": round(bar * bar_s, 3), "bar": round(bar, 3), "deck": deck, "control": control, "text": text,
                   "value": value, "from": start_val, "dur": round(dur_bars * bar_s, 3),
                   "deck_pos": deck_pos(D, bar) if D is not None else None, "group": group})

    D0 = decks[0]
    add(0, D0["deck"], "load", f"Load “{D0['title']}” on Deck {D0['deck']}. Tempo {D0['native_bpm']:.1f} BPM → set the master to "
        f"{round(D0['native_bpm'] * D0['ratio'], 1)} with SYNC on. EQs at 12 o'clock, fader up.", D=D0)
    add(0, D0["deck"], "play", f"Press PLAY on Deck {D0['deck']}", D=D0)
    for tr in transitions:
        A, B = decks[tr["from"]], decks[tr["to"]]
        a, b = A["deck"], B["deck"]
        s, n, k = tr["at"], tr["bars"], tr["kind"]
        prep = max(A["start"] + 1, s - max(8, math.ceil(25 / bar_s)))
        cue = "hot cue A (the saved loop)" if B["pre"] else "hot cue A (the mix-in point)"
        add(prep, b, "load",
            f"Load “{B['title']}” on Deck {b}: SYNC on ({B['pitch_pct']:+.1f}%), fader down, LOW fully left, "
            f"MID/HIGH at 12 o'clock, TRIM {B['trim_db'] - A['trim_db']:+.0f} dB vs Deck {a}. Jump to {cue}.", D=B, group=f"t{tr['to']}")
        if B["pre"]:
            add(s, b, "play", f"Press PLAY on Deck {b} on the downbeat: the {B['pre']['bars']}-bar loop runs "
                f"×{B['pre']['times']}", D=B, group=f"t{tr['to']}")
            loop_end = s + B["pre"]["total"]
            add(loop_end, b, "loop", f"Exit the loop on Deck {b} (press LOOP / RELOOP-EXIT)", value=0, D=B, group=f"t{tr['to']}")
        else:
            add(s, b, "play", f"Press PLAY on Deck {b} on the downbeat", D=B, group=f"t{tr['to']}")
        if k == "echo_out":
            add(s, b, "fader", f"Slide Deck {b}'s fader up over {n // 2} bars", value=1.0, start_val=0.0, dur_bars=n / 2, D=B)
            add(s + n - 2, a, "low", f"Start pulling Deck {a}'s LOW down", value=KILL, start_val=0.0, dur_bars=1, D=A)
            add(s + n - 1, a, "fx", f"ECHO on Deck {a} (Beat FX: Echo, ¾ beat) — hold it", value=1, D=A)
            add(s + n, a, "fader", f"Cut Deck {a}'s fader and bring Deck {b}'s LOW back to 12 o'clock — the echo rings out",
                value=0.0, start_val=1.0, D=A, group="swap")
            add(s + n, b, "low", f"Deck {b} LOW back to 12 o'clock", value=0.0, start_val=KILL, D=B, group="swap")
        else:
            q = n / 4
            add(s, b, "fader", f"Slide Deck {b}'s fader up over {q:g} bars", value=1.0, start_val=0.0, dur_bars=q, D=B)
            if k == "filter":
                add(s + q, a, "filter", f"Turn Deck {a}'s FILTER slowly right (high-pass) over {2 * q:g} bars",
                    value=0.6, start_val=0.0, dur_bars=2 * q, D=A)
            add(s + 2 * q, a, "low", f"BASS SWAP: Deck {a} LOW fully left…", value=KILL, start_val=0.0, D=A, group="swap")
            add(s + 2 * q, b, "low", f"…and Deck {b} LOW to 12 o'clock, at the same time", value=0.0, start_val=KILL, D=B, group="swap")
            if k != "filter":
                add(s + 3 * q, a, "high", f"Ease Deck {a}'s HIGH down a little", value=-12.0, start_val=0.0, dur_bars=q, D=A)
            add(s + 3 * q, a, "fader", f"Slide Deck {a}'s fader down over {q:g} bars", value=0.0, start_val=1.0, dur_bars=q, D=A)
        if A["post"]:
            lp = A["start"] + A["body_rel_end"] - A["post"]["bars"]     # the deck reaches the outro loop's start
            add(lp, a, "loop", f"Press {A['post']['bars']}-bar LOOP on Deck {a} (hot cue B, the saved outro loop) "
                f"and let it run", value=1, D=A)
        add(s + n, a, "play", f"Stop Deck {a} (press PLAY) and reset its EQ/filter to 12 o'clock", value=0, D=A)
    mv.sort(key=lambda m: (m["t"], m["control"] != "load"))
    for i, m in enumerate(mv):
        m["id"] = i
        m["clock"] = _clock(m["t"])
    return mv
