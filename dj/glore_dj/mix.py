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
    mb = master_bpm(tracks, bpm)       # only used to line up half/double-time readings (and as the fixed tempo)
    fixed = bool(bpm)
    warnings = []
    decks = []
    for i, t in enumerate(tracks):
        nat = fold(t["bpm"], mb)
        decks.append({"id": t["id"], "title": t["title"], "deck": 1 + i % 2, "bpm": t["bpm"], "native_bpm": round(nat, 3),
                      "key": t["key"], "camelot": t["camelot"],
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
    tempo = tempo_curve(decks, transitions, mb if fixed else None)
    times = bar_times(tempo, total_bars)
    for D in decks:
        lo = min(bpm_at(tempo, b + 0.5) for b in range(D["start"], D["start"] + D["length"]))
        hi = max(bpm_at(tempo, b + 0.5) for b in range(D["start"], D["start"] + D["length"]))
        p0 = (bpm_at(tempo, D["start"]) / D["native_bpm"] - 1) * 100
        D["pitch_pct"] = round(p0, 2)
        D["pitch_range"] = [round((lo / D["native_bpm"] - 1) * 100, 2), round((hi / D["native_bpm"] - 1) * 100, 2)]
        worst = max(abs(x) for x in D["pitch_range"])
        if worst > 8:
            warnings.append(f"{D['title']}: plays up to {worst:.1f}% off its own tempo ({D['native_bpm']:g} BPM), it may sound stretched")
    _automate(decks, transitions)
    moves = _moves(decks, transitions, times, tempo)
    for D in decks:
        D["start_s"] = round(times[D["start"]], 3)
        D["end_s"] = round(times[D["start"] + D["length"]], 3)
    span = [bpm_at(tempo, b) for b in range(total_bars + 1)]
    return {"bpm": round(bpm_at(tempo, 0), 2), "bpm_range": [round(min(span), 2), round(max(span), 2)], "fixed": fixed,
            "tempo": tempo, "bar_times": [round(x, 4) for x in times], "bar_seconds": times[-1] / max(1, total_bars),
            "bars": total_bars, "style": style, "seconds": round(times[-1], 1), "warnings": warnings,
            "tracks": [{k: v for k, v in D.items() if k != "a"} for D in decks],
            "transitions": transitions, "moves": moves}


# ------------------------------------------------------------------ tempo: each track at its own speed, glides between
def tempo_curve(decks, transitions, fixed: float | None = None) -> list[list[float]]:
    """[[master bar, bpm], ...], linear between points. Every track plays at its own tempo; before a handover the
    playing track eases toward the next one's tempo (about 8 bars per BPM, 8-64 bars), finishing as it fades out,
    so the new track then runs at its own speed - what a DJ does with the tempo fader and SYNC."""
    if fixed:
        return [[0, float(fixed)]]
    kf = [[0, decks[0]["native_bpm"]]]
    floor = 0
    for tr in transitions:
        A, B = decks[tr["from"]], decks[tr["to"]]
        a, b = A["native_bpm"], B["native_bpm"]
        end = tr["at"] + tr["bars"]                     # the old track is gone here
        d = abs(b - a)
        if d < 0.05:
            floor = end
            continue
        length = min(64, max(8, math.ceil(d * 8 / 8) * 8))
        start = max(floor, end - length)
        kf += [[start, a], [end, b]]
        tr["tempo"] = {"from_bar": start, "to_bar": end, "from_bpm": a, "to_bpm": b}
        floor = end
    return kf


def bpm_at(tempo: list, bar: float) -> float:
    if bar <= tempo[0][0]:
        return float(tempo[0][1])
    for (x0, y0), (x1, y1) in zip(tempo, tempo[1:]):
        if bar < x1:
            return float(y0 + (y1 - y0) * (bar - x0) / (x1 - x0)) if x1 > x0 else float(y1)
    return float(tempo[-1][1])


def bar_times(tempo: list, bars: int) -> list[float]:
    """Seconds into the mix where each master bar starts (each bar at the tempo of its middle)."""
    out = [0.0]
    for b in range(bars):
        out.append(out[-1] + 240.0 / bpm_at(tempo, b + 0.5))
    return out


def time_at(times: list[float], bar: float) -> float:
    i = int(max(0, min(len(times) - 2, math.floor(bar))))
    return times[i] + (times[i + 1] - times[i]) * (bar - i)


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


def _moves(decks, transitions, times, tempo) -> list[dict]:
    """What to do on the decks and when. t = seconds into the mix; dur = how long the move takes."""
    mv = []

    def add(bar, deck, control, text, value=None, dur_bars=0.0, start_val=None, D=None, group=None):
        mv.append({"t": round(time_at(times, bar), 3), "bar": round(bar, 3), "deck": deck, "control": control, "text": text,
                   "value": value, "from": start_val, "dur": round(time_at(times, bar + dur_bars) - time_at(times, bar), 3),
                   "deck_pos": deck_pos(D, bar) if D is not None else None, "group": group})

    D0 = decks[0]
    add(0, D0["deck"], "load", f"Load “{D0['title']}” on Deck {D0['deck']} ({D0['native_bpm']:g} BPM): it is the tempo master at "
        f"{D0['native_bpm']:g} (tempo fader at 0%) with SYNC on. EQs at 12 o'clock, fader up.", D=D0)
    add(0, D0["deck"], "play", f"Press PLAY on Deck {D0['deck']}", D=D0)
    for tr in transitions:
        A, B = decks[tr["from"]], decks[tr["to"]]
        a, b = A["deck"], B["deck"]
        s, n, k = tr["at"], tr["bars"], tr["kind"]
        prep = max(A["start"] + 1, s - max(8, math.ceil(25 / (240.0 / bpm_at(tempo, s)))))
        cue = "hot cue A (the saved loop)" if B["pre"] else "hot cue A (the mix-in point)"
        add(prep, b, "load",
            f"Load “{B['title']}” on Deck {b} ({B['native_bpm']:g} BPM): SYNC on (it plays at {B['pitch_pct']:+.1f}% to match), fader down, LOW fully left, "
            f"MID/HIGH at 12 o'clock, TRIM {B['trim_db'] - A['trim_db']:+.0f} dB vs Deck {a}. Jump to {cue}.", D=B, group=f"t{tr['to']}")
        if B["pre"]:
            add(s, b, "play", f"Press PLAY on Deck {b} on the downbeat: the {B['pre']['bars']}-bar loop runs "
                f"×{B['pre']['times']}", D=B, group=f"t{tr['to']}")
            loop_end = s + B["pre"]["total"]
            add(loop_end, b, "loop", f"Exit the loop on Deck {b} (press LOOP / RELOOP-EXIT)", value=0, D=B, group=f"t{tr['to']}")
        else:
            add(s, b, "play", f"Press PLAY on Deck {b} on the downbeat", D=B, group=f"t{tr['to']}")
        tp = tr.get("tempo")
        if tp:
            p1 = (tp["to_bpm"] / A["native_bpm"] - 1) * 100
            add(tp["from_bar"], a, "tempo", f"Ease Deck {a}'s TEMPO fader slowly from 0% to {p1:+.1f}% "
                f"({tp['from_bpm']:g} → {tp['to_bpm']:g} BPM; {'pull it toward you' if p1 > 0 else 'push it away'}) over {tp['to_bar'] - tp['from_bar']:g} bars"
                + (f" — Deck {b} follows on SYNC" if tp["to_bar"] > s else ""),
                value=round(p1, 2), start_val=0.0, dur_bars=tp["to_bar"] - tp["from_bar"], D=A)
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
