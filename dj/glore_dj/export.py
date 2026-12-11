"""Taking a mix to real decks: a rekordbox library file (beat grid + named hot cues, saved loops and memory
cues for every move) and a printable mix sheet."""
from __future__ import annotations

import html
from urllib.parse import quote
from xml.sax.saxutils import quoteattr

from .analyse import bar_time

SHORT_KEY = {"major": "", "minor": "m"}
CUE_COLOURS = {"A": (40, 226, 20), "B": (255, 140, 0), "C": (230, 40, 40), "D": (48, 90, 255)}


def _key(k: str) -> str:
    try:
        n, m = k.split()
        return n + SHORT_KEY[m]
    except Exception:
        return ""


def _loc(folder: str, filename: str) -> str:
    p = folder.replace("\\", "/").rstrip("/") + "/" + filename
    if len(p) > 1 and p[1] == ":":            # C:/Users/... (Windows)
        return "file://localhost/" + quote(p, safe="/:")
    return "file://localhost" + quote(p if p.startswith("/") else "/" + p, safe="/:")


def _clock(sec: float) -> str:
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def cues_for(D: dict, a: dict, moves: list[dict]) -> list[dict]:
    """Hot cues (A-D) and memory cues for one deck in one mix. Times are seconds in the original file."""
    cues = []
    start_src = D["segments"][0]["src"]
    if D.get("pre"):
        pr = D["pre"]
        cues.append({"hot": "A", "name": f"GLORE in: {pr['bars']}-bar loop ×{pr['times']}", "start": bar_time(a, pr["src"]),
                     "end": bar_time(a, pr["src"] + pr["bars"])})
    else:
        cues.append({"hot": "A", "name": "GLORE in: press PLAY here", "start": bar_time(a, start_src)})
    if D.get("post"):
        po = D["post"]
        cues.append({"hot": "B", "name": f"GLORE out: {po['bars']}-bar loop", "start": bar_time(a, po["src"]),
                     "end": bar_time(a, po["src"] + po["bars"])})
    swaps = [m for m in moves if m["deck"] == D["deck"] and m["control"] == "low" and m["deck_pos"] is not None
             and D["start_s"] - 0.01 <= m["t"] <= D["end_s"] + 0.01]
    for m, hot in zip(swaps, ("C", "D")):
        cues.append({"hot": hot, "name": "GLORE bass " + ("in" if m["value"] == 0 else "out"), "start": m["deck_pos"]})
    for m in moves:
        if m["deck"] != D["deck"] or m["deck_pos"] is None or m["control"] in ("load",):
            continue
        if not (D["start_s"] - 0.01 <= m["t"] <= D["end_s"] + 0.01):
            continue
        cues.append({"hot": None, "name": f"{m['clock'][:-2]} {m['text']}"[:120], "start": m["deck_pos"]})
    return cues


def rekordbox_xml(mix: dict, analyses: dict[str, dict], files: dict[str, str], folder: str) -> str:
    """mix: a plan with 'name'. files: track id -> file name on the DJ's computer. folder: where those files are."""
    plan = mix["plan"]
    ids = []
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<DJ_PLAYLISTS Version="1.0.0">',
           '  <PRODUCT Name="GLORE" Version="2.0" Company="GLORE"/>']
    rows = []
    for D in plan["tracks"]:
        if D["id"] in ids:
            continue
        ids.append(D["id"])
        a = analyses[D["id"]]
        tid = len(ids)
        fn = files.get(D["id"], D["title"] + ".mp3")
        r = [f'    <TRACK TrackID="{tid}" Name={quoteattr(D["title"])} Artist="" Kind="Audio File" '
             f'TotalTime="{int(a["duration"])}" AverageBpm="{a["bpm"]:.2f}" Tonality={quoteattr(_key(a["key"]))} '
             f'Comment={quoteattr("GLORE: " + a["camelot"])} Location={quoteattr(_loc(folder, fn))}>',
             f'      <TEMPO Inizio="{a["first_downbeat"]:.3f}" Bpm="{a["bpm"]:.2f}" Metro="4/4" Battito="1"/>']
        for c in cues_for(D, a, plan["moves"]):
            num = "ABCDEFGH".index(c["hot"]) if c["hot"] else -1
            typ = 4 if c.get("end") else 0
            colour = ""
            if c["hot"]:
                rr, gg, bb = CUE_COLOURS.get(c["hot"], (200, 200, 200))
                colour = f' Red="{rr}" Green="{gg}" Blue="{bb}"'
            end = f' End="{c["end"]:.3f}"' if c.get("end") else ""
            r.append(f'      <POSITION_MARK Name={quoteattr(c["name"])} Type="{typ}" Start="{max(0, c["start"]):.3f}"{end} '
                     f'Num="{num}"{colour}/>')
        r.append("    </TRACK>")
        rows += r
    out.append(f'  <COLLECTION Entries="{len(ids)}">')
    out += rows
    out.append("  </COLLECTION>")
    order = [ids.index(D["id"]) + 1 for D in plan["tracks"]]
    out += ['  <PLAYLISTS>', '    <NODE Type="0" Name="ROOT" Count="1">',
            f'      <NODE Name={quoteattr("GLORE – " + mix["name"])} Type="1" KeyType="0" Entries="{len(order)}">']
    out += [f'        <TRACK Key="{k}"/>' for k in order]
    out += ['      </NODE>', '    </NODE>', '  </PLAYLISTS>', '</DJ_PLAYLISTS>']
    return "\n".join(out) + "\n"


def sheet_html(mix: dict) -> str:
    """A printable running order + every move with its time."""
    plan = mix["plan"]
    e = html.escape
    tr = "".join(f"<tr><td>{i + 1}</td><td>{e(D['title'])}</td><td>Deck {D['deck']}</td><td>{D['native_bpm']:.1f}</td>"
                 f"<td>{e(D['camelot'])}</td><td>{D['pitch_pct']:+.1f}%</td><td>{_clock(D['start_s'])}</td></tr>"
                 for i, D in enumerate(plan["tracks"]))
    mv = "".join(f"<tr><td>{e(m['clock'][:-2])}</td><td>Deck {m['deck']}</td><td>{e(m['text'])}</td></tr>"
                 for m in plan["moves"])
    def glide(t):
        g = t.get("tempo")
        return f"; tempo glides {g['from_bpm']:g} → {g['to_bpm']:g} BPM over {g['to_bar'] - g['from_bar']:g} bars" if g else ""
    tx = "".join(f"<li>{e(plan['tracks'][t['from']]['title'])} → {e(plan['tracks'][t['to']]['title'])}: "
                 f"{t['kind'].replace('_', ' ')}, {t['bars']} bars — {e(t['why'])}{e(glide(t))}</li>" for t in plan["transitions"])
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{e(mix['name'])} – GLORE mix sheet</title>
<style>body{{font:14px system-ui,sans-serif;margin:24px;color:#111}}table{{border-collapse:collapse;width:100%;margin:12px 0}}
td,th{{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left;vertical-align:top}}h1{{margin:0 0 4px}}
.meta{{color:#555}}td:first-child{{font-variant-numeric:tabular-nums;white-space:nowrap}}</style></head><body>
<h1>{e(mix['name'])}</h1><div class="meta">{plan['bpm']:g} BPM to start · {_clock(plan['seconds'])} · {len(plan['tracks'])} tracks</div>
<h2>Running order</h2><table><tr><th>#</th><th>Track</th><th>Deck</th><th>BPM</th><th>Key</th><th>Pitch at start</th><th>In at</th></tr>{tr}</table>
<h2>Transitions</h2><ul>{tx}</ul>
<h2>Moves</h2><table><tr><th>Time</th><th>Deck</th><th>Do this</th></tr>{mv}</table></body></html>"""
