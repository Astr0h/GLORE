"""GLORE v2 in the cloud (a free GitHub runner, no GPU): python -m glore_dj.cli <command> [options]

  sync                         analyse every newly uploaded track
  mix     --spec spec.json     {name, ids, order: given|auto, bars: 16|32, bpm?, folder?}
  extend  --spec spec.json     {id, intro: 32, outro: 32}   a DJ-friendly extended version of one track
  delete  --ids a,b            tracks, mixes or edits
  rename  --ids a --name "x"
  status                       just refresh what the web app sees

Needs GLORE_WEB_KEY and GLORE_REMOTE (an https git remote with a token)."""
from __future__ import annotations

import argparse
import subprocess
import json
import os
import re
import sys
import tempfile
import time
import traceback
import uuid
from pathlib import Path

from . import store
from .store import MEDIA, STATE, UPLOADS, Branches

KEY = os.environ.get("GLORE_WEB_KEY", "")


def log(*a):
    print(*a, flush=True)


def new_id() -> str:
    return uuid.uuid4().hex[:10]


def title_of(filename: str) -> tuple[str, str]:
    stem = re.sub(r"\.(mp3|wav|flac|aiff?|m4a|aac|ogg|opus)$", "", filename, flags=re.I)
    stem = re.sub(r"[_]+", " ", stem).strip()
    if " - " in stem:
        artist, title = stem.split(" - ", 1)
        return artist.strip(), title.strip()
    return "", stem


class Run:
    def __init__(self, remote: str, key: str):
        self.g = Branches(remote)
        self.key = key
        self.state_tip = self.g.tip(STATE)
        files = self.g.files(self.state_tip)
        self.state = self._read_state(files)
        self.media_add: dict[str, bytes] = {}
        self.media_remove: set[str] = set()
        self.upload_remove: set[str] = set()
        self.tmp = Path(tempfile.mkdtemp(prefix="glore-"))
        self._uploads = None

    def _read_state(self, files: dict) -> dict:
        if "state.json" not in files:
            return store.empty_state()
        try:
            return store.decrypt_json(self.g.read(files["state.json"]).decode(), self.key)
        except Exception:
            # the GLORE key changed since it was written: start a fresh one (tracks get re-analysed from the uploads)
            log("the saved state was locked with a different GLORE key: starting a fresh one")
            self.rekeyed = True
            return store.empty_state()

    # ---- uploads
    def uploads(self) -> dict[str, dict]:
        if self._uploads is None:
            tip = self.g.tip(UPLOADS)
            files = self.g.files(tip)
            out = {}
            for p, blob in files.items():
                m = re.match(r"uploads/([0-9a-z]+)\.(audio|json)$", p)
                if m:
                    out.setdefault(m.group(1), {})[m.group(2)] = blob
            self._uploads = {k: v for k, v in out.items() if "audio" in v}
        return self._uploads

    def upload_meta(self, uid: str) -> dict:
        u = self.uploads()[uid]
        if "json" in u:
            try:
                return json.loads(store.decrypt_bytes(self.g.read(u["json"]), self.key))
            except Exception:
                pass
        return {"filename": f"{uid}.mp3"}

    def audio(self, uid: str):
        from .audio import load
        cache = self.tmp / f"{uid}.npy"
        if cache.exists():
            import numpy as np
            return np.load(cache)
        meta = self.upload_meta(uid)
        ext = Path(meta.get("filename", "x.mp3")).suffix or ".mp3"
        raw = store.decrypt_bytes(self.g.read(self.uploads()[uid]["audio"]), self.key)
        f = self.tmp / f"{uid}{ext}"
        f.write_bytes(raw)
        x = load(f)
        f.unlink()
        import numpy as np
        np.save(cache, x)
        return x

    # ---- library
    def sync(self, only: list[str] | None = None):
        from .analyse import analyse
        lib = self.state["library"]
        for uid in sorted(self.uploads()):
            if uid in self.state["deleted"] or (only and uid not in only):
                continue
            it = lib.get(uid)
            if it and it.get("status") == "ready":
                continue
            meta = self.upload_meta(uid)
            artist, title = title_of(meta.get("filename", uid))
            it = {"id": uid, "title": meta.get("title") or title, "artist": meta.get("artist") or artist,
                  "filename": meta.get("filename", uid), "size": meta.get("size"), "added": meta.get("added", time.time()),
                  "status": "analysing"}
            log(f"listening to {it['filename']}")
            t0 = time.time()
            try:
                try:
                    x = self.audio(uid)
                except Exception as e:
                    if "InvalidTag" in type(e).__name__ or "decrypt" in str(e).lower():
                        raise RuntimeError("this upload was encrypted with a different GLORE key: delete it and upload it again")
                    raise
                a = analyse(x, title=it["title"])
                it.update(status="ready", analysis=a)
                log(f"  {a['bpm']:g} BPM · {a['key']} ({a['camelot']}) · {a['bars']} bars · intro {a['intro_end']} · "
                    f"outro from {a['outro_start']} · {time.time() - t0:.0f}s")
            except Exception as e:
                traceback.print_exc()
                it.update(status="error", error=f"{type(e).__name__}: {e}"[:300])
            it["updated"] = time.time()
            lib[uid] = it

    def analysis(self, uid: str) -> dict:
        it = self.state["library"].get(uid)
        if not it or it.get("status") != "ready":
            self.sync([uid])
            it = self.state["library"].get(uid)
        if not it or it.get("status") != "ready":
            raise RuntimeError(f"track {uid} couldn't be analysed: {(it or {}).get('error', 'not uploaded')}")
        return {**it["analysis"], "id": uid, "title": it["title"]}

    # ---- mixes
    def mix(self, spec: dict):
        from .audio import mp3_kbps_for, save_mp3
        from .export import rekordbox_xml, sheet_html
        from .mix import plan_mix
        from .render import render
        ids = [i for i in spec.get("ids", []) if i]
        if len(ids) < 2:
            raise RuntimeError("pick at least two tracks")
        an = [self.analysis(i) for i in ids]
        plan = plan_mix(an, bars=int(spec.get("bars") or 32), order=spec.get("order", "given"),
                        bpm=float(spec["bpm"]) if spec.get("bpm") else None)
        name = (spec.get("name") or "").strip() or f"Mix {time.strftime('%d %b %H:%M')}"
        log(f"mix “{name}”: {len(an)} tracks at {plan['bpm']:g} BPM, {plan['seconds'] / 60:.1f} min")
        for t in plan["transitions"]:
            log(f"  {plan['tracks'][t['from']]['title']} → {plan['tracks'][t['to']]['title']}: {t['kind']} "
                f"({t['bars']} bars) — {t['why']}")
        for w in plan["warnings"]:
            log(f"  note: {w}")
        audio = {i: self.audio(i) for i in dict.fromkeys(ids)}
        amap = {a["id"]: a for a in an}
        mixed, rep = render(plan, audio, amap, progress=log)
        mid = new_id()
        mp3 = save_mp3(self.tmp / "mix.mp3", mixed, kbps=mp3_kbps_for(rep["seconds"]))
        lib = self.state["library"]
        entry = {"id": mid, "name": name, "plan": plan, "ids": ids, "seconds": rep["seconds"], "bpm": plan["bpm"]}
        files_on_pc = {i: lib[i]["filename"] for i in ids}
        folder = spec.get("folder") or "C:/Users/seosa/Music/GLORE"
        xml = rekordbox_xml(entry, amap, files_on_pc, folder)
        sheet = sheet_html(entry)
        base = f"mixes/{mid}"
        self.media_add[f"{base}/mix.mp3"] = store.encrypt_bytes(mp3.read_bytes(), self.key)
        self.media_add[f"{base}/rekordbox.xml"] = store.encrypt_bytes(xml.encode(), self.key)
        self.media_add[f"{base}/sheet.html"] = store.encrypt_bytes(sheet.encode(), self.key)
        entry.update(created=time.time(), updated=time.time(), folder=folder,
                     files={"mp3": f"{base}/mix.mp3", "xml": f"{base}/rekordbox.xml", "sheet": f"{base}/sheet.html"})
        self.state["mixes"][mid] = entry
        log(f"done: {rep['seconds'] / 60:.1f} min mix")

    def extend(self, spec: dict):
        from .audio import save_mp3
        from .export import rekordbox_xml
        from .render import render
        uid = spec["id"]
        a = self.analysis(uid)
        want_in, want_out = int(spec.get("intro", 32)), int(spec.get("outro", 32))
        segs = []
        intro = a["intro_end"] if a["intro_end"] >= 4 else 0
        if want_in > intro:
            unit = 8 if a["bars"] >= 16 else 4
            reps = -(-(want_in - intro) // unit)
            segs += [{"src": 0, "bars": unit, "loop": True} for _ in range(reps)]
        segs.append({"src": 0, "bars": a["bars"], "loop": False})
        outro = a["bars"] - a["outro_start"]
        post = None
        if want_out > outro:
            unit = 8 if a["bars"] >= 16 else 4
            reps = -(-(want_out - outro) // unit)
            segs += [{"src": a["bars"] - unit, "bars": unit, "loop": True} for _ in range(reps)]
            post = reps
        bar_s = a["bar_seconds"]
        n = sum(s["bars"] for s in segs)
        D = {"id": uid, "title": a["title"], "deck": 1, "ratio": 1.0, "pitch_pct": 0.0, "trim_db": 0.0, "start": 0,
             "segments": segs, "length": n, "tail": post is None,
             "auto": {"fader": [[0, 1.0]], "low": [], "mid": [], "high": [], "filter": [], "echo": []}}
        from .mix import bar_times
        tempo = [[0, 240.0 / bar_s]]          # the track's own speed: nothing is stretched
        plan = {"bpm": a["bpm"], "bar_seconds": bar_s, "bars": n, "tracks": [D], "transitions": [], "moves": [],
                "tempo": tempo, "bar_times": bar_times(tempo, n)}
        x, rep = render(plan, {uid: self.audio(uid)}, {uid: a}, progress=log)
        eid = new_id()
        it = self.state["library"][uid]
        title = f"{a['title']} (GLORE Extended Mix)"
        fn = f"{(it.get('artist') + ' - ') if it.get('artist') else ''}{title}.mp3"
        mp3 = save_mp3(self.tmp / "edit.mp3", x, kbps=320)
        # its own grid: the edit starts on a downbeat
        ea = {**a, "first_downbeat": 0.0, "duration": rep["seconds"], "id": eid}
        dD = {**D, "id": eid, "segments": [{"src": 0, "bars": n, "loop": False}], "start_s": 0, "end_s": rep["seconds"],
              "native_bpm": a["bpm"], "camelot": a["camelot"]}
        xml = rekordbox_xml({"name": title, "plan": {**plan, "tracks": [dD]}}, {eid: ea}, {eid: fn},
                            spec.get("folder") or "C:/Users/seosa/Music/GLORE")
        base = f"edits/{eid}"
        self.media_add[f"{base}/edit.mp3"] = store.encrypt_bytes(mp3.read_bytes(), self.key)
        self.media_add[f"{base}/rekordbox.xml"] = store.encrypt_bytes(xml.encode(), self.key)
        added_in = n - a["bars"]
        self.state["edits"][eid] = {"id": eid, "of": uid, "title": title, "filename": fn, "seconds": rep["seconds"],
                                    "bars_added": added_in, "intro": want_in, "outro": want_out, "created": time.time(),
                                    "updated": time.time(), "files": {"mp3": f"{base}/edit.mp3", "xml": f"{base}/rekordbox.xml"}}
        log(f"done: {title}, {rep['seconds'] / 60:.1f} min (+{added_in} bars)")

    def delete(self, ids: list[str]):
        now = time.time()
        for i in ids:
            for part in ("library", "mixes", "edits"):
                it = self.state[part].pop(i, None)
                if it:
                    log(f"deleted {part[:-1] if part != 'library' else 'track'} {it.get('title') or it.get('name') or i}")
                    for f in (it.get("files") or {}).values():
                        self.media_remove.add(f)
            if i in self.uploads():
                self.upload_remove |= {f"uploads/{i}.audio", f"uploads/{i}.json"}
            self.state["deleted"][i] = now

    def rename(self, i: str, name: str):
        for part, field in (("library", "title"), ("mixes", "name"), ("edits", "title")):
            if i in self.state[part]:
                self.state[part][i][field] = name
                self.state[part][i]["updated"] = time.time()

    # ---- publishing
    def publish(self, record: dict):
        if self.upload_remove:
            for _ in range(5):
                tip = self.g.tip(UPLOADS)
                if self.g.write(UPLOADS, tip, {}, self.upload_remove, "GLORE: remove deleted tracks"):
                    break
                time.sleep(2)
        if self.media_add or self.media_remove:
            for _ in range(5):
                tip = self.g.tip(MEDIA)
                if self.g.write(MEDIA, tip, self.media_add, self.media_remove, "GLORE media"):
                    break
                time.sleep(2)
            else:
                raise RuntimeError("couldn't save the mix files (the branch kept moving)")
        self.state["runs"] = (self.state.get("runs", []) + [record])[-30:]
        for _ in range(6):
            tip = self.g.tip(STATE)
            files = self.g.files(tip)
            theirs = self._read_state(files)
            merged = store.merge_state(self.state, theirs) if tip != self.state_tip else {**self.state, "updated": time.time()}
            if self.g.write(STATE, tip, {"state.json": store.encrypt_json(merged, self.key).encode()}, set(), "GLORE state"):
                self.state = merged
                return
            time.sleep(2)
        raise RuntimeError("couldn't save the state (too many runs at once?)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="glore")
    ap.add_argument("command", choices=["sync", "mix", "extend", "delete", "rename", "status", "selftest"])
    ap.add_argument("--spec", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--name", default="")
    a = ap.parse_args(argv)
    if not KEY:
        sys.exit("GLORE_WEB_KEY is missing")
    remote = os.environ.get("GLORE_REMOTE") or sys.exit("GLORE_REMOTE is missing")
    run = Run(remote, KEY)
    spec = {}
    if a.spec:
        p = Path(a.spec)
        txt = p.read_text() if p.exists() else a.spec
        spec = json.loads(txt) if txt.strip() else {}
    ids = [i for i in re.split(r"[,\s]+", a.ids) if i]
    record = {"id": os.environ.get("GITHUB_RUN_ID") or new_id(), "t": time.time(), "command": a.command, "ok": True,
              "message": ""}
    err = None
    if a.command == "selftest":
        return selftest(remote)
    try:
        if a.command in ("sync", "status", "mix", "extend"):
            run.sync()
        if a.command == "mix":
            run.mix(spec)
            record["message"] = f"mix ready: {spec.get('name') or ''}".strip()
        elif a.command == "extend":
            run.extend(spec)
            record["message"] = "extended version ready"
        elif a.command == "delete":
            run.delete(ids)
        elif a.command == "rename":
            for i in ids:
                run.rename(i, a.name)
    except Exception as e:
        traceback.print_exc()
        err = e
        record.update(ok=False, message=f"{type(e).__name__}: {e}"[:300])
    run.publish(record)
    if err:
        sys.exit(1)


def selftest(remote: str):
    """The whole cloud path on two made-up tracks, on a scratch copy of the branches; nothing of yours is touched."""
    import numpy as np
    from .analyse import analyse
    from .audio import save_wav
    from .export import rekordbox_xml
    from .mix import plan_mix
    from .render import render
    from .audio import save_mp3, load
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
    from synth import make_track
    t0 = time.time()
    st = [("intro", 16, "kh"), ("main", 32, "khcbp"), ("outro", 16, "kh")]
    xs = [make_track(124, 9, True, st, seed=1)[0], make_track(126, 4, True, st, seed=2)[0]]
    an = []
    for i, x in enumerate(xs):
        a = analyse(x, title=f"Selftest {i + 1}")
        a["id"] = f"s{i}"
        an.append(a)
        log(f"track {i + 1}: {a['bpm']:g} BPM, {a['key']}, intro {a['intro_end']}, outro from {a['outro_start']}")
    plan = plan_mix(an, bars=16)
    mixed, rep = render(plan, {a["id"]: x for a, x in zip(an, xs)}, {a["id"]: a for a in an}, progress=log)
    mp3 = save_mp3(Path(tempfile.mkdtemp()) / "t.mp3", mixed, kbps=192)
    back = load(mp3)
    assert abs(back.shape[1] / 44100 - rep["seconds"]) < 0.2, "mp3 length"
    xml = rekordbox_xml({"name": "t", "plan": plan}, {a["id"]: a for a in an}, {a["id"]: "x.mp3" for a in an}, "C:/x")
    assert "POSITION_MARK" in xml
    # git + encryption round trip on scratch branches
    g = Branches(remote)
    br = f"glore-v2-selftest-{new_id()}"
    data = store.encrypt_bytes(mp3.read_bytes(), KEY)
    assert g.write(br, None, {"a.bin": data}, set(), "selftest")
    tip = g.tip(br)
    assert store.decrypt_bytes(g.read(g.files(tip)["a.bin"]), KEY) == mp3.read_bytes()
    assert not g.write(br, None, {"b.bin": b"x"}, set(), "stale"), "compare-and-swap"
    subprocess.run(["git", "-C", str(g.dir), "push", "-q", "origin", f":refs/heads/{br}"], check=True)
    log(f"selftest OK in {time.time() - t0:.0f}s: analysis, mix ({rep['seconds']:.0f}s), mp3, rekordbox xml, encrypted git")
    del np, save_wav


if __name__ == "__main__":
    main()
