"""End to end against a local git remote: upload (like the web app) -> sync -> mix -> extend -> delete."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
from synth import make_track  # noqa: E402

from glore_dj import store  # noqa: E402

KEY = "test-key"
S1 = [("intro", 16, "kh"), ("main", 32, "khcbp"), ("outro", 16, "kh")]


@pytest.fixture()
def remote(tmp_path):
    r = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(r)], check=True)
    subprocess.run(["git", "-C", str(r), "config", "uploadpack.allowFilter", "true"], check=True)
    subprocess.run(["git", "-C", str(r), "config", "uploadpack.allowAnySHA1InWant", "true"], check=True)
    return "file://" + str(r)


def upload(remote, tmp_path, uid, x, name):
    from glore_dj.audio import save_wav
    f = save_wav(tmp_path / f"{uid}.wav", x)
    g = store.Branches(remote)
    tip = g.tip(store.UPLOADS)
    meta = json.dumps({"filename": name, "size": f.stat().st_size}).encode()
    assert g.write(store.UPLOADS, tip, {f"uploads/{uid}.audio": store.encrypt_bytes(f.read_bytes(), KEY),
                                         f"uploads/{uid}.json": store.encrypt_bytes(meta, KEY)})


def state(remote):
    g = store.Branches(remote)
    files = g.files(g.tip(store.STATE))
    return store.decrypt_json(g.read(files["state.json"]).decode(), KEY)


def test_upload_sync_mix_extend_delete(remote, tmp_path, monkeypatch):
    from glore_dj import cli
    monkeypatch.setattr(cli, "KEY", KEY)
    monkeypatch.setenv("GLORE_REMOTE", remote)
    a, _ = make_track(124, 9, True, S1, seed=1)
    b, _ = make_track(125, 4, True, S1, seed=2)
    upload(remote, tmp_path, "aaa111", a, "Artist One - First Track.wav")
    upload(remote, tmp_path, "bbb222", b, "Second Track.wav")
    cli.main(["sync"])
    st = state(remote)
    assert st["library"]["aaa111"]["status"] == "ready"
    assert st["library"]["aaa111"]["title"] == "First Track" and st["library"]["aaa111"]["artist"] == "Artist One"
    assert st["library"]["bbb222"]["analysis"]["bpm"] == 125
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"name": "Test mix", "ids": ["aaa111", "bbb222"], "bars": 16}))
    cli.main(["mix", "--spec", str(spec)])
    st = state(remote)
    (mid, m), = st["mixes"].items()
    assert m["name"] == "Test mix" and m["plan"]["moves"] and m["seconds"] > 60
    g = store.Branches(remote)
    files = g.files(g.tip(store.MEDIA))
    xml = store.decrypt_bytes(g.read(files[m["files"]["xml"]]), KEY).decode()
    assert "POSITION_MARK" in xml and "First%20Track.wav" in xml or "First Track.wav" in xml
    mp3 = store.decrypt_bytes(g.read(files[m["files"]["mp3"]]), KEY)
    assert mp3[:3] == b"ID3" or mp3[:2] == b"\xff\xfb"
    spec.write_text(json.dumps({"id": "aaa111", "intro": 32, "outro": 32}))
    cli.main(["extend", "--spec", str(spec)])
    st = state(remote)
    (eid, e), = st["edits"].items()
    assert e["bars_added"] == 32
    cli.main(["delete", "--ids", f"aaa111,{mid}"])
    st = state(remote)
    assert "aaa111" not in st["library"] and mid not in st["mixes"] and "bbb222" in st["library"]
    g = store.Branches(remote)
    assert "uploads/aaa111.audio" not in g.files(g.tip(store.UPLOADS))
    assert m["files"]["mp3"] not in g.files(g.tip(store.MEDIA))


def test_merge_keeps_both_runs_and_deletions():
    a = store.empty_state(); b = store.empty_state()
    a["mixes"]["m1"] = {"updated": 1}; b["mixes"]["m2"] = {"updated": 2}
    b["deleted"]["x"] = 5; a["library"]["x"] = {"updated": 9}
    m = store.merge_state(a, b)
    assert set(m["mixes"]) == {"m1", "m2"} and "x" not in m["library"]
