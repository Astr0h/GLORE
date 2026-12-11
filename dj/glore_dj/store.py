"""Where GLORE keeps things: three branches of the (public) GitHub repo, everything encrypted with the
GLORE key so only GLORE Web and the cloud runs can read it.

  glore-v2-uploads  your tracks, as the web app uploaded them      uploads/<id>.audio, uploads/<id>.json
  glore-v2-media    finished mixes / edits (mp3, rekordbox xml, sheet)
  glore-v2-state    state.json: the library (analyses), mixes, edits - what the web app shows

Writes are compare-and-swap (push --force-with-lease against the tip we read), so runs that finish at the
same time never wipe each other: the loser re-reads, merges and tries again."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

UPLOADS, MEDIA, STATE = "glore-v2-uploads", "glore-v2-media", "glore-v2-state"
ITER = 200_000


# ------------------------------------------------------------------ crypto (matches GLORE Web)
def _key(password: str, salt: bytes) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    return PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=ITER).derive(password.encode())


def encrypt_bytes(data: bytes, password: str) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, iv = os.urandom(16), os.urandom(12)
    return salt + iv + AESGCM(_key(password, salt)).encrypt(iv, data, None)


def decrypt_bytes(blob: bytes, password: str) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    return AESGCM(_key(password, blob[:16])).decrypt(blob[16:28], blob[28:], None)


def encrypt_json(obj, password: str) -> str:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, iv = os.urandom(16), os.urandom(12)
    ct = AESGCM(_key(password, salt)).encrypt(iv, json.dumps(obj, separators=(",", ":")).encode(), None)
    b = lambda x: base64.b64encode(x).decode()
    return json.dumps({"v": 2, "salt": b(salt), "iv": b(iv), "iter": ITER, "ct": b(ct)})


def decrypt_json(text: str, password: str):
    env = json.loads(text)
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    d = lambda x: base64.b64decode(x)
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    k = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=d(env["salt"]), iterations=int(env["iter"])).derive(password.encode())
    return json.loads(AESGCM(k).decrypt(d(env["iv"]), d(env["ct"]), None))


# ------------------------------------------------------------------ git branches without a full checkout
class Branches:
    """Read files from / write files to branches of one remote, fetching only what is needed."""

    def __init__(self, remote: str, workdir: str | None = None):
        self.remote = remote
        self.dir = Path(workdir or tempfile.mkdtemp(prefix="glore-git-"))
        if not (self.dir / ".git").exists():
            self._git("init", "-q")
            self._git("remote", "add", "origin", remote)
            self._git("config", "extensions.partialClone", "origin")
            self._git("config", "remote.origin.promisor", "true")
            self._git("config", "remote.origin.partialclonefilter", "blob:none")
            self._git("config", "user.name", "glore-bot")
            self._git("config", "user.email", "glore-bot@users.noreply.github.com")

    def _git(self, *args, input: bytes | None = None, check=True) -> str:
        r = subprocess.run(["git", "-C", str(self.dir), *args], input=input, capture_output=True)
        if check and r.returncode:
            raise RuntimeError(f"git {args[0]} failed: {r.stderr.decode(errors='replace')[-400:]}")
        return r.stdout.decode(errors="replace")

    def tip(self, branch: str) -> str | None:
        """Fetch the branch's newest commit and trees (no file contents). None if it doesn't exist yet."""
        r = subprocess.run(["git", "-C", str(self.dir), "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin",
                            f"+refs/heads/{branch}:refs/remotes/origin/{branch}"], capture_output=True)
        if r.returncode:
            err = r.stderr.decode(errors="replace")
            if "couldn't find remote ref" in err or "not our ref" in err:
                return None
            raise RuntimeError(f"git fetch {branch} failed: {err[-400:]}")
        return self._git("rev-parse", f"refs/remotes/origin/{branch}").strip()

    def files(self, commit: str | None) -> dict[str, str]:
        """path -> blob id"""
        if not commit:
            return {}
        out = {}
        for line in self._git("ls-tree", "-r", commit).splitlines():
            meta, path = line.split("\t", 1)
            out[path] = meta.split()[2]
        return out

    def read(self, blob: str) -> bytes:
        r = subprocess.run(["git", "-C", str(self.dir), "cat-file", "blob", blob], capture_output=True)
        if r.returncode:
            raise RuntimeError(f"couldn't read {blob[:8]}: {r.stderr.decode(errors='replace')[-300:]}")
        return r.stdout

    def write(self, branch: str, base: str | None, add: dict[str, bytes], remove: set[str] = frozenset(),
              message: str = "GLORE") -> bool:
        """New single-commit branch = base's files - remove + add. Fails (False) if someone moved the branch."""
        entries = {p: b for p, b in self.files(base).items() if p not in remove and p not in add}
        for p, data in add.items():
            entries[p] = self._git("hash-object", "-w", "--stdin", input=data).strip()
        idx = self.dir / ".git" / f"index-{branch}"
        env = {**os.environ, "GIT_INDEX_FILE": str(idx)}
        if idx.exists():
            idx.unlink()
        lines = "".join(f"100644 blob {b}\t{p}\n" for p, b in sorted(entries.items()))
        subprocess.run(["git", "-C", str(self.dir), "update-index", "--add", "--index-info"], input=lines.encode(),
                       env=env, check=True, capture_output=True)
        tree = subprocess.run(["git", "-C", str(self.dir), "write-tree"], env=env, check=True,
                              capture_output=True).stdout.decode().strip()
        commit = self._git("commit-tree", tree, "-m", message).strip()
        lease = f"--force-with-lease=refs/heads/{branch}:{base or ''}"
        r = subprocess.run(["git", "-C", str(self.dir), "push", "-q", lease, "origin", f"{commit}:refs/heads/{branch}"],
                           capture_output=True)
        if r.returncode:
            err = r.stderr.decode(errors="replace")
            if "stale info" in err or "rejected" in err or "fetch first" in err:
                return False
            raise RuntimeError(f"git push {branch} failed: {err[-400:]}")
        return True


# ------------------------------------------------------------------ the state file
def empty_state() -> dict:
    return {"version": 2, "updated": 0, "library": {}, "mixes": {}, "edits": {}, "deleted": {}, "runs": []}


def merge_state(ours: dict, theirs: dict) -> dict:
    """Combine two states written by overlapping runs: newest entry wins, deletions stick."""
    out = empty_state()
    out["deleted"] = {**theirs.get("deleted", {}), **ours.get("deleted", {})}
    for part in ("library", "mixes", "edits"):
        m = {}
        for src in (theirs, ours):
            for k, v in src.get(part, {}).items():
                if k in out["deleted"]:
                    continue
                if k not in m or v.get("updated", 0) >= m[k].get("updated", 0):
                    m[k] = v
        out[part] = m
    out["runs"] = sorted({r["id"]: r for r in theirs.get("runs", []) + ours.get("runs", [])}.values(),
                         key=lambda r: r.get("t", 0))[-30:]
    out["updated"] = time.time()
    return out
