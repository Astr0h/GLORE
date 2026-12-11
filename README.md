# GLORE v2 — DJ

Give GLORE your tracks (house, techno…) and it:

- **listens** to each one: tempo and beat grid, where bars and phrases start, key (Camelot), intro, outro, breakdowns;
- **builds mixes**: one master tempo, transitions on phrase lines (bass swap, filter, echo out — picked by key),
  short intros/outros stretched with loops so every handover has room;
- **makes extended versions** of a track (32-bar beat intro and outro);
- **teaches you the mix on real decks**: a *Practice* screen with an animated controller — the next knob, fader or
  button blinks a few seconds before you need it, with a countdown bar — plus a **rekordbox file** (beat grids, named hot
  cues, saved loops and a memory cue for every move) and a printable mix sheet.

It runs on free GitHub runners in this repo (no GPU, no other accounts). Everything it stores is encrypted with your key.

## Setup
1. Repo secret `GLORE_WEB_KEY` (Settings → Secrets and variables → Actions) — any long passphrase.
2. Open GLORE Web (GitHub Pages for this repo), paste a fine-grained GitHub token (Contents + Actions: read/write on this repo) and the same key.

## Using it with rekordbox
Put the same audio files in one folder on your PC (default `C:/Users/seosa/Music/GLORE`, change it on the New mix page),
download a mix's *rekordbox file*, then in rekordbox: Preferences → Advanced → Database → rekordbox xml → pick the file,
and drag the GLORE playlist from the "rekordbox xml" tree into your collection.

## Code
- `dj/glore_dj/` — `analyse.py` (grid, key, phrases), `mix.py` (plan + moves), `render.py` (the mixer), `export.py` (rekordbox, sheet), `store.py` + `cli.py` (encrypted branches, the cloud commands)
- `web/index.html` — GLORE Web
- `.github/workflows/glore.yml` — the runner; `glore-web.yml` publishes the web app

GLORE v1 (the AI producer) is kept on the `v1-final` branch.
