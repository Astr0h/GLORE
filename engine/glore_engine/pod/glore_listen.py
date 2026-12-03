"""GLORE's ears: three independent listeners, run on the GPU in their own venv.

    python glore_listen.py job.json

job: {"items": [{"name", "path", "group"}], "references": [paths of Fred tracks], "work": dir}

For each item:
  aesthetics   Meta Audiobox Aesthetics: production quality, production complexity, content enjoyment,
               content usefulness (1-10, trained on human ratings)
  clap         CLAP fingerprint: similarity to the average Fred track, and to text descriptions
               ("UK house music", "lo-fi hip hop", "cheesy infomercial music", ...)
  described    Qwen2-Audio describes 30 s windows as a producer would, in words
Prints GLORE_RESULT <json>.
"""

from __future__ import annotations

import json
import sys
import traceback

import numpy as np

LABELS = ["UK house music in the style of Fred again..", "deep house club track", "hip hop / rap track",
          "lo-fi chill beat", "ambient soundscape", "pop song", "cheesy 1960s infomercial background music",
          "amateur, messy, out of tune music", "glitchy AI-generated noise", "professional polished radio-ready track"]
PROMPT = ("You are an experienced music producer. Listen to this clip and answer briefly: "
          "1) genre and feel, 2) what instruments and drums you hear, 3) anything that sounds wrong, "
          "out of place, out of tune, off-beat, cluttered or amateur, 4) a score from 1 to 10 for how "
          "professional and release-ready it sounds.")


def load(path, sr):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def windows(y, sr, n=3, length=30.0):
    L = int(length * sr)
    if len(y) <= L:
        return [y]
    starts = np.linspace(0.2, 0.75, n) * (len(y) - L)
    return [y[int(s):int(s) + L] for s in starts]


def aesthetics(items, log):
    from audiobox_aesthetics.infer import initialize_predictor
    pred = initialize_predictor()
    import torch
    batch = []
    for it in items:  # hand it the audio itself, not a path (no torchaudio file loading involved)
        y = load(it["path"], 48000)
        batch.append({"path": torch.from_numpy(np.stack([y, y])), "sample_rate": 48000})
    out = pred.forward(batch)
    log(f"aesthetics done ({len(out)})")
    return [{k: round(float(v), 2) for k, v in o.items()} for o in out]


def clap(items, refs, log):
    import torch
    from transformers import ClapModel, ClapProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = ClapModel.from_pretrained("laion/larger_clap_music").to(dev).eval()
    proc = ClapProcessor.from_pretrained("laion/larger_clap_music")

    def emb(path):
        vs = []
        for w in windows(load(path, 48000), 48000, n=4, length=10.0):
            try:
                x = proc(audio=[w], sampling_rate=48000, return_tensors="pt").to(dev)
            except TypeError:
                x = proc(audios=[w], sampling_rate=48000, return_tensors="pt").to(dev)
            with torch.no_grad():
                v = m.get_audio_features(**x)[0]
            vs.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        v = np.mean(vs, 0)
        return v / np.linalg.norm(v)
    ref = np.mean([emb(p) for p in refs], 0)
    ref /= np.linalg.norm(ref)
    t = proc(text=LABELS, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        te = torch.nn.functional.normalize(m.get_text_features(**t), dim=-1).cpu().numpy()
    out = []
    for it in items:
        e = emb(it["path"])
        sims = te @ e
        probs = np.exp(sims * 100) / np.exp(sims * 100).sum()
        out.append({"like_fred": round(float(e @ ref), 3),
                    "sounds_like": {LABELS[i]: round(float(probs[i]), 2) for i in np.argsort(probs)[::-1][:3]}})
    log("clap done")
    del m
    torch.cuda.empty_cache()
    return out


def describe(items, log):
    import torch
    from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
    name = "Qwen/Qwen2-Audio-7B-Instruct"
    proc = AutoProcessor.from_pretrained(name)
    m = Qwen2AudioForConditionalGeneration.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    sr = proc.feature_extractor.sampling_rate
    out = []
    for it in items:
        y = load(it["path"], sr)
        notes = []
        for k, w in enumerate(windows(y, sr, n=2)):
            conv = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip"}, {"type": "text", "text": PROMPT}]}]
            text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            try:
                x = proc(text=text, audio=[w], sampling_rate=sr, return_tensors="pt", padding=True).to("cuda")
            except TypeError:
                x = proc(text=text, audios=[w], sampling_rate=sr, return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                g = m.generate(**x, max_new_tokens=220, do_sample=False)
            notes.append(proc.batch_decode(g[:, x.input_ids.shape[1]:], skip_special_tokens=True)[0].strip())
        out.append(notes)
        log(f"described {it['name']}")
    return out


if __name__ == "__main__":
    try:
        job = json.load(open(sys.argv[1], encoding="utf-8"))
        items, refs = job["items"], job["references"]
        log = lambda m: print(m, flush=True)
        res = {it["name"]: {"group": it["group"]} for it in items}
        for part, fn in (("aesthetics", lambda: aesthetics(items, log)), ("clap", lambda: clap(items, refs, log)),
                         ("described", lambda: describe(items, log))):
            try:
                for it, r in zip(items, fn()):
                    res[it["name"]][part] = r
            except Exception as e:
                traceback.print_exc()
                for it in items:
                    res[it["name"]][part] = {"error": str(e)[:300]}
        print("GLORE_RESULT " + json.dumps({"results": res}), flush=True)
    except Exception as e:
        traceback.print_exc()
        print("GLORE_ERROR " + json.dumps({"error": str(e)}), flush=True)
        sys.exit(1)
