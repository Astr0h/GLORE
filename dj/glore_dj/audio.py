"""Reading and writing audio. Everything inside GLORE is float32 stereo at 44.1 kHz, shape (2, n)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SR = 44100


def ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def load(path: str | Path, sr: int = SR) -> np.ndarray:
    """Any format ffmpeg reads (mp3, wav, flac, aiff, m4a...) -> (2, n) float32."""
    cmd = [ffmpeg(), "-v", "error", "-nostdin", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.float32)
    if len(x) < 4:
        raise ValueError(f"no audio in {Path(path).name}")
    return x.reshape(-1, 2).T.copy()


def save_wav(path: str | Path, x: np.ndarray, sr: int = SR) -> Path:
    import soundfile as sf
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1, 1).T, sr, subtype="PCM_16")
    return path


def save_mp3(path: str | Path, x: np.ndarray, sr: int = SR, kbps: int = 256) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.ascontiguousarray(np.clip(x, -1, 1).T.astype(np.float32)).tobytes()
    cmd = [ffmpeg(), "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-i", "-",
           "-codec:a", "libmp3lame", "-b:a", f"{int(kbps)}k", str(path)]
    subprocess.run(cmd, input=pcm, check=True, capture_output=True)
    return path


def mp3_kbps_for(seconds: float, max_mb: float = 90.0) -> int:
    """GitHub serves files up to 100 MB: pick the best bitrate that stays under that."""
    if seconds <= 0:
        return 256
    k = int(max_mb * 8 * 1024 / seconds)
    for b in (320, 256, 192, 160, 128, 112, 96):
        if b <= k:
            return b
    return 96


def mono(x: np.ndarray) -> np.ndarray:
    return (x.mean(0) if x.ndim == 2 else x).astype(np.float32)


def db(x: float) -> float:
    return float(20 * np.log10(max(float(x), 1e-9)))
