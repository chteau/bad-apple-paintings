"""Decode the Bad Apple!! video into small grayscale frames."""
import subprocess

import numpy as np

from .config import FRAMES

WIDTH, HEIGHT = 256, 192


def extract(video):
    """Save every frame of ``video`` as a (frames, 192, 256) uint8 array and return its shape."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"scale={WIDTH}:{HEIGHT}:flags=area,format=gray",
         "-f", "rawvideo", "-"],
        check=True, capture_output=True,
    ).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, HEIGHT, WIDTH)
    FRAMES.parent.mkdir(parents=True, exist_ok=True)
    np.save(FRAMES, frames)
    return frames.shape
