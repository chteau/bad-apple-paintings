"""Paths and settings shared by every step of the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PAINTINGS = DATA / "paintings"
PAINTINGS_HD = DATA / "paintings_hd"
OUT = ROOT / "out"

VIDEO = RAW / "bad_apple.mp4"
FRAMES = DATA / "frames_256x192.npy"
INDEX = DATA / "paintings_index.json"
CROPS = DATA / "crops.npy"
CROPS_META = DATA / "crops_meta.npy"
HD_NEEDED = DATA / "hd_needed.json"

USER_AGENT = "bad-apple-paintings/0.1"

FPS = 30
# Every crop and every grid cell is compared as a GRID_W x GRID_H grayscale thumbnail (4:3, like the video).
GRID_W, GRID_H = 32, 24
