"""Decide, for every frame, the grid size and which painting crop fills each cell.

Grid size: each frame uses the coarsest grid (2x2 .. 16x16) whose cells can all be matched well, and a
finer grid, once needed, is held for half a second on each side so the grid doesn't flicker.

Cells:
- a cell keeps its crop from the previous frame while it still fits, so the picture is stable;
- edge cells (part black, part white) take a near-best crop, preferring famous paintings;
- flat cells (all black or all white) take the most textured crop of the right tone, so they show
  skies, fabric or foliage rather than empty canvas;
- a painting appears at most once per frame.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .config import GRID_H, GRID_W
from .search import DIM

GRIDS = (2, 4, 8, 16)
MAX_ERROR = 16.0  # mean RMS error a grid must stay under to be used
HOLD = 15  # frames a finer grid is kept on each side of where it is needed
CANDIDATES = 48  # distinct paintings considered per cell
KEEP_SLACK = 6.0  # a cell keeps its crop while within this RMS error of the best match
FLAT_SLACK = 24.0  # flat cells accept any crop this close to their tone, to allow texture
FLAT_STD = 10.0  # a cell whose pixels vary less than this is flat
TONE_STEP = 6  # grey-level spacing of the flat-cell pools
POOL_SIZE = 3000  # crops kept per grey level
# The video's pure black and white are mapped to these: paintings have neither.
BLACK, WHITE = 20, 235


@dataclass
class Plan:
    """The whole video: grid size per frame and, per frame, the crop index of each cell (row-major)."""

    grids: list
    cells: list

    def save(self, path):
        np.savez_compressed(path, grids=np.array(self.grids), cells=np.concatenate(self.cells))

    @classmethod
    def load(cls, path):
        data = np.load(path)
        grids = data["grids"].tolist()
        return cls(grids, np.split(data["cells"], np.cumsum([n * n for n in grids])[:-1]))


def soften(frames):
    """Map the frames' black and white to the darkest and lightest tones paintings actually have."""
    return (frames.astype(np.float32) * ((WHITE - BLACK) / 255) + BLACK).astype(np.uint8)


def split_cells(frame, n):
    """An n x n grid of cells, each resized to GRID_W x GRID_H, as (n*n, DIM) float32 vectors."""
    h, w = frame.shape[0] // n, frame.shape[1] // n
    cells = frame.reshape(n, h, n, w).transpose(0, 2, 1, 3).reshape(n * n, h, w)
    interpolation = cv2.INTER_AREA if w >= GRID_W else cv2.INTER_LINEAR
    return np.stack([cv2.resize(c, (GRID_W, GRID_H), interpolation=interpolation)
                     for c in cells]).reshape(n * n, DIM).astype(np.float32)


def choose_grids(frames, index, batch=64):
    """Grid size per frame: the coarsest one under MAX_ERROR, then finer grids widened by HOLD frames."""
    level = np.full(len(frames), len(GRIDS) - 1)
    for li, n in enumerate(GRIDS[:-1]):
        todo = np.flatnonzero(level == len(GRIDS) - 1)
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            cells = np.concatenate([split_cells(frames[f], n) for f in chunk])
            error = index.best_error(cells).reshape(len(chunk), n * n).mean(1)
            level[chunk[error < MAX_ERROR]] = li
    padded = np.pad(level, HOLD, mode="edge")
    held = [padded[f:f + 2 * HOLD + 1].max() for f in range(len(frames))]
    return [GRIDS[li] for li in held]


def crop_stats(crops, batch=500_000):
    """Per crop: mean tone, standard deviation, and texture (mean difference between neighbouring pixels)."""
    mean, std, texture = (np.empty(len(crops), np.float32) for _ in range(3))
    for start in range(0, len(crops), batch):
        c = crops[start:start + batch].astype(np.float32)
        grid = c.reshape(-1, GRID_H, GRID_W)
        stop = start + len(c)
        mean[start:stop], std[start:stop] = c.mean(1), c.std(1)
        texture[start:stop] = np.abs(np.diff(grid, axis=2)).mean((1, 2)) + np.abs(np.diff(grid, axis=1)).mean((1, 2))
    return mean, std, texture


def flat_pools(crops, painting_of, fame):
    """For each grey level: crops near that tone, best first (textured, famous), one per painting."""
    mean, std, texture = crop_stats(crops)
    score = texture * (1 + 0.5 * fame[painting_of])
    pools = {}
    for tone in range(0, 256, TONE_STEP):
        chosen = np.flatnonzero((np.abs(mean - tone) <= TONE_STEP) & (std <= FLAT_SLACK))
        chosen = chosen[np.argsort(-score[chosen])]
        _, first = np.unique(painting_of[chosen], return_index=True)
        pools[tone] = chosen[np.sort(first)][:POOL_SIZE]
    return pools


class Assigner:
    """Fills the cells of each frame, remembering the previous frame so cells can keep their crop."""

    def __init__(self, index, crops, fame):
        self.index = index
        self.crops = crops
        self.painting_of = index.painting_of
        self.fame = fame
        self.pools = flat_pools(crops, self.painting_of, fame)
        self.previous = None

    def error(self, crop, cell):
        return np.sqrt(((self.crops[crop].astype(np.float32) - cell) ** 2).mean())

    def frame(self, frame, n):
        """Crop index for each of the n*n cells of ``frame``."""
        cells = split_cells(frame, n)
        errors, candidates = self.index.top_distinct(cells, CANDIDATES)
        used, picks = set(), np.zeros(n * n, np.int64)
        # Cells with few good options choose first.
        for c in np.argsort(errors[:, 0] - errors[:, 4]):
            picks[c] = self.pick(cells[c], errors[c], candidates[c], used, c, n)
            used.add(self.painting_of[picks[c]])
        self.previous = picks
        return picks

    def pick(self, cell, errors, candidates, used, position, n):
        best = errors[0]
        flat = cell.std() < FLAT_STD
        free = lambda crop: self.painting_of[crop] not in used
        fallback = next(filter(free, candidates), candidates[0])

        if self.previous is not None and len(self.previous) == n * n:
            kept = self.previous[position]
            if free(kept) and self.error(kept, cell) <= best + (FLAT_SLACK if flat else KEEP_SLACK):
                return kept

        if flat:
            pool = self.pools[int(round(cell.mean() / TONE_STEP)) * TONE_STEP]
            return next((crop for crop in pool if free(crop) and self.error(crop, cell) <= best + FLAT_SLACK),
                        fallback)

        good = [crop for e, crop in zip(errors, candidates) if free(crop) and e <= best + KEEP_SLACK / 2]
        return max(good, key=lambda crop: self.fame[self.painting_of[crop]]) if good else fallback


def plan(frames, index, crops, fame):
    """The full Plan for ``frames`` (already passed through ``soften``)."""
    grids = choose_grids(frames, index)
    assigner = Assigner(index, crops, fame)
    return Plan(grids, [assigner.frame(f, n) for f, n in zip(frames, grids)])
