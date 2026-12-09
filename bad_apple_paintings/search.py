"""Nearest-crop search on the GPU.

Distances are per-pixel RMS errors on the 0-255 scale, between a cell of the frame and a crop, both as
GRID_W x GRID_H grayscale vectors.
"""
import numpy as np
import torch

from .config import GRID_H, GRID_W

DIM = GRID_W * GRID_H


class CropIndex:
    """All crop vectors resident on the GPU in fp16, searched by brute force.

    Vectors are scaled to 0..1 before the fp16 conversion: on the 0..255 scale, dot products of
    768-pixel vectors overflow fp16.
    """

    def __init__(self, crops, painting_of, chunk=400_000, device="cuda"):
        self.device = device
        self.painting_of = painting_of
        self.chunks, self.norms = [], []
        for start in range(0, len(crops), chunk):
            c = torch.from_numpy(np.array(crops[start:start + chunk])).to(device).half().div_(255)
            self.chunks.append(c)
            self.norms.append((c * c).sum(1, dtype=torch.float32))
        self.offsets = np.cumsum([0] + [len(c) for c in self.chunks])

    def _squared(self, queries):
        """Yield (squared distances, chunk offset) for each chunk, on the 0..1 scale."""
        q = torch.from_numpy(queries).to(self.device, torch.float32) / 255
        qn = (q * q).sum(1, keepdim=True)
        for c, cn, offset in zip(self.chunks, self.norms, self.offsets):
            yield qn + cn[None] - 2 * (q.half() @ c.T).float(), int(offset)

    @staticmethod
    def _to_rms(squared):
        return squared.clamp_min(0).sqrt() * 255 / np.sqrt(DIM)

    def best_error(self, queries, batch=256):
        """RMS error of the single best crop, for each query."""
        out = []
        for start in range(0, len(queries), batch):
            best = None
            for d, _ in self._squared(queries[start:start + batch]):
                d = d.min(1).values
                best = d if best is None else torch.minimum(best, d)
            out.append(self._to_rms(best).cpu().numpy())
        return np.concatenate(out)

    def top_distinct(self, queries, k, candidates=2048):
        """The k best crops from k different paintings, for each query.

        Returns (errors, crop indices), both (len(queries), k), best first. Rows can have fewer than k real
        matches if the ``candidates`` nearest crops come from fewer paintings; missing errors are inf.
        """
        vals, idxs = [], []
        for d, offset in self._squared(queries):
            v, i = d.topk(min(candidates, d.shape[1]), dim=1, largest=False)
            vals.append(v)
            idxs.append(i + offset)
        v, i = torch.cat(vals, 1), torch.cat(idxs, 1)
        order = v.argsort(1)
        v = self._to_rms(torch.gather(v, 1, order)).cpu().numpy()
        i = torch.gather(i, 1, order).cpu().numpy()

        errors = np.full((len(queries), k), np.inf, np.float32)
        crops = np.zeros((len(queries), k), np.int64)
        for row in range(len(queries)):
            _, first = np.unique(self.painting_of[i[row]], return_index=True)
            first = np.sort(first)[:k]  # best crop of each painting, in distance order
            errors[row, :len(first)], crops[row, :len(first)] = v[row, first], i[row, first]
        return errors, crops
