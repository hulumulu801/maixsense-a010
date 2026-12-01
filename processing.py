"""Depth-only segmentation; no claim of semantic object recognition."""
from dataclasses import dataclass
import warnings
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from numpy.lib.stride_tricks import sliding_window_view

@dataclass(frozen=True)
class Region:
    near: float
    median: float
    area: int
    bbox: tuple
    point: tuple


def filter_depth(depth):
    # Exclude invalid neighbors from median; do not invent missing pixels.
    windows = sliding_window_view(np.pad(depth, 1, mode='edge'), (3, 3))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered', RuntimeWarning)
        filtered = np.nanmedian(windows, axis=(-2, -1))
    return np.where(np.isfinite(depth), filtered, np.nan).astype(np.float32)


def detect_regions(depth, min_mm=100, max_mm=2000, edge_mm=80, min_area=20, limit=5):
    """4-connected valid pixels, joined only across small depth changes.

    Distance = 10th percentile of each connected region, not a single noisy pixel.
    """
    valid = np.isfinite(depth) & (depth >= min_mm) & (depth <= max_mm)
    if not valid.any():
        return []
    ids = np.full(depth.shape, -1, dtype=np.int32)
    ids[valid] = np.arange(valid.sum())
    h = valid[:, :-1] & valid[:, 1:] & (np.abs(depth[:, :-1]-depth[:, 1:]) <= edge_mm)
    v = valid[:-1, :] & valid[1:, :] & (np.abs(depth[:-1, :]-depth[1:, :]) <= edge_mm)
    src = np.concatenate((ids[:, :-1][h], ids[:-1, :][v]))
    dst = np.concatenate((ids[:, 1:][h], ids[1:, :][v]))
    n = int(valid.sum())
    graph = coo_matrix((np.ones(src.size, dtype=np.uint8), (src, dst)), shape=(n,n)).tocsr()
    count, labels = connected_components(graph, directed=False)
    ys, xs = np.nonzero(valid)
    counts = np.bincount(labels, minlength=count)
    regions = []
    for i in np.flatnonzero(counts >= min_area):
        mask = labels == i
        y, x = ys[mask], xs[mask]
        values = depth[y, x]
        near = float(np.percentile(values, 10))
        k = int(np.argmin(np.abs(values-near)))
        regions.append(Region(near, float(np.median(values)), len(values),
                              (int(x.min()), int(y.min()), int(x.max()), int(y.max())),
                              (int(x[k]), int(y[k]))))
    return sorted(regions, key=lambda r: r.near)[:limit]
