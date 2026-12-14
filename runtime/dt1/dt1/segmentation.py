"""One seeded, continuous measured surface. No fitting or disconnected-piece merging."""
from dataclasses import dataclass

import cv2
import numpy as np

from .surface import depth_metres


@dataclass(frozen=True)
class CymbalHighlight:
    face_mask: np.ndarray
    native_cells: int
    status: str
    native_mask: np.ndarray | None = None

    def summary(self):
        return dict(method='seeded_connected_surface', native_cells=self.native_cells,
                    highlighted_triangles=int(np.count_nonzero(self.face_mask)), status=self.status,
                    merges_disconnected_pieces=False, fills_holes=False)


def highlight_cymbal(raw, scale, meta, target, mesh):
    """Flood from the calibrated red point, preserving native-depth boundaries.

    Work on full-resolution native cells; display simplification only determines
    which existing triangles can be colored. The red/green targets are not changed.
    """
    def result(mask, cells, status, native_mask=None):
        mask.setflags(write=False)
        if native_mask is not None:
            native_mask.setflags(write=False)
        return CymbalHighlight(mask, cells, status, native_mask)

    def empty(status):
        return result(np.zeros(len(mesh.faces), dtype=bool), 0, status)

    if target.world is None or target.depth_point is None:
        return empty('No valid ride target; blue highlight hidden')

    z = depth_metres(raw, scale)
    # Each cell needs four measured corners, with no depth jump.
    corners = (z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:])
    low, high = np.minimum.reduce(corners), np.maximum.reduce(corners)
    continuous = (low > 0) & (high-low <= mesh.stats['depth_jump_m']+mesh.stats['relative_depth_jump']*low)

    point = target.depth_point
    k = np.asarray(meta['depth']['K'])
    sx = int(np.floor(k[0, 0]*point[0]/point[2]+k[0, 2]))
    sy = int(np.floor(k[1, 1]*point[1]/point[2]+k[1, 2]))
    if not (0 <= sy < continuous.shape[0] and 0 <= sx < continuous.shape[1]) or not continuous[sy, sx]:
        return empty('No continuous surface at red target; blue highlight hidden')

    # Exactly one 4-connected component; never jump a gap to another piece.
    filled = continuous.astype(np.uint8)
    count, _, _, _ = cv2.floodFill(filled, None, (sx, sy), 2, flags=4)
    selected = (filled == 2).astype(np.uint8)

    # A display triangle is blue only if its native grid cell is entirely selected.
    pixels = mesh.source_pixels[mesh.faces]
    start, end = pixels.min(axis=1), pixels.max(axis=1)
    x0, y0 = start.T
    x1, y1 = end.T
    sums = cv2.integral(selected)
    covered = sums[y1, x1]-sums[y0, x1]-sums[y1, x0]+sums[y0, x0]
    mask = covered == (x1-x0)*(y1-y0)
    status = 'Blue: connected ride surface' if mask.any() else 'Connected ride found; no display triangles to highlight'
    return result(mask, count, status, selected)
