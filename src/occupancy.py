"""Build a 2D occupancy grid from a parsed forest and inflate obstacles."""
from __future__ import annotations
import numpy as np
from scipy import ndimage

from parse_world import Tree


class Grid:
    """Occupancy grid with metric <-> cell conversion.

    occ[i, j] == True  means cell (row i, col j) is occupied (obstacle).
    Rows index y, columns index x.
    """

    def __init__(self, trees: list[Tree], res: float = 0.25,
                 margin: float = 2.0):
        xs = [t.x for t in trees]
        ys = [t.y for t in trees]
        rmax = max(t.radius for t in trees)
        self.res = res
        self.x0 = min(xs) - rmax - margin
        self.y0 = min(ys) - rmax - margin
        x1 = max(xs) + rmax + margin
        y1 = max(ys) + rmax + margin
        self.W = int(np.ceil((x1 - self.x0) / res))
        self.H = int(np.ceil((y1 - self.y0) / res))
        self.base_occ = np.zeros((self.H, self.W), dtype=bool)
        self._stamp(trees)
        # distance (in metres) from every free cell to nearest obstacle.
        # Computed once on the *base* grid; inflation by r is then simply
        # "clearance < r", which is exact and cheap.
        self.clearance = ndimage.distance_transform_edt(
            ~self.base_occ) * self.res

    def _stamp(self, trees: list[Tree]):
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        cx = self.x0 + (xx + 0.5) * self.res
        cy = self.y0 + (yy + 0.5) * self.res
        for t in trees:
            mask = (cx - t.x) ** 2 + (cy - t.y) ** 2 <= t.radius ** 2
            self.base_occ |= mask

    def inflated(self, sigma: float) -> np.ndarray:
        """Occupied mask when every obstacle is grown by sigma metres.

        A free cell survives iff its clearance exceeds sigma.
        """
        return self.clearance <= sigma

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        j = int((x - self.x0) / self.res)
        i = int((y - self.y0) / self.res)
        return i, j

    def free_fraction(self, sigma: float) -> float:
        occ = self.inflated(sigma)
        return float((~occ).sum()) / occ.size
