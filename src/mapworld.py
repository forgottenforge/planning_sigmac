"""Parse box+cylinder SDF worlds (ACL_office, roi_map_test, forest3_with_walls)
into a 2D occupancy grid, with full nested-frame composition.

SDF nests poses: model -> link -> collision. The absolute 2D pose of a
collision shape is compose(model, link, collision). Boxes are stamped as
rotated rectangles, cylinders as discs. z is ignored (2D projection); the
ground plane and ceilings are skipped (plane geometry / huge flat boxes).
"""
from __future__ import annotations
import math
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from scipy import ndimage

_SKIP = {"ground_plane", "ground_plane_map", "sun", "asphalt_plane"}


def _pose(elem):
    if elem is None:
        return (0.0, 0.0, 0.0)
    p = elem.find("pose")
    if p is None or not p.text:
        return (0.0, 0.0, 0.0)
    v = [float(t) for t in p.text.split()]
    yaw = v[5] if len(v) >= 6 else 0.0
    return (v[0], v[1], yaw)


def _compose(parent, child):
    px, py, pa = parent
    cx, cy, ca = child
    x = px + cx * math.cos(pa) - cy * math.sin(pa)
    y = py + cx * math.sin(pa) + cy * math.cos(pa)
    return (x, y, pa + ca)


def parse_obstacles(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    root = ET.fromstring(text)
    obs = []
    for model in root.iter("model"):
        if model.get("name", "") in _SKIP:
            continue
        mp = _pose(model)
        for link in model.iter("link"):
            lp = _compose(mp, _pose(link))
            for coll in link.iter("collision"):
                cp = _compose(lp, _pose(coll))
                geom = coll.find("geometry")
                if geom is None:
                    continue
                box = geom.find("box")
                cyl = geom.find("cylinder")
                if box is not None and box.find("size") is not None:
                    s = [float(t) for t in box.find("size").text.split()]
                    dx, dy = s[0], s[1]
                    # skip floor/ceiling slabs (huge flat in both x and y)
                    if dx > 50 and dy > 50:
                        continue
                    obs.append(("box", cp[0], cp[1], cp[2], dx, dy))
                elif cyl is not None and cyl.find("radius") is not None:
                    r = float(cyl.find("radius").text)
                    obs.append(("cyl", cp[0], cp[1], 0.0, r, r))
    if not obs:
        raise ValueError(f"No box/cylinder obstacles in {path}")
    return obs, {"world": Path(path).name, "n_obstacles": len(obs)}


class MapGrid:
    """Occupancy grid stamped from box+cylinder obstacles."""

    def __init__(self, obstacles, res=0.10, margin=1.5):
        xs, ys = [], []
        for o in obstacles:
            t, x, y, yaw, a, b = o
            reach = math.hypot(a, b)  # half-diagonal upper bound
            xs += [x - reach, x + reach]
            ys += [y - reach, y + reach]
        self.res = res
        self.x0 = min(xs) - margin
        self.y0 = min(ys) - margin
        self.W = int(np.ceil((max(xs) + margin - self.x0) / res))
        self.H = int(np.ceil((max(ys) + margin - self.y0) / res))
        self.base_occ = np.zeros((self.H, self.W), dtype=bool)
        self._stamp(obstacles)
        self.clearance = ndimage.distance_transform_edt(~self.base_occ) * res

    def _stamp(self, obstacles):
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        cx = self.x0 + (xx + 0.5) * self.res
        cy = self.y0 + (yy + 0.5) * self.res
        for t, x, y, yaw, a, b in obstacles:
            if t == "cyl":
                self.base_occ |= (cx - x) ** 2 + (cy - y) ** 2 <= a ** 2
            else:  # box: rotate cell into box frame
                dx = cx - x
                dy = cy - y
                ca, sa = math.cos(-yaw), math.sin(-yaw)
                xb = dx * ca - dy * sa
                yb = dx * sa + dy * ca
                self.base_occ |= (np.abs(xb) <= a / 2) & (np.abs(yb) <= b / 2)

    def inflated(self, sigma):
        return self.clearance <= sigma

    def cell_of(self, x, y):
        return (int((y - self.y0) / self.res), int((x - self.x0) / self.res))


if __name__ == "__main__":
    import sys
    obs, meta = parse_obstacles(sys.argv[1])
    g = MapGrid(obs, res=float(sys.argv[2]) if len(sys.argv) > 2 else 0.1)
    print(meta, "grid %dx%d" % (g.W, g.H),
          "occupied %.1f%%" % (100 * g.base_occ.mean()),
          "clearance median %.2f m" % np.median(g.clearance[~g.base_occ]))
