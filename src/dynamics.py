"""Curvature-limited (kinodynamic) shortest path via Hybrid-A*.

This is the NON-trivial sigma axis. sigma = minimum turning radius R.
The robot is a point but its heading evolves under a curvature limit
1/R. A larger R cannot take sharp corners, so it must detour onto
smoother (often longer, topologically different) routes — coupling the
robot's dynamics to the route geometry in a way a clearance map cannot
express.

Observable: shortest feasible path length L(R). It JUMPS when the
direct (curvy) route becomes infeasible at some critical R_c and the
robot is forced onto a smoother homotopy class. That jump is the
candidate "stone".

Static obstacles are pre-inflated by a fixed robot radius so the sigma
sweep isolates dynamics, not clearance.
"""
from __future__ import annotations
import heapq
import math
import numpy as np


def _path_length(grid, start_xy, goal_xy, R, start_heading,
                 robot_radius=0.3, ds=None, n_theta=16,
                 goal_tol=None, max_expand=400_000):
    res = grid.res
    if ds is None:
        ds = 2.0 * res
    if goal_tol is None:
        goal_tol = 2.5 * ds

    # obstacles inflated by robot radius (fixed; not the sigma axis)
    occ = grid.clearance <= robot_radius
    H, W = occ.shape
    x0, y0 = grid.x0, grid.y0

    gx, gy = goal_xy
    dth = 2.0 * math.pi / n_theta

    def free_point(x, y) -> bool:
        j = int((x - x0) / res)
        i = int((y - y0) / res)
        if i < 0 or i >= H or j < 0 or j >= W:
            return False
        return not occ[i, j]

    def arc(x, y, th, s):
        """Advance one primitive of arc-length ds. s in {-1,0,+1}."""
        if s == 0:
            nx = x + ds * math.cos(th)
            ny = y + ds * math.sin(th)
            nth = th
        else:
            dphi = s * ds / R
            nth = th + dphi
            nx = x + s * R * (math.sin(nth) - math.sin(th))
            ny = y - s * R * (math.cos(nth) - math.cos(th))
        return nx, ny, nth

    def arc_clear(x, y, th, s) -> bool:
        # sample the arc at a few points
        for f in (0.34, 0.67, 1.0):
            if s == 0:
                px = x + f * ds * math.cos(th)
                py = y + f * ds * math.sin(th)
            else:
                dphi = s * (f * ds) / R
                nth = th + dphi
                px = x + s * R * (math.sin(nth) - math.sin(th))
                py = y - s * R * (math.cos(nth) - math.cos(th))
            if not free_point(px, py):
                return False
        return True

    if not free_point(*start_xy) or not free_point(*goal_xy):
        return math.inf

    def key(x, y, th):
        return (int((x - x0) / res), int((y - y0) / res),
                int(round(th / dth)) % n_theta)

    sx, sy = start_xy
    h0 = math.hypot(gx - sx, gy - sy)
    start = (sx, sy, start_heading)
    openq = [(h0, 0.0, start)]
    best = {key(*start): 0.0}
    prims = (0, +1, -1)
    expand = 0

    while openq:
        f, g, (x, y, th) = heapq.heappop(openq)
        expand += 1
        if expand > max_expand:
            return math.inf
        if math.hypot(gx - x, gy - y) <= goal_tol:
            return g
        for s in prims:
            nx, ny, nth = arc(x, y, th, s)
            if not arc_clear(x, y, th, s):
                continue
            ng = g + ds
            k = key(nx, ny, nth)
            if k in best and best[k] <= ng + 1e-9:
                continue
            best[k] = ng
            nh = math.hypot(gx - nx, gy - ny)
            heapq.heappush(openq, (ng + nh, ng, (nx, ny, nth)))
    return math.inf


def scan_turn_radius(grid, start_xy, goal_xy, radii, start_heading=0.0,
                     robot_radius=0.3, n_theta=16, max_expand=400_000):
    L = np.empty(len(radii))
    for k, R in enumerate(radii):
        L[k] = _path_length(grid, start_xy, goal_xy, R, start_heading,
                            robot_radius=robot_radius, n_theta=n_theta,
                            max_expand=max_expand)
    return L
