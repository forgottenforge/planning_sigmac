"""Positive control: a map that DOES have bistable route structure.

Two corridors from start (left) to goal (right) through a tree wall:
  - corridor A (middle): short but kinked (an S-bend) — passable only
    with a small turning radius.
  - corridor B (top): longer but straight/smooth — passable at any R.

Prediction: at small R the robot takes A (short). At a critical R_c the
S-bend becomes infeasible and it is forced onto B -> L jumps short->long.
That jump is a genuine, dynamics-coupled, route-bifurcation 'stone' that
a clearance map cannot see (both corridors have similar width).

A shuffle-null (same trees, random positions) destroys both corridors,
so the null should show NO such sharp jump. If real >> null here, the
method correctly detects structure when it exists.

This is methodological validation, not cherry-picking: a positive
control is the standard way to show an instrument discriminates.
"""
from __future__ import annotations
import json
import numpy as np

from parse_world import Tree
from occupancy import Grid
from dynamics import scan_turn_radius
import criticality as C
from run_kinodynamic import Rc_of


def build_bistable(seed=0, with_shortcut=True):
    """Bistable route choice in a WIDE free field (plenty of turning room).

    A double wall at x=19 and x=21 (spanning y in [-2,14]) with two gates:
      Gate A (low):  staggered holes -> a forced S-bend. Short & direct
                     from start, but passable only at small turning radius.
      Gate B (high): aligned wide hole -> straight, passable at any radius,
                     but reached via a detour (climb ~6 m and back).
    The surrounding field is open, so large radii have room to curve toward
    gate B; only the gates themselves are tight. Start/goal at gate-A height.
    """
    r = 0.4
    trees = []
    # FRAMED arena: top/bottom walls so the ONLY ways across are the gates.
    ylo, yhi = -2.0, 16.0
    for x in np.arange(0.0, 60.01, 0.6):
        trees.append(Tree(float(x), ylo, r))
        trees.append(Tree(float(x), yhi, r))
    # Double wall at x=28 and x=32. Two gates:
    #   gate A (y~0): S-staggered -> short shortcut, closes at large R.
    #   gate B (y~12): wide & aligned -> straight detour, open at any R.
    # walls close together (x=29,31) so gate A's S is SHARP (closes early);
    # gate B is wide (4 m) and aligned -> stays open across the sweep.
    ys = np.arange(ylo, yhi + 0.01, 0.5)
    A_in = with_shortcut    # negative control: close gate A entirely
    for y in ys:
        if A_in and -0.6 <= y <= 0.6:    # gate A entrance at x=29 (low)
            continue
        if 10.0 <= y <= 14.0:            # gate B at x=29 (wide)
            continue
        trees.append(Tree(29.0, float(y), r))
    for y in ys:
        if A_in and 2.6 <= y <= 3.8:     # gate A exit at x=31 shifted +3 -> S
            continue
        if 10.0 <= y <= 14.0:            # gate B aligned at x=31
            continue
        trees.append(Tree(31.0, float(y), r))
    return trees


def run_control(res=0.25, n_R=22, R_max=6.0, n_null=25, seed=0,
                robot_radius=0.25, n_theta=24):
    trees = build_bistable(seed)
    grid = Grid(trees, res=res, margin=10.0)   # wide field = turning room
    start = (10.0, 0.0)   # gate-A height, long run-up to the wall at x=28
    goal = (50.0, 0.0)
    radii = np.linspace(0.4, R_max, n_R)

    L = scan_turn_radius(grid, start, goal, radii, robot_radius=robot_radius,
                         n_theta=n_theta)
    d, kap, sc = C.chi(radii, L)
    Rc = Rc_of(radii, L)

    out = {"map": "bistable_positive_control", "n_trees": len(trees),
           "res": res, "chi_L_kappa": kap, "chi_L_sigma_c": sc, "Rc": Rc,
           "L_curve": [None if not np.isfinite(v) else round(float(v), 2) for v in L],
           "radii": [round(float(r), 2) for r in radii]}

    rng = np.random.default_rng(seed)
    x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
    null_kappa = []
    for _ in range(n_null):
        sh = [Tree(x0 + rng.random() * (x1 - x0),
                   y0 + rng.random() * (y1 - y0), t.radius) for t in trees]
        g2 = Grid(sh, res=res, margin=3.0)
        L2 = scan_turn_radius(g2, start, goal, radii,
                              robot_radius=robot_radius, n_theta=n_theta)
        _, k2, _ = C.chi(radii, L2)
        null_kappa.append(k2)
    null_kappa = np.array(null_kappa)
    out["null"] = {
        "kappa_real": kap,
        "kappa_null_mean": float(null_kappa.mean()),
        "kappa_null_p95": float(np.percentile(null_kappa, 95)),
        "p_kappa_null_ge_real": float((null_kappa >= kap).mean()),
    }
    return out


if __name__ == "__main__":
    out = run_control()
    print(json.dumps(out, indent=2))
