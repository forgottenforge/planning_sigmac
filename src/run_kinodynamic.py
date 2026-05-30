"""sigma = turning radius. Observable = feasible path length L(R).

Reports:
- chi(L) peak and kappa
- R_c = traversability threshold (largest R with a feasible path)
- shuffle-null on BOTH kappa and R_c: is the real map's dynamics-coupled
  structure distinguishable from random scatter of the same trees?

R_c is the key quantity. A clearance map cannot produce it: it is the
coupling between the robot's curvature limit and the route geometry.
"""
from __future__ import annotations
import sys
import json
import numpy as np

from parse_world import parse_world, Tree
from occupancy import Grid
from dynamics import scan_turn_radius
import criticality as C


def Rc_of(radii, L):
    """Largest turning radius with a feasible (finite) path."""
    finite = np.isfinite(L)
    if not finite.any():
        return float(radii[0])
    return float(radii[finite].max())


def run(world, res=0.35, n_R=18, R_max=8.0, n_null=20, seed=0,
        robot_radius=0.3, n_theta=48, max_expand=1_500_000):
    trees, meta = parse_world(world)
    grid = Grid(trees, res=res)
    ymid = 0.5 * (meta["y_min"] + meta["y_max"])
    start = (meta["x_min"] - 1.0, ymid)
    goal = (meta["x_max"] + 1.0, ymid)
    radii = np.linspace(0.5, R_max, n_R)

    L = scan_turn_radius(grid, start, goal, radii, robot_radius=robot_radius,
                         n_theta=n_theta, max_expand=max_expand)
    d, kap, sc, _ = C.chi_finite(radii, L)
    Rc = Rc_of(radii, L)

    out = {
        "world": meta["world"], "n_trees": meta["n_trees"], "res": res,
        "robot_radius": robot_radius,
        "chi_L_kappa": kap, "chi_L_sigma_c": sc,
        "Rc": Rc,
        "L_min_R": float(L[0]) if np.isfinite(L[0]) else None,
    }

    # shuffle null
    rng = np.random.default_rng(seed)
    xpad = meta["x_max"] - meta["x_min"]
    ypad = meta["y_max"] - meta["y_min"]
    null_kappa, null_Rc = [], []
    for _ in range(n_null):
        shuffled = [Tree(meta["x_min"] + rng.random() * xpad,
                         meta["y_min"] + rng.random() * ypad, t.radius)
                    for t in trees]
        g2 = Grid(shuffled, res=res)
        L2 = scan_turn_radius(g2, start, goal, radii,
                              robot_radius=robot_radius, n_theta=n_theta,
                              max_expand=max_expand)
        _, k2, _, _ = C.chi_finite(radii, L2)
        null_kappa.append(k2)
        null_Rc.append(Rc_of(radii, L2))
    null_kappa = np.array(null_kappa)
    null_Rc = np.array(null_Rc)

    out["null"] = {
        "kappa_real": kap,
        "kappa_null_mean": float(null_kappa.mean()),
        "p_kappa_null_ge_real": float((null_kappa >= kap).mean()),
        "Rc_real": Rc,
        "Rc_null_mean": float(null_Rc.mean()),
        "Rc_null_std": float(null_Rc.std()),
        # how many sigma is the real Rc from the null mean?
        "Rc_z": float((Rc - null_Rc.mean()) / null_Rc.std())
        if null_Rc.std() > 0 else 0.0,
        "p_Rc_null_ge_real": float((null_Rc >= Rc).mean()),
        "p_Rc_null_le_real": float((null_Rc <= Rc).mean()),
    }
    out["L_curve"] = [None if not np.isfinite(v) else round(float(v), 2)
                      for v in L]
    out["radii"] = [round(float(r), 3) for r in radii]
    return out


if __name__ == "__main__":
    world = sys.argv[1] if len(sys.argv) > 1 else "../mighty/worlds/medium_forest.world"
    res = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
    out = run(world, res=res)
    print(json.dumps(out, indent=2))
