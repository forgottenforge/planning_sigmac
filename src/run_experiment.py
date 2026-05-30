"""End-to-end: parse a forest, scan chi(sigma), run baselines, null test.

Usage:
    python run_experiment.py [world.world] [res]

Honesty guards built in:
- shuffle-null: randomise tree positions (same count/radii), recompute
  chi peak. If the real map's kappa is inside the null distribution, the
  'peak' is not geometry. (This is the LIGO seismic-contamination test
  in map form.)
- baseline comparison: print clearance / medial-axis / persistence
  scales next to chi's peak so we can see if chi is redundant.
"""
from __future__ import annotations
import sys
import json
import numpy as np

from parse_world import parse_world, Tree
from occupancy import Grid
import criticality as C
import baselines as B


def start_goal(meta):
    """Default start (left edge, mid-y) -> goal (right edge, mid-y)."""
    ymid = 0.5 * (meta["y_min"] + meta["y_max"])
    start = (meta["x_min"] - 1.0, ymid)
    goal = (meta["x_max"] + 1.0, ymid)
    return start, goal


def run(world, res=0.25, n_sigma=40, n_null=30, seed=0):
    trees, meta = parse_world(world)
    grid = Grid(trees, res=res)
    start, goal = start_goal(meta)

    # sigma sweep from 0 up to ~2x the mean tree radius (corridors close here)
    smax = 2.5 * meta["r_mean"]
    sigmas = np.linspace(0.0, smax, n_sigma)

    obs = C.scan(grid, sigmas, start, goal)

    out = {"world": meta["world"], "n_trees": meta["n_trees"], "res": res,
           "sigma_max": float(smax)}

    # chi for each observable
    for name in ("free_fraction", "geodesic", "n_components"):
        d, kap, sc = C.chi(obs["sigma"], obs[name])
        out[f"chi_{name}"] = {"kappa": kap, "sigma_c": sc}

    # connectivity break: first sigma where goal becomes unreachable
    reach = obs["reachable"]
    if (~reach).any():
        sc_break = float(obs["sigma"][np.argmax(~reach)])
    else:
        sc_break = None
    out["connectivity_break_sigma"] = sc_break

    # ---- baselines ----
    cl = B.clearance_stats(grid)
    out["clearance"] = {k: cl[k] for k in ("min", "p01", "p05", "median")}
    med = B.medial_axis_clearance(grid)
    out["medial_axis_min_m"] = med["axis_min_m"]
    pers = B.persistence_inflation(grid, sigmas)
    out["persistence"] = pers

    # ---- shuffle null on the geodesic chi-peak ----
    rng = np.random.default_rng(seed)
    geo_kappa_real = out["chi_geodesic"]["kappa"]
    null_kappas = []
    xpad = (meta["x_max"] - meta["x_min"])
    ypad = (meta["y_max"] - meta["y_min"])
    for _ in range(n_null):
        shuffled = [Tree(meta["x_min"] + rng.random() * xpad,
                         meta["y_min"] + rng.random() * ypad,
                         t.radius) for t in trees]
        g2 = Grid(shuffled, res=res)
        o2 = C.scan(g2, sigmas, start, goal)
        _, k2, _ = C.chi(o2["sigma"], o2["geodesic"])
        null_kappas.append(k2)
    null_kappas = np.array(null_kappas)
    p = float((null_kappas >= geo_kappa_real).mean())
    out["null_test_geodesic"] = {
        "real_kappa": geo_kappa_real,
        "null_mean": float(null_kappas.mean()),
        "null_p95": float(np.percentile(null_kappas, 95)),
        "p_null_exceeds_real": p,
    }

    return out, obs, grid


if __name__ == "__main__":
    world = sys.argv[1] if len(sys.argv) > 1 else "mighty/worlds/easy_forest.world"
    res = float(sys.argv[2]) if len(sys.argv) > 2 else 0.30
    out, obs, grid = run(world, res=res)
    print(json.dumps(out, indent=2))
