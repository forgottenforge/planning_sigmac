"""Calibration test: does sigma_c fire at KNOWN structure?

The forest negatives were the metal detector staying silent on an empty
beach — correct behaviour, not failure. This is the complementary half:
put a known 'stone' under the sand and check the detector beeps in the
right place.

Setup: a wall across the corridor with TWO doors of KNOWN width:
  - narrow door (w_narrow) on the direct start->goal line
  - wide door  (w_wide)  offset (a detour)
sigma = obstacle inflation. Prediction (hard, not fitted):
  As inflation grows, the narrow door closes first at sigma = w_narrow/2;
  the path is forced onto the wide-door detour -> geodesic JUMPS. So
  chi(geodesic) must peak at sigma_c = w_narrow/2. Then the wide door
  closes at w_wide/2 -> connectivity breaks.

Two checks:
  (1) LOCALISATION: measured sigma_c vs predicted w_narrow/2.
  (2) DISCRIMINATION: kappa(structured) vs kappa(random forest of equal
      obstacle count). Detector should ring sharply on structure, dully
      on scatter.

Inflation is the trivial=clearance axis — and that is exactly right
here: we WANT to show the instrument reads the known geometric scale.
"""
from __future__ import annotations
import json
import numpy as np

from parse_world import parse_world, Tree
from occupancy import Grid
import criticality as C


def build_two_door(w_narrow=1.2, w_wide=3.0, wall_x=20.0,
                   y_narrow=0.0, y_wide=7.0, r=0.4,
                   x_lo=0.0, x_hi=40.0, y_lo=-10.0, y_hi=10.0):
    """A framed room split by a vertical wall with two gaps of known width.

    Top/bottom walls frame the room so the ONLY way across is a door
    (no going around). The dividing wall spans the full room height.
    """
    frame, wall = [], []
    for x in np.arange(x_lo, x_hi + 0.01, 0.4):
        frame.append(Tree(float(x), y_lo, r))
        frame.append(Tree(float(x), y_hi, r))
    for y in np.arange(y_lo, y_hi + 0.01, 0.4):
        if abs(y - y_narrow) <= w_narrow / 2:   # narrow door (direct)
            continue
        if abs(y - y_wide) <= w_wide / 2:        # wide door (detour)
            continue
        wall.append(Tree(wall_x, float(y), r))
    return frame, wall


def sweep_inflation(trees, start, goal, sigmas, res=0.15):
    grid = Grid(trees, res=res, margin=3.0)
    obs = C.scan(grid, sigmas, start, goal)
    d, kap, sc, ssub = C.chi_finite(sigmas, obs["geodesic"])
    return obs, d, kap, sc, ssub, grid


def run(w_narrow=1.2, w_wide=3.0, res=0.15, n_sigma=60, n_null=50, seed=0):
    frame, wall = build_two_door(w_narrow, w_wide)
    trees = frame + wall
    start = (5.0, 0.0)
    goal = (35.0, 0.0)
    smax = 0.5 * w_wide + 0.4          # sweep past the wide-door closure
    sigmas = np.linspace(0.0, smax, n_sigma)

    obs, d, kap, sc, ssub, grid = sweep_inflation(trees, start, goal, sigmas, res)

    # both doors should show up as chi peaks at their half-widths
    from scipy.signal import find_peaks
    peaks, props = find_peaks(d, prominence=0.1 * d.max())
    peak_sigmas = sorted(float(ssub[p]) for p in peaks)
    predicted = sorted([w_narrow / 2.0, w_wide / 2.0])
    # match each predicted door to the nearest detected peak
    matches = []
    for pred in predicted:
        if peak_sigmas:
            nearest = min(peak_sigmas, key=lambda s: abs(s - pred))
            matches.append({"predicted": round(pred, 3),
                            "nearest_peak": round(nearest, 3),
                            "err_m": round(abs(nearest - pred), 3)})

    out = {
        "test": "two_door_calibration",
        "w_narrow": w_narrow, "w_wide": w_wide,
        "predicted_door_sigma_c": predicted,   # [w_narrow/2, w_wide/2]
        "detected_chi_peaks": [round(p, 3) for p in peak_sigmas],
        "door_matches": matches,
        "dominant_sigma_c": sc,
        "kappa_structured": kap,
        "geodesic_at": {
            "sigma": [round(float(s), 3) for s in sigmas[::6]],
            "L": [None if not np.isfinite(v) else round(float(v), 1)
                  for v in obs["geodesic"][::6]],
        },
    }

    # DISCRIMINATION: same framed room, but the WALL trees scattered at
    # random inside the room (frame kept). Same obstacle count; structure
    # destroyed. Detector should ring much less.
    rng = np.random.default_rng(seed)
    n_wall = len(wall)
    null_kappa = []
    for _ in range(n_null):
        scattered = [Tree(rng.uniform(2.0, 38.0), rng.uniform(-9.0, 9.0), 0.4)
                     for _ in range(n_wall)]
        _, _, k2, _, _, _ = sweep_inflation(frame + scattered, start, goal,
                                            sigmas, res)
        null_kappa.append(k2)
    null_kappa = np.array(null_kappa)
    out["discrimination"] = {
        "kappa_structured": kap,
        "kappa_random_mean": float(null_kappa.mean()),
        "kappa_random_p95": float(np.percentile(null_kappa, 95)),
        "p_random_ge_structured": float((null_kappa >= kap).mean()),
    }
    return out


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
