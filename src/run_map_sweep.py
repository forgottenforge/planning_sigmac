"""chi(inflation) on a parsed SDF world, with a PRIOR-declared scale.

Usage: python run_map_sweep.py <world> <res> <sx> <sy> <gx> <gy> <smax> <predicted_sigma_c>

Reports the door/closure sigma_c (last finite-L inflation) and the chi
profile, and compares to the prior-predicted scale. No fitting: the
prediction is passed in from the geometry, measured sigma_c read off the
sweep.
"""
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mapworld import parse_obstacles, MapGrid
import criticality as C

path = sys.argv[1]
res = float(sys.argv[2])
start = (float(sys.argv[3]), float(sys.argv[4]))
goal = (float(sys.argv[5]), float(sys.argv[6]))
smax = float(sys.argv[7])
predicted = float(sys.argv[8]) if len(sys.argv) > 8 else None

obs, meta = parse_obstacles(path)
g = MapGrid(obs, res=res, margin=2.0)
sigmas = np.linspace(0.0, smax, 80)
o = C.scan(g, sigmas, start, goal)

geo = o["geodesic"]
reach = o["reachable"]
finite = np.isfinite(geo)
# closure sigma_c = the last inflation at which goal is still reachable
if reach.any() and (~reach).any():
    last_reach_idx = np.where(reach)[0].max()
    sigma_closure = 0.5 * (sigmas[last_reach_idx] + sigmas[last_reach_idx + 1]) \
        if last_reach_idx + 1 < len(sigmas) else sigmas[last_reach_idx]
else:
    sigma_closure = None

d, kap, sc, ssub = C.chi_finite(sigmas, geo)

out = {
    "world": meta["world"], "n_obstacles": meta["n_obstacles"],
    "start": start, "goal": goal,
    "predicted_sigma_c": predicted,
    "measured_sigma_closure": None if sigma_closure is None else round(float(sigma_closure), 3),
    "err_m": None if (sigma_closure is None or predicted is None)
        else round(abs(sigma_closure - predicted), 3),
    "chi_finite_kappa": round(kap, 2),
    "chi_finite_argmax_sigma": None if np.isnan(sc) else round(sc, 3),
    "L_at": {"sigma": [round(float(s), 2) for s in sigmas[::8]],
             "L": [None if not np.isfinite(v) else round(float(v), 1)
                   for v in geo[::8]]},
}
print(json.dumps(out, indent=2))

# plot
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
extent = [g.x0, g.x0 + g.W * res, g.y0, g.y0 + g.H * res]
ax[0].imshow(~g.base_occ, origin="lower", cmap="gray", extent=extent, aspect="equal")
ax[0].plot(*start, "go", ms=11, label="start")
ax[0].plot(*goal, "r*", ms=16, label="goal")
ax[0].legend(loc="upper right"); ax[0].set_title(meta["world"])
ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")

ax[1].plot(sigmas[finite], geo[finite], "o-", color="0.4", label="geodesic L")
if ssub.size:
    ax2 = ax[1].twinx()
    ax2.plot(ssub, d, "-", color="C3", lw=2, label="chi=|dL/dsigma|")
    ax2.set_ylabel("chi", color="C3")
if predicted is not None:
    ax[1].axvline(predicted, color="C0", ls="--", label=f"predicted={predicted:.2f}")
if sigma_closure is not None:
    ax[1].axvline(sigma_closure, color="C2", ls=":", label=f"closure={sigma_closure:.2f}")
ax[1].set_xlabel("sigma = inflation [m]"); ax[1].set_ylabel("L [m]", color="0.4")
ax[1].legend(loc="upper left"); ax[1].set_title("door closure vs prediction")
fig.tight_layout()
out_png = "../results/sweep_" + meta["world"].replace(".world", "") + ".png"
fig.savefig(out_png, dpi=120)
print("saved", out_png)
