"""Story figure: the two-door calibration. Map + chi(sigma) with the
detected peaks and the known door half-widths marked."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

from door_test import build_two_door
from occupancy import Grid
import criticality as C

w_narrow, w_wide = 1.2, 3.0
res = 0.15
frame, wall = build_two_door(w_narrow, w_wide)
trees = frame + wall
grid = Grid(trees, res=res, margin=3.0)
start, goal = (5.0, 0.0), (35.0, 0.0)
sigmas = np.linspace(0.0, 0.5 * w_wide + 0.4, 60)
obs = C.scan(grid, sigmas, start, goal)
d, kap, sc, ssub = C.chi_finite(sigmas, obs["geodesic"])
peaks, _ = find_peaks(d, prominence=0.1 * d.max())

fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].imshow(~grid.base_occ, origin="lower", cmap="gray",
             extent=[grid.x0, grid.x0 + grid.W * res,
                     grid.y0, grid.y0 + grid.H * res], aspect="equal")
ax[0].plot(*start, "go", ms=11, label="start")
ax[0].plot(*goal, "r*", ms=16, label="goal")
ax[0].annotate("narrow door\n(w=1.2)", (20, 0), (24, -6),
               color="C0", fontsize=9, ha="center",
               arrowprops=dict(arrowstyle="->", color="C0"))
ax[0].annotate("wide door\n(w=3.0)", (20, 7), (25, 9),
               color="C1", fontsize=9, ha="center",
               arrowprops=dict(arrowstyle="->", color="C1"))
ax[0].legend(loc="lower left"); ax[0].set_title("framed room, two doors of known width")
ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")

g = obs["geodesic"]
fin = np.isfinite(g)
ax[1].plot(sigmas[fin], g[fin], "o-", color="0.4", label="start->goal geodesic")
ax2 = ax[1].twinx()
ax2.plot(ssub, d, "-", color="C3", lw=2, label="chi = |dL/dsigma|")
for w, c, lab in [(w_narrow, "C0", "w_narrow/2"), (w_wide, "C1", "w_wide/2")]:
    ax2.axvline(w / 2, color=c, ls="--", alpha=0.8)
    ax2.text(w / 2, ax2.get_ylim()[1] * 0.9, f"  {lab}={w/2:.2f}",
             color=c, fontsize=9)
for p in peaks:
    ax2.plot(ssub[p], d[p], "v", color="C3", ms=11)
ax[1].set_xlabel("sigma = obstacle inflation [m]")
ax[1].set_ylabel("geodesic length [m]", color="0.4")
ax2.set_ylabel("chi", color="C3")
ax[1].set_title(f"chi peaks land on the known door scales (kappa={kap:.0f})")
fig.tight_layout()
fig.savefig("../results/two_door_calibration.png", dpi=120)
print("saved ../results/two_door_calibration.png")
print("detected peaks at sigma =", [round(float(ssub[p]), 2) for p in peaks],
      " vs predicted", [w_narrow / 2, w_wide / 2])
