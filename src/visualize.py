"""Side-by-side: occupancy, clearance map, medial axis, and chi(sigma)
curves for a forest. Saves a PNG into results/.
"""
from __future__ import annotations
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from parse_world import parse_world
from occupancy import Grid
import criticality as C
import baselines as B


def figure(world, res=0.35, n_sigma=40, outpath=None):
    trees, meta = parse_world(world)
    grid = Grid(trees, res=res)
    ymid = 0.5 * (meta["y_min"] + meta["y_max"])
    start = (meta["x_min"] - 1.0, ymid)
    goal = (meta["x_max"] + 1.0, ymid)
    smax = 2.5 * meta["r_mean"]
    sigmas = np.linspace(0.0, smax, n_sigma)
    obs = C.scan(grid, sigmas, start, goal)
    med = B.medial_axis_clearance(grid)

    d_geo, kap_geo, sc_geo = C.chi(obs["sigma"], obs["geodesic"])
    d_area, kap_area, sc_area = C.chi(obs["sigma"], obs["free_fraction"])

    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"{meta['world']}  (n_trees={meta['n_trees']}, res={res} m)",
                 fontsize=13)

    # occupancy + clearance
    ax[0, 0].imshow(grid.clearance, origin="lower", cmap="viridis",
                    extent=[grid.x0, grid.x0 + grid.W * res,
                            grid.y0, grid.y0 + grid.H * res], aspect="auto")
    ax[0, 0].set_title("clearance map (= the honest baseline)")
    ax[0, 0].set_xlabel("x [m]"); ax[0, 0].set_ylabel("y [m]")

    # medial axis over occupancy
    ax[0, 1].imshow(~grid.base_occ, origin="lower", cmap="gray",
                    extent=[grid.x0, grid.x0 + grid.W * res,
                            grid.y0, grid.y0 + grid.H * res], aspect="auto")
    ys, xs = np.where(med["skeleton"])
    ax[0, 1].scatter(grid.x0 + xs * res, grid.y0 + ys * res, s=0.5,
                     c="red", alpha=0.4)
    ax[0, 1].set_title(f"medial axis (min corridor = {med['axis_min_m']:.2f} m)")
    ax[0, 1].set_xlabel("x [m]"); ax[0, 1].set_ylabel("y [m]")

    # geodesic + its chi
    ax2 = ax[1, 0]
    g = obs["geodesic"].copy()
    finite = np.isfinite(g)
    ax2.plot(obs["sigma"][finite], g[finite], "o-", color="C0",
             label="geodesic length [m]")
    if (~finite).any():
        bs = obs["sigma"][np.argmax(~finite)]
        ax2.axvline(bs, color="k", ls=":", label=f"unreachable @ {bs:.2f} m")
    ax2.set_xlabel("sigma = obstacle inflation [m]")
    ax2.set_ylabel("start->goal geodesic [m]", color="C0")
    ax2b = ax2.twinx()
    ax2b.plot(obs["sigma"], d_geo, "-", color="C3", alpha=0.7,
              label=f"chi (kappa={kap_geo:.1f})")
    ax2b.axvline(sc_geo, color="C3", ls="--", alpha=0.6)
    ax2b.set_ylabel("chi = |d geodesic/d sigma|", color="C3")
    ax2.set_title(f"geodesic & its chi   (sigma_c={sc_geo:.2f} m)")

    # free fraction + its chi
    ax3 = ax[1, 1]
    ax3.plot(obs["sigma"], obs["free_fraction"], "o-", color="C2",
             label="free fraction")
    ax3.set_xlabel("sigma = obstacle inflation [m]")
    ax3.set_ylabel("free area fraction", color="C2")
    ax3b = ax3.twinx()
    ax3b.plot(obs["sigma"], d_area, "-", color="C3", alpha=0.7)
    ax3b.axvline(sc_area, color="C3", ls="--", alpha=0.6)
    ax3b.set_ylabel("chi", color="C3")
    ax3.set_title(f"free fraction & its chi   (sigma_c={sc_area:.2f} m)")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    if outpath:
        fig.savefig(outpath, dpi=110)
        print(f"saved {outpath}")
    return fig


if __name__ == "__main__":
    world = sys.argv[1]
    res = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
    name = world.split("/")[-1].replace(".world", "")
    figure(world, res=res, outpath=f"../results/{name}.png")
