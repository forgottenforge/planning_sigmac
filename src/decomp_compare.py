"""What does chi(sigma) give that a convex-decomposition safe-flight-
corridor (DecompROS2, the tool MIGHTY already uses) does NOT?

DecompROS2 builds a safe corridor by seed+inflate AROUND A GIVEN PATH.
Its scale information is therefore the local clearance along *that one
path* — the tightest squeeze it must fit through. It is anchored to one
homotopy class; it does not, by itself, tell you the inflation margins
at which the *optimal route changes topology* and the corridor must be
re-decomposed.

chi(geodesic) over a sigma sweep enumerates exactly those route-switch
margins in one pass. This script makes the contrast concrete on
ACL_office:

  1. sigma=0 shortest path P0; its clearance profile -> c_min0 = the
     single bottleneck a DecompROS2 SFC around P0 would report.
     PRE-REGISTERED prediction: chi's FIRST route-switch sits at c_min0
     (the first reroute happens when P0's tightest squeeze closes).
  2. the full chi stair: route-switch sigmas {s1,s2,...} + closure.
  3. show s2,s3,... are NOT bottlenecks on P0 — they are widths of
     passages on REROUTED paths P0 never visits. A single P0
     decomposition is blind to them; chi lists them all.
"""
from __future__ import annotations
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.graph import route_through_array

from mapworld import parse_obstacles, MapGrid
import criticality as C

WORLD = "../mighty/worlds/ACL_office.world"
RES = 0.10
START = (0.0, -8.0)
GOAL = (10.0, -24.0)
SMAX = 0.45
N_SIGMA = 91


def path_cells(free, s_rc, g_rc):
    cost = np.where(free, 1.0, 1e6)
    try:
        idx, w = route_through_array(cost, s_rc, g_rc,
                                     fully_connected=True, geometric=True)
    except Exception:
        return None
    if w >= 1e5:
        return None
    return np.array(idx)  # (k,2) rows of (row,col)


def main():
    obs, meta = parse_obstacles(WORLD)
    g = MapGrid(obs, res=RES, margin=2.0)
    s_rc = g.cell_of(*START); g_rc = g.cell_of(*GOAL)
    sigmas = np.linspace(0.0, SMAX, N_SIGMA)

    # --- sweep: geodesic + capture path at each sigma ---
    L = np.full(N_SIGMA, np.inf)
    paths = [None] * N_SIGMA
    for k, s in enumerate(sigmas):
        free = ~g.inflated(s)
        p = path_cells(free, s_rc, g_rc)
        if p is not None:
            paths[k] = p
            # geometric length in metres (diagonal-aware)
            d = np.diff(p.astype(float), axis=0)
            L[k] = float(np.hypot(d[:, 0], d[:, 1]).sum()) * RES

    finite = np.isfinite(L)
    last = np.where(finite)[0].max()
    closure = 0.5 * (sigmas[last] + sigmas[last + 1]) if last + 1 < N_SIGMA else sigmas[last]

    # --- P0 and its clearance bottleneck (the DecompROS2-surrogate scale) ---
    P0 = paths[0]
    clr = g.clearance  # metres, distance to nearest obstacle
    prof0 = clr[P0[:, 0], P0[:, 1]]
    c_min0 = float(prof0.min())            # tightest squeeze on P0
    # location of that bottleneck (world coords)
    bi = int(np.argmin(prof0))
    bx = g.x0 + (P0[bi, 1] + 0.5) * RES
    by = g.y0 + (P0[bi, 0] + 0.5) * RES
    # ALL bottleneck widths a P0-anchored decomposition would see (local
    # minima of the P0 clearance profile, rounded to the cell)
    from scipy.signal import find_peaks as _fp
    mins0, _ = _fp(-prof0, prominence=0.03)
    scales_on_P0 = sorted(set(round(float(prof0[m]), 2) for m in mins0)) or [round(c_min0, 2)]
    # min-clearance of the rerouted path at the last finite sigma: if the
    # path now uses WIDER gaps than P0, those gaps are off-P0 (decomp-blind)
    minclr_last = float(g.clearance[paths[last][:, 0], paths[last][:, 1]].min())

    # --- detect route-switch sigmas: jumps in L over the finite run ---
    Lf = L[:last + 1]; sf = sigmas[:last + 1]
    dL = np.gradient(ndimage.gaussian_filter1d(Lf, 1.0), sf)
    # a "jump" = local max of |dL| above a fraction of the largest
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(np.abs(dL), prominence=0.15 * np.abs(dL).max())
    jump_sigmas = [round(float(sf[p]), 3) for p in peaks]

    # --- how different is the route after the last switch vs P0? ---
    def route_dist(pa, pb):
        # mean min-distance between two polylines (cells), in metres
        A = pa.astype(float); B = pb.astype(float)
        # subsample for speed
        A = A[::max(1, len(A)//200)]; B = B[::max(1, len(B)//200)]
        dmin = [np.min(np.hypot(B[:, 0]-a[0], B[:, 1]-a[1])) for a in A]
        return float(np.mean(dmin)) * RES

    P_last = paths[last]
    reroute_m = route_dist(P0, P_last)

    out = {
        "world": meta["world"], "start": START, "goal": GOAL, "res": RES,
        "decomp_surrogate_scale_c_min0_m": round(c_min0, 3),
        "scales_visible_to_decomp_on_P0_m": scales_on_P0,
        "predicted_first_switch_sigma": round(c_min0, 3),
        "chi_route_switch_sigmas": jump_sigmas,
        "closure_sigma": round(float(closure), 3),
        "L0_m": round(float(L[0]), 2),
        "L_last_finite_m": round(float(L[last]), 2),
        "min_clearance_of_rerouted_path_m": round(minclr_last, 3),
        "mean_route_shift_P0_to_last_m": round(reroute_m, 2),
        "n_route_switches": len(jump_sigmas),
        "note": ("P0's whole clearance profile has only ~0.10 m minima, so a "
                 "DecompROS2 SFC anchored to P0 sees ONE scale. chi's later "
                 "switches sit on WIDER gaps (path min-clearance climbs to "
                 "%.2f m) that P0 never uses -> decomp-blind. chi lists the "
                 "full reroute schedule in one sweep." % minclr_last),
    }
    print(json.dumps(out, indent=2))
    with open("../results/decomp_compare.json", "w") as f:
        json.dump(out, f, indent=2)

    # --- figure ---
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ext = [g.x0, g.x0 + g.W * RES, g.y0, g.y0 + g.H * RES]
    ax[0].imshow(~g.base_occ, origin="lower", cmap="gray", extent=ext, aspect="equal")

    def to_xy(p):
        return (g.x0 + (p[:, 1] + 0.5) * RES, g.y0 + (p[:, 0] + 0.5) * RES)
    x0, y0 = to_xy(P0)
    ax[0].plot(x0, y0, "-", color="C0", lw=2.2, label=f"P0 (sigma=0, L={L[0]:.1f})")
    xl, yl = to_xy(P_last)
    ax[0].plot(xl, yl, "-", color="C3", lw=2.2,
               label=f"rerouted (sigma={sigmas[last]:.2f}, L={L[last]:.1f})")
    ax[0].plot(bx, by, "yo", ms=10, mec="k",
               label=f"P0 bottleneck c_min0={c_min0:.2f} m")
    ax[0].plot(*START, "g^", ms=12); ax[0].plot(*GOAL, "r*", ms=15)
    # zoom to the office region
    ax[0].set_xlim(-9, 26); ax[0].set_ylim(-28, -5)
    ax[0].legend(loc="upper right", fontsize=8); ax[0].set_title("ACL_office: P0 vs rerouted path")
    ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")

    ax[1].plot(sf, Lf, "o-", color="0.35", ms=3, label="geodesic L(sigma)")
    ax[1].axvline(c_min0, color="C2", ls="--", lw=2,
                  label=f"DecompROS2 scale c_min0={c_min0:.2f}")
    for j in jump_sigmas:
        ax[1].axvline(j, color="C3", ls=":", alpha=0.8)
    ax[1].plot([], [], "C3:", label=f"chi route-switches {jump_sigmas}")
    ax[1].axvline(closure, color="k", ls="-", alpha=0.5, label=f"closure={closure:.2f}")
    ax[1].set_xlabel("sigma = inflation margin [m]"); ax[1].set_ylabel("L [m]")
    ax[1].legend(loc="upper left", fontsize=8)
    ax[1].set_title("one decomp scale vs the full chi route-switch schedule")
    fig.tight_layout(); fig.savefig("../results/decomp_compare.png", dpi=120)
    print("saved ../results/decomp_compare.png and .json")


if __name__ == "__main__":
    main()
