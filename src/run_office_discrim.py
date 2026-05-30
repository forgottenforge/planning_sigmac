"""Discrimination test for ACL_office: does chi ring on the real office
arrangement more sharply than on RANDOM arrangements of the same pieces?

Pre-committed design (no forking paths):
  - statistic: kappa_finite = chi_max/chi_mean over the leading finite-L
    run of the start->goal geodesic. Captures stair sharpness; does NOT
    depend on WHERE peaks land, so it cannot be post-hoc tuned.
  - null: shuffle EVERY obstacle's (x,y) uniformly in the original
    bounding box; keep type, size, yaw. Preserves count + shape + density,
    destroys arrangement.
  - prediction (stated before running): kappa_real > kappa_null.

Disconnected nulls (no finite run) -> kappa=0 (honest: no traversable
multi-step structure). We also report p among CONNECTED-only nulls
(more conservative). Same start/goal/res/sigmas for real and null.
"""
from __future__ import annotations
import json
import numpy as np

from mapworld import parse_obstacles, MapGrid
import criticality as C

WORLD = "../mighty/worlds/ACL_office.world"
RES = 0.10
START = (0.0, -8.0)
GOAL = (10.0, -24.0)
SMAX = 1.2
N_SIGMA = 50
N_NULL = 50
SEED = 0


def kappa_of(obstacles, sigmas):
    g = MapGrid(obstacles, res=RES, margin=2.0)
    o = C.scan(g, sigmas, START, GOAL)
    d, kap, sc, ssub = C.chi_finite(sigmas, o["geodesic"])
    n_finite = int(np.isfinite(o["geodesic"]).sum())
    connected0 = bool(np.isfinite(o["geodesic"][0]))
    return kap, sc, n_finite, connected0


def main():
    obs, meta = parse_obstacles(WORLD)
    sigmas = np.linspace(0.0, SMAX, N_SIGMA)
    xs = np.array([o[1] for o in obs]); ys = np.array([o[2] for o in obs])
    xlo, xhi, ylo, yhi = xs.min(), xs.max(), ys.min(), ys.max()

    kap_real, sc_real, nfin_real, conn_real = kappa_of(obs, sigmas)
    print("REAL  kappa=%.2f  sigma_c=%.3f  finite_pts=%d  connected@0=%s"
          % (kap_real, sc_real, nfin_real, conn_real))

    rng = np.random.default_rng(SEED)
    null_kap, null_conn = [], []
    for i in range(N_NULL):
        shuffled = []
        for o in obs:
            t, x, y, yaw, a, b = o
            nx = rng.uniform(xlo, xhi); ny = rng.uniform(ylo, yhi)
            shuffled.append((t, nx, ny, yaw, a, b))
        k, _, nf, c0 = kappa_of(shuffled, sigmas)
        if nf < 3:
            k = 0.0
        null_kap.append(k); null_conn.append(c0)
        print("  null %2d  kappa=%.2f  connected@0=%s" % (i, k, c0))

    null_kap = np.array(null_kap); null_conn = np.array(null_conn, bool)
    p_all = float((null_kap >= kap_real).mean())
    conn = null_conn & (null_kap > 0)
    p_conn = float((null_kap[conn] >= kap_real).mean()) if conn.any() else None

    out = {
        "world": meta["world"], "start": START, "goal": GOAL,
        "res": RES, "smax": SMAX, "n_sigma": N_SIGMA, "n_null": N_NULL,
        "kappa_real": round(kap_real, 3),
        "sigma_c_real": round(float(sc_real), 3),
        "kappa_null_mean": round(float(null_kap.mean()), 3),
        "kappa_null_p95": round(float(np.percentile(null_kap, 95)), 3),
        "kappa_null_max": round(float(null_kap.max()), 3),
        "n_null_connected": int(null_conn.sum()),
        "p_all_nulls_ge_real": p_all,
        "p_connected_nulls_ge_real": p_conn,
    }
    print("\n" + json.dumps(out, indent=2))
    with open("../results/office_discrim.json", "w") as f:
        json.dump(out, f, indent=2)
    print("saved ../results/office_discrim.json")


if __name__ == "__main__":
    main()
