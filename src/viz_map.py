"""Quick visual sanity-check of a parsed SDF world's occupancy grid.
Draws the stamped obstacles so we can read off wall-gap / corridor scales
BEFORE running any chi sweep (prior-prediction discipline)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mapworld import parse_obstacles, MapGrid

path = sys.argv[1]
res = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
obs, meta = parse_obstacles(path)
g = MapGrid(obs, res=res, margin=1.5)

print(meta)
print("grid %dx%d  occupied %.2f%%  clearance median %.2f m"
      % (g.W, g.H, 100 * g.base_occ.mean(), np.median(g.clearance[~g.base_occ])))
print("\nparsed obstacles (type, x, y, yaw, a, b):")
for o in obs:
    print("  ", o[0], "  ".join("%.2f" % v for v in o[1:]))

extent = [g.x0, g.x0 + g.W * res, g.y0, g.y0 + g.H * res]
fig, ax = plt.subplots(figsize=(8, 9))
ax.imshow(~g.base_occ, origin="lower", cmap="gray", extent=extent, aspect="equal")
ax.set_title(meta["world"] + f"  ({meta['n_obstacles']} obstacles)")
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.grid(True, alpha=0.2)
out = "../results/map_" + meta["world"].replace(".world", "") + ".png"
fig.tight_layout(); fig.savefig(out, dpi=120)
print("\nsaved", out)
