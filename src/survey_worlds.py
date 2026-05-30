"""Survey which MIGHTY worlds are parseable (local box+cylinder, no Fuel
meshes) and whether they are wall-dominated (architecture) or
cylinder/furniture-dominated. Helps pick the structured maps for the
pre-registered multi-map test."""
import glob, os
import numpy as np
from mapworld import parse_obstacles

WD = "../mighty/worlds"
worlds = sorted(glob.glob(os.path.join(WD, "*.world")))
print("%-34s %6s %6s %6s  %7s  %7s  %s" %
      ("world", "boxes", "cyls", "longW", "occ?", "extent", "note"))
for w in worlds:
    name = os.path.basename(w)
    # detect Fuel/external includes
    txt = open(w, encoding="utf-8", errors="replace").read()
    fuel = ("<include>" in txt and ("model://" in txt or "fuel" in txt.lower()))
    try:
        obs, meta = parse_obstacles(w)
    except Exception as e:
        print("%-34s  %s" % (name, "UNPARSEABLE: " + str(e)[:40]))
        continue
    boxes = [o for o in obs if o[0] == "box"]
    cyls = [o for o in obs if o[0] == "cyl"]
    longw = sum(1 for o in boxes if max(o[4], o[5]) >= 2.0)
    xs = np.array([o[1] for o in obs]); ys = np.array([o[2] for o in obs])
    ext = "%.0fx%.0f" % (xs.max() - xs.min(), ys.max() - ys.min())
    note = "FUEL-include" if fuel else ("wall-dom" if longw > len(cyls) else "clutter-dom")
    print("%-34s %6d %6d %6d  %7s  %7s  %s" %
          (name, len(boxes), len(cyls), longw, "-", ext, note))
