"""Summary figure: sigma_c localises KNOWN MIGHTY corridor/door widths to
sub-cell, across three real worlds. Predicted = (read off geometry)/2,
measured = the inflation at which that passage closes in the chi sweep.
All predictions fixed before the (correctly-placed) measurement."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, world, clear width [m], predicted sigma_c=W/2, measured, grid res)
HITS = [
    ("roi_map_test\nside door",        "roi_map_test", 2.88, 1.44,  1.49,  0.10),
    ("cross\nvertical arm",            "test2",        2.45, 1.225, 1.205, 0.05),
    ("cross\nhorizontal arm",          "test2",        4.70, 2.35,  2.357, 0.05),
    ("L-corridor\ntop arm",            "test4",        3.67, 1.835, 1.838, 0.05),
]

pred = np.array([h[3] for h in HITS])
meas = np.array([h[4] for h in HITS])
res = np.array([h[5] for h in HITS])
err = np.abs(meas - pred)

fig, ax = plt.subplots(figsize=(7, 7))
lim = [0, 2.7]
ax.plot(lim, lim, "k--", alpha=0.5, label="perfect: measured = W/2")
# +/- one grid cell band
ax.fill_between(lim, [l - 0.1 for l in lim], [l + 0.1 for l in lim],
                color="0.8", alpha=0.5, label="+/- 1 cell (res<=0.10 m)")
ax.errorbar(pred, meas, yerr=res / 2, fmt="o", ms=10, color="C3",
            ecolor="0.4", capsize=4, zorder=5)
for h, p, m in zip(HITS, pred, meas):
    ax.annotate(h[0], (p, m), (p + 0.06, m - 0.16), fontsize=8.5,
                color="0.2", ha="left")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("predicted closure  sigma_c = W/2  [m]  (from geometry, pre-registered)")
ax.set_ylabel("measured closure sigma_c [m]  (chi sweep)")
ax.set_title("sigma_c reads real MIGHTY corridor widths to sub-cell\n"
             "4 passages, 3 worlds, max error %.3f m" % err.max())
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig("../results/localization_summary.png", dpi=120)
print("max error %.3f m; errors:" % err.max(),
      [(h[0].replace(chr(10), " "), round(float(e), 3)) for h, e in zip(HITS, err)])
print("saved ../results/localization_summary.png")
