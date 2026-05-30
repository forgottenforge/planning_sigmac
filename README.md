# planning_sigmac

**A pre-processing layer that reads inflation-margin schedules for the
MIT-ACL [MIGHTY] trajectory planner from a configuration-space scan.**

Given an SDF world (boxes + cylinders) and a start–goal pair, this code
computes the σ-staircase of the start→goal geodesic length L(σ) as the
obstacle inflation σ grows. The σ values at which L jumps are the
inflation margins at which the optimal route changes topology — i.e.,
the schedule at which a safe-flight-corridor decomposition (DecompROS2)
anchored to the current path will need to be re-decomposed.

[MIGHTY]: https://github.com/mit-acl/mighty

The framework — χ(σ), κ, σ_c, χ_finite — is the same as the
[sigma-c-framework](https://pypi.org/project/sigma-c-framework/) v3.1.1,
applied here on occupancy grids rather than spectra/matrices.

---

## Headline results

### 1. Pre-registered localisation — 4 passages, 3 worlds, sub-cell

| world (passage)                       | clear W | predicted W/2 | measured σ | error  | res  |
|---------------------------------------|---------|---------------|------------|--------|------|
| `roi_map_test` (side door)            | 2.88    | 1.44          | 1.49       | 0.050  | 0.10 |
| `static_uncertainty_test2` (vert arm) | 2.45    | 1.225         | 1.205      | 0.020  | 0.05 |
| `static_uncertainty_test2` (horz arm) | 4.70    | 2.35          | 2.357      | 0.007  | 0.05 |
| `static_uncertainty_test4` (top arm)  | 3.67    | 1.835         | 1.838      | 0.003  | 0.05 |

Max error **0.050 m** — every hit inside ±1 grid cell.
Figure: [results/localization_summary.png](results/localization_summary.png).

### 2. What χ adds over a DecompROS2 SFC (ACL_office)

On `ACL_office.world` routing band1 → band3, the σ=0 optimum threads
five 0.20 m furniture gaps; its entire clearance profile has only
~0.10 m minima → a DecompROS2 SFC anchored to that path sees **one**
scale: 0.10 m. χ enumerates the full reroute schedule
**{0.10, 0.14, 0.20, 0.285, 0.365}**, closure 0.398 — the later
switches sit on **wider gaps the initial path never uses** (min-clearance
climbs 0.10 → 0.40 m). Figure: [results/decomp_compare.png](results/decomp_compare.png).

### Honest limits

- The ACL_office reroutes are spatially *local* (parallel furniture gaps,
  mean shift 0.49 m), not across-building homotopy changes.
- Information-content comparison vs. a faithful clearance/SFC surrogate.
  **No speed claim** — Python vs. optimised C++ would not be a fair race.
- Discrimination null on ACL_office (shuffle-all-obstacles) is *negative*
  (p = 0.38) — dense furniture is statistically scatter-like for κ.
  See *Project rounds* below for the calibration context.
- The route-switch staircase on a real MIGHTY world is shown on
  `ACL_office` only; other parseable worlds are single-corridor (clean
  localisation) or forests (no structure).

---

## Reproduce

```bash
# 1. clone this repo
git clone https://github.com/forgottenforge/planning_sigmac.git
cd planning_sigmac

# 2. fetch MIGHTY's worlds (not redistributed here; BSD-3-Clause, Kota Kondo)
git clone https://github.com/mit-acl/mighty.git mighty

# 3. dependencies
pip install -r requirements.txt

# 4. reproduce
cd src
python viz_localization.py                                # localization summary figure
python decomp_compare.py                                   # DecompROS2 vs chi comparison + figure
python run_map_sweep.py ../mighty/worlds/roi_map_test.world 0.10 -5 -10 1 -10 2.2 1.44
python run_map_sweep.py ../mighty/worlds/static_uncertainty_test2.world 0.05 0 -3.5 0 14 1.6 1.225
python run_map_sweep.py ../mighty/worlds/static_uncertainty_test2.world 0.05 -6 0.355 6 0.355 2.8 2.35
python run_map_sweep.py ../mighty/worlds/static_uncertainty_test4.world 0.05 -3 5.93 3.93 1 2.4 1.835
```

`run_map_sweep.py` arguments: `world res sx sy gx gy smax predicted_sigma_c`.

---

## Layout

```
planning_sigmac/
├── README.md            this file
├── LICENSE.txt          AGPL-3.0 / commercial dual license
├── requirements.txt     numpy, scipy, scikit-image, matplotlib
├── paper/               2-page technical note (LaTeX source + PDF)
├── src/
│   ├── mapworld.py            SDF box+cylinder parser with nested
│   │                          model→link→collision pose composition
│   ├── occupancy.py           cylinder-only Grid (legacy: rounds 1–4)
│   ├── criticality.py         chi, kappa, sigma_c, chi_finite
│   ├── parse_world.py         cylinder-only world parser (legacy)
│   ├── run_map_sweep.py       chi(sigma) on a single (world, start, goal)
│   ├── decomp_compare.py      DecompROS2-surrogate vs chi (ACL_office)
│   ├── run_office_discrim.py  shuffle-null discrimination (round 5)
│   ├── door_test.py           two-door calibration toy (round 4)
│   ├── dynamics.py            curvature-limited Hybrid-A* (rounds 2–3)
│   ├── viz_map.py             parse + visualise an SDF world
│   ├── viz_door.py            two-door story figure
│   ├── viz_localization.py    4-hit summary figure
│   └── survey_worlds.py       which MIGHTY worlds are parseable
└── results/             figures + JSON outputs
```

`mighty/` is git-ignored — clone it separately (see Reproduce).

---

## Project rounds

The headline above is round 6. Five earlier rounds are listed below
— both positive and negative outcomes — because the calibration the
round-6 numbers rest on is what the earlier rounds established.

| round | test                                                                                                                                    | outcome |
|-------|-----------------------------------------------------------------------------------------------------------------------------------------|---------|
| 1–3   | χ on MIGHTY forests (`easy`, `medium`, `hard`); σ on the obstacle-inflation **and** turning-radius axes; n_null up to 100               | **Negative.** Shuffle-null peaks are as sharp as the real map (p ≈ 0.4–0.7); a hopeful turning-radius signal (z=0.92) collapsed at n_θ=40, n_null=100 (z=0.64, p=0.48). Forests are scatter by design; χ correctly stays silent — calibration validated. |
| 4     | Two-door calibration toy: framed room, known door widths W = 1.2 m and 3.0 m; hard point prediction (not fitted) χ-peak at W/2          | **Positive (localisation).** Both doors at χ-peak inside one grid cell. Discrimination κ_struct / κ_rand = 2.4 (p = 0.06). |
| 5     | First real MIGHTY worlds via the SDF parser: `roi_map_test` + `ACL_office` band1 → band3 (657 obstacles)                                | **Mixed.** `roi_map_test` single side door localised to 0.05 m. `ACL_office` shows a real multi-scale stair, but the pre-committed shuffle-null is negative (p = 0.38) — dense furniture is statistically scatter-like for κ. |
| 6     | Pre-registered scales on three architectural worlds (`roi_map_test`, `static_uncertainty_test2`, `_test4`) + DecompROS2-surrogate comparison on `ACL_office` | **Positive.** See *Headline results* above — 4 hits ≤ 0.05 m, decomp 1 scale vs χ 5-step schedule. |

Pre-registration discipline applied throughout: every closure prediction
was fixed from the geometry before each sweep (only start/goal placement
was corrected between runs); the `ACL_office` discrimination null was
pre-committed to one design (shuffle all obstacles, keep type/size/yaw);
the decomp-comparison statistic (set of P0 clearance minima vs. set of χ
route-switches) does not depend on where peaks land, so it cannot be
post-hoc matched.

---

## License

AGPL-3.0 for open-source / non-commercial use; commercial license
available — see [LICENSE.txt](LICENSE.txt). The MIGHTY world files are
BSD-3-Clause (Kota Kondo, 2024) and are obtained separately, not
redistributed here.

## Contact

M. C. Wurm — `nfo@forgottenforge.xyz` — www.forgottenforge.xyz
