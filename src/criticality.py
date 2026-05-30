"""sigma_c on a configuration-space map.

The control parameter sigma is obstacle inflation (metres). For each
sigma we measure observables of the *free space*, then take the
susceptibility chi(sigma) = |dO/dsigma|. The peak marks the inflation
scale at which the map's structure changes most.

Observables
-----------
- free_fraction(sigma): area of free space. Smooth, monotone-ish.
  chi here ~ obstacle perimeter; this is the trivial "clearance" signal.
- geodesic(sigma): shortest start->goal path length on the inflated
  grid. This JUMPS when a corridor closes and the route must detour.
  This is the non-trivial signal a clearance map cannot give: it is a
  *global, route-level* quantity, not a local width.
- n_components(sigma): connected components of free space.
- reachable(sigma): is goal reachable from start at all.

We report chi for each, find peaks, and (separately) build the baseline
maps (clearance / medial axis / persistent homology) so we can ask the
honest question: does chi add anything a clearance map doesn't?
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage

try:
    from skimage.graph import route_through_array
    _HAVE_SKIMAGE_GRAPH = True
except Exception:
    _HAVE_SKIMAGE_GRAPH = False


def geodesic_length(free: np.ndarray, start_rc, goal_rc, res: float):
    """Shortest path length (metres) start->goal through free cells.

    free[i,j] True = traversable. Returns np.inf if unreachable.
    Uses skimage's route_through_array on a cost grid (1 in free,
    huge in obstacles), geometric (diagonal-aware) steps.
    """
    if not _HAVE_SKIMAGE_GRAPH:
        raise RuntimeError("skimage.graph required")
    # cost: 1 in free space, large in obstacles (so the route avoids them)
    cost = np.where(free, 1.0, 1e6)
    try:
        indices, weight = route_through_array(
            cost, start_rc, goal_rc, fully_connected=True, geometric=True)
    except Exception:
        return np.inf
    # If the route had to cross obstacles, it is not a valid free path.
    if weight >= 1e5:
        return np.inf
    return float(weight) * res


def reachable(free: np.ndarray, start_rc, goal_rc) -> bool:
    lbl, n = ndimage.label(free)
    a = lbl[start_rc]
    b = lbl[goal_rc]
    return bool(a != 0 and a == b)


def n_free_components(free: np.ndarray) -> int:
    _, n = ndimage.label(free)
    return int(n)


def scan(grid, sigmas, start_xy, goal_xy):
    """Return a dict of observable arrays over the sigma sweep."""
    s_rc = grid.cell_of(*start_xy)
    g_rc = grid.cell_of(*goal_xy)
    # clamp into bounds
    s_rc = (min(max(s_rc[0], 0), grid.H - 1), min(max(s_rc[1], 0), grid.W - 1))
    g_rc = (min(max(g_rc[0], 0), grid.H - 1), min(max(g_rc[1], 0), grid.W - 1))

    area = np.empty(len(sigmas))
    geo = np.empty(len(sigmas))
    ncomp = np.empty(len(sigmas))
    reach = np.empty(len(sigmas), dtype=bool)

    for k, s in enumerate(sigmas):
        occ = grid.inflated(s)
        free = ~occ
        area[k] = free.sum() / free.size
        ncomp[k] = n_free_components(free)
        reach[k] = reachable(free, s_rc, g_rc)
        geo[k] = geodesic_length(free, s_rc, g_rc, grid.res) if reach[k] else np.inf

    return {
        "sigma": np.asarray(sigmas, float),
        "free_fraction": area,
        "geodesic": geo,
        "n_components": ncomp,
        "reachable": reach,
        "start_rc": s_rc, "goal_rc": g_rc,
    }


def chi_finite(sigma, O, kernel=0.6):
    """Susceptibility over the leading finite-L run only.

    Isolates a route-switch jump (finite->finite step) from the
    connectivity break (finite->inf), so the inf tail does not dominate
    kappa. Returns (chi, kappa, sigma_c, sigma_sub).
    """
    O = np.asarray(O, float)
    finite = np.isfinite(O)
    if not finite.any():
        return np.array([]), 0.0, np.nan, np.array([])
    first_inf = int(np.argmax(~finite)) if (~finite).any() else len(O)
    if first_inf < 3:
        return np.array([]), 0.0, np.nan, np.array([])
    s = sigma[:first_inf]
    o = O[:first_inf]
    sm = ndimage.gaussian_filter1d(o, kernel)
    d = np.abs(np.gradient(sm, s))
    kap = float(d.max() / d.mean()) if d.mean() > 0 else 0.0
    sc = float(s[int(np.argmax(d))])
    return d, kap, sc, s


def chi(sigma, O, kernel=0.6):
    """Susceptibility = |d(smoothed O)/dsigma|. Handles inf by masking."""
    O = np.asarray(O, float)
    finite = np.isfinite(O)
    if finite.sum() < 3:
        return np.zeros_like(sigma), 0.0, np.nan
    Of = O.copy()
    # For geodesic with inf tail (unreachable), treat the jump explicitly:
    # replace inf by a large but finite sentinel = max finite * 1.5 so the
    # derivative shows the closing as a spike, not a NaN.
    if (~finite).any():
        big = np.nanmax(O[finite]) * 1.5
        Of[~finite] = big
    sm = ndimage.gaussian_filter1d(Of, kernel)
    d = np.abs(np.gradient(sm, sigma))
    kap = float(d.max() / d.mean()) if d.mean() > 0 else 0.0
    sc = float(sigma[int(np.argmax(d))])
    return d, kap, sc
