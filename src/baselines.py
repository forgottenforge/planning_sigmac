"""Honest baselines that chi(sigma) must beat or it adds nothing.

1. clearance map  : distance transform = local corridor half-width.
2. medial axis    : skeleton of free space + its clearance profile.
3. persistent homology on the inflation filtration: the topological-
   persistence answer to "at what scale do loops/components die?".

The key comparison: the global geodesic-jump scale from chi(sigma)
versus the clearance histogram. A clearance map tells you the SMALLEST
gap anywhere; it does NOT tell you the inflation at which the START->GOAL
ROUTE flips. If chi's peak coincides with a clearance minimum, chi is
redundant. If chi's peak marks a route flip that the clearance minimum
does not single out, chi adds something.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage


def clearance_stats(grid):
    """Clearance (m) over free cells of the base map."""
    free = ~grid.base_occ
    cl = grid.clearance[free]
    return {
        "min": float(cl.min()),
        "median": float(np.median(cl)),
        "p05": float(np.percentile(cl, 5)),
        "p01": float(np.percentile(cl, 1)),
        "map": grid.clearance,
    }


def medial_axis_clearance(grid):
    """Medial axis (skeleton) and the clearance values along it.

    The set of local clearance minima ALONG the medial axis are the
    canonical 'narrow passages'. This is the textbook narrow-passage
    detector we are competing against.
    """
    from skimage.morphology import medial_axis
    free = ~grid.base_occ
    skel, dist = medial_axis(free, return_distance=True)
    axis_clear = grid.clearance[skel]
    return {
        "skeleton": skel,
        "axis_clearance_m": axis_clear,
        "axis_min_m": float(axis_clear.min()) if axis_clear.size else np.nan,
    }


def persistence_inflation(grid, sigmas):
    """Persistent homology of free space across the inflation filtration.

    We build, for each cell, the inflation value at which it becomes
    occupied (= its clearance). Sublevel-set filtration of the
    'occupation time' field gives the births/deaths of free-space
    components and loops as sigma grows. gudhi CubicalComplex does this.

    Returns the most-persistent H1 (loop) feature's death scale, which
    is the topological analogue of 'the inflation at which the main
    corridor structure collapses'.
    """
    try:
        import gudhi
    except Exception:
        return {"available": False}

    # occupation field: a cell "dies" (becomes obstacle) at sigma=clearance.
    # Free space at sigma = {clearance > sigma}. To study free-space
    # topology growing-obstacle, filtrate by -clearance (so low sigma =
    # early). Use superlevel of clearance == sublevel of (max-clearance).
    cl = grid.clearance.astype(np.float64)
    # sublevel filtration on (maxcl - clearance): cells with high clearance
    # (wide free space) enter first; narrow corridors enter late.
    field = cl.max() - cl
    cc = gudhi.CubicalComplex(top_dimensional_cells=field)
    cc.persistence()
    h1 = cc.persistence_intervals_in_dimension(1)
    if len(h1) == 0:
        return {"available": True, "n_loops": 0}
    # persistence = death - birth; map back to clearance scale
    lifetimes = [(d - b, b, d) for b, d in h1 if np.isfinite(d)]
    lifetimes.sort(reverse=True)
    # convert the field value to a clearance value: clearance = maxcl - field
    top = lifetimes[0]
    return {
        "available": True,
        "n_loops": len(h1),
        "top_lifetime": float(top[0]),
        "top_birth_clearance_m": float(cl.max() - top[1]),
        "top_death_clearance_m": float(cl.max() - top[2]) if np.isfinite(top[2]) else np.nan,
    }
