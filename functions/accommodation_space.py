"""Accommodation space from the detailed hydro runs: high water level above the bar top.

Per along-estuary x-bin, the 95th percentile over all timesteps and faces of the water level
(high water) and of the bed level (bar top). Faces that are wet in fewer than
wet_fraction_threshold of the timesteps (dry land) are left out.
"""
import numpy as np

from functions.map_output import get_face_coords, load_map_output

WATER_LEVEL_VAR = 'mesh2d_s1'
BED_VAR = 'mesh2d_mor_bl'


def _percentile_finite(values, q):
    values = values[np.isfinite(values)]
    return np.percentile(values, q) if values.size else np.nan


def accommodation_profiles(run_dir, x_edges, wet_fraction_threshold):
    """{'p95_wl', 'p95_bl'}: p95 water and bed level per x-bin (edges x_edges [m])."""
    ds = load_map_output(run_dir, [WATER_LEVEL_VAR, BED_VAR])
    face_x = get_face_coords(ds)[0]
    water_level = ds[WATER_LEVEL_VAR].values
    bed = ds[BED_VAR].values
    ds.close()
    if bed.ndim == 1:
        bed = bed[np.newaxis, :]
    active = np.isfinite(water_level).mean(axis=0) >= wet_fraction_threshold
    face_x, water_level, bed = face_x[active], water_level[:, active], bed[:, active]

    n_bins = len(x_edges) - 1
    out = {'p95_wl': np.full(n_bins, np.nan), 'p95_bl': np.full(n_bins, np.nan)}
    bin_idx = np.digitize(face_x, x_edges) - 1
    for b in range(n_bins):
        sel = bin_idx == b
        if sel.any():
            out['p95_wl'][b] = _percentile_finite(water_level[:, sel].ravel(), 95)
            out['p95_bl'][b] = _percentile_finite(bed[:, sel].ravel(), 95)
    print(f"  {run_dir.name}: accommodation profiles computed")
    return out
