"""Cross-sections through the map output and the channels in them.

A cross-section at x is sampled at n_y points between y_range (nearest face centre). A sample
is wet when water level - bed level exceeds a threshold; a channel is a run of consecutive wet
samples.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from functions.map_output import get_face_coords, load_map_output

BED_VAR = 'mesh2d_mor_bl'
WATER_LEVEL_VAR = 'mesh2d_s1'


def section_face_index(face_x, face_y, x_km, y_range, n_y):
    """(y samples, face index of every sample, shape (len(x_km), n_y))."""
    y = np.linspace(*y_range, n_y)
    xx, yy = np.meshgrid(np.asarray(x_km) * 1000.0, y, indexing='ij')
    _, idx = cKDTree(np.column_stack((face_x, face_y))).query(np.column_stack((xx.ravel(), yy.ravel())))
    return y, idx.reshape(xx.shape)


def ebb_cross_sections(run_dir, x_km, y_range, n_y, ebb_hours):
    """Final bed level and ebb (minimum over the last ebb_hours) water level on the
    cross-sections: (y samples, bed (n_x, n_y), water level (n_x, n_y))."""
    ds = load_map_output(run_dir, [WATER_LEVEL_VAR, BED_VAR])
    try:
        times = np.asarray(ds['time'].values).astype('datetime64[ns]')
        ebb_idx = np.where(times >= times[-1] - np.timedelta64(ebb_hours, 'h'))[0]
        bed = ds[BED_VAR].isel(time=-1).values
        wl_ebb = ds[WATER_LEVEL_VAR].isel(time=ebb_idx).min(dim='time', skipna=True).values
        face_x, face_y = get_face_coords(ds)
    finally:
        ds.close()
    print(f"  {run_dir.name}: ebb window {times[ebb_idx[0]]} to {times[-1]} ({ebb_idx.size} maps)")
    y, idx = section_face_index(face_x, face_y, x_km, y_range, n_y)
    return y, np.asarray(bed, dtype=float)[idx], np.asarray(wl_ebb, dtype=float)[idx]


def channel_widths(y, bed, water_level, wet_threshold):
    """Widths [m] of the channels in one cross-section."""
    depth = water_level - bed
    wet = np.isfinite(depth) & (depth > wet_threshold)
    changes = np.diff(np.concatenate(([0], wet.astype(int), [0])))
    starts, ends = np.where(changes == 1)[0], np.where(changes == -1)[0]
    return (ends - starts) * float(np.mean(np.diff(y)))


def centred_running_mean(values, window):
    """Centred running mean, with a shorter window at the ends."""
    return pd.Series(values).rolling(window, center=True, min_periods=1).mean().to_numpy()
