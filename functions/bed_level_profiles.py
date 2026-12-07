"""Bed-level metrics (percentiles or mean) per along-estuary x-bin, and their slope.

Population per x-bin: the faces within the analysed width (y_range) that are channel (bed
below `threshold`) at t = 0 OR at the snapshot. The union includes channel widening, and with
the same cut-off for both times bank slopes barely enter.
"""
import numpy as np

from functions.map_output import get_face_coords, load_map_output
from functions.time_windows import nearest_time_index

BED_VAR = 'mesh2d_mor_bl'


def metric_value(values, metric):
    """'mean' or 'pNN' (percentile NN) of a 1-D array, ignoring NaN (NaN if nothing is left)."""
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan
    if metric == 'mean':
        return values.mean()
    return np.percentile(values, float(metric[1:]))


def channel_masks(bed_now, init_bl, face_x, width_mask, x_bins, threshold):
    """One boolean face mask per x-bin: channel at t = 0 or now, within width_mask."""
    channel = width_mask & ((init_bl < threshold) | (bed_now < threshold))   # NaN -> False
    return [channel & (face_x >= x_bins[k]) & (face_x < x_bins[k + 1]) for k in range(len(x_bins) - 1)]


def bed_level_profiles(bed_now, init_bl, face_x, width_mask, x_bins, metrics, threshold):
    """({metric: value per x-bin}, face count per x-bin)."""
    masks = channel_masks(bed_now, init_bl, face_x, width_mask, x_bins, threshold)
    profiles = {m: np.array([metric_value(bed_now[mask], m) for mask in masks]) for m in metrics}
    return profiles, [int(np.count_nonzero(mask)) for mask in masks]


def profiles_at_index(ds, time_index, metrics, x_bins, y_range, threshold, init_index=0):
    """{metric: value per x-bin} of the bed level in ds at time_index (reference bed for the
    channel population at init_index)."""
    face_x, face_y = get_face_coords(ds)
    width_mask = (face_y >= y_range[0]) & (face_y <= y_range[1])
    init_bl = ds[BED_VAR].isel(time=int(init_index)).values.copy()
    bed_now = ds[BED_VAR].isel(time=int(time_index)).values.copy()
    return bed_level_profiles(bed_now, init_bl, face_x, width_mask, x_bins, metrics, threshold)[0]


def profiles_at_date(run_dir, target_date, metrics, x_bins, y_range, threshold):
    """({metric: value per x-bin}, snapshot time) of a run at the map time nearest to target_date."""
    ds = load_map_output(run_dir, [BED_VAR])
    k = nearest_time_index(ds.time.values, target_date)
    snapshot_time = ds.time.values[k]
    profiles = profiles_at_index(ds, k, metrics, x_bins, y_range, threshold)
    ds.close()
    return profiles, snapshot_time


def autogenic_envelope(profiles, n_sigma=2):
    """(mean - n_sigma std, mean + n_sigma std) per x-bin over a list of profiles."""
    stack = np.vstack(profiles)
    mean, std = np.nanmean(stack, axis=0), np.nanstd(stack, axis=0)
    return mean - n_sigma * std, mean + n_sigma * std


def profile_slope(x_km, y, fit_range_km):
    """Least-squares slope [m/km] of a profile over fit_range_km (NaN bins skipped)."""
    ok = (x_km >= fit_range_km[0]) & (x_km <= fit_range_km[1]) & np.isfinite(y)
    if np.count_nonzero(ok) < 2:
        return np.nan
    x_dev = x_km[ok] - x_km[ok].mean()
    return np.sum(x_dev * (y[ok] - y[ok].mean())) / np.sum(x_dev ** 2)
