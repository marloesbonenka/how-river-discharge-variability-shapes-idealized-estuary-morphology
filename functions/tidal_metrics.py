"""Tidal metrics of the detailed-hydro runs: tidal intrusion limit and tidal range (map output),
tidal prism (his output)."""
import numpy as np
import xarray as xr

from functions.cross_sections import section_face_index
from functions.his_output import decode_names
from functions.map_output import face_dim, get_face_coords, load_map_output, sort_by_time


# --- tidal intrusion ------------------------------------------------------------------------

def mean_velocity_matrix(ds, face_x, var_name, x_edges):
    """Cross-sectional mean of `var_name` per x-bin and time step, shape (n_time, n_bins)."""
    bin_idx = np.digitize(face_x, x_edges) - 1
    n_bins = len(x_edges) - 1
    ubar = np.full((len(ds.time), n_bins), np.nan)
    for t in range(len(ds.time)):
        values = ds[var_name].isel(time=t).values
        for b in range(n_bins):
            in_bin = bin_idx == b
            if in_bin.any():
                ubar[t, b] = np.nanmean(values[in_bin])
    return ubar


def flood_front(profile, x_centers, threshold):
    """Landward limit of flood flow: the first x (moving landward) where the profile is no
    longer above `threshold`. NaN if there is no flood flow at the seaward end."""
    active = profile > threshold
    if not active[0]:
        return np.nan
    for i in range(len(profile)):
        if not active[i]:
            return x_centers[i]
    return x_centers[-1]


# --- tidal prism ----------------------------------------------------------------------------

def mouth_discharge_signal(his_paths, n_days, mouth_keywords, river_keywords, variable='cross_section_discharge'):
    """Tidal discharge through the mouth over the last n_days of the his output: discharge at
    the mouth section minus that at the river section (removes the river flow), sign flipped
    so flood is positive. Returns (time [s] from the window start, signal [m3/s])."""
    with xr.open_mfdataset(his_paths, coords='minimal', compat='override') as ds:
        t_end = ds.time.values[-1]
        ds = ds.sel(time=slice(t_end - np.timedelta64(int(n_days * 24 * 3600), 's'), t_end))
        names = decode_names(ds['cross_section_name'].values)
        idx_mouth = _find_section(names, mouth_keywords)
        idx_river = _find_section(names, river_keywords)
        if idx_mouth is None:
            print('    [WARNING] Mouth keywords not found. Defaulting to index 0.')
            idx_mouth = 0
        q = ds[variable].values
        signal = -q[:, idx_mouth]
        if idx_river is None:
            print('    [WARNING] Upstream keywords not found. No river correction applied.')
        else:
            signal = -(q[:, idx_mouth] - q[:, idx_river])
        time_s = (ds.time.values - ds.time.values[0]) / np.timedelta64(1, 's')
    return time_s.astype(float), signal


def tidal_prism(time_s, signal):
    """Tidal prism [m3] as sum(|Q|) dt / 2 over the window of the signal (flood plus ebb
    volume, halved)."""
    return np.sum(np.abs(signal)) * np.median(np.diff(time_s)) / 2


def _find_section(names, keywords):
    return next((i for i, name in enumerate(names) if any(k in name for k in keywords)), None)


# --- tidal range and thalweg depth -----------------------------------------------------------

def detailed_hydro_profiles(run_dir, x_km, y_range, n_y, range_x_edges, wet_threshold, final_hours=12,
                            bed_var='mesh2d_mor_bl', wl_var='mesh2d_s1'):
    """Hydrodynamics of a detailed-hydro run on its (final) bed, over the last final_hours
    (one tidal cycle for 12 h):

    bed, wl_max, wl_min, depth_max, depth_min : at the thalweg of each cross-section x_km
        (cross-sections sampled at n_y points within y_range, see section_face_index)
    wl_min_full, bed_full : minimum water level and bed on all cross-section samples
    range_x_km, range_x : tidal range (per-face max - min water level) averaged per x-bin
        (edges range_x_edges [m]) over the faces within y_range that stay wet (low water more
        than wet_threshold above the bed; falling-dry faces would clip the range at the bed)
    """
    ds = sort_by_time(load_map_output(run_dir, [wl_var, bed_var]))
    try:
        fd_bed, fd_wl = face_dim(ds, bed_var), face_dim(ds, wl_var)
        if fd_bed != fd_wl:
            raise ValueError(f"{bed_var} and {wl_var} on different faces")
        face_x, face_y = get_face_coords(ds)
        _, idx = section_face_index(face_x, face_y, x_km, y_range, n_y)
        t = np.asarray(ds.time.values).astype("datetime64[ns]")
        sel = np.where(t >= t[-1] - np.timedelta64(final_hours, "h"))[0]
        wl_fin = ds[wl_var].isel(time=sel).transpose("time", fd_wl).values
        bed_faces = ds[bed_var].isel(time=-1).transpose(fd_bed).values
    finally:
        ds.close()

    wl_hi, wl_lo = np.nanmax(wl_fin, axis=0), np.nanmin(wl_fin, axis=0)
    keep = ((wl_lo - bed_faces) > wet_threshold) & (face_y >= y_range[0]) & (face_y <= y_range[1])
    n_bins = len(range_x_edges) - 1
    b = np.digitize(face_x[keep], range_x_edges) - 1
    ok = (b >= 0) & (b < n_bins)
    n = np.bincount(b[ok], minlength=n_bins)
    s = np.bincount(b[ok], weights=(wl_hi - wl_lo)[keep][ok], minlength=n_bins)
    range_x = np.where(n > 0, s / np.maximum(n, 1), np.nan)

    wl_max, wl_min, bed = wl_hi[idx], wl_lo[idx], bed_faces[idx]
    rows = np.arange(idx.shape[0])
    thalweg = np.nanargmin(bed, axis=1)                    # thalweg sample per section
    bed_t, wmax, wmin = bed[rows, thalweg], wl_max[rows, thalweg], wl_min[rows, thalweg]
    return dict(
        bed=bed_t, wl_max=wmax, wl_min=wmin,
        depth_max=np.clip(wmax - bed_t, 0, None),
        depth_min=np.clip(wmin - bed_t, 0, None),
        wl_min_full=wl_min, bed_full=bed,
        range_x_km=0.5 * (range_x_edges[:-1] + range_x_edges[1:]) / 1000, range_x=range_x,
    )
