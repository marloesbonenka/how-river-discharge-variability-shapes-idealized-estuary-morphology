"""Reading cross-section time series from Delft3D-FM his files."""
from pathlib import Path

import numpy as np
import xarray as xr

from functions.run_folders import HIS_FILE, run_parts

CUMULATIVE_VARS = ('cross_section_bedload_sediment_transport', 'cross_section_suspended_sediment_transport')


def decode_names(name_array):
    """Strings from a his-file name variable (bytes or char arrays, NUL padded)."""
    out = []
    for item in np.asarray(name_array):
        if isinstance(item, bytes):
            s = item.decode("utf-8", errors="ignore")
        elif np.ndim(item) == 0:
            s = str(item)
        else:
            s = "".join(c.decode("utf-8", errors="ignore") if isinstance(c, bytes) else str(c) for c in item)
        out.append(s.replace("\x00", "").strip())
    return out


def his_paths(run_dir):
    """His files of all parts of a run (see run_parts), oldest first."""
    return [p / HIS_FILE for p in run_parts(run_dir) if (p / HIS_FILE).exists()]


def cross_section_km(ds):
    """Along-estuary position [km] of each cross-section: mean x of its nodes."""
    coords = ds['cross_section_geom_node_coordx'].values
    counts = ds['cross_section_geom_node_count'].values.astype(int)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    return np.array([coords[s:s + c].mean() / 1000.0 for s, c in zip(starts, counts)])


def load_cross_section_series(paths, var_name, cache_file, km_range=(20, 45)):
    """(km positions, times, values (time, km)) of a cross-section variable for the sections
    within km_range, sorted by km. Parts of a run are stitched (cumulative variables continue
    from the end of the previous part). Cached in cache_file (netCDF, one file per run, one
    variable per call is added)."""
    cache_file = Path(cache_file)
    if cache_file.exists():
        with xr.open_dataset(cache_file) as ds:
            if var_name in ds:
                print(f"Loading '{var_name}' from cache: {cache_file}")
                return ds['km_positions'].values, ds['t'].values, ds[var_name].values

    print(f"Loading '{var_name}' from HIS files: {[str(p) for p in paths]}")
    values, times, offset = [], [], None
    for path in paths:
        with xr.open_dataset(path) as ds:
            km_all = cross_section_km(ds)
            idx = np.flatnonzero((km_all >= km_range[0]) & (km_all <= km_range[1]))
            idx = idx[np.argsort(km_all[idx])]
            part = ds[var_name].isel(cross_section=idx).values
            t = ds['time'].values
        if offset is not None and var_name in CUMULATIVE_VARS:
            part = part + offset
        if times and len(t) > 1:   # restart part: continue the time axis of the previous part
            t = t + (times[-1][-1] - t[0]) + (t[1] - t[0])
        values.append(part)
        times.append(t)
        offset = part[-1]
    km, values, times = km_all[idx], np.concatenate(values), np.concatenate(times)

    ds_new = xr.Dataset({var_name: (['time', 'km'], values), 'km_positions': (['km'], km), 't': (['time'], times)},
                        coords={'time': times, 'km': km})
    if cache_file.exists():
        with xr.open_dataset(cache_file) as ds_old:
            ds_old = ds_old.load()
        ds_old[var_name] = ds_new[var_name]
        ds_new = ds_old
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    ds_new.to_netcdf(cache_file, encoding={v: dict(zlib=True, complevel=4) for v in ds_new.data_vars})
    print(f"  Saved/updated cache: {cache_file}")
    return km, times, values


def read_his_sections(his_path, sections, var):
    """Time (datetime64) and {section: series of `var`} for cross-sections given by name or
    by estuary km (-> 'ObservationCrossSection_Estuary_km<km>')."""
    with xr.open_dataset(his_path) as ds:
        names = decode_names(ds["cross_section_name"].values)
        data = ds[var].transpose("time", "cross_section").values
        out = {}
        for section in sections:
            name = section if isinstance(section, str) else f"ObservationCrossSection_Estuary_km{section}"
            if name not in names:
                raise ValueError(f"Cross-section '{name}' not in {his_path}")
            out[section] = data[:, names.index(name)]
        return np.asarray(ds.time.values).astype("datetime64[ns]"), out
