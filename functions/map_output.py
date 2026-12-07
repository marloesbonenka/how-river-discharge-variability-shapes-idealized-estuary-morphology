"""Loading Delft3D-FM map output through a netCDF cache.

Reading the partitioned map files (48 MPI domains) of a 6-year run takes long, so each variable
of each run is merged once into a cache file
    <run folder parent>/cached_data/mapoutput_<variable>_<run folder>_bbox_1_1_45000_15000.nc
and read from there afterwards. A cache is rebuilt when a map file is newer than it, and
extended when a variable or time step is missing.
"""
import glob
from pathlib import Path
from uuid import uuid4

import numpy as np
import xarray as xr
import xugrid as xu
import dfm_tools as dfmt
from scipy.spatial import cKDTree

from functions.run_folders import run_parts

CACHE_BBOX = (1, 1, 45000, 15000)   # xmin, ymin, xmax, ymax [m]: the whole model domain
MESH_REFERENCE_ATTRS = (
    'node_coordinates', 'face_node_connectivity', 'edge_node_connectivity', 'face_coordinates',
    'edge_coordinates', 'boundary_node_connectivity', 'face_face_connectivity',
)


def load_map_output(run_dir, var_names, cache_dir=None):
    """Map variables of a run (all its parts, see run_parts) as an xugrid UgridDataset.

    cache_dir : defaults to <run_dir parent>/cached_data
    """
    run_dir = Path(run_dir)
    cache_dir = Path(cache_dir) if cache_dir is not None else run_dir.parent / 'cached_data'
    parts = [p for p in run_parts(run_dir) if any((p / 'output').glob('*_map.nc'))] or [run_dir]
    ds = load_or_update_map_cache(cache_dir, run_dir.name, parts, var_names, bbox=CACHE_BBOX)
    if ds is None:
        raise FileNotFoundError(f"No map output for {run_dir}")
    return ds


def sort_by_time(ds):
    """Dataset with time ascending and duplicate times dropped (an extended cache can hold
    time blocks out of order)."""
    t = np.asarray(ds.time.values)
    if np.any(np.diff(t) <= np.timedelta64(0)):
        ds = ds.isel(time=np.unique(t, return_index=True)[1])
    return ds


def get_face_coords(ds):
    """(face_x, face_y) of a UgridDataset."""
    return np.asarray(ds.grids[0].face_x), np.asarray(ds.grids[0].face_y)


def face_dim(ds, var_name):
    """Name of the (single) face dimension of a map variable."""
    dims = [d for d in ds[var_name].dims if d != "time"]
    if len(dims) != 1:
        raise ValueError(f"Expected one face dimension in {var_name}, got {ds[var_name].dims}")
    return dims[0]


def nearest_face_index(ds_from, ds_to):
    """Index array mapping the faces of ds_from onto the faces of ds_to (nearest face centre),
    or None when both have the same faces."""
    a = np.column_stack(get_face_coords(ds_from))
    b = np.column_stack(get_face_coords(ds_to))
    if a.shape == b.shape and np.allclose(a, b):
        return None
    distance, idx = cKDTree(a).query(b)
    print(f"  [grid] different face sets, nearest-face mapping (max distance {distance.max():.1f} m)")
    return idx


def values_at_time(ds, var_name, time_index, face_index=None):
    """Values of a map variable at one time step, optionally mapped with nearest_face_index."""
    values = np.asarray(ds[var_name].isel(time=int(time_index)).values)
    return values if face_index is None else values[face_index]


def cache_tag(bbox):
    return "full" if bbox is None else "bbox_" + "_".join(str(int(v)) for v in bbox)


def cache_path(cache_dir, folder_name, var_name, bbox=CACHE_BBOX):
    suffix = "" if bbox is None else f"_{cache_tag(bbox)}"
    return Path(cache_dir) / f"mapoutput_{var_name}_{Path(folder_name).name}{suffix}.nc"


def load_or_update_map_cache(cache_dir, folder_name, run_paths, var_names, bbox=CACHE_BBOX):
    """Variables `var_names` of the run parts `run_paths`, from the cache if it is up to date,
    otherwise read from the map files and merged into the cache. None if there is no output."""
    run_paths = list(run_paths)
    print(f"[map-cache] Scenario: {folder_name}")
    paths = [cache_path(cache_dir, folder_name, v, bbox) for v in var_names]
    if _cache_is_fresh(paths, run_paths):
        print("[map-cache]   cache is up-to-date, skipping map-partition reload")
        return _merge([xu.open_dataset(p) for p in paths])

    ds_all = _read_map_parts(run_paths, var_names, bbox)
    if ds_all is None:
        return None

    datasets = []
    for var_name, path in zip(var_names, paths):
        print(f"[map-cache]   cache var: {var_name}")
        ds_existing = None
        if path.exists():
            print(f"[map-cache]     existing: {path.name}")
            ds_existing = xu.open_dataset(path)
        ds_out = _extend_cache(ds_existing, _select_with_topology(ds_all, [var_name]))

        if ds_out is ds_existing:
            print(f"[map-cache]     no write needed: {path.name}")
            ds_existing.close()
        else:
            ds_out.attrs['cache_tag'] = cache_tag(bbox)
            ds_out.attrs['cache_bbox'] = "full" if bbox is None else str(list(bbox))
            ds_out.attrs['target_dates_signature'] = "all"
            print(f"[map-cache]     write: {path.name}")
            _write_atomic(ds_out, path, ds_existing)
        datasets.append(ds_out)
    return _merge(datasets)


# --- internals ------------------------------------------------------------------------------

def _is_ugrid(ds):
    return hasattr(ds, 'obj') and hasattr(ds, 'grids')


def _merge(parts):
    """Merge datasets, keeping the UGRID topology."""
    if len(parts) == 1:
        return parts[0]
    ugrid_ref = next((p for p in parts if _is_ugrid(p)), None)
    merged = xr.merge([p.obj if _is_ugrid(p) else p for p in parts], compat='no_conflicts', join='outer')
    return xu.UgridDataset(obj=merged, grids=ugrid_ref.grids) if ugrid_ref is not None else merged


def _select_with_topology(ds, var_names):
    """Subset of ds with var_names, time and the mesh topology variables."""
    keep = set(var_names) | {'time'}
    for name, var in ds.variables.items():
        attrs = getattr(var, 'attrs', {})
        if attrs.get('cf_role') == 'mesh_topology':
            keep.add(name)
            for attr_name in MESH_REFERENCE_ATTRS:
                if isinstance(attrs.get(attr_name), str):
                    keep.update(attrs[attr_name].split())
        if 'domain' in name.lower():
            keep.add(name)
    return ds[[v for v in keep if v in ds.variables]]


def _map_files(run_path):
    pattern = str(run_path) if str(run_path).endswith('.nc') else str(Path(run_path) / 'output' / '*_map.nc')
    return [Path(p) for p in glob.glob(pattern) if Path(p).is_file()]


def _cache_is_fresh(paths, run_paths):
    """All cache files exist and none is older than the newest map file (a cache without
    source files, e.g. when only the caches were copied, counts as fresh)."""
    if not all(p.exists() for p in paths):
        return False
    sources = [f for run_path in run_paths for f in _map_files(run_path)]
    if not sources:
        return True
    return min(p.stat().st_mtime_ns for p in paths) >= max(f.stat().st_mtime_ns for f in sources)


def _read_map_parts(run_paths, var_names, bbox):
    """Concatenate the partitioned map output of all run parts along time, clipped to bbox."""
    print(f"[map-cache] Loading map parts: {len(run_paths)}")
    datasets = []
    for run_path in run_paths:
        pattern = str(Path(run_path) / 'output' / '*_map.nc')
        print(f"[map-cache]   open: {pattern}")
        datasets.append(dfmt.open_partitioned_dataset(
            pattern, chunks={'time': 100}, preprocess=lambda ds: _select_with_topology(ds, var_names)))
    if not datasets:
        return None
    print("[map-cache]   concatenate parts")
    ds = xu.concat(datasets, dim="time")
    if bbox is not None:
        print(f"[map-cache]   apply bbox: {list(bbox)}")
        ds = ds.ugrid.sel(x=slice(bbox[0], bbox[2]), y=slice(bbox[1], bbox[3]))
    return ds


def _extend_cache(ds_existing, ds_new):
    """Existing cache plus the variables and time steps of ds_new that it lacks
    (ds_existing itself when there is nothing new)."""
    if ds_existing is None:
        return ds_new
    shared = [v for v in ds_new.data_vars if v in ds_existing.data_vars]
    new_vars = [v for v in ds_new.data_vars if v not in ds_existing.data_vars]
    existing_only = [v for v in ds_existing.data_vars if v not in ds_new.data_vars]

    new_times = None
    if 'time' in ds_new.dims and 'time' in ds_existing.dims:
        keep = ~np.isin(ds_new['time'].values, ds_existing['time'].values)
        new_times = ds_new.isel(time=keep) if keep.any() else None
    else:
        new_times = ds_new
    if new_times is None and not new_vars:
        return ds_existing

    parts = []
    if existing_only:
        parts.append(ds_existing[existing_only])
    if shared:
        parts.append(xu.concat([ds_existing[shared], new_times[shared]], dim='time')
                     if new_times is not None else ds_existing[shared])
    if new_vars:
        parts.append(ds_new[new_vars])
    return _merge(parts) if parts else ds_existing


def _write_atomic(ds, path, ds_existing=None):
    """Write to a temporary file, then replace the cache (avoids Windows file locks on the
    cache that ds_existing still has open)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{uuid4().hex}.tmp{path.suffix}")
    encoding = {v: dict(zlib=True, complevel=4) for v in ds.data_vars}
    try:
        try:
            ds.ugrid.to_netcdf(tmp, encoding=encoding) if hasattr(ds, 'ugrid') else ds.to_netcdf(tmp, encoding=encoding)
        except RuntimeError as exc:
            if 'invalid argument' not in str(exc).lower():
                raise
            print(f"[map-cache]     retry after in-memory load ({path.name})")
            if _is_ugrid(ds):
                xu.UgridDataset(obj=ds.obj.load(), grids=ds.grids).ugrid.to_netcdf(tmp, encoding=encoding)
            else:
                ds.load().to_netcdf(tmp, encoding=encoding)
        if ds_existing is not None:
            ds_existing.close()
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
