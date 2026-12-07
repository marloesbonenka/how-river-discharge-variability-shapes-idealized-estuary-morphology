"""Derived quantities on the map output: detrending reference and net sediment transport."""
import numpy as np


def centerline_reference(ds, var_name, reference_time_idx, xmin, xmax, centerline_y):
    """Per-face detrending reference: the bed level at `reference_time_idx` along the channel
    centre line (per x-column the face closest to `centerline_y`), interpolated to the x of
    every face. NaN outside [xmin, xmax], so the sea basin is left unplotted.

    Only the reference geometry is sampled here; the caller masks land at the time step it
    detrends, so faces that eroded from land into the estuary are included.
    """
    face_x = np.asarray(ds['mesh2d_face_x'].values)
    face_y = np.asarray(ds['mesh2d_face_y'].values)
    reference_bed = np.asarray(ds[var_name].isel(time=reference_time_idx).values)

    in_range = (face_x >= xmin) & (face_x <= xmax)
    if not np.any(in_range):
        raise ValueError(f"No faces with x in [{xmin}, {xmax}]")
    x_in, y_in, bed_in = face_x[in_range], face_y[in_range], reference_bed[in_range]

    # sort by x, then by distance to the centre line: the first face per x is the centre-line face
    order = np.lexsort((np.abs(y_in - centerline_y), x_in))
    unique_x, first_idx = np.unique(x_in[order], return_index=True)
    centerline_bed = bed_in[order][first_idx]

    reference = np.full(face_x.shape, np.nan)
    reference[in_range] = np.interp(x_in, unique_x, centerline_bed)
    return reference


def net_along_flow_transport(ds, window_hours, min_velocity):
    """Time-averaged, flood/ebb-signed sediment transport along the flow over the last
    `window_hours` of ds [m2/s]. Returns (DataArray per face, actual window length [h]).

    Per face and time step: the transport magnitude along the local flow direction,
    (sx ucx + sy ucy) / |u| clipped to >= 0, signed by the flow direction sign(ucx)
    (+ landward / flood, - seaward / ebb). Zero where |u| <= min_velocity.
    """
    times = np.asarray(ds.time.values).astype('datetime64[ns]')
    print(f"  Total timesteps: {len(times)}  ({times[0]} → {times[-1]})")
    window = times >= times[-1] - np.timedelta64(int(window_hours * 3600), 's')
    if window.sum() < 2:
        raise ValueError(f"Not enough timesteps in last {window_hours}h window (found {int(window.sum())}).")
    print(f"  Using last {window_hours}h: {int(window.sum())} timesteps "
          f"({times[window][0]} → {times[window][-1]})")
    actual_hours = (times[window][-1] - times[window][0]) / np.timedelta64(1, 'h')
    if actual_hours < 11.0:   # less than ~1 M2 cycle
        print(f"  [WARNING] window is only {actual_hours:.1f}h, shorter than one tidal cycle")

    ds_window = ds.isel(time=np.where(window)[0])
    sx = ds_window['mesh2d_sxtot'].sum(dim='nSedTot').values   # (time, faces), summed over fractions
    sy = ds_window['mesh2d_sytot'].sum(dim='nSedTot').values
    ucx = ds_window['mesh2d_ucx'].values
    ucy = ds_window['mesh2d_ucy'].values

    u_mag = np.sqrt(ucx ** 2 + ucy ** 2)
    with np.errstate(invalid='ignore', divide='ignore'):
        along_flow = np.where(u_mag > min_velocity, (sx * ucx + sy * ucy) / np.where(u_mag > 0, u_mag, 1), 0.0)
    signed = np.clip(along_flow, 0.0, None) * np.sign(ucx)

    t_seconds = ((ds_window['time'].values - ds_window['time'].values[0]) / np.timedelta64(1, 's')).astype(float)
    mean_flux = np.trapezoid(signed, x=t_seconds, axis=0) / (t_seconds[-1] - t_seconds[0])
    return ds_window['mesh2d_sxtot'].isel(time=0, nSedTot=0).copy(data=mean_flux), actual_hours
