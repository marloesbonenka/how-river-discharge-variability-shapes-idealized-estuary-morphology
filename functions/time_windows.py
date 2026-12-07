"""Selecting time steps from datetime64 arrays."""
import numpy as np


def nearest_time_index(times, target):
    """Index of the time step in `times` closest to `target`."""
    times_ns = np.asarray(times, dtype='datetime64[ns]').astype('int64')
    return int(np.argmin(np.abs(times_ns - np.datetime64(target, 'ns').astype('int64'))))


def last_hours_mask(times, n_hours):
    """Boolean mask of the time steps in the last n_hours of `times`."""
    return times >= times[-1] - np.timedelta64(int(n_hours * 3600), 's')


def last_days_window(times, n_days):
    """(t_start, t_end) of the last n_days of `times`."""
    t_end = times[-1]
    return t_end - np.timedelta64(int(n_days * 24 * 3600), 's'), t_end
