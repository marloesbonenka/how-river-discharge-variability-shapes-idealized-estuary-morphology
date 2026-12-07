"""Reach with raised bars: where the p95 bed level of a variable-discharge run lies above that of
the constant run by more than the constant run's own (autogenic) variability in time.
"""
import numpy as np

from functions.bed_level_profiles import BED_VAR, profiles_at_index
from functions.map_output import load_map_output
from functions.time_windows import nearest_time_index


def p95_now_and_window(run_dir, target_date, eval_years, x_bins, y_range, threshold, cache_dir):
    """p95 bed level per x-bin at the map time nearest to target_date, and the p95 profiles of
    every map output in the last eval_years (shape (n_times, n_bins)). Cached in cache_dir."""
    cache_file = cache_dir / f"p95_profiles_{run_dir.name}_{str(target_date)[:10]}_eval{eval_years}y.npz"
    if cache_file.exists():
        cached = np.load(cache_file)
        return cached['now'], cached['window']
    ds = load_map_output(run_dir, [BED_VAR])
    times = np.asarray(ds.time.values).astype('datetime64[ns]')
    init_index = int(np.argmin(times))

    def p95_at(i):
        return profiles_at_index(ds, i, ['p95'], x_bins, y_range, threshold, init_index)['p95']

    now = p95_at(nearest_time_index(times, target_date))
    t_start = times.max() - np.timedelta64(int(eval_years * 365.25 * 86400), 's')
    window = np.array([p95_at(i) for i in np.flatnonzero(times >= t_start)])
    ds.close()
    np.savez(cache_file, now=now, window=window)
    return now, window


def raised_reach_end(raised, x_bins, max_gap_bins):
    """Seaward end [km] of the raised reach, walking from the river (last bin) towards the sea;
    the reach ends where more than max_gap_bins consecutive bins are not raised. NaN if no bin
    is raised."""
    last, gap = None, 0
    for i in range(raised.size - 1, -1, -1):
        if raised[i]:
            last, gap = i, 0
        elif last is not None:
            gap += 1
            if gap > max_gap_bins:
                break
    return np.nan if last is None else x_bins[last] / 1000
