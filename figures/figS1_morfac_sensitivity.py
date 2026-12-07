"""MORFAC sensitivity: bed-level p95 / mean / p5 along the estuary at equal morphological time.

Two subsets of the Q500 pm5_n4 run, each compared at one morphological time T_mor:
  - T_mor =  50 yr: MORFAC 5, 10, 50     (hydrodynamic time 10, 5, 1 yr)
  - T_mor = 400 yr: MORFAC 100, 200, 400 (hydrodynamic time 4, 2, 1 yr)

Map output time is hydrodynamic time, so each run is sampled at the snapshot nearest to
t0 + T_mor / MORFAC. Runs that continued past that time are cut there (later timesteps
are ignored). The effective morphological time of the matched snapshot,
(t - t0 - MorStt) * MORFAC, is printed per run.

Layout (AGU style, Calibri 8 pt, 170 mm wide):
  - Rows    (top -> bottom): p95, mean, p5 bed level per 1 km x-bin.
  - Columns (left -> right): one per subset (T_mor).
  - Colours: one hue family per subset, dark (lowest MORFAC = reference) -> light (highest MORFAC);
    each line is labelled once, at its right end in the top row (MF = MORFAC); no legend.

Bed-level population per x-bin: same as fig05_bedlevel_percentiles_pm_n.py
(MASK_MODE 'union', channel = bed below CHANNEL_INIT_THRESHOLD at t=0 or at the snapshot).
"""
#%% --- Imports ---
from pathlib import Path
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, one level up from figures/

from functions.F_general import (
    add_direct_labels,
    apply_plot_style,
    save_agu_figure,
    setup_variability_run_context,
    parse_restart_folder_label,
    get_snapshot_matches_by_target_dates,
)
from functions.F_map_cache import cache_tag_from_bbox, load_or_update_map_cache_multi, _get_face_coords
from functions.F_loaddata import get_stitched_map_run_paths
from functions.F_bedlevel_percentiles import bedlevel_profiles

#%%
# =============================================================================
# 0. CONFIGURATION
# =============================================================================
DISCHARGE = 500
BASE_DIR = Path(r"U:\PhDNaturalRhythmEstuaries\Models\2_RiverDischargeVariability_domain45x15_Gaussian")

# Subsets: (morphological time [yr], MORFAC values compared at that time)
SUBSETS = [
    (50,  [5, 10, 50]),
    (400, [100, 200, 400]),
]
# Line colours per subset, in ascending-MORFAC order: dark (reference) -> light, with hue steps too,
# so all pairs within a subset stay separable (OKLab dE >= 17, also under protan/deutan simulation).
SUBSET_COLORS = [
    ['#7f2704', '#d94801', '#f2a600'],   # brown, orange, amber
    ['#3f007d', '#2171b5', '#2f9a50'],   # purple, blue, green
]

T0 = np.datetime64('2025-01-01')   # start of the map time axis (hydrodynamic time)
DAYS_PER_YEAR = 365.25             # for converting elapsed days to (fractional) years

# Bed-level population / binning: identical to fig05_bedlevel_percentiles_pm_n.py
MASK_MODE = 'union'
CHANNEL_INIT_THRESHOLD = 2.2       # channel = bed below this [m]
X_BINS = np.arange(20000, 45000, 1000)   # 1 km bins, 20-44 km
X_KM = 0.5 * (X_BINS[:-1] + X_BINS[1:]) / 1000
Y_RANGE = (5000, 10000)

ROW_SPECS = [
    ('p95',  'p95 bed level [m]'),
    ('mean', 'mean bed level [m]'),
    ('p5',   'p5 bed level [m]'),
]
METRICS = [metric for metric, _ in ROW_SPECS]

LABEL_ROW = 0   # row (index into ROW_SPECS) whose panels carry the direct MF labels

XTICK_STEP_KM = 5
YTICK_STEP_M = 2

# Cache settings
CACHE_BBOX = [1, 1, 45000, 15000]  # xmin, ymin, xmax, ymax
CACHE_TAG = None
APPEND_TIMESTEPS = True
APPEND_VARIABLES = True

# --- AGU figure sizing ---
MM_TO_IN = 1 / 25.4
FIGURE_WIDTH_MM = 170
FIGURE_HEIGHT_MM = 138
FONT_SIZE = 8
LINE_WIDTH = 1.0

apply_plot_style('AGU', font_size=FONT_SIZE, title_delta=0)

TMOR = r'$T_{\mathrm{mor}}$'

#%%
# =============================================================================
# 1. RUN CONTEXT
# =============================================================================
run_context = setup_variability_run_context(BASE_DIR, discharge=DISCHARGE, MORFAC=True)

base_path = run_context['base_path']
assessment_dir = run_context['cache_dir']
timed_out_dir = run_context['timed_out_dir']
model_folders = run_context['model_folders']

OUTPUT_DIR = base_path / 'output_plots' / 'bedlevel_percentiles_morfac'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _morfac_from_folder(folder_name):
    """MORFAC = leading number of the run folder name, e.g. '100_MF_Qr500_pm5_n4' -> 100."""
    return int(parse_restart_folder_label(folder_name)[1].split('_')[0])


def _morstt_days(run_folder):
    """MorStt (spin-up before morphological change) from FlowFM.mor, in days (0 if absent)."""
    mor_file = run_folder / 'FlowFM.mor'
    if mor_file.exists():
        m = re.search(r'^\s*MorStt\s*=\s*([\d.eE+-]+)', mor_file.read_text(errors='ignore'), re.MULTILINE)
        if m:
            return float(m.group(1)) / (60 * 24)   # MorStt is in minutes
    return 0.0


# MORFAC -> (run folder, T_mor of its subset)
mf_wanted = {mf: t_mor for t_mor, mfs in SUBSETS for mf in mfs}
folder_by_mf = {}
for folder in model_folders:
    mf = _morfac_from_folder(folder.name)
    if mf in mf_wanted:
        folder_by_mf[mf] = folder
missing = sorted(set(mf_wanted) - set(folder_by_mf))
if missing:
    print(f"[WARNING] No run folder found for MORFAC {missing}")

#%%
# =============================================================================
# 2. LOAD DATA + PROFILES AT T_mor
# =============================================================================
results = {}   # {mf: {'profs': {metric: array}, 'date': datetime64, 't_hyd': yr, 't_mor_eff': yr}}

for mf, folder in sorted(folder_by_mf.items()):
    t_mor = mf_wanted[mf]
    t_hyd_target = t_mor / mf
    if float(t_hyd_target).is_integer():   # whole years: 1 Jan, same hydrograph phase as t0
        target_date = np.datetime64(f"{T0.astype(object).year + int(t_hyd_target)}-01-01", 'h')
    else:
        target_date = T0 + np.timedelta64(int(round(t_hyd_target * DAYS_PER_YEAR * 24)), 'h')
    print(f"\nProcessing: {folder.name}  (MORFAC {mf}, T_mor {t_mor} yr -> T_hyd {t_hyd_target:g} yr = {target_date})")

    run_paths = get_stitched_map_run_paths(
        base_path=base_path,
        folder_name=folder.name,
        timed_out_dir=timed_out_dir,
        analyze_noisy=False,
    )
    if not run_paths:
        run_paths = [base_path / folder.name]

    ds = load_or_update_map_cache_multi(
        cache_dir=assessment_dir,
        folder_name=folder.name,
        run_paths=run_paths,
        var_names=['mesh2d_mor_bl'],
        bbox=CACHE_BBOX,
        append_time=APPEND_TIMESTEPS,
        append_vars=APPEND_VARIABLES,
        cache_tag=cache_tag_from_bbox(CACHE_BBOX, CACHE_TAG),
    )
    if ds is None:
        print(f"  Skipping {folder.name}: no data cached.")
        continue

    try:
        times = ds.time.values
        if np.datetime64(times[-1], 'h') < target_date - np.timedelta64(9 * 24, 'h'):
            print(f"  [WARNING] Run ends at {times[-1]}, before target {target_date}; "
                  f"using its last timestep.")
        _, ts_idx, actual_dt = get_snapshot_matches_by_target_dates(times, [target_date])[0]

        face_x, face_y = _get_face_coords(ds)
        width_mask = (face_y >= Y_RANGE[0]) & (face_y <= Y_RANGE[1])
        init_bl = ds['mesh2d_mor_bl'].isel(time=0).values.copy()
        bed_now = ds['mesh2d_mor_bl'].isel(time=ts_idx).values.copy()
        profs, _ = bedlevel_profiles(bed_now, init_bl, face_x, face_y, width_mask, X_BINS, METRICS,
                                     MASK_MODE, threshold=CHANNEL_INIT_THRESHOLD)
    finally:
        ds.close()

    t_hyd_days = (np.datetime64(actual_dt, 's') - np.datetime64(T0, 's')) / np.timedelta64(1, 'D')
    t_mor_eff = max(t_hyd_days - _morstt_days(base_path / folder.name), 0.0) * mf / DAYS_PER_YEAR
    results[mf] = {'profs': profs, 'date': actual_dt,
                   't_hyd': t_hyd_days / DAYS_PER_YEAR, 't_mor_eff': t_mor_eff}
    print(f"  Snapshot {np.datetime_as_string(actual_dt, unit='D')} (index {ts_idx} of {len(times)}): "
          f"T_hyd = {t_hyd_days / DAYS_PER_YEAR:.3f} yr, effective T_mor = {t_mor_eff:.1f} yr")

print("\nSummary (MORFAC | target T_mor | snapshot | T_hyd [yr] | effective T_mor [yr]):")
for mf, r in sorted(results.items()):
    print(f"  {mf:>4} | {mf_wanted[mf]:>4} | {np.datetime_as_string(r['date'], unit='D')} | "
          f"{r['t_hyd']:6.3f} | {r['t_mor_eff']:6.1f}")

print("\nDifference vs. the lowest MORFAC of each subset, over all x-bins "
      "(mean |dz| / max |dz| [m]; mean signed dz [m]):")
for t_mor, mfs in SUBSETS:
    ref = min(mfs)
    if ref not in results:
        continue
    for mf in sorted(mfs)[1:]:
        if mf not in results:
            continue
        parts = []
        for metric in METRICS:
            dz = results[mf]['profs'][metric] - results[ref]['profs'][metric]
            parts.append(f"{metric}: {np.nanmean(np.abs(dz)):.2f} / {np.nanmax(np.abs(dz)):.2f}; "
                         f"{np.nanmean(dz):+.2f}")
        print(f"  T_mor {t_mor:>3} yr, MF {mf:>3} vs MF {ref:>3} | " + " | ".join(parts))

#%%
# =============================================================================
# 3. FIGURE
# =============================================================================
MF_COLOR = {}
for (_, mfs), colors in zip(SUBSETS, SUBSET_COLORS):
    MF_COLOR.update(dict(zip(sorted(mfs), colors)))


def _label_color(color, min_contrast=3.0):
    """Line colour for the direct label, darkened until it reaches min_contrast (WCAG) on white."""
    rgb = np.array(mcolors.to_rgb(color))
    for _ in range(20):
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        if 1.05 / (lin @ [0.2126, 0.7152, 0.0722] + 0.05) >= min_contrast:
            break
        rgb = rgb * 0.92
    return tuple(rgb)


def _mf_label(mf):
    return f'MF {mf}'

n_rows, n_cols = len(ROW_SPECS), len(SUBSETS)
fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(FIGURE_WIDTH_MM * MM_TO_IN, FIGURE_HEIGHT_MM * MM_TO_IN),
    sharex=True, sharey='row', squeeze=False, constrained_layout=True,
)

for r, (metric, row_label) in enumerate(ROW_SPECS):
    for c, (t_mor, mfs) in enumerate(SUBSETS):
        ax = axes[r, c]
        for mf in mfs:
            if mf in results:
                ax.plot(X_KM, results[mf]['profs'][metric], color=MF_COLOR[mf], linewidth=LINE_WIDTH)

        ax.set_xlim(X_BINS[0] / 1000, X_BINS[-1] / 1000)
        ax.xaxis.set_major_locator(MultipleLocator(XTICK_STEP_KM))
        ax.yaxis.set_major_locator(MultipleLocator(YTICK_STEP_M))
        ax.grid(True, color='0.9', linewidth=0.5)
        # panel letters run down each column: (a)-(c) left, (d)-(f) right
        ax.text(0.03, 0.95, f"({chr(ord('a') + c * n_rows + r)})", transform=ax.transAxes,
                ha='left', va='top')

        if r == 0:
            ax.set_title(f'{TMOR} = {t_mor} yr')
        if r == n_rows - 1:
            ax.set_xlabel('x [km]')
        if c == 0:
            ax.set_ylabel(row_label)

# Direct labels at the line ends, once per line (top row only; colours are the same in every row).
# Drawn after all panels, so the shared y-limits are final. No legend.
for c, (_, mfs) in enumerate(SUBSETS):
    metric = ROW_SPECS[LABEL_ROW][0]
    curves = [(X_KM, results[mf]['profs'][metric], _mf_label(mf), _label_color(MF_COLOR[mf]))
              for mf in mfs if mf in results]
    add_direct_labels(axes[LABEL_ROW, c], curves, min_sep_frac=0.11, x_offset=8, boxed=False)

fig.align_ylabels(axes[:, 0])

save_name = f"AGU_bedlevel_percentiles_morfac_Q{DISCHARGE}_pm5_n4_{MASK_MODE}"
save_agu_figure(fig, OUTPUT_DIR / save_name)
plt.show()

# %%
