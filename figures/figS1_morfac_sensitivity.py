"""MORFAC sensitivity: bed-level p95 / mean / p5 along the estuary at equal morphological time.

Two subsets of the Q500 pm5_n4 run, each compared at one morphological time T_mor:
  - T_mor =  50 yr: MORFAC 5, 10, 50, 100 (hydrodynamic time 10, 5, 1, 0.5 yr)
  - T_mor = 400 yr: MORFAC 100, 200, 400  (hydrodynamic time 4, 2, 1 yr)
MORFAC 100 is in both subsets, linking the low-MORFAC and high-MORFAC comparisons.

Map output time is hydrodynamic time, so each run is sampled at the snapshot nearest to
t0 + T_mor / MORFAC. Runs that continued past that time are cut there (later timesteps
are ignored). The effective morphological time of the matched snapshot,
(t - t0 - MorStt) * MORFAC, is printed per run. MORFAC 100 at T_mor = 50 yr: map output
is every 18 days, so the nearest snapshot is day 180 (T_mor ~ 49 yr). Like the 1 January
snapshots, it falls at base flow, about 45 days after a discharge peak (peaks at days 45,
136, 227, 318).

Layout (AGU style, Calibri 8 pt, 170 mm wide):
  - Rows    (top -> bottom): p95, mean, p5 bed level per 1 km x-bin.
  - Columns (left -> right): one per subset (T_mor).
  - Colours: one fixed colour per MORFAC (same in both columns), each line labelled once,
    at its right end in the top row (MF = MORFAC); no legend.

Bed-level population per x-bin: as in fig05_bar_channel_elevation.py (channel = bed below
CHANNEL_INIT_THRESHOLD at t = 0 or at the snapshot).
"""
#%% --- Imports ---
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.bed_level_profiles import profiles_at_index
from functions.map_output import load_map_output
from functions.plotting import (MM_TO_IN, add_direct_labels, apply_agu_style, readable_text_color,
                                save_agu_figure)
from functions.run_folders import leading_number, morstt_days, scenario_runs
from functions.time_windows import nearest_time_index

#%% --- 1. SETTINGS ---
RUN_DIR = config.MODEL_OUTPUT_DIR / 'Q500_MORFAC'   # <MorFac>_MF_Qr500_pm5_n4[.<job id>]

# Subsets: (morphological time [yr], MORFAC values compared at that time)
SUBSETS = [
    (50,  [5, 10, 50, 100]),
    (400, [100, 200, 400]),
]
# One colour per MORFAC, the same in every panel. Within each subset all pairs stay separable
# (OKLab dE >= 16.7, also under protan/deutan simulation).
MF_COLOR = {
    5:   '#7f2704',   # brown
    10:  '#d94801',   # orange
    50:  '#f2a600',   # amber
    100: '#3f007d',   # purple
    200: '#2171b5',   # blue
    400: '#2f9a50',   # green
}

T0 = np.datetime64('2025-01-01')   # start of the map time axis (hydrodynamic time)
DAYS_PER_YEAR = 365.25             # for converting elapsed days to (fractional) years

# Bed-level population / binning: identical to fig05_bar_channel_elevation.py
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

# --- AGU figure sizing ---
FIGURE_WIDTH_MM = 170
FIGURE_HEIGHT_MM = 138
FONT_SIZE = 8
LINE_WIDTH = 1.0

apply_agu_style(font_size=FONT_SIZE, title_delta=0)

TMOR = r'$T_{\mathrm{mor}}$'

#%% --- 2. RUN FOLDERS ---
# MORFAC -> run folder, and MORFAC -> T_mor values it is compared at (MORFAC 100: two)
t_mors_by_mf = {}
for t_mor, mfs in SUBSETS:
    for mf in mfs:
        t_mors_by_mf.setdefault(mf, []).append(t_mor)
folder_by_mf = {leading_number(f.name): f for f in scenario_runs(RUN_DIR) if leading_number(f.name) in t_mors_by_mf}
missing = sorted(set(t_mors_by_mf) - set(folder_by_mf))
if missing:
    print(f"[WARNING] No run folder found for MORFAC {missing}")

#%% --- 3. PROFILES AT T_mor ---
results = {}   # {(t_mor, mf): {'profs': {metric: array}, 'date': datetime64, 't_hyd': yr, 't_mor_eff': yr}}

for mf, folder in sorted(folder_by_mf.items()):
    ds = load_map_output(folder, ['mesh2d_mor_bl'])
    try:
        times = np.asarray(ds.time.values, dtype='datetime64[ns]')
        for t_mor in t_mors_by_mf[mf]:
            t_hyd_target = t_mor / mf
            if float(t_hyd_target).is_integer():   # whole years: 1 Jan, same hydrograph phase as t0
                target_date = np.datetime64(f"{T0.astype(object).year + int(t_hyd_target)}-01-01", 'h')
            else:
                target_date = T0 + np.timedelta64(int(round(t_hyd_target * DAYS_PER_YEAR * 24)), 'h')
            print(f"\nProcessing: {folder.name}  (MORFAC {mf}, T_mor {t_mor} yr -> "
                  f"T_hyd {t_hyd_target:g} yr = {target_date})")
            if np.datetime64(times[-1], 'h') < target_date - np.timedelta64(9 * 24, 'h'):
                print(f"  [WARNING] Run ends at {times[-1]}, before target {target_date}; "
                      f"using its last timestep.")
            ts_idx = nearest_time_index(times, target_date)
            actual_dt = times[ts_idx]
            profs = profiles_at_index(ds, ts_idx, METRICS, X_BINS, Y_RANGE, CHANNEL_INIT_THRESHOLD)

            t_hyd_days = (np.datetime64(actual_dt, 's') - np.datetime64(T0, 's')) / np.timedelta64(1, 'D')
            t_mor_eff = max(t_hyd_days - morstt_days(folder), 0.0) * mf / DAYS_PER_YEAR
            results[(t_mor, mf)] = {'profs': profs, 'date': actual_dt,
                                    't_hyd': t_hyd_days / DAYS_PER_YEAR, 't_mor_eff': t_mor_eff}
            print(f"  Snapshot {np.datetime_as_string(actual_dt, unit='D')} (index {ts_idx} of {len(times)}): "
                  f"T_hyd = {t_hyd_days / DAYS_PER_YEAR:.3f} yr, effective T_mor = {t_mor_eff:.1f} yr")
    finally:
        ds.close()

print("\nSummary (MORFAC | target T_mor | snapshot | T_hyd [yr] | effective T_mor [yr]):")
for (t_mor, mf), r in sorted(results.items()):
    print(f"  {mf:>4} | {t_mor:>4} | {np.datetime_as_string(r['date'], unit='D')} | "
          f"{r['t_hyd']:6.3f} | {r['t_mor_eff']:6.1f}")

print("\nDifference vs. the lowest MORFAC of each subset, over all x-bins "
      "(mean |dz| / max |dz| [m]; mean signed dz [m]):")
for t_mor, mfs in SUBSETS:
    ref = min(mfs)
    if (t_mor, ref) not in results:
        continue
    for mf in sorted(mfs)[1:]:
        if (t_mor, mf) not in results:
            continue
        parts = []
        for metric in METRICS:
            dz = results[(t_mor, mf)]['profs'][metric] - results[(t_mor, ref)]['profs'][metric]
            parts.append(f"{metric}: {np.nanmean(np.abs(dz)):.2f} / {np.nanmax(np.abs(dz)):.2f}; "
                         f"{np.nanmean(dz):+.2f}")
        print(f"  T_mor {t_mor:>3} yr, MF {mf:>3} vs MF {ref:>3} | " + " | ".join(parts))

#%% --- 4. FIGURE ---
n_rows, n_cols = len(ROW_SPECS), len(SUBSETS)
fig, axes = plt.subplots(
    n_rows, n_cols, figsize=(FIGURE_WIDTH_MM * MM_TO_IN, FIGURE_HEIGHT_MM * MM_TO_IN),
    sharex=True, sharey='row', squeeze=False, constrained_layout=True,
)

for r, (metric, row_label) in enumerate(ROW_SPECS):
    for c, (t_mor, mfs) in enumerate(SUBSETS):
        ax = axes[r, c]
        for mf in mfs:
            if (t_mor, mf) in results:
                ax.plot(X_KM, results[(t_mor, mf)]['profs'][metric], color=MF_COLOR[mf],
                        linewidth=LINE_WIDTH)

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
for c, (t_mor, mfs) in enumerate(SUBSETS):
    metric = ROW_SPECS[LABEL_ROW][0]
    curves = [(X_KM, results[(t_mor, mf)]['profs'][metric], f'MF {mf}', readable_text_color(MF_COLOR[mf]))
              for mf in mfs if (t_mor, mf) in results]
    add_direct_labels(axes[LABEL_ROW, c], curves, min_sep_frac=0.11, x_offset=8, boxed=False)

fig.align_ylabels(axes[:, 0])

save_agu_figure(fig, config.FIGURES_DIR / Path(__file__).stem)
plt.show()

# %%
