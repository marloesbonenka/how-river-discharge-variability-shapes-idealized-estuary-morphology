"""Equal sediment supply, different bars and accommodation space: a few high peaks build higher
bars than many lower peaks, while the channels stay at the same level.

Layout (AGU style, Calibri 8 pt for all text, 170 mm wide), two rows:
  (a) change in river sediment supply relative to the constant run [%] (cumulative bedload
      through km 45 over the whole run), R_peak x n_peaks, Q = 500 m3/s. The two runs of
      EQUAL_SUPPLY_RUNS (same supply) are outlined in their line colour, the constant run
      with a grey dashed outline.
  (b) bars: p95 bed level along the estuary for those two runs and the constant run.
  (c) channels: p5 bed level along the estuary, same runs.
  Grey band in (b, c): autogenic variability (+/-2 sigma of the noisy repeats of the constant
  run plus the constant run itself), as in fig05_bar_channel_elevation.py.
  (d-f) accommodation space: p95 water level and
      p95 bed level (bar top) along the estuary from the detailed hydro runs, for the constant
      run (d) and the runs of ACCOM_PANELS (e, f) at mean and peak flow. The shaded region is
      the gap between the bar top and the peak-flow high water.
  Colours: R_peak, Blues palette (light -> dark), as in the other figures.

Data: supply from endvalues_km45_bedload_Q500.csv of postprocessing/compute_sediment_supply.py
(run that first); bed levels from the map output (single snapshot at TARGET_DATE, population of
functions/bed_level_profiles.py); water levels from the map output of the detailed hydro runs
(all timesteps).
"""
#%% --- Imports ---
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import ScaledTranslation
import cmocean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.accommodation_space import accommodation_profiles
from functions.bed_level_profiles import autogenic_envelope, profiles_at_date
from functions.plotting import (MM_TO_IN, apply_agu_style, colorbar_extend, label_line, rpeak_colors,
                                save_agu_figure, value_at)
from functions.run_folders import parse_pm_n, scenario_runs

#%% --- 1. SETTINGS ---
DISCHARGE = 500
RUN_DIR = config.MODEL_OUTPUT_DIR / f"Q{DISCHARGE}"
SUPPLY_CSV = config.TABLES_DIR / f'endvalues_km45_bedload_Q{DISCHARGE}.csv'

EQUAL_SUPPLY_RUNS = [(5, 1), (3, 5)]   # (R_peak, n_peaks) with the same supply (+23 %)
TARGET_DATE = np.datetime64('2031-01-01')

CHANNEL_INIT_THRESHOLD = 2.2   # channel = bed below this [m]
X_BINS = np.arange(20000, 45000, 1000)   # 1 km bins, 20-44 km
X_KM = 0.5 * (X_BINS[:-1] + X_BINS[1:]) / 1000
y_range = (5000, 10000)
METRICS = ['p95', 'p5']
XTICK_STEP_KM = 5

# Autogenic variability: noisy repeats of the constant scenario
AUTOGENIC_RUNS = ['1_Q500_noisy0.9095347', '1_Q500_noisy1_rst.9160657', '1_Q500_noisy2_rst.9160663']

# Accommodation space (d-f): detailed hydro runs, keyed by (R_peak, n_peaks); the constant run
# has one hydro run, the variable runs one at mean and one at peak flow.
DHR_DIR = RUN_DIR / 'detailed-hydro-run'
ACCOM_PANELS = [(1, 0), (3, 5), (5, 1)]
ACCOM_RUNS = {
    (1, 0): {'constant': DHR_DIR / 'dhr_01_Qr500_pm1_n0.9724783'},
    (3, 5): {'mean': DHR_DIR / 'dhr_03_Qr500_pm3_n5_mean.964903',
             'peak': DHR_DIR / 'dhr_03_Qr500_pm3_n5_peak'},
    (5, 1): {'mean': DHR_DIR / 'dhr_05_Qr500_pm5_n1_mean.964908',
             'peak': DHR_DIR / 'dhr_05_Qr500_pm5_n1_peak.965221'},
}
ACCOM_X_EDGES = np.arange(19000, 45000 + 500, 500)    # 500 m bins, 19-45 km
ACCOM_X_KM = 0.5 * (ACCOM_X_EDGES[:-1] + ACCOM_X_EDGES[1:]) / 1000
WET_FRACTION_THRESHOLD = 0.1   # cell must be wet in >= 10 % of the timesteps
MEAN_FLOW_COLOR = '#e08214'
BED_COLOR = 'saddlebrown'
FILL_ALPHA = 0.15
# Direct labels in the bottom row: line labels in panel (e) as (x [km], text offset [pt], ha),
# accommodation-space label in panel (d) at x [km], halfway between bar top and high water
LABEL_POS = {'peak': (38.5, (0, 4), 'right'),
             'mean': (43.0, (-6, -22), 'center'),
             'bar': (24.8, (0, -5), 'center')}
ACCOM_LABEL_X_KM = 26.0       # two-line label, between bar top and high water ...
ACCOM_LABEL_FRAC = 0.55       # ... at this fraction of the gap above the bar top (0.5 = centred)
CBAR_A_OFFSET_PT = 20          # (a): colorbar bottom above the axes top [pt], clear of the panel title

RPEAK = r'$R_{\mathrm{peak}}$'
NPEAKS = r'$n_{\mathrm{peaks}}$'
GREY_CONST = "#7f7f7f"
ENV_COLOR, ENV_ALPHA = '0.55', 0.25
LINE_WIDTH = 1.4
LINE_WIDTH_CONST = 0.9
ALL_PM = [2, 3, 4, 5]          # colour scale as in the other figures
PM_COLOR = rpeak_colors(ALL_PM)

# --- AGU figure sizing ---
FIGURE_WIDTH_MM = 170
FIGURE_HEIGHT_MM = 130
FONT_SIZE = 8

apply_agu_style(font_size=FONT_SIZE, title_delta=0)


#%% --- 3. LOAD ---
# Sediment supply, % change relative to the constant run
supply = pd.read_csv(SUPPLY_CSV)
v_const = supply.loc[(supply.peak_ratio == 1) & (supply.n_peaks == 0), 'final_value_kg'].iloc[0]
supply['change_pct'] = (supply.final_value_kg - v_const) / abs(v_const) * 100
rows_pm = sorted(supply.peak_ratio.astype(int).unique(), reverse=True)
cols_n = sorted(supply.n_peaks.astype(int).unique())
grid = np.full((len(rows_pm), len(cols_n)), np.nan)
for _, r in supply.iterrows():
    grid[rows_pm.index(int(r.peak_ratio)), cols_n.index(int(r.n_peaks))] = r.change_pct

# Bed-level profiles: the constant run and the equal-supply runs
wanted = {(1, 0)} | set(EQUAL_SUPPLY_RUNS)
profiles = {}
for folder in scenario_runs(RUN_DIR):
    if parse_pm_n(folder.name) in wanted:
        profiles[parse_pm_n(folder.name)], snapshot_time = profiles_at_date(
            folder, TARGET_DATE, METRICS, X_BINS, y_range, CHANNEL_INIT_THRESHOLD)
        print(f"  {folder.name}: snapshot {snapshot_time}")

# Autogenic variability band: the constant run and its noisy repeats
refs = [profiles[(1, 0)]]
for name in AUTOGENIC_RUNS:
    refs.append(profiles_at_date(config.AUTOGENIC_OUTPUT_DIR / name, TARGET_DATE, METRICS,
                                 X_BINS, y_range, CHANNEL_INIT_THRESHOLD)[0])
band = {metric: autogenic_envelope([p[metric] for p in refs]) for metric in METRICS} if len(refs) >= 3 else {}

# Accommodation space: water and bed level of the detailed hydro runs
accom = {key: {flow: accommodation_profiles(folder, ACCOM_X_EDGES, WET_FRACTION_THRESHOLD)
               for flow, folder in runs.items()}
         for key, runs in ACCOM_RUNS.items()}

print("\nSupply change [%]:")
for pm, n in EQUAL_SUPPLY_RUNS:
    print(f"  R_peak {pm}, n_peaks {n}: {grid[rows_pm.index(pm), cols_n.index(n)]:+.1f}")


#%% --- 4. FIGURE ---
fig = plt.figure(figsize=(FIGURE_WIDTH_MM * MM_TO_IN, FIGURE_HEIGHT_MM * MM_TO_IN),
                 layout='constrained')
# one 2 x 3 grid, so that the columns of both rows line up: (b, c) carry their y-label in the
# title above the panel and the colorbar of (a) sits above it, so no extra decorations at the side
(ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = fig.subplots(2, 3)
for ax in (ax_e, ax_f):
    ax.sharey(ax_d)
    ax.tick_params(labelleft=False)

# (a) supply heatmap
vmax = np.nanmax(grid)
im = ax_a.imshow(grid, aspect='auto', cmap=cmocean.cm.turbid, vmin=0, vmax=vmax)
for ri in range(len(rows_pm)):
    for ci in range(len(cols_n)):
        val = grid[ri, ci]
        if np.isfinite(val):
            ax_a.text(ci, ri, f"{val:+.0f}%", ha='center', va='center', fontsize=FONT_SIZE - 1.5,
                      color='black' if val < 0.6 * vmax else 'white')
for pm, n in EQUAL_SUPPLY_RUNS:
    ax_a.add_patch(mpatches.Rectangle((cols_n.index(n) - 0.5, rows_pm.index(pm) - 0.5), 1, 1,
                                      fill=False, edgecolor=PM_COLOR[pm], linewidth=2.0, zorder=5))
if 1 in rows_pm and 0 in cols_n:
    ax_a.add_patch(mpatches.Rectangle((cols_n.index(0) - 0.5, rows_pm.index(1) - 0.5), 1, 1,
                                      fill=False, edgecolor=GREY_CONST, linewidth=2.0,
                                      linestyle='--', zorder=5))
ax_a.set_xticks(range(len(cols_n)), [str(n) for n in cols_n])
ax_a.set_yticks(range(len(rows_pm)), [str(pm) for pm in rows_pm])
ax_a.set_xlabel(f'Peaks per year {NPEAKS}')
ax_a.set_ylabel(f'Peak ratio {RPEAK}')
ax_a.grid(False)
# in line with the titles of (b, c); fixed y = 1, otherwise matplotlib lifts it above the colorbar
ax_a.set_title('River sediment supply', loc='left', y=1.0)
# colorbar above the title: an inset of (a) shifted CBAR_A_OFFSET_PT above the axes top, so that
# constrained layout keeps room for it (inset axes count in the panel's extent)
cax = ax_a.inset_axes([0, 1, 1, 0.045], transform=ax_a.transAxes + ScaledTranslation(
    0, CBAR_A_OFFSET_PT / 72, fig.dpi_scale_trans))
cbar = fig.colorbar(im, cax=cax, orientation='horizontal', extend=colorbar_extend(im))
cax.xaxis.set_ticks_position('top')
cax.xaxis.set_label_position('top')
cbar.set_label('Change relative to constant [%]')

# (b) bars and (c) channels along the estuary; the y-label is in the title above the panel
for ax, metric, title in ((ax_b, 'p95', 'Bars (p95 bed level) [m]'),
                          (ax_c, 'p5', 'Channels (p5 bed level) [m]')):
    if metric in band:
        ax.fill_between(X_KM, *band[metric], color=ENV_COLOR, alpha=ENV_ALPHA, linewidth=0, zorder=1)
    if (1, 0) in profiles:
        ax.plot(X_KM, profiles[(1, 0)][metric], color=GREY_CONST, linewidth=LINE_WIDTH_CONST,
                linestyle='--', zorder=2)
    for pm, n in EQUAL_SUPPLY_RUNS:
        if (pm, n) in profiles:
            ax.plot(X_KM, profiles[(pm, n)][metric], color=PM_COLOR[pm], linewidth=LINE_WIDTH, zorder=3)
    ax.set_xlim(X_KM[0] - 0.5, X_KM[-1] + 0.5)
    ax.xaxis.set_major_locator(MultipleLocator(XTICK_STEP_KM))
    ax.set_xlabel('Along-estuary distance [km]')
    ax.set_title(title, loc='left')
    ax.grid(True, color='0.9', linewidth=0.5)

# (d-f) accommodation space: p95 water level above the p95 bed level (bar top)
for ax, key in zip((ax_d, ax_e, ax_f), ACCOM_PANELS):
    runs = accom.get(key, {})
    pm, n = key
    if key == (1, 0):
        title, wl_run, wl_color, wl_style = 'Constant', runs.get('constant'), GREY_CONST, '--'
    else:
        title, wl_run, wl_color, wl_style = (f'{RPEAK} = {pm}, {NPEAKS} = {n}', runs.get('peak'),
                                             PM_COLOR[pm], '-')
    if wl_run is not None:
        ax.fill_between(ACCOM_X_KM, wl_run['p95_bl'], wl_run['p95_wl'], color=wl_color,
                        alpha=FILL_ALPHA, linewidth=0, zorder=1)
        ax.plot(ACCOM_X_KM, wl_run['p95_bl'], color=BED_COLOR, linewidth=LINE_WIDTH, zorder=3)
    if 'mean' in runs:
        ax.plot(ACCOM_X_KM, runs['mean']['p95_wl'], color=MEAN_FLOW_COLOR, linewidth=LINE_WIDTH, zorder=2)
    if wl_run is not None:
        ax.plot(ACCOM_X_KM, wl_run['p95_wl'], color=wl_color, linewidth=LINE_WIDTH,
                linestyle=wl_style, zorder=4)
    ax.axhline(0, color='grey', linewidth=0.7, linestyle=':', zorder=0)
    ax.set_xlim(ACCOM_X_EDGES[0] / 1000, ACCOM_X_EDGES[-1] / 1000)
    ax.xaxis.set_major_locator(MultipleLocator(XTICK_STEP_KM))
    ax.set_xlabel('Along-estuary distance [km]')
    ax.set_title(title, loc='left')
    ax.grid(True, color='0.9', linewidth=0.5)
ax_d.set_ylabel('Elevation [m]')
fig.align_ylabels([ax_a, ax_d])

for ax, letter in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f), 'abcdef'):
    ax.text(-0.02, 1.02, f'({letter})', transform=ax.transAxes, ha='right', va='bottom')

legend_handles = [mpatches.Patch(facecolor=ENV_COLOR, alpha=ENV_ALPHA, label='autogenic\nvariability'),
                  mlines.Line2D([], [], color=GREY_CONST, linewidth=LINE_WIDTH_CONST, linestyle='--',
                                label='constant')]
legend_handles += [mlines.Line2D([], [], color=PM_COLOR[pm], linewidth=LINE_WIDTH,
                                 label=f'{RPEAK} = {pm}\n{NPEAKS} = {n}') for pm, n in EQUAL_SUPPLY_RUNS]
# inside panel (b), top left
ax_b.legend(handles=legend_handles, loc='upper left', ncol=1, frameon=False,
            borderaxespad=0.3, handlelength=1.6, handletextpad=0.4, labelspacing=0.2, borderpad=0.3)

# Bottom row: direct labels instead of a legend. The lines are labelled once, in the
# LABEL_PANEL run (the other variable run follows the same colours); the accommodation space
# is labelled in the constant panel.
LABEL_PANEL = (3, 5)
runs = accom.get(LABEL_PANEL, {})
line_labels = []
if 'peak' in runs:
    line_labels += [('peak', runs['peak']['p95_wl'], 'peak-flow high water', PM_COLOR[LABEL_PANEL[0]]),
                    ('bar', runs['peak']['p95_bl'], 'bar top', BED_COLOR)]
if 'mean' in runs:
    line_labels.append(('mean', runs['mean']['p95_wl'], 'mean-flow\nhigh water', MEAN_FLOW_COLOR))
for key, y, text, color in line_labels:
    x_label, offset_pt, ha = LABEL_POS[key]
    label_line(ax_e, ACCOM_X_KM, y, text, color, x_label, offset_pt, ha, fontsize=FONT_SIZE - 1)
const_run = accom.get((1, 0), {}).get('constant')
if const_run is not None:
    xq = ACCOM_LABEL_X_KM
    y_bl, y_wl = value_at(ACCOM_X_KM, const_run['p95_bl'], xq), value_at(ACCOM_X_KM, const_run['p95_wl'], xq)
    y_mid = y_bl + ACCOM_LABEL_FRAC * (y_wl - y_bl)
    ax_d.text(xq, y_mid, 'accommodation\nspace', ha='center', va='center', color='0.3', fontsize=FONT_SIZE - 1,
              linespacing=0.9)

save_agu_figure(fig, config.FIGURES_DIR / Path(__file__).stem)
plt.show()

# %%
