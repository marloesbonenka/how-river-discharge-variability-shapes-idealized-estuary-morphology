"""Bed level p95 / p5 along the estuary vs. R_peak, one column per n_peaks (single snapshot).

Layout (AGU style, Calibri 8 pt for all text, 170 mm wide):
  - Rows    (top -> bottom): p95, p5 bed level per 1 km x-bin.
  - Columns (left -> right): one per n_peaks value (the constant pm1_n0 run is the
                             grey dashed reference in every panel).
  - Colours: R_peak value, Blues palette (light -> dark).

Bed-level population per x-bin: faces below CHANNEL_INIT_THRESHOLD at t=0 OR at the
snapshot, so channel widening is included (functions/bed_level_profiles.py). The grey band
is the +/-2 sigma autogenic variability of the noisy repeats of the constant run (plus the
constant run itself), computed on the same population.
"""
#%% --- Imports ---
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.bed_level_profiles import autogenic_envelope, profiles_at_date
from functions.plotting import MM_TO_IN, apply_agu_style, format_number, rpeak_colors
from functions.run_folders import parse_pm_n, scenario_runs

#%% --- 1. SETTINGS ---
DISCHARGE = 500

# nearest available timestep per run is used; optional override from the command line, e.g.
# `python fig05_bar_channel_elevation.py 2030-01-01` (keep 1 Jan: same hydrograph phase in all runs)
TARGET_DATE = np.datetime64(sys.argv[1] if len(sys.argv) > 1 else '2031-01-01')

CHANNEL_INIT_THRESHOLD = 2.2   # channel = bed below this [m]
X_BINS = np.arange(20000, 45000, 1000)   # 1 km bins, 20-44 km
X_KM = 0.5 * (X_BINS[:-1] + X_BINS[1:]) / 1000
y_range = (5000, 10000)

# Row definitions: (metric, row y-label)
ROW_SPECS = [
    ('p95', 'p95 bed level [m]'),
    ('p5', 'p5 bed level [m]'),
]
METRICS = [metric for metric, _ in ROW_SPECS]

XTICK_STEP_KM = 5   # x-axis tick spacing (distance along estuary), in km
YTICK_STEP_M = 2    # y-axis tick spacing (bed level), in m

# Autogenic variability envelope: noisy repeats of the constant scenario
AUTOGENIC_RUNS = ['1_Q500_noisy0.9095347', '1_Q500_noisy1_rst.9160657', '1_Q500_noisy2_rst.9160663']

RPEAK  = r'$R_{\mathrm{peak}}$'
NPEAKS = r'$n_{\mathrm{peaks}}$'

GREY_CONST = "#7f7f7f"
ENV_COLOR, ENV_ALPHA = '0.55', 0.25
LINE_WIDTH = 1.0         # scenario lines (plot and legend)
LINE_WIDTH_CONST = 0.9   # constant reference line (plot and legend)

# --- AGU figure sizing (figures must be 50-170 mm wide) ---
FIGURE_WIDTH_MM = 170   # AGU full-page width
FONT_SIZE = 8           # one size for all text: ticks, labels, titles, legend

# Margins / gaps in inches, so the layout fills the full width at the final print size
LEFT_MARGIN_IN = 0.42    # y tick labels + row y-labels
RIGHT_MARGIN_IN = 0.10   # small buffer
WSPACE_IN = 0.08         # gap between columns (shared y axis per row, no inner tick labels)
HSPACE_IN = 0.10         # gap between rows (shared x axis, no inner tick labels)
PANEL_ASPECT = 0.85      # panel height / width
TOP_MARGIN_IN = 0.48     # figure suptitle + column titles
XLABEL_GAP_IN = 0.27     # bottom of axes -> top of the x-axis label (room for x tick labels)
LEGEND_GAP_IN = 0.45     # bottom of axes -> top of the legend
BOTTOM_MARGIN_IN = 0.72  # x tick labels + x-axis label + legend

apply_agu_style(font_size=FONT_SIZE, title_delta=0)


#%% --- 2. LOAD MODEL DATA (single snapshot, all runs) ---
profiles = {}   # (pm, n) -> {metric: value per x-bin}
for folder in scenario_runs(config.MODEL_OUTPUT_DIR / f"Q{DISCHARGE}"):
    print(f"Processing: {folder.name}")
    profs, snapshot_time = profiles_at_date(folder, TARGET_DATE, METRICS, X_BINS, y_range, CHANNEL_INIT_THRESHOLD)
    profiles[parse_pm_n(folder.name)] = profs
    print(f"  Snapshot {snapshot_time}: computed {', '.join(METRICS)}.")

pm_by_n = {}   # {n: [pm, ...]}, variable runs only
for pm, n in sorted(profiles):
    if n > 0:
        pm_by_n.setdefault(n, []).append(pm)
all_pm_vals = sorted({pm for pm, n in profiles if n > 0})
sorted_n_vals = sorted(pm_by_n)
PM_COLOR = rpeak_colors(all_pm_vals)

y_const_by_metric = {m: profiles[(1, 0)][m] if (1, 0) in profiles else None for m in METRICS}


#%% --- 3. AUTOGENIC VARIABILITY ENVELOPE (+/-2 sigma, per metric) ---
autogenic_profiles = []
for name in AUTOGENIC_RUNS:
    print(f"Loading noisy run: {name}")
    profs_n, snapshot_time = profiles_at_date(config.AUTOGENIC_OUTPUT_DIR / name, TARGET_DATE, METRICS,
                                              X_BINS, y_range, CHANNEL_INIT_THRESHOLD)
    autogenic_profiles.append(profs_n)
    print(f"  {name}: snapshot {snapshot_time}")

# the constant run itself is part of the population of the envelope
envelope_by_metric = {m: autogenic_envelope([p[m] for p in autogenic_profiles] + [y_const_by_metric[m]])
                      for m in METRICS}


#%% --- 4. FIGURE / GRIDSPEC LAYOUT ---
n_cols = len(sorted_n_vals)
n_rows = len(ROW_SPECS)

fig_width_in = FIGURE_WIDTH_MM * MM_TO_IN
panel_width_in = (fig_width_in - LEFT_MARGIN_IN - RIGHT_MARGIN_IN - (n_cols - 1) * WSPACE_IN) / n_cols
panel_height_in = PANEL_ASPECT * panel_width_in
fig_height_in = TOP_MARGIN_IN + n_rows * panel_height_in + (n_rows - 1) * HSPACE_IN + BOTTOM_MARGIN_IN

fig = plt.figure(figsize=(fig_width_in, fig_height_in))
gs = gridspec.GridSpec(
    n_rows, n_cols, figure=fig,
    left=LEFT_MARGIN_IN / fig_width_in,
    right=1 - RIGHT_MARGIN_IN / fig_width_in,
    top=1 - TOP_MARGIN_IN / fig_height_in,
    bottom=BOTTOM_MARGIN_IN / fig_height_in,
    wspace=WSPACE_IN / panel_width_in,
    hspace=HSPACE_IN / panel_height_in,
)

axes = np.empty((n_rows, n_cols), dtype=object)
ax_ref_x = None
for r in range(n_rows):
    ax_ref_y = None
    for c in range(n_cols):
        ax = fig.add_subplot(gs[r, c], sharex=ax_ref_x, sharey=ax_ref_y)
        if ax_ref_x is None:
            ax_ref_x = ax
        if ax_ref_y is None:
            ax_ref_y = ax
        axes[r, c] = ax


#%% --- 5. PLOT EACH PANEL ---
for r, (metric, row_label) in enumerate(ROW_SPECS):
    y_const = y_const_by_metric.get(metric)
    env = envelope_by_metric.get(metric)

    for c, n_val in enumerate(sorted_n_vals):
        ax = axes[r, c]

        if env is not None:
            ax.fill_between(X_KM, env[0], env[1], color=ENV_COLOR, alpha=ENV_ALPHA, linewidth=0, zorder=1)

        if y_const is not None:
            ax.plot(X_KM, y_const, color=GREY_CONST, linewidth=LINE_WIDTH_CONST, linestyle='--', zorder=2)

        for pm_val in pm_by_n[n_val]:
            ax.plot(X_KM, profiles[(pm_val, n_val)][metric], color=PM_COLOR[pm_val], linewidth=LINE_WIDTH, zorder=3)

        ax.set_xlim(X_BINS[0] / 1000, X_BINS[-1] / 1000)
        ax.xaxis.set_major_locator(MultipleLocator(XTICK_STEP_KM))
        ax.yaxis.set_major_locator(MultipleLocator(YTICK_STEP_M))
        ax.grid(True, color='0.9', linewidth=0.5)
        # AGU panel label: lowercase letter in parentheses, row by row (top-left is free in both rows)
        ax.text(0.03, 0.95, f"({chr(ord('a') + r * n_cols + c)})", transform=ax.transAxes,
                ha='left', va='top')

        if r == 0:
            ax.set_title(f'{NPEAKS} = {format_number(n_val)}')
        if r != n_rows - 1:
            ax.tick_params(labelbottom=False)
        if c == 0:
            ax.set_ylabel(row_label)
        else:
            ax.tick_params(labelleft=False)

fig.align_ylabels(axes[:, 0])

#%% --- 6. SHARED X-LABEL + LEGEND + SAVE ---
# Centre the x-label and legend on the panels (not on the full figure incl. margins)
x_mid = (LEFT_MARGIN_IN + 0.5 * (fig_width_in - LEFT_MARGIN_IN - RIGHT_MARGIN_IN)) / fig_width_in
fig.supxlabel('x [km]', x=x_mid,
              y=(BOTTOM_MARGIN_IN - XLABEL_GAP_IN) / fig_height_in, va='top')

legend_handles = []
if envelope_by_metric:
    legend_handles.append(
        mpatches.Patch(facecolor=ENV_COLOR, alpha=ENV_ALPHA, label=r'$\pm 2\sigma$ autogenic variability')
    )
legend_handles.append(
    mlines.Line2D([], [], color=GREY_CONST, linewidth=LINE_WIDTH_CONST, linestyle='--', label='constant')
)
for pm_val in all_pm_vals:
    legend_handles.append(
        mlines.Line2D([], [], color=PM_COLOR[pm_val], linewidth=LINE_WIDTH, label=f'{RPEAK} = {format_number(pm_val)}')
    )

fig.legend(
    handles=legend_handles, loc='upper center', ncol=len(legend_handles),
    bbox_to_anchor=(x_mid, (BOTTOM_MARGIN_IN - LEGEND_GAP_IN) / fig_height_in),
    frameon=False, handlelength=1.8, handletextpad=0.5, columnspacing=1.2, borderaxespad=0,
)

fig.suptitle(
    f"Bed level percentiles vs. {RPEAK} / {NPEAKS} \u2014 {TARGET_DATE} snapshot, $Q$ = {DISCHARGE} m\u00b3/s",
    x=x_mid, y=1 - 0.04 / fig_height_in, va='top',
)

save_path = config.FIGURES_DIR / f"{Path(__file__).stem}.png"
fig.savefig(save_path, dpi=300, bbox_inches='tight', transparent=True)
fig.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight', transparent=True)
plt.show()
print(f"Saved: {save_path}")

# %%
