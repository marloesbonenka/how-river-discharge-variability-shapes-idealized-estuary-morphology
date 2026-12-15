"""Fig. 4: detrended bed level at the end of the runs (TARGET_DATE, ~600 morphological years).

Layout (AGU style, Calibri font):
  - Left column  (top -> bottom): Q = 250, 500, 1000 m3/s, constant discharge
                                   (the '01_..._pm1_n0' run for each discharge).
  - Right column (top -> bottom): Q = 500 m3/s, peak-discharge amplitude
                                   pm = 3, 4, 5 (n = 3 peaks/year runs).

A single colorbar spans the full height of the combined panels on the right.
"""
#%% --- Imports ---
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, one level up from figures/

import config
from functions.map_metrics import centerline_reference
from functions.map_output import load_map_output
from functions.plotting import MM_TO_IN, apply_agu_style, colorbar_extend, terrain_colormap
from functions.run_folders import find_scenario_run

#%% --- 1. SETTINGS ---
TARGET_DATE = '2031-01-01'   # snapshot date; nearest available timestep per run is used

VAR_NAME = 'mesh2d_mor_bl'

# (discharge, pm, n) per row, top -> bottom
LEFT_COLUMN_ROWS  = [(250, 1, 0), (500, 1, 0), (1000, 1, 0)]   # constant discharge ('01_' folders)
RIGHT_COLUMN_ROWS = [(500, 3, 3), (500, 4, 3), (500, 5, 3)]    # pm = 3, 4, 5 @ Q = 500, n = 3

# --- AGU figure sizing (figures must be 50-170 mm wide) ---
FIGURE_WIDTH_MM = 170          # AGU full-page width, since we need 2 columns + colorbar
CBAR_WIDTH_FRACTION = 0.03     # fraction of total width reserved for the shared colorbar

apply_agu_style(font_size=8)

# Detrending: bed level minus the initial bed level along the channel centre line
reference_time_idx = 0
detrend_land_threshold = 6.0
CENTERLINE_XMIN = 20000          # [m] start of x-range for the reference profile
CENTERLINE_XMAX = 45000          # [m] end of x-range for the reference profile
CENTERLINE_Y = 7500               # [m] exact y-coordinate of the channel centerline

# Zoom settings
ZOOM_XLIM = (20000, 45000)   # x-range in model coordinates [m]
ZOOM_YLIM = (5000, 10000)    # y-range in model coordinates [m]

DETRENDED_LIMIT = 5             # colour scale -5 ... 5 m
CBAR_LABEL = 'bed level [m] (detrended)'



#%% --- 3. FIGURE / GRIDSPEC LAYOUT ---
x_span = ZOOM_XLIM[1] - ZOOM_XLIM[0]
y_span = ZOOM_YLIM[1] - ZOOM_YLIM[0]
aspect = y_span / x_span  # height / width per panel, from data (equal-aspect map)

fig_width_in = FIGURE_WIDTH_MM * MM_TO_IN

# Explicit left/right margins (in inches) so the panels use the full AGU width
# instead of matplotlib's default 12.5% / 10% side margins.
LEFT_MARGIN_IN = 0.40     # y tick labels + y-axis label
RIGHT_MARGIN_IN = 0.45    # colorbar tick labels + colorbar label
GRID_WSPACE = 0.08
cbar_ratio = 2 * CBAR_WIDTH_FRACTION / (1 - CBAR_WIDTH_FRACTION)

# Panel width as matplotlib's GridSpec will actually draw it (3 columns: 2 maps + colorbar)
grid_width_in = fig_width_in - LEFT_MARGIN_IN - RIGHT_MARGIN_IN
mean_cell_width_in = grid_width_in / (3 + GRID_WSPACE * 2)
panel_width_in = mean_cell_width_in * 3 / (2 + cbar_ratio)
panel_height_in = panel_width_in * aspect

# Extra vertical room (in inches) reserved for row titles / x-axis
# label, added on top of the panel heights so the maps themselves don't get
# squeezed to make space for text.
ROW_TITLE_GAP_IN = 0.30   # gap between stacked rows, for each row's subplot title
TOP_MARGIN_IN = 0.25      # space above the top row for its panel titles (no figure title)
BOTTOM_MARGIN_IN = 0.42   # space below the bottom row for x tick labels + x-axis label

fig_height_in = panel_height_in * 3 + 2 * ROW_TITLE_GAP_IN + TOP_MARGIN_IN + BOTTOM_MARGIN_IN

fig = plt.figure(figsize=(fig_width_in, fig_height_in))
gs = gridspec.GridSpec(
    3, 3, figure=fig,
    width_ratios=[1, 1, cbar_ratio],
    wspace=GRID_WSPACE, hspace=ROW_TITLE_GAP_IN / panel_height_in,
    left=LEFT_MARGIN_IN / fig_width_in,
    right=1 - RIGHT_MARGIN_IN / fig_width_in,
    top=1 - TOP_MARGIN_IN / fig_height_in,
    bottom=BOTTOM_MARGIN_IN / fig_height_in,
)

axes = np.empty((3, 2), dtype=object)
ax_ref = None
for r in range(3):
    for c in range(2):
        ax = fig.add_subplot(gs[r, c], sharex=ax_ref, sharey=ax_ref)
        if ax_ref is None:
            ax_ref = ax
        axes[r, c] = ax

cax = fig.add_subplot(gs[:, 2])

_km_formatter = FuncFormatter(lambda val, pos: f'{val / 1000:.0f}')

panel_defs = []
for r, (q, pm, n) in enumerate(LEFT_COLUMN_ROWS):
    panel_defs.append((r, 0, q, pm, n, f'Q = {q} m\u00b3/s (constant)'))
for r, (q, pm, n) in enumerate(RIGHT_COLUMN_ROWS):
    panel_defs.append((r, 1, q, pm, n, f'Q = {q} m\u00b3/s, $R_{{peak}}$ = {pm}'))

#%% --- 4. PLOT EACH PANEL ---
pc = None
panel_pcs = []   # all panels share the colorbar
for r, c, q, pm, n, title in panel_defs:
    ax = axes[r, c]
    folder = find_scenario_run(config.MODEL_OUTPUT_DIR / f"Q{q}", pm, n)
    print(f"[row {r}, col {c}] Q={q} pm={pm} n={n} -> {folder.name}")

    ds = load_map_output(folder, [VAR_NAME])
    try:
        time_values = np.asarray(ds.time.values).astype('datetime64[ns]')
        nearest_idx = int(np.argmin(np.abs(time_values - np.datetime64(TARGET_DATE, 'ns'))))
        reference_per_face = centerline_reference(
            ds, VAR_NAME, reference_time_idx,
            xmin=CENTERLINE_XMIN, xmax=CENTERLINE_XMAX, centerline_y=CENTERLINE_Y,
        )
        ds_t = ds.isel(time=nearest_idx)
        bed = np.asarray(ds_t[VAR_NAME].values).copy()
        bed[bed > detrend_land_threshold] = np.nan          # land
        pc = ds_t[VAR_NAME].copy(data=bed - reference_per_face).ugrid.plot(
            ax=ax, cmap=terrain_colormap(), add_colorbar=False, edgecolors='none',
            vmin=-DETRENDED_LIMIT, vmax=DETRENDED_LIMIT,
        )
    finally:
        ds.close()

    ax.set_aspect('equal')
    ax.set_xlim(ZOOM_XLIM)
    ax.set_ylim(ZOOM_YLIM)
    panel_pcs.append(pc)
    ax.set_title(title, fontsize=8)
    # AGU panel label: lowercase letter in parentheses; a-c left column, d-f right column
    ax.text(0.985, 0.95, f"({'abcdef'[c * 3 + r]})", transform=ax.transAxes,
            ha='right', va='top', fontsize=8)
    ax.xaxis.set_major_formatter(_km_formatter)
    ax.yaxis.set_major_formatter(_km_formatter)
    ax.set_xlabel('')
    ax.set_ylabel('')

    if r != 2:
        ax.tick_params(labelbottom=False)
    if c != 0:
        ax.tick_params(labelleft=False)

#%% --- 5. SHARED COLORBAR + SAVE ---
cbar = fig.colorbar(pc, cax=cax, extend=colorbar_extend(*panel_pcs))   # triangle where any panel exceeds the scale
cbar.set_label(CBAR_LABEL)

fig.supxlabel('x [km]')
# y label on the middle-left panel (instead of fig.supylabel at the figure edge)
# so it sits right next to the tick labels
axes[1, 0].set_ylabel('y [km]')

save_path = config.FIGURES_DIR / f"{Path(__file__).stem}.png"
fig.savefig(save_path, dpi=300, bbox_inches='tight', transparent=True)
fig.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight', transparent=True)
plt.show()
print(f"Saved: {save_path}")

# %%
