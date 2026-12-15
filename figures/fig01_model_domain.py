"""Fig. 1: idealized estuary model domain before simulation (initial bed level, t = 0).

"Idealized estuary model domain before simulation, with tidal boundary on the left and
river boundary on the right."

Layout (AGU style, Calibri 8 pt for all text, 170 mm wide, as Figs. 3 and 4):
  one map of the whole domain (45 x 15 km: 15 km sea basin, 30 km land with the estuary),
  bed level in the terrain colours of the other bed-level maps, with the forcing annotated:
  the harmonic tide at the sea boundary (left) and the river hydrograph at the river
  boundary (right).

Input: the model input in this repository (no model output needed). The bed level is the
sample file of the iniField (model/01_.../bathymetry_z_elevation.xyz), interpolated to the
cell centres of the net file by linear triangulation, as D-Flow FM does it
(interpolationMethod = triangulation, BedlevType = 1). Tidal period and amplitude are read
from the tidal boundary file (Tide_positive.bc).
"""
#%% --- Imports ---
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import xugrid as xu
from matplotlib.ticker import MultipleLocator
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, one level up from figures/

import config
from functions.figure_layout import add_axes_inches, format_map
from functions.plotting import MM_TO_IN, apply_agu_style, colorbar_extend, save_agu_figure, terrain_colormap

#%% --- SETTINGS ---
MODEL_DIR = config.REPO_DIR / "model" / "01_Qr500_pm1_n0"
NET_FILE = MODEL_DIR / "D3D4_grid_domain45x15_net.nc"
BED_SAMPLES = MODEL_DIR / "bathymetry_z_elevation.xyz"
TIDE_BC = MODEL_DIR / "Tide_positive.bc"

# Colour scale: symmetric around 0 m, so white = 0 m as in the other bed-level maps; the sea
# basin (-15 m) falls below the scale (triangle at the bottom of the colorbar)
BED_VMIN, BED_VMAX = -10, 10
CBAR_LABEL = "bed level [m]"

CHANNEL_Y = 7_500           # [m] channel centre line

TEXT_COLOR_SEA = "white"                # on the dark sea basin
RIVER_COLOR = plt.cm.Blues(0.45)        # river forcing, light blue on the green floodplain
ANNOTATION_FONT_SIZE = 10                # text at the forcing arrows (rest of the figure 8 pt)

# --- AGU figure sizing (figures must be 50-170 mm wide) ---
FIGURE_WIDTH_MM = 170
apply_agu_style(font_size=8)

# Layout in inches (same margins as fig03_morphology_overview.py)
LEFT_MARGIN_IN = 0.45       # y tick labels + y-label
TOP_MARGIN_IN = 0.05
CBAR_PAD_IN = 0.08          # map -> colorbar
CBAR_W_IN = 0.10
CBAR_LABEL_IN = 0.46        # colorbar tick labels + label
XLABEL_IN = 0.40            # x tick labels + x-label


#%% --- 1. INITIAL BED LEVEL ON THE MODEL GRID ---

def read_tide(bc_file):
    """(period [h], amplitude [m]) of the first harmonic component in a .bc file (period in minutes)."""
    for line in Path(bc_file).read_text().splitlines():
        parts = line.split()
        if len(parts) == 3 and all(p.replace(".", "", 1).lstrip("-").isdigit() for p in parts):
            return float(parts[0]) / 60, float(parts[1])
    raise ValueError(f"No harmonic component found in {bc_file}")


grid = xu.open_dataset(NET_FILE).grids[0]
face_x, face_y = np.asarray(grid.face_x), np.asarray(grid.face_y)

samples = np.loadtxt(BED_SAMPLES)
xy, z = samples[:, :2], samples[:, 2]
bed = LinearNDInterpolator(xy, z)(face_x, face_y)
outside = np.isnan(bed)                                # faces outside the sample hull (if any)
bed[outside] = NearestNDInterpolator(xy, z)(face_x[outside], face_y[outside])
bed_da = xu.UgridDataArray(xr.DataArray(bed, dims=grid.face_dimension), grid)

tide_period_h, tide_amplitude_m = read_tide(TIDE_BC)
xmin, ymin, xmax, ymax = grid.bounds
print(f"{grid.n_face} faces, domain x {xmin:.0f}-{xmax:.0f} m, y {ymin:.0f}-{ymax:.0f} m; "
      f"bed level {bed.min():.1f} to {bed.max():.1f} m ({outside.sum()} faces by nearest sample)")
print(f"Tide: period {tide_period_h:g} h, amplitude {tide_amplitude_m:g} m")

#%% --- 2. FIGURE LAYOUT (inches) ---
XLIM = (0, 45_000)                      # whole domain
YLIM = (ymin, ymax)                     # grid edges (the grid starts at y = 225 m)

fig_width_in = FIGURE_WIDTH_MM * MM_TO_IN
map_w = fig_width_in - LEFT_MARGIN_IN - CBAR_PAD_IN - CBAR_W_IN - CBAR_LABEL_IN
map_h = map_w * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])     # equal-aspect map
fig_height_in = TOP_MARGIN_IN + map_h + XLABEL_IN

fig = plt.figure(figsize=(fig_width_in, fig_height_in))
ax = add_axes_inches(fig, LEFT_MARGIN_IN, TOP_MARGIN_IN, map_w, map_h)
cax = add_axes_inches(fig, LEFT_MARGIN_IN + map_w + CBAR_PAD_IN, TOP_MARGIN_IN, CBAR_W_IN, map_h)

#%% --- 3. BED LEVEL MAP + FORCING ---
pc = bed_da.ugrid.plot(ax=ax, cmap=terrain_colormap(), vmin=BED_VMIN, vmax=BED_VMAX,
                       add_colorbar=False, edgecolors="none")
ax.set_aspect("equal")
format_map(ax, XLIM, YLIM, show_x=True, y_ticks=(5_000, 10_000, 15_000))
ax.xaxis.set_major_locator(MultipleLocator(5_000))

arrow_style = dict(arrowstyle="-|>", lw=1.5, mutation_scale=10, shrinkA=0, shrinkB=0)

# sea boundary (left): harmonic tide, a sine wave over the arrow
ax.annotate("", xy=(6_500, CHANNEL_Y), xytext=(500, CHANNEL_Y),
            arrowprops=dict(color=TEXT_COLOR_SEA, **arrow_style))
wave_x = np.linspace(500, 6_000, 200)
ax.plot(wave_x, CHANNEL_Y + 900 + 350 * np.sin(2 * np.pi * (wave_x - wave_x[0]) / 2_750),
        color=TEXT_COLOR_SEA, lw=1.0, solid_capstyle="round")   # two tidal periods
ax.text(1_200, CHANNEL_Y - 1_300,
        f"harmonic tide\nperiod = {tide_period_h:g} h\namplitude = {tide_amplitude_m:g} m",
        color=TEXT_COLOR_SEA, ha="left", va="top", linespacing=1.3, fontsize=ANNOTATION_FONT_SIZE)

# river boundary (right): discharge hydrograph, flowing seaward along the channel
ax.annotate("", xy=(40_500, CHANNEL_Y), xytext=(XLIM[1] - 300, CHANNEL_Y),
            arrowprops=dict(color=RIVER_COLOR, **arrow_style))
ax.text(XLIM[1] - 800, CHANNEL_Y - 1_300, "river discharge\nhydrograph",
        color=RIVER_COLOR, ha="right", va="top", linespacing=1.3, fontsize=ANNOTATION_FONT_SIZE)

cb = fig.colorbar(pc, cax=cax, extend=colorbar_extend(pc))   # triangle where the data exceed the scale
cb.set_label(CBAR_LABEL)
cb.ax.yaxis.set_major_locator(MultipleLocator(5))

#%% --- 4. SAVE ---
save_agu_figure(fig, config.FIGURES_DIR / Path(__file__).stem)
plt.show()

# %%
