"""Number and width of channels at ebb (mean flow, Q = 500 m3/s): variable discharge gives fewer,
wider channels in the tidal-fluvial transition zone, while the cumulative channel width stays similar.

Detailed-hydrodynamic runs at mean flow, Q = 500 m3/s: the constant run (pm1_n0) and the
n_peaks = 3 runs with R_peak = 2-5. Ebb = minimum water level over the final 12 hours of each run.

Layout (AGU style, Calibri 8 pt for all text, 170 mm wide), one row, along the estuary:
  (a) braiding index: number of separate channels per cross-section;
  (b) width of the widest single channel;
  (c) cumulative width of all channels.
  Lines are a centred running mean over SMOOTH_KM cross-sections (1 = raw values).
  Colours: constant run grey dashed, R_peak Blues palette (light -> dark), as in the other figures.

Channel definition: cross-sections every km at
x = 20-45 km, y = 5-10 km, sampled at N_Y_SAMPLES points (nearest face centre). A sample is wet
when ebb water level - final bed level > WET_DEPTH_THRESHOLD_M; a channel is a run of consecutive
wet samples.
"""
#%% --- Imports ---
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, one level up from figures/

import config
from functions.cross_sections import centred_running_mean, channel_widths, ebb_cross_sections
from functions.plotting import MM_TO_IN, apply_agu_style, rpeak_colors, save_agu_figure

#%% --- 1. SETTINGS ---
DISCHARGE = 500
DHR_DIR = config.MODEL_OUTPUT_DIR / f"Q{DISCHARGE}" / "detailed-hydro-run"

# R_peak -> run folder (R_peak = 1: constant run, pm1_n0)
RUNS = {
    1: "dhr_01_Qr500_pm1_n0.9724783",
    2: "dhr_11_Qr500_pm2_n3_mean.10280081",
    3: "dhr_10_Qr500_pm3_n3_mean.10280082",
    4: "dhr_06_Qr500_pm4_n3_mean.10280084",
    5: "dhr_09_Qr500_pm5_n3_mean.10280083",
}
N_PEAKS = 3


X_KM = np.arange(20.0, 46.0, 1.0)   # cross-section locations
Y_RANGE_M = (5000.0, 10000.0)
N_Y_SAMPLES = 500
WET_DEPTH_THRESHOLD_M = 0.1         # wet = water level - bed level above this [m]
EBB_WINDOW_H = 12                   # ebb water level = minimum over the final hours
SMOOTH_KM = 3                       # running-mean window [cross-sections]; 1 = no smoothing
XTICK_STEP_KM = 5

RPEAK = r'$R_{\mathrm{peak}}$'
GREY_CONST = "#7f7f7f"
LINE_WIDTH = 1.4
LINE_WIDTH_CONST = 0.9
ALL_PM = [2, 3, 4, 5]          # colour scale as in the other figures
PM_COLOR = rpeak_colors(ALL_PM)

# --- AGU figure sizing ---
FIGURE_WIDTH_MM = 170
FIGURE_HEIGHT_MM = 62
FONT_SIZE = 8

apply_agu_style(font_size=FONT_SIZE, title_delta=0)



#%% --- 2. LOAD ---
metrics = {}   # R_peak -> {'count', 'widest', 'cumulative'}: value per cross-section
for pm, folder_name in RUNS.items():
    y, bed, wl = ebb_cross_sections(DHR_DIR / folder_name, X_KM, Y_RANGE_M, N_Y_SAMPLES, EBB_WINDOW_H)
    widths = [channel_widths(y, bed[i], wl[i], WET_DEPTH_THRESHOLD_M) for i in range(X_KM.size)]
    metrics[pm] = {
        'count': np.array([w.size for w in widths], dtype=float),
        'widest': np.array([w.max() if w.size else 0.0 for w in widths]),
        'cumulative': np.array([w.sum() for w in widths]),
    }


#%% --- 3. FIGURE ---
fig, (ax_a, ax_b, ax_c) = plt.subplots(
    1, 3, figsize=(FIGURE_WIDTH_MM * MM_TO_IN, FIGURE_HEIGHT_MM * MM_TO_IN), constrained_layout=True,
)
panels = ((ax_a, 'count', 1.0, 'Braiding index', 'Number of channels [-]'),
          (ax_b, 'widest', 1e-3, 'Widest single channel', 'Width [km]'),
          (ax_c, 'cumulative', 1e-3, 'Cumulative channel width', 'Width [km]'))
for ax, key, scale, title, ylabel in panels:
    ax.plot(X_KM, centred_running_mean(metrics[1][key], SMOOTH_KM) * scale, color=GREY_CONST, linewidth=LINE_WIDTH_CONST,
            linestyle='--', zorder=2)
    for pm in ALL_PM:
        ax.plot(X_KM, centred_running_mean(metrics[pm][key], SMOOTH_KM) * scale, color=PM_COLOR[pm], linewidth=LINE_WIDTH, zorder=3)
    ax.set_xlim(X_KM[0], X_KM[-1])
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(MultipleLocator(XTICK_STEP_KM))
    ax.set_xlabel('Along-estuary distance [km]')
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc='left')
    ax.grid(True, color='0.9', linewidth=0.5)

for ax, letter in zip((ax_a, ax_b, ax_c), 'abc'):
    ax.text(-0.02, 1.02, f'({letter})', transform=ax.transAxes, ha='right', va='bottom')

legend_handles = [mlines.Line2D([], [], color=GREY_CONST, linewidth=LINE_WIDTH_CONST, linestyle='--',
                                label='constant')]
legend_handles += [mlines.Line2D([], [], color=PM_COLOR[pm], linewidth=LINE_WIDTH,
                                 label=f'{RPEAK} = {pm}') for pm in ALL_PM]
ax_c.legend(handles=legend_handles, loc='lower left', ncol=1, frameon=False,
            borderaxespad=0.3, handlelength=1.6, handletextpad=0.4, labelspacing=0.2, borderpad=0.3)

save_agu_figure(fig, config.FIGURES_DIR / Path(__file__).stem)
plt.show()

# %%
