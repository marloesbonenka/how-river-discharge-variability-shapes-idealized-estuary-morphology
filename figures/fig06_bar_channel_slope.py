"""Bed-level profile slope vs. R_peak, one panel per n_peaks value that has more than one
R_peak run (single snapshot), for Q = 250 / 500 / 1000 m3/s. One figure per metric in
FIGURE_SPECS: p95 (bars) and mean bed level.

Layout (AGU style, Calibri 8 pt for all text, 170 mm wide), one row:
  - Columns (left -> right): one per n_peaks value with multiple R_peak runs at Q = 500.
    Q = 250 and Q = 1000 have the n_peaks = 3 series only, so they appear in that panel.
  - Marker colour: R_peak value, Blues palette (light -> dark; in the legend, and the same
    colours as in the other figures); marker shape: discharge, labelled directly at the end
    of each series in the panel(s) with more than one discharge (below its last marker).
  - Grey marker at R_peak = 1 + dashed line: the constant pm1_n0 run per discharge.

Slope: least-squares line through the profile (per 1 km x-bin) over FIT_RANGE_KM. A uniform
rise (e.g. higher shoals everywhere) leaves the slope unchanged, a landward-increasing rise
steepens it. Bed-level population per x-bin: faces below CHANNEL_INIT_THRESHOLD at t=0 OR at
the snapshot (functions/bed_level_profiles.py).
The grey band is the +/-2 sigma autogenic variability of the noisy repeats of the constant run
(plus the constant run itself), at Q = 500 only.
"""
#%% --- Imports ---
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.bed_level_profiles import profile_slope, profiles_at_date
from functions.plotting import MM_TO_IN, apply_agu_style, format_number, rpeak_colors, save_agu_figure
from functions.run_folders import parse_pm_n, scenario_runs

#%% --- 1. SETTINGS ---
DISCHARGES = [250, 500, 1000]   # tide- to river-dominated
REF_Q = 500                     # the only discharge with all n_peaks series

# nearest available timestep per run is used; optional override from the command line, e.g.
# `python fig06_bar_channel_slope.py 2030-01-01` (keep 1 Jan: same hydrograph phase in all runs)
TARGET_DATE = np.datetime64(sys.argv[1] if len(sys.argv) > 1 else '2031-01-01')

# One figure per entry: (metric, y-label)
FIGURE_SPECS = [
    ('p95', 'p95 profile slope [m km$^{-1}$]'),
    ('mean', 'Mean profile slope [m km$^{-1}$]'),
]
METRICS = [metric for metric, _ in FIGURE_SPECS]
CHANNEL_INIT_THRESHOLD = 2.2   # channel = bed below this [m]
X_BINS = np.arange(20000, 45000, 1000)   # 1 km bins, 20-44 km
X_KM = 0.5 * (X_BINS[:-1] + X_BINS[1:]) / 1000
y_range = (5000, 10000)
FIT_RANGE_KM = (20, 44)        # x-range of the linear fit that defines the profile slope [km]

# Autogenic variability: noisy repeats of the constant scenario, Q = 500 only
AUTOGENIC_RUNS = ['1_Q500_noisy0.9095347', '1_Q500_noisy1_rst.9160657', '1_Q500_noisy2_rst.9160663']

RPEAK = r'$R_{\mathrm{peak}}$'
NPEAKS = r'$n_{\mathrm{peaks}}$'
GREY_CONST = "#7f7f7f"
ENV_COLOR, ENV_ALPHA = '0.55', 0.25
LINE_WIDTH_CONST = 0.9
DISCHARGE_MARKERS = {250: '^', 500: 'o', 1000: 's'}
MARKER_SIZE = 4
TREND_COLOR = '0.6'      # thin line connecting the markers of one discharge
Q_LABEL_COLOR = 'k'      # direct discharge labels below the last marker of each series (panels with several Q)
Q_LABEL_OFFSET_PT = (-3, -5)   # label's top-right corner relative to that marker [pt], moved further down
                               # until clear of all lines (place_labels_clear); short leader in between

# --- AGU figure sizing ---
FIGURE_WIDTH_MM = 170
FIGURE_HEIGHT_MM = 70
FONT_SIZE = 8

apply_agu_style(font_size=FONT_SIZE, title_delta=0)



#%% --- 2. LOAD MODEL DATA + SLOPES (single snapshot, all runs, all discharges) ---
slopes = {m: {} for m in METRICS}   # {metric: {(Q, pm, n): slope [m/km]}}
y_const = {}                        # {Q: {metric: profile} of the constant run}
for Q in DISCHARGES:
    for folder in scenario_runs(config.MODEL_OUTPUT_DIR / f"Q{Q}"):
        pm, n = parse_pm_n(folder.name)
        print(f"Processing Q{Q}: {folder.name}")
        profs, snapshot_time = profiles_at_date(folder, TARGET_DATE, METRICS, X_BINS, y_range,
                                                CHANNEL_INIT_THRESHOLD)
        print(f"  Snapshot {snapshot_time}")
        for m in METRICS:
            slopes[m][(Q, pm, n)] = profile_slope(X_KM, profs[m], FIT_RANGE_KM)
        if n == 0:
            y_const[Q] = profs

# autogenic variability of the slope at REF_Q: noisy repeats plus the constant run
refs = [y_const[REF_Q]]
for name in AUTOGENIC_RUNS:
    print(f"Loading noisy run: {name}")
    refs.append(profiles_at_date(config.AUTOGENIC_OUTPUT_DIR / name, TARGET_DATE, METRICS, X_BINS, y_range,
                                 CHANNEL_INIT_THRESHOLD)[0])
slope_band = {}   # {metric: (mean - 2 sigma, mean + 2 sigma)}
for m in METRICS:
    ref_slopes = [profile_slope(X_KM, p[m], FIT_RANGE_KM) for p in refs]
    mean, std = np.nanmean(ref_slopes), np.nanstd(ref_slopes)
    slope_band[m] = (mean - 2 * std, mean + 2 * std)

pm_by_q_n = {}   # {(Q, n_val): [pm_val, ...]}
for Q, pm, n in sorted(slopes[METRICS[0]]):
    if n > 0:
        pm_by_q_n.setdefault((Q, n), []).append(pm)
n_vals = sorted(n for (Q, n), pms in pm_by_q_n.items() if Q == REF_Q and len(pms) > 1)
all_pm_vals = sorted({pm for pms in pm_by_q_n.values() for pm in pms})
PM_COLOR = rpeak_colors(all_pm_vals)


#%% --- 3. FIGURES (one per metric) ---
legend_handles = []
if slope_band:
    legend_handles.append(mpatches.Patch(facecolor=ENV_COLOR, alpha=ENV_ALPHA,
                                         label=f'autogenic variability ($Q$ = {REF_Q})'))
legend_handles.append(mlines.Line2D([], [], color=GREY_CONST, linewidth=LINE_WIDTH_CONST, linestyle='--',
                                    label='constant'))
# R_peak colours (also on the x axis, but the colour carries over to the other figures);
# the discharges are labelled directly in the panel that has more than one
legend_handles += [mpatches.Patch(facecolor=PM_COLOR[pm], edgecolor='k', linewidth=0.3,
                                  label=f'{RPEAK} = {format_number(pm)}') for pm in all_pm_vals]


def place_labels_clear(ax, labels, lines, hlines, pad_pt=2.0, step_pt=1.0):
    """Slide each direct label (annotation, ha='right', va='top', below its marker) straight down
    until its box clears every line (x, y), horizontal line y and marker of the panel, and the
    labels placed before it. Call after fig.canvas.draw() (final layout)."""
    px = ax.figure.dpi / 72                                  # pixels per point
    to_disp = ax.transData.transform
    lines_d = [to_disp(np.column_stack([x, y])) for x, y in lines]
    hlines_d = [to_disp((ax.get_xlim()[0], y))[1] for y in hlines]
    marker_r = (MARKER_SIZE / 2 + pad_pt) * px
    y_floor = ax.get_window_extent().y0 + pad_pt * px
    placed = []                                              # boxes (x0, x1, y0, y1) [px] of placed labels

    def clear(x0, x1, y0, y1):
        p = pad_pt * px
        if any(y0 - p <= yh <= y1 + p for yh in hlines_d):
            return False
        for ld in lines_d:
            if np.any((ld[:, 0] > x0 - marker_r) & (ld[:, 0] < x1 + marker_r)
                      & (ld[:, 1] > y0 - marker_r) & (ld[:, 1] < y1 + marker_r)):
                return False                                 # a marker in (or touching) the box
            xs = np.linspace(x0 - p, x1 + p, 40)
            inside = (xs >= ld[:, 0].min()) & (xs <= ld[:, 0].max())
            yl = np.interp(xs[inside], ld[:, 0], ld[:, 1])
            if np.any((yl > y0 - p) & (yl < y1 + p)):
                return False                                 # the line runs through the box
        return not any(x0 < b[1] and x1 > b[0] and y0 < b[3] and y1 > b[2] for b in placed)

    for txt in sorted(labels, key=lambda t: -t.xy[1]):       # top series first
        bb = txt.get_window_extent()
        w, h = bb.width, bb.height
        mx, my = to_disp(txt.xy)
        dx_pt, dy_pt = txt.xyann
        x1 = mx + dx_pt * px
        while my + dy_pt * px - h > y_floor and not clear(x1 - w, x1, my + dy_pt * px - h, my + dy_pt * px):
            dy_pt -= step_pt
        txt.xyann = (dx_pt, dy_pt)
        placed.append((x1 - w, x1, my + dy_pt * px - h, my + dy_pt * px))


for metric, ylabel in FIGURE_SPECS:
    fig, axes = plt.subplots(
        1, len(n_vals), figsize=(FIGURE_WIDTH_MM * MM_TO_IN, FIGURE_HEIGHT_MM * MM_TO_IN),
        sharex=True, sharey=True, squeeze=False, constrained_layout=True,
    )
    axes = axes[0]
    q_labels = {}   # {ax: (labels, series lines, constant levels)} for panels with several Q

    for ax, n_val, letter in zip(axes, n_vals, 'abcdefghij'):
        q_list = [Q for Q in DISCHARGES if len(pm_by_q_n.get((Q, n_val), [])) > 1]
        if len(q_list) > 1:
            q_labels[ax] = ([], [], [])
        for Q in q_list:
            if Q == REF_Q and metric in slope_band:
                ax.axhspan(*slope_band[metric], color=ENV_COLOR, alpha=ENV_ALPHA, linewidth=0, zorder=1)
            slope_const = slopes[metric].get((Q, 1, 0), np.nan)
            if np.isfinite(slope_const):
                ax.axhline(slope_const, color=GREY_CONST, linewidth=LINE_WIDTH_CONST, linestyle='--', zorder=2)
                ax.plot(1, slope_const, DISCHARGE_MARKERS[Q], color=GREY_CONST, markersize=MARKER_SIZE,
                        markeredgecolor='k', markeredgewidth=0.3, zorder=4)

            pms = pm_by_q_n[(Q, n_val)]
            s_vals = [slopes[metric][(Q, pm, n_val)] for pm in pms]
            ax.plot(pms, s_vals, color=TREND_COLOR, linewidth=0.6, zorder=3)
            for pm_val, s in zip(pms, s_vals):
                ax.plot(pm_val, s, DISCHARGE_MARKERS[Q], color=PM_COLOR[pm_val], markersize=MARKER_SIZE,
                        markeredgecolor='k', markeredgewidth=0.3, zorder=4)
            if ax in q_labels:   # direct label below the last marker, short leader line to it
                labels, lines, levels = q_labels[ax]
                labels.append(ax.annotate(
                    f'$Q$ = {Q} m$^3$/s', (pms[-1], s_vals[-1]), xytext=Q_LABEL_OFFSET_PT,
                    textcoords='offset points', ha='right', va='top', color=Q_LABEL_COLOR, zorder=5,
                    arrowprops=dict(arrowstyle='-', color=Q_LABEL_COLOR, linewidth=0.5,
                                    relpos=(1, 1), shrinkA=0, shrinkB=2.5)))
                lines.append((np.asarray(pms, float), np.asarray(s_vals, float)))
                if np.isfinite(slope_const):   # its marker at R_peak = 1 sits on this dashed line
                    levels.append(slope_const)

        ax.set_xlim(0.4, all_pm_vals[-1] + 0.6)
        ax.set_xticks([1] + all_pm_vals)
        ax.set_xlabel(f'Peak ratio {RPEAK} (1 = constant)')
        ax.set_title(f'{NPEAKS} = {format_number(n_val)}', loc='left')
        ax.grid(True, color='0.9', linewidth=0.5)
        ax.text(-0.02, 1.02, f'({letter})', transform=ax.transAxes, ha='right', va='bottom')

    axes[0].set_ylabel(ylabel)
    fig.legend(handles=legend_handles, loc='outside lower center', ncol=len(legend_handles), frameon=False)
    fig.canvas.draw()   # final layout: label sizes and positions in pixels
    for ax, (labels, lines, levels) in q_labels.items():
        place_labels_clear(ax, labels, lines, levels)

    save_agu_figure(fig, config.FIGURES_DIR / f"{Path(__file__).stem}_{metric}")
plt.show()

# %%
