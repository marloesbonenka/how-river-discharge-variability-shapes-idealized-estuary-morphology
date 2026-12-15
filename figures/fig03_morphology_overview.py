# %% Fig. 3: morphology of the constant and the R_peak = 5 scenario
#    AND the hydrodynamics of the final morphology
"""
Opening figure of the results section. Constant run = 01_Qr500_pm1_n0, peak scenario
= 05_Qr500_pm5_n1 (R_peak = 5, n_peaks = 1).

Layout (AGU style, Calibri 8 pt for all text, 170 mm wide):
(a)   one-year hydrograph of the R_peak = 5 scenario at km45, with the mean and peak flow
(b)   discharge at km20 (downstream, sea) and km45 (upstream, river), last 24 h of the
      detailed-hydro runs (positive = seaward, i.e. towards decreasing x)
(c)   sediment budget of the constant run: net bed-load export per tidal cycle at
      km20 divided by the river supply at km45 (his cross-sections), vs morphological
      time; dashed = steady-state level (mean ratio from STEADY_FROM_YR on)
(d)   detrended bed level at the end of the R_peak = 5 run
(e)   net sediment transport over a tidal cycle on the final R_peak = 5 bed (detailed-hydro
      run at the constant-scenario flow): time-mean flood/ebb-signed along-flow transport
      over the last 24 h (~2 M2 cycles), positive = seaward, with the positive flow direction;
      asymmetric colour scale (ebb transport >> flood transport), white = 0
(f)   tidal range along the estuary (per-face max - min water level over the final 12 h,
      width-averaged over the faces that stay wet) on the final beds, same scenarios as (b)
      plus the R_peak = 5 bed at the base flow 0.8 Qmean (if that detailed-hydro run exists)

Detailed-hydro runs: 2 days of hydrodynamics on the FINAL bed; their own dates
2031-01-01 ... 01-03 are NOT on the morphodynamic time axis, so hours are shown.
Colours as in fig05_bar_channel_elevation.py: grey = constant, dark blue = R_peak = 5.
"""

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import cmocean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.cross_sections import section_face_index
from functions.dynamic_equilibrium import equilibrium_time, running_mean, tidal_cycle_budget
from functions.figure_layout import add_axes_inches, corner_label, format_map, panel_letter
from functions.his_output import read_his_sections
from functions.map_metrics import centerline_reference, net_along_flow_transport
from functions.map_output import face_dim, get_face_coords, load_map_output, sort_by_time
from functions.plotting import MM_TO_IN, apply_agu_style, colorbar_extend, terrain_colormap
from functions.run_folders import HIS_FILE
from functions.tidal_metrics import detailed_hydro_profiles
from functions.time_windows import last_hours_mask

# harmless: xugrid CRS notices (no CRS in the D-Flow FM files) and all-NaN slices
# (dry faces in the final-12-h min/max; the thalweg faces are always wet)
warnings.filterwarnings("ignore", category=UserWarning, module="xugrid")
warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)

# %% --- CONFIGURATION ---------------------------------------------------------

RUN_DIR = config.MODEL_OUTPUT_DIR / "Q500"
# Base run: constant discharge
MORPH_RUN = RUN_DIR / "01_Qr500_pm1_n0.9600302"
DETAILED_ROOT = RUN_DIR / "detailed-hydro-run"
# constant scenario: Q = Qmean at all times
DETAILED_RUN = DETAILED_ROOT / "dhr_01_Qr500_pm1_n0.9724783"
# peaky scenario (pm5_n1): same final-morphology, run at the constant flow and at a peak
MEAN_DETAILED_RUN = DETAILED_ROOT / "dhr_05_Qr500_pm5_n1_mean.964908"
PEAK_DETAILED_RUN = DETAILED_ROOT / "dhr_05_Qr500_pm5_n1_peak.965221"
# ... and at the base flow 0.8 Qmean (most of the year), only in the tidal range (f);
# made with model_setup/generate_baseflow_boundaries.py, output folder = name + SLURM job id
_base_runs = sorted(p for p in DETAILED_ROOT.glob("dhr_05_Qr500_pm5_n1_baseflow*") if (p / "output").is_dir())
BASE_DETAILED_RUN = _base_runs[-1] if _base_runs else None
# morphodynamic run of the peaky scenario: bed level (d) and one-year hydrograph (a)
HYDRO_MORPH_RUN = RUN_DIR / "05_Qr500_pm5_n1.9517572"
HYDROGRAPH_KM = 45
BASE_DOT_YR = 0.25          # (a): base-flow dot on the flat part of the hydrograph [t / year]
YEAR_DAYS = 365.25
# same colours as fig05_bar_channel_elevation.py: grey constant, Blues for R_peak (R_peak = 5 darkest)
COLOR_CONST = "#7f7f7f"
COLOR_PEAK = plt.cm.Blues(0.90)
COLOR_MEAN = "#e08214"      # R_peak = 5 morphology at the constant-scenario flow (own hue, not an R_peak shade)
COLOR_BASE = "#762a83"      # R_peak = 5 morphology at the base flow 0.8 Qmean (own hue)
RPEAK = r"$R_{\mathrm{peak}}$"
NPEAKS = r"$n_{\mathrm{peaks}}$"
LAST_HOURS = 24

BED_VAR = "mesh2d_mor_bl"
HIS_Q_VAR = "cross_section_discharge"
# dynamic equilibrium from the his-file sediment budget (functions/dynamic_equilibrium.py)
CDRYB = 1600.0              # dry bed density [kg/m3] (.sed file): kg -> m3 of bed
EQ_SEA_KM, EQ_RIVER_KM = 20, 45   # sediment budget of the estuary between these sections
EQ_SMOOTH_YEARS = 10.0      # running mean of the per-tidal-cycle fluxes [morphological years]
EQ_TOL = 0.10               # equilibrium: |net export - river supply| < EQ_TOL x river supply
STEADY_FROM_YR = 200        # (c): dashed steady-state level = mean ratio from this morphological year on

MORFAC_FACTOR = 100         # 6 hydrodynamic years x 100 = 600 morphological years

# cross-sections of the detailed-hydro runs (thalweg depth, tidal range at km 20 and 45)
X_KM = np.arange(20, 46)
Y_RANGE_M = (5_000.0, 10_000.0)
N_Y = 500
WET_DEPTH_THRESHOLD_M = 0.1

DETREND_LAND_THRESHOLD = 6.0
CENTERLINE_XMIN, CENTERLINE_XMAX, CENTERLINE_Y = 20000, 45000, 7500
BED_CMAP = terrain_colormap()
BED_LIM = 5

# (e) net sediment transport over a tidal cycle
NET_TRANSPORT_RUN = MEAN_DETAILED_RUN   # R_peak = 5 final bed at the constant-scenario flow
NET_VARS = ["mesh2d_sxtot", "mesh2d_sytot", "mesh2d_ucx", "mesh2d_ucy"]
NET_WINDOW_HOURS = 24.0     # last 24 h ~ 2 M2 cycles, time-averaged to one cycle
NET_MIN_VELOCITY = 1e-4     # [m/s] below this no along-flow projection
# asymmetric colour limits [m2/s]: ebb (seaward, +) transport is ~30x the flood (-) transport,
# so each side gets its own range (~98th percentile of that side), white = 0
NET_VMIN, NET_VMAX = -3e-7, 1e-5
NET_TICKS = [-3e-7, 0, 5e-6, 1e-5]
# reversed cmocean balance (red-blue) (pink = flood / landward, green = ebb / seaward); its centre is off-white
# (slightly pink), so pin the midpoint (= 0 under the TwoSlopeNorm) to pure white, keeping balance's
# colours elsewhere
NET_CMAP_BASE = cmocean.cm.balance_r
_net_nodes = np.linspace(0, 1, 33)
NET_CMAP = LinearSegmentedColormap.from_list(
    "net_white",
    [(x, "white" if x == 0.5 else NET_CMAP_BASE(x)) for x in _net_nodes],
    N=257)   # odd N so that the central bin is exactly white

MAP_XLIM = (20_000, 45_000)
MAP_YLIM = (5_000, 10_000)
RANGE_BIN_KM = 0.5          # along-estuary bins of the width-averaged tidal range
RANGE_X_EDGES = np.arange(MAP_XLIM[0], MAP_XLIM[1] + 1, RANGE_BIN_KM * 1000)

# --- AGU figure sizing (figures must be 50-170 mm wide) ---
FIGURE_WIDTH_MM = 170       # AGU full-page width
FONT_SIZE = 8               # one size for all text: ticks, labels, titles, legend

# Layout in inches, so the panels fill the full width at the final print size
LEFT_MARGIN_IN = 0.45       # y tick labels + y-label
RIGHT_MARGIN_IN = 0.08      # small buffer (line panels)
CBAR_PAD_IN = 0.08          # map -> colorbar
CBAR_W_IN = 0.10
CBAR_LABEL_IN = 0.42        # colorbar tick labels + label
LINE_WSPACE_IN = 0.55       # gap between line panels (each has its own y-label)
LINE_PANEL_H_IN = 1.45
LEGEND_H_IN = 0.40          # shared legend above the line panels
LINE_XLABEL_IN = 0.45       # x tick labels + x-label below the line panels
MAP_HSPACE_IN = 0.06        # gap between stacked maps
MAP_XLABEL_IN = 0.36        # x tick labels + x-label below a map block
RANGE_GAP_IN = 0.10         # last map -> tidal-range panel (shared x axis)
RANGE_PANEL_H_IN = 1.10

DPI = 300

apply_agu_style(font_size=FONT_SIZE, title_delta=0)

# %% --- LOAD AND COMPUTE ------------------------------------------------------

# --- detailed-hydro runs (2 days on the end-of-run bed) ---
profile_args = dict(x_km=X_KM, y_range=Y_RANGE_M, n_y=N_Y, range_x_edges=RANGE_X_EDGES,
                    wet_threshold=WET_DEPTH_THRESHOLD_M)
prof_const = detailed_hydro_profiles(DETAILED_RUN, **profile_args)       # constant scenario, on its final bed
prof_mean = detailed_hydro_profiles(MEAN_DETAILED_RUN, **profile_args)   # peaky scenario, constant-scenario flow
prof_peak = detailed_hydro_profiles(PEAK_DETAILED_RUN, **profile_args)   # peaky scenario, peak flow

SCEN = {"constant": (DETAILED_RUN, prof_const, COLOR_CONST),
        f"{RPEAK} = 5, mean flow": (MEAN_DETAILED_RUN, prof_mean, COLOR_MEAN),
        f"{RPEAK} = 5, peak flow": (PEAK_DETAILED_RUN, prof_peak, COLOR_PEAK)}
# tidal range (f): the same scenarios plus the base flow, when that run is available
SCEN_RANGE = dict(SCEN)
if BASE_DETAILED_RUN is not None:
    SCEN_RANGE[f"{RPEAK} = 5, base flow"] = (BASE_DETAILED_RUN, detailed_hydro_profiles(BASE_DETAILED_RUN, **profile_args),
                                              COLOR_BASE)
else:
    print("WARNING: no dhr_05_Qr500_pm5_n1_baseflow* run with output found; (f) without the base-flow line")

q_series = {}   # (scenario, km) -> (hours since the start of the last LAST_HOURS, Q)
for sname, (rdir, _, _) in SCEN.items():
    t, q_by_km = read_his_sections(rdir / HIS_FILE, (20, 45), HIS_Q_VAR)
    m = last_hours_mask(t, LAST_HOURS)
    for km, q in q_by_km.items():
        q_series[(sname, km)] = ((t[m] - t[m][0]) / np.timedelta64(1, "h"), q[m])

# hydrograph of the variable scenario (one year) + constant level, at km45
t_h, q_h = read_his_sections(HYDRO_MORPH_RUN / HIS_FILE, [HYDROGRAPH_KM], HIS_Q_VAR)
q_h = q_h[HYDROGRAPH_KM]
m_h = t_h <= t_h[0] + np.timedelta64(int(YEAR_DAYS * 86400e9), "ns")
days_h, q_h = (t_h[m_h] - t_h[0]) / np.timedelta64(1, "D"), q_h[m_h]
yr_h = days_h / YEAR_DAYS                          # normalised time: fraction of the hydrological year
i_pk = int(np.nanargmax(q_h))
q_const = float(np.nanmean(read_his_sections(MORPH_RUN / HIS_FILE, [HYDROGRAPH_KM], HIS_Q_VAR)[1][HYDROGRAPH_KM]))
i_mn = int(np.nanargmin(np.abs(q_h - q_const)))   # moment with the constant-scenario flow
i_bs = int(np.nanargmin(np.abs(yr_h - BASE_DOT_YR)))   # a moment at base flow (0.8 Qmean)
print(f"Hydrograph km{HYDROGRAPH_KM}: peak {q_h[i_pk]:.0f} m3/s on day {days_h[i_pk]:.0f}; "
      f"constant run mean {q_const:.0f} m3/s")

# --- dynamic equilibrium of the constant scenario: net export (sea) = river supply per tidal cycle ---
eq = tidal_cycle_budget(MORPH_RUN / HIS_FILE, EQ_SEA_KM, EQ_RIVER_KM, MORFAC_FACTOR, CDRYB)
eq_yr, eq_supply, eq_export, eq_period = eq["morph_yr"], eq[EQ_RIVER_KM], eq[EQ_SEA_KM], eq["period_h"]
n_win = max(1, int(round(EQ_SMOOTH_YEARS * YEAR_DAYS / MORFAC_FACTOR * 24 / eq_period.mean())))
eq_supply_s, eq_export_s = running_mean(eq_supply, n_win), running_mean(eq_export, n_win)
T_EQ = equilibrium_time(eq_yr, eq_export_s / eq_supply_s, EQ_TOL)   # None: not reached by the end
late = eq_yr > eq_yr[-1] - 200
print(f"\nSediment budget km{EQ_SEA_KM}-{EQ_RIVER_KM}, constant run ({len(eq_yr)} tidal cycles of "
      f"{eq_period.mean():.2f} h, running mean {EQ_SMOOTH_YEARS:g} morph. yr = {n_win} cycles):")
print(f"  river supply {np.mean(eq_supply):.0f} m3/cycle, net export {np.mean(eq_export):.0f} m3/cycle; "
      f"export / supply: first 100 yr {np.mean(eq_export[eq_yr < 100]) / np.mean(eq_supply[eq_yr < 100]):.2f}, "
      f"last 200 yr {np.mean(eq_export[late]) / np.mean(eq_supply[late]):.2f}")
print(f"  net storage over the run: {np.sum(eq_supply - eq_export) * MORFAC_FACTOR:.3e} m3 of bed")
print(f"  dynamic equilibrium (|export - supply| < {EQ_TOL:.0%} of supply from then on): "
      + (f"reached after {T_EQ:.0f} morphological years" if T_EQ is not None else "NOT reached"))

# --- morphodynamic run of the constant scenario: check that the detailed run sits on its final bed ---
ds = sort_by_time(load_map_output(MORPH_RUN, [BED_VAR]))
times = np.asarray(ds.time.values).astype("datetime64[ns]")
print(f"Map times: {times[0]} -> {times[-1]} ({len(times)} outputs, "
      f"{(times[-1] - times[0]) / np.timedelta64(1, 'D') / YEAR_DAYS:.2f} hydrodynamic years = "
      f"{(times[-1] - times[0]) / np.timedelta64(1, 'D') * MORFAC_FACTOR / YEAR_DAYS:.0f} morphological years "
      f"at MorFac {MORFAC_FACTOR})")
_, sec_idx = section_face_index(*get_face_coords(ds), X_KM, Y_RANGE_M, N_Y)
bed_end = ds[BED_VAR].isel(time=-1).transpose(face_dim(ds, BED_VAR)).values[sec_idx]
ds.close()
print(f"Bed check (final morph bed vs constant-scenario detailed-run bed): max |diff| = "
      f"{np.nanmax(np.abs(bed_end - prof_const['bed_full'])):.3f} m")

# --- detrended final bed of the peaky scenario (pm5_n1) ---
ds_p = sort_by_time(load_map_output(HYDRO_MORPH_RUN, [BED_VAR]))
times_p = np.asarray(ds_p.time.values).astype("datetime64[ns]")
morph_years_p = (times_p[-1] - times_p[0]) / np.timedelta64(1, "D") * MORFAC_FACTOR / YEAR_DAYS
print(f"Peaky run map times: {times_p[0]} -> {times_p[-1]} ({len(times_p)} outputs, "
      f"{morph_years_p:.0f} morphological years)")
ref_p = centerline_reference(ds_p, BED_VAR, 0, xmin=CENTERLINE_XMIN, xmax=CENTERLINE_XMAX,
                             centerline_y=CENTERLINE_Y)
bed_final_p = ds_p[BED_VAR].isel(time=-1)
bed_final_p = bed_final_p.copy(data=np.where(bed_final_p.values > DETREND_LAND_THRESHOLD, np.nan,
                                             bed_final_p.values) - ref_p)

# --- net sediment transport over a tidal cycle on the final R_peak = 5 bed ---
ds_n = sort_by_time(load_map_output(NET_TRANSPORT_RUN, NET_VARS))
try:
    # the helper signs flood (landward, +x) positive; flip so that positive = seaward, as in (a)
    net_da, net_hours = net_along_flow_transport(ds_n, NET_WINDOW_HOURS, NET_MIN_VELOCITY)
    net_da = -net_da
finally:
    ds_n.close()
net_v = np.asarray(net_da.values)
print(f"Net transport ({NET_TRANSPORT_RUN.name}, {net_hours:.1f} h), 98th percentile per side: "
      f"ebb {np.nanpercentile(net_v[net_v > 0], 98):.2e} m2/s (colour limit {NET_VMAX:.0e}), "
      f"flood {np.nanpercentile(-net_v[net_v < 0], 98):.2e} m2/s (colour limit {-NET_VMIN:.0e})")

# --- numbers for the text ---
print("\nHydrodynamics of the final morphology (detailed run):")
for sname, (_, pr, _) in SCEN.items():
    for km in (20, 45):
        q = q_series[(sname, km)][1]
        i = int(np.where(X_KM == km)[0][0])
        print(f"  [{sname}] km{km}: Q mean {q.mean():.0f} m3/s, tidal amplitude "
              f"+/-{(q.max() - q.min()) / 2:.0f} m3/s, tidal range "
              f"{pr['wl_max'][i] - pr['wl_min'][i]:.2f} m, thalweg depth "
              f"{pr['depth_min'][i]:.1f}-{pr['depth_max'][i]:.1f} m")
for sname, (_, pr, _) in SCEN_RANGE.items():
    rx, r = pr["range_x_km"], pr["range_x"]
    print(f"  [{sname}] width-averaged tidal range: km 20-21 {np.nanmean(r[rx < 21]):.2f} m, "
          f"max {np.nanmax(r):.2f} m at km {rx[np.nanargmax(r)]:.1f}, km 44-45 {np.nanmean(r[rx > 44]):.2f} m")

# %% --- FIGURE LAYOUT (inches) -----------------------------------------------

fig_width_in = FIGURE_WIDTH_MM * MM_TO_IN
map_w = fig_width_in - LEFT_MARGIN_IN - CBAR_PAD_IN - CBAR_W_IN - CBAR_LABEL_IN
map_h = map_w * (MAP_YLIM[1] - MAP_YLIM[0]) / (MAP_XLIM[1] - MAP_XLIM[0])   # equal-aspect maps
line_w = (fig_width_in - LEFT_MARGIN_IN - RIGHT_MARGIN_IN - 2 * LINE_WSPACE_IN) / 3

y_line = LEGEND_H_IN                                        # top of each block, from the figure top
y_maps = y_line + LINE_PANEL_H_IN + LINE_XLABEL_IN
y_range = y_maps + 2 * map_h + MAP_HSPACE_IN + RANGE_GAP_IN
fig_height_in = y_range + RANGE_PANEL_H_IN + MAP_XLABEL_IN

fig = plt.figure(figsize=(fig_width_in, fig_height_in))

# %% --- (a-c) FORCING AND HYDRODYNAMICS OF THE FINAL MORPHOLOGY ---------------

# left to right: (a) hydrograph, (b) discharge of the detailed runs, (c) sediment budget
axf, axg, axh = (add_axes_inches(fig, LEFT_MARGIN_IN + i * (line_w + LINE_WSPACE_IN), y_line, line_w, LINE_PANEL_H_IN)
                 for i in range(3))

# (b) discharge at km20 (solid) and km45 (dashed), last 24 h of each detailed run
for sname, (_, _, c) in SCEN.items():
    for km, ls in ((20, "-"), (45, "--")):
        h, q = q_series[(sname, km)]
        axg.plot(h, q, color=c, ls=ls, lw=1.0)
axg.axhline(0, color="k", lw=0.5)
axg.set_xlabel("time [h]")
axg.set_ylabel("discharge [m$^3$/s]")
axg.set_xlim(0, LAST_HOURS)
axg.set_ylim(top=1.4 * axg.get_ylim()[1])   # room for the panel label above the flood peak
axg.xaxis.set_major_locator(MultipleLocator(6))
# direct labels for the two cross-sections (the shared legend only explains the scenario colours):
# sea bottom left, river top right, each with a leader line in its own line style pointing to its curves
_y0, _y1 = axg.get_ylim()
axg.set_ylim(_y0 - 0.15 * (_y1 - _y0), _y1)   # free band below the lowest flood trough for the sea label
_hh = np.linspace(0, LAST_HOURS, 481)
_q20 = np.array([np.interp(_hh, *q_series[(s, 20)]) for s in SCEN])
_q45 = np.array([np.interp(_hh, *q_series[(s, 45)]) for s in SCEN])
_left, _right = (_hh > 0.1 * LAST_HOURS) & (_hh < 0.5 * LAST_HOURS), (_hh > 0.5 * LAST_HOURS) & (_hh < 0.9 * LAST_HOURS)
# sea (km 20): the lowest tidal trough in the left half
_i20 = np.flatnonzero(_left)[np.argmin(_q20.min(axis=0)[_left])]
# river (km 45): the highest dashed line in the right half, where the solid km 20 lines leave the most room above it
_top45 = _q45.max(axis=0)
_room = np.where(_q20 > _top45, _q20 - _top45, np.inf).min(axis=0)
_room = np.minimum(_room, axg.get_ylim()[1] - _top45)
_i45 = np.flatnonzero(_right)[np.argmax(_room[_right])]
for label, xy, xytext, ha, va, ls in (
        ("sea (km 20)", (_hh[_i20], _q20[:, _i20].min()), (0.02, 0.04), "left", "bottom", "-"),
        ("river (km 45)", (_hh[_i45], _top45[_i45]), (0.985, 0.95), "right", "top", (0, (3, 1.5)))):
    axg.annotate(label, xy, xytext=xytext, textcoords="axes fraction", ha=ha, va=va,
                 arrowprops=dict(arrowstyle="-", color="k", lw=0.6, linestyle=ls, shrinkA=1, shrinkB=0))
panel_letter(axg, "b")

# (a) one-year hydrograph of the R_peak = 5 scenario, constant level, dots at mean and peak
#     (colours explained by the shared legend above the row)
axf.plot(yr_h, q_h, color=COLOR_PEAK, lw=1.0)
axf.axhline(q_const, color=COLOR_CONST, ls="--", lw=0.9)
axf.plot(yr_h[i_mn], q_h[i_mn], "o", color=COLOR_MEAN, mec="white", mew=0.5, ms=5, zorder=5)
axf.plot(yr_h[i_pk], q_h[i_pk], "o", color=COLOR_PEAK, mec="white", mew=0.5, ms=5, zorder=5)
if BASE_DETAILED_RUN is not None:
    axf.plot(yr_h[i_bs], q_h[i_bs], "o", color=COLOR_BASE, mec="white", mew=0.5, ms=5, zorder=5)
axf.set_xlabel("normalised time [t / year]")
axf.set_ylabel("river discharge (km 45) [m$^3$/s]")
axf.set_xlim(0, 1)
panel_letter(axf, "a")

# (c) sediment budget of the constant run: net export at km20 / river supply at km45 per
#     tidal cycle (running mean); the equilibrium itself is discussed in the text
eq_ratio = eq_export_s / eq_supply_s
axh.plot(eq_yr, eq_ratio, color=COLOR_CONST, lw=1.0)
# steady state: mean ratio from STEADY_FROM_YR on, dashed from there to the end of the run
steady_ratio = float(np.nanmean(eq_ratio[eq_yr >= STEADY_FROM_YR]))
print(f"  (c) steady-state net export / river supply (from {STEADY_FROM_YR} yr): {steady_ratio:.2f}")
axh.set_xlim(0, round(eq_yr[-1], -2))
axh.hlines(steady_ratio, STEADY_FROM_YR, axh.get_xlim()[1], colors=COLOR_CONST, linestyles="--", lw=0.8, zorder=3)
axh.set_xlabel("morphological time [yr]")
axh.set_ylabel("net export / river supply [–]")
axh.set_ylim(0, None)
axh.xaxis.set_major_locator(MultipleLocator(200))
panel_letter(axh, "c")

for ax in (axg, axf, axh):
    ax.grid(True, color="0.9", linewidth=0.5)

x_mid = (LEFT_MARGIN_IN + 0.5 * (fig_width_in - LEFT_MARGIN_IN - RIGHT_MARGIN_IN)) / fig_width_in
# R_peak = 5 entries carry the dot that marks their flow in the hydrograph (a)
fig.legend(handles=[Line2D([], [], color=c, lw=1.0, label=s,
                           marker=None if s == "constant" else "o", ms=4, mec="white", mew=0.5)
                    for s, (_, _, c) in SCEN_RANGE.items()],
           loc="upper center", bbox_to_anchor=(x_mid, 1 - 0.02 / fig_height_in), ncol=len(SCEN_RANGE),
           frameon=False, handlelength=1.5, handletextpad=0.4, columnspacing=0.9, borderaxespad=0)

# %% --- (d) BED LEVEL of the R_peak = 5 run at the end and (e) NET SEDIMENT TRANSPORT ---

scen_name = f"{RPEAK} = 5, {NPEAKS} = 1"
y_bed, y_net = y_maps, y_maps + map_h + MAP_HSPACE_IN

axb = add_axes_inches(fig, LEFT_MARGIN_IN, y_bed, map_w, map_h)
pc = bed_final_p.ugrid.plot(ax=axb, cmap=BED_CMAP, vmin=-BED_LIM, vmax=BED_LIM,
                            add_colorbar=False, edgecolors="none")
corner_label(axb, f"{scen_name} – after {morph_years_p:.0f} years")
format_map(axb, MAP_XLIM, MAP_YLIM, show_x=False)    # x axis labelled once, below the tidal-range panel (f)
panel_letter(axb, "d")

axn = add_axes_inches(fig, LEFT_MARGIN_IN, y_net, map_w, map_h)
pc_n = net_da.ugrid.plot(ax=axn, cmap=NET_CMAP, norm=TwoSlopeNorm(0.0, NET_VMIN, NET_VMAX),
                         add_colorbar=False, edgecolors="none")
corner_label(axn, f"{scen_name} – mean flow")
# positive (seaward) flow and transport direction: right to left
axn.annotate("", xy=(0.88, 0.72), xytext=(0.99, 0.72), xycoords="axes fraction",
             arrowprops=dict(arrowstyle="-|>", color="k", lw=0.75, mutation_scale=7))
axn.text(0.87, 0.72, "positive", transform=axn.transAxes, ha="right", va="center")
format_map(axn, MAP_XLIM, MAP_YLIM, show_x=False)
panel_letter(axn, "e")
axm = [axb, axn]

cb = fig.colorbar(pc, cax=add_axes_inches(fig, LEFT_MARGIN_IN + map_w + CBAR_PAD_IN, y_bed, CBAR_W_IN, map_h),
                  extend=colorbar_extend(pc))   # triangle where the data exceed the scale
cb.set_label("detrended bed\nlevel [m]")
cb_n = fig.colorbar(pc_n, cax=add_axes_inches(fig, LEFT_MARGIN_IN + map_w + CBAR_PAD_IN, y_net, CBAR_W_IN, map_h), ticks=NET_TICKS,
                    extend=colorbar_extend(pc_n))
cb_n.set_label("net transport [m$^2$/s]")
cb_n.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: "0" if v == 0 else f"{v:.0e}".replace("e-0", "e-")))

# %% --- (f) TIDAL RANGE along the estuary, final beds (same width / x axis as the maps) ---

axr = add_axes_inches(fig, LEFT_MARGIN_IN, y_range, map_w, RANGE_PANEL_H_IN)
for sname, (_, pr, c) in SCEN_RANGE.items():
    axr.plot(pr["range_x_km"], pr["range_x"], color=c, lw=1.0)
axr.set_xlim(MAP_XLIM[0] / 1000, MAP_XLIM[1] / 1000)
axr.set_ylim(0, 1.25 * max(np.nanmax(pr["range_x"]) for _, pr, _ in SCEN_RANGE.values()))   # room for the label
axr.xaxis.set_major_locator(MultipleLocator(5))
axr.yaxis.set_major_locator(MultipleLocator(1))
axr.set_xlabel("x [km]")
axr.set_ylabel("tidal range [m]")
axr.grid(True, color="0.9", linewidth=0.5)
panel_letter(axr, "f")
fig.align_ylabels([axf] + axm + [axr])

# %% --- SAVE -------------------------------------------------------------------

print(f"\nFigure size: {fig_width_in / MM_TO_IN:.0f} x {fig_height_in / MM_TO_IN:.0f} mm")
save_path = config.FIGURES_DIR / f"{Path(__file__).stem}.png"
fig.savefig(save_path, dpi=DPI, bbox_inches="tight", transparent=True)
fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight", transparent=True)
plt.show()
print(f"Saved: {save_path}")
ds_p.close()

# %%

