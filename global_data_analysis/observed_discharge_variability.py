"""Daily river discharge of natural estuaries from WBMsed, and their discharge variability.

Extracts the daily discharge (and sediment load) time series 1980-2010 at the river mouth of
each estuary in estuary_coords from the WBMsed output of Nienhuis et al. (2020), with the basin
area scaling of their MATLAB get_Qriver_timeseries. The extracted series are cached in
config.WBMSED_DIR / estuary_timeseries_cache.xlsx, which figures/fig02_discharge_scenarios.py
reads. Then computes R_peak (mean annual maximum / mean discharge) per estuary and plots the
time series, the river-mouth locations and the annual maxima (supporting plots, written to
config.RESULTS_DIR / observed_discharge).
"""

#%% --- IMPORTS ---
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.discharge_variability import analyze_discharge_metrics_annualmax, visualize_discharge_metrics_annualmax
from functions.plotting import apply_agu_style
from functions.wbmsed_io import load_data
from functions.wbmsed_timeseries import (
    extract_discharge_timeseries,
    plot_annual_max_peaks,
    plot_estuary_timeseries,
    validate_estuary_location,
)

#%% --- SETTINGS ---
COLOR_DISCHARGE   = '#363732'    # discharge time series line (+ mean-Q dashed line)
COLOR_SEDIMENT    = 'tab:green'  # sediment time series line
COLOR_MOVING_AVG  = 'tab:blue'   # moving average line
COLOR_ANNUAL_MAX  = '#BE5A38'    # annual-max dots + mean-annual-max dashed line

apply_agu_style(font_size=8)
plt.rcParams.update({'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})

INPUT_DIR = config.WBMSED_DIR
FIG_DIR = config.RESULTS_DIR / "observed_discharge"

MAT_FILE          = "qs_timeseries_Nienhuis2020.mat"
TIF_FILE          = r"Nienhuis2020_Scripts\bqart_a.tif"          # relative to INPUT_DIR; set None to skip
GLOBAL_DELTA_FILE = r"Nienhuis2020_Scripts\GlobalDeltaData.mat"  # relative to INPUT_DIR; set None to skip

SAVE_FIG  = True
SAVE_DATA = True

FIG_DIR.mkdir(parents=True, exist_ok=True)

mat_file_path      = INPUT_DIR / MAT_FILE
tif_path           = INPUT_DIR / TIF_FILE          if TIF_FILE          else None
global_delta_path  = INPUT_DIR / GLOBAL_DELTA_FILE if GLOBAL_DELTA_FILE else None
CACHE_FILE         = INPUT_DIR / "estuary_timeseries_cache.xlsx"

window_ma = 30  # Window size for moving average (in days)

#%% --- ESTUARY COORDINATES ---
# Format: 'Name': (lat, lon)
# Basin area will be looked up automatically from GlobalDeltaData.mat.
# If you want to override basin area manually for a specific estuary,
# use: 'Name': (lat, lon, basin_area_km2)
estuary_coords = {
    # 'Mississippi': (29.15, -89.25),  # USA, for validation
    # 'Amazon': (-0.1, -50.4),         # Brazil, for validation

    'Chao Phraya': (13.55, 100.59),         #Thailand
    'Colorado (MX)': (31.83, -114.82),      #Mexico
    'Cacipore': (3.6, -51.2),               #French Guiana
    'Cromary Firth': (57.69, -4.02),        #UK
    'Demerara': (6.79, -58.18),             #Guyana
    'Firth of Tay': (56.45, -2.83),         #UK
    'Fly': (-8.62, 143.70),                 #Papua New Guinea
    'Gironde': (45.58, -1.05),              #France
    'Guayas': (-2.55, -79.88),              #Ecuador
    'Humber': (53.62, -0.11),               #UK
    'Kumbe': (-8.36, 140.23),               #Indonesia
    'Ord': (-15.5, 128.35),                 #Australia
    'Purna': (20.91, 72.78),                #India
    'Sokyosen': (36.9, 126.9),              #South Korea 
    'Sungai Merauke': (-8.47, 140.35),      #Indonesia
    'Suriname': (5.84, -55.11),             #Suriname
    'Taeryong': (39.63, 125.48),            #North Korea
    'Tapi': (21.15, 72.75),                 #India
    'Yangon': (16.52, 96.29),               #Myanmar
    # 'Bian': (-8.10, 139.97),                #Indonesia   
    # 'Western Scheldt': (51.42, 3.57),       #Netherlands

    # #Excluded                                                         because:
    # 'Eel': (40.63, -124.31),                #USA                      - River-dominated
    # 'Klamath': (41.54, -124.08),            #USA                      - River-dominated
    # 'Thames': (51.5, 0.6),                  #UK                       - Too tide-dominated
    # 'Columbia': (46.25, -124.05),           #USA                      - Reason unclear
    # 'Rio de la Plata': (-35.00, -56.00),    #Argentina/Uruguay        - Reason unclear
    # 'Mengha (Ganges-Brahmaputra)': (21.47, 91.06), #Bangladesh        - Reason unclear
}

#%% --- LOAD DATA (with caching) ---

if CACHE_FILE.exists():
    print("Cache found. Loading extracted estuary time series from cache...")
    cache_xl = pd.read_excel(CACHE_FILE, sheet_name=None, index_col=0, parse_dates=True)

    estuary_discharge_data = {name: cache_xl[f'Q_{name[:28]}'].squeeze().values
                               for name in estuary_coords if f'Q_{name[:28]}' in cache_xl}
    estuary_sed_data       = {name: cache_xl[f'S_{name[:28]}'].squeeze().values
                               for name in estuary_coords if f'S_{name[:28]}' in cache_xl}

    first_sheet    = next(iter(cache_xl.values()))
    datetimes      = first_sheet.index.tolist()

    rm_df = cache_xl.get('rm_coords')
    estuary_rm_coords = ({row.Index: (row.rm_lon, row.rm_lat) for row in rm_df.itertuples()}
                         if rm_df is not None else {})

    fac_df = cache_xl.get('scaling_factors')
    estuary_scaling_factors = ({row.Index: row.fac for row in fac_df.itertuples()}
                                if fac_df is not None else {name: 1.0 for name in estuary_coords})

    print(f"Loaded {len(estuary_discharge_data)} estuaries from cache.")

else:
    print("No cache found. Loading full .mat file...")
    data = load_data(mat_file_path, tif_path=tif_path, global_delta_path=global_delta_path)

    rm_lat           = data['rm_lat']
    rm_lon           = data['rm_lon']
    lat_grid         = data['lat_grid']
    lon_grid         = data['lon_grid']
    discharge_series = data['discharge_series']
    sed_series       = data['sed_series']
    datetimes        = data['datetimes']

    gd_rm_lon         = data.get('gd_rm_lon')
    gd_rm_lat         = data.get('gd_rm_lat')
    gd_basin_area     = data.get('gd_basin_area')
    basin_area_raster = data.get('basin_area_raster')

    print("\nExtracting discharge time series with basin area correction...")
    estuary_discharge_data, estuary_rm_coords, estuary_sed_data, estuary_scaling_factors = \
        extract_discharge_timeseries(
            estuary_coords, rm_lon, rm_lat, discharge_series, sed_series,
            gd_rm_lon=gd_rm_lon, gd_rm_lat=gd_rm_lat, gd_basin_area=gd_basin_area,
            basin_area_raster=basin_area_raster, lat_grid=lat_grid, lon_grid=lon_grid
        )

    # --- Save cache ---
    print("\nSaving extracted time series to cache...")
    with pd.ExcelWriter(CACHE_FILE, engine='openpyxl') as writer:
        for estuary in estuary_coords:
            pd.DataFrame(
                estuary_discharge_data[estuary],
                index=datetimes,
                columns=['discharge_m3s']
            ).to_excel(writer, sheet_name=f'Q_{estuary[:28]}')

            pd.DataFrame(
                estuary_sed_data[estuary],
                index=datetimes,
                columns=['sediment_kgs']
            ).to_excel(writer, sheet_name=f'S_{estuary[:28]}')

        pd.DataFrame.from_dict(
            estuary_rm_coords, orient='index', columns=['rm_lon', 'rm_lat']
        ).to_excel(writer, sheet_name='rm_coords')

        pd.DataFrame.from_dict(
            estuary_scaling_factors, orient='index', columns=['fac']
        ).to_excel(writer, sheet_name='scaling_factors')

    print(f"Cache saved to {CACHE_FILE}")

#%% --- PROCESS EACH ESTUARY ---

mean_discharge_values         = {}
mean_sediment_values          = {}
estuary_discharge_moving_average = {}

# Assign a unique color to each estuary using a colormap
colormap = plt.get_cmap('tab20')
estuary_list = list(estuary_coords.keys())
estuary_colors = {est: colormap(i % colormap.N) for i, est in enumerate(estuary_list)}

for estuary in estuary_coords:
    print(f"\nProcessing: {estuary}")

    fac = estuary_scaling_factors.get(estuary, 1.0)

    mean_discharge, mean_sediment, discharge_moving_average = plot_estuary_timeseries(
        estuary,
        estuary_discharge_data[estuary],
        estuary_sed_data[estuary],
        datetimes,
        SAVE_FIG,
        FIG_DIR,
        scaling_factor=fac,
        window_ma=window_ma,
        color_discharge=COLOR_DISCHARGE,
        color_sediment=COLOR_SEDIMENT,
        color_moving_avg=COLOR_MOVING_AVG,
    )
    mean_discharge_values[estuary]            = mean_discharge
    mean_sediment_values[estuary]             = mean_sediment
    estuary_discharge_moving_average[estuary] = discharge_moving_average

    validate_estuary_location(
        estuary,
        estuary_coords[estuary],
        estuary_rm_coords[estuary],
        SAVE_FIG,
        FIG_DIR
    )
#%%
print("\n--- SCALING FACTOR DIAGNOSTIC ---")
for estuary, fac in estuary_scaling_factors.items():
    mean_raw = np.mean(estuary_discharge_data[estuary])
    print(f"  {estuary}: fac={fac:.6f}, mean_discharge={mean_raw:.4f} m³/s")

#%% --- SAVE MEAN VALUES ---

mean_df = pd.DataFrame.from_dict(
    mean_discharge_values, orient='index', columns=['Mean River Discharge [m3/s]'])
mean_df.index.name = 'Estuary'

mean_sediment_df = pd.DataFrame.from_dict(
    mean_sediment_values, orient='index', columns=['Mean Sediment Load [kg/s]'])
mean_sediment_df.index.name = 'Estuary'

if SAVE_DATA:
    discharge_path  = FIG_DIR / '01_River_discharge_Qriver_per_estuary'
    sediment_path   = FIG_DIR / '02_Sediment_load_per_estuary'
    moving_avg_path = FIG_DIR / '05_Moving_Average_Discharge'
    for p in [discharge_path, sediment_path, moving_avg_path]:
        p.mkdir(parents=True, exist_ok=True)

    mean_df.to_excel(discharge_path / 'mean_river_discharges.xlsx')
    mean_sediment_df.to_excel(sediment_path / 'mean_sediment_loads.xlsx')

    for estuary, moving_avg in estuary_discharge_moving_average.items():
        moving_avg.to_excel(moving_avg_path / f'moving_average_{estuary}.xlsx')

#%% --- METRICS ---

# --- Method 2 (new): mean annual maximum / mean discharge (R_peak) ---
# Consistent with model parameterization where peak_ratio = Q_peak / Q_mean
metrics_output_dir = FIG_DIR / "04_Metrics_per_estuary"
metrics_output_dir.mkdir(parents=True, exist_ok=True)

df_metrics_annualmax = analyze_discharge_metrics_annualmax(estuary_discharge_data, datetimes)
print("\n--- R_peak (mean annual max / mean) per estuary ---")
print(df_metrics_annualmax[['Estuary', 'Mean', 'CV', 'R_peak (Qmax_annual/Mean)']].to_string(index=False))

visualize_discharge_metrics_annualmax(df_metrics_annualmax, metrics_output_dir)

if SAVE_DATA:
    df_metrics_annualmax.to_excel(
        FIG_DIR / 'fluvial_sediment_flux_Qriver_metrics_annualmax.xlsx', index=False)

#%% --- ANNUAL MAX PEAK VISUALISATION ---
for estuary in estuary_coords:
    plot_annual_max_peaks(
        estuary,
        estuary_discharge_data[estuary],
        datetimes,
        savefig=SAVE_FIG,
        output_dir=FIG_DIR,
        color_discharge=COLOR_DISCHARGE,
        color_annual_max=COLOR_ANNUAL_MAX,
    )

# %%
