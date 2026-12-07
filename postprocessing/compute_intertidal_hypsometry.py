"""Intertidal area and hypsometry of the final morphology, for Fig. 9.

For each mean-flow detailed-hydro run (Q = 250 / 500 / 1000 m3/s, scenarios 01, 06, 09, 10, 11):
1. Intertidal faces: wet (depth > WET_THRESHOLD) at some but not all map times in the last
   WINDOW_HOURS (~ one tidal cycle), between X_MIN and X_MAX.
2. Area-weighted hypsometric curve of those faces: bed level (final map time) sorted
   ascending against the cumulative area fraction Ai / Atot, with Atot the intertidal area
   of that run (so runs with different areas share the [0, 1] axis).

Writes to config.TABLES_DIR:
  intertidal_hypsometry_curves_long.csv   one row per face: discharge, label, pm, n,
                                          cum_area_frac, bed_level_m
  intertidal_hypsometry_area_summary.csv  one row per run: intertidal area [km2]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.hypsometry import classify_intertidal_mask, compute_intertidal_hypsometry
from functions.map_output import get_face_coords, load_map_output
from functions.run_folders import detailed_hydro_runs
from functions.time_windows import last_hours_mask

DISCHARGES = [250, 500, 1000]
RUN_IDS = {1, 6, 9, 10, 11}
MAP_VARS = ['mesh2d_waterdepth', 'mesh2d_flowelem_ba', 'mesh2d_mor_bl']
WET_THRESHOLD = 0.0001   # [m] Epshu in Delft3D-FM
WINDOW_HOURS = 12.0      # [h] ~ one tidal cycle, at the end of the run
X_MIN, X_MAX = 20000.0, 45000.0   # [m] estuary

summary_rows, curve_rows = [], []
for discharge in DISCHARGES:
    dhr_dir = config.MODEL_OUTPUT_DIR / f'Q{discharge}' / 'detailed-hydro-run'
    for folder, run_id, pm, n in detailed_hydro_runs(dhr_dir, discharge, RUN_IDS):
        label = f'Qr{discharge}_dhr{run_id:02d}_pm{pm}_n{n}'
        print(f'Processing: {folder.name}  ->  {label}')
        ds = load_map_output(folder, MAP_VARS)

        times = np.asarray(ds.time.values).astype('datetime64[ns]')
        window = last_hours_mask(times, WINDOW_HOURS)
        hours = (times[window][-1] - times[window][0]) / np.timedelta64(1, 'h')
        if hours < 11.0:
            print(f'    [WARNING] window is {hours:.1f}h -- shorter than one tidal cycle')

        face_x = ds['mesh2d_face_x'].values if 'mesh2d_face_x' in ds else get_face_coords(ds)[0]
        intertidal = classify_intertidal_mask(ds.isel(time=np.where(window)[0]), WET_THRESHOLD,
                                              X_MIN, X_MAX, face_x=np.asarray(face_x))
        area = ds['mesh2d_flowelem_ba']
        area = area.isel(time=0).values if 'time' in area.dims else area.values
        elev, frac, total_m2 = compute_intertidal_hypsometry(
            ds['mesh2d_mor_bl'].isel(time=-1).values, area, intertidal)
        ds.close()
        if elev.size == 0:
            print(f'    [SKIP] no intertidal faces for {label}')
            continue

        print(f'    Intertidal area = {total_m2 / 1e6:.4f} km2  '
              f'({elev.size} faces, elev range {elev[0]:.2f} to {elev[-1]:.2f} m)')
        summary_rows.append({'discharge': discharge, 'label': label, 'run_id': run_id,
                             'pm': pm, 'n': n, 'intertidal_area_km2': total_m2 / 1e6})
        curve_rows.append(pd.DataFrame({'discharge': discharge, 'label': label, 'pm': pm, 'n': n,
                                        'cum_area_frac': frac, 'bed_level_m': elev}))

for name, df in [('intertidal_hypsometry_area_summary.csv', pd.DataFrame(summary_rows)),
                 ('intertidal_hypsometry_curves_long.csv', pd.concat(curve_rows, ignore_index=True))]:
    df.to_csv(config.TABLES_DIR / name, index=False)
    print(f'Saved: {config.TABLES_DIR / name}')
