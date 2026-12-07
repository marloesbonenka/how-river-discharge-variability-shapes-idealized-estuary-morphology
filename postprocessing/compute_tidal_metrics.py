"""Tidal intrusion limit and tidal prism of the final morphology, for Fig. 10.

For each mean-flow detailed-hydro run (Q = 250 / 500 / 1000 m3/s, scenarios 01, 06, 09, 10, 11):
  tidal intrusion limit  map output, last LTI_DAYS: per time step the cross-sectional mean
                         along-estuary velocity per LTI_BIN_WIDTH bin; the intrusion limit is
                         the landward end of flood flow (> LTI_THRESHOLD, + = landward); its
                         maximum over the window is reported.
  tidal prism            his output, last PRISM_DAYS: discharge through the mouth (km 20) minus
                         the river discharge (km 44), see functions/tidal_metrics.py.

Writes to config.TABLES_DIR: LTI_summary.csv and tidal_prism_summary.csv (one row per run).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.his_output import his_paths
from functions.map_output import load_map_output
from functions.run_folders import detailed_hydro_runs
from functions.tidal_metrics import flood_front, mean_velocity_matrix, mouth_discharge_signal, tidal_prism
from functions.time_windows import last_days_window

DISCHARGES = [250, 500, 1000]
RUN_IDS = {1, 6, 9, 10, 11}

LTI_VAR = 'mesh2d_ucx'
LTI_THRESHOLD = 0.00001   # [m/s]
LTI_DAYS = 1
LTI_BIN_WIDTH = 100       # [m]
LTI_X_MIN, LTI_X_MAX = 19000, 45000   # [m]

PRISM_DAYS = 1
MOUTH_KEYWORDS = ['km20', 'mouth']
RIVER_KEYWORDS = ['km44', 'upstream']

x_edges = np.arange(LTI_X_MIN, LTI_X_MAX + LTI_BIN_WIDTH, LTI_BIN_WIDTH)
x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])

lti_rows, prism_rows = [], []
for discharge in DISCHARGES:
    dhr_dir = config.MODEL_OUTPUT_DIR / f'Q{discharge}' / 'detailed-hydro-run'
    for folder, run_id, pm, n in detailed_hydro_runs(dhr_dir, discharge, RUN_IDS):
        label = f'Qr{discharge}_dhr{run_id:02d}_pm{pm}_n{n}'
        run = {'label': label, 'discharge': discharge, 'run_id': run_id, 'pm': pm, 'n': n}
        print(f'Processing: {folder.name}  ->  {label}')

        ds = load_map_output(folder, [LTI_VAR])
        t_start, t_end = last_days_window(ds.time.values, LTI_DAYS)
        ds_window = ds.sel(time=slice(t_start, t_end))
        ubar = mean_velocity_matrix(ds_window, ds_window.grid.face_coordinates[:, 0], LTI_VAR, x_edges)
        ds.close()
        fronts = np.array([flood_front(profile, x_centers, LTI_THRESHOLD) for profile in ubar])
        if np.all(np.isnan(fronts)):
            print('    No flood flow found -- check LTI_THRESHOLD.')
        else:
            lti_max = float(np.nanmax(fronts))
            print(f'    LTI_max = {lti_max:.0f} m  ({lti_max / 1000:.2f} km)')
            lti_rows.append({**run, 'LTI_instant_max_m': lti_max, 'LTI_instant_max_km': lti_max / 1000})

        time_s, signal = mouth_discharge_signal(his_paths(folder), PRISM_DAYS, MOUTH_KEYWORDS, RIVER_KEYWORDS)
        prism_mm3 = tidal_prism(time_s, signal) / 1e6
        print(f'    Tidal prism = {prism_mm3:.3f} Mm³')
        prism_rows.append({**run, 'prism_Mm3': prism_mm3})

for name, rows in [('LTI_summary.csv', lti_rows), ('tidal_prism_summary.csv', prism_rows)]:
    pd.DataFrame(rows).to_csv(config.TABLES_DIR / name, index=False)
    print(f'Saved: {config.TABLES_DIR / name}')
