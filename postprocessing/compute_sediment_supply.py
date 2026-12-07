"""River sediment supply of the Q = 500 m3/s scenarios, for Fig. 8.

The supply is the cumulative bed-load transport through the most landward cross-section
(km 44, nearest to RIVER_KM) at the end of each 600-year morphodynamic run, read from the
his output (cumulative, includes MorFac).

Writes config.TABLES_DIR / endvalues_km45_bedload_Q500.csv, one row per scenario:
scenario_number, run_folder, peak_ratio, n_peaks, km_actual, final_value_kg.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.his_output import his_paths, load_cross_section_series
from functions.run_folders import parse_pm_n, scenario_runs

DISCHARGE = 500
RIVER_KM = 45
SED_VAR = "cross_section_bedload_sediment_transport"

run_dir = config.MODEL_OUTPUT_DIR / f"Q{DISCHARGE}"
rows = []
for folder in scenario_runs(run_dir):
    scenario_number, run_id = folder.name.split("_", 1)
    cache_file = run_dir / "cached_data" / f"hisoutput_{int(scenario_number)}_{run_id}.nc"
    km, _, transport = load_cross_section_series(his_paths(folder), SED_VAR, cache_file)

    i = int(np.argmin(np.abs(km - RIVER_KM)))
    pm, n = parse_pm_n(folder.name)
    rows.append({"scenario_number": str(int(scenario_number)), "run_folder": folder.name,
                 "peak_ratio": float(pm), "n_peaks": n, "km_actual": float(km[i]),
                 "final_value_kg": float(transport[-1, i])})
    print(f"{folder.name}: km target={RIVER_KM}, km actual={km[i]:.2f}, final value={transport[-1, i]:.3e}")

csv_path = config.TABLES_DIR / f"endvalues_km{RIVER_KM}_bedload_Q{DISCHARGE}.csv"
pd.DataFrame(rows).to_csv(csv_path, index=False)
print(f"Saved: {csv_path}")
