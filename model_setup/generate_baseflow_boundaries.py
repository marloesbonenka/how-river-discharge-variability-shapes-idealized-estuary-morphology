"""
Delft3D-FM river boundary conditions of the base-flow detailed-hydrodynamics run
Author: Marloes Bonenkamp

Description:
    For each mean-flow detailed-hydro run in MEAN_RUNS
    (<MODEL_INPUT_DIR>/Q<Q>/detailed-hydro-run/<name>_mean), creates the matching '*_baseflow'
    run in <repo>/model_runs/Q<Q>/detailed-hydro-run/:
        1. copies the mean run folder (mdu, grid, restart files, ...) without its river .bc files and
           cluster job scripts (submit*.sh)
        2. generates the four river .bc files with a CONSTANT discharge equal to the base flow of
           the Gaussian scenarios, Q_base = Q_BASE_FRACTION * Qmean (the flow during most of the
           year), via generate_river_discharges_fm_gaussian_phased with n_peaks = 0

    Same final morphology and restart as the mean/peak runs; only the river discharge differs.
    Used for the tidal range at base flow in Fig. 3f (figures/fig03_morphology_overview.py).
    The original model input is only read.
"""

#%% Imports
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.bc_files import convert_csv_folder_to_bc
from functions.river_hydrographs import generate_river_discharges_fm_gaussian_phased

#%% Configuration
total_discharge = 500          # mean river discharge [m3/s]
Q_BASE_FRACTION = 0.8          # base flow / mean flow (default of the Gaussian generator)
Q_base          = Q_BASE_FRACTION * total_discharge
nyears          = 7            # length of the generated timeseries (as the peak runs)
duration_min    = 365.25 * 24 * 60 * nyears
time_step_rcel  = 1440         # 1 day [minutes]

START_DATE = '2031-01-01 00:00:00'   # timeseries start date (= restart / StartDateTime)
REF_DATE   = datetime(2001, 1, 1)    # RefDate of FlowFM.mdu

MEAN_RUNS = ["dhr_05_Qr500_pm5_n1_mean"]   # mean-flow runs to derive a base-flow run from

OVERWRITE = False              # True: regenerate existing *_baseflow folders in model_runs/

# Grid of model/01_Qr500_pm1_n0 (same as generate_scenario_boundaries.py)
grid_info = {
    'nx': 99,
    'ny': 141,
    'river_cells': [(395, 72), (395, 71), (395, 70), (395, 69)],
}

source_dir = config.MODEL_INPUT_DIR / f"Q{total_discharge}" / "detailed-hydro-run"
output_dir = config.REPO_DIR / "model_runs" / f"Q{total_discharge}" / "detailed-hydro-run"
csv_root   = output_dir / "boundaryfiles_csv_baseflow"   # kept out of the run folders
bc_prefix  = f"Qr{total_discharge}_inflow_sinuous_Gaussian"

#%% Build the base-flow runs
for mean_name in MEAN_RUNS:
    mean_dir = source_dir / mean_name
    if not mean_name.endswith("_mean") or not mean_dir.is_dir():
        print(f"Skipping {mean_name}: not an existing '*_mean' folder in {source_dir}")
        continue

    run_name = mean_name[:-len("_mean")] + "_baseflow"
    run_dir = output_dir / run_name
    if run_dir.exists():
        if not OVERWRITE:
            print(f"{run_name} already exists, skipping (set OVERWRITE = True to redo)")
            continue
        shutil.rmtree(run_dir)
    shutil.copytree(mean_dir, run_dir, ignore=shutil.ignore_patterns(f"??_{bc_prefix}.bc", "submit*.sh"))

    # constant Q_base (n_peaks = 0 -> flat hydrograph)
    params = {
        "total_discharge": Q_base,
        "duration_min":    duration_min,
        "time_step":       time_step_rcel,
        "name":            run_name,
        "peak_ratio":      1,
        "n_peaks":         0,
    }
    boundary_dir = csv_root / run_name
    boundary_dir.mkdir(parents=True, exist_ok=True)
    generate_river_discharges_fm_gaussian_phased(grid_info=grid_info, params=params,
                                                 output_dir=str(boundary_dir), start_date_str=START_DATE)
    convert_csv_folder_to_bc(csv_dir=str(boundary_dir), output_prefix=bc_prefix,
                             reference_date=REF_DATE, output_dir=str(run_dir))

    print(f"Base-flow run ready ({Q_base:g} m3/s = {Q_BASE_FRACTION:g} Qmean): {run_dir}")
