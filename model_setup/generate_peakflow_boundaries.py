"""
Delft3D-FM river boundary conditions of the peak-flow detailed-hydrodynamics runs
Author: Marloes Bonenkamp

Description:
    For every mean-flow detailed-hydro run of a variable-discharge scenario
    (<MODEL_INPUT_DIR>/Q<Q>/detailed-hydro-run/dhr_<id>_Qr<Q>_pm<R>_n<n>_mean, n > 0),
    creates the matching '*_peak' run in <repo>/model_runs/Q<Q>/detailed-hydro-run/:
        1. copies the mean run folder (mdu, grid, restart files, ...) without its river .bc files and
           cluster job scripts (submit*.sh)
        2. generates the four river .bc files with generate_river_discharges_fm_gaussian_phased,
           so that the first Gaussian peak is centred on FIRST_PEAK_DAY (day 1 -> 2031-01-02),
           i.e. inside the 2-day window of the detailed hydro run

    peak_ratio and n_peaks are parsed from the folder name; n_peaks sets the peak width (sigma).
    PEAK_SHAPE_OVERRIDES replaces these for single runs (dhr_05_Qr500_pm5_n1_peak, see there).
    The mean-flow runs themselves are the final restart of a scenario with the river .bc files
    of the constant scenario (see README). The original model input is only read.
"""

#%% Imports
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import config
from functions.bc_files import convert_csv_folder_to_bc
from functions.discharge_scenario_plots import plot_discharge_scenarios_first_year
from functions.river_hydrographs import generate_river_discharges_fm_gaussian_phased

#%% Configuration
DISCHARGES      = (250, 500, 1000)   # mean river discharges [m3/s]
nyears          = 7                  # length of the generated timeseries
duration_min    = 365.25 * 24 * 60 * nyears
time_step_rcel  = 1440               # 1 day [minutes]

START_DATE     = '2031-01-01 00:00:00'   # timeseries start date (= restart / StartDateTime)
FIRST_PEAK_DAY = 1                       # day-of-year (0-based) of the first peak: maximum on 2031-01-02
REF_DATE       = datetime(2001, 1, 1)    # RefDate of FlowFM.mdu

OVERWRITE = False   # True: regenerate existing *_peak folders in model_runs/

# Per-run settings that replace those parsed from the folder name.
# dhr_05_Qr500_pm5_n1_peak: the paper run used the river .bc files of an earlier test run
# (dhr_12_Qr500_pm5_n4_peakflow): R_peak = 5 but the narrower peak of n_peaks = 4, with peak
# centres not rounded to whole days. Same 2500 m3/s peak on 2031-01-02, but a faster falling
# limb (2178 instead of 2478 m3/s at the end of the 2-day run). Kept to reproduce the paper.
PEAK_SHAPE_OVERRIDES = {
    "dhr_05_Qr500_pm5_n1_peak": {"n_peaks": 4, "snap_centers_to_days": False},
}

# Grid of model/01_Qr500_pm1_n0 (same as generate_scenario_boundaries.py)
grid_info = {
    'nx': 99,
    'ny': 141,
    'river_cells': [(395, 72), (395, 71), (395, 70), (395, 69)],
}

MEAN_RUN_RE = re.compile(r"^dhr_\d{2}_Qr\d+_pm(\d+)_n(\d+)_mean$")

#%% Build the peak runs
for total_discharge in DISCHARGES:
    source_dir = config.MODEL_INPUT_DIR / f"Q{total_discharge}" / "detailed-hydro-run"
    output_dir = config.REPO_DIR / "model_runs" / f"Q{total_discharge}" / "detailed-hydro-run"
    csv_root = output_dir / "boundaryfiles_csv_peak"   # kept out of the run folders
    bc_prefix = f"Qr{total_discharge}_inflow_sinuous_Gaussian"
    if not source_dir.is_dir():
        print(f"Q = {total_discharge}: {source_dir} not found, skipped")
        continue

    scenario_csv_paths = {}
    for mean_dir in sorted(source_dir.iterdir()):
        match = MEAN_RUN_RE.match(mean_dir.name)
        if not mean_dir.is_dir() or match is None or int(match.group(2)) == 0:
            continue
        peak_ratio, n_peaks = int(match.group(1)), int(match.group(2))
        name = mean_dir.name[:-len("_mean")] + "_peak"
        peak_dir = output_dir / name

        if peak_dir.exists():
            if not OVERWRITE:
                print(f"  exists, skipped: {peak_dir}")
                continue
            shutil.rmtree(peak_dir)
        shutil.copytree(mean_dir, peak_dir, ignore=shutil.ignore_patterns(f"??_{bc_prefix}.bc", "submit*.sh"))

        params = {
            "total_discharge": total_discharge,
            "duration_min":    duration_min,
            "time_step":       time_step_rcel,
            "name":            name,
            "peak_ratio":      peak_ratio,
            "n_peaks":         n_peaks,
            "first_peak_day":  FIRST_PEAK_DAY,
        }
        params.update(PEAK_SHAPE_OVERRIDES.get(name, {}))
        boundary_dir = csv_root / name
        boundary_dir.mkdir(parents=True, exist_ok=True)
        generate_river_discharges_fm_gaussian_phased(grid_info=grid_info, params=params,
                                                     output_dir=str(boundary_dir), start_date_str=START_DATE)
        convert_csv_folder_to_bc(csv_dir=str(boundary_dir), output_prefix=bc_prefix,
                                 reference_date=REF_DATE, output_dir=str(peak_dir))

        scenario_csv_paths[name] = boundary_dir / "discharge_cumulative.csv"
        print(f"  peak run ready: {peak_dir}")

    if scenario_csv_paths:
        plot_discharge_scenarios_first_year(
            scenario_csv_paths, output_dir / "plots_river_bct",
            output_filename=f"discharge_phased_peak_Qr{total_discharge}.png",
        )
