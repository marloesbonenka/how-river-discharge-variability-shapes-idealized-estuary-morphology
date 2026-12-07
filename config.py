"""Paths shared by all scripts.

The model output (~TBs) is not part of this repository. Point the paths below to your copy,
either by editing the defaults or by setting the environment variables of the same name.
"""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent


def _path_from_env(name, default):
    return Path(os.environ.get(name) or default)   # unset or empty -> default


# Delft3D-FM output of the 24 scenario runs: Q<Q>/<scenario>.<job id>/output/,
# Q<Q>/detailed-hydro-run/ and Q500_MORFAC/ (MorFac sensitivity runs)
MODEL_OUTPUT_DIR = _path_from_env(
    "MODEL_OUTPUT_DIR",
    r"U:\PhDNaturalRhythmEstuaries\Models\2_RiverDischargeVariability_domain45x15_Gaussian\Model_Output")

# Model input of the scenario runs (only the discharge time series in
# Q<Q>/<scenario>/boundaryfiles_csv/ are read); model_setup/ writes the same layout to REPO_DIR/model_runs
MODEL_INPUT_DIR = _path_from_env(
    "MODEL_INPUT_DIR",
    r"U:\PhDNaturalRhythmEstuaries\Models\2_RiverDischargeVariability_domain45x15_Gaussian\Model_Input")

# Autogenic-variability runs: constant discharge, three noisy initial beds (Fig. S2)
AUTOGENIC_OUTPUT_DIR = _path_from_env(
    "AUTOGENIC_OUTPUT_DIR",
    r"U:\PhDNaturalRhythmEstuaries\Models\1_RiverDischargeVariability_domain45x15\Model_Output\Q500\0_Noise_Q500")

# WBMsed daily discharge of the world's estuaries (Nienhuis et al., 2020 extraction)
WBMSED_DIR = _path_from_env(
    "WBMSED_DIR", r"U:\PhDNaturalRhythmEstuaries\Data\01_Discharge_variability_WBMsed")

# Everything the scripts write: post-processed tables, figures and small caches
RESULTS_DIR = _path_from_env("RESULTS_DIR", REPO_DIR / "results")
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = RESULTS_DIR / "cache"

for _d in (TABLES_DIR, FIGURES_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
