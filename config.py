"""Paths shared by all scripts.

The model output (~TBs) is not part of this repository. Point the paths below to your copy,
in one of three ways (the first one found wins):
  1. an environment variable of the same name, e.g. MODEL_OUTPUT_DIR;
  2. a file config_local.py next to this one (git-ignored), with a dict
         LOCAL_PATHS = {"MODEL_OUTPUT_DIR": r"D:\\my_runs\\Model_Output", ...};
  3. the placeholder defaults below.
"""
import os
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent

try:
    from config_local import LOCAL_PATHS   # personal paths, not in the repository
except ImportError:
    LOCAL_PATHS = {}


def _path_from_env(name, default):
    """Environment variable, else config_local.LOCAL_PATHS, else default (unset or empty -> next)."""
    return Path(os.environ.get(name) or LOCAL_PATHS.get(name) or default)


# Delft3D-FM output of the 24 scenario runs: Q<Q>/<scenario>.<job id>/output/,
# Q<Q>/detailed-hydro-run/ and Q500_MORFAC/ (MorFac sensitivity runs)
MODEL_OUTPUT_DIR = _path_from_env("MODEL_OUTPUT_DIR", "path/to/Model_Output")

# Model input of the scenario runs (only the discharge time series in
# Q<Q>/<scenario>/boundaryfiles_csv/ are read); model_setup/ writes the same layout to REPO_DIR/model_runs
MODEL_INPUT_DIR = _path_from_env("MODEL_INPUT_DIR", "path/to/Model_Input")

# Autogenic-variability runs: constant discharge, three noisy initial beds (Fig. S2)
AUTOGENIC_OUTPUT_DIR = _path_from_env("AUTOGENIC_OUTPUT_DIR", "path/to/Autogenic_Model_Output/Q500")

# WBMsed daily discharge of the world's estuaries (Nienhuis et al., 2020 extraction)
WBMSED_DIR = _path_from_env("WBMSED_DIR", "path/to/WBMsed_data")

# Everything the scripts write: post-processed tables, figures and small caches
# (default results/ in the repository, which is git-ignored)
RESULTS_DIR = _path_from_env("RESULTS_DIR", REPO_DIR / "results")
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
CACHE_DIR = RESULTS_DIR / "cache"

for _d in (TABLES_DIR, FIGURES_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
