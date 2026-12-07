"""Finding the run folders of the scenarios and the output files in them.

Folder names (job id = SLURM job id appended by the run script):
  morphodynamic run    <NN>_Qr<Q>_pm<R_peak>_n<n_peaks>.<job id>       e.g. 05_Qr500_pm5_n1.9517572
  MorFac run           <MorFac>_MF_Qr500_pm5_n4[.<job id>]               e.g. 100_MF_Qr500_pm5_n4
  detailed-hydro run   dhr_<NN>_Qr<Q>_pm<R_peak>_n<n_peaks>[_<flow>].<job id>
  autogenic run        1_Q500_noisy<seed>[_rst].<job id>

A run that hit the wall-time limit was moved to <parent>/timed-out and continued from its
restart file in a new folder with '_rst' appended to the name; see run_parts().
"""
import re
from pathlib import Path

PM_N_RE = re.compile(r'_pm(\d+)_n(\d+)')
DETAILED_HYDRO_RE = re.compile(r'^dhr_(\d{2})_Qr(\d+)_pm(\d+)_n(\d+)(?:_mean)?\.\d+$')
HIS_FILE = Path('output') / 'FlowFM_0000_his.nc'


def parse_pm_n(name):
    """(R_peak, n_peaks) as ints from a name containing '_pm<R>_n<n>', else (None, None)."""
    m = PM_N_RE.search(name)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def leading_number(name):
    """Leading integer of a run folder name: scenario number or MorFac."""
    return int(name.split('_')[0])


def scenario_runs(directory):
    """Run folders in `directory` (names starting with a digit), sorted by leading number."""
    folders = [f for f in Path(directory).iterdir() if f.is_dir() and f.name[0].isdigit()]
    return sorted(folders, key=lambda f: leading_number(f.name))


def find_scenario_run(directory, pm, n):
    """The run folder in `directory` with R_peak = pm and n_peaks = n."""
    for folder in scenario_runs(directory):
        if parse_pm_n(folder.name) == (pm, n):
            return folder
    raise FileNotFoundError(f"No run with pm={pm}, n={n} in {directory}")


def detailed_hydro_runs(directory, discharge, run_ids=None):
    """Mean-flow detailed-hydro runs in `directory` as (folder, run_id, pm, n), sorted by name.

    run_ids : optional set of scenario numbers to keep.
    """
    runs = []
    for folder in sorted(Path(directory).iterdir()):
        m = DETAILED_HYDRO_RE.match(folder.name)
        if not folder.is_dir() or not m:
            continue
        run_id, q, pm, n = (int(g) for g in m.groups())
        if q == discharge and (run_ids is None or run_id in run_ids):
            runs.append((folder, run_id, pm, n))
    return runs


def run_name(folder_name):
    """Folder name without the job id and the '_rst' (restart) suffix."""
    return re.sub(r'(_rst)?\.\d+$', '', folder_name)


def run_parts(run_dir):
    """Folders holding consecutive parts of one simulation, oldest first: the timed-out
    part(s) in <parent>/timed-out with the same run name, then run_dir itself."""
    run_dir = Path(run_dir)
    timed_out_dir = run_dir.parent / 'timed-out'
    parts = []
    if timed_out_dir.is_dir():
        parts = sorted(p for p in timed_out_dir.iterdir()
                       if p.is_dir() and run_name(p.name) == run_name(run_dir.name))
    return parts + [run_dir]


def morstt_days(run_dir):
    """MorStt (spin-up before morphological change) from <run_dir>/FlowFM.mor in days, 0 if absent."""
    mor_file = Path(run_dir) / 'FlowFM.mor'
    if mor_file.exists():
        m = re.search(r'^\s*MorStt\s*=\s*([\d.eE+-]+)', mor_file.read_text(errors='ignore'), re.MULTILINE)
        if m:
            return float(m.group(1)) / (60 * 24)   # MorStt is in minutes
    return 0.0
