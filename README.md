# How River Discharge Variability Shapes Idealized Estuary Morphology

Model input and analysis code for the paper:

> Bonenkamp, M., Nienhuis, J. H., Storms, J. E. A., & Baar, A. W. (in review). *How River Discharge Variability Shapes Idealized Estuary Morphology*. Journal of Geophysical Research: Earth Surface.

We use an idealized Delft3D Flexible Mesh (Delft3D-FM) model to study how the **peak ratio** (R_peak = Q_peak / Q_mean) and **peak frequency** (n_peaks, events per year) of the river discharge shape long-term estuary morphology, at equal mean discharge. The study consists of 24 simulations of 600 morphological years:

| Mean discharge Q_mean | Tide-dominance ratio T | Scenarios |
| --- | --- | --- |
| 500 m³/s | 15 (transitional) | 14: constant + R_peak 2–5 × n_peaks 1–6 (Fig. 2d) |
| 250 m³/s | 80 (tide-dominated) | 5: constant + R_peak 2–5 at n_peaks = 3 |
| 1000 m³/s | 4 (river-influenced) | 5: constant + R_peak 2–5 at n_peaks = 3 |

This repository contains:

- the complete Delft3D-FM input of the reference run (Q_mean = 500 m³/s, constant discharge),
- the scripts that rebuild the other 23 runs from it,
- the post-processing and plotting scripts for all figures in the paper and the Supporting Information.

## Repository structure

```text
.
├── model/
│   └── 01_Qr500_pm1_n0/        Delft3D-FM input of the reference run (FlowFM.mdu + all files it references)
├── model_setup/                Boundary conditions of the scenarios and the detailed-hydrodynamics runs
│   ├── generate_scenario_boundaries.py     River discharge scenarios (.bc) for one Q_mean
│   ├── assemble_scenario_runs.py           Reference model + scenario .bc files -> run folders
│   ├── generate_peakflow_boundaries.py     Peak-flow detailed-hydro runs (Fig. 3)
│   └── generate_baseflow_boundaries.py     Base-flow detailed-hydro run (Fig. 3f)
├── global_data_analysis/
│   └── observed_discharge_variability.py   Discharge of observed estuaries (WBMsed), input of Fig. 2b-d
├── postprocessing/             Tables (CSV) that some figure scripts read
│   ├── compute_sediment_supply.py          River sediment supply per scenario (Fig. 8)
│   ├── compute_intertidal_hypsometry.py    Intertidal area and hypsometry (Fig. 9)
│   └── compute_tidal_metrics.py            Tidal intrusion limit and tidal prism (Fig. 10)
├── figures/                    One script per figure of the paper and Supporting Information
├── functions/                  All functions, grouped by topic (see below); the scripts define none
├── config.py                   Paths to the model output, the WBMsed data and the results folder
├── environment.yml             Python environment
├── CITATION.cff
└── LICENSE
```

The scripts are plain top-to-bottom scripts (with `#%%` cells for interactive use). All functions live in `functions/`:

| Module | Content |
| --- | --- |
| `run_folders.py` | Run folder names, scenario parameters (R_peak, n_peaks), restart parts, MorStt |
| `map_output.py` | Loading map output through a netCDF cache; face coordinates, grid mapping |
| `his_output.py` | Cross-section time series from the his files |
| `time_windows.py` | Selecting time steps |
| `bed_level_profiles.py` | Bed-level percentiles per along-estuary bin, autogenic envelope, slope |
| `cross_sections.py` | Cross-sections through the map output, channel widths |
| `map_metrics.py` | Detrending reference, net sediment transport |
| `accommodation_space.py` | High water and bar top of the detailed-hydro runs |
| `raised_bars.py` | Reach with raised bars |
| `tidal_metrics.py` | Tidal intrusion limit, tidal prism, tidal range |
| `hypsometry.py` | Intertidal area and hypsometry |
| `dynamic_equilibrium.py` | Sediment budget per tidal cycle and equilibrium time |
| `plotting.py`, `figure_layout.py` | AGU figure style, saving, labels, colours; axes placed in inches |
| `river_hydrographs.py`, `bc_files.py`, `discharge_scenario_plots.py` | Scenario hydrographs, CSV -> .bc, scenario plots |
| `wbmsed_io.py`, `wbmsed_timeseries.py`, `discharge_variability.py` | WBMsed data, observed discharge metrics (R_peak, n_peaks) |

## 1. Model

`model/01_Qr500_pm1_n0/` is the reference run: Q_mean = 500 m³/s at constant discharge (R_peak = 1). It contains:

| File | Content |
| --- | --- |
| `FlowFM.mdu` | Model definition (hydrodynamics, numerics, output) |
| `FlowFM.mor`, `FlowFM.sed` | Morphology (MORFAC = 100, bed-slope and dry-cell erosion settings) and sediment (D50 = 0.2 mm, bedload only, Meyer-Peter & Müller) |
| `D3D4_grid_domain45x15_net.nc` | Grid: 30 × 15 km estuary and 15 × 15 km sea basin |
| `iniFieldFile.ini`, `bathymetry_z_elevation.xyz`, `ini_emptyland_full.xyz` | Initial bed level and water level |
| `FlowFM_bnd.ext` | Boundary conditions |
| `SeaBoundary_BottomUp_hin_positive.pli`, `Tide_positive.bc` | Tidal boundary (semi-diurnal, T = 12 h, amplitude 2 m) |
| `RiverBoundary01-04.pli`, `01-04_Qr500_inflow_sinuous_Gaussian.bc` | River boundary over four grid cells |
| `FlowFM_obs.xyn`, `FlowFM_crs.pli` | Observation points and cross-sections |
| `dimr.xml` | DIMR configuration |

The parameter values of Table S1 are set in `FlowFM.mor`, `FlowFM.sed` and `FlowFM.mdu`.

**Running the model.** The simulations were run with Delft3D-FM 2025.01 (Singularity/Apptainer container) on 48 cores of the DelftBlue and Snellius supercomputers. The model runs 6 hydrodynamic years (StartDateTime 2025-01-01, StopDateTime 2031-01-01). With MORFAC = 100 this gives 600 morphological years. `dimr.xml` lists 48 MPI processes. For a parallel run, first partition the model:

```bash
dflowfm --nodisplay --autostartstop --partition:ndomains=48:icgsolver=6 FlowFM.mdu
dimr dimr.xml        # e.g. with mpirun / srun, 48 processes
```

For a serial run, set `<process>0</process>` in `dimr.xml`. Output is written to `output/`.

## 2. Reproducing the other scenarios

All 24 runs use the reference model unchanged, except for the four river boundary files (`*.bc`) and their names in `FlowFM_bnd.ext`.

1. Generate the river boundary conditions. Set `total_discharge` (250, 500 or 1000) at the top of the script and run it once per mean discharge:

   ```bash
   python model_setup/generate_scenario_boundaries.py
   ```

   This writes `model_runs/bc_Q<Q>/<scenario>/` with the four `.bc` files and the discharge time series as CSV. Q = 500 gives all 14 scenarios. Q = 250 and 1000 give the constant run and the n_peaks = 3 series. Each hydrograph is a base flow of 0.8 Q_mean plus n_peaks Gaussian pulses per year, sized to conserve the annual mean (Section 2.2). Discharge is distributed over the four river cells with a weak sinusoidal perturbation (period 500 years). The scenario folders are named `<id>_Qr<Q>_pm<R_peak>_n<n_peaks>`, e.g. `05_Qr500_pm5_n1`.

2. Assemble the run folders:

   ```bash
   python model_setup/assemble_scenario_runs.py
   ```

   This copies `model/01_Qr500_pm1_n0` to `model_runs/Q<Q>/<scenario>/` and inserts the boundary conditions of each scenario.

These two steps reproduce the input of all 24 paper runs byte-for-byte (checked against the original run folders).

### Additional runs

- **Detailed-hydrodynamics runs** (Fig. 3, 7, 8d-f, 9, 10). These are 2-day hydrodynamic runs on the final bed of a scenario. Settings: restart from the final restart file (`RestartFile = FlowFM_20310101_000000_rst.nc`), `StartDateTime = 20310101000000`, `StopDateTime = 20310103000000`, `HisInterval = 60`, `MapInterval = 3600`, `MorFac = 1` and `MorStt = 0`. River discharge:
  - *mean flow* (`dhr_*_mean`): constant Q_mean, i.e. the `.bc` files of the constant scenario `01_Qr<Q>_pm1_n0`.
  - *peak flow* (`dhr_*_peak`): `model_setup/generate_peakflow_boundaries.py`. The first Gaussian peak falls inside the 2-day window. Exception, kept to reproduce the paper: `dhr_05_Qr500_pm5_n1_peak` (Fig. 3, 8) uses the narrower peak of n_peaks = 4 (setting `PEAK_SHAPE_OVERRIDES`). It peaks at the same 2500 m³/s on day 1 but falls faster, to 2178 m³/s at the end of the run instead of 2478 m³/s.
  - *base flow* (`dhr_*_baseflow`): `model_setup/generate_baseflow_boundaries.py`, constant 0.8 Q_mean.

  Both scripts read the mean-flow run folders (with their restart files) from `MODEL_INPUT_DIR` in `config.py` and write the new run folders to `model_runs/Q<Q>/detailed-hydro-run/`; the original input is only read.
- **MORFAC sensitivity** (Fig. S1, Text S1). Scenario `12_Qr500_pm5_n4` with MORFAC = 5, 10, 50, 100, 200 and 400, compared at equal morphological time. The `.bc` files for these runs use `REF_DATE = datetime(2025, 1, 1)` and `nyears = 102` in `generate_scenario_boundaries.py`.
- **Autogenic variability** (Fig. S2, Text S2). Three repeats of the constant Q = 500 m³/s run, each with zero-mean random noise of ±0.20 m (different seed per run) added to the initial channel bed.

## 3. Post-processing and figures

Scripts read the Delft3D-FM map and his output (`*_map.nc`, `*_his.nc`). The model output is not included in this repository because of its size. The map variables a script needs are cached per run in `<Q folder>/cached_data/` next to the run folders (`functions/map_output.py`), so a second run of a script is fast.

**Paths.** All paths are set in `config.py`; its defaults are placeholders. Set them as environment variables of the same name, or in a file `config_local.py` next to `config.py` (git-ignored):

```python
LOCAL_PATHS = {
    "MODEL_OUTPUT_DIR": r"D:\my_runs\Model_Output",
    "RESULTS_DIR": r"D:\my_runs\figures_and_tables",
}
```

| Setting | Content |
| --- | --- |
| `MODEL_OUTPUT_DIR` | Model output in the layout below |
| `MODEL_INPUT_DIR` | Run folders with `boundaryfiles_csv/` (`model_runs/` of `model_setup/` has the same layout) |
| `AUTOGENIC_OUTPUT_DIR` | The three autogenic-variability runs |
| `WBMSED_DIR` | WBMsed input data and `estuary_timeseries_cache.xlsx` |
| `RESULTS_DIR` | Everything the scripts write (default `results/` in the repository, git-ignored): `tables/`, `figures/`, `cache/` |

```text
<MODEL_OUTPUT_DIR>/
├── Q250/ Q500/ Q1000/
│   ├── <scenario>.<job id>/output/     map and his files of each run
│   ├── detailed-hydro-run/             detailed-hydrodynamics runs (dhr_*)
│   └── cached_data/                    caches written by the scripts
└── Q500_MORFAC/                        MORFAC sensitivity runs
```

**Order.** Run the three scripts in `postprocessing/` first: they write the tables in `RESULTS_DIR/tables/` that Figs. 8, 9 and 10 read. The figure scripts write `RESULTS_DIR/figures/<script name>.png` and `.pdf`.

| Figure | Script | Additional input |
| --- | --- | --- |
| Fig. 1 | `figures/fig01_model_domain.py` | None: initial bed level and tide from `model/01_Qr500_pm1_n0/` |
| Fig. 2 | `figures/fig02_discharge_scenarios.py` | Scenario CSVs (`MODEL_INPUT_DIR`); `estuary_timeseries_cache.xlsx` from `global_data_analysis/observed_discharge_variability.py` |
| Fig. 3 | `figures/fig03_morphology_overview.py` | Runs `01_Qr500_pm1_n0` and `05_Qr500_pm5_n1`, and their mean-, peak- and base-flow detailed-hydro runs |
| Fig. 4 | `figures/fig04_bed_level_maps.py` | |
| Fig. 5 | `figures/fig05_bar_channel_elevation.py` | Autogenic-variability runs (envelope) |
| Fig. 6 | `figures/fig06_bar_channel_slope.py` | Autogenic-variability runs (envelope) |
| Fig. 7 | `figures/fig07_channel_network.py` | Mean-flow detailed-hydro runs |
| Fig. 8 | `figures/fig08_equal_sediment_supply.py` | `postprocessing/compute_sediment_supply.py`; detailed-hydro runs |
| Fig. 9 | `figures/fig09_intertidal_hypsometry.py` | `postprocessing/compute_intertidal_hypsometry.py` |
| Fig. 10 | `figures/fig10_tidal_prism_intrusion.py` | `postprocessing/compute_tidal_metrics.py` |
| Fig. S1 | `figures/figS1_morfac_sensitivity.py` | MORFAC sensitivity runs |
| Fig. S2 | `figures/figS2_autogenic_variability.py` | Autogenic-variability runs |

**Observed discharge regimes** (Fig. 2b-d). `global_data_analysis/observed_discharge_variability.py` extracts the daily WBMsed discharge (1980–2010; Cohen et al., 2013, 2022) at the selected estuaries, following Nienhuis et al. (2020), and caches it in `estuary_timeseries_cache.xlsx`; Fig. 2 computes R_peak and n_peaks from that cache. The input data (`qs_timeseries_Nienhuis2020.mat`, `bqart_a.tif`, `GlobalDeltaData.mat`) are from Nienhuis et al. (2020) and are not included in this repository.

The plotting style follows AGU guidelines (Calibri 8 pt, 170 mm wide).

## Installation

```bash
conda env create -f environment.yml
conda activate discharge-variability-estuary
```

Then run the scripts, e.g. `python figures/fig05_bar_channel_elevation.py`. Each script adds the repository root to `sys.path`, so `config.py` and `functions/` are found from any working directory. Delft3D-FM itself is not part of the environment: see [Delft3D FM](https://oss.deltares.nl/web/delft3dfm).

## Citation

If you use this model or code, please cite the paper (above) and this repository (see `CITATION.cff`).

## License

The code is released under the MIT License (see `LICENSE`).

## Acknowledgments

The authors acknowledge the use of computational resources of the DelftBlue supercomputer, provided by Delft High Performance Computing Centre (https://www.tudelft.nl/dhpc). We acknowledge the Dutch Research Council (NWO) in The Netherlands for awarding this project access to the Snellius supercomputer, using grant EINF-16615.

## Contact

Marloes Bonenkamp, Delft University of Technology. m.bonenkamp@tudelft.nl, ORCID [0009-0009-1292-2444](https://orcid.org/0009-0009-1292-2444). For questions about the code or reproducibility, please open an issue in this repository.
