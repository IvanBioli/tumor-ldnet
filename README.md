# tumor-ldnet

Code for the paper *Uncertainty-Aware Tumor Growth Modeling based on
Differentiable Latent Dynamics Networks* (I. Bioli, M. Mendibe, G. Lorenzo,
J. Del Ser, G. Sangalli, A. Reali).

A Latent Dynamics Network (LDNet) [1] is trained as a fast, differentiable
surrogate of a tumor growth model. A convolutional encoder maps an observed
tumor field to the LDNet latent state. The model parameters are then inferred
from a few noisy observations: MAP estimates, the Laplace approximation and
NUTS sampling of the tempered posterior, with the tempering calibrated on a
design of observation schedules. Three test cases are included:

| Case | Model | Precision | Config |
|---|---|---|---|
| `fkpp2d` | 2D Fisher-Kolmogorov (FKPP) | float64 | `configs/fkpp2d.yaml` |
| `phasefield2d` | 2D phase-field model of prostate cancer | float64 | `configs/phasefield2d.yaml` |
| `fkpp3d` | 3D Fisher-Kolmogorov (FKPP) | float32 | `configs/fkpp3d.yaml` |

## System requirements

- Linux (tested on Ubuntu 24.04, x86-64). macOS and Windows are not tested.
- Python 3.12.
- An NVIDIA GPU for training and NUTS on the paper data (tested on an RTX 4090,
  24 GB, with CUDA 12 and CUDA 13 drivers). The 3D LDNet training with the
  quasi-Newton phases needs a large-memory GPU (80 GB class); the
  configurations use rematerialization and time chunking to reduce memory.
  Everything else, the tests and the demos also run on a CPU.
- Tested dependency versions (complete pins in `requirements/`): JAX 0.8.2
  (CPU and CUDA 13) or 0.10.0 (CUDA 12), Flax 0.12.2, Optax 0.2.6, Equinox
  0.13.4, Optimistix (fork, see below), JAXopt 0.8.5, NumPyro 0.20.0, ArviZ
  0.23.4, NumPy 2.4.1, SciPy 1.17.0, pandas 2.3.3, h5py 3.15.1, Matplotlib
  3.10.8; optional PyVista 0.49, VTK 9 and scikit-image for the 3D
  renderings (extra `viz3d`). The 3D figures render off screen (EGL or
  OSMesa); where that is not available a coarser matplotlib rendering is used
  (`TUMOR_LDNET_RENDER3D=mpl` forces it). The paper figures use LaTeX for text
  (set `TUMOR_LDNET_USETEX=0` without LaTeX).

## Installation

```bash
git clone https://github.com/IvanBioli/tumor-ldnet.git
cd tumor-ldnet
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements/cuda13.txt   # or cuda12.txt, or cpu.txt
pip install -e ".[viz3d]"                # drop [viz3d] if you do not need 3D renderings
tumor-ldnet --help
```

Installation takes about a minute on a fast connection (measured: 30 s for
the CPU set, 1 min for CUDA 13; mostly downloading JAX and its CUDA
libraries). `requirements/*.txt` pin every package, including Optimistix from
the fork `IvanBioli/optimistix` (tag `cmame-2026-baselines`, which adds the
SSBroyden method and the Zoom line search used for the LDNet training).

## Demo

**1. The whole pipeline on tiny data (a few minutes, CPU or GPU).** The
repository ships six coarse simulations per case in `tests/data/`. From the
repository root:

```bash
export TUMOR_LDNET_DATA=$PWD/demo_data TUMOR_LDNET_RUNS=$PWD/demo_runs
scripts/run_case.sh configs/smoke/fkpp2d.yaml
```

This runs every stage (data preparation, LDNet and encoder training, MAP for
all test samples, tempering calibration, MAP + Laplace + NUTS for the two case
studies, figure data, figures) with tiny networks and a handful of
iterations, in about 2–3 minutes on a CPU. The numbers are meaningless; the
demo checks that everything runs. Expected output: `demo_runs/fkpp2d/` with
`ldnet/`, `encoder/`, `omega0.2/`, `calibration/`, `figure_data/` and
`figures/` (the PDFs listed in the table below). `configs/smoke/phasefield2d.yaml`
and `configs/smoke/fkpp3d.yaml` do the same for the other cases;
`pytest -m smoke` runs all three.

**2. The paper results.** Each case has a Zenodo results record with the
trained models, all inference results, the figure data and one test sample.
The raw simulations are in separate records, split into parts because of
Zenodo's 50 GB limit per record:

| Case | Results record | Raw simulations |
|---|---|---|
| 2D FKPP (`fkpp2d`) | [10.5281/zenodo.24079215](https://doi.org/10.5281/zenodo.24079215) | [10.5281/zenodo.24023331](https://doi.org/10.5281/zenodo.24023331) |
| 2D phase-field (`phasefield2d`) | [10.5281/zenodo.23975535](https://doi.org/10.5281/zenodo.23975535) | 5 parts: [1](https://doi.org/10.5281/zenodo.23975052), [2](https://doi.org/10.5281/zenodo.23975054), [3](https://doi.org/10.5281/zenodo.23975056), [4](https://doi.org/10.5281/zenodo.23975058), [5](https://doi.org/10.5281/zenodo.23984580) |
| 3D FKPP (`fkpp3d`) | [10.5281/zenodo.24032571](https://doi.org/10.5281/zenodo.24032571) | 13 parts: [1](https://doi.org/10.5281/zenodo.24112140), [2](https://doi.org/10.5281/zenodo.24112147), [3](https://doi.org/10.5281/zenodo.24112153), [4](https://doi.org/10.5281/zenodo.24112165), [5](https://doi.org/10.5281/zenodo.24112168), [6](https://doi.org/10.5281/zenodo.24112174), [7](https://doi.org/10.5281/zenodo.24112176), [8](https://doi.org/10.5281/zenodo.24112192), [9](https://doi.org/10.5281/zenodo.24112194), [10](https://doi.org/10.5281/zenodo.24112198), [11](https://doi.org/10.5281/zenodo.24112200), [12](https://doi.org/10.5281/zenodo.24112202), [13](https://doi.org/10.5281/zenodo.24157017) |

Unpack a results record into a directory `RESULTS` (so that
`RESULTS/fkpp2d/ldnet/` exists), then:

```bash
export TUMOR_LDNET_RUNS=$PWD/RESULTS TUMOR_LDNET_DATA=$PWD/no_data
tumor-ldnet figures -c configs/fkpp2d.yaml                 # all figures of the case
tumor-ldnet map -c configs/fkpp2d.yaml --target demo       # MAP of the Case A sample
tumor-ldnet laplace -c configs/fkpp2d.yaml --target demo   # its Laplace approximation
```

The demo MAP and Laplace results are written to `RESULTS/fkpp2d/omega0.2/demo/`;
they match the Case A results in `RESULTS/fkpp2d/omega0.2/caseA/` up to
floating-point differences between devices. Each command takes a minute or
two.

## Running the pipeline

Every stage is a sub-command of `tumor-ldnet` that reads one case
configuration. Inputs come from `$TUMOR_LDNET_DATA/<case>/` and outputs go to
`$TUMOR_LDNET_RUNS/<case>/` (or set `paths:` in an overlay file).

| Stage | Command | Writes |
|---|---|---|
| Raw simulations | the per-case Zenodo data record, unpacked into `$TUMOR_LDNET_DATA/<case>/fom/` | `fom/` |
| Datasets | `tumor-ldnet prepare-data -c configs/<case>.yaml` | `processed/` |
| LDNet | `tumor-ldnet train-ldnet -c …` | `ldnet/` |
| Error model, latents | `tumor-ldnet postprocess-ldnet -c …` | `ldnet/` |
| Encoder | `tumor-ldnet train-encoder -c …` | `encoder/` |
| Aggregate MAP | `tumor-ldnet map -c … --target aggregate` | `omega<ω>/map/aggregate/` |
| Calibration of ω | `tumor-ldnet calibrate design`, `calibrate fit --omega ω` (each ω of the grid; `--shard i/n` splits the work), `calibrate coverage`, `calibrate volume-error`, `calibrate select` | `calibration/` |
| Case studies | `tumor-ldnet map\|laplace\|nuts -c … --target caseA\|caseB` | `omega<ω>/case{A,B}/` |
| Figures | `tumor-ldnet figure-data -c …`, then `tumor-ldnet figures -c … [--only NAME …]` | `figure_data/`, `figures/` |
| Shared outputs | `tumor-ldnet shared-figures -c configs/fkpp2d.yaml --cases configs/phasefield2d.yaml configs/fkpp3d.yaml`; `tumor-ldnet tables` with the same options | `$TUMOR_LDNET_RUNS/shared/` |
| Bundle | `tumor-ldnet bundle -c … --out DIR` (the minimal record of demo 2) | `DIR/<case>/` |

`scripts/run_case.sh <config> [stage …]` chains the stages of one case, and
`scripts/slurm_template.sh` shows how to submit one stage to a SLURM cluster.
The LDNet training and the NUTS runs of the paper take hours on a GPU; the
other stages take minutes. All settings live in the configuration files;
`--set key=value` overrides one (e.g. `--set inversion.tempering=0.35`) and
`tumor-ldnet show-config -c …` prints the resolved configuration. Every stage
writes a `run_meta*.json` with the configuration, its hash, the package
versions and the device.

### Figures and tables

`tumor-ldnet figures -c configs/<case>.yaml --only NAME` renders one figure
(from `figure_data/` and the case results):

| Output (`figures/`) | `--only` | Cases |
|---|---|---|
| `boxplot_mean.pdf` (surrogate accuracy, train vs test) | `boxplot-forward` | all |
| `boxplot_inversion_final.pdf` (MAP accuracy per noise level) | `boxplot-inversion` | all |
| `comparison_best.pdf`, `comparison_worst.pdf` (FOM vs surrogate) | `comparison` | 2D |
| `comparison_best_cutaway.pdf`, `comparison_worst_cutaway.pdf` | `comparison-cutaway` | 3D |
| `encoder_error_cornerplot_noise0.10.pdf` | `encoder-corner` | all |
| `case_grid.pdf`, `case_joint_grid.pdf` (posterior marginals, Case A vs B) | `marginals` | all |
| `case_AB_forward_cellularity.pdf` (tumor volume forecasts) | `forward-volume` | all |
| `caseA_uncertainty_propagation.pdf`, `caseB_…` | `uncertainty` | 2D |
| `caseA_uncertainty_slices.pdf`, `caseB_…`, `case_AB_cutaway.pdf` | `uncertainty-3d` | 3D |
| `hmc_diagnostics/` (R-hat, ESS, divergences, traces) | `hmc-diagnostics` | all |

`tumor-ldnet shared-figures` writes `noisy_observations.pdf` (clean and noisy
observations of the three cases) and `tumor-ldnet tables` writes
`box_stats_forward.tex` and `box_stats_inversion.tex` (median and range of
each boxplot). The calibration report is `calibration/report.md`.

### Using new data

`prepare-data` reads one HDF5 file per simulation from `paths.fom`
(default `$TUMOR_LDNET_DATA/<case>/fom/`), selected by `data.raw_glob`:

- **FKPP 2D** `sim_XXXX.h5`: dataset `u_trajectory` (n_times, N, N) and
  `params` = `[D, k, theta, semiax_x, semiax_y, x0_init, y0_init]`;
  snapshots equally spaced on [0, `data.raw_time_max`].
- **FKPP 3D** `sim_XXXX.h5`: `u_trajectory` (n_times, N, N, N), `params` and
  `param_names`; interpolated in time to `data.n_times` frames.
- **Phase field** `prostate_cancer_data_*.h5`: attributes `param_names` and
  `save_interval` (days between snapshots); a group `sim_XXXX` with
  `phi_trajectory` (n_times, N, N), `mesh_x`, `mesh_y` and `params`.

Copy the closest configuration and set the split (`data.split`, by position in
the sorted file list), the grids (`data.source_n`, `data.grid`,
`data.infer_grid`), the time sampling, the parameter ranges
(`problem.params`, `problem.init_params`) and the observation schedules
(`inversion.*`). `prepare-data` stores the normalization with the datasets,
and the other stages refuse data prepared with different settings.

## Tests

```bash
pip install -e ".[dev]"
pytest                 # unit tests and a tiny end-to-end run (1-3 minutes)
pytest -m smoke        # every stage of every case on tests/data, plus the
                       # figures and the demo from a bundle (3-7 minutes)
```

## Citation

Please cite the paper and, for the software, this repository (see
`CITATION.cff`).

[1] F. Regazzoni, S. Pagani, M. Salvador, L. Dede', A. Quarteroni, "Learning
the intrinsic dynamics of spatio-temporal processes through Latent Dynamics
Networks", *Nature Communications* 15, 1834 (2024),
https://doi.org/10.1038/s41467-024-45323-x

## License

MIT (see `LICENSE`).

## Third-party code

- The LDNet implementation started from the code of Regazzoni et al. [1]
  (MIT License, © 2023 Francesco Regazzoni), whose notice is kept in `LICENSE`.
- Optimistix is used from the fork `IvanBioli/optimistix` (Apache License 2.0,
  as upstream).
