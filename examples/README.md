# UNDULA examples

Four notebooks reproduce the four demonstrations of Hu et al. (2026), one
each; `run_example.py` runs the same cases from the command line.

| Notebook | Data | What it shows |
|---|---|---|
| `roman_reference_only` | Roman WFI F106, references epochs 1-8, science epoch 13 | the reference-only construction (paper, Figure 3) |
| `roman_joint` | Roman WFI F106, reference epoch 2, science epochs 12-17 | the joint construction (paper, Figure 3) |
| `jwst_reference_only` | JWST NIRCam F090W, AT 2022aewf, 13 references | the reference-only construction on real data (paper, Figure 5) |
| `jwst_joint` | JWST NIRCam F090W, SN 2023adto, 1 reference, 12 science exposures | the joint construction on real data (paper, Figure 5) |

The Roman data are simulated exposures, as the paper uses them; the
simulation itself is not part of this repository. The JWST data are the
paper's calibrated NIRCam exposures, each cut down to the pixels the run uses.

## The notebooks

Each notebook runs one case step by step: it loads the data folder, builds the
exposures, fits the static scene, subtracts, whitens, measures the supernova
(AB magnitude, error and S/N alongside the paper run's numbers) and draws the
UNDULA row of Figure 3 or Figure 5 (the stamp strip in the delivered whitened
frame), the full-field view across the tile, the empirical background whitening
check, the Monte Carlo variance map and, for the Roman simulations, the
noise-free twin (host-subtraction residual and flux bias). Switches in the
`Settings` cell choose the backend and the optional diagnostics (the Monte
Carlo variance map, the joint-fit leverage score, and the whitening check).

- `BACKEND = "gpu"` runs the paper's 512 x 512 tile; the saved outputs come
  from such a run on one A100.
- `BACKEND = "cpu"` runs a 128 x 128 tile with all the exposures, without a
  GPU: 9 to 12 minutes per notebook and 4 to 6 GB of memory on 8 cores.

The notebooks call the fit, subtraction, whitening and photometry (Roman) or
the Level-2 workflow (JWST) directly; they import `undula_examples.py` from
this folder for the data folders, the Roman exposure builders, the JWST
workflow inputs and parallel PSF-response prebuilding, the printout and the
figures. The two Roman notebooks build the exposures from arrays (UNDULA's
array interface); the two JWST notebooks run the Level-2 workflow on calibrated
files.

## Quickstart

```bash
python -m pip install -e '.[fast]'
python examples/run_example.py roman_reference_only
```

This runs the paper's Roman reference-only case, with all its exposures, on
the CPU on a 128 x 128 tile: about six minutes on 8 cores, 6 GB of memory. It
ends with

```text
roman_reference_only: tile 128 x 128, fit converged True, 360 s
  stages:    load & PSF responses 300 s | core 61 s (init + fit 10 s, whitening 10 s, photometry 40 s)
  transient: 23.453 +- 0.033 AB mag (1508.855 +- 45.558 nJy), measured-flux S/N 33.12, retention 0.9461
  (not compared with the paper run: it used a 512 x 512 tile)
  injected:  23.416 AB mag (the simulation's input flux)
```

The paper's run measures the same noise realization on a 512 x 512 tile at
23.454 ± 0.033 AB mag: the smaller tile changes the flux by 0.003 σ. (The paper
itself quotes the expected value of the estimator, 23.42 ± 0.03 AB mag and Eq.
155 S/N 34.3, not this one realization.) `tests/test_quickstart.py` runs this
command and checks the numbers.

## Run

```bash
python -m pip install -e '.[fast,gpu]'      # an NVIDIA GPU with CUDA 12
python examples/run_example.py roman_joint --backend gpu
```

Each run writes its products and `example_result.json` to a new folder
(default `example_output/CASE_BACKEND_SIZE`, or `--out DIR`) and prints the
supernova's flux as an AB magnitude, its error and its S/N.

- `--backend cpu` (the default) runs a case on a 128 x 128 tile unless
  `--size N` says otherwise; all its exposures are used.
- `--backend gpu` runs a case at the paper's tile size, 512 x 512, and
  compares the result with the paper run's numbers.

## What the cases give

On one NVIDIA A100 GPU (`UNDULA_GPU_MAX_TRANS=2` keeps concurrent GPU NUFFT
plans within a 40 GB card, as in the paper's benchmark), each case reproduces
the measurement of its supernova in the paper's run. On the CPU, on the
128 x 128 tile, each lands within about 0.01 σ of it:

| Case | Paper's run, this noise draw (512 x 512) | GPU, 512 x 512 | CPU, 128 x 128 |
|---|---|---|---|
| `roman_reference_only` | 23.454 ± 0.033 AB mag (measured-flux S/N 33.1; Eq. 155 S/N 34.3) | the same numbers and images | 23.453 ± 0.033 (0.003 σ) |
| `roman_joint` | 23.431 ± 0.040 AB mag (measured-flux S/N 27.3; Eq. 155 S/N 27.7) | the same numbers and images | 23.430 ± 0.040 (0.010 σ) |
| `jwst_reference_only` | 28.088 ± 0.109 AB mag, S/N 10.0 | 28.088 ± 0.109 (0.002 σ) | 28.089 ± 0.109 (0.007 σ) |
| `jwst_joint` | 28.451 ± 0.185 AB mag, S/N 5.9 | 28.451 ± 0.185 (0.003 σ) | 28.452 ± 0.185 (0.008 σ) |

For the two Roman cases the first column gives the measurement on the single
noise realization the paper's run used (`expected.json`), alongside the paper's
Eq. 155 S/N (injected flux over propagated uncertainty: 34.3 and 27.7). Figure
3 of the paper prints the deterministic flux estimator instead (23.42 ± 0.03
and 23.42 ± 0.04 AB mag, bias −0.08 % and +0.04 %, S/N 34.3 and 27.7); the
Roman notebooks compute both from the simulation's noise-free twin.

Run times of `run_example.py` from a cold start (no cached PSF responses; both
routes prebuild PSF responses on 8 worker threads, without the notebooks'
optional Monte Carlo variance map or leverage ensemble), on an AMD EPYC 7763
node with one A100 GPU (GPU column 2026-11-26, CPU column 2026-11-28). The CPU
runs were confined to 8 cores; a machine with more free cores is faster,
because each of the eight workers runs several threads.

| Case | GPU (one A100), 512 x 512 | CPU (8 cores), 128 x 128 |
|---|---|---|
| `roman_reference_only` | 4.1 min | 6.1 min, 6.0 GB |
| `roman_joint` | 5.1 min | 6.7 min, 5.7 GB |
| `jwst_reference_only` | 3.0 min | 4.8 min, 4.2 GB |
| `jwst_joint` | 5.0 min | 6.6 min, 5.2 GB |

The two JWST cases differ slightly from the paper only because their exposures
are cutouts: UNDULA takes the sky Poisson and flat-field variance levels of an
exposure as medians over its valid pixels, and a cutout has fewer pixels, so
these levels move by up to 2 % (shifting the SN 2023adto error by −0.18 % and
retention from 0.844 to 0.846). Run on the full exposures,
`jwst_reference_only` gives the paper's numbers and images to machine precision.

## Data

Each case needs its folder in `examples/data/`. The four folders (331 to 699 MB
each) are distributed separately as an archive accompanying the paper release
(link to be added upon publication). Each folder holds `config.json` (the
settings of the paper's run), the exposures (including the noise-free twin and
injected-transient arrays for the two Roman simulations), the PSF grids,
`expected.json` (the numbers of the paper's run), and `manifest.json` (SHA-256
checksums).

## The two routes

The JWST cases use UNDULA's Level-2 workflow (`undula.workflow`), which reads
calibrated files with SCI, ERR, DQ, AREA and VAR_* extensions. The Roman cases
build the exposures from arrays (`undula.ReferenceExposure`,
`undula.ScienceExposure`) and call the fit, the subtraction, the whitening and
the photometry one by one: the route for data that does not come as
JWST-style files.
