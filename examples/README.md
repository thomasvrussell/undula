# UNDULA examples

Four notebooks reproduce the four demonstrations of Hu et al. (2026), one
each; `run_example.py` runs the same cases from the command line.

| Notebook | Data | What it shows |
|---|---|---|
| `roman_reference_only` | Roman WFI F106, references epochs 1-8, science epoch 13 | the reference-only construction (paper, Figure 3) |
| `roman_joint` | Roman WFI F106, reference epoch 2, science epochs 12-17 | the joint construction (paper, Figure 3) |
| `jwst_reference_only` | JWST NIRCam F090W, AT2022aewf, 13 references | the reference-only construction on real data (paper, Figure 5) |
| `jwst_joint` | JWST NIRCam F090W, AT2023adto, 1 reference, 12 science exposures | the joint construction on real data (paper, Figure 5) |

The Roman data are simulated exposures, as the paper uses them; the
simulation itself is not part of this repository. The JWST data are the
paper's calibrated NIRCam exposures, each cut down to the pixels the run uses.

## The notebooks

Each notebook runs one case step by step: it loads the data folder, builds the
exposures, fits the static scene, subtracts, whitens, measures the supernova
(AB magnitude, error, S/N, beside the paper's numbers) and draws the paper's
UNDULA panels: the science exposure, the scene model, the native and delivered
differences and the photometric weight. Switches in the first cell choose the
backend and the optional products: the Monte Carlo variance map of the
delivered difference, the leverage score of a joint fit, and the whitening
check.

- `BACKEND = "gpu"` runs the paper's 512 x 512 tile; the saved outputs come
  from such a run on one A100.
- `BACKEND = "cpu"` runs a 128 x 128 tile with all the exposures, on a laptop.

The notebooks import `undula_examples.py` from this folder for the data
folders, the Roman exposures and the figures; every UNDULA call is in the
notebook itself. The two Roman notebooks build the exposures from arrays
(UNDULA's array interface); the two JWST notebooks run the Level-2 workflow on
calibrated files.

## Quickstart

```bash
python -m pip install -e '.[fast]'
python examples/run_example.py roman_reference_only
```

This runs the paper's Roman reference-only case, with all its exposures, on
the CPU on a 128 x 128 tile: about three minutes on 8 threads, 5.7 GB of
memory. It prints

```text
roman_reference_only: tile 128 x 128, fit converged True, 190 s
  transient: 23.453 +- 0.033 AB mag (1508.855 +- 45.558 nJy), S/N 33.12, retention 0.9461
  (not compared with the paper: the paper ran this case on a 512 x 512 tile)
  injected:  23.416 AB mag (the simulation's input flux)
```

The paper measures the same supernova on a 512 x 512 tile at 23.454 ± 0.033
AB mag: the smaller tile changes the flux by 0.003 σ. `tests/test_quickstart.py`
runs this command and checks the numbers.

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
  compares the result with the paper's.

## What the cases give

On one NVIDIA A100 GPU (80 GB; a 40 GB card was not tried), each case
reproduces the paper's measurement of its supernova. On the CPU, on the
128 x 128 tile, each lands within 0.02 σ of it:

| Case | Paper (512 x 512) | GPU, 512 x 512 | CPU, 128 x 128 |
|---|---|---|---|
| `roman_reference_only` | 23.454 ± 0.033 AB mag, S/N 33.1 | the same numbers and images | 23.453 ± 0.033 (0.003 σ) |
| `roman_joint` | 23.431 ± 0.040 AB mag, S/N 27.3 | the same numbers and images | 23.432 ± 0.040 (0.02 σ) |
| `jwst_reference_only` | 28.088 ± 0.109 AB mag, S/N 10.0 | 28.088 ± 0.109 (0.002 σ) | 28.089 ± 0.109 (0.007 σ) |
| `jwst_joint` | 28.451 ± 0.185 AB mag, S/N 5.9 | 28.451 ± 0.185 (0.003 σ) | 28.453 ± 0.185 (0.007 σ) |

Run times from a cold start (no cached PSF responses), measured with two to
six runs sharing one node:

| Case | GPU (one A100 80 GB), 512 x 512 | CPU (8 threads), 128 x 128 |
|---|---|---|
| `roman_reference_only` | 4.1 min | 3.2 min, 5.7 GB |
| `roman_joint` | 5.1 min | 3.8 min, 5.5 GB |
| `jwst_reference_only` | 5.8 min | 4.4 min, 2.3 GB |
| `jwst_joint` | 9.7 min | 7.5 min, 3.1 GB |

The JWST cases go through the workflow, which builds the PSF responses one
exposure after another; the Roman route of `run_example.py` builds them on 8
threads, as the paper's pipelines did.

The two JWST cases differ from the paper only because their exposures are
cut-outs: UNDULA takes the sky and flat-field variance levels of an exposure
as medians over its valid pixels, and a cut-out has fewer pixels, so these
levels move by up to 2 %. Run on the full exposures, `jwst_reference_only`
gives the paper's numbers and images exactly.

## Data

Each case needs its folder in `examples/data/`. The folders are distributed
separately from the repository (273 to 667 MB each). Each holds `config.json`
(the settings of the paper's run), the exposures, the PSF grids and
`expected.json` (the paper's numbers).

## The two routes

The JWST cases use UNDULA's Level-2 workflow (`undula.workflow`), which reads
calibrated files with SCI, ERR, DQ, AREA and VAR_* extensions. The Roman cases
build the exposures from arrays (`undula.ReferenceExposure`,
`undula.ScienceExposure`) and call the fit, the subtraction, the whitening and
the photometry one by one: the route for data that does not come as
JWST-style files.
