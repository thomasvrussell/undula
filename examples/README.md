# UNDULA 0.7.6 examples

Four notebooks reproduce the four demonstrations of Hu et al. (2026), one
each; `run_example.py` runs the same cases from the command line.

The 2026-12-15 release uses the same data archives. The case settings include
the GPU transform limit of the paper runs. Set `UNDULA_GPU_MAX_TRANS=3` before
starting a case to run the three pairs of a rank-five response together.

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
  GPU (3.2 to 4.1 GB of memory on 8 cores; the core fit, whitening and photometry
  take 45 to 90 s after the PSF-response setup at the start of each run).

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
mkdir -p examples/data
curl -fL https://github.com/thomasvrussell/undula-data/releases/download/v1.0.0/undula-example-roman_reference_only.tar.gz \
  | tar -xz -C examples/data
python examples/run_example.py roman_reference_only
```

This runs the paper's Roman reference-only case, with all its exposures, on
the CPU on a 128 x 128 tile (~3 GB of memory; 46 s for the core fit, whitening
and photometry after the ePSF and PSF-response setup at the start of each
run). It ends with

```text
roman_reference_only: tile 128 x 128, fit converged True, 171 s
  stages:    load & ePSF prep 37 s | PSF responses 86 s | core 48 s (init + fit 9 s, whitening 9 s, photometry 30 s)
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

Since UNDULA 0.7.5 the default GPU NUFFT sub-batch at 512 x 512 holds three
transforms. On one NVIDIA A100 GPU each case reproduces the measurement of
its supernova in the paper's run. On the CPU, on the 128 x 128 tile, each
lands within about 0.01 σ of it.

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

Earlier core run times (`init + fit + whitening + photometry`; parenthetical times mark
when the delivered whitened difference image is ready, before photometry),
measured one task at a time on an AMD EPYC 7763 node with one A100 GPU
(before the changes in 0.7.5; see Figure 6, panel b of the paper):

| Case | GPU (one A100), 512 x 512 | CPU (8 cores), 128 x 128 |
|---|---|---|
| `roman_reference_only` | 62 s (diff. ready in 32 s) | 46 s (diff. ready in 17 s), 3.2 GB |
| `roman_joint` | 82 s (diff. ready in 38 s) | 68 s (diff. ready in 25 s), 3.9 GB |
| `jwst_reference_only` | 68 s (diff. ready in 36 s) | 49 s (diff. ready in 14 s), 3.2 GB |
| `jwst_joint` | 98 s (diff. ready in 40 s) | 91 s (diff. ready in 28 s), 4.1 GB |

In a pipeline or multi-fit session, compiled PSF responses are reused across
fits and runs (Figure 6, panel a); because these standalone examples keep no
persistent cache on disk, each fresh run builds them at the start (before
0.7.5, 1.0 to 2.2 min on the GPU and 1.0 to 1.8 min on 8 physical CPU cores,
8 threads per build × 1 FINUFFT thread) and prepares effective PSFs from the raw STPSF
grids (`load & ePSF prep`: 0.2 to 1.4 min). The notebooks additionally enable
the optional 24-draw Monte Carlo variance map and 16-draw joint leverage
diagnostics by default (Figure 6, panel c; turn off in `Settings` for a faster
interactive run).

The two JWST cases differ slightly from the paper only because their exposures
are cutouts: UNDULA takes the sky Poisson and flat-field variance levels of an
exposure as medians over its valid pixels, and a cutout has fewer pixels, so
these levels move by up to 2 % (shifting the SN 2023adto error by −0.18 % and
retention from 0.844 to 0.846). Run on the full exposures,
`jwst_reference_only` gives the paper's numbers and images to machine precision.

## Data

Each case needs its folder in `examples/data/`. The four folders (331 to 699 MB
unpacked; 328 to 656 MB as `.tar.gz` archives) are published under the
[undula-data v1.0.0 release](https://github.com/thomasvrussell/undula-data/releases/tag/v1.0.0).
From the repository root, unpack all four with

```bash
mkdir -p examples/data
for case in roman_reference_only roman_joint jwst_reference_only jwst_joint; do
  curl -fL "https://github.com/thomasvrussell/undula-data/releases/download/v1.0.0/undula-example-${case}.tar.gz" \
    | tar -xz -C examples/data
done
```

(While the repository is private, download the assets with
`gh release download v1.0.0 --repo thomasvrussell/undula-data -p 'undula-example-*.tar.gz' -D examples/data`
and unpack each archive there with `tar -xzf ... -C examples/data`.) Each folder
holds `config.json` (the settings of the paper's run), the exposures (including
the noise-free twin and injected-transient arrays for the two Roman
simulations), the PSF grids, `expected.json` (the numbers of the paper's run),
and `manifest.json` (SHA-256 checksums).

## The two routes

The JWST cases use UNDULA's Level-2 workflow (`undula.workflow`), which reads
calibrated files with SCI, ERR, DQ, AREA and VAR_* extensions. The Roman cases
build the exposures from arrays (`undula.ReferenceExposure`,
`undula.ScienceExposure`) and call the fit, the subtraction, the whitening and
the photometry one by one: the route for data that does not come as
JWST-style files.
