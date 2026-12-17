# UNDULA Examples

This directory contains four Jupyter notebooks (`*.ipynb`) and a command-line script (`run_example.py`) reproducing the simulated **Roman WFI** and calibrated **JWST/NIRCam** demonstrations of Hu et al. (2026).

| Case | Dataset | Construction | Interface |
|---|---|---|---|
| `roman_reference_only` | Simulated Roman WFI F106 (8 references, 1 science epoch) | Reference-only (Figure 3a) | Array API |
| `roman_joint` | Simulated Roman WFI F106 (1 reference, 6 science epochs) | Joint (Figure 3b) | Array API |
| `jwst_reference_only` | JWST/NIRCam F090W, AT 2022aewf (13 references, 1 science exposure) | Reference-only (Figure 5a) | `undula.workflow` (FITS) |
| `jwst_joint` | JWST/NIRCam F090W, SN 2023adto (1 reference, 12 science exposures) | Joint (Figure 5a) | `undula.workflow` (FITS) |

* **Roman examples (`roman_*.ipynb`):** Demonstrate UNDULA's array interface (`ReferenceExposure`, `ScienceExposure`, `fit_reference` / `fit_joint`, `subtract`, `WhiteningTransform`, and `support_weight`), including noise-free twin fits that measure deterministic host-subtraction residuals and photometric bias.
* **JWST examples (`jwst_*.ipynb`):** Demonstrate UNDULA's Level-2 FITS workflow (`undula.workflow`), reading calibrated NIRCam cutouts (`SCI`, `ERR`, `DQ`, `AREA`, and `VAR_*` extensions) and writing FITS difference, residual, and weight products.

## Installation and Data

Install UNDULA from the repository root (Python 3.10+):

```bash
# CPU (macOS and Linux)
pip install -e '.[fast,stpsf]'

# Optional: notebooks and plotting
pip install matplotlib jupyter

# Optional: NVIDIA GPU support (requires system CUDA 12 runtime libraries,
# e.g. libcudart.so.12, libcufft.so.11, and libcusolver.so.11)
pip install -e '.[fast,gpu,stpsf]'
```

Download and unpack the four example datasets (328–656 MB compressed per case) from the [`undula-data` v1.0.0 release](https://github.com/thomasvrussell/undula-data/releases/tag/v1.0.0):

```bash
mkdir -p examples/data
for case in roman_reference_only roman_joint jwst_reference_only jwst_joint; do
  curl -fL "https://github.com/thomasvrussell/undula-data/releases/download/v1.0.0/undula-example-${case}.tar.gz" \
    | tar -xz -C examples/data
done
```

To run only the quickstart case, download `undula-example-roman_reference_only.tar.gz`. If `undula-data` is accessed while private, download the archives from an authenticated browser session or with `gh release download v1.0.0 --repo thomasvrussell/undula-data -p 'undula-example-*.tar.gz' -D examples/data`, then unpack them into `examples/data/`.

## Running the Notebooks and Command-Line Script

Both the notebooks and `run_example.py` default to the **CPU backend on a `128 × 128` tile** using all exposures (~2–4 GB memory, ~1–3 minutes on an 8-core laptop or workstation). Selecting the **GPU backend** runs the **`512 × 512` tile** used in the paper.

### Notebooks

```bash
jupyter notebook examples/
```

Each notebook's `Settings` cell controls the run configuration and optional diagnostics:
* `BACKEND = "cpu"` (`128 × 128` tile, default) or `"gpu"` (`512 × 512` tile on an NVIDIA GPU).
* `WHITENING_CHECK`: Empirical background pixel lag correlations before and after whitening.
* `VARIANCE_MAP`: 24-draw Monte Carlo variance map of the delivered difference image.
* `LEVERAGE` (joint notebooks): 16-draw joint-fit noise leverage diagnostic.

Set `VARIANCE_MAP = False` and `LEVERAGE = False` for faster interactive runs.

### Command-Line Script

Run any case from the repository root:

```bash
# Default CPU run (128 x 128 tile)
python examples/run_example.py roman_reference_only

# Full paper-tile GPU run (512 x 512 tile)
python examples/run_example.py roman_joint --backend gpu
```

Products (FITS images and `example_result.json`) are written to `example_output/<case>_<backend>_<size>/` or to a custom directory via `--out DIR`. Saved FITS images mark masked pixels as `NaN`; when reloading `photometric_weight.fits` into `physical_retention` or `NoiseEnsemble.flux_variance`, replace non-finite masked entries with `0.0` (e.g., `np.where(np.isfinite(weight), weight, 0.0)`).

### CPU Thread Settings

The example script and notebooks default to `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and `UNDULA_CPU_THREADS=8` when those variables are unset. Set them before starting Python or Jupyter (and restart an existing notebook kernel before re-running), for example:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UNDULA_CPU_THREADS=4 \
  python examples/run_example.py roman_reference_only
```

Lower `UNDULA_CPU_THREADS` on shared machines to match your CPU allocation; setting it to `1` is useful for serial debugging on CPU but runs roughly 4x slower on full examples. (`UNDULA_CPU_THREADS` applies to CPU runs; on `--backend gpu`, host ePSF preparation and JWST exposure loading use up to 8 host workers unless `WorkflowConfig.load_workers` is set lower.) Setting `OPENBLAS_NUM_THREADS` to a value other than `1` causes JWST exposure loading to fall back to serial execution. On the first JWST run, building the Matplotlib font cache can also add several seconds to startup.

## Reference Outputs

At `512 × 512` on a GPU, each case reproduces the supernova measurement from the paper's run. At `128 × 128` on a CPU, all four cases agree with the `512 × 512` measurement within about `0.01 σ`:

| Case | `512 × 512` (Paper / GPU, single draw) | `128 × 128` (CPU default) |
|---|---|---|
| `roman_reference_only` | 23.454 ± 0.033 AB mag (S/N 33.1) | 23.453 ± 0.033 AB mag (0.003 σ) |
| `roman_joint` | 23.431 ± 0.040 AB mag (S/N 27.3) | 23.430 ± 0.040 AB mag (0.010 σ) |
| `jwst_reference_only` | 28.088 ± 0.109 AB mag (S/N 10.0) | 28.089 ± 0.109 AB mag (0.007 σ) |
| `jwst_joint` | 28.451 ± 0.185 AB mag (S/N 5.9) | 28.452 ± 0.185 AB mag (0.008 σ) |

Notes when comparing with the paper:
* **Roman single realization vs. deterministic estimator:** The table above and `expected.json` report the measurement on the single noise realization in the bundle. Figure 3 of Hu et al. (2026) reports the deterministic flux estimator evaluated on the noise-free twin (`23.42 ± 0.03` and `23.42 ± 0.04` AB mag, flux bias `−0.08%` and `+0.04%`, S/N `34.3` and `27.7`); the Roman notebooks compute both. (`config.json` stores the full-precision Roman detector pixel scale and Fourier cutoff, which Table 3 rounds to `0.108"` and `1.40` cyc/unit for display.)
* **JWST spatial cutouts:** The JWST bundles distribute cutouts covering the target tile rather than full `2048 × 2048` detector images. Estimating exposure sky-Poisson and flat-field variance medians on cutouts shifts the SN 2023adto flux by `< 0.003 σ` and its uncertainty by `< 0.2%` relative to full-detector inputs.
