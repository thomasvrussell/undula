<p align="center">
  <img src=".github/undula-banner.svg" alt="UNDULA logo" width="1440">
</p>

# UNDULA 0.7.6

**Undersampled Native-pixel Differencing Using a Linear Algorithm**

UNDULA models the static sky in Fourier modes and fits each exposure through its
own WCS and effective PSF. It implements both the **reference-only construction**
and the **joint construction** of Hu et al. (2026), with covariance-aware
photometry on the delivered difference image. No input pixel is resampled.

The matrix-free solver runs in double precision on an NVIDIA GPU, the route for
real data. Roman WFI, JWST and other undersampled imaging motivate the
framework.

The [0.7.6 release](CHANGELOG.md) (2026-12-15) leaves the estimator, local
whitening and photometry unchanged.

## Install

Use Python 3.10 or newer. From the repository root, set up the Roman CPU
quickstart with

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[fast,fits]'
python -c "import undula; print(undula.__version__)"
```

For all Roman and JWST examples, use `'.[fast,stpsf]'` on CPU or
`'.[fast,gpu,stpsf]'` on an NVIDIA GPU with CUDA 12. Add
`python -m pip install matplotlib jupyter` for plots and notebooks.

With cached exposure responses, the 512 × 512 core run takes 50–96 s on
one A100 GPU. The delivered difference image is ready after 20–41 s,
before photometry (Hu et al. 2026, Sec. 9.1, Figure 6b).

## Examples

```bash
mkdir -p examples/data
curl -fL https://github.com/thomasvrussell/undula-data/releases/download/v1.0.0/undula-example-roman_reference_only.tar.gz \
  | tar -xz -C examples/data
python examples/run_example.py roman_reference_only
```

This quickstart runs the paper's Roman reference-only demonstration, with all
its exposures, on a CPU on a 128 × 128 tile (no GPU required; ~3 GB of memory).
Four notebooks in `examples/` walk through the main Roman and JWST
reference-only and joint demonstrations. They draw the corresponding UNDULA
rows of Figures 3 and 5 and show full-field, whitening and Monte Carlo
diagnostics. See [examples/README.md](examples/README.md) for data, results
and the fifth paper benchmark, Roman reference-only with one reference.

## Author, citation and license

UNDULA is developed by **Lei Hu**. If you use it, cite Hu et al. (2026),
*Bias-Controlled Difference Imaging for Undersampled Space-Based Observations*.
See [CITATION.cff](CITATION.cff) for citation metadata.

Copyright © 2026 Lei Hu. Licensed under the
[BSD 3-Clause License](LICENSE) (`BSD-3-Clause`).
