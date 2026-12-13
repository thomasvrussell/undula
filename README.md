<p align="center">
  <img src=".github/undula-banner.svg" alt="UNDULA logo" width="1440">
</p>

# UNDULA 0.7.5

**Undersampled Native-pixel Differencing Using a Linear Algorithm**

UNDULA models the static sky in Fourier modes and fits each exposure through its
own WCS and effective PSF. It implements both the **reference-only construction**
and the **joint construction** of Hu et al. (2026), with covariance-aware
photometry on the delivered difference image. No input pixel is resampled.

The matrix-free solver runs in double precision on an NVIDIA GPU, the route for
real data. Roman WFI, JWST and other undersampled imaging motivate the
framework.

The [changes in 0.7.5](CHANGELOG.md) (2026-12-12) concern the compilation and
application of the responses, local whitening and photometry. The estimator
and the stopping rule of the scene fit are unchanged.

## Install

Python 3.10 or newer and, for real data, an NVIDIA GPU with CUDA 12 are
required. From this repository's root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[fast,gpu]'
python -c "import undula; print(undula.__version__)"
```

Without a GPU, install `'.[fast]'` for small tiles, tests and the CPU
quickstart below. On one A100 GPU, a 512 × 512 scene fit, local whitening and
covariance-aware photometry take 55–105 s once exposure responses are
compiled, with the delivered difference image ready after 22–47 s (Sec. 9 of
Hu et al. 2026).

## Examples

```bash
mkdir -p examples/data
curl -fL https://github.com/thomasvrussell/undula-data/releases/download/v1.0.0/undula-example-roman_reference_only.tar.gz \
  | tar -xz -C examples/data
python examples/run_example.py roman_reference_only
```

This quickstart runs the paper's Roman reference-only demonstration, with all
its exposures, on a CPU on a 128 × 128 tile (no GPU required; ~3 GB of memory).
Four notebooks in `examples/` follow the paper's four demonstrations (Roman
and JWST, reference-only and joint construction) step by step, drawing each
case's UNDULA row from Figure 3 or Figure 5 along with full-field, whitening,
and Monte Carlo diagnostics, on a CPU or at full size on a GPU; see
[examples/README.md](examples/README.md) for the data and the results.

## Author, citation and license

UNDULA is developed by **Lei Hu**. If you use it, cite Hu et al. (2026),
*Bias-Controlled Difference Imaging for Undersampled Space-Based Observations*.
See [CITATION.cff](CITATION.cff) for citation metadata.

Copyright © 2026 Lei Hu. Licensed under the
[BSD 3-Clause License](LICENSE) (`BSD-3-Clause`).
