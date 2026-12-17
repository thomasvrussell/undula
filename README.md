<p align="center">
  <img src=".github/undula-banner.svg" alt="UNDULA logo" width="1440">
</p>

# UNDULA: Undersampled Native-pixel Differencing Using a Linear Algorithm

**UNDULA** is an open-source Python package for bias-controlled difference imaging and transient photometry in undersampled space-based observations, such as **Roman WFI** and **JWST/NIRCam**. In this regime, subpixel-phase effects and aliasing break the assumptions of conventional difference-image analysis using image resampling and convolutional PSF matching, introducing systematic photometric biases. UNDULA instead models a latent static scene in a finite Fourier basis on a shared plane, fits it linearly across exposures through each exposure's own WCS and effective PSF (ePSF), and renders the fitted scene directly onto native science pixels for subtraction without resampling.

The formulation accommodates arbitrary pointings, roll angles, field distortion, pixel masks, and spatially or temporally varying ePSFs. Depending on whether science exposures enter the static-scene fit, UNDULA provides two constructions: a **reference-only construction** fitted solely to transient-free exposures without a prior transient position, and a **joint construction** incorporating science exposures by projecting out the transient signal at a given position. From the propagated noise covariance, UNDULA produces locally whitened difference images and measures transient fluxes via covariance-aware linear photometry. The package provides both GPU and CPU backends.

## Installation

UNDULA requires Python 3.10 or newer. To install from source on macOS or Linux (CPU):

```bash
git clone https://github.com/thomasvrussell/undula.git
cd undula
pip install -e '.[fast,stpsf]'
```

Optional dependencies:
* Notebooks and plotting: `pip install matplotlib jupyter`
* NVIDIA GPU acceleration (CUDA 12): `pip install -e '.[fast,gpu,stpsf]'` (requires compatible system CUDA 12 runtime libraries such as `libcudart.so.12`, `libcufft.so.11`, and `libcusolver.so.11`)

## Quickstart and Tutorials

Download the simulated Roman WFI F106 reference-only dataset and run it on the CPU (~1–2 minutes on a laptop, ~3 GB memory):

```bash
mkdir -p examples/data
curl -fL https://github.com/thomasvrussell/undula-data/releases/download/v1.0.0/undula-example-roman_reference_only.tar.gz \
  | tar -xz -C examples/data
python examples/run_example.py roman_reference_only
```

Four Jupyter notebooks in [`examples/`](examples/README.md) cover the Roman WFI and JWST/NIRCam demonstrations from the paper:
* `roman_reference_only.ipynb`: Simulated Roman WFI F106 subtraction and photometry with multiple references.
* `roman_joint.ipynb`: Simulated Roman WFI F106 joint construction with a single reference and multiple science epochs.
* `jwst_reference_only.ipynb`: JWST/NIRCam F090W subtraction and photometry of AT 2022aewf.
* `jwst_joint.ipynb`: JWST/NIRCam F090W joint construction and photometry of SN 2023adto.

See [examples/README.md](examples/README.md) for data download instructions, CPU thread settings, and reference outputs.

## Contact and Citation

* **Author:** Lei Hu (`leihu@sas.upenn.edu` or `astroleihu@gmail.com`)

If you use UNDULA in your research, please cite:

> **Bias-Controlled Difference Imaging for Undersampled Space-Based Observations**, Lei Hu et al. (2026).

Citation metadata are available in [CITATION.cff](CITATION.cff).

## License

Copyright © 2026 Lei Hu. Released under the [BSD 3-Clause License](LICENSE).
