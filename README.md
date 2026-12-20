<p align="center">
  <img src=".github/undula-banner.svg" alt="UNDULA logo" width="1440">
</p>

<p align="center">
  <a href="https://thomasvrussell.github.io/undula-doc/"><img src="https://img.shields.io/badge/docs-undula--doc-bc4c4c" alt="Documentation"></a>
  <a href="https://thomasvrussell.github.io/undula-doc/installation/"><img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD%203--Clause-555555" alt="BSD 3-Clause License"></a>
</p>

# UNDULA

*Undersampled Native-pixel Differencing Using a Linear Algorithm*

**UNDULA** (from Latin *undula*, "little wave") is a Python package for bias-controlled difference imaging and high-precision transient photometry on native detector pixels without resampling, built for **Roman WFI**, **JWST/NIRCam**, and other undersampled space-based observations in applications such as Type Ia supernova cosmology. It fits a static scene in a Fourier basis on a shared plane through reference-only or joint constructions to deliver locally whitened difference images and covariance-aware linear photometry on GPU and CPU backends.

## Documentation

Full documentation, interactive guides, tutorials, and API reference are available at:

**https://thomasvrussell.github.io/undula-doc/**

- **[Overview](https://thomasvrussell.github.io/undula-doc/overview/):** native-pixel formulation, reference-only and joint constructions, and Roman WFI and JWST/NIRCam results
- **[How It Works](https://thomasvrussell.github.io/undula-doc/how-it-works/):** interactive visual walkthrough of UNDULA's native-pixel forward model
- **[Installation](https://thomasvrussell.github.io/undula-doc/installation/):** CPU and GPU setup and environment configuration
- **[Tutorials](https://thomasvrussell.github.io/undula-doc/tutorials/):** quickstart and step-by-step Roman WFI and JWST/NIRCam notebooks
- **[API Reference](https://thomasvrussell.github.io/undula-doc/api/):** end-to-end Level-2 workflow and modular Python API

## Citing

If you use UNDULA in your research, please cite:

> **Bias-Controlled Difference Imaging for Undersampled Space-Based Observations**, Lei Hu et al. (2026).

See [`CITATION.cff`](CITATION.cff) or the [citation page](https://thomasvrussell.github.io/undula-doc/citing/) for BibTeX metadata.

## Contact & License

- **Author:** Lei Hu (`leihu@sas.upenn.edu` · `astroleihu@gmail.com`)
- **License:** Copyright © 2026 Lei Hu. Released under the [BSD 3-Clause License](LICENSE).
