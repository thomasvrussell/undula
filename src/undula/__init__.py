r"""UNDULA: scene-blind bias-controlled difference imaging on native pixels.

Implements the estimator of Hu et al. (2026), "Bias-Controlled Difference
Imaging for Undersampled Space-Based Observations". A static scene represented
by a finite Fourier mode set on a shared tangent plane is fitted via
generalized least squares through each exposure's own WCS and effective PSF,
rendered onto the native science pixels, and subtracted without resampling any
input pixel. Under the exact solution choice the difference is unbiased when
``Null(A) <= Null(B)`` (Sec. 3.1); the regularized fit computed here (Sec. 5)
controls static-scene bias via ``(lambda, k)`` (Sec. 3.6).

Constructions
-------------
- Reference-only (`fit_reference`, Secs. 3 and 5): fits the static scene to
  reference exposures alone.
- Joint (`fit_joint`, Secs. 4 and 5): includes science exposures in the fit
  while profiling out each member's adopted template triplet
  (Eq. "joint-tangent-columns") via the weighting operator of
  Eq. "joint-deflated-precision".

Both constructions use ridge regularization with iterated-Tikhonov refinement
(Secs. 3.2, 4.1, 5.3) and matrix-free uncertainty propagation through the
actions of Table 1 (Sec. 5). Cross-epoch flux covariances (Eqs. "crossepoch",
"joint-crossepoch") are estimated via Monte Carlo (Sec. 5.7).

Module Overview
---------------
- ``modes``, ``geometry``, ``nufft``, ``response``, ``noise`` :
  Tangent-plane geometry, retained Fourier modes, NUFFT backends, SVD
  ePSF compression, and per-pixel noise models.
- ``operators``, ``solve``, ``reference``, ``joint`` :
  Matrix-free response/normal operators, preconditioned CG with refinement
  (``Q_{lam,k}``), and reference-only / joint scene fits.
- ``difference``, ``detection``, ``whitening``, ``exact_whitening`` :
  Native subtraction, complete-response detection scores, production
  local-stationary whitening (Sec. 5.5, check in Sec. 6.2) / identity mode,
  and exact Lanczos/dense whitening baselines (Secs. 3.5, 4.4).
- ``photometry``, ``mc``, ``diagnostics``, ``oracle`` :
  Matrix-free difference covariances (Sec. 5.4), covariance-aware photometry
  and S/N retention (Secs. 3.4, 4.3, 5.6), Monte Carlo noise propagation and
  leverage scores (Secs. 5.7, 6.1), bias diagnostics, and dense test oracles.
- ``preparation``, ``io/``, ``workflow``, ``policy`` :
  ePSF preparation, WCS offset handling, level-2 FITS/STPSF/position I/O,
  end-to-end workflows (Sec. 5 (sec:computation)), and production policies.

Notes
-----
In ``Paper`` docstring blocks, the paper's bullet accent is written
``X^\bullet`` and its fitted-exposure label ``\mathscr b``. Importing
``undula`` remains lightweight (NumPy only; CuPy/cuFINUFFT, Astropy, and
GalSim are optional or imported lazily).
"""

__version__ = "0.7.5"

from ._banner import set_banner_enabled
from .detection import DetectionResult, score_map, score_positions
from .diagnostics import build_scene_fit_operators, fitted_scene_bias, fitted_scene_bias_noise
from .difference import DifferenceResult, ScienceExposure, subtract
from .exact_whitening import WhitenedFrame, WhitenedStamp, whitened_frame, whitened_stamp
from .geometry import AffineMapping, DistortedMapping, ExposureGeometry, WCSMapping
from .joint import (
    JointSceneModel,
    WeightedScienceExposure,
    fit_joint,
)
from .mc import CovarianceDisk, NoiseEnsemble, draw_ensemble, noise_absorption
from .modes import ModeSet
from .noise import DiagonalNoise
from .photometry import (
    PhotometryResult,
    PhysicalDifferenceCovariance,
    SceneIndependentDifferenceCovariance,
    covariance_solve,
    delivered_variance,
    measure_flux,
    physical_flux_variance,
    physical_retention,
    support_weight,
    transformed_weight,
)
from .reference import ReferenceExposure, SceneFitConfig, SceneModel, fit_reference
from .response import (
    ConstantTransfer,
    EPSFTransfer,
    GriddedEPSFTransfer,
    VaryingTransfer,
    consistent_transfer,
    exact_centered_transfer,
    first_moment,
    windowed_centroid,
)
from .solve import ConvergenceError
from .whitening import (
    SCIENCE_SIDE_TRANSFORMATIONS,
    IdentityTransform,
    WhiteningTransform,
    WindowKernels,
    WindowTiling,
    delivered_difference,
    kernel_spectrum,
    sample_window_kernels,
    whitening_check,
    whitening_residual,
    window_tiling,
)
from .whitening import (
    background_whitening_check as background_whitening_check,
)

__all__ = [
    "set_banner_enabled",
    "ConstantTransfer",
    "ConvergenceError",
    "CovarianceDisk",
    "DiagonalNoise",
    "SceneIndependentDifferenceCovariance",
    "PhysicalDifferenceCovariance",
    "DifferenceResult",
    "ExposureGeometry",
    "JointSceneModel",
    "WindowKernels",
    "ModeSet",
    "NoiseEnsemble",
    "PhotometryResult",
    "ReferenceExposure",
    "SceneModel",
    "SceneFitConfig",
    "ScienceExposure",
    "VaryingTransfer",
    "WhitenedFrame",
    "WhitenedStamp",
    "covariance_solve",
    "noise_absorption",
    "draw_ensemble",
    "fit_joint",
    "fit_reference",
    "measure_flux",
    "sample_window_kernels",
    "WhiteningTransform",
    "WindowTiling",
    "window_tiling",
    "delivered_difference",
    "whitening_check",
    "background_whitening_check",
    "whitening_residual",
    "kernel_spectrum",
    "transformed_weight",
    "support_weight",
    "delivered_variance",
    "physical_flux_variance",
    "subtract",
    "whitened_frame",
    "whitened_stamp",
    "__version__",
    "build_scene_fit_operators", "fitted_scene_bias", "fitted_scene_bias_noise",
    "AffineMapping", "DistortedMapping", "WCSMapping",
    "EPSFTransfer", "GriddedEPSFTransfer", "consistent_transfer", "exact_centered_transfer",
    "windowed_centroid", "first_moment",
    "IdentityTransform", "SCIENCE_SIDE_TRANSFORMATIONS",
    "WeightedScienceExposure", "physical_retention",
    "DetectionResult", "score_map", "score_positions",
]

from .preparation import (
    PreparedResponse,
    WCSOffsetVector,
    measure_wcs_offset_vector,
    prepare_response,
)

__all__ += ["PreparedResponse", "WCSOffsetVector",
            "prepare_response", "measure_wcs_offset_vector"]

_RENAMED = {
    "whitened_image": "delivered_difference",
    "LocalCovariance": "WindowKernels",
    "probe_local_covariance": "sample_window_kernels",
    "exact_profile_factor": "exact_centered_transfer",
}


def __getattr__(name):
    if name in _RENAMED:
        raise AttributeError(
            f"module 'undula' has no attribute {name!r}: "
            f"{name} was renamed to {_RENAMED[name]}"
        )
    raise AttributeError(f"module 'undula' has no attribute {name!r}")
