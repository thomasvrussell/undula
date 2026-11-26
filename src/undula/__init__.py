"""UNDULA: scene-blind unbiased difference imaging on native detector pixels.

UNDULA implements the estimator of Hu et al. (2026), "Unbiased Difference
Imaging for Undersampled Space-Based Observations": a static scene,
represented by a finite set of Fourier modes on a shared tangent plane,
is fitted by generalized least squares through each exposure's own WCS
and effective PSF, then rendered through the science exposure's response
and subtracted.  No input pixel is ever resampled; with the exact
solution choice the difference is unbiased for every static scene when
Null(A) lies in Null(B) (Sec. 3.1), and the regularized fit computed here
(Section 5) keeps its bias controlled by (lambda, k) (Sec. 3.6).  Two
constructions are implemented in parallel:

* the REFERENCE-ONLY construction (paper Section 3, computed as in
  Section 5): the scene is fitted to the reference exposures alone --
  ``fit_reference``;
* the JOINT construction (paper Section 4, computed as in Section 5): the science
  exposures join the fit, each with the three amplitudes of its adopted
  template triplet (Eq. "joint-tangent-columns") profiled out exactly
  through the weighting operator of Eq. "joint-deflated-precision"
  -- ``fit_joint``.  The triplet is the only supported template set.

Both deliver a regularized fit (ridge + iterated-Tikhonov refinement,
Sections 3.2, 4.1 and 5.3) whose statistics -- difference covariance,
covariance-aware photometry, S/N retention, scene-independent
whitening -- are propagated matrix-free through the actions of Table 1
(Section 5); the cross-epoch flux covariances of Eqs. "crossepoch" /
"joint-crossepoch" are estimated by the Monte Carlo ensemble of Sec. 5.7.

Reading order (each module's docstring states the equations it implements):

    modes.py       -- the fundamental tile and retained Fourier mode set
    geometry.py    -- exposure geometry on the shared tangent plane
    nufft.py       -- NUFFT backends (finufft / cufinufft / pure-numpy)
    response.py    -- pixel response transfer, SVD-compressed varying ePSF
    noise.py       -- per-pixel diagonal scene-independent and physical
                      variances, and masks
    operators.py   -- matrix-free response operators A, B and diagonals
    solve.py       -- preconditioned CG, ridge, refinement, Q_{lam,k}
    reference.py   -- the reference-only static-scene fit
    joint.py       -- the joint static-scene fit (the weighting operator M)
    detection.py   -- complete-response scores at arbitrary trial positions
    difference.py  -- rendering onto the science exposure; the difference
    photometry.py  -- difference covariances (Sec. 5.4), covariance-aware
                      flux and zeta (Sec. 3.4), the computable weight of
                      Sec. 5.6
    mc.py          -- Monte Carlo noise propagation (Sec. 5.7) and the
                      leverage score (Sec. 6.1)
    whitening.py   -- the local-stationary whitening of Sec. 5.5 (the
                      adopted V-bullet), built deterministically from
                      exact covariance columns, its
                      check (Sec. 6.2), the identity V = I of the
                      workflow's second mode, and the detection imagery
                      (beyond the paper); the ensemble-measured estimator
                      is used only for validation
    exact_whitening.py -- the exact whitening of Secs. 3.5 and 4.4 (full-frame
                      Lanczos + dense stamps): certification baselines
    diagnostics.py -- the flux bias of the delivered difference at the
                      fitted scene (beyond the paper) and the static-scene
                      fit's operators at explicitly fixed settings
    oracle.py      -- dense reference implementations (for tests)
    io/            -- optional adapters (FITS / astropy WCS / gridded ePSF);
                      io/level2.py reads calibrated level-2 products
                      (its pieces are in io/_level2/)
    workflow.py    -- the end-to-end level-2 flow: the computational flow
                      of Section 5 (sec:computation; companion note
                      action_flow, Parts II / III) at the JWST
                      test-bed settings; its pieces are in _workflow/

`import undula` loads only NumPy among the dependencies. GPU support
requires the optional CuPy and cuFINUFFT packages. Astropy and GalSim
are imported only where needed.
"""

__version__ = "0.5.2"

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
    exact_profile_factor,
    first_moment,
    windowed_centroid,
)
from .solve import ConvergenceError
from .whitening import (
    SCIENCE_SIDE_TRANSFORMATIONS,
    IdentityTransform,
    LocalCovariance,
    WhiteningTransform,
    WindowTiling,
    kernel_spectrum,
    probe_local_covariance,
    whitened_image,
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
    "LocalCovariance",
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
    "probe_local_covariance",
    "WhiteningTransform",
    "WindowTiling",
    "window_tiling",
    "whitened_image",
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
    "EPSFTransfer", "GriddedEPSFTransfer", "consistent_transfer", "exact_profile_factor",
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
