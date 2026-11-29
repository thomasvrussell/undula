"""The configuration of the level-2 workflow (`undula.workflow`).

The product lists and constants, `ExposureSpec` and `WorkflowConfig` with
their validation, and the translation of a configuration into the fit's
`SceneFitConfig` (`_fit_config`) and array module (`_xp`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..geometry import normalize_wcs_position_type
from ..reference import SceneFitConfig
from ..whitening import (
    BEYOND_RANGE_SHARE_MAX,
    MAX_REPROBES,
    PROBE_SPACING_RATIO,
    SCIENCE_SIDE_TRANSFORMATIONS,
    XI_C_FRACTION,
    XI_C_LEAKAGE,
)

#: The products written by default (``WorkflowConfig.products``).  In mode 2
#: (``science_side_transformation="identity"``) ``whitening_kernels`` is not written.
ALL_PRODUCTS = (
    "science",
    "scene_model",
    "native_difference",
    "delivered_difference",
    "difference_bias",
    "photometric_weight",
    "whitening_kernels",
    "mask",
    "science_variance_scene_independent",
    "science_variance_physical",
    "reference_example",
)

#: Products selected explicitly in ``WorkflowConfig.products``.
#: ``whitened_background_std`` is written only to the summary, not a FITS file.
#: ``detection_map`` (available in both modes) is opt-in because the exact
#: score costs one covariance action per candidate position, so a map over a
#: whole frame at the default spacing is expensive; bound it with
#: ``detection_half_width`` or a coarser ``detection_spacing``.
OPTIONAL_PRODUCTS = ("whitened_science", "whitened_scene_model", "covariance_residual",
                     "whitened_background_std", "delivered_transient_model",
                     "delivered_transient_residual", "delivered_difference_variance_mc",
                     "detection_map")

#: The photometric weight of the paper, Sec. 5.6 (the only supported route).
PHOTOMETRY_ROUTES = ("support-cg",)

_SUPERSEDED_ROUTES = ("stationary-kernel", "delivered-physical", "native-diagonal")

#: The science-side transformation of each mode.
_WHITENING, _IDENTITY = SCIENCE_SIDE_TRANSFORMATIONS

#: Default Monte Carlo draw tolerance (fixed 1e-3).
MC_TOL_DEFAULT = 1e-3

#: Image products that require the whitening transformation.
_WHITENED_IMAGES = ("whitened_science", "whitened_scene_model")

_IDENTITY_CHECK_NOTE = (
    "skipped: science_side_transformation='identity' declares V = I, so the native "
    "difference is the delivered difference and there is no whitening for the Sec. 6.2 "
    "check (Eq. 'wc-whitening-error') to check")
_IDENTITY_WHITENING_NOTE = (
    "science_side_transformation='identity': V = I is declared (whitening."
    "IdentityTransform); no window kernels are probed, and the native difference is "
    "the delivered difference")

@dataclass
class ExposureSpec:
    r"""One level-2 exposure and its effective-PSF model(s).

    path             : the calibrated product (SCI/ERR/DQ/VAR_* extensions).
                       A physical file may occur only once among a run's fit
                       inputs, including relative/symlink/hard-link aliases.
                       A joint target may select that same science member.
    epsf_grid        : the exposure's ePSF GRID for the static-scene response
                       (paper Sec. 2: a spatially varying ePSF taken as
                       exactly known, compressed by the SVD of Eq.
                       "static-transfer-compression"): a FITS path in the
                       STPSF ``psf_grid`` / GriddedPSFModel layout, a grid
                       object, or arrays, as `undula.io.level2` reads them.
    stamp            : one oversampled ePSF for a genuinely spatially invariant
                       physical model over the required source domain
                       (``psf_constant=True``; invariant-model experiments/tests).
                       It cannot replace the source-dependent complete receiver
                       kernels of a varying physical field. Without the explicit
                       declaration, a single stamp is refused.
    transient_epsf_grid / transient_stamp : the same for the transient (its
                       SED); default: the static-scene model.
    psf_constant     : declares a genuinely invariant single-stamp physical field;
                       it is not a receiver-local varying-field approximation.
    wcs_position_type : optional for this exposure; None uses
                       WorkflowConfig.wcs_position_type.  What the detector
                       position used by this exposure's WCS is (see there).
    wcs_gaussian_window_r50 : optional for this exposure; None uses
                       WorkflowConfig.wcs_gaussian_window_r50 (itself None:
                       taken from the profile).  Only for
                       wcs_position_type="gaussian-window-centroid".
    psf_source_position : optional source position (detector pixels) of a
                       constant effective PSF. Raw STPSF uses its header
                       position (DET_X, DET_Y). A varying model carries its
                       own source positions.
    wcs_epsf_grid    : the PSF stamps computed for the spectral shape of the
                       WCS reference stars (the note's psi_WCS, Figure 7),
                       required when the WCS position type is a centroid.
                       The WCS offset vector c of this exposure is measured
                       on it, once, and shared by every spectral family. It
                       may be the static grid itself when the two spectral
                       shapes are the same.
    source_field_bounds : calibrated detector pixel-center span, axis-wise
                       ((xmin,xmax),(ymin,ymax)), in the physical grid's original
                       geometric frame. Both static and transient fields use
                       bounded nearest continuation only outside these bounds.
                       Missing on-detector physical grid coverage remains an error.
    extra_mask       : optional external bad-pixel mask (array or FITS path); a NONZERO
                       value marks a pixel as bad (the opposite sense of
                       ``WorkflowConfig.background_mask_path``, which selects pixels).
    label            : free text carried into the summary.
    width_stamp, width_epsf_grid : REMOVED (the PSF-width column is no longer
                       part of this package); a value raises.

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      path        one exposure: reference pixels R_i or science pixels S_\ell, with their
                  noise; flagged pixels are excluded      Eq. 2 (eq:detector-sample),
                                                          Eq. 6 (eq:S-detector)
      epsf_grid, stamp  the effective kernel \kappa of the static sky (a grid: spatially
                  varying, sampled at each kernel sample's source coordinate;
                  a stamp: a genuinely invariant physical model), which enters as the
                  centered transfer function W_{i\alpha} (the profile factor of Eq. 108) and
                  its compression   Eqs. 108 (eq:static-centered-transfer),
                                    109 (eq:static-transfer-compression);
                  science exposure  Eqs. 110 (eq:science-centered-transfer),
                                    111 (eq:science-transfer-compression)
      transient_epsf_grid, transient_stamp  the transient's kernel \mathring\kappa_\ell, from
                  which the adopted template triplet T_{\ell c} is built
                  Eq. 6 (eq:S-detector), Eq. 17 (eq:joint-tangent-columns)
    The WCS position type is a statement about how the WCS was made. The WCS
    offset vector computed from it is a model quantity (the note's Figure 7),
    not an empirical calibration of the WCS.

    Removed arguments (passing one raises as an unknown argument):
    ``psf_gauge`` and ``reference_displacement``, which offered no choice,
    and ``reference_estimator`` / ``reference_r50``, now
    ``wcs_position_type`` / ``wcs_gaussian_window_r50``.
    """

    path: str
    stamp: object = None
    transient_stamp: object = None
    extra_mask: object = None
    label: str = ""
    epsf_grid: object = None
    transient_epsf_grid: object = None
    wcs_epsf_grid: object = None  # PSF stamps for the WCS reference stars' spectral shape
    psf_constant: bool = False
    wcs_position_type: str | None = None        # None: WorkflowConfig.wcs_position_type
    wcs_gaussian_window_r50: float | None = None  # None: WorkflowConfig's
    psf_source_position: object = None
    source_field_bounds: object = None

    def __post_init__(self):
        self.wcs_position_type = normalize_wcs_position_type(
            self.wcs_position_type, allow_none=True, what="ExposureSpec.wcs_position_type")
        if self.wcs_gaussian_window_r50 is not None:
            self.wcs_gaussian_window_r50 = float(self.wcs_gaussian_window_r50)
            if not math.isfinite(self.wcs_gaussian_window_r50) or self.wcs_gaussian_window_r50 <= 0:
                raise ValueError("wcs_gaussian_window_r50 must be positive and finite, or None")
            if self.wcs_position_type not in (None, "gaussian-window-centroid"):
                raise ValueError("wcs_gaussian_window_r50 belongs to "
                                 "wcs_position_type='gaussian-window-centroid'")


@dataclass
class WorkflowConfig:
    r"""All policies of the flow.

    The fit defaults are ``L=256``, ``cutoff=1.25``, ``ridge=0.004`` and
    ``refine=1`` (lambda = 0.004 relative to the mean band diagonal of H,
    k = 1 -- the relative ridge and refinement count of the paper's
    reference-only demonstrations in Secs. 7.2 and 8.2; the demonstrations
    use 512-pixel tiles, and the joint demonstrations the relative ridge
    0.0063), ``maxiter=3000``, in double precision. ``fast=True``
    and mixed diagnostics are rejected.

    Tolerances.  A conjugate-gradient solve stops when its residual falls
    below ``tol`` relative to the right-hand side, and the error left in a
    mode is the residual divided
    by the mode's eigenvalue in the ridged normal matrix; for the modes
    whose eigenvalue of H lies below the ridge lambda (the weakly
    constrained modes the regularized choice of Sec. 3.2 exists for) the
    relative error can therefore reach

        ||error|| / ||solution|| <~ tol / (lambda / s-bar),
        s-bar = the mean diagonal of H,

    which is of order one at tol = 1e-6 with the relative ridge 1e-6
    (producing tens-of-sigma artifacts in the native difference on
    weakly constrained tiles).  So ``tol=None``
    follows the relative ridge, tol = min(1e-6, 1e-3 x ridge) (1e-6 at the
    default ridge 0.004, matching Sec. 8.2; 1e-9 at ridge 1e-6).  The Monte Carlo draws,
    which render the solution map applied to the noise directly, use the
    fixed draw tolerance ``mc_tol=None`` -> 1e-3.  At ``ridge=0`` the
    fit-tolerance rule gives no tolerance: pass ``tol`` explicitly
    (``mc_tol=None`` still resolves to 1e-3).
    The library's own defaults
    (``SceneFitConfig.tol``, ``SceneModel.default_solve_tol``) are not
    changed by this rule.
    The given values remain in ``tol`` and ``mc_tol``; the numerical values
    used by the workflow are ``resolved_tol`` and ``resolved_mc_tol``.
    Replacing the configuration with a different ridge recomputes defaults.

    The science-side transformation: ``science_side_transformation`` =
    "scene-independent-whitening" (default, mode 1: the paper's flow) or
    "identity" (mode 2: V = I
    declared, the native difference IS the delivered difference; see the
    module docstring).

    Whitening (Sec. 5.5): ``xi_c=None`` (default) lets
    `sample_window_kernels` infer the correlation range xi_c of C from the exact
    covariance columns it computes (the smallest Chebyshev lag beyond which a
    column keeps at most ``xi_c_leakage`` (default 1e-2) of its absolute
    covariance mass; the largest range over every column wins; batched probes
    are separated by int(``probe_spacing_ratio`` xi_c), default ratio 2.5,
    never below 2 xi_c + 2); ``window=None`` (default) then chooses the window side
    w = min(max(``window_min``, 4 xi_c), frame side), stride s = w - 2 xi_c;
    a given ``window`` (or ``xi_c``) is checked against the paper's
    constraints.  ``beyond_range_share_max`` sets the warning limit on the
    share of a covariance column beyond xi_c (one warning above it;
    recorded).  For a joint-fit member, ``transient_exclusion_radius``
    (shared-plane coordinate units, matching ``support_radius``; default
    ``None`` -> ``max(4.0, 1.5 * foot)`` from the 1e-3-of-peak radius of the
    adopted transient template; ``0`` disables) skips probe candidates near
    the adopted transient position so the window kernels sample the
    background covariance rather than the template-deflated core; if a tile
    or window is small enough that the exclusion disk exhausts a window's
    interior box (or window), a warning is logged and recorded in
    ``summary['whitening']['transient_exclusion']``.

    The products ``photometric_weight``, ``whitening_kernels`` and
    ``difference_bias`` remain on by default, with ``leverage_n_mc=16``
    for a joint member. Expensive QC is opt-in: ``whitening_check=False``,
    ``bias_cap=False``, and neither the ``delivered_difference_variance_mc`` nor
    the ``detection_map`` product (the exact detection map costs one covariance
    action per candidate position).
    Selecting that product enables ``n_mc=24`` full-frame draws by default,
    including every reference and science image; ``n_mc=0`` disables it.
    Cropped MC products and single/mixed precision are rejected.
    ``background_whitening_check=True`` enables source-masked background moments
    and unclipped lag correlations without covariance actions (mode 1 only),
    independently of the operator check. ``background_mask_path`` supplies a mask
    that SELECTS the background: a finite value > 0 marks a background pixel (the
    opposite sense of ``ExposureSpec.extra_mask``, where nonzero marks a bad pixel);
    otherwise the fitted-scene MAD, source dilation and catalogue-centred exclusion
    disk define it. The optional ``whitened_background_std`` product enables the
    same channel and adds its separate legacy clipped-scatter summary.
    With ``bias_cap_radius=32``, the optional bias diagnostic samples 32 seeded
    positions in a science-pixel disk about the initial position, a local sampled
    maximum, not a tile-wide cap. With no radius the full field sweep is retained.

    Positions: the joint construction takes its adopted position(s) from
    outside (Sec. 2.3: "an external measurement"):
    ``x0_plane`` (one common plane position or one per science exposure)
    or ``x0_sky`` ((ra, dec) or one pair per exposure, converted through
    the tile).  The reference-only construction measures at the target's
    catalogue position (the tile centre) unless ``x0_plane`` / ``x0_sky``
    is given.

    ``wcs_position_type`` says what the detector position used by the WCS of
    the Level-2 products is (eta in Figure 7 of the space-telescope note; "the
    type of eta").  Required, no default:

      "gaussian-window-centroid"  the WCS was fitted to Gaussian-windowed
                                  centroids of stars (SExtractor's windowed
                                  positions and the like)
      "first-moment-centroid"     the WCS was fitted to first-moment
                                  centroids of stars
      "chief-ray"                 the WCS uses the reference chief-ray landing
                                  point, as in a simulation whose WCS is
                                  computed from the geometry

    If the WCS was fitted by PSF fitting, pick the type of the origin of the
    PSF model that was fitted: "chief-ray" for an STPSF model, whose origin
    is the reference chief-ray landing point; the matching centroid type for
    an empirical PSF that was centred on its own centroid.

    For a centroid type each exposure's WCS offset vector c is measured, by
    that type's estimator, on its ``ExposureSpec.wcs_epsf_grid`` (the PSF
    stamps for the spectral shape of the WCS reference stars, independent of
    the static and transient spectra), and the exposure's geometry becomes
    the reference chief-ray projection S = W o H.  For "chief-ray", c = 0 and
    nothing is measured.  PSF arrays are never moved.  An ExposureSpec may
    override the type for its own exposure.
    ``psf_transport_rank``, ``psf_transport_tol`` and ``psf_transport_grid``
    control the existing numerical response compression for both static and
    transient families, whether supplied as stamps, physical field grids or
    prepared products. Defaults remain None, 1e-4 and 12. These controls do not
    generate optical PSFs, change physical field nodes, or select regularization.
    An explicit rank must still be checked against the measured representation
    error; requesting a rank does not certify that error meets the tolerance.

    ``wcs_gaussian_window_r50`` sets the window of "gaussian-window-centroid":
    the Gaussian window has a full width at half maximum of 2 r50 (native
    pixels), SExtractor's convention for its windowed positions.  None takes
    r50 from the profile itself.  "first-moment-centroid" uses the profile's
    finite support and has no window.  All spectral families share the one
    geometry and keep their own effective PSFs.  The geometric solid angles
    of the pixels stay fixed.  A finite PSF stamp is never divided by its
    sum.  The stamp-sum record is a representation diagnostic, not a
    renormalization.

    Detection is a score at a trial source coordinate, not an additional image
    exposure. ``detection_spacing`` is any positive finite number of native
    detector pixels (default 0.25); the exact plane and detector coordinates
    accompany the image. Smaller spacing increases candidate evaluations,
    not the number of independent measurements. Scores use the complete
    response and physical propagated variance under the same frozen fit and
    science-side transformation. They are pointwise significance values;
    searching many correlated positions needs separate false-alarm calibration.

    Further options:

      fitted_scene_bias_noise  True propagates the physical noise of the fitted-scene bias
                               at the production weight (deterministic adjoint; beyond the
                               paper)
      bunit                    the image unit, a surface brightness (default "MJy/sr");
                               only MJy/sr converts to Jy and AB magnitudes
      published_mag            a literature magnitude, copied into the summary for comparison
      psf_broaden              test knob: an extra Gaussian sigma (native px) on every PSF
                               stamp
      cutout_margin            the reported science cutout has the native side
                               L - 2 ``cutout_margin`` (default 0); outside-tile cells masked
      gpu                      True runs the fit on a GPU (CuPy arrays, GPU NUFFTs);
                               ``gpu_devices`` acts only then
      allow_unconverged        True marks an unconverged product instead of raising
                               ``solve.ConvergenceError``; no ``fluxerr`` is quoted from it
      detection_half_width     bounds the ``detection_map`` grid to a square of this half
                               width (native detector pixels, a multiple of
                               ``detection_spacing``) about the adopted position; None (the
                               default) covers the whole frame

    Paper
    -----
    Sec. 5 (sec:computation), Matrix-Free Computation.
      L, cutoff   the tile side L and the cutoff \nu_c of the mode set \mathcal F_L
                                                                  Eq. 9 (eq:modelist)
      ridge       \lambda, relative to the mean band diagonal of H_{\oslash}, the convention of
                  the paper's demonstration sections; Secs. 2-6 write an absolute \lambda (the
                  absolute value is the fit record's ``lambda_abs``)
                  Eq. 30 (eq:static-ridged-normal-matrix), Eq. 81 (eq:joint-ridged-normal-matrix)
      refine      k, the refinement rounds   Eq. 31 (eq:static-refinement),
                                             Eq. 82 (eq:joint-refinement)
      science_side_transformation  V: "scene-independent-whitening" is the paper's
                  \mathcal V^\bullet_{\oslash}   Eq. 142 (eq:adopted-whitening-action);
                  "identity" is V = I (mode 2, beyond the paper)
      window, window_min, xi_c  \mathsf w and \xi_{\rm c}
                  Eq. 131 (eq:retained-lags), Eq. 134 (eq:window-parameters)
      n_probe     the first probe pixels of each \mathsf S_n(\bm\xi)  Eq. 143 (eq:sampled-kernel)
      whitening_check, whitening_check_per_class  the check of \mathscr E_{\oslash} at a
                  pixel sample                                    Eq. 157 (eq:wc-whitening-error)
      support_radius, support_iterations  the radius of \mathsf S_b and the few CG
                  iterations of the photometric columns        Eq. 149 (eq:photometric-columns)
      n_mc, mc_seed  the Monte Carlo realizations                 Sec. 5.7 (sec:monte-carlo)
      leverage_n_mc  N_{\rm MC} of the leverage score \mathscr L_b  Eq. 156 (eq:mc-leverage)
      x0_plane, x0_sky  the adopted transient position \check\xv_{\star,b}
                                                          Eq. 15 (eq:joint-adopted-template)
    Beyond the paper: ``bias_cap`` and ``bias_cap_*`` (this package's optional point-source
      residual sweep over sampled covered tile positions, or in a local disk of radius
      ``bias_cap_radius`` around the adopted position); the correlation-range leakage rule
      (xi_c_leakage = 1e-2; xi_c_fraction
      now bounds only the probe-solve tolerance and the grouped-probe crosstalk warning), the
      probe spacing
      ratio (probe_spacing_ratio = 2.5) and its warning limit
      (beyond_range_share_max); ``transient_exclusion_radius`` (joint-member
      Euclidean PSF-footprint probe exclusion around ``x_adopted``); the
      tolerances (ridge-scaled default for tol, fixed 1e-3 mc_tol default,
      covariance_tol, the maxiter caps); mc_component;
      ``probe_batching`` (the grouped multi-impulse probe evaluation of
      `sample_window_kernels` on the paper's finite-range assumption);
      ``nufft_upsampfac`` (the FINUFFT fine-grid factor of the fit actions:
      1.25 reproduces upsampfac-2 to ~1.7e-8 sigma on the difference image
      and ~7e-11 on a covariance column with lower action cost and ~2.5x less
      plan memory; single precision is not supported) and ``diagnostic_tol``
      (the diagnostics -- the ~0.3%-of-sigma difference bias and its noise
      -- may be solved looser than the fit; None keeps them at ``tol``);
      the performance options ``packed_transforms`` (the packed
      real-structure response actions of `undula.operators`: two rank
      terms share one complex NUFFT per direction where the transport
      field spans a real space; on a GPU and with FINUFFT on the CPU,
      inactive operators keep the general route bit for bit, and a
      monitor lets `undula.operators.check_packed` refuse a run whose
      inputs left the real-scene symmetry), ``gpu_streams`` (CUDA streams shared
      round-robin by all fitted exposures; 0 = off) and
      ``load_workers`` (exposure-loading threads; used only when BLAS is
      provably single-threaded -- module flag ``_BLAS_CONFINED`` or
      OPENBLAS_NUM_THREADS=1 -- otherwise loading stays serial) and
      ``gpu_devices`` (None = one GPU; a list of CuPy device ids starting
      with the selected device spreads the exposure terms of the fit's
      normal action over those GPUs, ``SceneFitConfig.gpu_devices``: the
      same action to NUFFT accuracy, not bit for bit);
      the level-2 reader settings; the PSF and WCS types and their offset
      parameters; the complete-response detection map's peak search radius;
      the products.
    """

    ra: float
    dec: float
    L: int = 256
    cutoff: float = 1.25
    ridge: float = 0.004
    refine: int = 1
    tol: float | None = None     # None -> min(1e-6, 1e-3 * ridge)
    resolved_tol: float = field(init=False)
    # the diagnostics' solves may run looser than the fit (the fitted-scene
    # bias is a 0.3%-of-a-sigma product and its noise a check); None -> tol
    diagnostic_tol: float | None = None
    diagnostic_precision: str = "double"
    resolved_diagnostic_tol: float = field(init=False)
    # FINUFFT fine-grid upsampling for the fit actions: 1.25 reproduces
    # upsampfac-2 columns to ~7e-11 while reducing action cost and plan
    # memory; None = the SceneFitConfig default (2.0).
    nufft_upsampfac: float | None = 1.25
    maxiter: int = 3000
    fast: bool = False
    allow_unconverged: bool = False
    gpu: bool = False
    # GPU / host-parallel performance options (no science change)
    packed_transforms: bool = True   # packed real-structure response actions
    gpu_streams: int = 2             # CUDA streams shared by the fitted exposures
    load_workers: int = 8            # exposure-loading threads when BLAS is confined
    gpu_devices: tuple | None = None  # several GPUs for the normal action (None = one)
    cutout_margin: int = 0  # native reporting side = L - 2 * margin; outside-tile cells masked
    dq_flags: tuple = ("DO_NOT_USE", "OUTLIER")
    noise_policy: str = "components"
    # PSF models and WCS alignment
    stamp_extname: str | None = "OVERDIST"   # HDU of a single stamp file
    grid_extname: str | None = None          # HDU of an ePSF grid file (None: the cube)
    stamp_oversample: int = 4
    stamp_pixel_integrated: bool | None = None  # None: the input's own convention
    stamp_sum_max: float | None = 1.05
    wcs_position_type: str | None = None  # REQUIRED on the level-2 route: no default
    wcs_gaussian_window_r50: float | None = None  # native pixels; None: from the profile
    psf_broaden: float | None = None   # test knob: extra Gaussian sigma (px) on every stamp
    # Numerical transport compression, distinct from physical PSF field nodes.
    psf_transport_rank: int | None = None
    psf_transport_tol: float = 1e-4
    psf_transport_grid: int = 12
    # the science-side transformation (Sec. 3)
    science_side_transformation: str = "scene-independent-whitening"
    # whitening (Sec. 5.5)
    window: int | None = None
    window_min: int = 64
    xi_c: int | None = None
    xi_c_fraction: float = XI_C_FRACTION
    # automatic range: leakage mass <= 1 %; batched probe separation int(2.5 xi_c)
    xi_c_leakage: float = XI_C_LEAKAGE
    probe_spacing_ratio: float = PROBE_SPACING_RATIO
    beyond_range_share_max: float = BEYOND_RANGE_SHARE_MAX
    max_reprobes: int = MAX_REPROBES   # initial probe plus this many updates
    n_probe: int = 1
    transient_exclusion_radius: float | None = None  # joint probe exclusion; None = 1.5 x PSF foot
    covariance_tol: float = 1e-3
    covariance_maxiter: int = 1500
    probe_batching: bool = True   # multi-impulse probing of `sample_window_kernels`
    whitening_check: bool = False      # the Sec. 6.2 check, opt-in QC (mode 1)
    whitening_check_per_class: int = 3
    background_whitening_check: bool = False
    background_mask_path: str | None = None
    background_max_lag: int = 4
    background_source_sigma: float = 5.0
    background_mask_dilation: int = 8
    background_exclusion_radius: float = 32.0
    # photometry (Sec. 5.6: the paper's route only)
    photometry_route: str = "support-cg"
    support_radius: float | None = None  # shared-plane px; None = 1.5 x footprint, >= 4
    support_iterations: int = 3
    detection_spacing: float = 0.25      # native detector pixels; configurable
    detection_half_width: float | None = None
    peak_radius_px: float = 5.0          # detection-map peak search radius, plane px
    peak_radius_arcsec: float | None = None  # overrides peak_radius_px when given
    # Monte Carlo (Sec. 5.7) and leverage (Sec. 6.1)
    n_mc: int = 24
    mc_seed: int = 0
    mc_tol: float | None = None  # None -> 1e-3 fixed
    resolved_mc_tol: float = field(init=False)
    mc_batch: int | None = None
    mc_component: str = "physical"
    mc_cutout_size: int | None = None
    leverage_n_mc: int = 16
    # Conditional noise of the fitted-scene bias at the actual production weight.
    fitted_scene_bias_noise: bool = False
    # bias cap (beyond the paper): opt-in
    bias_cap: bool = False
    bias_cap_n_field: int = 3
    bias_cap_radius: float | None = None
    bias_cap_n_positions: int = 32
    bias_cap_seed: int = 0
    bias_cap_batch: int = 1
    products: tuple = ALL_PRODUCTS
    bunit: str = "MJy/sr"   # a surface-brightness unit: UNDULA takes no count images
    published_mag: float | None = None
    # positions
    x0_plane: tuple | None = None
    x0_sky: tuple | None = None
    position_mode: str = "given"
    # joint construction (the triplet only)

    def __post_init__(self):
        from ..io._level2.products import validate_surface_brightness_unit

        validate_surface_brightness_unit(self.bunit, what="WorkflowConfig.bunit")
        self._resolve_mode()
        self._resolve_products()
        self._resolve_tolerances()
        if self.diagnostic_precision != 'double':
            raise ValueError(
                "only double diagnostic precision is supported; mixed precision is archived"
            )
        if self.fast:
            raise ValueError('fast=True is archived; the workflow is double precision only')
        route = self.photometry_route
        if route != "support-cg":
            if route in _SUPERSEDED_ROUTES:
                raise ValueError(
                    f"photometry_route={route!r} was removed: "
                    "the paper defines one photometric weight, the support-confined "
                    "conjugate-gradient weight of Sec. 5.6 on the physical covariance "
                    "(Eqs. 'photometric-columns', 'local-weight') with the variance of Eq. "
                    "'computable-flux-variance'; the superseded stationary-kernel and "
                    "native-diagonal routes are not part of the paper's software.  Use "
                    "photometry_route='support-cg' (the default)")
            raise ValueError(f"photometry_route={route!r}: the only route is 'support-cg' "
                             "(Sec. 5.6)")
        if self.position_mode != "given":
            if self.position_mode == "measure":
                raise ValueError(
                    "position_mode='measure' was removed: the centroid recipe "
                    "measure_transient_positions is no longer part of this package.  "
                    "The adopted position is an input (Sec. 2.3: "
                    "'obtained either from an external measurement or inferred directly "
                    "from the science data'): pass x0_plane or x0_sky, e.g. from "
                    "a validated single-exposure PSF position fit")
            raise ValueError(f"position_mode={self.position_mode!r}: only 'given' is supported")
        if self.x0_plane is not None and self.x0_sky is not None:
            raise ValueError("pass x0_plane or x0_sky, not both")
        self._resolve_types()
        if self.wcs_gaussian_window_r50 is not None:
            self.wcs_gaussian_window_r50 = float(self.wcs_gaussian_window_r50)
            if not math.isfinite(self.wcs_gaussian_window_r50) or self.wcs_gaussian_window_r50 <= 0:
                raise ValueError("wcs_gaussian_window_r50 must be positive and finite, or None")
        if self.bias_cap_radius is not None:
            if isinstance(self.bias_cap_radius, (bool, np.bool_)):
                raise ValueError('bias_cap_radius must be positive and finite')
            self.bias_cap_radius = float(self.bias_cap_radius)
            if not math.isfinite(self.bias_cap_radius) or self.bias_cap_radius <= 0:
                raise ValueError('bias_cap_radius must be positive and finite')
        if self.transient_exclusion_radius is not None:
            if isinstance(self.transient_exclusion_radius, (bool, np.bool_)):
                raise ValueError('transient_exclusion_radius must be finite and >= 0, or None')
            self.transient_exclusion_radius = float(self.transient_exclusion_radius)
            if (not math.isfinite(self.transient_exclusion_radius)
                    or self.transient_exclusion_radius < 0):
                raise ValueError('transient_exclusion_radius must be finite and >= 0, or None')
        if self.mc_cutout_size is not None:
            raise ValueError('mc_cutout_size is archived; the MC variance map is full-frame')
        for name in ('background_source_sigma', 'background_exclusion_radius'):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not math.isfinite(float(value))
                or float(value) < 0
                or (name == "background_source_sigma" and float(value) == 0)
            ):
                raise ValueError(
                    f"{name} must be finite and "
                    + ("positive" if name == "background_source_sigma" else "nonnegative")
                )
            setattr(self, name, float(value))
        for name, minimum, optional in (("psf_transport_rank", 1, True),
                                        ("psf_transport_grid", 2, False),
                                        ("background_max_lag", 1, False),
                                        ("background_mask_dilation", 0, False),
                                        ("bias_cap_n_positions", 1, False),
                                        ("bias_cap_batch", 1, False),
                                        ("bias_cap_seed", 0, False)):
            value = getattr(self, name)
            if value is None and optional:
                continue
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, np.integer)) or value < minimum):
                raise ValueError(f"{name} must be an integer >= {minimum}"
                                 + (", or None" if optional else ""))
            setattr(self, name, int(value))
        from ..response import _check_rank
        _check_rank(self.psf_transport_rank)
        if isinstance(self.psf_transport_tol, (bool, np.bool_)):
            raise ValueError("psf_transport_tol must be positive and finite")
        self.psf_transport_tol = float(self.psf_transport_tol)
        if not math.isfinite(self.psf_transport_tol) or self.psf_transport_tol <= 0:
            raise ValueError("psf_transport_tol must be positive and finite")
        if self.stamp_sum_max is not None:
            limit = float(self.stamp_sum_max)
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError("stamp_sum_max must be positive and finite, or None")
            self.stamp_sum_max = limit
        spacing = float(self.detection_spacing)
        if not math.isfinite(spacing) or spacing <= 0:
            raise ValueError("detection_spacing must be positive and finite")
        self.detection_spacing = spacing
        if self.detection_half_width is not None:
            half = float(self.detection_half_width)
            if (not math.isfinite(half) or half <= 0
                    or not math.isclose(half / spacing, round(half / spacing),
                                        rel_tol=0, abs_tol=1e-10)):
                raise ValueError(
                    "detection_half_width must be a positive finite multiple of detection_spacing"
                )
            self.detection_half_width = half
        if (isinstance(self.max_reprobes, (bool, np.bool_))
                or not isinstance(self.max_reprobes, (int, np.integer))
                or self.max_reprobes < 0):
            raise ValueError("max_reprobes must be a nonnegative integer")
        self.max_reprobes = int(self.max_reprobes)
        if int(self.n_mc) < 0 or int(self.leverage_n_mc) < 0:
            raise ValueError("n_mc and leverage_n_mc must be >= 0 (0 = off)")
        if self.mc_component not in ("physical", "scene-independent"):
            raise ValueError(f"mc_component={self.mc_component!r}: 'physical' (default) "
                             "or 'scene-independent'")
        self.packed_transforms = bool(self.packed_transforms)
        for name, minimum in (("gpu_streams", 0), ("load_workers", 1)):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, np.integer))
                    or value < minimum):
                raise ValueError(f"{name} must be an integer >= {minimum}")
            setattr(self, name, int(value))
        if self.gpu_devices is not None:
            # validated by SceneFitConfig (distinct ids >= 0); a list from JSON
            self.gpu_devices = tuple(self.gpu_devices)

    # -- the pieces of __post_init__ ------------------------------------------
    def _resolve_mode(self):
        """Validate the declared science-side transformation."""
        if self.science_side_transformation not in SCIENCE_SIDE_TRANSFORMATIONS:
            raise ValueError(
                f"science_side_transformation={self.science_side_transformation!r}: one of "
                f"{SCIENCE_SIDE_TRANSFORMATIONS} -- 'scene-independent-whitening' (the "
                "paper's flow, the default) or 'identity' (V = I declared: the native "
                "difference is the delivered difference)")

    def _resolve_products(self):
        """Validate canonical products and their transformation requirements."""
        known = set(ALL_PRODUCTS) | set(OPTIONAL_PRODUCTS)
        names = []
        for name in (self.products or ()):
            if name not in known:
                raise ValueError(f"unknown product {name!r}: the products are {ALL_PRODUCTS} "
                                 f"and, on request, {OPTIONAL_PRODUCTS}")
            if name not in names:
                names.append(name)
        if self.science_side_transformation == _IDENTITY:
            asked = [n for n in names if n in _WHITENED_IMAGES]
            if asked:
                raise ValueError(
                    f"products {asked}: the whitened images exist only when "
                    "science_side_transformation='scene-independent-whitening'.  Under "
                    "'identity' (V = I) they are the 'science' and 'scene_model' products "
                    "themselves; request those")
            asked = [n for n in names if n in ("covariance_residual",
                                              "whitened_background_std")]
            if asked:
                raise ValueError(
                    f"products {asked}: the whitening check and its background statistic "
                    "exist only when science_side_transformation="
                    "'scene-independent-whitening'; under 'identity' there is no "
                    "whitening to check")
        self.products = tuple(names)

    def _resolve_tolerances(self):
        """Retain the ridge-based fit tolerance and fixed MC draw tolerance."""
        if self.fast:
            raise ValueError('fast=True is archived; the workflow is double precision only')
        ridge = float(self.ridge)
        if ridge < 0:
            raise ValueError(f"ridge must be >= 0, got {ridge}")
        if self.tol is None and ridge == 0.0:
            raise ValueError('at ridge=0 the default rule gives no tolerance: pass tol= explicitly')
        self.resolved_tol = (float(self.tol) if self.tol is not None
                             else min(1e-6, 1e-3 * ridge))
        self.resolved_mc_tol = (float(self.mc_tol) if self.mc_tol is not None else MC_TOL_DEFAULT)
        self.resolved_diagnostic_tol = (float(self.diagnostic_tol)
                                        if self.diagnostic_tol is not None else self.resolved_tol)

    def _resolve_types(self):
        """Check the WCS position type and the window that goes with it."""
        self.wcs_position_type = normalize_wcs_position_type(
            self.wcs_position_type, allow_none=True,
            what="WorkflowConfig.wcs_position_type", stacklevel=5)
        if (self.wcs_gaussian_window_r50 is not None
                and self.wcs_position_type not in (None, "gaussian-window-centroid")):
            raise ValueError("wcs_gaussian_window_r50 belongs to "
                             "wcs_position_type='gaussian-window-centroid'")


def _fit_config(cfg: WorkflowConfig) -> SceneFitConfig:
    kw = dict(ridge=cfg.ridge, refine=cfg.refine, tol=cfg.resolved_tol, maxiter=cfg.maxiter,
              allow_unconverged=bool(cfg.allow_unconverged),
              nufft_upsampfac=cfg.nufft_upsampfac,
              diagnostic_precision=cfg.diagnostic_precision,
              real_structure=cfg.packed_transforms,
              gpu_streams=cfg.gpu_streams,
              gpu_devices=cfg.gpu_devices if cfg.gpu else None)
    return SceneFitConfig(**kw)


def _xp(cfg: WorkflowConfig):
    if cfg.gpu:
        import cupy

        return cupy
    return np
