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
    r"""One calibrated level-2 exposure and its effective-PSF model(s).

    Attributes
    ----------
    path : str
        Path to the calibrated FITS product (SCI/ERR/DQ/VAR_* extensions).
        Each physical file may appear at most once among a run's fit inputs
        (including relative, symlink, or hard-link aliases); in a joint run,
        the target may select that same science member.
    epsf_grid : path or object, optional
        Spatially varying ePSF grid for the static-scene response (paper
        Sec. 2; SVD-compressed via Eq. "static-transfer-compression"), given
        as a STPSF ``psf_grid`` / ``GriddedPSFModel`` FITS path, grid object,
        or arrays accepted by `undula.io.level2`.
    stamp : array-like or path, optional
        Single oversampled ePSF for a genuinely spatially invariant physical
        model over the required source domain. Requires ``psf_constant=True``;
        cannot substitute for a spatially varying field.
    transient_epsf_grid, transient_stamp : path or object, optional
        Same as ``epsf_grid`` / ``stamp`` for the transient SED; defaults to
        the static-scene model.
    psf_constant : bool, default False
        Explicitly declares a spatially invariant single-stamp physical model
        (not a receiver-local approximation to a varying field).
    wcs_position_type : str or None, optional
        Detector position convention used by this exposure's WCS; ``None``
        inherits ``WorkflowConfig.wcs_position_type``.
    wcs_gaussian_window_r50 : float or None, optional
        Window half-light radius for ``wcs_position_type='gaussian-window-centroid'``;
        ``None`` inherits ``WorkflowConfig.wcs_gaussian_window_r50``.
    psf_source_position : tuple of float, optional
        Detector-pixel source position for a constant ePSF. Raw STPSF stamps
        default to their ``(DET_X, DET_Y)`` header position; varying grids
        carry their own source positions.
    wcs_epsf_grid : path or object, optional
        ePSF stamps for the spectral shape of the WCS reference stars,
        required whenever ``wcs_position_type`` is a centroid. Used once to
        measure the exposure's WCS offset vector ``c`` (shared across all
        spectral families; may equal ``epsf_grid`` if the spectra match).
    source_field_bounds : tuple, optional
        Calibrated detector pixel-center span ``((xmin, xmax), (ymin, ymax))``
        in the physical grid's original geometric frame. Static and transient
        fields apply bounded nearest continuation only outside these bounds;
        missing on-detector coverage remains an error.
    extra_mask : array-like or path, optional
        Optional external bad-pixel mask where nonzero marks a bad pixel
        (opposite sign convention to ``WorkflowConfig.background_mask_path``).
    label : str, default ""
        Free-text label copied into the run summary.

    Notes
    -----
    The WCS position type describes how the WCS was constructed; the offset
    vector derived from it is a model quantity rather than an empirical WCS
    recalibration. Removed arguments (``width_stamp``, ``width_epsf_grid``,
    ``psf_gauge``, ``reference_displacement``, ``reference_estimator``,
    ``reference_r50``) are rejected if passed.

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
    r"""Configuration and operating policies for end-to-end level-2 workflows.

    All computations run in double precision; ``fast=True``, single/mixed
    precision, and cropped Monte Carlo products are rejected.

    Attributes
    ----------
    ra, dec : float
        Tile center on the sky in degrees.
    L, cutoff, ridge, refine, maxiter : numeric
        Static-scene fit defaults: ``L=256`` (native science pixels),
        ``cutoff=1.25`` (cycles per plane unit), relative ``ridge=0.004``
        (scaled by the mean in-band diagonal of ``H``; paper reference-only
        demonstrations in Secs. 7.2 and 8.2 use ``L=512, ridge=0.004, refine=1``,
        and joint demonstrations use ``ridge=0.0063``), ``refine=1``, and
        ``maxiter=3000``.
    tol, mc_tol : float or None
        Fit and Monte Carlo solve tolerances (resolved into ``resolved_tol``
        and ``resolved_mc_tol``; replacing ``ridge`` recomputes defaults).
        Because CG relative solution error on weakly constrained modes scales
        as ``tol / (lambda / s_bar)``, ``tol=None`` resolves to
        ``min(1e-6, 1e-3 * ridge)`` (explicit ``tol`` is required when
        ``ridge=0``). ``mc_tol=None`` resolves to ``1e-3``. Library-level
        defaults (``SceneFitConfig.tol``, ``SceneModel.default_solve_tol``)
        are unaffected.
    science_side_transformation : {'scene-independent-whitening', 'identity'}
        Science-side transformation ``V``. ``'scene-independent-whitening'``
        (default, mode 1) applies the frozen local-stationary whitener of
        Sec. 5.5; ``'identity'`` (mode 2) sets ``V = I`` so the native
        difference is the delivered difference.
    xi_c, window, window_min, xi_c_leakage, probe_spacing_ratio, beyond_range_share_max : numeric
        Local-stationary whitening controls (Sec. 5.5; see
        `sample_window_kernels`). With ``xi_c=None`` and ``window=None``,
        ``xi_c`` is inferred from exact covariance columns via the
        ``xi_c_leakage`` (default 1e-2) mass rule, batched probes stay at least
        ``max(int(probe_spacing_ratio * xi_c), 2 * xi_c + 2)`` pixels apart
        (default ratio 2.5), and ``w = min(max(window_min, 4 * xi_c), max(ny, nx))``
        with stride ``s = w - 2 * xi_c``. ``beyond_range_share_max`` sets the
        warning limit on out-of-range column mass.
    transient_exclusion_radius : float or None
        On joint-fit members, skips whitening probes within this Euclidean
        distance (shared-plane units, matching ``support_radius``) of
        ``x_adopted``. ``None`` adapts to ``max(4.0, 1.5 * foot)`` from the
        1e-3-of-peak radius of the adopted template; ``0`` disables exclusion.
        Logs and records a warning in ``summary['whitening']['transient_exclusion']``
        if exclusion exhausts a window's interior box or full window.
    x0_plane, x0_sky : array-like or None
        Adopted transient position(s) (Sec. 2.3): one shared-plane position or
        ``(ra, dec)`` pair, or one per science exposure. Required externally
        for joint fits; reference-only fits default to the tile center.
    wcs_position_type : {'gaussian-window-centroid', 'first-moment-centroid', 'chief-ray'}
        Required (no default). Declares how the Level-2 WCS detector positions
        were defined: Gaussian-windowed centroids (e.g., SExtractor),
        first-moment centroids, or reference chief-ray landing points (as in
        geometric simulations or STPSF-origin fits). For centroid types, each
        exposure's WCS offset vector ``c`` is measured once on its
        ``ExposureSpec.wcs_epsf_grid`` to form the chief-ray projection
        ``S = W o H`` shared by all spectral families; for ``'chief-ray'``,
        ``c = 0``. PSF stamps are never shifted or renormalized by their sum,
        and pixel geometric solid angles remain fixed.
    wcs_gaussian_window_r50 : float or None
        Gaussian window ``r50`` in native pixels (FWHM ``= 2 * r50``) for
        ``'gaussian-window-centroid'``; ``None`` derives ``r50`` from the
        profile itself. Passing a value with any other ``wcs_position_type``
        (including ``'first-moment-centroid'``) raises ``ValueError``.
    psf_transport_rank, psf_transport_tol, psf_transport_grid : numeric
        SVD response-compression controls for static and transient families
        (defaults ``None``, ``1e-4``, ``12``). They do not generate optical
        PSFs, change physical field nodes, or set regularization. Requesting an
        explicit rank does not certify that tolerance is met; callers must
        still inspect the measured representation error.
    products : sequence of str
        Canonical output products to write (defaults include
        ``photometric_weight``, ``whitening_kernels``, and ``difference_bias``;
        ``delivered_difference_variance_mc`` enables ``n_mc=24`` full-frame
        draws unless ``n_mc=0``, and ``detection_map`` costs one covariance
        action per grid point).
    whitening_check, background_whitening_check, background_mask_path : options
        Whitening QC controls. ``whitening_check=False`` keeps operator QC
        opt-in; ``background_whitening_check=True`` computes source-masked
        background moments and unclipped lag correlations in mode 1 without
        covariance actions. ``background_mask_path`` selects background pixels
        where finite and ``> 0`` (opposite sign to ``ExposureSpec.extra_mask``;
        otherwise built from fitted-scene MAD, source dilation, and a target
        exclusion disk). The optional ``whitened_background_std`` product
        enables the same channel plus its legacy clipped-scatter summary.
    bias_cap, bias_cap_radius, n_mc, leverage_n_mc : options
        Optional QC and Monte Carlo controls: ``bias_cap=False`` (when enabled,
        ``bias_cap_radius=32`` samples 32 seeded positions in a local disk;
        ``None`` sweeps the full tile), ``n_mc`` full-frame draws, and
        ``leverage_n_mc=16`` on joint members.
    detection_spacing : float
        Positive finite complete-response detection grid step in native
        detector pixels (default 0.25).
    detection_half_width : float or None
        Optional square half-width around the adopted position (multiple of
        ``detection_spacing``; ``None`` covers the frame). Scores are pointwise
        significances under the frozen fit and transform; searching many
        correlated positions requires separate false-alarm calibration.
    fitted_scene_bias_noise, bunit, published_mag, psf_broaden : options
        Diagnostic and unit controls: ``fitted_scene_bias_noise=True``
        propagates physical noise of the fitted-scene bias (deterministic
        adjoint, beyond the paper); ``bunit`` sets the surface-brightness unit
        (default ``'MJy/sr'``, the only unit converted to Jy and AB mag);
        ``published_mag`` copies a reference magnitude into the summary;
        ``psf_broaden`` adds test Gaussian sigma (native px) to PSF stamps.
    cutout_margin, gpu, gpu_devices, allow_unconverged : options
        Execution and output controls: ``cutout_margin`` trims the reported
        science cutout to ``L - 2 * cutout_margin`` (default 0, outside-tile
        cells masked); ``gpu=True`` runs fits on CuPy / GPU NUFFTs
        (``gpu_devices`` applies only when ``gpu=True``);
        ``allow_unconverged=True`` flags unconverged products instead of
        raising ``solve.ConvergenceError`` and withholds ``fluxerr`` (zero-ridge
        solution-map solves still always raise).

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
