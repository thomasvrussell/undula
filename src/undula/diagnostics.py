"""Optional response checks and diagnostics of a static-scene fit: a fitted-scene
diagnostic of Eq. 153 (beyond the paper; does not measure the true bias), the
static-scene fit's maps without a fit, and the science exposure's response operator.

The caller declares a fixed regularization operating point. These functions
evaluate that fit; they do not select its ridge or refinement count, apply a
campaign-derived bias multiplier, or certify an unknown transient-relative
bias. A point-source residual sweep is a finite sample of this package's ratio
(beyond the paper), not a certificate over every position in a continuous region.

`fitted_scene_bias`
    A fitted-scene diagnostic of Eq. 153 (eq:computable-flux-bias), beyond the
    paper: Re[omega^H mu-bullet(f-hat)] with mu-bullet(f) = V B (delta - P) f
    the static-scene bias of the delivered difference (Eq.
    "difference-conditional-mean" / "joint-difference-mean" with the adopted
    science-side transformation V) and omega the delivered-frame photometric
    weight, i.e. script-B-bullet_{oslash,b}(f) of Eq. "computable-flux-bias"
    evaluated with the fitted scene f-hat in place of the true static scene f.
    It does not measure the true bias (it is shrunk on weak modes and carries
    fit noise).  It equals the workflow's ``bias_fitted_scene`` rows
    (omega-bullet . ``difference_bias``), and ``transform`` is required
    (there is no native-frame fallback).
`fitted_scene_bias_noise`
    Conditional physical-noise scale of that diagnostic at the same fixed
    production weight, propagated deterministically through its adjoint and
    the fitted-input physical covariance. It does not calibrate an unknown
    true bias or change the flux error bar.

`build_scene_fit_operators`
    The reference-only static-scene fit's maps (H, the ridge, the solution
    map, the residual filter) built without images and without a solve,
    for scene-blind quantities such as this package's bias-cap sweep
    (`SceneModel.worst_point_source_residual`, beyond the paper);
    this constructor cannot supply fitted scene coefficients to subtraction.
`science_operator`
    The science exposure's static response operator B for a model.
`check_response_cutoff`
    An opt-in full-map Fourier-tail check, without a scene fit or a change to
    the retained cutoff. It is never called automatically by a workflow.

Quantities the paper defines on the delivered difference image are
computed there: `fitted_scene_bias` contracts the delivered-frame weight
with the static-scene bias of the delivered difference, never a weight
pulled back onto the native difference.

Removed single-template helper: ``template_weight`` (the K = 1 calibrated
weight u / gram_11 on the native difference) is no longer part of this
module because the adopted template triplet is the only supported template
set; its triplet counterpart in the Xi~ metric is
``measure_flux(weight="template")`` (``WeightedScienceExposure.profiled_weight``
on a joint member).  Accessing ``template_weight`` raises AttributeError.
"""
from __future__ import annotations

import logging

import numpy as np

from .difference import DifferenceResult
from .operators import ResponseOperator
from .reference import (
    ReferenceExposure,
    SceneFitConfig,
    SceneModel,
    _build_scene_fit_operators,
    _to_host,
    _valid_science_pixels,
)

logger = logging.getLogger(__name__)

__all__ = ["science_operator", "build_scene_fit_operators", "fitted_scene_bias",
           "fitted_scene_bias_noise", "check_response_cutoff"]

#: Removed single-template attribute names (only the triplet template set is supported).
_ARCHIVED_SINGLE = ("template_weight",)

_ARCHIVED_SINGLE_MESSAGE = (
    "undula.diagnostics.{name} was removed with the single-template (K = 1) "
    "route: it was the single-template weight u / gram_11 "
    "(u = Xi~^{{-1}} t) on the native difference.  The adopted template triplet of Eq. "
    "'joint-tangent-columns' is the only supported template set; its weight in the same "
    "Xi~ metric is measure_flux(diff, x, weight='template') (U calligraphic-G^{{-1}} e_1).")


def __getattr__(name):
    if name in _ARCHIVED_SINGLE:
        raise AttributeError(_ARCHIVED_SINGLE_MESSAGE.format(name=name))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def science_operator(model: SceneModel, science) -> ResponseOperator:
    r"""The science epoch's static response operator B for a model: accepts
    a ScienceExposure, a DifferenceResult (its own operator is reused) or
    a ResponseOperator (returned as given).

    Paper
    -----
    Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
      science  science exposure b (a DifferenceResult's own operator is reused)
      returns  its static response B_{\ell\alpha} Eq. 12 (eq:row), as an operator with the forward
               action of Eq. 114 (eq:science-render-nufft)
    """
    if isinstance(science, ResponseOperator):
        return science
    if isinstance(science, DifferenceResult):
        return science._sci_op
    return ResponseOperator.from_config(model.modes, science.geometry,
                                        science.transfer, model.config, xp=model.xp)


def build_scene_fit_operators(modes, references: list[ReferenceExposure],
                          config: SceneFitConfig | None = None, xp=None) -> SceneModel:
    r"""The reference-only static-scene fit's MAPS, built directly: the
    normal matrix H (Eq. "gls-normal-equation"), the ridge lambda (the
    relative-ridge convention of ``reference.absolute_ridge``), the
    solution map Q_{lam,k} of Eq. "regularized-reconstruction"
    (``q_apply``, Eq. "solution-map-action") and the residual filter
    delta - P (``residual_filter``; the factor of the residual response C
    of Eq. "gls-residual-operator") of ``fit_reference`` on the same
    reference exposures and configuration, WITHOUT reading an image and
    WITHOUT a solve.

    These maps depend only on the geometry, the responses and the
    scene-independent weighting covariance Sigma~ (Sec. 3.2: the
    reconstruction is scene blind), so this model serves every scene-blind
    quantity before any pixel value is used, e.g. this package's bias-cap
    sweep (``SceneModel.worst_point_source_residual`` with the adopted
    science-side transformation, beyond the paper).

    Returns a `SceneModel` with ``maps_only=True``: its lambda, Q and
    residual filter are bit-identical to those of the fitted model (the
    same build, ``reference._build_scene_fit_operators``); its coefficients are
    zero because it holds no fitted scene (difference against a fitted
    model, not this one); ``fit_info`` and ``solve_records`` start empty;
    ``reference_exposures`` are the exposures as given, so their
    covariances (the physical maps included) are read from them as from a
    fitted model's. Operator construction itself performs no ridged solves;
    applying the resulting solution or residual maps does require solves.

    Paper
    -----
    Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing.
      references  the reference exposures: their responses A_{i\alpha} and \widetilde\Sigma of
                  Eq. 28 (eq:gls-normal-equation); no pixel value R_i is read
      config      ridge (\lambda, relative; `reference.absolute_ridge`)
                  Eq. 30 (eq:static-ridged-normal-matrix) and refine (k)
                  Eq. 31 (eq:static-refinement)
      returns     a maps-only SceneModel: H Eq. 28 (eq:gls-normal-equation), Q_{\lambda,k}
                  Eq. 32 (eq:regularized-reconstruction) (applied as in
                  Eq. 122 (eq:solution-map-action)) and \delta - P
                  Eq. 41 (eq:gls-residual-operator), with no fitted scene (coefficients zero)
    """
    return _build_scene_fit_operators(modes, references, config, xp)


def _scene_in_band(model: SceneModel, coefficients):
    """A caller-supplied static scene as a device coefficient grid on the
    retained band: shape checked against the model's ``ModeSet`` and every
    entry outside the band set to zero (the scene representation of
    Sec. 2.2 retains |nu_k| <= nu_c only; ``ModeSet.band``)."""
    xp = model.xp
    coef = xp.asarray(coefficients)
    side = model.modes.side
    if tuple(coef.shape) != (side, side):
        raise ValueError(
            f"coefficients have shape {tuple(coef.shape)}, expected ({side}, {side}): a "
            f"coefficient grid of the model's ModeSet (L={model.modes.L}, "
            f"cutoff={model.modes.cutoff})")
    return coef * xp.asarray(model.modes.band)


def fitted_scene_bias(model: SceneModel, science, omega, transform=None, coefficients=None,
                      k=None, tol=None, maxiter=None, *, return_convergence=False):
    r"""A fitted-scene diagnostic of Eq. 153 (eq:computable-flux-bias),
    beyond the paper (does not measure the true bias):

        B-bullet(f-hat) = Re[ omega^H  mu-bullet(f-hat) ],
        mu-bullet(f-hat) = V (B (delta - P) f-hat)|_I,

    i.e. script-B-bullet_{oslash,b}(f) of Eq. "computable-flux-bias" (Sec.
    5.6) evaluated with the fitted scene f-hat in place of the true static
    scene f.  mu-bullet(f) is the static-scene bias of the delivered
    difference, the difference-image bias mu(f) = C f of Eq.
    "difference-conditional-mean" (joint: Eq. "joint-difference-mean") with
    C = V B (delta - P) of Eq. "gls-residual-operator" (joint: Eq.
    "joint-residual-operator", filter delta - P_J) and V the adopted
    science-side transformation, applied to the valid pixels (Sec. 2
    excludes flagged pixels) as in the delivered difference (Eq.
    "delivered-difference": V applied to the native difference D|_I,
    the difference at V = I); omega is the
    delivered-frame photometric weight (omega-bullet of Eq. "local-weight";
    any calibrated weight on the delivered frame).

    Beyond the paper: the paper defines this bias for a given static scene f
    (Sec. 5.6); substituting the fitted scene f-hat is this package's
    diagnostic, and it does not measure the true bias.  It is structurally
    shrunk: E[f-hat] = P f, so its expectation is
    Re[omega^H V B (delta - P) P f], the true bias shrunk by the factor
    phi_{lam,k,r} of Eq. "regularized-shrinkage-factor" on the weakly
    constrained modes that carry it, while the fit's own noise passes
    through the filter as a noise floor (and can flip its sign).
    With the true scene passed as ``coefficients`` it is the paper's
    B-bullet(f) itself.  At ridge zero the diagnostic with the fitted scene
    is zero by construction (the fitted scene lies in the range of the
    normal matrix, which delta - P annihilates): it then says nothing about
    the actual bias, and the workflow's records carry a note saying so.

    The route matches the workflow: the residual filter
    (lam H_lam^{-1})^(k+1) f-hat, the closed form of (delta - Q H) f-hat
    (Eq. "general-scene-mean"; ``SceneModel.residual_filter``), rendered by
    B, restricted to the valid pixels and transformed by V -- the
    ``difference_bias`` product -- then contracted with omega on the
    delivered frame.  With the same ``tol`` and ``maxiter`` it equals the
    workflow's ``bias_fitted_scene`` row to rounding.  ``transform`` is
    required; a call without it raises ValueError.

    model         the fit (SceneModel or JointSceneModel; the filter is
                  that model's own delta - P).  A maps-only model
                  (``build_scene_fit_operators``) holds no fitted scene: pass
                  ``coefficients``.
    science       ScienceExposure / DifferenceResult / ResponseOperator of
                  the target epoch (its static response B renders the
                  residual; its valid pixels are those of positive weight).
    omega         the photometric weight on the DELIVERED difference (host
                  (Nsamp,), the science exposure's pixel count).
    transform     the adopted science-side transformation, REQUIRED: the
                  frozen scene-independent whitening V-bullet
                  (`WhiteningTransform`, mode 1) or the identity transform
                  of mode 2 (`whitening.IdentityTransform`, V = I declared,
                  the native difference being then the delivered one); any
                  object whose ``apply`` maps a flat host vector of the
                  science pixels to the delivered frame.
    coefficients  the static scene to filter; default the model's own
                  fitted coefficients f-hat.  A given grid must have the
                  model's (side, side) shape; it is restricted to the
                  retained band before use.
    k             refinement count of the filter; default the model's.
    tol, maxiter  CG settings of the (k + 1) ridged solves of the filter;
                  ``tol`` defaults to ``model.default_solve_tol`` (1e-8),
                  ``maxiter`` to the model's own budget.
    return_convergence : False (default): return the bias alone.  True:
                  return (bias, convergence), ``convergence`` the summary of
                  the solves behind it (``solves``, ``iterations``,
                  ``true_residual_max``, ``converged``, ``exact``;
                  `solve.SolveRecords.summary_since`), so that a bias
                  computed under ``SceneFitConfig.allow_unconverged=True``
                  carries ``converged=False``.

    Returns the bias as a FLUX (the units of omega^H image); divide by the
    measured transient flux for the fraction.  Truth-free.

    Paper
    -----
    Sec. 5.6 (sec:computable-photometry), Photometry.
      model         the fit: H_\oslash, Q_{\oslash,\lambda,k} and \widehat{f}_\oslash (SceneModel
                    or JointSceneModel)
      science       the science response B_{\ell\alpha} of exposure b Eq. 12 (eq:row)
      omega         \omega^\bullet_\oslash, the delivered-frame photometric weight
                    Eq. 150 (eq:local-weight)
      transform     V = \mathcal{V}^\bullet_\oslash, the adopted whitening (mode 1), or the
                    identity transform (mode 2, V = I declared) Eq. 146 (eq:delivered-difference)
      coefficients  the static scene f; default the fitted \widehat{f}_\oslash (beyond the paper)
      returns       \mathscr{B}^\bullet_{\oslash,b}(f) Eq. 153 (eq:computable-flux-bias), at
                    f = \widehat{f}_\oslash by default, with
                    \mu^\bullet_\oslash(f) = VB(\delta - P_\oslash)f the bias of
                    Eq. 42 (eq:difference-conditional-mean) (joint
                    Eq. 93 (eq:joint-difference-mean)) at the adopted V, on the valid pixels
    Formula, Eq. 153 (eq:computable-flux-bias):
      \mathbb E[\widehat F_{\oslash,b}\mid f,\{F_{\mathscr b}\}]
        =F_b+\mathscr B^\bullet_{\oslash,b}(f),\quad
      \mathscr B^\bullet_{\oslash,b}(f):=
        \Re\!\left[((\omega^\bullet_{\oslash})^p)^*(\mu^\bullet_{\oslash})_p(f)\right]
    Differs from the paper: the route of \mu^\bullet_\oslash, not the quantity:
      Sec. 5.6 (sec:computable-photometry) forms the error of Eq. 38 (eq:gls-mean-error) (joint
      Eq. 90 (eq:joint-scene-error)) as Q_{\oslash,\lambda,k}(H_\oslash f) - f; the code applies
      the identical closed form \delta - P_\oslash = (\lambda H_{\oslash,\lambda}^{-1})^{k+1}
      (`SceneModel.residual_filter`), because the printed difference cancels at a loose CG
      tolerance.
    Beyond the paper: the default scene, the fitted \widehat{f}_\oslash in place of the true f, as
      in the workflow's ``difference_bias`` product \mu^\bullet_\oslash(\widehat{f}_\oslash) and
      ``bias_fitted_scene`` rows: a fitted-scene diagnostic that does not measure the true bias
      (\mathbb{E}[\widehat{f}\mid f] = Pf Eq. 37 (eq:general-scene-mean), joint
      Eq. 89 (eq:joint-scene-mean), shrinks it on weak modes while passing fit noise).  With the
      true f passed as coefficients it is the paper's quantity.
    """
    if transform is None:
        raise ValueError(
            "fitted_scene_bias: pass transform=, the adopted science-side "
            "transformation of the delivered difference (the frozen "
            "WhiteningTransform V-bullet, or undula.whitening.IdentityTransform "
            "when V = I is declared).  The flux bias of Eq. \"computable-flux-bias\" "
            "is defined on the DELIVERED difference and has no native-frame fallback")
    if not callable(getattr(transform, "apply", None)):
        raise TypeError("fitted_scene_bias: transform must provide apply(x) (the adopted "
                        "science-side transformation on flat pixel vectors); pass "
                        "transform as the fourth positional argument (coefficients= is a keyword)")
    if coefficients is None and getattr(model, "maps_only", False):
        raise ValueError("fitted_scene_bias: this model holds only the static-scene fit's "
                         "maps (build_scene_fit_operators), no fitted scene; pass the scene as "
                         "coefficients=, or use a fitted model")
    tol = model._solve_tol(tol, "fitted_scene_bias")
    sci_op = science_operator(model, science)
    om = np.asarray(omega).ravel()
    if om.shape != (sci_op.nsamp,):
        raise ValueError(f"fitted_scene_bias: omega has {om.size} entries, the science "
                         f"exposure has {sci_op.nsamp} pixels (omega is a weight on the "
                         "delivered difference, registered to the science image)")
    valid = _valid_science_pixels(science, sci_op)
    coef = (model.device_coefficients() if coefficients is None
            else _scene_in_band(model, coefficients))
    mark = len(model.solve_records)
    rendered = sci_op.apply(model.residual_filter(coef, k=k, tol=tol, maxiter=maxiter))
    # (B (delta - P) f-hat)|_I, then mu-bullet(f-hat) = V of it
    native = np.asarray(_to_host(rendered)).real.astype(float).ravel() * valid
    mu = np.asarray(transform.apply(native), float).ravel()
    if mu.shape != om.shape:
        raise ValueError(f"fitted_scene_bias: the transform returned {mu.size} values for "
                         f"{om.size} science pixels")
    if np.isrealobj(om):
        bias = float(np.asarray(om, float) @ mu)
    else:
        bias = float(np.real(np.vdot(om, mu)))
    if return_convergence:
        return bias, model._summary_since(mark)
    return bias


def fitted_scene_bias_noise(model, science, omega, *, transform,
                           tol=None, maxiter=None):
    """Deterministic conditional noise of the frozen fitted-scene diagnostic.

    For b = Re[omega^H V B (I-P) f-hat], propagate the same frozen real
    functional through the physical coefficient covariance Q H[Sigma] Q^H
    (joint: Q H_J[Sigma, Xi] Q^H): h = (I-P)^H B^H J^H V^H Re(omega),
    z = Q^H h, variance = Re[z^H H[Sigma] z] (joint: H_J[Sigma, Xi]).
    J is the diagonal mask in the full native science-pixel embedding: it
    zeros invalid entries without changing the vector length. Q and I-P are Hermitian for the
    configured ridge/refinement prescription; their existing checked actions
    supply the adjoints, to the declared iterative-solve accuracy.

    ``science`` must be this model's DifferenceResult. Every fitted reference
    and every fitted science exposure must provide its physical covariance.
    A reference-only target's independent science noise does not enter the
    fitted scene. A joint target's noise already enters H_J[Sigma, Xi] through its
    profiled weighting operator; no extra science-noise term is added.

    Model, delivered weight, adopted position, transform, input covariance and
    regularization are fixed. This is the conditional noise of the diagnostic
    evaluated on the fitted scene, not a true-bias bound or another flux error.
    It includes neither position selection nor fitted covariance uncertainty.
    All required solves must converge, even if the model otherwise permits
    unconverged results. No random draws or Monte Carlo products are required.

    Returns a JSON-safe variance/std record with method, covariance and solve
    provenance. The result is deterministic for the declared operators, up to
    their numerical approximation and solver tolerance; it has no Monte Carlo
    sampling error. The generic field-noise ensemble is a separate diagnostic.

    Paper
    -----
    Secs. 3.3 / 4.2: variance = h^H Pi h, with Pi of Eq. 44 (eq:scene-covariance)
      (joint: Eq. 94, eq:joint-scene-covariance) = Q H[Sigma] Q (joint: Q_J H_J[Sigma, Xi] Q_J),
      H[Sigma] and H_J[Sigma, Xi] of Eqs. 127 / 128 (actions P1 / P2).
    Beyond the paper: its use for the fitted-scene diagnostic.
    """
    from .photometry import PhysicalDifferenceCovariance

    if not isinstance(science, DifferenceResult):
        raise TypeError("fitted_scene_bias_noise requires a DifferenceResult")
    if science.model is not model:
        raise ValueError("fitted_scene_bias_noise requires a difference from this model")
    if not model.fit_converged:
        raise ValueError("fitted_scene_bias_noise requires a converged fitted scene")
    if not callable(getattr(transform, "adjoint", None)):
        raise TypeError("fitted_scene_bias_noise requires the delivered transform's adjoint")
    tol = model._solve_tol(tol, "fitted_scene_bias_noise")
    maxiter = model._budget(maxiter)
    physical = PhysicalDifferenceCovariance(science, tol=tol, maxiter=maxiter)
    # This diagnostic depends on fitted inputs only. The non-member target
    # noise belongs to flux uncertainty, not to the fitted-scene covariance.
    components = {key: value for key, value in physical.image_components.items()
                  if key != "differenced science exposure"}
    if not components or any(value != "physical" for value in components.values()):
        raise ValueError("fitted_scene_bias_noise requires physical covariance for every fit input")
    op = science_operator(model, science)
    # The delivered bias image is real. Only Re(omega) contributes to its
    # real flux functional, including when a caller provides complex weights.
    om = np.asarray(_to_host(omega)).ravel()
    if om.shape != (op.nsamp,):
        raise ValueError("fitted_scene_bias_noise weight must match the delivered image")
    output_valid = getattr(transform, "output_valid", None)
    if output_valid is not None:
        output_valid = np.asarray(_to_host(output_valid), bool).ravel()
        if output_valid.shape != om.shape:
            raise ValueError("transform output_valid must match the delivered weight")
        om = np.where(output_valid, om, 0.0)
    if not np.all(np.isfinite(om)):
        raise ValueError("fitted_scene_bias_noise weight must be finite on valid delivered pixels")
    om = om.real.astype(float)
    native = np.asarray(_to_host(transform.adjoint(om)), float).ravel()
    if native.shape != (op.nsamp,):
        raise ValueError("transform adjoint must return the native science pixel vector")
    native = np.where(_valid_science_pixels(science, op), native, 0.0)
    if not np.all(np.isfinite(native)):
        raise ValueError("transform adjoint is non-finite on valid native pixels")
    mark = len(model.solve_records)
    functional = model.residual_filter(
        op.adjoint(model.xp.asarray(native).astype(complex)), tol=tol, maxiter=maxiter)
    residual_convergence = model._summary_since(mark)
    if not residual_convergence["converged"]:
        raise ValueError("fitted_scene_bias_noise residual-filter solve did not converge")
    mark_q = len(model.solve_records)
    pulled, _ = model.q_apply(functional, tol=tol, maxiter=maxiter)
    solution_convergence = model._summary_since(mark_q)
    if not solution_convergence["converged"]:
        raise ValueError("fitted_scene_bias_noise solution-map solve did not converge")
    variance = float(model.xp.vdot(pulled, physical.normal_apply(pulled)).real)
    if not np.isfinite(variance) or variance < 0:
        raise ValueError("fitted_scene_bias_noise variance must be finite and nonnegative")
    convergence = model._summary_since(mark)
    return dict(
        variance=variance, std=float(np.sqrt(variance)),
        method="deterministic-adjoint-physical-covariance",
        component="physical", image_components=components,
        scope="conditional noise of the fitted-scene bias diagnostic",
        conditioning="fixed model, weight, position, transform and input physical covariance",
        true_bias_bound=False, flux_uncertainty_rescaled=False,
        tol=float(tol), maxiter=int(maxiter),
        residual_filter=residual_convergence, solution_map=solution_convergence,
        solves=convergence, physical_normal_actions=1,
        converged=True)


def check_response_cutoff(transfer, geometry, positions, *, cutoff,
                          frequency_half_width, frequency_samples=65,
                          power_tolerance=1e-6):
    r"""Explicitly sample Fourier tails of complete transported pixel responses.

    This optional CPU diagnostic calls ``exact_centered_transfer`` on the supplied
    detector positions and a shared-plane frequency grid extending beyond
    ``cutoff``. It uses the full coordinate map and receiving-area convention,
    without a ModeSet mask, SVD compression, image resampling or scene fit.
    No workflow calls it automatically; it never selects or changes a cutoff.
    A transfer must supply the real-space kernel samples required by that
    evaluator (a function-only transfer without a kernel is insufficient).

    ``positions`` is an explicit, nonempty (N, 2) array of detector coordinates.
    Choose positions belonging to the measurements being checked. Frequencies
    have units of cycles per shared-plane coordinate unit. The odd square grid
    includes zero and spans +/- ``frequency_half_width`` on each axis; its
    half-width must exceed the candidate cutoff. ``frequency_samples`` is the
    number of samples per axis. Evaluation costs scale with N, the square of
    that number, and the number of real-space samples in each kernel.

    For each position the reported out-of-band fraction is the trapezoidal
    quadrature of |W|^2 outside the cutoff circle, divided by the quadrature
    over the sampled square. Normalization by |W(0)| also supplies peak tail
    and outer-boundary amplitudes. The returned dictionary is JSON serializable.

    These are finite-position, finite-domain diagnostics, not strict bandwidth
    or photometric-bias certificates. Unmeasured power beyond the square is
    absent from both integrals. Small sampled boundary values do not prove its
    absence. Repeat with a wider square, finer frequency sampling and more
    detector positions; also check real-space sampling/support convergence.
    Run separately for all relevant static and transient response families.

    Paper: Sec. 2.2 (sec:finite-scene) chooses the cutoff nu_c so that it
    bounds the Fourier support of all transported effective response kernels
    (the assumption behind the mode set of Eq. 9, eq:modelist); this function
    checks that assumption at sampled positions. Beyond the paper: the
    out-of-band power fraction and its tolerance. Sec. 5.1 (sec:workform): W
    is the centered transfer function of Eq. 108 (eq:static-centered-transfer)
    (science pixel: Eq. 110), and |W| = |A|.
    The sampling grid and acceptance tolerance are numerical diagnostics.
    """
    from time import perf_counter

    from .response import exact_centered_transfer

    cutoff = float(cutoff)
    extent = float(frequency_half_width)
    power_tolerance = float(power_tolerance)
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("cutoff must be positive and finite")
    if not np.isfinite(extent) or extent <= cutoff:
        raise ValueError("frequency_half_width must be finite and exceed cutoff")
    if (isinstance(frequency_samples, (bool, np.bool_))
            or not isinstance(frequency_samples, (int, np.integer))
            or frequency_samples < 5 or frequency_samples % 2 != 1):
        raise ValueError("frequency_samples must be an odd integer of at least 5")
    if not np.isfinite(power_tolerance) or not 0 <= power_tolerance <= 1:
        raise ValueError("power_tolerance must be finite and between 0 and 1")
    positions = np.asarray(positions, dtype=float)
    if (positions.ndim != 2 or positions.shape[1] != 2 or positions.shape[0] == 0
            or not np.all(np.isfinite(positions))):
        raise ValueError("positions must be a nonempty finite (N, 2) array")
    if getattr(transfer, "_model", None) is None:
        raise ValueError("check_response_cutoff requires a transfer with real-space kernel samples")

    start = perf_counter()
    n = int(frequency_samples)
    axis = np.linspace(-extent, extent, n)
    vx, vy = np.meshgrid(axis, axis)
    frequencies = np.column_stack([vx.ravel(), vy.ravel()])
    outside = np.hypot(vx, vy) > cutoff
    boundary = np.zeros((n, n), dtype=bool)
    boundary[[0, -1], :] = True
    boundary[:, [0, -1]] = True
    weights = np.ones(n)
    weights[[0, -1]] = 0.5
    weights = weights[:, None] * weights[None, :]
    response = exact_centered_transfer(transfer, geometry, positions, frequencies)
    if not np.all(np.isfinite(response)):
        raise ValueError("transported Fourier response contains non-finite values")
    dc = np.abs(response[:, (n * n) // 2])
    if np.any(dc == 0):
        raise ValueError("each checked response must have nonzero DC amplitude")

    rows = []
    for position, values, scale in zip(positions, response, dc):
        amplitude = np.abs(values.reshape(n, n)) / scale
        power = amplitude**2 * weights
        total = float(power.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("normalized response power must be finite and positive")
        fraction = float(power[outside].sum() / total)
        rows.append(dict(
            detector_position=position.tolist(),
            out_of_band_power_fraction=fraction,
            max_out_of_band_amplitude_relative_to_dc=float(amplitude[outside].max()),
            boundary_amplitude_relative_to_dc=float(amplitude[boundary].max()),
            sampled_power_within_tolerance=bool(fraction <= power_tolerance),
        ))
    worst = int(np.argmax([row["out_of_band_power_fraction"] for row in rows]))
    return dict(
        schema="undula.transported_response_cutoff.v1",
        cutoff=cutoff, frequency_half_width=extent, frequency_samples=n,
        frequency_step=float(axis[1] - axis[0]), power_tolerance=power_tolerance,
        positions=rows, worst_position_index=worst,
        worst_out_of_band_power_fraction=rows[worst]["out_of_band_power_fraction"],
        scope="sampled positions and finite frequency square",
        evaluation="full-map direct quadrature; no retained-mode mask or SVD",
        quadrature="two-dimensional trapezoidal power integral on a uniform square",
        transfer_type=type(transfer).__name__,
        elapsed_seconds=float(perf_counter() - start),
    )
