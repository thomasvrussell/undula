"""Covariance-aware photometry (paper Sections 3.4 and 4.3, App. B
app:optimal-photometry), the covariance actions of Sec. 5.4, and the
computable photometric weight of Sec. 5.6.

The native difference D|_I keeps the science epoch's sharp PSF, but its
noise is the science noise PLUS the propagated static-scene fit noise.
Photometry therefore weights with the pseudoinverse of the difference
covariance.  The paper's estimator (Eqs. "flux-estimator" and
"flux-weight"; joint construction Eqs. "joint-flux-estimator" and
"joint-flux-weight") is built on the ADOPTED TEMPLATE TRIPLET T_{lc},
c = 1, 2, 3 = [t-check, d_1 K-ring, d_2 K-ring] at x-check (Eq. "joint-tangent-columns"),
transformed to script-T_{pc} = V T_{lc} (Eq.
"transformed-transient-template"):

    omega = Z (script-G^{-1})^{c1},   Z = Delta^+ script-T,
    script-G_{cc'} = script-T_c^H Z_{c'},
    F-hat = Re[omega^H D],            Var(F-hat) = (script-G^{-1})^{11}
                                                 =: 1 / I,

with script-G the 3 x 3 TEMPLATE CALIBRATION MATRIX and I the scalar
flux information (the paper's calligraphic I_b, Eq. "flux-variance";
App. B: Eq. "om-optimal-variance").  Inverting the full 3 x 3 matrix
profiles the two dipole amplitudes: I is the Schur complement
script-G_11 - script-G_{1r} (script-G_N^{-1})^{rs} script-G_{s1} over
the nuisance columns r, s = 2, 3.  The weight satisfies the weight
calibration condition omega^H script-T_c = delta_{1c} (Eq.
"flux-weight-calibration"): calibrated to the adopted template and
blind to the two positional dipoles.  The
conditional mean carries the flux-estimate bias script-B_b(f) =
Re[omega^H mu(f)] of Eq. "flux-bias" (joint: Eq. "joint-flux-bias"),
which vanishes when the difference is unbiased; ``undula.diagnostics``
evaluates a fitted-scene diagnostic of Eq. "computable-flux-bias" (with
f-hat in place of f, beyond the paper; does not measure the true bias).
Without a transformation (V = I)
script-T = T.  Every weight of this module is built on the adopted
template triplet, the only template set of the package: Eq. "flux-weight"
for the reference-only construction and Eq. "joint-flux-weight" for a
joint member, with or without a prescribed transformation V.  The K = 1
single-template weights are not supported.  Active photometry always
uses the adopted flux and two positional-derivative columns; there is no
nuisance selector or compatibility alias.

S/N retention (Eq. "snr-retention"): zeta = (I / I_inf)^{1/2} against
the paper's infinity-superscript baseline, direct photometry on the
science image with no reference subtraction (Eqs. "ideal-reference-
difference", "ideal-reference-weight", "ideal-reference-snr": the same
prescription, its calibration matrix script-G^inf built on Theta^+,
Theta = V Xi V^H of Eq. "science-side-transformation", with the same
calibration templates as the numerator).

Physical flux errors.  Every quantity this module calls
``flux_err``, ``snr``, ``information`` or ``zeta`` is the PHYSICAL
statistic of the weight actually used: its variance omega^H Delta omega
(first equality of Eqs. "flux-variance" / "joint-flux-variance") from
one action of `PhysicalDifferenceCovariance`, and the baseline at the
physical Xi.  The certification weight of `measure_flux` (Eqs.
"flux-weight" / "joint-flux-weight") is solved with that physical
Delta.  The physical variance maps are read from the images
(``physical_noise`` of each `ReferenceExposure` / `ScienceExposure`);
on the physical route an image without one falls back to its
scene-independent ``noise`` with one logged warning.  Retention is
withheld whenever a required physical map is missing, with the reason in
zeta_info; fallback variance remains explicitly component-labelled.  The
weight formed with the scene-independent covariance script-C
(Eq. "practical-background-covariance") is App. B's weight of
Eq. "om-optimal-weight" at that covariance,
measure_flux(covariance="scene-independent"): its statistics at script-C
carry names that say so (``flux_err_scene_independent``, ...), and its
``flux_err`` / ``snr`` / ``information`` / ``zeta`` are the PHYSICAL
statistics of that weight (one more physical covariance action) when
every image carries its physical map, and NaN, with a logged message
naming the images without one, otherwise; the information
`transformed_weight` returns for that weight follows the same rule.
With a prescribed transformation V the flux is omega . (V D) and its
variance the P5 / P6 chain of Table 1: no weight is pulled back onto the
native difference.

The covariance values are the paper's two explicit names, "physical" and
"scene-independent".  Only `measure_flux` is the public
covariance-optimal result entry point.

Every calibrated weight here inverts its template calibration matrix
script-G_{cc'} = script-T_c^H Z_{c'} as computed, as Eqs. "flux-weight"
/ "om-optimal-weight" print it (not symmetrized): with the computed
columns Z the weight then meets its calibration condition to rounding at
any solve tolerance.

Difference covariances evaluated here, for both constructions (the
construction label oslash of Section 5 is omitted for the
reference-only construction and is J for the joint one): all
matrix-free, through the action of the regularized solution map
Q_{oslash,lam,k} of the fit (Eq. "solution-map-action"; Table 1 S5 /
S6), starting from the coefficient vector fraktur q_oslash =
Q_{oslash,lam,k} B^H v of Eq. "covariance-first-pass":

* reference-only construction, the scene-independent script-C of Eq.
  "practical-background-covariance" (the first line of Eq.
  "matrix-free-background-action", with Pi = Q H Q at the
  scene-independent covariance):

      script-C v = B Q H fraktur-q + Xi~ v;

* joint construction, science exposure b that took part in the fit
  (Eq. "joint-cd" at the scene-independent pair, i.e. script-C_J of Eq.
  "joint-background-covariance"), by the first line of Eq.
  "joint-matrix-free-covariance-action" as printed:

      script-C_J v = B Q_J (H_J fraktur-q_J - B^H fraktur-c[Xi~])
                     - fraktur-b_J[Xi~] + Xi~ v,

  with the cross vector fraktur-c[Xi~] = M Xi~ v formed from the trial
  vector (Eq. "joint-cross-vector-c") and fraktur-b_J[Xi~] =
  Xi~ M B fraktur-q_J formed from the coefficient vector (Eq.
  "joint-cross-vector-b"); M is the weighting operator of Eq.
  "joint-deflated-precision", which removes all K template columns.
  These are the steps of the physical P4 (`PhysicalDifferenceCovariance`)
  at the scene-independent covariances, since H_J = H_J[Sigma~, Xi~]
  (M Xi~ M = M).  An algebraically equivalent collapsed form of
  script-C_J provides an independent cross-check.

* the PHYSICAL covariance Delta_oslash|_I of Eq. "cd" / "joint-cd" at
  the images' physical variance maps, by the second lines of Eqs.
  "matrix-free-background-action" and
  "joint-matrix-free-covariance-action" (`PhysicalDifferenceCovariance`).

Both classes run the actions of Table 1 in its order:
W1 = R4, S5, S1, S5, R3; W2 = R4, S6, R4, R3, S2, S6, R3 (the cross
vectors right after fraktur-q_J); P3 = R4, S5, P1, S5, R3; P4 = R4, S6,
R4, R3, P2, S6, R3, where S5 / S6 are the solution maps
(`model.q_apply`) and P1 = H[Sigma] h (R1, R2) and P2 = H_J[Sigma, Xi] h
(P1, R3, R4) are `PhysicalDifferenceCovariance.normal_apply`, the normal
matrices at the physical covariances (Table 1 lists P1-P6 under
'Photometry', the stage that uses them).  Each class reports the
covariance it actually used (``component``: 'physical',
'scene-independent' or 'mixed').

The solve script-C w = d runs as preconditioned CG on the valid science
pixels with the matrix-free action above (each application costs
2k+2 ridged mode-grid solves), warm-started close to the answer: the
reference-only branch from the single Woodbury solve of
Xi~ + B H_lam^{-1} B^H (an internal accelerator only -- the answer is
the exact covariance solve regardless), the joint branch from
Xi~^{-1} d.  In the unregularized limit the triplet fit gives
script-C_J U = T X (U = Xi~^{-1} T, X a 3 x 3 matrix), so the
covariance-aware triplet weight reduces to the profiled template
weight U gram^{-1} e_1, the Frisch-Waugh identity of the joint fit.

Cost.  The exact route is nested (every outer CG step costs 2k+2
ridged mode-grid solves) and slows with the tile's weak-mode
continuum; that is why Sec. 5.6 stops the conjugate gradients after a
few iterations on a support (`support_weight`), whose variance is one
exact covariance action (`delivered_variance`, Eq.
"computable-flux-variance"): the production photometry.  The converged
solves of `measure_flux` are the certification
baseline.  Every solve behind a result, the solution-map solves nested
in each covariance action included, is recorded and checked
(``PhotometryResult.converged`` aggregates them).

Products:

* `covariance_solve`  -- w = script-C^+ d (or Delta^+ d) for any
  science-shaped vector;
* `physical_flux_variance` -- omega^H Delta omega (or omega^H Delta-bullet
  omega through a transform) of any frozen weight, one physical action;
* measure_flux -- flux, error, significance, physical information and actual
  weight retention at candidate positions. weight="optimal" solves the
  calibrated triplet covariance system; weight="template" uses the
  science-noise triplet prescription. The computed weight is in result.weights;
* physical_retention -- the S/N retention factor of an actual calibrated
  weight against the full valid-domain science-only baseline (Eq.
  "snr-retention"; for the weight of Sec. 5.6, the factor stated after Eq.
  "computable-snr"), with failure reasons;
* `transformed_weight` -- the frozen triplet weight in the output space
  of a general prescribed V (app:optimal-photometry), as three arrays;
* `PhysicalDifferenceCovariance`, `support_weight`, `delivered_variance`
  -- the paper's computable photometry of Sec. 5.6: the physical
  covariance action through the adopted whitening (Eq.
  "delivered-physical-covariance"; actions P5 / P6 of Table 1), the
  support-confined CG columns and calibrated weight (Eqs.
  "photometric-columns", "local-weight", "adopted-weight-calibration")
  and the exact variance of Eq. "computable-flux-variance".  The flux
  of Eq. "computable-flux" (omega-bullet^H D-bullet) and a fitted-scene
  diagnostic of Eq. "computable-flux-bias" (evaluated with f-hat in place
  of f, beyond the paper; does not measure the true bias) are taken in
  ``undula.workflow``;
The S/N of Eq. "computable-snr", F_b / Var^{1/2}, needs the true flux and
is not formed here; its retention factor is `physical_retention`.
Detection is provided by undula.detection, using the complete frozen
difference response and each candidate's propagated score variance.

A scene-only member of a joint fit (`undula.joint.WeightedScienceExposure.
scene_only`: its adopted template has no valid pixel) has
no transient flux: `measure_flux`, `support_weight`,
`physical_flux_variance`, `physical_retention` and `transformed_weight`
raise ValueError for its difference, naming the reason.  Its covariance
actions, `covariance_solve` and `delivered_variance` (a quadratic form of
any frozen weight, which detection also uses) stay available.

The cross-epoch flux covariances of Eqs. "crossepoch" / "joint-crossepoch"
(Secs. 3.4 / 4.3) have no exact matrix-free action here: their estimate
is the Monte Carlo of Sec. 5.7,
`undula.mc.NoiseEnsemble.flux_light_curve_covariance`, which contracts
the calibrated weights this module returns (a closed form on the
delivered images is in the companion note light_curve_covariance).
"""
from __future__ import annotations

import logging
import numbers
import os
from dataclasses import dataclass, field

import numpy as np

from .difference import DifferenceResult
from .noise import physical_variance
from .solve import _validate_cg_controls, check_converged, pcg

logger = logging.getLogger("undula.photometry")

__all__ = ["PhotometryResult", "SceneIndependentDifferenceCovariance",
           "PhysicalDifferenceCovariance", "covariance_solve", "measure_flux",
           "transformed_weight", "physical_retention",
           "physical_flux_variance", "support_weight", "delivered_variance",
           "get_covariance", "COVARIANCE_BATCH"]

#: Whether callers batch covariance right-hand sides through
#: ``apply_many`` (True) or apply the covariance column by column
#: (False, the default).  Lockstep inner solves run every column to the
#: slowest one's iteration count, which can make batched right-hand sides
#: slower than single ``apply`` calls; the multi-impulse probe sums of
#: `sample_window_kernels` provide the batching gain instead.  Set
#: ``UNDULA_COVARIANCE_BATCH=1`` to opt in.
COVARIANCE_BATCH = os.environ.get("UNDULA_COVARIANCE_BATCH", "0") == "1"


# -- the joint-fit objects, by the paper's names -----------------------------
# The photometry and the Monte Carlo read the joint model through these
# helpers: ``weighted_science_exposures``, ``weighted_science_exposure``,
# ``apply_weighting_operator``, ``science_index``, ``reference_exposures``.
# A reference-only model (or a stand-in without them) has no fitted science
# exposures.  Only these canonical names are supported.


def _weighted_science_exposures(model) -> list:
    """The fitted science exposures of a joint model, each with the
    weighting operator M of Eq. "joint-deflated-precision"; empty for a
    reference-only model."""
    seq = getattr(model, "weighted_science_exposures", None)
    return list(seq) if seq is not None else []


def _weighted_science_exposure(diff):
    """The differenced exposure's own entry among the fitted science
    exposures when it took part in the joint fit, else None."""
    return getattr(diff, "weighted_science_exposure", None)


def _apply_weighting(member, x):
    """M x, the weighting operator of Eq. "joint-deflated-precision"."""
    return member.apply_weighting_operator(x)


def _apply_weighting_many(member, x):
    """M x for a batch of science vectors (leading axis)."""
    return member.apply_weighting_operator_many(x)


def _science_index(model, science):
    """The index of ``science`` among the fitted science exposures of a
    joint model, else None."""
    f = getattr(model, "science_index", None)
    return None if f is None else f(science)


def _scene_only_note(diff):
    """None when the differenced exposure may have a transient flux; else
    the reason in words that it has none: it is a scene-only member of the
    joint fit (`WeightedScienceExposure.scene_only`), whose
    adopted template has no valid pixel."""
    member = _weighted_science_exposure(diff)
    if not getattr(member, "scene_only", False):
        return None
    b = _science_index(getattr(diff, "model", None), getattr(diff, "science", None))
    which = "this science exposure" if b is None else f"science exposure {b}"
    return (f"{which} is a scene-only member of the joint fit "
            f"({getattr(member, 'scene_only_reason', None)}): it constrains the static "
            "scene like a reference exposure, and its transient flux, flux error, "
            "photometric weight and leverage do not exist; its difference image and "
            "the difference's covariance remain available")


def _refuse_scene_only(diff, where, what="the transient flux is not measurable"):
    """Raise ValueError when the differenced exposure is a scene-only
    member of the joint fit (see `_scene_only_note`)."""
    note = _scene_only_note(diff)
    if note is not None:
        raise ValueError(f"{where}: {what}: {note}")


_JOINT_POSITION_ATOL = 1e-12


def _require_protected_joint_position(diff, positions, where: str, *, single: bool = False):
    """Refuse off-position calibrated photometry on a joint-fit member exposure."""
    member = _weighted_science_exposure(diff)
    if member is None:
        return
    protected = getattr(diff, "x_adopted", None)
    if protected is None:
        protected = getattr(member, "x_adopted", None)
    if protected is None:
        return
    prot = np.asarray(protected, float).ravel()
    arr = np.asarray(positions, float)
    if single:
        if arr.shape != (2,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"{where}: x_adopted must be a finite (x, y) plane coordinate")
        pts = arr[None, :]
    else:
        if arr.ndim != 2 or arr.shape[1] != 2 or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"{where}: positions must be finite shared-plane coordinates with shape (N, 2)"
            )
        pts = arr
    for p in pts:
        if float(np.linalg.norm(p - prot)) > _JOINT_POSITION_ATOL:
            raise ValueError(
                f"{where}: joint fit protects only the adopted position "
                f"({float(prot[0])}, {float(prot[1])}); got ({float(p[0])}, {float(p[1])}). "
                "Calibrating flux away from the protected position omits static-scene "
                "absorption; run a fit protecting the candidate position before "
                "measuring its flux"
            )


def _reference_exposures(model) -> list:
    """The reference exposures of the static-scene fit."""
    return list(getattr(model, "reference_exposures", None) or ())


def _default_tol(model, tol) -> float:
    """``tol``, or the model's own default solve tolerance when None
    (``model.default_solve_tol``, 1e-8 in double precision)."""
    if tol is not None:
        return float(tol)
    default = getattr(model, "default_solve_tol", None)
    return 1e-8 if default is None else float(default)


def _nested_summary(model, mark) -> dict:
    """The model-level solves recorded since ``mark`` (a previous
    ``len(model.solve_records)``): the solution-map solves nested in every
    covariance action, which the model checks and records.
    Keys ``solves``, ``iterations``, ``true_residual_max`` (None
    when there are none) and ``converged``."""
    records = getattr(model, "solve_records", None)
    if records is None:
        return dict(solves=0, iterations=0, true_residual_max=None, converged=True)
    since = getattr(records, "summary_since", None)
    if since is not None:
        return dict(since(mark))
    new = list(records)[mark:]
    return dict(solves=len(new), iterations=int(sum(int(r.iterations) for r in new)),
                true_residual_max=(max(float(r.true_residual) for r in new)
                                   if new else None),
                converged=all(r.converged for r in new))


def _solve_summary(outer, nested) -> dict:
    """Every solve behind one product: the outer CG records
    ``outer`` (CGInfo) and the ``nested`` summary of the model-level
    solves."""
    worst = [float(ci.true_residual) for ci in outer]
    if nested.get("true_residual_max") is not None:
        worst.append(float(nested["true_residual_max"]))
    return dict(outer_solves=len(outer), nested_solves=int(nested.get("solves", 0)),
                iterations=int(sum(int(ci.iterations) for ci in outer)
                               + int(nested.get("iterations", 0))),
                true_residual_max=(max(worst) if worst else None),
                converged=bool(all(ci.converged for ci in outer)
                               and nested.get("converged", True)))


def _allow_unconverged(model) -> bool:
    """The model's convergence policy: ``SceneFitConfig.allow_unconverged``."""
    return bool(getattr(getattr(model, "config", None), "allow_unconverged", False))


def _summary_component(components) -> str:
    """'physical' / 'scene-independent' when every image used that
    covariance, else 'mixed'."""
    comps = set(components)
    if comps == {"physical"}:
        return "physical"
    if comps <= {"scene-independent"}:
        return "scene-independent"
    return "mixed"


_FALLBACK_MESSAGE = (
    "%s: %d image(s) carry no physical variance map (physical_noise, the diagonal of "
    "Sigma / Xi of Eq. 'physical-noise-covariances') and use their scene-independent "
    "variance (Sigma~ / Xi~, Eq. 'practical-input-covariance-components') instead: %s.  "
    "Attach physical_noise=DiagonalNoise(variance, mask=...) to each image for the "
    "physical result, or request the scene-independent one explicitly (%s).")

_NAN_MESSAGE = (
    "%s: %d image(s) carry no physical variance map (physical_noise, the diagonal of "
    "Sigma / Xi of Eq. 'physical-noise-covariances'): %s.  The physical variance of the "
    "scene-independent weight needs every image's map, so flux_err, snr, "
    "information and zeta are NaN; the statistics at the scene-independent covariance "
    "are flux_err_scene_independent, snr_scene_independent, "
    "information_scene_independent and zeta_scene_independent.  Attach "
    "physical_noise=DiagonalNoise(variance, mask=...) to each image for the physical "
    "statistics.")

_WHITENING_STRING = (
    "{where}(transform='whitening') was removed: it measured on "
    "the native difference and quoted the result for the whitened one through the "
    "invariance result of App. B (Eq. 'om-invertible-variance') instead of operating "
    "directly on the delivered frame.  For the flux on the delivered difference use the paper's "
    "Sec. 5.6 route, photometry.support_weight(diff, x, PhysicalDifferenceCovariance(diff), "
    "transform=V) with photometry.delivered_variance(...), or pass the whitening V itself "
    "(an object with apply / adjoint, e.g. whitening.WhiteningTransform): "
    "{where}(diff, x, transform=V) measures omega . (V D) on the delivered image.")


@dataclass
class PhotometryResult:
    r"""Matched-filter photometry at one or more candidate positions.

    All arrays have one entry per requested position.  ``flux_err``,
    ``snr``, ``information`` and ``zeta`` are the PHYSICAL statistics of
    the weight actually used; the statistics at the scene-independent
    covariance exist only under their own ``*_scene_independent`` names.
    flux        : F-hat = Re[omega^H D], the calibrated flux estimate
                  (Eq. "flux-estimator"; Eq. "joint-flux-estimator"); with
                  a transformation V, omega . (V D) (``frame``).
    flux_err    : 1-sigma error Var^{1/2}, Var = omega^H Delta omega the
                  physical variance of the first equality of Eq.
                  "flux-variance" (Eq. "joint-flux-variance"), from one
                  `PhysicalDifferenceCovariance` action (through V when
                  transformed); random noise only: the flux-estimate bias
                  of Eq. "flux-bias" is not evaluated here.  Under
                  ``covariance="scene-independent"`` it is the physical
                  variance of the scene-independent weight when every
                  image carries its physical map, and NaN otherwise
                  (see ``flux_err_scene_independent``).
    snr         : the OBSERVED significance Z = flux / flux_err.  The
                  paper's signal-to-noise ratio (Eq. "transient-snr") is
                  F_b I^{1/2} with the TRUE flux.
    information : I = 1 / Var, the physical flux information of the
                  weight actually used (the paper's calligraphic I_b).
    zeta        : S/N retention (Eq. "snr-retention"): (I / I_inf)^{1/2}
                  with I_inf of Eq. "ideal-reference-snr" at the physical
                  Xi and the same calibration templates as the weight;
                  for a weight other than the paper's optimal one, the
                  retention of THAT weight.
    zeta_info   : baseline variance, covariance/convergence provenance and an
                  unavailable reason when zeta is NaN. The baseline is on the
                  full valid transformed domain, without the production disk.
    information_calibration : 1 / (script-G_b^{-1})^{11}, the second
                  equality of Eq. "flux-variance" for the covariance-aware
                  weight at the physical covariance (equal to
                  ``information`` to the solve tolerance); NaN for the
                  template weight and the scene-independent weight.  A
                  diagnostic.
    flux_err_scene_independent, snr_scene_independent,
    information_scene_independent, zeta_scene_independent : the same
                  statistics at the scene-independent covariance script-C
                  (Eq. "practical-background-covariance") and baseline
                  Xi~, filled only under ``covariance="scene-independent"``
                  (NaN otherwise).
    positions   : the (Npos, 2) plane positions measured.
    weight      : 'optimal' (covariance-aware, Eq. "flux-weight" with the
                  physical Delta), 'optimal(scene-independent)' (the same
                  prescription at script-C), 'template' (the Xi~-metric
                  template weight), and with a general V
                  'optimal(transformed)', 'optimal(transformed,
                  scene-independent)', 'template(transformed)'.
    covariance  : 'physical' or 'scene-independent': the covariance of
                  the request (App. B's Delta of Eq. "om-model" for the
                  optimal weight).
    component   : the covariance behind the quoted physical statistics:
                  'physical', 'scene-independent' (every image fell back
                  to its ``noise``; under ``covariance=
                  "scene-independent"`` without every map: no physical
                  statistic exists) or 'mixed'; ``image_components`` has
                  the per-image record.
    frame       : 'native' (V = I) or 'transformed' (the output space of
                  the given V): the coordinates of ``weights``.
    cg_info     : per position, the list of CGInfo of the OUTER solves
                  of the weight (the certification columns of the optimal
                  weight; with a general V the template columns of the
                  template weight; empty for the native template weight)
                  and, on the scene-independent route with a general V,
                  of the output-space baseline of the scene-independent
                  statistics.  The baseline of the physical statistics
                  (``zeta``) is solved inside `physical_retention`, on
                  either route, and its records are not stored here:
                  their summary is ``zeta_info[i]["baseline_solve_summary"]``,
                  and they are counted in ``solve_summary``.  Every solve
                  is checked: an unconverged one raises
                  `solve.ConvergenceError` unless
                  ``SceneFitConfig.allow_unconverged``.
    solve_summary : per position, every solve behind the result:
                  ``outer_solves`` (``cg_info``, plus the solves of
                  the ``zeta`` baseline), ``nested_solves``
                  (the solution-map solves inside every covariance action,
                  recorded in ``model.solve_records``), ``iterations``,
                  ``true_residual_max`` and ``converged``.
    weights     : one flat vector per position in the coordinates of
                  ``frame``: the CALIBRATED weight omega on every path,
                  so Re[omega^H D] = flux on the native difference, or
                  omega . (V D) on the transformed one.

    Paper
    -----
    Sec. 3.4 (sec:flux-statistics) and Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux
      Statistics.
      flux            \widehat F_b = \Re[(\omega^p)^*D_p] (joint \widehat F_{{\rm J},b})
                        Eq. 48 (eq:flux-estimator), Eq. 97 (eq:joint-flux-estimator)
      flux_err        [(\omega^p)^*\Delta_{pq}\omega^q]^{1/2}, the first equality of the variance
                        Eq. 52 (eq:flux-variance), Eq. 100 (eq:joint-flux-variance)
      snr             \widehat F_b\,\mathcal I_b^{1/2}, the observed significance (not \mathscr N_b)
                        Eq. 53 (eq:transient-snr), Eq. 101 (eq:joint-transient-snr)
      information     1/\operatorname{Var}(\widehat F_b) of the weight used (\mathcal I_b for the
                        covariance-aware weight)
                        Eq. 52 (eq:flux-variance), Eq. 100 (eq:joint-flux-variance)
      zeta            \zeta_b (joint \zeta_{{\rm J},b}) of the weight used
                        Eq. 57 (eq:snr-retention), Eq. 102 (eq:joint-snr-retention)
      information_calibration
                      1/[(\mathscr G_b^{-1})^{11}], the second equality
                        Eq. 52 (eq:flux-variance), Eq. 100 (eq:joint-flux-variance)
      *_scene_independent
                      the same statistics with \mathcal C_\oslash in place of \Delta
                        Eq. 62 (eq:practical-background-covariance),
                        Eq. 104 (eq:joint-background-covariance)
      positions       \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
      weights         \omega^p (joint \omega_{\rm J}^p), or the weight on V D
                        Eq. 49 (eq:flux-weight), Eq. 98 (eq:joint-flux-weight),
                        Eq. B8 (eq:om-optimal-weight)
      covariance      the covariance \Delta of the weight: \Delta_\oslash|_I or \mathcal C_\oslash
                        Eq. B2 (eq:om-model)
    Differs from the paper: ``snr`` is the observed significance \widehat F_b/\sigma_F, while the
      S/N \mathscr N_b := F_b\mathcal I_b^{1/2} of Eq. 53 (eq:transient-snr) (joint
      Eq. 101 (eq:joint-transient-snr)) takes the true flux; for a weight other than the
      covariance-aware one, ``information`` and ``zeta`` are those of that weight (the paper defines
      \mathcal I_b and \zeta_b for the weight of Eq. 49 (eq:flux-weight), joint
      Eq. 98 (eq:joint-flux-weight)).
    Beyond the paper: the ``*_scene_independent`` statistics (the formulas of
      App. B (app:optimal-photometry) with \mathcal C_\oslash as the covariance; the paper quotes
      flux statistics at the physical \Delta only) and the template weight ('template').
    """

    flux: np.ndarray
    flux_err: np.ndarray
    snr: np.ndarray
    information: np.ndarray
    zeta: np.ndarray
    positions: np.ndarray
    weight: str = "optimal"
    cg_info: list = field(default_factory=list, repr=False)
    weights: list = field(default_factory=list, repr=False)
    covariance: str = "physical"
    component: str = "physical"
    image_components: dict = field(default_factory=dict, repr=False)
    frame: str = "native"
    information_calibration: np.ndarray = None
    flux_err_scene_independent: np.ndarray = None
    snr_scene_independent: np.ndarray = None
    information_scene_independent: np.ndarray = None
    zeta_scene_independent: np.ndarray = None
    solve_summary: list = field(default_factory=list, repr=False)
    # per-position baseline/variance provenance and unavailable reason.
    zeta_info: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        n = np.asarray(self.flux).shape[0]
        for name in ("information_calibration", "flux_err_scene_independent",
                     "snr_scene_independent", "information_scene_independent",
                     "zeta_scene_independent"):
            if getattr(self, name) is None:
                setattr(self, name, np.full(n, np.nan))


    @property
    def converged(self) -> np.ndarray:
        """Per position: EVERY solve behind the result reached its
        tolerance, the solution-map solves nested in each covariance
        action included (``solve_summary``); False is possible only
        under ``SceneFitConfig.allow_unconverged``."""
        if len(self.solve_summary) == len(self.cg_info):
            return np.array([bool(s["converged"]) for s in self.solve_summary],
                            dtype=bool)
        return np.array([all(ci.converged for ci in infos)
                         for infos in self.cg_info], dtype=bool)

    @property
    def true_residual_max(self) -> np.ndarray:
        """Per position: the worst true relative residual of every solve
        behind the result (NaN where none ran)."""
        return np.array([np.nan if s.get("true_residual_max") is None
                         else float(s["true_residual_max"])
                         for s in self.solve_summary], dtype=float)


NESTED_TOL_FACTOR = 0.1
"""The certification solves (`measure_flux`,
`transformed_weight`, `covariance_solve`) are outer conjugate gradients
whose operator nests solution-map solves (Eq. "solution-map-action").
Their true residual is measured with that inexact operator, so it floors
at about the nested tolerance: at equal tolerances it can land slightly
above ``tol``.  The nested solves of these routes therefore run at
``NESTED_TOL_FACTOR`` x ``tol`` (tighter, never looser), floored at the
tolerance the model's precision can certify (`_nested_tol`)."""

NESTED_TOL_FLOOR_DOUBLE = 1e-12
"""The smallest nested tolerance asked of a double-precision fit: below
about this level CG's true residual stalls at floating-point rounding."""


def _nested_tol(model, tol) -> float:
    """The certification operator's nested tolerance, floored for double precision."""
    return max(NESTED_TOL_FACTOR * float(tol), NESTED_TOL_FLOOR_DOUBLE)

LARGE_TILE_MODES = 5_000
"""Retained-mode count above which the nested exact solves get slow
(about L = 32 at the Roman band limit on CPU); a one-time log line then
says so."""

COVARIANCES = ("physical", "scene-independent")
"""The values of every ``covariance=`` argument of this module: the
paper's names of the two covariances of Eq.
"practical-input-covariance-components"."""


def _covariance_word(covariance, *, where) -> str:
    """Validate the two canonical covariance names."""
    if isinstance(covariance, str) and covariance in COVARIANCES:
        return covariance
    raise ValueError(f"{where}: covariance {covariance!r} not in {COVARIANCES}")


def _warn_large_tile_solve(diff: DifferenceResult) -> None:
    """Warn once per DifferenceResult when a nested exact-covariance CG solve runs
    on a large retained mode set (construction and .apply() alone run no outer solve)."""
    n_band = int(diff.model.modes.n_band)
    if n_band > LARGE_TILE_MODES and "route" not in diff._cache:
        diff._cache["route"] = "exact"
        logger.warning("exact-covariance solves on %d retained modes: the nested route "
                       "may be slow at this size; the production photometry is the "
                       "support-confined weight of Sec. 5.6 with one exact covariance "
                       "action for its variance (support_weight, delivered_variance), "
                       "and this converged solve is the certification baseline", n_band)


def resolve_covariance(diff: DifferenceResult, covariance="scene-independent", *,
                       where="get_covariance") -> str:
    """Validate the covariance of a route that evaluates the
    SCENE-INDEPENDENT covariance script-C of the native difference (Eq.
    "practical-background-covariance"; joint member script-C_J, Eq.
    "joint-background-covariance"): returns 'scene-independent'.
    'physical' raises, naming PhysicalDifferenceCovariance.  Other
    covariance selectors are refused."""
    route = _covariance_word(covariance, where=where)
    if route == "physical":
        raise ValueError(
            f"{where}: covariance='physical' is not served here: this route evaluates the "
            "scene-independent covariance script-C (Eq. 'practical-background-"
            "covariance'); the physical covariance of the native difference is "
            "PhysicalDifferenceCovariance(diff, tol, maxiter), with the maps read from "
            "the images")
    return route


def _to_host(arr):
    return arr.get() if hasattr(arr, "get") else arr


def _masked_covariance_vector(xp, valid, values, *, name, check_finite=False):
    """Project a pixel vector onto the covariance's valid science domain.

    A masked pixel may contain NaN or infinity. Selection must happen before
    arithmetic: multiplying by zero does not remove either value. Solves and
    scalar quadratic forms also check the remaining entries at their boundary;
    repeated matrix-free actions avoid an extra device synchronization per CG
    iteration. This projection never changes or silently masks a valid pixel.
    """
    vector = xp.asarray(values, dtype=complex)
    if vector.shape != valid.shape:
        raise ValueError(f"{name} must have shape {valid.shape}, got {vector.shape}")
    vector = xp.where(valid, vector, 0.0)
    if check_finite and not bool(xp.all(xp.isfinite(vector))):
        raise ValueError(f"{name} contains non-finite values on valid science pixels")
    return vector


class SceneIndependentDifferenceCovariance:
    r"""Matrix-free SCENE-INDEPENDENT covariance of one difference product
    at the pair (Sigma~, Xi~) with V = I: the paper's scene-independent
    covariance of the native difference, script-C =
    Delta[Sigma~, Xi~]|_{V=I} (Eq. "practical-background-covariance";
    joint member script-C_J, Eq. "joint-background-covariance"), the
    first lines of Eqs. "matrix-free-background-action" and
    "joint-matrix-free-covariance-action" (actions W1 / W2 of Table 1,
    in the order listed there).  It coincides with the
    physical Delta|_I of Eq. "cd" / "joint-cd" only when
    Sigma' = Xi' = 0 (Eq. "practical-input-covariance-components").
    See the module docstring for the two forms.  Provides the solve
    script-C w = d, the Delta^+ of Eq. "flux-weight" at the
    scene-independent pair.

    covariance : 'scene-independent' (the scene covariance Q H Q: the
                 paper's Pi of Eq. "scene-covariance", which is written
                 with the physical Sigma, evaluated at the
                 scene-independent Sigma~).
    tol, maxiter : relative residual and iteration budget of the OUTER
                 conjugate gradients on C (``solve``); ``tol`` defaults to
                 the model's ``default_solve_tol``.
    inner_maxiter : iteration budget of the NESTED ridged solves inside
                 every action of C -- the solution-map applications of
                 Eq. "solution-map-action", which are the fit's own
                 linear systems (H_lam).  Default: the larger of
                 ``maxiter`` and the fit's ``SceneFitConfig.maxiter``,
                 keeping the nested solves from truncating on
                 ill-conditioned fits.
    inner_tol  : tolerance of the nested solves (default: ``tol``).

    ``component`` is always 'scene-independent'.
    ``weighted_science_exposure`` is the differenced exposure's own entry
    among the fitted science exposures of a joint model (with its
    weighting operator M of Eq. "joint-deflated-precision"), None when it
    did not take part in the fit.

    Paper
    -----
    Sec. 5.4 (sec:computable-statistics), Native Difference and Its Covariances.
      diff            the native difference D_\oslash|_I of science exposure b
                        Eq. 123 (eq:native-difference)
      covariance      'scene-independent': the pair (\widetilde\Sigma, \widetilde\Xi)
                        Eq. 60 (eq:practical-input-covariance-components)
      inner_maxiter, inner_tol
                      the nested solves Q_{\oslash,\lambda,k}g  Eq. 122 (eq:solution-map-action)
      self            \mathcal C (reference-only) or \mathcal C_{\rm J} (joint member)
                        Eq. 62 (eq:practical-background-covariance),
                        Eq. 104 (eq:joint-background-covariance)
      apply(v)        (\mathcal C_\oslash)_{\ell m}v^m, actions W1 / W2
                        Eq. 129 (eq:matrix-free-background-action),
                        Eq. 130 (eq:joint-matrix-free-covariance-action), Table 1 (tab:actions)
    Formula, Eq. 62 (eq:practical-background-covariance): \mathcal C_{\ell m} :=
      \Delta_{\ell m}[\widetilde\Sigma,\widetilde\Xi]\big|_{V=I} =
      B_{\ell\alpha}G^{\alpha i}\widetilde\Sigma_{ij}\left(G^{\beta j}\right)^*B_{m\beta}^* +
      \widetilde\Xi_{\ell m}
    Formula, Eq. 104 (eq:joint-background-covariance): \mathcal C_{\rm J} :=
      \Delta_{\rm J}[\widetilde\Sigma,\widetilde\Xi]\big|_{V=I}
    """

    def __init__(self, diff: DifferenceResult, covariance="scene-independent",
                 tol=None, maxiter=300, inner_maxiter=None, inner_tol=None):
        covariance = resolve_covariance(diff, covariance,
                                        where="SceneIndependentDifferenceCovariance")
        self.diff = diff
        self.model = model = diff.model
        self.xp = xp = model.xp
        self.sci = sci = diff.science_operator
        self.covariance = covariance
        tol = _default_tol(model, tol)
        self.tol, self.maxiter = tol, maxiter
        self.inner_maxiter = _inner_budget(model, maxiter, inner_maxiter)
        # tolerance of the nested solves (default: ``tol``)
        self.inner_tol = float(tol) if inner_tol is None else float(inner_tol)
        self.k = model.refine
        w = sci.weights
        self.valid = w > 0
        self.var = xp.where(self.valid, 1.0 / xp.where(self.valid, w, 1.0),
                            0.0)
        self.weights = w
        self.inner_iterations = 0
        self.weighted_science_exposure = _weighted_science_exposure(diff)
        self.member = self.weighted_science_exposure is not None


    @property
    def component(self) -> str:
        """The covariance this action uses: always 'scene-independent'
        (Sigma~, Xi~ of Eq. "practical-input-covariance-components")."""
        return "scene-independent"

    @property
    def image_components(self) -> dict:
        """The per-image record: every image enters with its
        scene-independent variance."""
        return {label: "scene-independent" for label, _ in _images(self.diff)}

    # -- operator ---------------------------------------------------------
    def _q(self, a, k):
        y, it = self.model.q_apply(a, k=k, tol=self.inner_tol,
                                   maxiter=self.inner_maxiter)
        self.inner_iterations += it
        return y

    def apply(self, v):
        r"""script-C v on the valid science pixels (v device complex, full
        pixel length; masked entries are ignored and zeroed): the first
        line of Eq. "matrix-free-background-action" (joint member: of Eq.
        "joint-matrix-free-covariance-action"), in the order of actions
        W1 / W2 of Table 1.

        Paper
        -----
        Sec. 5.4 (sec:computable-statistics), Native Difference and Its Covariances.
          v        a trial science-pixel vector v^m          Eq. 124 (eq:covariance-first-pass)
          returns  (\mathcal C_\oslash)_{\ell m}v^m, actions W1 / W2
                     Eq. 129 (eq:matrix-free-background-action),
                     Eq. 130 (eq:joint-matrix-free-covariance-action), Table 1 (tab:actions)
        Formula, Eq. 129 (eq:matrix-free-background-action), first line: \mathcal C_{\ell m}v^m =
          B_{\ell\alpha}Q_{\lambda,k}^{\alpha\beta}H_{\beta\gamma}\mathfrak q^\gamma +
          \widetilde\Xi_{\ell m}v^m
        Formula, Eq. 130 (eq:joint-matrix-free-covariance-action), first line:
          (\mathcal C_{\rm J})_{\ell m}v^m = B_{\ell\alpha}Q_{{\rm J},\lambda,k}^{\alpha\beta}
          \bigl((H_{\rm J})_{\beta\gamma}\mathfrak q_{\rm J}^\gamma -
          B_{m\beta}^*\mathfrak c^m[\widetilde\Xi]\bigr) - (\mathfrak b_{\rm J})_\ell[\widetilde\Xi]
          + \widetilde\Xi_{\ell m}v^m
        """
        sci = self.sci
        v = _masked_covariance_vector(self.xp, self.valid, v, name="covariance input")
        xv = self.var * v                                    # Xi~ v
        q = self._q(sci.adjoint(v), self.k)                  # fraktur q = Q B^H v
        if self.member:
            # the cross vectors of Eqs. "joint-cross-vector-c" / "joint-cross-vector-b"
            member = self.weighted_science_exposure
            c_adj = sci.adjoint(_apply_weighting(member, xv))        # B^H c[Xi~], c[Xi~] = M Xi~ v
            b_vec = self.var * _apply_weighting(member, sci.apply(q))  # b_J[Xi~] = Xi~ M B q
        z = self.model.normal_apply(q)                       # H q (joint member: H_J q)
        out = xv
        if self.member:
            z, out = z - c_adj, out - b_vec
        return (out + sci.apply(self._q(z, self.k))) * self.valid   # + B Q z

    def _q_many(self, a, k):
        """`_q` over the leading axis of ``a``: one `q_apply_many` (the
        batched ridged solves of `reference.q_apply_many`) and the same
        inner-iteration bookkeeping."""
        y, it = self.model.q_apply_many(a, k=k, tol=self.inner_tol,
                                        maxiter=self.inner_maxiter)
        self.inner_iterations += int(it)
        return y

    def apply_many(self, V):
        r"""`apply` on every row of V (M, nsamp) -> (M, nsamp): the same
        chain of Eq. "matrix-free-background-action" per row, through the
        batched primitives (`adjoint_many` / `apply_many`,
        `q_apply_many`, `_normal.apply_many`), equal to a loop of
        `apply` up to the summation order of the batched evaluations.
        A joint member's cross terms are not batched: for a member each
        row goes through `apply`."""
        xp, sci = self.xp, self.sci
        V = xp.stack([_masked_covariance_vector(
            xp, self.valid, row, name="covariance input")
            for row in xp.asarray(V, complex)])
        if self.member:
            return xp.stack([self.apply(row) for row in V])
        xv = self.var[None, :] * V                           # Xi~ v
        q = self._q_many(sci.adjoint_many(V), self.k)        # q = Q B^H v
        z = self.model._normal.apply_many(q)               # H q
        return (xv + sci.apply_many(self._q_many(z, self.k))
                ) * self.valid[None, :]                    # + B Q z

    # -- solves -----------------------------------------------------------
    def _woodbury_warm_start(self, d):
        """w = (Xi~ + B H_lam^{-1} B^H)^{-1} d by the Woodbury identity:
        [(H + lam I) + B^H Xi~^{-1} B] z = B^H Xi~^{-1} d,
        w = Xi~^{-1} (d - B z).  One mode-grid CG solve; used ONLY as
        the warm start of the exact covariance solve (close at order
        lam on weakly measured modes), never as an answer."""
        model, sci, xp = self.model, self.sci, self.xp
        g = sci.adjoint_weighted(d)                          # B^H Xi~^{-1} d
        pre_diag = model.normal_diag() + model.lam + sci.normal_term_diag()
        pre_diag = xp.where(pre_diag > 0, pre_diag, 1.0)

        def joint_op(coeff):
            return model.normal_apply_ridged(coeff) + sci.normal_term_apply(coeff)

        z, info = pcg(joint_op, g, precond=lambda r: r / pre_diag,
                      tol=self.tol, maxiter=self.inner_maxiter, xp=xp)
        self.inner_iterations += info.iterations
        return self.weights * (d - sci.apply(z)), info

    def solve(self, d, warm_start=None, tol=None, maxiter=None,
              label="scene-independent covariance solve"):
        r"""script-C w = d on the valid pixels.  Returns (w, CGInfo); w is a
        device complex vector, zero on masked pixels. Masked entries of
        ``d`` and ``warm_start`` are ignored, including NaN and infinity;
        non-finite entries on valid pixels raise ValueError. ``warm_start`` is
        the CG initial iterate (default: the analytic warm start);
        ``tol`` / ``maxiter`` default to this object's.  The solve is
        checked: one whose true residual misses the tolerance raises
        `solve.ConvergenceError` unless the fit's
        ``SceneFitConfig.allow_unconverged``.

        Paper
        -----
        App. B (app:optimal-photometry), Covariance-Aware Linear Photometry.
          d        a science-pixel vector, e.g. a template column T_{\ell c}
                     Eq. 17 (eq:joint-tangent-columns)
          returns  w = (\mathcal C_\oslash)^+d: with d = T_{\ell c}, the column Z^p{}_c at \Delta =
                     \mathcal C_\oslash  Eq. B8 (eq:om-optimal-weight)
        """
        xp = self.xp
        _warn_large_tile_solve(self.diff)
        d = _masked_covariance_vector(
            xp, self.valid, d, name="covariance right-hand side", check_finite=True)
        if warm_start is not None:
            warm_start = _masked_covariance_vector(
                xp, self.valid, warm_start, name="covariance warm start", check_finite=True)
        if warm_start is None:
            if self.member:
                warm_start = self.weights * d                # Xi~^{-1} d
            else:
                warm_start, _ = self._woodbury_warm_start(d)
        n0 = self.inner_iterations
        w, info = pcg(self.apply, d, precond=lambda r: r * self.weights,
                      warm_start=warm_start,
                      tol=self.tol if tol is None else float(tol),
                      maxiter=self.maxiter if maxiter is None else int(maxiter),
                      xp=xp, label=label)
        info.inner_iterations = self.inner_iterations - n0
        check_converged(info, allow_unconverged=_allow_unconverged(self.model))
        return xp.where(self.valid, w, 0.0), info

    def quadratic_form(self, v):
        r"""Re(v^H script-C v): the scene-independent variance of the
        linear statistic v^H D.

        Paper
        -----
        App. B (app:optimal-photometry), Covariance-Aware Linear Photometry.
          v        a fixed weight \mathfrak u^p              Eq. B7 (eq:om-moments)
          returns  (\mathfrak u^p)^*(\mathcal C_\oslash)_{pq}\mathfrak u^q, the scene-independent
                     component of the variance
                     Eq. B7 (eq:om-moments), Eq. 61 (eq:practical-covariance-components)
        """
        # Both factors of the contraction must exclude masked NaNs, even
        # when apply() already returns zeros at those pixels.
        v = _masked_covariance_vector(
            self.xp, self.valid, v, name="covariance weight", check_finite=True)
        return float(self.xp.vdot(v, self.apply(v)).real)


def get_covariance(diff: DifferenceResult, covariance="scene-independent", tol=None,
                   maxiter=300, inner_maxiter=None,
                   inner_tol=None) -> SceneIndependentDifferenceCovariance:
    r"""The `SceneIndependentDifferenceCovariance` of a difference product,
    cached on the product so that repeated photometry, whitening and
    detection calls share it (and its count of inner iterations;
    construction itself runs no solve).  ``covariance``:
    'scene-independent';
    'physical' raises, naming `PhysicalDifferenceCovariance`, because the
    callers of this function (the whitening probes, the Sec. 6.2 check,
    detection) need the scene-independent covariance.  ``tol`` defaults to the
    model's ``default_solve_tol``; ``inner_maxiter`` is the budget of the
    nested solution-map solves (default: the larger of ``maxiter`` and
    the fit's ``SceneFitConfig.maxiter``).

    Paper
    -----
    Sec. 5.4 (sec:computable-statistics), Native Difference and Its Covariances.
      diff            the native difference D_\oslash|_I of science exposure b
                        Eq. 123 (eq:native-difference)
      covariance      'scene-independent': the pair (\widetilde\Sigma, \widetilde\Xi)
                        Eq. 60 (eq:practical-input-covariance-components)
      inner_maxiter, inner_tol
                      the nested solves Q_{\oslash,\lambda,k}g  Eq. 122 (eq:solution-map-action)
      returns         the action of \mathcal C (joint member: \mathcal C_{\rm J})
                        Eq. 62 (eq:practical-background-covariance),
                        Eq. 104 (eq:joint-background-covariance)
    """
    covariance = resolve_covariance(diff, covariance, where="get_covariance")
    tol = _default_tol(diff.model, tol)
    inner = _inner_budget(diff.model, maxiter, inner_maxiter)
    itol = float(tol) if inner_tol is None else float(inner_tol)
    key = ("cov", covariance, float(tol), int(maxiter), int(inner), itol)
    cov = diff._cache.get(key)
    if cov is None:
        cov = SceneIndependentDifferenceCovariance(
            diff, covariance=covariance, tol=tol, maxiter=maxiter,
            inner_maxiter=inner, inner_tol=itol)
        diff._cache[key] = cov
    return cov


def _inner_budget(model, maxiter, inner_maxiter=None) -> int:
    """Iteration budget of the nested ridged solves of a covariance
    action (the solution-map applications of Eq. "solution-map-action"):
    the caller's ``inner_maxiter`` if given, else the larger of the
    outer ``maxiter`` and the fit's own ``SceneFitConfig.maxiter`` -- the
    inner systems are the fit's systems, so they get at least the
    budget the fit had."""
    if inner_maxiter is not None:
        return int(inner_maxiter)
    cfg_max = getattr(getattr(model, "config", None), "maxiter", None)
    return max(int(maxiter), int(cfg_max) if cfg_max is not None else 0)


def _check_variance_map(xp, s, where, name):
    """A supplied physical variance map must be finite and non-negative
    on the pixels that carry weight (masked pixels may hold anything)."""
    finite = xp.isfinite(s)
    bad = where & ~(finite & (xp.where(finite, s, 0.0) >= 0))
    n_bad = int(xp.sum(bad))
    if n_bad:
        raise ValueError(f"PhysicalDifferenceCovariance: {name} is non-finite or "
                         f"negative on {n_bad} valid pixels")


def _images(diff) -> list:
    """(label, exposure or None) of every image behind the covariance of a
    difference product, with the labels `PhysicalDifferenceCovariance`
    records: the reference exposures (operator order), the fitted science
    exposures of a joint model, and the differenced exposure when it is
    not one of them."""
    model = diff.model
    normal = getattr(model, "_normal", None)
    ref_normal = getattr(normal, "reference", normal)
    ops = getattr(ref_normal, "operators", None)
    refs = _reference_exposures(model)
    n_ref = len(ops) if ops is not None else len(refs)
    if len(refs) != n_ref:
        refs = [None] * n_ref
    out = [(f"reference exposure {a}", e) for a, e in enumerate(refs)]
    member = _weighted_science_exposure(diff)
    for b, exposure in enumerate(_weighted_science_exposures(model)):
        label = (f"science exposure {b} (fitted, differenced)" if exposure is member
                 else f"science exposure {b} (fitted)")
        out.append((label, getattr(exposure, "science", None)))
    if member is None:
        out.append(("differenced science exposure", diff.science))
    return out


def _missing_physical_maps(diff) -> list:
    """The labels of the images behind a product that carry no physical
    variance map (``physical_noise``)."""
    return [label for label, exposure in _images(diff)
            if physical_variance(exposure) is None]


class PhysicalDifferenceCovariance:
    r"""Matrix-free PHYSICAL covariance of the native difference,
    Delta|_I (paper Eq. "cd" / "joint-cd" at V = I), at the per-pixel
    physical variance maps of the images (the diagonal input covariances
    to which Section 5 restricts the implementation): the second lines of
    Eqs. "matrix-free-background-action" (reference-only) and
    "joint-matrix-free-covariance-action" (joint member) -- actions
    P3 / P4 of Table 1, in its 'Photometry' group -- which differ
    from the scene-independent `SceneIndependentDifferenceCovariance` only
    in the input covariances,

        Delta v   = B Q H[Sigma] q + Xi v,                 q = Q B^H v,
        Delta_J v = B Q_J (H_J[Sigma, Xi] q - B^H c[Xi]) - b_J[Xi] + Xi v,

    with q = Q B^H v the coefficient vector of Eq.
    "covariance-first-pass" (the paper's fraktur q), H[Sigma] =
    A^H Sigma~^{-1} Sigma Sigma~^{-1} A (Eq. "normal-matrix-of-covariance";
    H[Sigma~] = H), H_J[Sigma, Xi] = H[Sigma] + sum_{script-b}
    B_{script-b}^H M_{script-b} Xi_{script-b} M_{script-b} B_{script-b}
    over the fitted science exposures script-b (Eq.
    "joint-normal-matrix-of-covariance"), and the two cross vectors of
    the differenced member, fraktur c[Xi] = M Xi v from the trial vector
    (Eq. "joint-cross-vector-c") and fraktur b_J[Xi] = Xi M B q from the
    coefficient vector (Eq. "joint-cross-vector-b").  Each action
    costs one adjoint and one forward action of B, two solution-map
    applications (Eq. "solution-map-action"), and a forward plus
    adjoint action of every reference (and fitted science) exposure;
    a joint member adds one adjoint action of B for B^H fraktur c[Xi]
    and one forward action for fraktur b_J[Xi].  These are the counts
    and the order of Table 1: P3 = R4, S5, P1, S5, R3 and P4 = R4, S6,
    R4, R3, P2, S6, R3 (the cross vectors right after q), with P1 / P2 =
    ``normal_apply``, the normal matrices at the physical covariances.

    It is the covariance behind the photometric weight of Sec. 5.6: the
    action of the delivered covariance Delta-bullet = V Delta|_I V^H
    (Eq. "delivered-physical-covariance", both constructions; actions
    P5 = W5, P3, W3 and P6 = W6, P4, W4 of Table 1) is the adjoint
    whitening, this action, and the whitening, which `support_weight`
    runs inside its conjugate gradients and `delivered_variance` applies
    to a delivered weight; ``quadratic_form`` gives the physical variance
    omega^H Delta|_I omega of a native weight.

    The physical variance maps are READ FROM THE IMAGES:
    ``physical_noise`` of every reference exposure, of every fitted
    science exposure of a joint model and of the differenced exposure
    (``diff.science``).  An image without one enters with its
    scene-independent variance (``noise``: Sigma~ / Xi~), and ONE warning
    names every such image; the scene-independent covariance itself is
    `SceneIndependentDifferenceCovariance`.  ``component`` reports the
    covariance the action actually uses: 'physical', 'scene-independent'
    (every image fell back) or 'mixed', and ``image_components`` the
    per-image record.
    ``science_physical_variances`` holds the physical Xi of the fitted
    science exposures of a joint model (one flat device map each; empty
    for a reference-only model), ``xi`` the one of the differenced
    exposure.  ``weighted_science_exposures`` are those fitted science
    exposures (each with its weighting operator M of Eq.
    "joint-deflated-precision"; empty for a reference-only model) and
    ``weighted_science_exposure`` the differenced exposure's own entry
    (None when it did not take part in the fit).

    tol, maxiter   : controls of the nested solution-map solves (defaults
                     tol = 1e-3, maxiter = 1500); the budget is at
                     least the fit's own ``SceneFitConfig.maxiter`` (the
                     inner systems are the fit's systems, Eq.
                     "solution-map-action"), so a small ``maxiter`` cannot
                     truncate them.  The nested solves follow the fit's
                     convergence policy.
                     ``maxiter`` as given is also the default iteration cap
                     of the outer conjugate gradients of `solve`.
    Paper
    -----
    Sec. 5.4 (sec:computable-statistics), Native Difference and Its Covariances.
      diff            D_\oslash|_I of science exposure b; each image's ``physical_noise`` is the
                        diagonal of \Sigma or \Xi
                        Eq. 123 (eq:native-difference), Eq. 43 (eq:physical-noise-covariances)
      tol, maxiter    the nested solves Q_{\oslash,\lambda,k}g  Eq. 122 (eq:solution-map-action)
      .science_physical_variances
                      \Xi(\mathscr b) of the fitted science exposures
                        Eq. 43 (eq:physical-noise-covariances)
      .xi             \Xi of exposure b  Eq. 43 (eq:physical-noise-covariances)
      self            \Delta|_I (reference-only) or \Delta_{\rm J}|_I (joint member), at V=I
                        Eq. 46 (eq:cd), Eq. 96 (eq:joint-cd)
      normal_apply(h)
                      H[\Sigma]h (joint: H_{\rm J}[\Sigma,\Xi]h), actions P1 / P2
                        Eq. 127 (eq:normal-matrix-of-covariance),
                        Eq. 128 (eq:joint-normal-matrix-of-covariance)
      apply(v)        (\Delta_\oslash|_I)_{\ell m}v^m, actions P3 / P4
                        Eq. 129 (eq:matrix-free-background-action),
                        Eq. 130 (eq:joint-matrix-free-covariance-action), Table 1 (tab:actions)
    Formula, Eq. 46 (eq:cd): \Delta_{pq} := \operatorname{Cov}(D_p,D_q\mid f,F_b) =
      V_p{}^\ell\left[B_{\ell\alpha}\Pi^{\alpha\beta}B_{m\beta}^* +
      \Xi_{\ell m}\right]\left(V_q{}^m\right)^*
    Formula, Eq. 96 (eq:joint-cd): (\Delta_{\rm J})_{pq} :=
      \operatorname{Cov}\bigl((D_{\rm J})_p,(D_{\rm J})_q\mid f,\{F_{\mathscr b}\}\bigr) =
      V_p{}^\ell\bigl[B_{\ell\alpha}\Pi_{\rm J}^{\alpha\beta}B_{m\beta}^* -
      \Upsilon_{{\rm J},\ell}{}^{\beta}B_{m\beta}^* -
      B_{\ell\alpha}(\Upsilon_{{\rm J},m}{}^{\alpha})^* + \Xi_{\ell m}\bigr]\bigl(V_q{}^m\bigr)^*
    Differs from the paper: an image without a physical map (``physical_noise``) enters with its
      scene-independent variance (\widetilde\Sigma or \widetilde\Xi of
      Eq. 60 (eq:practical-input-covariance-components)), i.e. with \Sigma' or \Xi' set to zero for
      that image, and one logged warning names it; ``component`` records the covariance actually
      used.
    """

    def __init__(self, diff: DifferenceResult, tol=1e-3, maxiter=1500):
        for name, value in (("tol", tol), ("maxiter", maxiter)):
            if not isinstance(value, numbers.Real):
                raise TypeError(f"{name} must be numeric; attach physical_noise to each exposure")
        self.diff = diff
        self.model = model = diff.model
        self.xp = xp = model.xp
        self.sci = sci = diff.science_operator
        self.tol, self.maxiter = float(tol), _inner_budget(model, maxiter)
        self.requested_maxiter = int(maxiter)
        normal = model._normal
        ref_normal = getattr(normal, "reference", normal)
        ops = getattr(ref_normal, "operators", None)
        if ops is None:
            raise ValueError("the fit's normal operator does not retain "
                             "per-exposure response operators")
        self._ref_normal = ref_normal
        self.ops = list(ops)
        self.weighted_science_exposures = fitted = _weighted_science_exposures(model)
        self.weighted_science_exposure = member = _weighted_science_exposure(diff)
        self.member = member is not None
        w = sci.weights
        self.valid = w > 0
        exposures = _reference_exposures(model)
        if len(exposures) != len(self.ops):
            exposures = [None] * len(self.ops)
        records, fallback = {}, []

        def image_map(exposure, label, n):
            """The image's physical variance map (device, 0 on masked
            pixels) or None (fallback recorded)."""
            pv = None if exposure is None else physical_variance(exposure)
            if pv is None:
                records[label] = "scene-independent"
                fallback.append(label)
                return None
            if pv.size != n:
                raise ValueError(f"{label}: physical_noise has {pv.size} pixels, "
                                 f"the exposure {n}")
            records[label] = "physical"
            return xp.asarray(pv)

        # the diagonal between the two actions of A: w~^2 sigma (= w~ at
        # sigma = 1/w~), zero on masked pixels.  Masked pixels are
        # SELECTED away, not multiplied by a zero weight: a map may carry
        # inf or NaN there (DiagonalNoise.variances, an ERR plane), and
        # 0 * inf = NaN would poison every action
        self._ref_mid = []
        for a, (op, exposure) in enumerate(zip(self.ops, exposures)):
            wa = op.weights
            label = f"reference exposure {a}"
            s = image_map(exposure, label, wa.size)
            if s is None:
                self._ref_mid.append(wa)                      # H[Sigma~] = H
            else:
                s = xp.where(wa > 0, s, 0.0)
                self._ref_mid.append(xp.where(wa > 0, wa * wa * s, 0.0))
        self.science_physical_variances = []
        b_star = None
        for b, exposure in enumerate(fitted):
            wb = exposure.op.weights
            label = f"science exposure {b} (fitted)"
            if exposure is member:
                b_star = b
                label = f"science exposure {b} (fitted, differenced)"
            s = image_map(getattr(exposure, "science", None), label, wb.size)
            if s is None:
                self.science_physical_variances.append(
                    xp.where(wb > 0, 1.0 / xp.where(wb > 0, wb, 1.0), 0.0))
            else:
                self.science_physical_variances.append(xp.where(wb > 0, s, 0.0))
        if self.member:
            # One physical map per member exposure enters both the joint
            # scene covariance and the member's science-noise cross terms.
            xi_dev = self.science_physical_variances[b_star]
        else:
            label = "differenced science exposure"
            s = image_map(diff.science, label, int(w.size))
            if s is None:
                xi_dev = xp.where(w > 0, 1.0 / xp.where(w > 0, w, 1.0), 0.0)
            else:
                xi_dev = xp.where(w > 0, s, 0.0)
        self.xi = xi_dev
        # the inverse of Xi on the valid pixels: the Jacobi preconditioner
        # and warm start of `solve`
        self.xi_inv = xp.where(self.valid & (xi_dev > 0),
                               1.0 / xp.where(self.valid & (xi_dev > 0), xi_dev, 1.0), 0.0)
        self.image_components = records
        self.fallback_images = list(fallback)
        self.component = _summary_component(records.values())
        if fallback:
            logger.warning(_FALLBACK_MESSAGE, "PhysicalDifferenceCovariance", len(fallback),
                           ", ".join(fallback),
                           "photometry.SceneIndependentDifferenceCovariance, or "
                           "measure_flux(covariance='scene-independent')")
        self.inner_iterations = 0





    def solve(self, d, warm_start=None, tol=None, maxiter=None,
              label="physical covariance solve"):
        r"""Delta|_I w = d on the valid pixels by conjugate gradients with
        this action as the operator: the Delta^+ of Eqs. "flux-weight" /
        "joint-flux-weight", preconditioned and warm-started with Xi^{-1}
        (the physical science diagonal).  The
        conjugate gradients rely on two facts only: Delta|_I is positive
        semidefinite (a covariance), and a template column lies in its
        range -- the range condition App. B assumes (Eq.
        "om-range-condition"), which Eq. "om-branch-range-condition"
        establishes for both constructions -- so that the system is
        consistent.  Delta|_I need not be positive definite on the valid
        pixels.  ``tol`` defaults to
        this object's ``tol``, ``maxiter`` to the ``maxiter`` it was built
        with.  Checked: an unconverged solve raises
        `solve.ConvergenceError` unless ``SceneFitConfig.allow_unconverged``.
        Returns (w device complex, zero on masked pixels, CGInfo). Masked
        entries of ``d`` and ``warm_start`` are ignored, including NaN and
        infinity; non-finite entries on valid pixels raise ValueError.

        Paper
        -----
        Sec. 3.4 (sec:flux-statistics) and Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux
          Statistics.
          d        a science-pixel vector, e.g. a template column T_{\ell c} (a consistent system)
                     Eq. 17 (eq:joint-tangent-columns), Eq. B29 (eq:om-branch-range-condition)
          returns  w = (\Delta_\oslash|_I)^+d: with d = T_{\ell c}, the column Z^p{}_c of the weight
                     at V=I  Eq. 49 (eq:flux-weight), Eq. 98 (eq:joint-flux-weight)
        """
        xp = self.xp
        _warn_large_tile_solve(self.diff)
        d = _masked_covariance_vector(
            xp, self.valid, d, name="covariance right-hand side", check_finite=True)
        if warm_start is not None:
            warm_start = _masked_covariance_vector(
                xp, self.valid, warm_start, name="covariance warm start", check_finite=True)
        if warm_start is None:
            warm_start = self.xi_inv * d                      # Xi^{-1} d
        tol = self.tol if tol is None else float(tol)
        maxiter = self.requested_maxiter if maxiter is None else int(maxiter)
        n0 = self.inner_iterations
        w, info = pcg(self.apply, d, precond=lambda r: r * self.xi_inv,
                      warm_start=warm_start, tol=tol, maxiter=maxiter, xp=xp,
                      label=label)
        info.inner_iterations = self.inner_iterations - n0
        check_converged(info, allow_unconverged=_allow_unconverged(self.model))
        return xp.where(self.valid, w, 0.0), info

    def _q(self, a):
        y, it = self.model.q_apply(a, tol=self.tol, maxiter=self.maxiter)
        self.inner_iterations += int(it)
        return y

    def normal_apply(self, q):
        r"""H[Sigma] q (reference-only) or H_J[Sigma, Xi] q (joint model)
        on a coefficient vector: R1, R2 for every reference exposure,
        then R3, R4 for every fitted science exposure (actions P1 / P2 of
        Table 1; P1 = H[Sigma] is S1 with the physical reference
        covariance between the two weightings).

        Paper
        -----
        Sec. 5.4 (sec:computable-statistics), Native Difference and Its Covariances.
          q        a coefficient vector h^\gamma (in the action, \mathfrak q_\oslash)
                     Eq. 124 (eq:covariance-first-pass)
          returns  H_{\beta\gamma}[\Sigma]h^\gamma (joint model:
                     (H_{\rm J})_{\beta\gamma}[\Sigma,\Xi]h^\gamma), actions P1 / P2
                     Eq. 127 (eq:normal-matrix-of-covariance),
                     Eq. 128 (eq:joint-normal-matrix-of-covariance), Table 1 (tab:actions)
        Formula, Eq. 127 (eq:normal-matrix-of-covariance): H_{\beta\gamma}[\Sigma^\circ]h^\gamma :=
          A_{i\beta}^*(\widetilde\Sigma^{-1})^{ij} \Sigma^\circ_{jj'}(\widetilde\Sigma^{-1})^{j'i'}
          \bigl(A_{i'\gamma}h^\gamma\bigr)
        Formula, Eq. 128 (eq:joint-normal-matrix-of-covariance):
          (H_{\rm J})_{\beta\gamma}[\Sigma^\circ,\Xi^\circ]h^\gamma :=
          H_{\beta\gamma}[\Sigma^\circ]h^\gamma + \sum_{\mathscr b\in\mathcal B}
          B_{\ell\beta}^*(\mathscr b) \mathcal M^{\ell\ell'}(\mathscr b)
          \Xi^\circ_{\ell'm'}(\mathscr b) \mathcal M^{m'm}(\mathscr b)
          \bigl[B_{m\gamma}(\mathscr b)h^\gamma\bigr]
        """
        # every term is enqueued on its operator's private stream before
        # any join (`ResponseOperator._run_async` is synchronous without
        # one), then the caller stream joins all events and the terms
        # are summed in the serial order: references first, sciences next.
        pairs = [op._run_async(
            lambda op=op, mid=mid: op.adjoint(mid * op.apply(q)))
            for op, mid in zip(self.ops, self._ref_mid)]
        pairs += [member.op._run_async(
            lambda member=member, xi_b=xi_b: member.op.adjoint(
                _apply_weighting(
                    member, xi_b * _apply_weighting(member, member.op.apply(q)))))
            for member, xi_b in zip(self.weighted_science_exposures,
                                    self.science_physical_variances)]
        self._ref_normal._join(pairs)
        out = pairs[0][0]
        for part, _ in pairs[1:]:
            out = out + part
        return out

    def apply(self, v):
        r"""Delta|_I v on the valid science pixels (device complex vector
        of full pixel length in, the same out; masked entries are
        ignored and zeroed): the second line of Eq.
        "matrix-free-background-action" (joint member: of Eq.
        "joint-matrix-free-covariance-action"), in the order of actions
        P3 / P4 of Table 1.

        Paper
        -----
        Sec. 5.4 (sec:computable-statistics), Native Difference and Its Covariances.
          v        a trial science-pixel vector v^m          Eq. 124 (eq:covariance-first-pass)
          returns  (\Delta_\oslash|_I)_{\ell m}v^m, actions P3 / P4
                     Eq. 129 (eq:matrix-free-background-action),
                     Eq. 130 (eq:joint-matrix-free-covariance-action), Table 1 (tab:actions)
        Formula, Eq. 129 (eq:matrix-free-background-action), second line: (\Delta|_I)_{\ell m}v^m =
          B_{\ell\alpha}Q_{\lambda,k}^{\alpha\beta}H_{\beta\gamma}[\Sigma]\mathfrak q^\gamma +
          \Xi_{\ell m}v^m
        Formula, Eq. 130 (eq:joint-matrix-free-covariance-action), second line:
          (\Delta_{\rm J}|_I)_{\ell m}v^m = B_{\ell\alpha}Q_{{\rm J},\lambda,k}^{\alpha\beta}
          \bigl((H_{\rm J})_{\beta\gamma}[\Sigma,\Xi]\mathfrak q_{\rm J}^\gamma -
          B_{m\beta}^*\mathfrak c^m[\Xi]\bigr) - (\mathfrak b_{\rm J})_\ell[\Xi] + \Xi_{\ell m}v^m
        """
        xp, sci = self.xp, self.sci
        v = _masked_covariance_vector(xp, self.valid, v, name="covariance input")
        xv = self.xi * v                                     # Xi v
        # fraktur q = Q B^H v (Eq. "covariance-first-pass")
        q = self._q(sci.adjoint(v))
        if self.member:
            # the cross vectors of Eqs. "joint-cross-vector-c" / "joint-cross-vector-b"
            member = self.weighted_science_exposure
            c_adj = sci.adjoint(_apply_weighting(member, xv))         # B^H c[Xi], c[Xi] = M Xi v
            b_vec = self.xi * _apply_weighting(member, sci.apply(q))  # b_J[Xi] = Xi M B q
        z = self.normal_apply(q)                             # H[Sigma] q (joint: H_J[Sigma, Xi] q)
        out = xv
        if self.member:
            z, out = z - c_adj, out - b_vec
        return (out + sci.apply(self._q(z))) * self.valid    # + B Q z

    def _q_many(self, a):
        """`_q` over the leading axis of ``a`` (`q_apply_many`) with the
        same inner-iteration bookkeeping."""
        y, it = self.model.q_apply_many(a, tol=self.tol, maxiter=self.maxiter)
        self.inner_iterations += int(it)
        return y

    def normal_apply_many(self, q):
        r"""`normal_apply` on every row of q (M, ...): the same H[Sigma] q
        (joint: H_J[Sigma, Xi] q) per row through the batched response
        actions (`apply_many` / `adjoint_many`, the mid weights broadcast
        over the batch axis)."""
        pairs = [op._run_async(
            lambda op=op, mid=mid: op.adjoint_many(mid[None, :] * op.apply_many(q)))
            for op, mid in zip(self.ops, self._ref_mid)]
        pairs += [member.op._run_async(
            lambda member=member, xi_b=xi_b: member.op.adjoint_many(
                _apply_weighting_many(
                    member, xi_b[None, :] * _apply_weighting_many(
                        member, member.op.apply_many(q)))))
            for member, xi_b in zip(self.weighted_science_exposures,
                                    self.science_physical_variances)]
        self._ref_normal._join(pairs)
        out = pairs[0][0]
        for part, _ in pairs[1:]:
            out = out + part
        return out

    def apply_many(self, V):
        r"""`apply` on every row of V (M, nsamp) -> (M, nsamp): the second
        line of Eq. "matrix-free-background-action" per row through the
        batched primitives, equal to a loop of `apply` up to the
        summation order of the batched evaluations.  A joint member's
        cross terms are not batched: for a member each row goes through
        `apply`."""
        xp, sci = self.xp, self.sci
        V = xp.stack([_masked_covariance_vector(
            xp, self.valid, row, name="covariance input")
            for row in xp.asarray(V, complex)])
        if self.member:
            return xp.stack([self.apply(row) for row in V])
        xv = self.xi[None, :] * V                            # Xi v
        q = self._q_many(sci.adjoint_many(V))                # q = Q B^H v
        z = self.normal_apply_many(q)                        # H[Sigma] q
        return (xv + sci.apply_many(self._q_many(z))
                ) * self.valid[None, :]                      # + B Q z

    def quadratic_form(self, v):
        r"""Re(v^H Delta|_I v): the physical variance of the linear
        statistic v^H D (a native weight).

        Paper
        -----
        App. B (app:optimal-photometry), Covariance-Aware Linear Photometry.
          v        a fixed native weight \mathfrak u^p       Eq. B7 (eq:om-moments)
          returns  (\mathfrak u^p)^*(\Delta_\oslash|_I)_{pq}\mathfrak u^q
                     Eq. B7 (eq:om-moments), Eq. 52 (eq:flux-variance),
                     Eq. 100 (eq:joint-flux-variance)
        """
        # Both factors of the contraction must exclude masked NaNs, even
        # when apply() already returns zeros at those pixels.
        v = _masked_covariance_vector(
            self.xp, self.valid, v, name="covariance weight", check_finite=True)
        return float(self.xp.vdot(v, self.apply(v)).real)


def support_weight(diff: DifferenceResult, x_adopted, covariance, transform=None,
                   radius=None, iterations=3, details=None):
    r"""The photometric weight omega-bullet_oslash of paper Sec. 5.6, for
    either construction (Eqs. "transformed-triplet",
    "photometric-columns", "local-weight", "adopted-weight-calibration";
    the steps 'Transformed adopted template triplet', 'Linear solves',
    'Template calibration matrix' and 'Photometric weight' of the
    companion note action_flow, Parts II / III): full frame,
    support-confined, conjugate gradients.

    The weight lives on the support S_b of Eq. "photometric-columns" --
    the valid pixels within ``radius`` (shared-plane science-pixel
    units) of the adopted position ``x_adopted`` (the paper's
    x-check_{*,b}) -- and is zero elsewhere; no cutout is taken
    anywhere.  Its three columns Z-bullet, one per column of the adopted
    template triplet, are independent conjugate-gradient iterates, started
    from zero and stopped after at most ``iterations`` steps, for the
    support-restricted systems of Eq. "photometric-columns",

        [Delta-bullet Z-bullet_c - script-T-bullet_c] ~ 0 on S_b,
        Z-bullet_c = 0 off S_b,
        script-T-bullet = V T  (Eq. "transformed-triplet"),

    as Sec. 5.6 prints them: every CG vector keeps the full frame size,
    the trial vector is zeroed outside S_b before AND after each
    Delta-bullet action, and the right-hand side is the c-th column of
    script-T-bullet zeroed outside S_b.  Delta|_I is the covariance
    object's action (`PhysicalDifferenceCovariance`: the full physical
    covariance of the native difference, Sec. 5.4) and V the optional
    ``transform`` (`whitening.WhiteningTransform`, the adopted whitening
    V-bullet); each product Delta-bullet x = V Delta|_I V^H x is one
    covariance action (Eq. "delivered-physical-covariance"; action P5 /
    P6 of Table 1).
    The weight is the calibrated combination of Eq. "local-weight",
    omega-bullet = Z-bullet (script-G-bullet^{-1})^{c1} with the 3 x 3
    TEMPLATE CALIBRATION MATRIX script-G-bullet_{cc'} =
    script-T-bullet_c^H Z-bullet_{c'}, so the weight calibration
    condition omega^H script-T-bullet_c = delta_{1c} of Eq.
    "adopted-weight-calibration" holds for any columns with
    nonsingular script-G-bullet, up to numerical precision.  The
    nonsingularity check that Sec. 5.6 prescribes is: an exactly
    singular script-G-bullet, a non-finite weight, or a calibration
    response off e_1 by more than 1e-6 raises ValueError.  A condition
    number of script-G-bullet above 1e12 is logged as a warning and
    returned as ``details['calibration_cond']``, not refused: a
    near-degeneracy that leaves the calibration attainable, e.g. two
    almost equal dipole columns, is accepted.  Calibration preserves the
    template response; a residual mean in the difference still enters
    the flux as the bias of Eq. "computable-flux-bias".  The support
    and iteration count control the approximation to the
    minimum-variance weight of Eq. "flux-weight" and should be
    checked for the use case (a few iterations typically retain nearly
    all attainable information even under a bright host).  The
    first calibrated iterate is the white-noise template weight; further
    iterates account for the supplied full covariance, including source
    noise and residual whitening error.  No random draws enter the
    weight; fixed-weight moment statements assume the supplied
    ingredients are independent of the noise realization.

    radius : support radius in shared-plane science-pixel units,
        using the science geometry including its WCS distortion; None =
        1.5 times the radius within which the transformed template
        exceeds 1e-3 of its peak, at least 4 px.  This is an adopted
        footprint rule (the paper prescribes "a prescribed radius"), not
        a guarantee that a larger support retains no additional
        information.
    iterations : conjugate-gradient steps per column (3 by default,
        the paper's "a few iterations"; 1 reproduces the matched filter
        of the transformed difference).
    Calibration always uses the adopted triplet of eq:joint-tangent-columns:
    the flux response and both positional derivatives. The same triplet is
    transformed by V and used by the weight and the science-only baseline.
    The difference of a scene-only member of a joint fit (its adopted
    template has no valid pixel) has no photometric weight:
    ValueError naming the reason.

    Returns (omega, info): the flat weight in the coordinates of
    ``transform`` (native when None), zero off the support, and the
    inverse-diagonal diagnostic 1/(script-G-bullet^{-1})^{11}, or None
    when that diagonal is not positive and finite.  Independently stopped
    CG columns generally give a nonsymmetric script-G-bullet, which the
    paper calls the template calibration matrix: this diagnostic
    is not required for calibration and does not generally equal the
    inverse variance before convergence.  Publish the variance from
    `delivered_variance` (one exact covariance action, Eq.
    "computable-flux-variance") instead.  ``details`` (a dict) receives
    the column names and columns ``Z``, the support mask, radius,
    footprint radius and pixel count, the calibration response, the
    3 x 3 calibration matrix (calibration) and its condition number
    (calibration_cond),
    the per-column relative residuals, the iteration count, the
    number of covariance actions spent and the ``component`` the
    covariance action reports.

    Paper
    -----
    Sec. 5.6 (sec:computable-photometry), Photometry.
      diff        science exposure b: its triplet T_{\ell c} and valid pixels
                    Eq. 17 (eq:joint-tangent-columns)
      x_adopted   \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
      covariance  the action of \Delta_\oslash|_I (P3 / P4); through ``transform`` the action of
                    \Delta^\bullet_\oslash (P5 / P6)
                    Eq. 129 (eq:matrix-free-background-action),
                    Eq. 130 (eq:joint-matrix-free-covariance-action),
                    Eq. 147 (eq:delivered-physical-covariance)
      transform   \mathcal V^\bullet_\oslash and its adjoint (W3 / W4, W5 / W6);
                    \mathscr T^\bullet_\oslash = \mathcal V^\bullet_\oslash T
                    Eq. 142 (eq:adopted-whitening-action), Eq. 145 (eq:adopted-whitening-adjoint),
                    Eq. 148 (eq:transformed-triplet)
      radius      the prescribed radius of \mathsf S_b (default: the package's footprint rule)
                    Eq. 149 (eq:photometric-columns)
      iterations  the few CG iterations per column, from zero  Eq. 149 (eq:photometric-columns)
      returns     (omega, info):
        omega     (\omega^\bullet_\oslash)^p                Eq. 150 (eq:local-weight)
        info      1/[((\mathscr G^\bullet_{\oslash,b})^{-1})^{11}], a diagnostic, not the variance
                    Eq. 150 (eq:local-weight)
      details     ``Z``: (Z^\bullet_\oslash)^p{}_c; ``support``: \mathsf S_b
                    Eq. 149 (eq:photometric-columns)
                  ``calibration``: \mathscr G^\bullet_{\oslash,b}  Eq. 150 (eq:local-weight)
                  ``response``: ((\omega^\bullet_\oslash)^p)^*(\mathscr T^\bullet_\oslash)_{pc} =
                    \delta_{1c}  Eq. 151 (eq:adopted-weight-calibration)
    Formula, Eq. 150 (eq:local-weight): (\omega^\bullet_\oslash)^p :=
      (Z^\bullet_\oslash)^p{}_c\,\bigl((\mathscr G^\bullet_{\oslash,b})^{-1}\bigr)^{c1},
      (\mathscr G^\bullet_{\oslash,b})_{cc'} :=
      \bigl[(\mathscr T^\bullet_\oslash)_{pc}\bigr]^*(Z^\bullet_\oslash)^p{}_{c'}
    """
    _refuse_scene_only(diff, "support_weight")
    _require_protected_joint_position(diff, x_adopted, "support_weight", single=True)
    xp = diff.model.xp
    ny, nx = diff.shape
    n = ny * nx
    valid = np.asarray(_to_host(diff.science_operator.weights), float).ravel() > 0
    iterations = int(iterations)
    if iterations < 1:
        raise ValueError(f"iterations={iterations}: at least one conjugate-gradient step")
    T, names = diff.template_columns(x_adopted)
    T_trans = np.asarray(T, float) * valid[:, None]
    if transform is not None:
        T_trans = np.stack([np.asarray(transform.apply(T_trans[:, j]), float).ravel()
                            for j in range(T_trans.shape[1])], axis=1)  # script-T-bullet = V T
    x_adopted = np.asarray(x_adopted, float)
    positions = np.asarray(diff.science_operator.geometry.positions, float)
    dist = np.linalg.norm(positions - x_adopted, axis=1)
    amplitude = np.where(valid, np.abs(T_trans[:, 0]), 0.0)
    peak = float(amplitude.max())
    if peak <= 0:
        raise ValueError(f"the transformed template vanishes at {tuple(x_adopted)}")
    foot = float(dist[amplitude > 1e-3 * peak].max())
    if radius is None:
        radius = max(4.0, 1.5 * foot)
    radius = float(radius)
    support = (dist <= radius) & valid
    if not support.any():
        raise ValueError(f"empty support at {tuple(x_adopted)} with radius {radius}")
    sup_mask = support.astype(float)
    actions = [0]
    batches = [0]
    apply_many = (getattr(covariance, "apply_many", None)
                  if COVARIANCE_BATCH else None)

    def action_many(P):
        """1_S Delta-bullet 1_S on every row of P (M, n): one batched
        covariance call when `COVARIANCE_BATCH` and the object provides
        `apply_many`, else one `apply` per row (the default: lockstep
        inner solves can negate batching gains), through V when given
        (Eq. "delivered-physical-covariance": V^H, Delta|_I, V)."""
        U = sup_mask[None, :] * P
        if transform is not None:
            U = np.stack([np.asarray(transform.adjoint(u), float).ravel()
                          for u in U])
        if apply_many is not None:
            W = np.asarray(_to_host(
                apply_many(xp.asarray(U.astype(complex))))
                ).real.astype(float)
            batches[0] += 1
        else:
            W = np.stack([np.asarray(_to_host(
                covariance.apply(xp.asarray(u.astype(complex))))
                ).real.astype(float).ravel() for u in U])
            batches[0] += P.shape[0]
        if transform is not None:
            W = np.stack([np.asarray(transform.apply(w), float).ravel()
                          for w in W])
        actions[0] += P.shape[0]
        return sup_mask[None, :] * W

    K = T_trans.shape[1]
    X = np.zeros((K, n))                              # Z-bullet columns (rows)
    R = np.stack([sup_mask * T_trans[:, j] for j in range(K)])   # residuals, b on entry
    nb = np.linalg.norm(R, axis=1)
    for j in range(K):
        if nb[j] == 0.0:
            raise ValueError(f"template column {names[j]!r} vanishes on the support")
    P = R.copy()
    rr = np.sum(R * R, axis=1)
    live = np.ones(K, bool)                           # unconverged columns
    failed = []                                       # dead-curvature columns
    for _ in range(iterations):                       # the columns' CG in lockstep
        idx = np.flatnonzero(live)
        if idx.size == 0:
            break
        Ap = action_many(P[idx])
        for g, j in enumerate(idx):
            p, ap = P[j], Ap[g]
            pAp = float(p @ ap)
            if not np.isfinite(pAp) or pAp <= 0:
                live[j] = False
                failed.append(j)                      # the sequential run
                continue                              # raises the FIRST column's
            alpha = rr[j] / pAp                       # failure, not the earliest
            X[j] += alpha * p                         # step's
            R[j] -= alpha * ap
            rr_new = float(R[j] @ R[j])
            if np.sqrt(rr_new) <= np.finfo(float).eps * nb[j]:
                rr[j] = rr_new
                live[j] = False                       # frozen: never evaluated again
                continue
            P[j] = R[j] + (rr_new / rr[j]) * p
            rr[j] = rr_new
    if failed:
        raise ValueError("support covariance has non-positive or non-finite "
                         f"CG curvature for column {names[min(failed)]!r}")
    Z = X.T                                           # Z-bullet of Eq. "photometric-columns"
    residuals = [float(np.sqrt(rr[j])) / nb[j] for j in range(K)]

    # script-G-bullet_{cc'} = script-T-bullet_c^H Z_{c'} (Eq. "local-weight"), not symmetrized
    G_cal = T_trans.T @ Z
    cond = float(np.linalg.cond(G_cal)) if np.all(np.isfinite(G_cal)) else np.inf
    if not cond <= 1e12:
        logger.warning("support weight at %s: the template calibration matrix is "
                       "nearly singular (cond %.3g); the calibration is checked below",
                       tuple(np.asarray(x_adopted, float)), cond)
    e1 = np.zeros(K)
    e1[0] = 1.0
    try:
        c = np.linalg.solve(G_cal, e1)                # (script-G-bullet^{-1})^{c1}
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular calibration matrix for the support weight at "
                         f"{tuple(x_adopted)}") from exc
    omega = Z @ c                                     # omega-bullet
    info = 1.0 / float(c[0]) if np.isfinite(c[0]) and c[0] > 0 else None
    response = T_trans.T @ omega                      # Eq. "adopted-weight-calibration"
    if (not np.all(np.isfinite(omega)) or not np.all(np.isfinite(response))
            or np.abs(response - e1).max() > 1e-6):
        raise ValueError(f"calibration failed at {tuple(x_adopted)}: response {response}")
    if details is not None:
        details.update(columns=list(names), Z=Z, support=support,
                       radius=radius, footprint_radius=foot, npix=int(support.sum()),
                       response=response.tolist(), calibration=G_cal,
                       calibration_cond=cond,
                       residual_relative=residuals, iterations=iterations,
                       covariance_actions=int(actions[0]),
                       covariance_batches=int(batches[0]),
                       component=getattr(covariance, "component", None))
    return omega, info


def delivered_variance(covariance, omega, transform=None):
    r"""The exact variance omega^H Delta-bullet omega of a weight in the
    coordinates of ``transform`` (paper Eq. "computable-flux-variance",
    either construction; the 'Flux variance' step of the companion note
    action_flow, Parts II / III), by the delivered covariance action of
    Eq. "delivered-physical-covariance" on omega, the chain Table 1
    prints: action P5 = W5, P3, W3 (reference-only) or P6 = W6, P4, W4
    (joint member) -- the adjoint whitening V^H omega (W5 / W6), the
    native covariance action (P3 / P4, ``covariance.apply``), and the
    whitening applied literally (W3 / W4), whose output, the delivered
    covariance column Delta-bullet omega, is contracted with omega on the
    delivered frame.  The last whitening is applied explicitly, not
    folded into the contraction through omega^H (V y) = (V^H omega)^H y
    (the number agrees to rounding; one more cheap whitening).  Without
    ``transform`` (V = I)
    it is omega^H Delta|_I omega, one native action.  One covariance
    action; exact for the frozen weight whatever built it.

    covariance : the native covariance action (an object with ``apply``,
        and ``quadratic_form`` for V = I; both covariance classes of this
        module qualify).
    omega      : the flat weight in the coordinates of ``transform``.
    transform  : the prescribed V (an object with ``apply`` / ``adjoint``;
        the adopted whitening V-bullet), or None. Its optional
        ``output_valid`` mask declares excluded delivered coordinates;
        weights there are selected away before either contraction factor
        is used. IdentityTransform and WhiteningTransform expose their
        masks this way. Without an output mask, every weight must be finite.
        The native covariance mask is not an output mask for a general V.

    Paper
    -----
    Sec. 5.6 (sec:computable-photometry), Photometry.
      covariance  the action of \Delta_\oslash|_I (P3 / P4)
                    Eq. 129 (eq:matrix-free-background-action),
                    Eq. 130 (eq:joint-matrix-free-covariance-action)
      omega       (\omega^\bullet_\oslash)^p, any frozen weight on the delivered frame
                    Eq. 150 (eq:local-weight)
      transform   \mathcal V^\bullet_\oslash: W5 / W6, then W3 / W4
                    Eq. 145 (eq:adopted-whitening-adjoint), Eq. 142 (eq:adopted-whitening-action)
      returns     \operatorname{Var}(\widehat F_{\oslash,b}), by the action P5 / P6 (exact for any
                    frozen weight)
                    Eq. 154 (eq:computable-flux-variance),
                    Eq. 147 (eq:delivered-physical-covariance), Eq. B7 (eq:om-moments),
                    Table 1 (tab:actions)
    Formula, Eq. 154 (eq:computable-flux-variance):
      \operatorname{Var}(\widehat F_{\oslash,b}\mid f,\{F_{\mathscr b}\}) =
      ((\omega^\bullet_\oslash)^p)^*(\Delta^\bullet_\oslash)_{pq}(\omega^\bullet_\oslash)^q
    """
    om = np.asarray(omega, float).ravel()
    if transform is None:
        return float(covariance.quadratic_form(om))
    output_valid = getattr(transform, "output_valid", None)
    if output_valid is not None:
        output_valid = np.asarray(_to_host(output_valid), bool).ravel()
        if output_valid.size != om.size:
            raise ValueError("transform output_valid must match the delivered weight size")
        om = np.where(output_valid, om, 0.0)
    if not np.all(np.isfinite(om)):
        raise ValueError("photometric weight must be finite on valid delivered pixels")
    xp = getattr(covariance, "xp", np)
    u_nat = np.asarray(transform.adjoint(om), float).ravel()        # W5 / W6: V^H omega
    delta_u = covariance.apply(xp.asarray(u_nat.astype(complex)))   # P3 / P4: Delta|_I (V^H omega)
    delta_u = np.asarray(_to_host(delta_u)).real.astype(float).ravel()
    delta_u = np.asarray(transform.apply(delta_u), float).ravel()   # W3 / W4: V (...)
    if output_valid is not None:
        delta_u = np.where(output_valid, delta_u, 0.0)
    return float(om @ delta_u)                                       # omega^H Delta-bullet omega


def _physical_covariance(diff: DifferenceResult, tol, maxiter) -> PhysicalDifferenceCovariance:
    """The `PhysicalDifferenceCovariance` of a product with the maps read
    from its images, cached on the product (the images are immutable, so
    one object serves every call; its fallback warning is logged once)."""
    key = ("phys", float(tol), int(maxiter))
    cache = getattr(diff, "_cache", None)
    cov = None if cache is None else cache.get(key)
    if cov is None:
        cov = PhysicalDifferenceCovariance(diff, tol=tol, maxiter=maxiter)
        if cache is not None:
            cache[key] = cov
    return cov


def physical_flux_variance(diff: DifferenceResult, omega, transform=None, *,
                           tol=1e-3, maxiter=1500):
    r"""The physical variance of a frozen weight: omega^H Delta|_I omega
    for a native weight (first equality of Eqs. "flux-variance" /
    "joint-flux-variance"), or omega^H Delta-bullet omega for a weight in
    the coordinates of ``transform`` (Eq. "computable-flux-variance",
    through `delivered_variance`), from ONE action of the
    `PhysicalDifferenceCovariance` of the product, whose maps are read
    from the images (falling back to scene-independent noise with a
    recorded warning if any map is missing).  ``tol`` / ``maxiter``
    control the nested solves of the action, which follow the fit's
    convergence policy.

    Returns (variance, info): info holds ``component`` and
    ``image_components`` (which variances entered), ``frame`` ('native'
    or 'transformed'), ``covariance_actions`` (1), ``inner_iterations``,
    ``solves`` and ``true_residual_max`` (the nested solves), ``converged``
    (every nested solve reached its tolerance; False is possible only
    under ``SceneFitConfig.allow_unconverged``), ``tol`` and
    ``maxiter``.  The difference of a scene-only member of a joint fit
    has no transient flux: ValueError naming the reason
    (`delivered_variance` on its covariance object stays available).

    Paper
    -----
    Sec. 5.6 (sec:computable-photometry), Photometry.
      diff          D_\oslash|_I of exposure b; \Sigma, \Xi read from the images
                      Eq. 123 (eq:native-difference), Eq. 43 (eq:physical-noise-covariances)
      omega         a frozen weight: native \omega^p, or (\omega^\bullet_\oslash)^p with
                      ``transform``
                      Eq. 49 (eq:flux-weight), Eq. 98 (eq:joint-flux-weight),
                      Eq. 150 (eq:local-weight)
      transform     \mathcal V^\bullet_\oslash                Eq. 142 (eq:adopted-whitening-action)
      tol, maxiter  the nested solves Q_{\oslash,\lambda,k}g  Eq. 122 (eq:solution-map-action)
      returns       (variance, info): (\omega^p)^*\Delta_{pq}\omega^q at V=I (the first equality),
                      or \operatorname{Var}(\widehat F_{\oslash,b}) with ``transform``
                      Eq. 52 (eq:flux-variance), Eq. 100 (eq:joint-flux-variance),
                      Eq. 154 (eq:computable-flux-variance)
    Differs from the paper: an image without a physical map (``physical_noise``) enters with its
      scene-independent variance (\widetilde\Sigma or \widetilde\Xi of
      Eq. 60 (eq:practical-input-covariance-components)), i.e. with \Sigma' or \Xi' set to zero for
      that image, and one logged warning names it; ``component`` records the covariance actually
      used.
    """
    _refuse_scene_only(diff, "physical_flux_variance")
    phys = _physical_covariance(diff, tol, maxiter)
    records = getattr(diff.model, "solve_records", None)
    n0 = len(records) if records is not None else 0
    it0 = phys.inner_iterations
    variance = delivered_variance(phys, omega, transform)
    nested = _nested_summary(diff.model, n0)
    info = dict(component=phys.component, image_components=dict(phys.image_components),
                frame="native" if transform is None else "transformed",
                covariance_actions=1, inner_iterations=phys.inner_iterations - it0,
                solves=int(nested["solves"]),
                true_residual_max=nested["true_residual_max"],
                converged=bool(nested["converged"]), tol=phys.tol,
                maxiter=phys.maxiter)
    return variance, info



def physical_retention(diff: DifferenceResult, x_adopted, omega, transform=None, *,
                       variance=None, variance_info=None, tol=None, maxiter=1500):
    """Physical S/N retention of this actual calibrated photometric weight.

    Return (zeta, info). The denominator variance belongs to omega itself,
    including its finite production support and prescribed finite CG
    iterations. The science-only baseline solves on the FULL valid domain
    with the same transformed flux/dipole triplet and physical science noise.
    It removes reference-estimation uncertainty, not science host/source
    noise. It does not compare observed fluxes.

    Pass the pair returned by physical_flux_variance as variance and
    variance_info to reuse a checked covariance action. A variance without
    covariance/convergence provenance is refused. Statistical variance
    propagation never rescales a PSF stamp.

    Missing physical maps, an explicitly allowed unconverged solve, failed
    calibration, or a singular baseline give NaN and a machine-readable
    reason. A strict convergence failure raises ConvergenceError. A
    baseline-only failure preserves an independently checked variance.
    No retention value is clipped: the reference-only ordering argument
    does not establish a general joint bound.  The difference of a
    scene-only member of a joint fit has no transient flux to retain:
    ValueError naming the reason.

    Paper
    -----
    Sec. 3.4 (sec:flux-statistics) and Sec. 4.3 (sec:joint-flux-statistics),
    Transient-Flux Statistics:
    eq:ideal-reference-snr, eq:snr-retention, eq:joint-snr-retention.
    Sec. 5.6 (sec:computable-photometry), Photometry: with the weight of Eq. 150
    (eq:local-weight) and V = V-bullet_oslash, the S/N retention factor stated after
    Eq. 155 (eq:computable-snr): script-N-bullet_{oslash,b} / script-N_b^inf =
    [I_b^inf Var(F-hat_{oslash,b})]^{-1/2}, with the variance of Eq. 154
    (eq:computable-flux-variance); the true flux F_b cancels. For the converged weight
    of Eq. 49 (eq:flux-weight) / Eq. 98 (eq:joint-flux-weight) the same ratio is
    Eq. 57 / Eq. 102.  The numerator's variance is the given weight's own.
    """
    if (variance is None) != (variance_info is None):
        raise ValueError("variance and variance_info must be supplied together")
    _refuse_scene_only(diff, "physical_retention")
    _require_protected_joint_position(diff, x_adopted, "physical_retention", single=True)
    transform = _resolve_transform(transform, "physical_retention", _science_valid(diff))
    tol = _default_tol(diff.model, tol)
    # invalid solver controls are the caller's error: raised here, so that the
    # baseline's handler below reports only a genuinely non-estimable triplet
    _validate_cg_controls(tol, maxiter)
    info = dict(
        reason=None, component="physical", baseline_domain="full-valid-transformed-science",
        interpretation="actual-calibrated-weight", baseline_variance=None,
        variance=None if variance is None else float(variance),
        variance_info=None if variance_info is None else dict(variance_info),
        baseline_solve_summary=None,
        frame="native" if transform is None else "transformed",
    )
    missing = _missing_physical_maps(diff)
    if missing:
        info.update(reason="missing-physical-noise-maps", missing_images=list(missing))
        return float("nan"), info
    if not diff.converged:
        info["reason"] = "unconverged-scene-fit"
        return float("nan"), info
    valid = _science_valid(diff)
    T = _templates(diff, x_adopted, valid)
    T_trans = T if transform is None else np.stack(
        [np.asarray(transform.apply(T[:, c]), float).ravel() for c in range(T.shape[1])],
        axis=1)
    om = np.asarray(omega, float).ravel()
    if om.size != T_trans.shape[0] or not np.all(np.isfinite(om)):
        raise ValueError("omega must be a finite weight in the delivered template domain")
    response = T_trans.T @ om
    expected = np.zeros(T.shape[1])
    expected[0] = 1.0
    info["calibration_response"] = response.tolist()
    if not np.all(np.isfinite(response)) or np.max(np.abs(response-expected)) > 1e-6:
        info["reason"] = "weight-not-calibrated-to-triplet"
        return float("nan"), info
    if variance is None:
        variance, variance_info = physical_flux_variance(
            diff, om, transform, tol=_nested_tol(diff.model, tol), maxiter=maxiter)
        info.update(variance=float(variance), variance_info=dict(variance_info))
    if variance_info.get("component") != "physical":
        info["reason"] = "variance-not-fully-physical"
        return float("nan"), info
    if not variance_info.get("converged", False):
        info["reason"] = "unconverged-variance-action"
        return float("nan"), info
    if not np.isfinite(variance) or variance <= 0:
        info["reason"] = "nonpositive-physical-variance"
        return float("nan"), info
    if np.linalg.matrix_rank(T_trans) < T_trans.shape[1]:
        info["reason"] = "nonestimable-science-baseline"
        return float("nan"), info
    covariance = _physical_covariance(diff, _nested_tol(diff.model, tol), maxiter)
    xi = np.asarray(_to_host(covariance.xi), float).ravel()
    outer = []
    try:
        if transform is None:
            inv_xi = np.asarray(_to_host(covariance.xi_inv), float).ravel()
            baseline_information = _baseline_information(T, inv_xi)
        else:
            baseline_information = _transformed_baseline(
                transform, xi, T_trans, tol, maxiter, _allow_unconverged(diff.model),
                label="physical retention baseline", records=outer)
    except (np.linalg.LinAlgError, ValueError) as exc:
        # Strict solve failures retain solver policy; a non-estimable
        # triplet only withholds zeta and leaves the verified variance usable.
        info.update(reason="nonestimable-science-baseline", baseline_error=str(exc))
        return float("nan"), info
    info["baseline_solve_summary"] = _solve_summary(
        outer, dict(solves=0, iterations=0, true_residual_max=None, converged=True))
    if not info["baseline_solve_summary"]["converged"]:
        info["reason"] = "unconverged-science-baseline"
        return float("nan"), info
    if not np.isfinite(baseline_information) or baseline_information <= 0:
        info["reason"] = "nonpositive-science-baseline-information"
        return float("nan"), info
    baseline_variance = 1.0 / baseline_information
    info["baseline_variance"] = baseline_variance
    return float(np.sqrt(baseline_variance / variance)), info


def _theta_columns(transform, variance, T_trans, tol, maxiter, allow_unconverged,
                   label="baseline solve", records=None):
    """Theta^+ T_trans column by column in the output space of V: Theta =
    V Xi V^H (Eq. "science-side-transformation") for the flat diagonal
    ``variance`` Xi (0 on masked pixels) and the (P, K) transformed
    templates ``T_trans`` (script-T = V T).  Each column is a conjugate-gradient
    solve from zero (consistent, T_trans in Range(Theta); unpreconditioned CG
    reaches the pseudoinverse solution), checked; its CGInfo is
    appended to ``records``.  Returns the (P, K) columns."""
    var = np.asarray(variance, float).ravel()
    T_trans = np.asarray(T_trans, float)
    if T_trans.ndim == 1:
        T_trans = T_trans[:, None]

    def apply_theta(x):
        return np.asarray(transform.apply(
            var * np.asarray(transform.adjoint(np.asarray(x, float)), float)), float)

    cols = []
    for c in range(T_trans.shape[1]):
        w, info = pcg(apply_theta, T_trans[:, c], precond=None, tol=tol,
                      maxiter=maxiter, xp=np, label=f"{label} column {c + 1}")
        check_converged(info, allow_unconverged=allow_unconverged)
        if records is not None:
            records.append(info)
        cols.append(np.asarray(w, float).ravel())
    return np.stack(cols, axis=1)


def _profiled_information(T_trans, Z, what):
    """1 / [(T_trans^H Z)^{-1}]_11 with the K x K calibration matrix T_trans^H Z
    as computed (not symmetrized, as Eq. "ideal-reference-weight" prints
    it): the information of the
    calibrated weight built on the columns Z (Eqs. "flux-variance" /
    "ideal-reference-snr")."""
    G = np.asarray(T_trans, float).T @ np.asarray(Z, float)
    inv11 = float(np.linalg.inv(G)[0, 0])
    if not inv11 > 0:
        raise ValueError(f"{what} is not positive")
    return 1.0 / inv11


def _transformed_baseline(transform, variance, T_trans, tol, maxiter, allow_unconverged,
                          label="baseline solve", records=None):
    """I_inf of Eq. "ideal-reference-snr" in the output space of V:
    1 / [(script-G^inf)^{-1}]_11 with script-G^inf = T_trans^H Theta^+ T_trans
    (Eq. "ideal-reference-weight"), Theta = V Xi V^H (Eq.
    "science-side-transformation") for the flat diagonal ``variance`` Xi
    and the (P, K) transformed templates ``T_trans`` (`_theta_columns`;
    checked, the records appended to ``records``)."""
    T_trans = np.asarray(T_trans, float)
    if T_trans.ndim == 1:
        T_trans = T_trans[:, None]
    Z = _theta_columns(transform, variance, T_trans, tol, maxiter, allow_unconverged,
                       label=label, records=records)
    return _profiled_information(T_trans, Z, "the transformed baseline information")


def _output_space_columns(cov, transform, T_trans, tol, maxiter, allow_unconverged,
                          label, records):
    """(V Delta V^H)^+ T_trans column by column in the output space of V, for
    the native covariance action ``cov`` (Delta = Delta|_I or script-C;
    App. B's Delta' = V Delta V^H of Eq. "om-transformed-product"): each
    column a conjugate-gradient solve from zero with the operator V^H,
    ``cov.apply``, V (T_trans lies in the range of V Delta V^H, Eq.
    "om-range-propagation", so the possibly singular system is consistent
    and CG from zero reaches the pseudoinverse solution), checked;
    the CGInfo records are appended to ``records``.
    Returns the (P, K) columns."""
    xp = getattr(cov, "xp", np)

    def apply_delta(x):
        u_nat = np.asarray(transform.adjoint(np.asarray(x, float)), float).ravel()
        delta_u = cov.apply(xp.asarray(u_nat.astype(complex)))
        delta_u = np.asarray(_to_host(delta_u)).real.astype(float).ravel()
        return np.asarray(transform.apply(delta_u), float).ravel()

    cols = []
    for c in range(T_trans.shape[1]):
        w, info = pcg(apply_delta, T_trans[:, c], precond=None, tol=tol, maxiter=maxiter,
                      xp=np, label=f"{label} column {c + 1}")
        check_converged(info, allow_unconverged=allow_unconverged)
        records.append(info)
        cols.append(np.asarray(w, float).ravel())
    return np.stack(cols, axis=1)


def _scene_independent_solve(diff, values, tol, maxiter):
    """script-C w = values (the scene-independent solve of
    `covariance_solve`); returns (w flat host real, CGInfo)."""
    cov = get_covariance(diff, "scene-independent", tol, maxiter,
                         inner_tol=_nested_tol(diff.model, tol))
    d = np.asarray(values, float).ravel()
    w, info = cov.solve(d)
    return np.asarray(_to_host(w.real)), info


def covariance_solve(diff: DifferenceResult, values, tol=None,
                     maxiter=300, covariance="scene-independent"):
    r"""Inverse-covariance solve: Delta w = values on the science pixels,
    with Delta the covariance of the request (script-C or Delta|_I).

    This is the paper's covariance-aware weighting primitive (the
    Delta^+ of Eq. "flux-weight"): with ``covariance='scene-independent'``
    (the default) at the scene-independent pair, i.e. the script-C of Eq.
    "practical-background-covariance" (used inside covariance-optimal
    photometry); with ``covariance='physical'`` at the physical
    Delta|_I of Eq. "cd" / "joint-cd" (`PhysicalDifferenceCovariance`,
    maps read from the images).  It is NOT the Sec. 3.5
    scene-independent whitening transformation V = C^{-1/2}, which
    lives in ``undula.exact_whitening`` (exact) and ``undula.whitening`` (the
    adopted approximation of Sec. 5.5).

    STATUS: CERTIFICATION BASELINE, deprecated as a production path.
    Production freezes the computable weight of Sec. 5.6 (`support_weight`,
    a few CG steps on a support with the physical covariance action) and
    publishes its
    exact variance (`delivered_variance`); a converged solve here is a
    reference to compare with.

    covariance : 'scene-independent' (default; the scene covariance
                 Q H Q, i.e. the paper's Pi of Eq. "scene-covariance" --
                 written with the physical Sigma -- at the
                 scene-independent Sigma~, and, for a joint-fit member,
                 the cross terms of Eq. "joint-cd" at Xi~) or 'physical'.
    tol        : relative residual of the solve; default the model's
                 ``default_solve_tol``.  The solves nested in the
                 covariance action run at `NESTED_TOL_FACTOR` x ``tol``.

    Returns (w flat host real array, CGInfo).  ``values`` may be image-
    shaped or flat. Masked science pixels are excluded, may contain NaN or
    infinity in ``values``, and return w = 0. Non-finite values on valid
    science pixels raise ValueError before the iterative solve starts.

    Paper
    -----
    Sec. 3.4 (sec:flux-statistics) and Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux
      Statistics.
      values      a science-pixel vector, e.g. a template column T_{\ell c}
                    Eq. 17 (eq:joint-tangent-columns)
      covariance  'scene-independent': \mathcal C_\oslash; 'physical': \Delta_\oslash|_I
                    Eq. 62 (eq:practical-background-covariance),
                    Eq. 104 (eq:joint-background-covariance), Eq. 46 (eq:cd), Eq. 96 (eq:joint-cd)
      returns     (w, info), w = (\mathcal C_\oslash)^+ values or (\Delta_\oslash|_I)^+ values: with
                    a column T_{\ell c}, the column Z^p{}_c at V=I
                    Eq. 49 (eq:flux-weight), Eq. 98 (eq:joint-flux-weight),
                    Eq. B8 (eq:om-optimal-weight)
    Beyond the paper: at the default ``covariance='scene-independent'`` the solve uses
      \mathcal C_\oslash, which the paper uses for the whitening
      (Eq. 63 (eq:practical-background-whitening), Eq. 105 (eq:joint-background-whitening)), not for
      the photometric weight.
    """
    route = _covariance_word(covariance, where="covariance_solve")
    tol = _default_tol(diff.model, tol)
    if route == "scene-independent":
        return _scene_independent_solve(diff, values, tol, maxiter)
    cov = _physical_covariance(diff, _nested_tol(diff.model, tol), maxiter)
    d = np.asarray(values, float).ravel()
    w, info = cov.solve(d, tol=tol, maxiter=maxiter)
    return np.asarray(_to_host(w.real)), info


def transformed_weight(diff: DifferenceResult, x_adopted, transform,
                       covariance="physical", tol=None, maxiter=300):
    r"""The frozen covariance-aware weight in the output space of a
    general prescribed transformation V (paper App. B,
    app:optimal-photometry), as three arrays: App. B's calibrated weight
    of Eq. "om-optimal-weight" on the transformed adopted template triplet
    script-T = V T (Eqs. "joint-tangent-columns",
    "transformed-transient-template"),

        omega = Z (script-G^{-1})^{c1},   Z = (V Delta V^H)^+ script-T,
        script-G_{cc'} = script-T_c^H Z_{c'}   (inverted as computed),

    by default at the physical covariance Delta = Delta|_I (App. B's
    Delta of Eq. "om-model"): the weight
    `measure_flux(..., weight="optimal", transform=V)` returns inside a
    `PhotometryResult`.  The single-template K = 1 form is not supported.

    transform : object with ``apply(x) -> (P,)`` and ``adjoint(y) -> (N,)``
        host-float actions of V and V^H on the flat science-pixel space
        (N = all pixels, row-major; masked pixels carry zeros).  V may
        be rank deficient: script-T = V T lies in Range(V Delta V^H) (Eq.
        "om-range-propagation"), so the singular system is consistent
        and CG initialized at zero converges to the pseudoinverse
        solution.

    Returns (tau, omega, information): tau = V t-check = script-T_{p1} (Eq.
    "transformed-transient-template"), the transformed adopted
    template (the first column of script-T); omega, the calibrated
    output-space weight (omega^H script-T_c = delta_{1c}: unit response to
    V t-check, blind to the transformed dipole images; Eq.
    "om-optimal-calibration"); and the PHYSICAL information of that
    weight, all host float.  The weight lives in the output space of V:
    its flux is omega . (V D), and it is the vector to hand to
    ``undula.mc`` products together with ``transform=V``.

    covariance : 'physical' (default): the columns solve (V Delta V^H) Z = script-T
        with the physical `PhysicalDifferenceCovariance` of the product
        (maps read from the images).  'scene-independent':
        the same prescription at script-C
        (`SceneIndependentDifferenceCovariance`).  On either route
        ``information`` = 1 / (omega^H V Delta|_I V^H omega), the physical
        variance of the weight returned, from one further physical
        covariance action through the chain of Table 1 (P5 / P6,
        `delivered_variance`; the first equality of Eq. "flux-variance").
        On the scene-independent route that needs every image's physical
        map (``physical_noise``): without one ``information`` is NaN and
        the photometry engine's message naming the images is logged.  The
        statistics of the scene-independent weight at script-C are
        `measure_flux(diff, positions=x_adopted, covariance="scene-independent",
        transform=V)` (``information_scene_independent``, ...).
    tol : relative residual of the conjugate gradients (checked);
        default the model's ``default_solve_tol``.

    One-map consistency: whatever V is passed here defines the product;
    template, covariance, and calibration all use this same V, never
    a different approximation of it.  For a rank-deficient V the
    returned information obeys Eq. "om-information-bound".  For any
    INVERTIBLE V -- the whitening of Sec. 3.5 included -- the attainable
    information equals the native one (Eq. "om-invertible-variance";
    Sec. 3.5, "I_b(V) = I_b(I)").  The difference of a scene-only member
    of a joint fit has no such weight: ValueError naming the reason.

    Paper
    -----
    App. B (app:optimal-photometry), Covariance-Aware Linear Photometry.
      x_adopted      \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
      transform      the fixed linear transformation V (rank deficient allowed)
                       Eq. B13 (eq:om-transformed-product), Eq. B14 (eq:om-range-propagation)
      covariance     the covariance \Delta: \Delta_\oslash|_I ('physical') or
                       \mathcal C_\oslash ('scene-independent')
                       Eq. B2 (eq:om-model), Eq. 46 (eq:cd), Eq. 96 (eq:joint-cd),
                       Eq. 62 (eq:practical-background-covariance),
                       Eq. 104 (eq:joint-background-covariance)
      returns        (tau, omega, information):
        tau          \mathscr T'_{p1} = V_p{}^\ell T_{\ell 1}, the transformed adopted template (not
                       the \tau_p of the true template)
                       Eq. B13 (eq:om-transformed-product),
                       Eq. 47 (eq:transformed-transient-template)
        omega        \omega'^p, the weight on the transformed image  Eq. B8 (eq:om-optimal-weight)
        information  \mathcal I' = 1/\operatorname{Var}(\widehat F[\omega']) at the physical
                       \Delta_\oslash|_I; \mathcal I' \le \mathcal I, with equality for an
                       invertible V (for the 'physical' weight)
                       Eq. B11 (eq:om-optimal-variance), Eq. B18 (eq:om-information-bound),
                       Eq. B20 (eq:om-invertible-variance), Eq. B7 (eq:om-moments)
    Formula, Eq. B8 (eq:om-optimal-weight): \omega^p := Z^p{}_c\,(\mathscr G^{-1})^{c1},
      \mathscr G_{cc'} := \mathscr T_{pc}^*Z^p{}_{c'}, Z^p{}_c := (\Delta^+)^{pq}\mathscr T_{qc}
    """
    route = _covariance_word(covariance, where="transformed_weight")
    _refuse_scene_only(diff, "transformed_weight")
    _require_protected_joint_position(diff, x_adopted, "transformed_weight", single=True)
    model = diff.model
    tol = _default_tol(model, tol)
    nested = _nested_tol(model, tol)
    # the physical information of the scene-independent weight needs every map
    missing = [] if route == "physical" else _missing_physical_maps(diff)
    if missing:
        logger.warning(_NAN_MESSAGE, f"transformed_weight(covariance={route!r})",
                       len(missing), ", ".join(missing))
    if route == "physical":
        cov = _physical_covariance(diff, nested, maxiter)
    else:
        cov = get_covariance(diff, "scene-independent", tol, maxiter, inner_tol=nested)
    valid = np.asarray(_to_host(diff.science_operator.weights), float).ravel() > 0
    T = _templates(diff, x_adopted, valid)                       # the triplet, (N, 3)
    T_trans = np.stack([np.asarray(transform.apply(T[:, j]), float).ravel()
                        for j in range(T.shape[1])], axis=1)      # script-T = V T
    if not np.any(T_trans[:, 0] != 0):
        raise ValueError("the transformed adopted template V t-check vanishes; the "
                         "transient is not estimable in this output space")
    Z = _output_space_columns(cov, transform, T_trans, tol, maxiter,
                              _allow_unconverged(model), "transformed weight", [])
    G = T_trans.T @ Z                                            # script-G, as computed
    G_inv = np.linalg.inv(G)                                     # (script-G^{-1})
    if not G_inv[0, 0] > 0:
        raise ValueError("non-positive matched-filter information for the "
                         "transformed weight")
    omega = Z @ G_inv[:, 0]                                      # calibrated: T_trans^H omega = e_1
    if missing:
        information = float("nan")
    else:
        phys = cov if route == "physical" else _physical_covariance(diff, nested, maxiter)
        var = delivered_variance(phys, omega, transform)   # P5 / P6: one physical action
        if not var > 0:
            raise ValueError("non-positive physical variance of the transformed weight")
        information = 1.0 / var
    logger.info("transformed weight at %s (%s): physical information %.4g",
                tuple(np.asarray(x_adopted, float)), route, information)
    return T_trans[:, 0], omega, information


def _science_valid(diff) -> np.ndarray:
    """The valid science pixels of a product (positive scene-independent
    weight), flat host bool."""
    return np.asarray(_to_host(diff.science_operator.weights), float).ravel() > 0


def _resolve_transform(transform, where, science_valid=None):
    """The prescribed transformation of a photometry request: None for
    V = I, else the object.  V = I is None, the string 'identity', or an
    object whose ``name`` is 'identity' (the declared V = I of mode 2,
    `whitening.IdentityTransform`) whose ``valid`` mask is None or True on
    every valid science pixel (``science_valid``, flat bool): only then is
    it the identity on every pixel the photometry reads.  An 'identity'
    object that masks a valid science pixel is the selection
    V = diag(valid), a rank-deficient V, and is returned as a general V;
    so is one whose mask cannot be checked (no ``science_valid``, or a
    mask of another length).  The string 'whitening' was removed and
    raises."""
    if transform is None:
        return None
    if isinstance(transform, str):
        if transform == "whitening":
            raise ValueError(_WHITENING_STRING.format(where=where))
        if transform == "identity":
            return None
        raise ValueError(f"{where}: transform {transform!r} is not 'identity' or an "
                         "object with apply / adjoint (the prescribed V)")
    if getattr(transform, "name", None) == "identity":
        keep = getattr(transform, "valid", None)
        if keep is None:
            return None
        keep = np.asarray(keep, bool).ravel()
        if science_valid is not None:
            sv = np.asarray(science_valid, bool).ravel()
            if keep.size == sv.size and bool(np.all(keep[sv])):
                return None
    if not (hasattr(transform, "apply") and hasattr(transform, "adjoint")):
        raise ValueError(f"{where}: transform must have apply / adjoint (the "
                         "prescribed V and its adjoint)")
    return transform


def _positions(diff, positions):
    """(Npos, 2) plane positions: the given ones, or a joint member's
    profiled position."""
    if positions is None:
        if diff.x_adopted is None:
            raise ValueError("positions is required unless the exposure is "
                             "a member exposure of a joint fit")
        positions = diff.x_adopted
    return np.atleast_2d(np.asarray(positions, float))


def measure_flux(diff: DifferenceResult, positions=None, tol=None,
                 maxiter=300, covariance="physical", weight="optimal",
                 transform=None) -> PhotometryResult:
    r"""Covariance-aware matched-filter photometry at candidate positions:
    the certification baseline of the paper's photometry (Secs. 3.4 /
    4.3; the production weight is `support_weight`, Sec. 5.6).

    For each position, F-hat = Re[omega^H D] (Eq. "flux-estimator" /
    "joint-flux-estimator"; with a transformation V, omega . (V D)),
    sigma_F = Var^{1/2} with Var = omega^H Delta omega the PHYSICAL
    variance of the weight used (first equality of Eq. "flux-variance" /
    "joint-flux-variance", one action of `PhysicalDifferenceCovariance`,
    maps read from the images), the observed significance
    Z = F-hat / sigma_F, information = 1 / Var, and the S/N retention
    zeta = (information / I_inf)^{1/2} of Eq. "snr-retention", with I_inf
    the baseline of Eqs. "ideal-reference-weight" / "ideal-reference-snr"
    at the physical Xi (Theta = V Xi V^H) built on the SAME calibration
    templates as the weight.

    covariance : 'physical' (default) or 'scene-independent': the
                covariance of the request. With weight='optimal' it is
                the covariance used to construct the calibrated weight:
                'physical' gives the paper's weight of Eqs. "flux-weight" /
                "joint-flux-weight" (the covariance-aware columns
                Z = Delta^+ T are converged conjugate-gradient solves with
                the physical action as the operator); 'scene-independent'
                forms the weight with script-C (Eq.
                "practical-background-covariance") and returns its
                statistics at script-C as ``flux_err_scene_independent``,
                ``snr_scene_independent``, ``information_scene_independent``
                and ``zeta_scene_independent``, while ``flux_err``,
                ``snr``, ``information`` and ``zeta`` are the physical
                statistics of that same weight when every image carries
                its physical map, and NaN with a logged message naming
                the images without one otherwise.  With weight='template'
                the weight does not depend on it; it selects which
                statistics are filled the same way.  On the physical
                route an image without a physical map enters with its
                scene-independent variance, with one logged warning, and
                ``component`` records it.

    weight    : 'optimal' (default) -- App. B's calibrated weight at the
                covariance of the request; 'template' --
                the Xi~-metric template weight, the flux row of the
                profiled triplet estimator of the joint fit,
                U gram^{-1} e_1 with U = Xi~^{-1} T and gram = T^H U (the
                Gram matrix calligraphic-G of Eq.
                "joint-deflated-precision"; at a member's profiled
                position ``WeightedScienceExposure.profiled_weight``);
                one covariance action for its variance instead of a
                covariance solve.  It applies to any difference, a joint
                member or not.  With a transformation V it
                is the same prescription at Theta = V Xi~ V^H (Eq.
                "ideal-reference-weight" in the output space of V), which
                reduces to the native template weight at V = I.
                Like every weight, its flux carries the bias of Eq.
                "flux-bias" / "joint-flux-bias", which vanishes only when
                the difference is unbiased.

    Calibration always uses the adopted triplet of eq:joint-tangent-columns:
    the flux response and both positional derivatives. The same triplet is
    transformed by V and used by the weight and the science-only baseline.

    positions : (Npos, 2) or (2,) adopted plane positions x-check of
                candidates; for a joint-fit member exposure the default
                (None) is the position at which its transient was
                profiled.  A scene-only member of a joint fit (its
                adopted template has no valid pixel) has no transient
                flux: ValueError naming the reason, at any position.

    transform : optional prescribed science-side transformation V, an
                object with ``apply`` / ``adjoint`` (e.g. the adopted
                whitening V-bullet, `whitening.WhiteningTransform`, or any
                V, rank deficient allowed): the weight is solved in the
                output space of V (Delta' = V Delta V^H, Eq.
                "om-transformed-product"; ``frame='transformed'``), the
                flux is omega . (V D) on the transformed difference and
                the variance follows the chain P5 / P6 of Table 1
                (`delivered_variance`): no weight is pulled back onto the
                native difference.  The same triplet weight prescription
                applies.  None or 'identity' (or an object named
                'identity' whose ``valid`` mask keeps every valid science
                pixel, the declared V = I of mode 2) is the native
                difference; an object named 'identity' that masks a valid
                science pixel is the selection V = diag(valid) and is
                measured as a general V.  The string 'whitening' raises:
                use `support_weight` with `delivered_variance`, or pass
                the whitening itself.

    tol, maxiter : the conjugate gradients behind the weight (checked);
                ``tol`` defaults to the model's ``default_solve_tol``.

    Returns a `PhotometryResult`; its ``converged`` aggregates every solve
    behind each position, the solution-map solves nested in each
    covariance action included, and ``component`` records the covariance
    behind the quoted physical statistics.
    If explicitly allowed certification weight solves miss tolerance,
    retention is withheld with reason ``unconverged-weight-solve`` and
    their summary in ``zeta_info``. A separately converged variance action
    remains available. This does not require convergence of the prescribed
    finite-iteration production construction in ``support_weight``.

    Paper
    -----
    Sec. 3.4 (sec:flux-statistics) and Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux
      Statistics.
      diff         the native difference D_\oslash|_I of science exposure b
                     Eq. 123 (eq:native-difference)
      positions    \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
      covariance   \Delta_\oslash|_I ('physical') or \mathcal C_\oslash ('scene-independent')
                     Eq. 46 (eq:cd), Eq. 96 (eq:joint-cd),
                     Eq. 62 (eq:practical-background-covariance),
                     Eq. 104 (eq:joint-background-covariance)
      weight       'optimal': \omega^p (joint \omega_{\rm J}^p), calibrated,
                     (\omega^p)^*\mathscr T_{pc} = \delta_{1c}; 'template': beyond the paper
                     Eq. 49 (eq:flux-weight), Eq. 98 (eq:joint-flux-weight),
                     Eq. 50 (eq:flux-weight-calibration)
      transform    the prescribed V: \mathscr T_{pc} = V_p{}^\ell T_{\ell c}
                     Eq. 47 (eq:transformed-transient-template), Eq. B13 (eq:om-transformed-product)
      returns      a `PhotometryResult`:
        .flux      \widehat F_b = \Re[(\omega^p)^*D_p] (joint \widehat F_{{\rm J},b})
                     Eq. 48 (eq:flux-estimator), Eq. 97 (eq:joint-flux-estimator)
        .flux_err  [(\omega^p)^*\Delta_{pq}\omega^q]^{1/2}, the first equality
                     Eq. 52 (eq:flux-variance), Eq. 100 (eq:joint-flux-variance)
        .zeta      \zeta_b (joint \zeta_{{\rm J},b}) against \mathcal I_b^\infty at \Theta =
                     V\Xi V^\dagger
                     Eq. 57 (eq:snr-retention), Eq. 102 (eq:joint-snr-retention),
                     Eq. 55 (eq:ideal-reference-weight), Eq. 56 (eq:ideal-reference-snr)
        .snr       \widehat F_b\,\mathcal I_b^{1/2}, the observed significance (not \mathscr N_b)
                     Eq. 53 (eq:transient-snr), Eq. 101 (eq:joint-transient-snr)
    Formula, Eq. 49 (eq:flux-weight): \omega^p := Z^p{}_c\,(\mathscr G_b^{-1})^{c1},
      (\mathscr G_b)_{cc'} := \mathscr T_{pc}^*Z^p{}_{c'}, Z^p{}_c := (\Delta^+)^{pq}\mathscr T_{qc}
    Differs from the paper: an image without a physical map (``physical_noise``) enters with its
      scene-independent variance (\widetilde\Sigma or \widetilde\Xi of
      Eq. 60 (eq:practical-input-covariance-components)), i.e. with \Sigma' or \Xi' set to zero for
      that image, and one logged warning names it; ``component`` records the covariance actually
      used.
    Beyond the paper: ``weight='template'``, the \widetilde\Xi-metric template weight
      \widetilde\Xi^{-1}T(\mathcal G^{-1})^{c1} with the Gram matrix \mathcal G of
      Eq. 74 (eq:joint-deflated-precision), which the paper does not use for photometry; and the
      ``*_scene_independent`` statistics at \mathcal C_\oslash.
    """
    route = _covariance_word(covariance, where="measure_flux")
    _refuse_scene_only(diff, "measure_flux")
    transform = _resolve_transform(transform, "measure_flux", _science_valid(diff))
    if weight not in ("optimal", "template"):
        raise ValueError(f"weight {weight!r} not in ('optimal', 'template')")
    pos = _positions(diff, positions)
    _require_protected_joint_position(diff, pos, "measure_flux", single=False)
    tol = _default_tol(diff.model, tol)
    return _photometry(diff, pos, covariance=route, weight=weight, transform=transform,
                       tol=tol, maxiter=maxiter, where=f"measure_flux(covariance={route!r})")


def _baseline_information(T, inv_var):
    """I_inf of Eq. "ideal-reference-snr" at V = I for the (N, 3) masked
    triplet ``T`` and the inverse science variance ``inv_var`` (host):
    1 / [(T^H Xi^{-1} T)^{-1}]_11 with the SAME calibration templates as the
    weight (Eq. "ideal-reference-weight"; script-G^inf inverted as
    computed)."""
    G_inf = T.T @ (inv_var[:, None] * T)
    inv11 = float(np.linalg.inv(G_inf)[0, 0])
    if not inv11 > 0:
        raise ValueError("the profiled baseline information is not positive")
    return 1.0 / inv11


def _templates(diff, x_adopted, valid):
    """The (N, 3) calibration templates at ``x_adopted``, zero on masked
    pixels: the adopted template triplet of Eq. "joint-tangent-columns"."""
    Th, _ = diff.template_columns(x_adopted)
    Th = np.asarray(Th, float) * valid[:, None]
    if not np.any(Th[:, 0] != 0):
        raise ValueError(f"the template at {x_adopted} has no support on valid "
                         "science pixels")
    return Th


def _weight_variance(cov, omega, transform):
    """omega^H Delta omega of a frozen weight at the covariance action
    ``cov`` (Delta = Delta|_I or script-C): the native quadratic form, or
    through V the chain of Table 1 (`delivered_variance`: W5, then the
    action, then W3)."""
    if transform is None:
        return float(cov.quadratic_form(np.asarray(omega, float)))
    return delivered_variance(cov, omega, transform)


def _photometry(diff, pos, *, covariance, weight, transform, tol, maxiter, where):
    """The engine of `measure_flux` (arguments
    validated there): per position, the weight (App. B's weight at the
    covariance of the request, ``covariance``, or the template weight),
    its flux, its statistics at that covariance and, on the
    scene-independent route, the physical statistics of the same weight,
    with every solve recorded.  The template calibration matrix script-G
    is inverted as computed (Eq. "flux-weight")."""
    model = diff.model
    xp = model.xp
    allow = _allow_unconverged(model)
    physical = covariance == "physical"
    nested_tol = _nested_tol(model, tol)
    w_si = np.asarray(_to_host(diff.science_operator.weights), float).ravel()   # Xi~^{-1}
    valid = w_si > 0
    xi_si = np.where(valid, 1.0 / np.where(valid, w_si, 1.0), 0.0)            # Xi~, 0 masked
    missing = [] if physical else _missing_physical_maps(diff)
    phys = _physical_covariance(diff, nested_tol, maxiter) if not missing else None
    si = (None if physical else
          get_covariance(diff, "scene-independent", tol, maxiter, inner_tol=nested_tol))
    if missing:
        logger.warning(_NAN_MESSAGE, where, len(missing), ", ".join(missing))
    if phys is not None:
        component, images = phys.component, dict(phys.image_components)
    else:
        component = "scene-independent"
        images = {label: ("scene-independent" if label in missing else "physical")
                  for label, _ in _images(diff)}
    D = np.asarray(diff.difference, float).ravel()
    D = np.where(valid, D, 0.0)
    data = D if transform is None else np.asarray(transform.apply(D), float).ravel()
    n = pos.shape[0]
    frame = "native" if transform is None else "transformed"
    qualifiers = ([] if transform is None else ["transformed"]) \
        + ([] if physical or weight == "template" else ["scene-independent"])
    label = weight + (f"({', '.join(qualifiers)})" if qualifiers else "")
    nan = np.full(n, np.nan)
    out = PhotometryResult(
        flux=np.empty(n), flux_err=nan.copy(), snr=nan.copy(), information=nan.copy(),
        zeta=nan.copy(), positions=pos, weight=label, covariance=covariance,
        component=component, image_components=images, frame=frame)
    records = getattr(model, "solve_records", None)
    for i, x_adopted in enumerate(pos):
        mark = len(records) if records is not None else 0
        outer = []
        T = _templates(diff, x_adopted, valid)
        if transform is None:
            T_trans = T
        else:
            T_trans = np.stack([np.asarray(transform.apply(T[:, j]), float).ravel()
                                for j in range(T.shape[1])], axis=1)      # script-T = V T
            if not np.any(T_trans[:, 0] != 0):
                raise ValueError("the transformed adopted template V t-check vanishes; the "
                                 "transient is not estimable in this output space")
        # -- the weight: Z = Delta^+ script-T, omega = Z (script-G^{-1})^{c1}
        Z_si_baseline = None
        if weight == "optimal":
            cov = phys if physical else si
            if transform is None:
                cols = []
                for j in range(T.shape[1]):
                    w, info = cov.solve(xp.asarray(T[:, j].astype(complex)), tol=tol,
                                        maxiter=maxiter,
                                        label=f"certification column {j + 1}")
                    outer.append(info)
                    cols.append(np.asarray(_to_host(w)).real.astype(float).ravel())
                Z = np.stack(cols, axis=1)
            else:
                Z = _output_space_columns(cov, transform, T_trans, tol, maxiter, allow,
                                          "certification", outer)
        elif transform is None:
            Z = w_si[:, None] * T                          # U = Xi~^{-1} T
        else:
            # Eq. "ideal-reference-weight" at Theta = V Xi~ V^H: the template
            # weight in the output space of V (U at V = I); the same columns
            # give the scene-independent baseline
            Z = _theta_columns(transform, xi_si, T_trans, tol, maxiter, allow,
                               label="template weight", records=outer)
            Z_si_baseline = Z
        G = T_trans.T @ Z                                  # script-G, as computed
        G_inv = np.linalg.inv(G)
        if not G_inv[0, 0] > 0:
            raise ValueError(f"the template calibration matrix at {x_adopted} "
                             "has a non-positive inverse diagonal")
        omega = Z @ G_inv[:, 0]                            # calibrated: tau^H omega = e_1
        weight_summary = _solve_summary(outer, _nested_summary(model, mark))
        flux = float(omega @ data)
        out.flux[i] = flux
        # -- physical statistics of this weight (also on the scene-independent
        #    route)
        if phys is not None:
            variance_mark = len(records) if records is not None else 0
            var = _weight_variance(phys, omega, transform)  # actual weight, one physical action
            if not var > 0:
                raise ValueError(f"non-positive physical flux variance at {x_adopted}")
            variance_summary = _nested_summary(model, variance_mark)
            variance_info = dict(component=phys.component,
                                 image_components=dict(phys.image_components),
                                 converged=variance_summary["converged"],
                                 true_residual_max=variance_summary["true_residual_max"])
            information = 1.0 / var
            out.flux_err[i] = var ** 0.5
            out.snr[i] = flux * information ** 0.5
            out.information[i] = information
            if weight_summary["converged"]:
                out.zeta[i], retention = physical_retention(
                    diff, x_adopted, omega, transform, variance=var, variance_info=variance_info,
                    tol=tol, maxiter=maxiter)
            else:
                retention = dict(
                    reason=("unconverged-scene-fit" if not diff.converged
                            else "unconverged-weight-solve"),
                    component=phys.component, interpretation="actual-calibrated-weight",
                    baseline_domain="full-valid-transformed-science", frame=frame,
                    failed_prerequisites=["weight"], variance=var, variance_info=variance_info,
                    baseline_variance=None, baseline_solve_summary=None)
            retention["weight_solve_summary"] = weight_summary
            out.zeta_info.append(retention)
            if physical and weight == "optimal":
                out.information_calibration[i] = 1.0 / float(G_inv[0, 0])
        if phys is None:
            out.zeta_info.append(dict(reason="missing-physical-noise-maps",
                                      missing_images=list(missing), baseline_solve_summary=None,
                                      weight_solve_summary=weight_summary))
        # -- the statistics at the scene-independent covariance
        if not physical:
            if weight == "optimal":
                var_si = float(G_inv[0, 0])                # (script-G^{-1})^{11} at script-C
            else:
                var_si = _weight_variance(si, omega, transform)    # one action
            if not var_si > 0:
                raise ValueError(f"non-positive scene-independent flux variance at "
                                 f"{x_adopted}")
            if transform is None:
                info_inf_si = _baseline_information(T, w_si)
            elif Z_si_baseline is not None:
                info_inf_si = 1.0 / float(G_inv[0, 0])
            else:
                info_inf_si = _transformed_baseline(transform, xi_si, T_trans, tol, maxiter,
                                                    allow, label="baseline", records=outer)
            info_si = 1.0 / var_si
            out.flux_err_scene_independent[i] = var_si ** 0.5
            out.snr_scene_independent[i] = flux * info_si ** 0.5
            out.information_scene_independent[i] = info_si
            out.zeta_scene_independent[i] = np.sqrt(info_si / info_inf_si)
        out.weights.append(omega)
        out.cg_info.append(outer)
        summary = _solve_summary(outer, _nested_summary(model, mark))
        if not physical and (not diff.converged or not summary["converged"]):
            out.zeta_scene_independent[i] = np.nan
        baseline_summary = out.zeta_info[-1].get("baseline_solve_summary")
        if baseline_summary is not None:
            summary["outer_solves"] += baseline_summary["outer_solves"]
            summary["iterations"] += baseline_summary["iterations"]
            summary["converged"] = summary["converged"] and baseline_summary["converged"]
            residuals = [value for value in (summary["true_residual_max"],
                                             baseline_summary["true_residual_max"])
                         if value is not None]
            summary["true_residual_max"] = max(residuals) if residuals else None
        out.solve_summary.append(summary)
    logger.info("photometry (%s weight, %s covariance, component %s) at %d positions: "
                "median zeta %.3f", label, covariance, component, n,
                float(np.median(out.zeta)) if np.isfinite(out.zeta).any() else np.nan)
    return out
