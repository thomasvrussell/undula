"""The reference-only construction: fitting the static scene to the
reference exposures (paper Secs. 3.2 and 3.6, computed as in Sec. 5.3;
the bias cap of Sec. 6.3).

`fit_reference` solves the weighted normal equation

    H f = rho,   H := A^dagger Sigma~^{-1} A,   rho := A^dagger Sigma~^{-1} R,

(Eq. "gls-normal-equation") matrix-free, through every reference
exposure's own geometry and effective PSF, with the REGULARIZED CHOICE
of Section 3.2: a small ridge lambda (Eq. "static-ridged-normal-matrix")
and k iterated-Tikhonov refinement steps (Eq. "static-refinement";
computed as the CG workflow of Sec. 5.3, Eq.
"static-refinement-workflow").  Sigma~ is the scene-independent
weighting covariance of the reference noise; the package's
`DiagonalNoise` supplies it as a variance map plus mask, so Sigma~^{-1}
is a per-pixel weight (zero on masked pixels).

The delivered fit is a fixed, scene-blind linear map of the reference
pixels, f-hat = Q rho = G R (Eqs. "general-scene-reconstruction",
"reference-reconstruction-map"; Q = Q_{lam,k} of Eq.
"regularized-reconstruction", the regularized entry of the pair of Eq.
"unified-solution-pair"), with the reconstruction map
G = Q A^dagger Sigma~^{-1} never formed: every downstream statistic
(the conditional-mean response P = G A = Q H of Eq.
"general-scene-mean", the scene covariance Pi = G Sigma G^dagger of Eq.
"scene-covariance", the difference covariance, the whitening,
cross-epoch terms) is evaluated through the action of Q supplied by
`SceneModel.q_apply` (Eq. "solution-map-action").  The result object
retains the assembled operators, so no downstream product ever refits
the reference data.

Scene blindness: the map depends only on the known geometry, responses,
and prescribed weighting covariance -- never on pixel values.  With the
exact choice the induced difference is unbiased for every static scene
when the existence condition Null(A) subset Null(B) holds (Sections 3.1
and 3.6); the regularized choice departs from it by the controllable
shrinkage of Section 3.6.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from ._banner import _show_banner_once
from .geometry import ExposureGeometry
from .modes import ModeSet
from .noise import DiagonalNoise, check_physical_noise, finite_image
from .operators import NormalOperator, ResponseOperator
from .solve import (
    CGInfo,
    SolveRecords,
    check_converged,
    jacobi_precond,
    pcg,
    pcg_many,
    ridged_solve,
    ridged_solve_many,
)

logger = logging.getLogger("undula.reference")

__all__ = ["ReferenceExposure", "SceneFitConfig", "SceneModel", "BiasCapSweep",
           "ResidualRatioError", "fit_reference"]

#: The default CG tolerance of a model's later solves (`SceneModel.q_apply`,
#: `q_apply_many`, `residual_filter`, `residual_filter_many`, the bias-cap
#: sweep, and the callers that default to ``model.default_solve_tol``) in
#: double precision.
DEFAULT_SOLVE_TOL = 1e-8

#: Error message for the removed ``SceneModel.bias_certificate``.
_BIAS_CERTIFICATE_ARCHIVED = (
    "SceneModel.bias_certificate was removed: it returned the operator "
    "norm ||B (delta - P)||_2 at V = I, a "
    "bound over unrestricted scenes with no counterpart in the paper.  The paper's "
    "bias cap is SceneModel.worst_point_source_residual(science, transform=V) "
    "(Sec. 6.3, Eq. \"psc-definition\", with the adopted science-side "
    "transformation V).")


@dataclass(frozen=True)
class ReferenceExposure:
    r"""One calibrated reference exposure: pixels R, geometry, response
    transfer (the effective PSF), and its two noise covariances.
    ``image`` may be (Ny, Nx) or flat; it is raveled row-major, matching
    ``ExposureGeometry`` position order.

    noise          : the scene-independent reference covariance Sigma~ of
                     Eq. "practical-input-covariance-components" (the
                     weighting covariance of the fit, Eq.
                     "gls-normal-equation") as variance map + mask.
    physical_noise : optional diagonal of the PHYSICAL reference
                     covariance Sigma of Eq. "physical-noise-covariances"
                     (a `DiagonalNoise` with the same length and valid-pixel
                     mask as ``noise``; the physical map belongs to the
                     image, so the Monte Carlo, the physical covariance
                     actions and the photometric variance read it from
                     here and take no variance argument).  None: the
                     image carries no physical map, and a consumer that
                     needs one falls back to ``noise`` with a logged
                     message.

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      image           R_i, the pixels of reference exposure a = a_i Eq. 13 (eq:R-finite)
      geometry        the map \Gamma_a and the plane positions \bm{x}_i = \Gamma_a(\bm{u}_i)
                      Eq. 1 (eq:detector-to-shared)
      transfer        the effective kernel K_i behind A_{i\alpha} Eq. 12 (eq:row), held as the
                      centered transfer function W_{i\alpha} (the profile factor of
                      Eq. 108 (eq:static-centered-transfer))
      noise           \widetilde\Sigma Eq. 60 (eq:practical-input-covariance-components), the
                      weighting covariance of the fit Eq. 28 (eq:gls-normal-equation); diagonal as
                      Sec. 5 (sec:computation) restricts it
      physical_noise  \Sigma Eq. 43 (eq:physical-noise-covariances), diagonal
    """

    image: object
    geometry: ExposureGeometry
    transfer: object
    noise: DiagonalNoise
    physical_noise: DiagonalNoise | None = None

    def __post_init__(self):
        # Sec. 2 excludes flagged pixels throughout; a zero weight does that
        # only for finite values, so non-finite values under the mask are
        # zeroed and a non-finite value on a valid pixel is refused
        object.__setattr__(self, "image",
                           finite_image(self.image, self.noise, "reference"))
        check_physical_noise(self.noise, self.physical_noise,
                             self.geometry.nsamp, "reference exposure")
        valid = self.noise.valid(self.geometry.nsamp)
        if np.any(valid & ~self.geometry.receiver_mask):
            raise ValueError("noise validity includes excluded geometry receiving rows")
        object.__setattr__(self, "geometry", self.geometry.with_receiver_mask(valid))


@dataclass(frozen=True)
class SceneFitConfig:
    r"""Numerical choices of the static-scene fit (paper Section 3.2,
    the regularized choice; computed as in Section 5.3).

    ridge   : RELATIVE ridge.  The absolute ridge is
              lambda = ridge x mean(diag H over the retained band),
              i.e. the paper's lambda (an absolute scalar in Eq.
              "static-ridged-normal-matrix") quoted relative to the mean
              diagonal of the normal matrix -- this package's convention
              (the demonstration sections of the paper, still being
              revised, quote their values under this reading); default
              1e-6.  The defaults (ridge 1e-6, refine 1) are the settings
              the JWST demonstration currently uses; the Roman
              demonstration passes its own values explicitly.
              ``ridge=0`` switches the regularization off: the EXACT
              choice of Section 3.2, Q_+ = H^+ of Eq. "scene-estimator"
              (joint: Q_{J,+} = H_J^+ of Eq. "joint-scene-solution"),
              the Moore-Penrose solution of minimum coefficient norm.
              Every solve at ridge = 0 runs WITHOUT the Jacobi
              preconditioner from a zero start, so that its iterates
              stay in Range(H) and reach exactly that solution
              (preconditioned CG reached the solution of
              minimum diag(H)-norm instead, which differs by a
              null-space component that the science response can see),
              and the refinement rounds are skipped (Q_{0,k} = H^+).
              The price is more CG iterations at ridge = 0 only.
              Section 5 adopts the regularized choice throughout; at
              ridge = 0 the residual filter is the exact choice's
              delta - P_+ = I - H^+ H, the projector onto Null(H) (see
              SceneModel.residual_filter), and the bias cap vanishes
              exactly when the existence condition holds.
    refine  : the number k of refinement steps of Eq.
              "static-refinement" (default 1, the JWST setting).  Each
              step pushes the shrinkage factor
              phi_{lam,k,r} = 1 - (lam/(s_r+lam))^(k+1) of Eq.
              "regularized-shrinkage-factor" closer to one on every
              mode the reference constrains.  Each refinement round is
              solved for its increment, with its tolerance relative to
              the increment's own right-hand side (see
              `solve.ridged_solve`), so every one of the k rounds runs.
    tol     : finite positive CG relative-residual tolerance of the fit rounds, met by
              the TRUE residual |rhs - H_lam x| / |rhs|.
    maxiter : positive integer CG iteration cap per solve (default 1000; the scene fit at
              tol = 1e-9 typically needs a few hundred Jacobi-PCG
              iterations per round).  A solve whose true residual has
              not reached its tolerance raises `solve.ConvergenceError`
              (unless ``allow_unconverged``).
    allow_unconverged : False (default): every solve of the fit and of
              the model's later actions (`SceneModel.q_apply`,
              `q_apply_many`, `residual_filter`, the solves inside the
              covariance actions, ...) that does not reach its tolerance
              raises `solve.ConvergenceError` (a solve that has not
              reached its tolerance is not the paper's quantity,
              Eq. "solution-map-action").  True: such a solve is accepted
              with a logged WARNING and recorded with ``converged=False``
              in ``SceneModel.solve_records``, so that products built on
              it can be marked unconverged.  At ridge = 0 a solve of the
              solution map (H^+ applied to a vector) is not accepted even
              then: it raises, naming the existence condition of an
              unbiased difference (that product is refused).
    nufft_backend : 'auto' | 'finufft' | 'gridding'.
    nufft_eps     : FINUFFT accuracy.
    nufft_upsampfac : FINUFFT fine-grid upsampling factor (None = the
              library default 2.0; 1.25 shrinks the internal FFT ~2.5x
              and is accurate to eps >= ~1e-6 -- pair it with a matching
              ``nufft_eps``).
    precision, diagnostic_precision : 'double' only.  Single and mixed
              settings are rejected rather than silently reinterpreted.
              Every solve is judged by its true residual.
    gpu_streams : number of CUDA streams shared round-robin by all
              fitted exposures (cupy backend only; 0 = off, the
              default; ignored on CPU).  Distinct-stream exposures
              overlap their per-exposure NUFFTs in the normal
              application; results are unchanged beyond fp roundoff.
    real_structure : True lets every ResponseOperator of the fit (on a
              GPU, and with FINUFFT on the CPU) use the packed
              real-structure transforms of `undula.operators` (two rank
              terms per complex NUFFT per direction; inactive cases keep
              the general route bit for bit).  Default False -- the
              library default is unchanged.
    gpu_devices : None (default: one device, the selected one) or a
              sequence of distinct CuPy device ids starting with the
              selected device (cupy backend only; ignored on CPU).  The
              exposure terms of the fit's normal action are then dealt
              round-robin over these devices and run side by side
              (`operators.NormalOperator.distribute`; the joint fit
              includes its science terms).  Every array the caller sees
              stays on the first device.  The action equals the
              single-device one to the NUFFT accuracy, not bit for bit.
              Each exposure assigned to another device holds a second
              set of NUFFT plans there (about 0.5 GiB per device for a
              typical 512-pixel, 13-reference, rank-5 tile).
    Paper
    -----
    Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing (the regularized
      choice); computed as in Sec. 5.3 (sec:matfree), Static-Scene Fit.
      ridge   \lambda, quoted relative to the mean band diagonal of H_\oslash (`absolute_ridge`)
              Eq. 30 (eq:static-ridged-normal-matrix) (joint
              Eq. 81 (eq:joint-ridged-normal-matrix)); ridge = 0 is the exact choice
              Eq. 29 (eq:scene-estimator) (joint Eq. 80 (eq:joint-scene-solution))
      refine  k, the number of refinement steps Eq. 31 (eq:static-refinement) (joint
              Eq. 82 (eq:joint-refinement))
    Beyond the paper: the relative ridge (the paper takes \lambda as a given absolute scalar); tol,
      maxiter and allow_unconverged, the CG stopping rule (the paper names the CG method but no
      tolerance); the NUFFT settings nufft_* (the type-1 and type-2 NUFFTs of
      Sec. 5.2 (sec:response-actions) carry no stated accuracy).
    """

    ridge: float = 1e-6
    refine: int = 1
    tol: float = 1e-9
    maxiter: int = 1000
    nufft_backend: str = "auto"
    nufft_eps: float = 1e-9
    nufft_upsampfac: float | None = None
    precision: str = "double"
    diagnostic_precision: str = "double"
    gpu_streams: int = 0
    real_structure: bool = False
    allow_unconverged: bool = False
    gpu_devices: tuple | None = None

    def __post_init__(self):
        for name, minimum, inclusive in (("ridge", 0, True),
                                         ("tol", 0, False),
                                         ("nufft_eps", 0, False)):
            value = getattr(self, name)
            if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                    or not np.isfinite(value)
                    or (value < minimum if inclusive else value <= minimum)):
                relation = ">=" if inclusive else ">"
                raise ValueError(f"{name} must be finite and {relation} {minimum}, got {value}")
        for name, minimum in (("refine", 0), ("maxiter", 1), ("gpu_streams", 0)):
            value = getattr(self, name)
            if (not isinstance(value, Integral) or isinstance(value, (bool, np.bool_))
                    or value < minimum):
                raise ValueError(f"{name} must be an integer >= {minimum}, got {value}")
        if self.nufft_upsampfac is not None:
            value = self.nufft_upsampfac
            if (not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                    or not np.isfinite(value) or value <= 0):
                raise ValueError(f"nufft_upsampfac must be finite and > 0, got {value}")
        if self.precision != 'double' or self.diagnostic_precision != 'double':
            raise ValueError(
                "only double precision is supported; single and mixed precision are archived"
            )
        if self.gpu_devices is not None:
            try:
                devices = tuple(self.gpu_devices)
            except TypeError:
                devices = None
            if (not devices
                    or any(not isinstance(d, Integral) or isinstance(d, (bool, np.bool_))
                           or d < 0 for d in devices)
                    or len(set(int(d) for d in devices)) != len(devices)):
                raise ValueError("gpu_devices must be None or a sequence of distinct "
                                 f"device ids >= 0, got {self.gpu_devices!r}")
            object.__setattr__(self, "gpu_devices", tuple(int(d) for d in devices))

    @classmethod
    def fast(cls, **overrides) -> "SceneFitConfig":
        """Refuse the archived quick-look route without silently changing its precision."""
        raise ValueError('SceneFitConfig.fast is archived; use the double-precision SceneFitConfig')


class SceneModel:
    r"""The regularized static-scene fit of the reference-only
    construction and its cached solve machinery (paper Secs. 3.2 and
    3.6, computed as in Sec. 5.3).

    `JointSceneModel` (undula.joint) inherits every method with the
    joint normal operator, so the methods below serve both
    constructions, as the construction label oslash of Section 5 does:
    H, H_lam, Q_{lam,k} and delta - P here (oslash omitted); H_J,
    H_{J,lam}, Q_{J,lam,k} and delta - P_J on a JointSceneModel.

    Attributes
    ----------
    modes        : the ModeSet.
    coefficients : fitted scene coefficient grid f_{lam,k}
                   (host complex (side, side)).
    lam          : absolute ridge lambda actually applied.
    refine       : refinement count k.
    config       : the SceneFitConfig used.
    fit_info     : list of CGInfo, one per fit round that ran (the
                   initial solve + the k refinement rounds; at lam = 0
                   the initial solve alone, the rounds being skipped;
                   empty for a maps-only model).  Each record's
                   ``seconds`` is the wall time of its round, so
                   ``sum(i.seconds for i in fit_info)`` times the fit's
                   CG solves alone (without the build of the operators).
    reference_exposures : the fitted reference exposures (tuple of
                   `ReferenceExposure`, in operator order), so that
                   consumers read each image's covariances from the
                   image.  On a `JointSceneModel` the fitted science
                   exposures are ``science_exposures``.
    maps_only    : True for the static-scene fit's maps built without a
                   fit (``diagnostics.build_scene_fit_operators``): H, the
                   ridge, the solution map Q and the residual filter are
                   those of the fit, the coefficients are zero and no
                   solve has run.  False for a fitted model.
    solve_records : `solve.SolveRecords`, one `CGInfo` per CG solve the
                   model has run -- the fit rounds (with their residual
                   histories), then every later solve of `q_apply`,
                   `q_apply_many`, `residual_filter` (`_many`),
                   `_ridged_solve` and the null-space projection,
                   including the solves nested in the covariance actions
                   (compact records: no residual history; a batched solve
                   keeps one record per column in ``CGInfo.columns``).
                   It reads like a list (``len``, indexing, slicing
                   ``[mark:]``, iteration) but holds bounded memory: the
                   recent records in full, the scalar fields of the last
                   ``solve.SOLVE_RECORDS_HISTORY`` solves exactly, older
                   ones folded (see `solve.SolveRecords`;
                   ``solve_records.summary_since(mark)`` summarises a
                   step).  Every one of those solves is checked by
                   `solve.check_converged` with ``config.allow_unconverged``:
                   by default an unconverged solve raises
                   `solve.ConvergenceError` after it is recorded; at
                   lam = 0 an unconverged solution-map solve raises
                   whatever ``allow_unconverged`` says.

    Tolerances of the later solves: every method below that solves takes
    ``tol`` (the relative CG tolerance each solve must reach in the TRUE
    residual).  Its default ``None`` means ``DEFAULT_SOLVE_TOL`` = 1e-8
    on the double-precision model.

    Removed: ``bias_certificate`` (the paper's bias cap is
    `worst_point_source_residual`).  Reading it raises AttributeError.

    Paper
    -----
    Sec. 5.3 (sec:matfree), Static-Scene Fit, for either construction (the construction label
      \oslash of Sec. 5 (sec:computation): omitted here, J on a JointSceneModel).
      coefficients  \widehat{f}_{\oslash,\lambda,k}^{\,\alpha}
                    Eq. 116 (eq:generic-regularized-fit): reference-only
                    Eq. 32 (eq:regularized-reconstruction), joint Eq. 83 (eq:joint-solution-map)
      lam           \lambda, absolute Eq. 117 (eq:generic-ridged-normal-matrix); lam = 0 is the
                    exact choice of the pair Eq. 34 (eq:unified-solution-pair) (joint
                    Eq. 85 (eq:joint-unified-solution-pair))
      refine        k Eq. 118 (eq:static-refinement-workflow)
      reference_exposures
                    the reference exposures a \in \mathcal{A} Eq. 13 (eq:R-finite)
      q_apply       Q_{\oslash,\lambda,k}^{\alpha\beta}g_\beta Eq. 122 (eq:solution-map-action)
      residual_filter
                    \delta - P_\oslash, the factor of C_\oslash Eq. 41 (eq:gls-residual-operator)
                    (joint Eq. 91 (eq:joint-residual-operator))
    Formula, Eq. 116 (eq:generic-regularized-fit):
      \widehat f_{\oslash,\lambda,k}^{\,\alpha}
        =Q_{\oslash,\lambda,k}^{\alpha\beta}(\rho_{\oslash})_\beta
    """

    branch = "reference"

    def __init__(self, modes, coefficients, normal_op, lam, precond_diag,
                 config, fit_info, xp, *, reference_exposures=(), maps_only=False):
        self.modes = modes
        self.coefficients = coefficients
        self.lam = float(lam)
        self.refine = int(config.refine)
        self.config = config
        self.fit_info = fit_info
        self.xp = xp
        self.reference_exposures = tuple(reference_exposures)
        self.maps_only = bool(maps_only)
        self._normal = normal_op
        self._diag = precond_diag                  # device (n, n) real: diag H
        self._precond = jacobi_precond(precond_diag, self.lam, xp=xp)
        # the fit rounds open the record (with their histories, for good)
        self.solve_records = SolveRecords(fit_info)


    def require_fitted_scene(self, operation):
        """Reject implicit scene products when this object holds operators only.

        A fitted scene may have exactly zero coefficients. Its explicit state,
        not the coefficient values, establishes whether a fit exists. Operator
        actions and diagnostics with explicitly supplied coefficients remain
        available on models from build_scene_fit_operators.
        """
        if self.maps_only:
            raise ValueError(
                f"{operation} requires a fitted scene; this model contains only "
                "scene-fit operators (maps_only=True). Use fit_reference or "
                "fit_joint before requesting a fitted-scene product."
            )

    @property
    def bias_certificate(self):
        """Removed: reading it raises AttributeError pointing to the
        paper's bias cap, `worst_point_source_residual`."""
        raise AttributeError(_BIAS_CERTIFICATE_ARCHIVED)

    # -- convergence bookkeeping -----------------------------------------
    @property
    def allow_unconverged(self) -> bool:
        """``config.allow_unconverged``: whether an unconverged solve is
        accepted with a warning instead of raising."""
        return bool(getattr(self.config, "allow_unconverged", False))

    @property
    def converged(self) -> bool:
        """True when every solve recorded so far (``solve_records``,
        the fit rounds first) reached its tolerance in the true
        residual.  Only an ``allow_unconverged=True`` model can hold an
        unconverged record."""
        records = self.solve_records
        if isinstance(records, SolveRecords):
            return records.converged
        return all(r.converged for r in records)

    @property
    def fit_converged(self) -> bool:
        """True when every fit round reached its tolerance."""
        return all(r.converged for r in self.fit_info)

    def _checked(self, info: CGInfo, label: str, *, solution_map=False) -> CGInfo:
        """Record one solve (compact) and enforce its convergence.
        ``solution_map``: the solve applies H_lam^{-1} (at ridge 0, H^+) to
        a given vector, so that at ridge 0 an unconverged solve is REFUSED
        with the existence condition of an unbiased difference
        (`_ridge_zero_hint`): it raises whatever ``allow_unconverged``
        says, which accepts unconverged solves at a positive ridge only."""
        if not info.label:
            info.label = label
        self.solve_records.append(info.compact())
        if solution_map and self.lam == 0:
            # at ridge = 0 the product is refused, never accepted with a warning
            return check_converged(info, allow_unconverged=False, label=label,
                                   hint=self._ridge_zero_hint())
        return check_converged(info, allow_unconverged=self.allow_unconverged,
                               label=label)

    def _ridge_zero_hint(self) -> str:
        """Existence condition when a solution-map solve fails at ridge 0
        (refused with an error naming the existence condition; no
        minimum-norm solver is substituted).  At lam = 0 the
        action is Q_{0,k} = H^+ (H_J^+ on a joint model), one CG solve of
        H x = v from zero, which reaches H^+ v only for v in Range(H).  For
        v = B^H (...) of a science exposure that holds for every v exactly
        when Null(H) is contained in Null(B): the existence condition of an
        unbiased difference, Null(A) in Null(B) for the reference-only
        construction (Null(H) = Null(A); paper Sec. 3.1, Eq.
        "null-inclusion") and Null(H_J) in Null(B) for the joint one (Sec.
        4.5, Eq. "joint-exact-cancellation-condition")."""
        if getattr(self, "branch", "reference") == "joint":
            h = "H_J"
            cond = ("Null(H_J) in Null(B), the joint construction's existence "
                    "condition (paper Sec. 4.5, Eq. "
                    "\"joint-exact-cancellation-condition\"; the reference-only one is "
                    "Null(A) in Null(B), Sec. 3.1, Eq. \"null-inclusion\")")
        else:
            h = "H"
            cond = ("Null(A) in Null(B), the existence condition of Sec. 3.1 "
                    "(paper Eq. \"null-inclusion\"; Null(H) = Null(A))")
        refused = ("this product is refused (no minimum-norm solver is "
                   "substituted")
        if self.allow_unconverged:
            refused += ("; allow_unconverged=True does not accept it: that option "
                        "applies at a positive ridge only")
        return (f"at ridge 0 (the exact choice, Q = {h}^+ of Eq. \"scene-estimator\" / "
                f"\"joint-scene-solution\") a solution-map action solves {h} x = v, "
                f"which has no solution when v has a component in Null({h}); for the "
                f"vectors of a science exposure that happens when the existence "
                f"condition of an unbiased difference fails for it, {cond}.  Then no "
                f"unbiased difference exists at ridge 0 and {refused}).  Fit with a "
                "positive ridge (the regularized choice of Sec. 3.2); if the condition "
                "holds and the solve is only slow, raise maxiter. Failure to converge "
                "does not by itself diagnose failure of the null-space condition; "
                "inspect the recorded stop reason, true residual and tolerance")

    @property
    def default_solve_tol(self) -> float:
        """The double-precision tolerance for callers nesting model solves."""
        return self._solve_tol(None, "default_solve_tol")

    def _solve_tol(self, tol, where) -> float:
        """Resolve a double-precision model action's requested tolerance."""
        return DEFAULT_SOLVE_TOL if tol is None else float(tol)

    def _summary_since(self, mark) -> dict:
        """The convergence summary of the solves recorded since ``mark``
        (a previous ``len(self.solve_records)``): ``solves``,
        ``iterations``, ``true_residual_max``, ``converged`` and
        ``exact`` (see `solve.SolveRecords.summary_since`)."""
        records = self.solve_records
        if isinstance(records, SolveRecords):
            return records.summary_since(mark)
        new = list(records)[mark:]
        return dict(solves=len(new),
                    iterations=int(sum(int(r.iterations) for r in new)),
                    true_residual_max=(max(float(r.true_residual) for r in new)
                                       if new else None),
                    converged=all(r.converged for r in new), exact=True)

    # -- the ridged solve behind every covariance product -----------------
    def _budget(self, maxiter=None) -> int:
        """CG iteration cap of one ridged solve H_lam x = r: the caller's
        ``maxiter`` if given, else the larger of 300 and the fit's own
        ``SceneFitConfig.maxiter`` -- these are the fit's systems, so they
        get at least the budget the fit had.  An explicit ``maxiter`` is
        honoured as given here; the covariance
        actions use a different rule for their nested solves,
        ``photometry._inner_budget`` = max(caller's, the fit's)."""
        if maxiter is not None:
            return int(maxiter)
        cfg_max = getattr(self.config, "maxiter", None)
        return max(300, int(cfg_max) if cfg_max is not None else 0)

    def _ridged_solve(self, rhs, warm_start=None, tol=None, maxiter=None,
                      label="ridged solve"):
        """H_lam x = rhs by Jacobi-preconditioned CG (iteration cap
        `_budget`), checked and recorded (raises `solve.ConvergenceError`
        when the true residual misses ``tol``, unless
        ``config.allow_unconverged``; ``tol`` as in the class docstring).
        At lam = 0 (the exact choice) the solve runs WITHOUT the
        preconditioner and from zero (``warm_start`` is ignored), so that
        it reaches the
        Moore-Penrose solution H^+ rhs of Eqs. "scene-estimator" /
        "joint-scene-solution" for rhs in Range(H).  Returns (x, CGInfo).
        """
        tol = self._solve_tol(tol, label)
        maxiter = self._budget(maxiter)
        if self.lam == 0:
            precond, warm_start = None, None
        else:
            precond = self._precond
        x, info = pcg(self.normal_apply_ridged, self.xp.asarray(rhs),
                      precond=precond, warm_start=warm_start, tol=tol,
                      maxiter=maxiter, xp=self.xp, label=label)
        return x, self._checked(info, label, solution_map=True)

    # -- cached operator surface (used by photometry & cross-epoch) ------
    def normal_apply(self, coeff):
        r"""H coeff: the weighted normal matrix of the construction applied
        to a trial coefficient vector (the paper's h^alpha; no ridge):
        Eq. "static-matrix-free-action", Table 1 action S1 (S2 on a
        JointSceneModel).

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeff    h^\beta, a trial coefficient vector
          returns  (H_\oslash)_{\alpha\beta}h^\beta, without the ridge (Table 1 (tab:actions)
                   action S1; S2 on a JointSceneModel) Eq. 120 (eq:static-matrix-free-action); H of
                   Eq. 28 (eq:gls-normal-equation), H_{\rm J} of Eq. 79 (eq:joint-normal-objects)
        Formula, Eq. 120 (eq:static-matrix-free-action):
          H_{\alpha\beta}h^\beta
            =A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}\bigl(A_{j\beta}h^\beta\bigr),
          (H_{\rm J})_{\alpha\beta}h^\beta=H_{\alpha\beta}h^\beta
            +\sum_{\mathcal{b}\in\mathcal B}B_{\ell\alpha}^*(\mathcal{b})\,
            \mathcal M^{\ell m}(\mathcal{b})\bigl[B_{m\beta}(\mathcal{b})h^\beta\bigr]
        """
        return self._normal.apply(coeff)

    def normal_apply_ridged(self, coeff):
        r"""H_lam coeff = (H + lam I) coeff (Eq. "generic-ridged-action";
        Table 1 action S3, S4 on a JointSceneModel).

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeff    h^\beta, a trial coefficient vector
          returns  (H_{\oslash,\lambda})_{\alpha\beta}h^\beta (Table 1 (tab:actions) action S3; S4
                   on a JointSceneModel) Eq. 119 (eq:generic-ridged-action); H_\lambda of
                   Eq. 30 (eq:static-ridged-normal-matrix), H_{{\rm J},\lambda} of
                   Eq. 81 (eq:joint-ridged-normal-matrix)
        Formula, Eq. 119 (eq:generic-ridged-action):
          (H_{\oslash,\lambda})_{\alpha\beta}h^\beta
            =(H_{\oslash})_{\alpha\beta}h^\beta+\lambda\delta_{\alpha\beta}h^\beta
        """
        return self._normal.apply_ridged(coeff, self.lam)

    def normal_diag(self):
        r"""Exact diagonal of H (device real (side, side)).

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          returns  \operatorname{diag}H_\oslash, from which the Jacobi preconditioner
                   \operatorname{diag}(H_{\oslash,\lambda}) is formed (`solve.jacobi_precond`;
                   H_{\oslash,\lambda} of Eq. 117 (eq:generic-ridged-normal-matrix)) and the
                   relative ridge is scaled (`absolute_ridge`)
        """
        return self._diag

    def q_apply(self, v, k=None, tol=None, maxiter=None):
        r"""Q_{lam,k} v: the regularized solution map applied to v (Eq.
        "solution-map-action", Table 1 action S5, S6 on a
        JointSceneModel), computed exactly as that equation prescribes: the
        fit's own scheme of Eq. "static-refinement-workflow" rerun with v
        in place of rho_oslash -- `solve.ridged_solve` with this model's
        normal operator, Jacobi preconditioner and ridge: round 0 from
        zero, then k rounds, each solved for its increment.  k defaults
        to the model's refinement count; ``tol`` of every round as in the
        class docstring (1e-8); ``maxiter`` per round (default `_budget`).
        Returns (Q v, total CG iterations).

        One map: with v = rho_oslash and the fit's ``tol`` and
        ``maxiter`` this is the fit's computation, so the fit equals
        ``q_apply(rho)`` at any tolerance, not only at a tight one
        (unlike summing the power series term by term, whose later solves
        never correct earlier CG error).  Each refinement increment's
        right-hand side is formed from the preceding round's true
        residual, avoiding an extra application of H per round.

        Q_{lam,k} = H_lam^{-1} sum_{iota<=k} (lam H_lam^{-1})^iota (Eq.
        "regularized-reconstruction"; joint Eq. "joint-solution-map") is
        the map that turns rho into the fit, f-hat = Q rho; the
        reconstruction map is G = Q A^dagger Sigma~^{-1} (Eq.
        "reference-reconstruction-map"), the mean-response map P = Q H
        (Eq. "general-scene-mean"), and the scene covariance at the
        weighting covariance is Q H Q (Eq.
        "matrix-free-background-action", first line).

        Every round is checked and recorded (labels "q_apply round iota"):
        one whose true residual misses ``tol`` raises
        `solve.ConvergenceError` unless ``config.allow_unconverged``.
        At lam = 0 (the exact choice) Q_{0,k} = H^+ (Eqs.
        "scene-estimator" / "joint-scene-solution"): one unpreconditioned
        solve from zero, the refinement rounds (all zero) skipped.  For v
        outside Range(H) -- possible only at lam = 0, when the existence
        condition Null(A) in Null(B) (Null(H_J) in Null(B) on a joint model)
        fails for the exposure behind v -- CG cannot reach H^+ v (the
        null-space part of the residual never shrinks), so that solve
        raises, with an error naming the condition, instead of returning
        an answer, whatever ``config.allow_unconverged`` says (that
        option accepts unconverged solves at a positive ridge only).

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          v        g_\beta, a coefficient vector in place of \rho_\oslash
                   Eq. 122 (eq:solution-map-action)
          k        k, default the fit's Eq. 118 (eq:static-refinement-workflow)
          returns  Q_{\oslash,\lambda,k}^{\alpha\beta}g_\beta (Table 1 (tab:actions) action S5; S6
                   on a JointSceneModel; closed form Eq. 32 (eq:regularized-reconstruction), joint
                   Eq. 83 (eq:joint-solution-map)) and the CG iteration count; applied to
                   H_\oslash h it gives P_\oslash h of Eq. 37 (eq:general-scene-mean) (joint
                   Eq. 89 (eq:joint-scene-mean)).  At ridge 0 it is Q_+g = H^+g
                   Eq. 29 (eq:scene-estimator) (joint H_{\rm J}^+g,
                   Eq. 80 (eq:joint-scene-solution)); H_\oslash x = g is consistent for every
                   g = B^\dagger(\cdot) of a science exposure iff Eq. 26 (eq:null-inclusion) holds
                   (joint: Eq. 107 (eq:joint-exact-cancellation-condition)), and a solve that
                   cannot converge raises ConvergenceError naming that condition
        Formula, Eq. 122 (eq:solution-map-action):
          Q_{\oslash,\lambda,k}^{\alpha\beta}g_\beta
            =\widehat f_{\oslash,\lambda,k}^{\,\alpha}\Bigr|_{\rho_{\oslash}\to g}
        Beyond the paper: the stopping rule (see `solve.ridged_solve`): the
          paper names the CG method but no tolerance.
        """
        tol = self._solve_tol(tol, "q_apply")
        k = self.refine if k is None else int(k)
        maxiter = self._budget(maxiter)
        x, infos = ridged_solve(
            self.normal_apply, self.xp.asarray(v), self.lam,
            precond=None if self.lam == 0 else self._precond, refine=k,
            tol=tol, maxiter=maxiter, xp=self.xp, label="q_apply",
            on_round=lambda info: self._checked(info, info.label, solution_map=True),
            verbose=False)
        return x, int(sum(i.iterations for i in infos))

    def q_apply_many(self, coeffs, k=None, tol=None, maxiter=None):
        r"""Q_{lam,k} applied to a BATCH of coefficient grids ``coeffs``
        (leading axis M): the chain of `q_apply` -- the fit's increment
        form -- run in lockstep through the batched normal application
        (n_trans NUFFTs / stacked FFTs), one `pcg_many` call per round
        (`solve.ridged_solve_many`).

        Per column the iterates are those of a standalone `q_apply` (up to
        the summation order of the batched application), so the result
        matches `q_apply` at the same tolerance; the batched applications
        are what make the Monte-Carlo ensemble cheap.  Every batched round
        is checked and recorded with one record per column (labels
        "q_apply_many round iota"; it raises `solve.ConvergenceError`
        when any column's true residual misses ``tol``, unless
        ``config.allow_unconverged``; at ridge 0 it raises whatever that
        option says, with the existence condition named; ``tol`` as in
        the class docstring); at lam = 0 the solves run unpreconditioned
        from zero and the refinement rounds are skipped, as in `q_apply`.
        Returns (Q coeffs, total iterations), the total summing every
        round's lockstep count.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeffs   a batch of coefficient vectors g_\beta, each in place of \rho_\oslash
                   Eq. 122 (eq:solution-map-action)
          k        k, default the fit's Eq. 118 (eq:static-refinement-workflow)
          returns  Q_{\oslash,\lambda,k}^{\alpha\beta}g_\beta for every column
                   (Table 1 (tab:actions) action S5; S6 on a JointSceneModel) and the total CG
                   iterations; at ridge 0 as in `q_apply`
        Formula, Eq. 122 (eq:solution-map-action):
          Q_{\oslash,\lambda,k}^{\alpha\beta}g_\beta
            =\widehat f_{\oslash,\lambda,k}^{\,\alpha}\Bigr|_{\rho_{\oslash}\to g}
        Beyond the paper: the stopping rule (see `solve.ridged_solve`): the
          paper names the CG method but no tolerance.
        """
        tol = self._solve_tol(tol, "q_apply_many")
        k = self.refine if k is None else int(k)
        maxiter = self._budget(maxiter)
        x, infos = ridged_solve_many(
            self._normal.apply_many, self.xp.asarray(coeffs), self.lam,
            precond=None if self.lam == 0 else self._precond, refine=k,
            tol=tol, maxiter=maxiter, xp=self.xp, label="q_apply_many",
            on_round=lambda info: self._checked(info, info.label, solution_map=True))
        return x, int(sum(i.iterations for i in infos))

    def device_coefficients(self):
        self.require_fitted_scene("device_coefficients")
        return self.xp.asarray(self.coefficients)

    def residual_filter(self, coeff, k=None, tol=None, maxiter=None):
        r"""The residual filter delta - P = (lam H_lam^{-1})^(k+1)
        applied to ``coeff``: the part of a trial scene that the
        regularized fit fails to reproduce, before rendering -- the
        factor (delta - P) of the residual static-scene response
        C = V B (delta - P) of Eq. "gls-residual-operator" (joint
        counterpart C_J, Eq. "joint-residual-operator"), and minus the
        conditional-mean reconstruction error of Eq. "gls-mean-error"
        for a scene equal to ``coeff``.  On an eigenmode of sensitivity
        s_r it acts by [lam/(s_r+lam)]^(k+1), the complement of the
        shrinkage factor phi_{lam,k,r} of Eq.
        "regularized-shrinkage-factor".  (The paper gives the filter
        itself no symbol.)

        At lam = 0 (the exact choice, P_+ = H^+ H, Sec. 3.6) the filter
        is delta - P_+ = I - H^+ H, the projector onto Null(H) and the
        lam -> 0+ limit of the chain, whatever k: the chain itself would
        return the zero map there, so it is replaced by the projector
        (`_null_space_projection`).  Every solve is checked and recorded;
        ``tol`` as in the class docstring.

        Paper
        -----
        Sec. 5.6 (sec:computable-photometry), Photometry: the static-scene bias of
          Eq. 153 (eq:computable-flux-bias).
          coeff    a static scene f^\beta (the fitted \widehat{f}_\oslash for the workflow's bias
                   image; a unit point source \vartheta^\beta(\bm{x}) of Eq. 10 (eq:scenespace) for
                   the bias cap)
          k        k, default the fit's
          returns  (\delta^\alpha{}_\beta-P^\alpha{}_\beta)f^\beta=-\mathcal{E}^\alpha(f), minus
                   the conditional-mean reconstruction error Eq. 38 (eq:gls-mean-error) (joint
                   Eq. 90 (eq:joint-scene-error)): the factor of the residual static-scene response
                   C = VB(\delta - P) Eq. 41 (eq:gls-residual-operator) (joint
                   Eq. 91 (eq:joint-residual-operator)); on an eigenmode of H_\oslash with s_r > 0
                   it acts by 1 - \phi_{\lambda,k,r} of Eq. 68 (eq:regularized-shrinkage-factor)
        Formula, Eq. 38 (eq:gls-mean-error):
          \mathcal E^\alpha(f):=\mathbb E[\widehat f^\alpha\mid f]-f^\alpha
            =\left(P^\alpha{}_{\beta}-\delta^\alpha{}_{\beta}\right)f^\beta
        Differs from the paper: the route, not the quantity.  Sec. 5.6 (sec:computable-photometry)
          evaluates this error, on the way to \mu^\bullet_\oslash(f) of
          Eq. 153 (eq:computable-flux-bias), as Q_{\oslash,\lambda,k}(H_\oslash f) - f (the
          H_\oslash action of Eq. 120 (eq:static-matrix-free-action), then the Q action of
          Eq. 122 (eq:solution-map-action)); the code applies the identical closed form
          \delta - P_\oslash = (\lambda H_{\oslash,\lambda}^{-1})^{k+1}, k + 1 ridged solves,
          because the printed difference of two O(|f|) vectors cancels at a loose CG tolerance
          (relative error about tol |f| / |E(f)|).  At ridge 0 the closed form is the
          zero map, so the exact choice's \delta - P_+ = I - H^+H, the projector onto
          \operatorname{Null}(H) of Sec. 3.6 (sec:exact-and-regularized-bias), is applied instead.
        """
        tol = self._solve_tol(tol, "residual_filter")
        k = self.refine if k is None else int(k)
        xp = self.xp
        if self.lam == 0:
            return self._null_space_projection(coeff, tol=tol, maxiter=maxiter)
        out = xp.asarray(coeff)
        den = self._diag + self.lam
        # the guard keeps the out-of-band 0/0 of the Jacobi estimate at zero
        theta_jacobi = xp.where(den > 0, self.lam / xp.where(den > 0, den, 1.0), 0.0)
        for step in range(k + 1):
            # each step is theta = lam H_lam^{-1}; use its Jacobi estimate
            # initially, then warm-start from the previous refinement result
            out, _ = self._ridged_solve(self.lam * out,
                                        warm_start=out if step else theta_jacobi * out,
                                        tol=tol, maxiter=maxiter,
                                        label=f"residual_filter step {step}")
        return out

    def residual_filter_many(self, coeffs, k=None, tol=None, maxiter=None):
        r"""The residual filter delta - P applied to a BATCH of
        coefficient grids ``coeffs`` (leading axis M), in lockstep
        through the batched normal application -- the `residual_filter`
        chain run in lockstep on a batch, used to propagate batches of
        right-hand sides (such as the noise draws of a `NoiseEnsemble`
        or multi-column solves). Returns (filtered coeffs, total
        iterations). At lam = 0 each grid gets
        the null-space projection of `residual_filter`.  Every solve is
        checked and recorded, per column; ``tol`` as in
        the class docstring.

        Paper
        -----
        Sec. 5.6 (sec:computable-photometry), Photometry: the static-scene bias of
          Eq. 153 (eq:computable-flux-bias).
          coeffs   a batch of static scenes f^\beta (leading axis)
          k        k, default the fit's
          returns  (\delta - P_\oslash)f for every column, minus the error of
                   Eq. 38 (eq:gls-mean-error) (joint Eq. 90 (eq:joint-scene-error)) and the factor
                   of C in Eq. 41 (eq:gls-residual-operator) (joint
                   Eq. 91 (eq:joint-residual-operator)), and the total CG iterations
        Differs from the paper: the route, not the quantity, as in `residual_filter`: the closed
          form (\lambda H_{\oslash,\lambda}^{-1})^{k+1} in place of the printed
          Q_{\oslash,\lambda,k}(H_\oslash f) - f, which cancels at a loose CG tolerance;
          at ridge 0 the projector I - H^+H.
        """
        tol = self._solve_tol(tol, "residual_filter_many")
        k = self.refine if k is None else int(k)
        maxiter = self._budget(maxiter)
        xp = self.xp
        if self.lam == 0:
            batch = xp.asarray(coeffs)
            out, iters = [], 0
            for c in batch:
                y, it = self._null_space_projection(c, tol=tol, maxiter=maxiter,
                                                    return_iterations=True)
                out.append(y)
                iters += it
            return xp.stack(out), iters

        def apply_ridged_many(batch):
            return self._normal.apply_many(batch) + self.lam * batch

        out = xp.asarray(coeffs)
        den = self._diag + self.lam
        theta_jacobi = xp.where(den > 0, self.lam / xp.where(den > 0, den, 1.0), 0.0)
        iters = 0
        for step in range(k + 1):
            label = f"residual_filter_many step {step}"
            out, info = pcg_many(apply_ridged_many, self.lam * out,
                                 precond=self._precond,
                                 warm_start=out if step else theta_jacobi * out,
                                 tol=tol, maxiter=maxiter, xp=xp, label=label)
            self._checked(info, label)
            iters += info.iterations
        return out, iters

    def _null_space_projection(self, coeff, tol=None, maxiter=None,
                               return_iterations=False):
        """(I - H^+ H) coeff: the exact choice's delta - P_+ (Sec. 3.6,
        P_+ = H^+ H; H_J on a JointSceneModel), the projector onto Null(H).
        H^+ H coeff is the minimum-norm solution of the consistent system
        H x = H coeff, which UNPRECONDITIONED CG from zero reaches (its
        iterates stay in the range of H; a preconditioner would select a
        different solution, see `solve.pcg`).  Checked and recorded;
        ``tol`` as in the class docstring."""
        tol = self._solve_tol(tol, "null-space projection")
        xp = self.xp
        c = xp.asarray(coeff)
        label = "null-space projection"
        x, info = pcg(self.normal_apply, self.normal_apply(c), precond=None,
                      warm_start=None, tol=tol, maxiter=self._budget(maxiter),
                      xp=xp, label=label)
        self._checked(info, label)
        if return_iterations:
            return c - x, info.iterations
        return c - x


    def point_source_residual(self, science, positions, k=None,
                              tol=None, maxiter=None, transform=None, *,
                              return_convergence=False, batch=None):
        r"""Per-position point-source residual ratios of the difference
        image -- the ratio inside the bias cap of paper Sec. 6.3, Eq.
        "psc-definition":

            ratio(x) = || V B (delta - P) vartheta(x) ||_2
                       / || V B vartheta(x) ||_2,

        with vartheta(x) the paper's unit-point-source coefficient
        vector (Eq. "scenespace"; `ModeSet.point_source`), C =
        V B (delta - P) the residual static-scene response of Eq.
        "gls-residual-operator", and V the adopted science-side
        transformation of this product, passed as ``transform`` -- the
        paper's definition and the only one the package evaluates: the
        residual a unit point source at x leaves in the DELIVERED
        difference image as a fraction of its own delivered amplitude.
        V acts on the valid science pixels (Sec. 2 excludes flagged pixels
        from the pixel vectors), as in the delivered difference of Eq.
        "delivered-difference" (V applied to the native difference D|_I,
        the difference at V = I): both
        renderings are restricted to the valid pixels (weight > 0) before
        ``transform.apply``, which changes nothing for the scene-independent
        whitening (it zeroes flagged pixels itself) and makes the identity
        transform of mode 2 the paper's V = I over the valid pixels.  The
        maximum over the
        sampled positions is the bias cap R-script_oslash of Eq.
        "psc-definition" (oslash omitted here, J on a JointSceneModel).
        At ridge = 0 the residual filter is the projector I - H^+ H of
        the exact choice (see `residual_filter`), so the ratio vanishes
        at every position exactly when the existence condition
        Null(A) subset Null(B) holds.  The ratio is the limiting case of
        the whole static-scene flux concentrated into a point source
        (Sec. 6.3); it measures amplitude leakage, not a signed flux
        fraction.  Scene independent: computable from the responses, the
        reconstruction and the adopted whitening alone.

        ``transform`` is required: the ratio is defined only for the
        delivered difference (pass `IdentityTransform` to declare V = I).

        On a `JointSceneModel` the filter acts with H_J (the joint
        residual response C_J of Eq. "joint-residual-operator", with
        V_J-bullet); the ratio, its sweep
        (`worst_point_source_residual`) and its reading are otherwise
        identical for the two constructions, as Sec. 6.3 defines them.
        Near coincidence with the transient the joint filter can leave
        a larger residual than far from it -- the template-deflated
        science pixels constrain a coincident static source least --
        and `residual_vs_separation` displays that curve when wanted.

        science   : ScienceExposure or ResponseOperator whose response
                    renders the residual; its valid pixels are those of
                    positive weight (a ResponseOperator's ``weights``, a
                    ScienceExposure's noise mask; an unweighted operator
                    has every pixel valid).
        positions : (Npos, 2) or (2,) plane positions of the unit
                    point source.
        k         : refinement count (default: this model's config).
        tol       : CG tolerance of every residual-filter solve (default
                    1e-8 in double precision; see the class docstring).
        transform : the adopted science-side transformation of this
                    exposure: the frozen scene-independent whitening
                    V-bullet (`WhiteningTransform`, mode 1) or the identity
                    transform of mode 2 (V = I declared,
                    `whitening.IdentityTransform`); any object whose
                    ``apply`` maps a flat host vector of the exposure's
                    pixel count to the delivered frame (the ratio uses V
                    only, never its adjoint).  None raises ValueError.
        return_convergence : False (default): return the ratios alone.
                    True: return (ratios, convergence), ``convergence``
                    the summary of the solves behind them (``solves``,
                    ``iterations``, ``true_residual_max``, ``converged``,
                    ``exact``; `solve.SolveRecords.summary_since`), so
                    that a ratio computed under
                    ``SceneFitConfig.allow_unconverged=True`` carries
                    ``converged=False`` and its worst true residual.

        Norms use scaled sums of squares, with no small-response floor.
        Zero direct response, invalid patterns or an unrepresentable ratio
        raise ResidualRatioError, preserving the sampled domain. When
        convergence is requested, its response_norms field records both
        per-position norms and the denominator range; stable arithmetic does
        not establish that the underlying solves were accurate.

        Cost per position: (k+1) ridged solves + 2 science renderings
        + 2 whitening applications.  Returns a (Npos,) float array of
        ratios (and the convergence summary, see above).

        Paper
        -----
        Sec. 6.3 (sec:bias-cap), A Bias Cap for the Difference Image.
          science    the science response B_{\ell\alpha} of exposure b Eq. 12 (eq:row), on its
                     valid pixels (Sec. 2 (sec:model) excludes flagged pixels)
          positions  \bm{x} \in \mathcal{T}_L, where the unit point source \vartheta^\alpha(\bm{x})
                     of Eq. 10 (eq:scenespace) sits
          transform  V = \mathcal{V}^\bullet_\oslash, the adopted whitening (mode 1), or the
                     identity transform (mode 2, V = I declared)
          returns    the ratio inside the maximum of Eq. 157 (eq:psc-definition) at each position,
                     with C_\oslash of Eq. 41 (eq:gls-residual-operator) (joint
                     Eq. 91 (eq:joint-residual-operator)) at V = \mathcal{V}^\bullet_\oslash; its
                     factor \delta - P_\oslash is `residual_filter`.  At ridge 0 the ratio vanishes
                     at every position exactly when Eq. 26 (eq:null-inclusion) holds (joint
                     Eq. 107 (eq:joint-exact-cancellation-condition))
        Formula, Eq. 157 (eq:psc-definition):
          \mathcal R_{\oslash}:=\max_{\bm x\in\mathcal T_L}
            \frac{\bigl\|(C_{\oslash})_{p\alpha}\vartheta^\alpha(\bm x)\bigr\|_2}
            {\bigl\|(\mathcal V^\bullet_{\oslash})_p{}^\ell B_{\ell\alpha}
            \vartheta^\alpha(\bm x)\bigr\|_2}
        Beyond the paper: mode 2 (the identity transform, V = I declared: the native difference is
          then the delivered one; an implementation option the paper does not advertise) evaluates
          the same ratio with V = I.
        """
        from .operators import ResponseOperator

        _require_transform(transform, "point_source_residual")
        tol = self._solve_tol(tol, "point_source_residual")
        mark = len(self.solve_records)
        xp = self.xp
        k = self.refine if k is None else int(k)
        if isinstance(science, ResponseOperator):
            sci_op = science
        else:
            # the same transform settings as the B of the delivered
            # difference (`difference.subtract`)
            sci_op = ResponseOperator.from_config(
                self.modes, science.geometry, science.transfer, self.config, xp=xp)
        pos = np.atleast_2d(np.asarray(positions, float))
        out = np.empty(pos.shape[0])
        valid = _valid_science_pixels(science, sci_op)

        if pos.shape[1:] != (2,) or not np.all(np.isfinite(pos)):
            raise ValueError("positions must be finite plane coordinates with shape (N, 2)")
        numerator = np.empty(len(pos))
        denominator = np.empty(len(pos))
        batch_size = 1 if batch is None else batch
        if (isinstance(batch_size, (bool, np.bool_))
                or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError('batch must be a positive integer or None')

        def norm_v(vec):
            # Invalid pixels are absent from the pixel vector, even if their
            # stored samples are non-finite. V is the same frozen map for both
            # patterns; its output may mix valid input pixels.
            h = np.asarray(_to_host(vec)).ravel()
            h = np.where(valid, h, 0.0)
            if not np.all(np.isfinite(h)):
                raise ValueError("non-finite native response on valid pixels")
            return _stable_response_norm(np.asarray(transform.apply(h.real.astype(float)), float))

        for i, x in enumerate(pos):
            denom = num = None
            try:
                if batch_size == 1:
                    vartheta = xp.asarray(self.modes.point_source(x))
                    direct = sci_op.apply(vartheta)
                    denom = norm_v(direct)
                    resid = sci_op.apply(self.residual_filter(
                        vartheta, k=k, tol=tol, maxiter=maxiter))
                else:
                    if i % batch_size == 0:
                        coeffs = xp.stack([xp.asarray(self.modes.point_source(p))
                                           for p in pos[i:i+batch_size]])
                        direct_batch = sci_op.apply_many(coeffs)
                        filtered, _ = self.residual_filter_many(
                            coeffs, k=k, tol=tol, maxiter=maxiter
                        )
                        residual_batch = sci_op.apply_many(filtered)
                    direct, resid = direct_batch[i % batch_size], residual_batch[i % batch_size]
                if denom is None:
                    denom = norm_v(direct)
                num = norm_v(resid)
                if denom == 0:
                    raise ValueError(
                        "zero delivered direct response; the relative ratio is undefined")
                ratio = num / denom
                if not np.isfinite(ratio) or (num > 0 and ratio == 0):
                    raise ValueError("the residual ratio is not representable as a finite float")
            except ValueError as exc:
                record = dict(position=x.tolist(), transform=transform_name(transform),
                              numerator_norm=num, denominator_norm=denom,
                              valid_pixels=int(np.count_nonzero(valid)), tol=float(tol),
                              reason=str(exc), completed_positions=int(i))
                raise ResidualRatioError(record) from exc
            numerator[i], denominator[i], out[i] = num, denom, ratio
        norms = dict(positions=pos.tolist(), numerator=numerator.tolist(),
                     denominator=denominator.tolist(),
                     denominator_min=(float(denominator.min()) if len(pos) else None),
                     denominator_max=(float(denominator.max()) if len(pos) else None),
                     valid_pixels=int(np.count_nonzero(valid)),
                     transform=transform_name(transform))
        if return_convergence:
            convergence = self._summary_since(mark)
            convergence["response_norms"] = norms
            convergence["batch_size"] = int(batch_size)
            return out, convergence
        return out

    def worst_point_source_residual(self, science, n_field=3,
                                    n_sub=None, margin=None, k=None,
                                    tol=None, maxiter=None, transform=None, *,
                                    return_convergence=False):
        r"""The bias cap R-script_oslash of paper Sec. 6.3 (Eq.
        "psc-definition"): the maximum of `point_source_residual` over
        positions across the tile T_L that the science exposure covers --
        "estimated from sampled positions in practice".  The sweep rule is
        this package's: the residual is
        band limited in the source position, so a sub-pixel grid finer
        than 1/(2 nu_c) samples it without aliasing, and in practice
        the sub-pixel phase dominates, so a sub-pixel sweep repeated at
        field points spread over the whole tile suffices.  The maximum
        over the sampled positions is a LOWER bound on the maximum over
        the continuous covered part of the tile (no peak interpolation is
        done); the demonstration sections read their sampled values the
        same way (moving text).

        Coverage.  The maximum runs over the sweep positions the science
        exposure covers: a position x counts when the inverse map of the
        science geometry, u = Gamma_b^{-1}(x) (``geometry.mapping.inverse``),
        lies within 0.5
        detector pixel in max-norm of the centre of a valid science pixel
        (weight > 0, the pixels the ratio is formed on), i.e. when x lies on
        the exact footprint of a valid pixel, rotated or distorted -- the
        test the workflow's ``_validation_center`` applies to the adopted
        position.  Why: where the science exposure has no valid pixel, the
        ratio compares two far response tails and can exceed the cap on the
        footprint by orders of magnitude.  The ratio is evaluated only at
        the covered positions.  A position whose inverse map fails (raises
        ValueError, as a Newton inverse that does not converge far outside
        a distorted map's domain does, or returns a non-finite point) is
        not covered, is recorded separately and is counted in one WARNING
        per sweep.  A sweep with no covered position raises ValueError,
        before any solve.  ``margin``
        still only shapes the sweep region: a rectangular margin cannot
        establish coverage for a rotated footprint, so coverage is checked
        here whatever the margin.

        The field points: per axis the
        n midpoints of n equal cells of [margin, L - margin], i.e.
        margin + (j + 1/2)(L - 2 margin)/n, j = 0 .. n-1; with the default
        margin 0 they cover the whole tile as Eq. "psc-definition" takes
        its maximum over T_L, and a single field point sits at the tile
        centre L/2.

        n_field : field points per axis, an int or an (nx, ny) pair
                  (default 3, i.e. 3 x 3).
        n_sub   : sub-pixel phases per axis at each field point
                  (default ceil(2 nu_c) + 1, which keeps the sweep
                  spacing 1/n_sub below the resolution bound
                  1/(2 nu_c)); the phases are field point + j / n_sub.
        margin  : optional margin in pixels kept from the tile edge
                  (default 0, the whole tile).  It only shapes the sweep
                  region; positions the science exposure does not cover
                  are left out whatever the margin (see Coverage).
        transform : the adopted science-side transformation, required as
                  in `point_source_residual` (the cap is
                  Eq. "psc-definition" with the transformation of the
                  delivered difference, Sec. 6.3; None raises ValueError):
                  the frozen scene-independent whitening V-bullet (mode 1)
                  or the identity transform of mode 2, whose cap is then
                  Eq. "psc-definition" at V = I.  Its name is recorded
                  (``transform_name``: ``transform.name`` when it has one,
                  "scene-independent-whitening" or "identity", else its
                  class name).
        tol     : as in `point_source_residual`.
        return_convergence : True appends the convergence summary of the
                  sweep's solves to the return (as in
                  `point_source_residual`).

        Deterministic and data independent: computable from the
        observing plan, the instrument model and the frozen whitening
        alone, before any pixel value of the science exposure is used (the
        coverage reads the science geometry and its valid-pixel mask only).
        The same sweep serves both constructions,
        as Sec. 6.3 defines the cap for both (on a `JointSceneModel`
        the ratios are those of the joint residual response C_J); the
        curve against separation stays available as
        `residual_vs_separation`.

        Returns a `BiasCapSweep`: the tuple (ratio, x_worst, positions,
        ratios) -- the cap, the worst position, and the covered sweep
        positions with their ratios -- or, with ``return_convergence=True``,
        (ratio, x_worst, positions, ratios, convergence); it unpacks as
        before and also records ``transform_name``, ``n_field``, ``n_sub``,
        ``margin``, the sampled ``region`` and the coverage:
        ``n_sweep_points``, ``n_covered``, ``uncovered_positions`` (every
        left-out position), ``n_inverse_failed`` with
        ``inverse_failed_positions`` (the left-out positions whose inverse
        map failed) and ``coverage_rule``.
        Cost: one inverse map per sweep position, then, at each covered
        position of the (nx n_sub)(ny n_sub), (k+1) ridged solves +
        2 renderings + 2 transform applications.

        Paper
        -----
        Sec. 6.3 (sec:bias-cap), A Bias Cap for the Difference Image.
          science    the science response B_{\ell\alpha} of exposure b Eq. 12 (eq:row)
          n_field, n_sub, margin
                     the sampled positions \bm{x} \in \mathcal{T}_L: field points over the tile,
                     sub-pixel phases at each
          transform  V = \mathcal{V}^\bullet_\oslash, the adopted whitening (mode 1), or the
                     identity transform (mode 2, V = I declared)
          returns    \mathcal{R}_\oslash as the maximum over the sampled positions the science
                     exposure covers (a lower bound on the maximum over the continuous covered
                     part of the tile), its position and the per-position ratios
                     Eq. 157 (eq:psc-definition)
        Formula, Eq. 157 (eq:psc-definition):
          \mathcal R_{\oslash}:=\max_{\bm x\in\mathcal T_L}
            \frac{\bigl\|(C_{\oslash})_{p\alpha}\vartheta^\alpha(\bm x)\bigr\|_2}
            {\bigl\|(\mathcal V^\bullet_{\oslash})_p{}^\ell B_{\ell\alpha}
            \vartheta^\alpha(\bm x)\bigr\|_2}
        Beyond the paper: the sampling rule (n_field midpoints per axis over [margin, L - margin],
          n_sub = ceil(2 nu_c) + 1 sub-pixel phases per axis; the paper says only that the cap is
          estimated from sampled positions in practice); the coverage rule (the
          maximum runs over the sampled positions on the valid science pixels, where Eq. 157
          writes it over \mathcal{T}_L); and mode 2, which takes the same maximum at V = I.
        """
        _require_transform(transform, "worst_point_source_residual")
        tol = self._solve_tol(tol, "worst_point_source_residual")
        mark = len(self.solve_records)
        L = float(self.modes.L)
        cutoff = float(self.modes.cutoff)
        if n_sub is None:
            n_sub = int(np.ceil(2.0 * cutoff)) + 1
        margin = 0.0 if margin is None else float(margin)
        if not 0.0 <= margin < L / 2.0:
            raise ValueError(f"margin must lie in [0, L/2) = [0, {L / 2.0:g}), got {margin:g}")
        nf = np.atleast_1d(np.asarray(n_field, int))
        if nf.size == 1:
            nf = np.repeat(nf, 2)
        if nf.size != 2 or np.any(nf < 1):
            raise ValueError("n_field must be a positive int or an "
                             "(nx, ny) pair of positive ints")
        sub = np.arange(int(n_sub)) / float(n_sub)
        span = L - 2.0 * margin
        axes = []
        for n in nf:
            field = margin + (np.arange(int(n)) + 0.5) * span / float(n)
            axes.append((field[:, None] + sub[None, :]).ravel())
        sweep_points = np.stack(
            [g.ravel() for g in np.meshgrid(axes[0], axes[1],
                                            indexing="xy")], axis=1)
        # the maximum runs over the sweep positions the science exposure
        # covers, and no solve is spent on the others
        covered, failed, n_valid = _sweep_coverage(science, sweep_points)
        n_failed = int(np.count_nonzero(failed))
        if n_failed:
            logger.warning("bias-cap sweep: the inverse map of the science geometry failed at "
                           "%d of %d sweep positions; they count as not covered "
                           "(BiasCapSweep.inverse_failed_positions)", n_failed,
                           len(sweep_points))
        if not np.any(covered):
            raise ValueError(
                f"worst_point_source_residual: none of the {len(sweep_points)} sweep positions "
                f"over [{margin:g}, {L - margin:g}]^2 lies on the science exposure's valid "
                f"pixels ({n_valid} valid pixels; the inverse map failed at {n_failed} "
                "positions); the bias cap runs over the positions the science exposure covers: "
                "add field points (n_field) or check the science geometry")
        positions = sweep_points[covered]
        ratios, detail = self.point_source_residual(
            science, positions, k=k, tol=tol, maxiter=maxiter,
            transform=transform, return_convergence=True)
        i = int(np.argmax(ratios))
        name = transform_name(transform)
        logger.info("bias cap (worst point-source residual ratio, transform %s): "
                    "%.3e at plane position (%.2f, %.2f) over the %d of %d sweep "
                    "positions the science exposure covers, across [%.2f, %.2f]^2 "
                    "of the tile", name, ratios[i], positions[i, 0], positions[i, 1],
                    len(ratios), len(sweep_points), margin, L - margin)
        items = [float(ratios[i]), positions[i], positions, ratios]
        if return_convergence:
            convergence = self._summary_since(mark)
            convergence["response_norms"] = detail["response_norms"]
            items.append(convergence)
        return BiasCapSweep(items, response_norms=detail["response_norms"], transform_name=name,
                            n_field=(int(nf[0]), int(nf[1])), n_sub=int(n_sub),
                            margin=margin, region=((margin, L - margin),
                                                   (margin, L - margin)),
                            n_sweep_points=len(sweep_points), n_covered=len(positions),
                            uncovered_positions=sweep_points[~covered],
                            n_inverse_failed=n_failed,
                            inverse_failed_positions=sweep_points[failed],
                            coverage_rule=_SWEEP_COVERAGE_RULE)

    def residual_vs_separation(self, science, x_adopted, separations,
                               n_angle=8, k=None, tol=None,
                               maxiter=None, transform=None, *,
                               return_convergence=False):
        r"""A diagnostic curve beyond the paper: the per-position ratio
        of Eq. "psc-definition" as a function of the separation between
        the point source and the transient at ``x_adopted`` (the
        paper's x-check_{*,b}).  For each separation, ``n_angle``
        positions on the circle of that radius around ``x_adopted`` are
        evaluated; the worst and the mean over angles are returned.

        The reported scalar for either construction is the sweep
        maximum of `worst_point_source_residual`; this curve is the
        optional look at how a `JointSceneModel` behaves near
        coincidence (the joint rescue at moderate separations and its
        boundary at the transient; joint residual response C_J of Eq.
        "joint-residual-operator").  On a reference-only model it is
        flat up to field variation.  ``transform`` (the adopted
        science-side transformation) is required, as for
        `point_source_residual`; ``tol`` as there.

        Returns (separations, worst, mean): three (Nsep,) arrays; with
        ``return_convergence=True``, (separations, worst, mean,
        convergence), the convergence summary of the solves behind the
        curve (as in `point_source_residual`).

        Paper
        -----
        Sec. 6.3 (sec:bias-cap), A Bias Cap for the Difference Image.
          x_adopted  \check{\bm{x}}_{\star,b}, the adopted transient position
                     Eq. 15 (eq:joint-adopted-template)
          transform  V = \mathcal{V}^\bullet_\oslash, the adopted whitening (mode 1), or the
                     identity transform (mode 2, V = I declared)
          returns    the worst and the mean over angle of the ratio of Eq. 157 (eq:psc-definition)
                     on circles around \check{\bm{x}}_{\star,b} (on a JointSceneModel with
                     C_{\rm J} of Eq. 91 (eq:joint-residual-operator))
        Beyond the paper: the curve against separation itself: the paper takes only the maximum
          over the tile.
        """
        _require_transform(transform, "residual_vs_separation")
        tol = self._solve_tol(tol, "residual_vs_separation")
        mark = len(self.solve_records)
        x_adopted = np.asarray(x_adopted, float)
        seps = np.atleast_1d(np.asarray(separations, float))
        ang = 2.0 * np.pi * np.arange(int(n_angle)) / float(n_angle)
        worst = np.empty(seps.size)
        mean = np.empty(seps.size)
        norm_records = []
        for i, s0 in enumerate(seps):
            ring = x_adopted[None, :] + s0 * np.stack(
                [np.cos(ang), np.sin(ang)], axis=1)
            r, detail = self.point_source_residual(
                science, ring, k=k, tol=tol, maxiter=maxiter,
                transform=transform, return_convergence=True)
            norm_records.append(detail["response_norms"])
            worst[i] = float(np.max(r))
            mean[i] = float(np.mean(r))
        if return_convergence:
            convergence = self._summary_since(mark)
            convergence["response_norms"] = norm_records
            return seps, worst, mean, convergence
        return seps, worst, mean


class ResidualRatioError(ValueError):
    """An undefined bias-cap sample, with checkpoint-ready failure context."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(
            "point-source residual ratio at " + str(diagnostics["position"])
            + " under " + diagnostics["transform"] + ": " + diagnostics["reason"]
            + f" (numerator norm={diagnostics['numerator_norm']}, "
            + f"denominator norm={diagnostics['denominator_norm']})"
        )


def _stable_response_norm(values):
    """Euclidean norm without squaring tiny/large unscaled samples.

    No response floor is applied. Every positive representable norm remains
    eligible; invalid patterns and unrepresentable norms fail explicitly.
    """
    values = np.asarray(values, float).ravel()
    if not np.all(np.isfinite(values)):
        raise ValueError("non-finite delivered response")
    scale = float(np.max(np.abs(values), initial=0.0))
    if scale == 0:
        return 0.0
    norm = scale * float(np.sqrt(np.sum((values / scale) ** 2)))
    if not np.isfinite(norm):
        raise ValueError("delivered response norm is not finite")
    return norm


def _to_host(arr):
    return arr.get() if hasattr(arr, "get") else arr


class BiasCapSweep(tuple):
    r"""What `SceneModel.worst_point_source_residual` returns: the tuple
    (ratio, x_worst, positions, ratios) -- with the convergence summary as
    a fifth element when it was requested -- which unpacks as a tuple
    and also records how the sweep was made:

    transform_name : the adopted science-side transformation,
                     "scene-independent-whitening" (mode 1) or "identity"
                     (mode 2, V = I declared); see `transform_name`.
    n_field, n_sub : field points per axis (nx, ny) and sub-pixel phases
                     per axis.
    margin, region : the margin kept from the tile edge and the sampled
                     square ((x0, x1), (y0, y1)) of plane positions.

    response_norms : per-position numerator/denominator norms and the
                     denominator range, measured under the adopted transform.

    Coverage: the tuple's ``positions`` and ``ratios`` hold only the
    sweep positions the science exposure covers, the only ones where the
    ratio was evaluated.

    n_sweep_points : the number of positions of the sweep grid.
    n_covered      : how many of them the science exposure covers
                     (= len(positions)).
    uncovered_positions
                   : (n_sweep_points - n_covered, 2) every left-out
                     position, those of ``inverse_failed_positions``
                     included.
    n_inverse_failed, inverse_failed_positions
                   : the left-out positions where the inverse map of the
                     science geometry failed (raised ValueError or returned
                     a non-finite point), and their number.
    coverage_rule  : the coverage test, in words.

    ``ratio``, ``x_worst``, ``positions``, ``ratios`` and ``convergence``
    (None when not requested) read the elements by name.

    Paper
    -----
    Sec. 6.3 (sec:bias-cap), A Bias Cap for the Difference Image.
      ratio           \mathcal{R}_\oslash, the maximum over the sampled positions the science
                      exposure covers   Eq. 157 (eq:psc-definition)
      x_worst         the sampled \bm{x} \in \mathcal{T}_L where it is reached
      ratios          the ratio of Eq. 157 (eq:psc-definition) at each covered sampled position
                      (``positions``)
      transform_name  the adopted V: scene-independent-whitening (\mathcal{V}^\bullet_\oslash,
                      mode 1) or identity (V = I declared, mode 2, beyond the paper)
    Beyond the paper: the coverage record; Eq. 157 writes the maximum over
      \mathcal{T}_L.
    """

    def __new__(cls, items=(), *, transform_name=None, n_field=None, n_sub=None,
                margin=None, region=None, response_norms=None, n_sweep_points=None,
                n_covered=None, uncovered_positions=None, n_inverse_failed=None,
                inverse_failed_positions=None, coverage_rule=None):
        self = super().__new__(cls, items)
        self.transform_name = transform_name
        self.n_field = n_field
        self.n_sub = n_sub
        self.margin = margin
        self.region = region
        self.response_norms = response_norms
        self.n_sweep_points = n_sweep_points
        self.n_covered = n_covered
        self.uncovered_positions = uncovered_positions
        self.n_inverse_failed = n_inverse_failed
        self.inverse_failed_positions = inverse_failed_positions
        self.coverage_rule = coverage_rule
        return self

    ratio = property(lambda self: self[0], doc="the bias cap: the sweep maximum")
    x_worst = property(lambda self: self[1], doc="the plane position of the maximum")
    positions = property(lambda self: self[2], doc="(Npos, 2) sampled plane positions")
    ratios = property(lambda self: self[3], doc="(Npos,) ratios of Eq. psc-definition")
    convergence = property(lambda self: self[4] if len(self) > 4 else None,
                           doc="the convergence summary of the sweep's solves, "
                               "when requested")


def transform_name(transform) -> str:
    """The recorded name of an adopted science-side transformation:
    ``transform.name`` when it has one (``WhiteningTransform.name =
    "scene-independent-whitening"``, ``IdentityTransform.name =
    "identity"``, the two modes of the workflow), else the class name."""
    return str(getattr(transform, "name", None) or type(transform).__name__)


def _valid_science_pixels(science, sci_op) -> np.ndarray:
    """Flat host mask of the valid science pixels (weight > 0), the pixels
    the delivered difference is formed on (Sec. 2 excludes flagged pixels
    from the pixel vectors; the |_I of D|_I in Eq. "delivered-difference"
    means V = I, not this set).  A ResponseOperator
    (or a DifferenceResult, through its weighted science operator) gives
    its weights, which are zero on masked pixels; a ScienceExposure its
    noise weights; an unweighted operator has every pixel valid."""
    if isinstance(science, ResponseOperator):
        w = science.weights
    elif hasattr(science, "science_operator"):          # a DifferenceResult
        w = science.science_operator.weights
    elif getattr(science, "noise", None) is not None:   # a ScienceExposure
        w = science.noise.weights(sci_op.nsamp)
    else:
        w = sci_op.weights
    valid = np.asarray(_to_host(w), float).ravel() > 0
    if valid.shape != (sci_op.nsamp,):
        raise ValueError(f"the science weights have {valid.size} entries, the "
                         f"exposure has {sci_op.nsamp} pixels")
    return valid


#: The coverage rule of the bias-cap sweep, as `BiasCapSweep.coverage_rule`
#: records it.
_SWEEP_COVERAGE_RULE = (
    "covered when the inverse map of the science geometry puts the position within "
    "0.5 detector pixel (max-norm) of the centre of a valid science pixel (weight > 0); "
    "a position whose inverse map fails counts as not covered")


def _sweep_coverage(science, positions):
    r"""Which bias-cap sweep positions the science exposure covers.

    A plane position x is covered when u = Gamma_b^{-1}(x), the science
    geometry's ``mapping.inverse``, lies within 0.5 detector pixel in
    max-norm of the detector centre u_i (``detector_positions``) of a
    valid science pixel: x then lies on that pixel's footprint, the exact
    image of its unit detector square, for rotated and distorted maps
    alike.  The valid pixels are those `point_source_residual` forms the
    ratio on (`_valid_science_pixels`); the workflow's
    ``_validation_center`` tests the adopted position the same way.  The
    bound is exact, with no slack: a position on the edge between two valid
    pixels stays within 0.5 of the nearer centre whichever way rounding
    moves it.

    The inverse is evaluated for all positions at once and, when that
    raises ValueError, position by position: a position whose inverse
    raises ValueError (a Newton inverse that does not converge,
    `geometry._check_inverse`) or returns a non-finite point is not
    covered and is flagged in ``failed``; any other exception propagates.

    Returns (covered, failed, n_valid): two (Npos,) boolean masks (a
    failed position is never covered) and the number of valid science
    pixels.
    """
    from types import SimpleNamespace

    from scipy.spatial import cKDTree

    geometry = getattr(science, "geometry", None)
    mapping = getattr(geometry, "mapping", None)
    detector = getattr(geometry, "detector_positions", None)
    if mapping is None or detector is None:
        raise TypeError(
            "worst_point_source_residual: the science input has no geometry with an exact "
            "map and detector pixel centres (ExposureGeometry.mapping and "
            ".detector_positions), so the sweep cannot check which positions the science "
            "exposure covers")
    if isinstance(science, ResponseOperator):
        valid = _valid_science_pixels(science, science)
    else:
        # the operator `point_source_residual` builds from ``science`` holds
        # the geometry's receiving rows as its weights (weights=None): the
        # same valid pixels, read here without building that operator
        rows = SimpleNamespace(nsamp=geometry.nsamp,
                               weights=np.asarray(geometry.receiver_mask, float))
        valid = _valid_science_pixels(science, rows)
    pos = np.asarray(positions, float)
    failed = np.zeros(len(pos), bool)
    try:
        u = np.asarray(mapping.inverse(pos), float)
    except ValueError:
        u = np.full(pos.shape, np.nan)
        for j, x in enumerate(pos):
            try:
                u[j] = np.asarray(mapping.inverse(x[None]), float)[0]
            except ValueError:
                failed[j] = True
    failed |= ~np.all(np.isfinite(u), axis=1)
    covered = np.zeros(len(pos), bool)
    n_valid = int(np.count_nonzero(valid))
    if n_valid and not np.all(failed):
        dist, _ = cKDTree(np.asarray(detector, float)[valid]).query(u[~failed], p=np.inf)
        covered[~failed] = dist <= 0.5
    return covered, failed, n_valid


def _require_transform(transform, where):
    """The bias cap and its per-position ratio exist only with the
    adopted science-side transformation of the delivered difference:
    refuse ``transform=None``."""
    if transform is None:
        raise ValueError(
            f"{where}: the bias cap of Sec. 6.3 (Eq. \"psc-definition\") is "
            "defined with the adopted science-side transformation of the "
            "delivered difference image; pass transform=<the frozen "
            "WhiteningTransform V-bullet of this product> (mode 1), or the "
            "identity transform of mode 2 (undula.whitening.IdentityTransform, "
            "V = I declared: the native difference is then the delivered "
            "one).  A native-frame ratio beside a whitened product is not a "
            "certificate and is not supported")
    if not callable(getattr(transform, "apply", None)):
        raise TypeError(f"{where}: transform must provide apply(x) (the "
                        "adopted science-side transformation, e.g. the "
                        "whitening V-bullet, on flat pixel vectors)")


def _check_exposure_identities(*groups):
    """Reject repeated observations within one fit, using object identity only.

    The noise model treats different entries as independent observations.
    Counting the same object twice would repeat one noise realization while
    propagating it as two independent inputs. Equal arrays can belong to
    distinct observations, so values and dataclass equality are never tested.
    The registry is local to this call: exposures can be reused in other fits
    and in multiple products of the same frozen fit.
    """
    seen = {}
    for role, exposures in groups:
        for index, exposure in enumerate(exposures):
            key = id(exposure)
            if key in seen:
                previous_role, previous_index = seen[key]
                raise ValueError(
                    f"Duplicate observation: {role}[{index}] reuses "
                    f"{previous_role}[{previous_index}] (the same exposure object). "
                    "Each fitted entry must represent an independent observation; "
                    "remove the repeated input explicitly.")
            seen[key] = (role, index)


def _fit_streams(xp, requested, n_exposures):
    """Allocate at most one private stream per fitted exposure on the GPU."""
    if xp is np:
        return []
    return [xp.cuda.Stream(non_blocking=True)
            for _ in range(min(requested, n_exposures))]


def _build_reference_operators(modes, exposures, config, xp, *, streams=None):
    """Response operators of the reference exposures and the assembled
    weighted normal operator H."""
    _check_exposure_identities(("reference", exposures))
    if streams is None:
        streams = _fit_streams(xp, config.gpu_streams, len(exposures))
    ops = []
    # `a` is the paper's reference-exposure index (Sec. 5.2, Eq.
    # "static-forward-nufft-action"); k in this module is the refinement count.
    for a, exp in enumerate(exposures):
        w = exp.noise.weights(exp.geometry.nsamp)
        if not np.any(w > 0):
            raise ValueError(f"reference exposure {a} is fully masked")
        ops.append(ResponseOperator.from_config(
            modes, exp.geometry, exp.transfer, config, weights=w, xp=xp,
            stream=streams[a % len(streams)] if streams else None))
    return ops, NormalOperator(ops)


def absolute_ridge(config: SceneFitConfig, diag, modes: ModeSet, xp):
    r"""lambda = ridge x mean band diagonal of the normal matrix.

    The relative-ridge convention: the paper's lambda (Eq.
    "static-ridged-normal-matrix", an absolute scalar there) is quoted
    relative to the mean diagonal of the construction's own normal
    matrix -- this package's convention, under which the demonstration
    sections of the paper (moving text) quote their values.  ``fit_joint`` applies
    the same rule to diag H_J (Eq. "joint-ridged-normal-matrix"), so
    equal ``ridge`` is not equal lambda across the two constructions.

    The mean runs over the retained band (``modes.band``): the
    out-of-band diagonal entries are exactly zero, so including them
    would rescale lambda by the band fraction; "the mean diagonal" is
    read as the mean over the retained modes (the paper text does not
    define the normalization).

    Paper
    -----
    Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing.
      config   config.ridge, \lambda relative to the mean band diagonal (the package's convention)
      diag     \operatorname{diag}H_\oslash: H Eq. 28 (eq:gls-normal-equation), or H_{\rm J}
               Eq. 79 (eq:joint-normal-objects)
      modes    the retained mode set \mathcal{F}_L Eq. 9 (eq:modelist)
      returns  \lambda Eq. 30 (eq:static-ridged-normal-matrix) (joint
               Eq. 81 (eq:joint-ridged-normal-matrix))
    Beyond the paper: the normalisation: the paper takes \lambda as a given absolute scalar; the
      package quotes it relative to the mean diagonal of the construction's own normal matrix over
      the retained band, lambda = ridge x mean(diag H_oslash), so equal ridge is not equal lambda
      across the two constructions.
    """
    band_dev = xp.asarray(modes.band)
    return config.ridge * float(diag[band_dev].mean())


def fit_reference(modes: ModeSet, exposures: list[ReferenceExposure],
                  config: SceneFitConfig | None = None,
                  xp=None) -> SceneModel:
    r"""Fit the static scene to a set of reference exposures
    (the reference-only construction, paper Sections 3.2 and 5.3).

    Builds the weighted normal operator H matrix-free, assembles
    rho = A^dagger Sigma~^{-1} R once (Eq. "matfree-rhs"), chooses the
    absolute ridge from the exact operator diagonal (relative-ridge
    convention), and runs the regularized workflow of Eq.
    "static-refinement-workflow" (the refinement of Eq.
    "static-refinement") with Jacobi-preconditioned CG,
    `solve.ridged_solve`: each refinement round solved for its increment,
    every round checked against its tolerance in the true residual (an
    unconverged round raises `solve.ConvergenceError` unless
    ``config.allow_unconverged``), and at ridge = 0 the unpreconditioned
    Moore-Penrose solve of Eq. "scene-estimator" with the rounds skipped.

    The fit's operators alone, without images and without a solve,
    are ``diagnostics.build_scene_fit_operators`` (the same build).
    Each list entry must be a distinct exposure object: repeating an
    observation would violate the assumed independence of its input noise.
    The same objects may be reused in separate fits and downstream products.

    Paper
    -----
    Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing (the regularized
      choice); computed as in Sec. 5.3 (sec:matfree), Static-Scene Fit.
      modes      the retained mode set \mathcal{F}_L, indices \alpha, \beta Eq. 9 (eq:modelist)
      exposures  the reference exposures a \in \mathcal{A}: pixels R_i, responses A_{i\alpha},
                 \widetilde\Sigma Eq. 13 (eq:R-finite)
      config     ridge (\lambda, relative; `absolute_ridge`)
                 Eq. 30 (eq:static-ridged-normal-matrix) and refine (k)
                 Eq. 31 (eq:static-refinement)
      returns    a SceneModel holding
                 \widehat{f}_{\lambda,k}^{\,\alpha}=Q_{\lambda,k}^{\alpha\beta}\rho_\beta
                 Eq. 32 (eq:regularized-reconstruction), with \rho of
                 Eq. 28 (eq:gls-normal-equation) formed once as in Eq. 121 (eq:matfree-rhs): the
                 scene-blind linear map \widehat{f} = GR of
                 Eq. 36 (eq:reference-reconstruction-map), G never formed; at ridge 0 the exact
                 choice \widehat{f}_+ = H^+\rho Eq. 29 (eq:scene-estimator)
    Formula, Eq. 31 (eq:static-refinement):
      (H_\lambda)_{\alpha\beta}\widehat f_{\lambda,0}^{\,\beta}=\rho_\alpha,
      (H_\lambda)_{\alpha\beta}\widehat f_{\lambda,\iota}^{\,\beta}
        =\rho_\alpha+\lambda\delta_{\alpha\beta}\widehat f_{\lambda,\iota-1}^{\,\beta},
        \quad \iota=1,\ldots,k
    Beyond the paper: the relative ridge (`absolute_ridge`) and the stopping rule
      (see `solve.ridged_solve`): the paper names the CG method but no tolerance.
    """
    config = SceneFitConfig() if config is None else config
    xp = np if xp is None else xp
    _show_banner_once()
    t0 = time.time()
    ops, normal, diag, lam = _build_static_scene(modes, exposures, config, xp,
                                                 "fit_reference")
    rho = normal.rhs([exp.image for exp in exposures])
    logger.info("reference-only fit: %d exposures, %d samples, %d modes, "
                "ridge lambda=%.3e, refine k=%d", len(ops),
                sum(op.nsamp for op in ops), modes.n_band, lam,
                config.refine)

    f, infos = ridged_solve(
        normal.apply, rho, lam, precond=jacobi_precond(diag, lam, xp=xp),
        refine=config.refine, tol=config.tol, maxiter=config.maxiter, xp=xp,
        label="reference-only fit", on_round=_round_check(config))
    logger.info("reference-only fit solved in %.2fs (%s iterations, %.2fs in "
                "the CG solves, final true rel res %.2e)", time.time() - t0,
                "+".join(str(i.iterations) for i in infos),
                sum(i.seconds for i in infos), infos[-1].true_residual)
    return SceneModel(modes, _to_host(f), normal, lam, diag, config, infos,
                      xp, reference_exposures=exposures)


def _build_static_scene(modes, exposures, config, xp,
                        where="fit_reference"):
    """The scene-blind part of the reference-only fit, shared by
    `fit_reference` and the maps-only model (`_build_scene_fit_operators`): the
    response operators, the weighted normal operator H (Eq.
    "gls-normal-equation"), its exact diagonal and the absolute ridge
    lambda (relative-ridge convention, `absolute_ridge`).  Reads no pixel
    value.  Returns (ops, normal, diag, lam)."""
    if not exposures:
        raise ValueError(f"{where} needs at least one reference exposure")
    ops, normal = _build_reference_operators(modes, exposures, config, xp)
    _distribute(normal, config, xp)
    diag = normal.diag()
    lam = absolute_ridge(config, diag, modes, xp)
    return ops, normal, diag, lam


def _distribute(normal, config, xp):
    """Spread a normal operator's exposure terms over ``config.gpu_devices``
    (several GPUs; nothing to do on CPU, without the option, or with one
    device)."""
    devices = getattr(config, "gpu_devices", None)
    if xp is not np and devices is not None and len(devices) > 1:
        normal.distribute(devices)


def _build_scene_fit_operators(modes: ModeSet, exposures: list[ReferenceExposure],
                      config: SceneFitConfig | None = None, xp=None) -> SceneModel:
    """The reference-only static-scene fit's MAPS without a fit (public
    as ``diagnostics.build_scene_fit_operators``):
    the normal matrix H, the ridge lambda, the solution map Q_{lam,k}
    (``q_apply``) and the residual filter delta - P (``residual_filter``)
    of `fit_reference` on the same exposures and configuration, built by
    the same code (`_build_static_scene`) WITHOUT reading an image and
    WITHOUT a solve.  These maps are scene blind (Sec. 3.2: they depend
    only on the geometry, the responses and the scene-independent
    weighting covariance Sigma~), so they serve every scene-blind
    quantity before any pixel value is used, e.g. the bias cap R of Eq.
    "psc-definition" (Sec. 6.3, `SceneModel.worst_point_source_residual`).

    Returns a `SceneModel` with ``maps_only=True``, zero coefficients (it
    holds no fitted scene: do not difference against it), an empty
    ``fit_info`` and ``solve_records``, and the exposures as given in
    ``reference_exposures`` (so their covariances, the physical maps
    included, are read from them as from a fitted model's).  Its lambda,
    Q and residual filter are bit-identical to those of the fitted model.
    """
    config = SceneFitConfig() if config is None else config
    xp = np if xp is None else xp
    _, normal, diag, lam = _build_static_scene(modes, exposures, config, xp,
                                               "build_scene_fit_operators")
    dtype = np.complex128
    coefficients = np.zeros((modes.side, modes.side), dtype=dtype)
    return SceneModel(modes, coefficients, normal, lam, diag, config, [], xp,
                      reference_exposures=exposures, maps_only=True)


def _round_check(config):
    """The per-round convergence check of a fit."""
    allow = bool(getattr(config, "allow_unconverged", False))
    return lambda info: check_converged(info, allow_unconverged=allow)
