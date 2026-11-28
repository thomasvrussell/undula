"""Exact whitening products: the paper's SCENE-INDEPENDENT WHITENING
(Sec. 3.5; joint construction Sec. 4.4).

The prescribed science-side transformation V = C^{-1/2} (Eq.
"practical-background-whitening"; joint member Eq.
"joint-background-whitening"), with C the scene-independent component
of the covariance of the native difference, built from the
scene-independent input covariances Sigma~ and Xi~,

    C   = Xi~ + B Q H Q B^H                      (reference-only; Eq.
                                                  "practical-background-covariance"),
    C_J = Xi~ + B Q_J H_J Q_J B^H - Xi~ M B Q_J B^H - B Q_J B^H M Xi~
                                                 (joint-fit member; Eq.
                                                  "joint-background-covariance"),

delivers a difference whose scene-independent noise component is
white.  V is invertible, scene blind, preserves every sky mode, and
leaves the attainable photometric information unchanged (Secs. 3.5
and 4.4; app:optimal-photometry, Eqs. "om-invertible-weight" and
"om-invertible-variance").  Sec. 4.4 defines V_J under the condition
C_J > 0; every regularized joint fit (lam > 0, finite k) meets it (the
proof is the companion note joint_positivity), so the whitener always
exists for the regularized choice; the exact joint choice (lam = 0) is
not covered.  Photometry (Sec. 5.6, `undula.photometry.support_weight`)
works on the delivered image with the physical covariance and the
actions of the adopted whitening, and detection (`undula.detection`)
with exact covariance actions; neither needs C^{-1/2}.  This module
produces the exactly whitened IMAGE itself, which requires the inverse
square root.

Two products, both exact and fully deterministic (no Monte Carlo, no
stationarity model).  Both serve as certification baselines rather than
production paths -- the production whitened image is the adopted
local-stationary approximation of Sec. 5.5 (`undula.whitening.sample_window_kernels`
+ `delivered_difference`), certified against these exact products and
checked by Eq. "wc-whitening-error" (Sec. 6.2).  By one-map consistency,
every downstream ingredient of a whitened product uses the exact same
map that produced it.

* ``whitened_frame`` -- the FULL-FRAME whitened image C^{-1/2} D by
  matrix-free Lanczos: the inverse square root is only ever applied
  to the one vector D, so m Lanczos steps (= m C-actions, each a few
  ridged mode-grid solves) whiten the whole frame, independent of the
  pixel count.  m is set by the spectrum of C: for the reference-only
  C bounded below by Xi~ (C >= Xi~); for a joint member the two cross
  terms enter with a minus sign and only C_J > 0 holds (the condition
  of Sec. 4.4; companion note joint_positivity), its lower end set by
  the regularization;
  bounded above by the regularization cap on the marginal-mode noise
  amplification.  At typical Roman configurations (L=80, cutoff 1.17,
  8 refs, ridge 1e-6), kappa ~ 3e2 for a JOINT member (the science
  exposures constrain the marginal modes; m ~ 24 suffices for unit-
  variance closure) and kappa ~ 5e3 for a REFERENCE-ONLY member, whose
  exact frame is certification-grade rather than routine at production
  ridge.  Works for both constructions through the same code path.
* ``whitened_stamp`` -- exact DENSE whitening on a cutout, kept as
  the certification baseline: each stamp pixel costs one column
  C e_j, comfortable for stamps up to ~64 x 64; it also exposes the
  dense C and C^{-1/2} for inspection.
"""
from __future__ import annotations

import logging

import numpy as np

from .difference import DifferenceResult
from .photometry import _to_host, get_covariance
from .solve import ConvergenceError

logger = logging.getLogger("undula.exact_whitening")

__all__ = ["WhitenedFrame", "WhitenedStamp", "whitened_frame",
           "whitened_stamp"]

SCENE_INDEPENDENT = "scene-independent"


def _scene_independent_covariance(diff, covariance, tol, maxiter, where):
    """The action of the scene-independent covariance C of the native
    difference (Eq. "practical-background-covariance"; joint member C_J,
    Eq. "joint-background-covariance") for the whitening routes, which are
    built from C only (Eq. "practical-background-whitening").

    ``covariance`` must be 'scene-independent'; 'physical' is refused
    (the whitening and its Sec. 6.2 check concern only the
    scene-independent component)."""
    if covariance != SCENE_INDEPENDENT:
        raise ValueError(
            f"{where}: covariance={covariance!r}; the whitening routes use the "
            "scene-independent covariance C of the native difference only "
            "(paper Eq. 'practical-background-whitening'), "
            "covariance='scene-independent'")
    return get_covariance(diff, SCENE_INDEPENDENT, tol, maxiter)


def _default_tol(diff, tol):
    """``tol``, or the model's default solve tolerance when None (1e-8)."""
    if tol is not None:
        return float(tol)
    return float(getattr(diff.model, "default_solve_tol", 1e-8))


class WhitenedStamp:
    r"""A whitened difference cutout.

    image      : (h, w) whitened difference, unit background variance.
    rows, cols : the slices of the science image the stamp covers.
    valid      : (h, w) boolean, False where science pixels are masked
                 (those pixels are zero in ``image``).
    whitener   : (m, m) dense C^{-1/2} over the stamp's valid pixels,
                 row/col order = row-major order of valid stamp pixels.
    covariance : (m, m) dense C over the same pixels (for inspection).

    Paper
    -----
    Secs. 3.5 (sec:practical-v), 4.4 (sec:joint-practical-v), Scene-Independent Whitening.
      image       V D|_I on the stamp, with V the whitener below
                  Eq. 63 (eq:practical-background-whitening),
                  Eq. 105 (eq:joint-background-whitening)
      whitener    \mathcal C^{-1/2} (joint member \mathcal C_{\rm J}^{-1/2}) over the stamp
                  Eq. 63 (eq:practical-background-whitening),
                  Eq. 105 (eq:joint-background-whitening)
      covariance  \mathcal C (joint member \mathcal C_{\rm J}) over the stamp
                  Eq. 62 (eq:practical-background-covariance),
                  Eq. 104 (eq:joint-background-covariance)
    Differs from the paper: the stamp is the frame: the whitener is the inverse square root
      of C restricted to the stamp's valid pixels, which equals the rows of the frame's V
      only when the stamp covers the frame.
    """

    def __init__(self, image, rows, cols, valid, whitener, covariance):
        self.image = image
        self.rows, self.cols = rows, cols
        self.valid = valid
        self.whitener = whitener
        self.covariance = covariance


def whitened_stamp(diff: DifferenceResult, rows: slice, cols: slice,
                   tol=None, maxiter=300,
                   covariance=SCENE_INDEPENDENT) -> WhitenedStamp:
    r"""Exact scene-independent whitening of the difference on an image cutout.

    rows, cols : slices into the (Ny, Nx) science image selecting the
                 stamp.  Masked pixels inside the stamp are excluded
                 from the whitening and zeroed in the output.
    tol, maxiter : controls of the covariance action; ``tol=None`` uses
                 the model's ``default_solve_tol`` (1e-8).
    covariance : 'scene-independent' (the scene-independent covariance C
                 of the native difference, with the solution map's Q H Q;
                 no deprecated spelling is accepted).

    Builds the dense scene-independent covariance C restricted to the
    stamp (one matrix-free covariance application per stamp pixel, the
    exact column C e_l of Eq. "matrix-free-background-action", as Eq.
    "sampled-kernel" uses it; joint member: the column C_J e_l of Eq.
    "joint-matrix-free-covariance-action", which `undula.photometry`
    evaluates as printed), takes its Hermitian
    inverse square root V = C^{-1/2} (Eq. "practical-background-
    whitening"; joint member V_J = C_J^{-1/2}, Eq.
    "joint-background-whitening"), and applies it to the stamp of the
    difference image.

    Paper
    -----
    Secs. 3.5 (sec:practical-v), 4.4 (sec:joint-practical-v), Scene-Independent Whitening.
      diff        the native difference D|_I and its covariance   Eq. 123 (eq:native-difference)
      rows, cols  the stamp, which serves as the frame
      covariance  'scene-independent': \mathcal C (joint member \mathcal C_{\rm J})
                  Eq. 62 (eq:practical-background-covariance),
                  Eq. 104 (eq:joint-background-covariance); one column
                  \mathcal C\bm e_\ell per stamp pixel (actions W1 / W2 of Table 1)
                  Eqs. 129 (eq:matrix-free-background-action),
                  130 (eq:joint-matrix-free-covariance-action)
      returns     `WhitenedStamp`: \mathcal V D|_I on the stamp (joint member
                  \mathcal V_{\rm J} D_{\rm J}|_I)   Eq. 63 (eq:practical-background-whitening),
                                                     Eq. 105 (eq:joint-background-whitening)
    Formula, Eq. 63:  V=\mathcal V, \quad \mathcal V:=\mathcal C^{-1/2}
    Formula, Eq. 105:  V=\mathcal V_{\rm J}, \quad \mathcal V_{\rm J}:=\mathcal C_{\rm J}^{-1/2}
    Differs from the paper: the stamp is the frame (see `WhitenedStamp`).
    """
    xp = diff.model.xp
    if len(diff.shape) != 2:
        raise ValueError("whitened_stamp needs a 2-d science image")
    ny, nx = diff.shape
    rr = np.arange(*rows.indices(ny))
    cc = np.arange(*cols.indices(nx))
    if rr.size == 0 or cc.size == 0:
        raise ValueError("empty stamp")
    grid_r, grid_c = np.meshgrid(rr, cc, indexing="ij")
    flat = (grid_r * nx + grid_c).ravel()
    cov = _scene_independent_covariance(diff, covariance, _default_tol(diff, tol),
                                        maxiter, "whitened_stamp")
    valid_all = np.asarray(cov.valid.get() if hasattr(cov.valid, "get")
                           else cov.valid)
    valid_flat = valid_all[flat]
    sel = flat[valid_flat]
    m = sel.size
    if m == 0:
        raise ValueError("stamp contains no valid science pixels")
    if m > 4096:
        raise ValueError(
            f"stamp has {m} valid pixels; dense whitening is limited to "
            "4096 (~64 x 64) -- use a smaller stamp")
    logger.info("whitening stamp of %d pixels (%d covariance columns)",
                m, m)
    nsamp = diff.science_operator.nsamp
    C = np.zeros((m, m))
    for a, j in enumerate(sel):
        e = np.zeros(nsamp)
        e[j] = 1.0
        col = cov.apply(xp.asarray(e.astype(complex))).real       # C e_j
        col = np.asarray(col.get() if hasattr(col, "get") else col)
        C[:, a] = col[sel]
    C = 0.5 * (C + C.T)                                    # symmetrize
    evals, evecs = np.linalg.eigh(C)
    if evals.min() <= 0:
        raise RuntimeError(
            "stamp covariance is not positive definite (min eigenvalue "
            f"{evals.min():.3e}); tighten the solve tolerance -- or, for a "
            "joint member at ridge = 0, C_J is genuinely singular on the "
            "modes the differenced exposure alone constrains "
            "(Sec. 4.4 assumes C_J > 0; the companion note joint_positivity "
            "proves it for the regularized choice only)")
    whitener = (evecs / np.sqrt(evals)) @ evecs.T          # C^{-1/2}
    d_stamp = np.asarray(diff.difference, float).ravel()[sel]
    white = whitener @ d_stamp
    img = np.zeros((rr.size, cc.size))
    valid = valid_flat.reshape(rr.size, cc.size)
    img[valid] = white
    return WhitenedStamp(img, rows, cols, valid, whitener, C)


class WhitenedFrame:
    r"""A full-frame scene-independent whitening of the difference.

    image      : (Ny, Nx) whitened difference, unit background
                 variance; zero on masked pixels.
    m          : Lanczos iterations used (= C-actions spent).
    ritz       : (theta_min, theta_max) Ritz estimates of the extreme
                 eigenvalues of C on the valid pixels; their ratio
                 is the measured kappa(C) (the whitening operator
                 C^{-1/2} has condition number kappa(C)^{1/2}).
    rel_change : self-convergence of the final iterate,
                 ||x_m - x_{m'}|| / ||x_m|| between the last two
                 checkpoints.
    converged  : False when the recurrence reached ``m_max`` before that
                 change fell below ``frame_tol``; the frame is then the last
                 iterate, not C^{-1/2} D.  `whitened_frame` returns such a
                 frame only under ``allow_unconverged=True``.
    inner_iterations : total inner CG iterations spent in the
                 C-actions.

    Paper
    -----
    Secs. 3.5 (sec:practical-v), 4.4 (sec:joint-practical-v), Scene-Independent Whitening.
      image       \mathcal V D|_I (joint member \mathcal V_{\rm J} D_{\rm J}|_I) on the frame
                  Eq. 63 (eq:practical-background-whitening),
                  Eq. 105 (eq:joint-background-whitening)
    Beyond the paper: m, ritz, kappa, rel_change and inner_iterations describe the Lanczos
      evaluation (kappa is the measured condition number of \mathcal C).
    """

    def __init__(self, image, m, ritz, rel_change, inner_iterations,
                 converged=True):
        self.image = image
        self.m = int(m)
        self.ritz = ritz
        self.rel_change = float(rel_change)
        self.inner_iterations = int(inner_iterations)
        self.converged = bool(converged)

    @property
    def kappa(self):
        return self.ritz[1] / self.ritz[0]


def whitened_frame(diff: DifferenceResult, tol=None, maxiter=2000,
                   covariance=SCENE_INDEPENDENT, m_max=64, frame_tol=1e-6,
                   check_every=4, allow_unconverged=False) -> WhitenedFrame:
    r"""Exact scene-independent whitening of the difference on the FULL frame:
    the paper's V D = C^{-1/2} D, evaluated matrix-free by Lanczos.

    The whitened image is the inverse square root applied to a SINGLE
    vector, so no dense matrix is ever needed: a Lanczos recurrence
    with the matrix-free C-action of `undula.photometry`
    (reference-only member: C = Xi~ + B Q H Q B^H, Eq.
    "practical-background-covariance"; joint-fit member: C_J with
    its two cross terms, Eq. "joint-background-covariance") builds an
    orthonormal Krylov basis Q_m and the tridiagonal T_m, and
    x_m = ||d|| Q_m T_m^{-1/2} e_1 converges to C^{-1/2} d at a rate
    set by kappa(C).  That kappa is bounded in principle -- for the
    reference-only C, C >= Xi~ > 0 bounds the spectrum below by the
    science background; for a joint member the two cross terms enter
    with a minus sign and only C_J > 0 holds (the condition of Sec. 4.4;
    companion note joint_positivity), its lower end being set by the
    regularization; the ridge caps the propagated reference (and joint)
    term above -- but the bound is weak in practice: at the Roman
    configuration (the Roman demonstration) the measured kappa(C) is ~3e2 for a joint
    member and ~5e3 for a reference-only one (module header), so the
    Lanczos depth and the inner-solve
    accuracy ~1/kappa this route demands are what make it a
    CERTIFICATION baseline rather than a production path.

    Deterministic and scene blind: no Monte Carlo draw, no
    stationarity model, no interaction with the `undula.mc` ensemble
    -- a deterministic frozen operator, with the solver tolerances playing
    the same role as in every other solve of the exact machinery.  It is
    the EXACT counterpart of the production route, which is instead the
    local-stationary whitening of Sec. 5.5
    (`undula.whitening.sample_window_kernels` + `delivered_difference`); this
    function and `whitened_stamp` certify that construction, beside
    the residual check of Sec. 6.2 (`whitening.whitening_residual`).

    tol, maxiter : inner CG controls of the C-action (as in
                 `undula.photometry`); ``tol=None`` uses the model's
                 ``default_solve_tol`` (1e-8).
    covariance   : 'scene-independent' (C, or C_J for a joint member;
                 no deprecated spelling is accepted).
    m_max        : Lanczos iteration cap.  The needed depth is set by
                 the measured kappa (returned with the frame); the
                 inner solves must reach relative accuracy ~1/kappa,
                 which the positive-definiteness guard enforces.
    frame_tol    : stop when the whitened frame's relative change
                 between checkpoints falls below this.
    check_every  : checkpoint spacing (iterations) for the stopping
                 test.
    allow_unconverged : False (default): a recurrence that reaches
                 ``m_max`` before the frame's change falls below
                 ``frame_tol`` raises `solve.ConvergenceError`, as every
                 unconverged solve of the package does; the error carries
                 the last iterate as ``.frame``.  True: that iterate is
                 returned with ``converged=False`` and a logged WARNING.

    Returns a `WhitenedFrame`.

    Paper
    -----
    Secs. 3.5 (sec:practical-v), 4.4 (sec:joint-practical-v), Scene-Independent Whitening.
      diff        the native difference D|_I and its covariance   Eq. 123 (eq:native-difference)
      covariance  'scene-independent': \mathcal C (joint member \mathcal C_{\rm J})
                  Eq. 62 (eq:practical-background-covariance),
                  Eq. 104 (eq:joint-background-covariance), applied as actions W1 / W2
                  of Table 1   Eqs. 129 (eq:matrix-free-background-action),
                               130 (eq:joint-matrix-free-covariance-action)
      returns     `WhitenedFrame`: \mathcal C^{-1/2} D|_I on the frame
                  Eq. 63 (eq:practical-background-whitening),
                  Eq. 105 (eq:joint-background-whitening)
    Formula, Eq. 63:  V=\mathcal V, \quad \mathcal V:=\mathcal C^{-1/2}
    Formula, Eq. 105:  V=\mathcal V_{\rm J}, \quad \mathcal V_{\rm J}:=\mathcal C_{\rm J}^{-1/2}
    Beyond the paper: the Lanczos evaluation of \mathcal C^{-1/2} D|_I, stopped by the
      self-convergence test ``frame_tol`` (a solver tolerance); the paper evaluates the
      whitening through the local-stationary approximation of Sec. 5.5 (sec:local-whitening),
      which this exact product certifies.
    """
    xp = diff.model.xp
    if len(diff.shape) != 2:
        raise ValueError("whitened_frame needs a 2-d science image")
    cov = _scene_independent_covariance(diff, covariance, _default_tol(diff, tol),
                                        maxiter, "whitened_frame")
    d = xp.asarray(np.asarray(diff.difference, float).ravel()) \
        .astype(complex) * cov.valid
    beta0 = float(xp.linalg.norm(d).real)
    if beta0 == 0.0:
        raise ValueError("difference frame is identically zero on the "
                         "valid pixels")
    inner0 = cov.inner_iterations
    Q = [d / beta0]
    alphas, betas = [], []
    x = x_prev = None
    rel = np.inf
    ritz = (np.nan, np.nan)
    m_used = 0
    for j in range(m_max):
        w = cov.apply(Q[j])
        a = float(xp.vdot(Q[j], w).real)
        w = w - a * Q[j]
        if j > 0:
            w = w - betas[-1] * Q[j - 1]
        for q in Q:                       # full reorthogonalization
            w = w - q * xp.vdot(q, w)
        alphas.append(a)
        beta = float(xp.linalg.norm(w).real)
        m_used = j + 1
        # Invariant-subspace check: compare beta against the scale of T itself
        # (both in covariance units) so the test is invariant to data scaling.
        breakdown = beta <= 1e-12 * max(abs(v) for v in alphas)
        if (m_used % check_every == 0) or breakdown or m_used == m_max:
            T = np.diag(alphas)
            if betas:
                T = T + np.diag(betas, 1) + np.diag(betas, -1)
            evals, U = np.linalg.eigh(T)
            if evals.min() <= 0:
                # roundoff-scale negatives are clamped; anything larger
                # means the C-action itself was wrong (inner CG capped
                # before converging), which no clamp can repair
                if evals.min() > -1e-10 * evals.max():
                    evals = np.maximum(evals, 1e-12 * evals.max())
                else:
                    raise RuntimeError(
                        "Lanczos tridiagonal is not positive definite "
                        f"(min Ritz value {evals.min():.3e}): the "
                        "covariance action is inaccurate -- the inner "
                        "CG solves must CONVERGE (raise maxiter and/or "
                        "tighten tol; watch for 'CG stopped at maxiter' "
                        "warnings); a joint member fitted at ridge = 0 "
                        "has a genuinely singular C_J "
                        "(the companion note joint_positivity proves "
                        "C_J > 0 for the regularized choice only)")
            ritz = (float(evals[0]), float(evals[-1]))
            fe1 = U @ (evals ** -0.5 * U[0])
            x = beta0 * (xp.stack(Q, axis=1)
                         @ xp.asarray(fe1, dtype=complex))
            if x_prev is not None:
                rel = float((xp.linalg.norm(x - x_prev)
                             / xp.linalg.norm(x)).real)
                if rel < frame_tol or breakdown:
                    break
            elif breakdown:
                rel = 0.0
                break
            x_prev = x
        if breakdown:
            break
        betas.append(beta)
        Q.append(w / beta)
    white = np.asarray(_to_host((x * cov.valid).real))
    converged = bool(breakdown or rel < frame_tol)
    logger.info("whitened frame: m=%d C-actions, %d inner CG "
                "iterations, ritz [%.3e, %.3e] (kappa %.1f), "
                "rel change %.2e", m_used,
                cov.inner_iterations - inner0, ritz[0], ritz[1],
                ritz[1] / ritz[0], rel)
    frame = WhitenedFrame(white.reshape(diff.shape), m_used, ritz, rel,
                          cov.inner_iterations - inner0, converged=converged)
    if not converged:
        # An unconverged frame is not C^{-1/2} D and raises like other solves.
        message = (
            "whitened frame NOT converged: the Lanczos recurrence reached "
            f"m_max = {m_max} with a change of {rel:.2e} between its last two "
            f"checkpoints, above frame_tol = {frame_tol:.1e} (kappa about "
            f"{ritz[1] / ritz[0]:.1f}); raise m_max")
        if not allow_unconverged:
            error = ConvergenceError(
                message + ", or pass allow_unconverged=True to receive the last iterate")
            error.frame = frame
            raise error
        logger.warning("%s.  The frame is returned with converged=False", message)
    return frame
