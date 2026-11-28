"""Dense oracles: the paper's constructions on explicit matrices
(tests and small-tile validation only; never used in production).

`DenseOracle` builds the response matrices of the paper row by row --
A[i, alpha] = W_i(nu_alpha) e^{+2 pi i nu_alpha . x_i} over the FULL
(side, side) mode grid (out-of-band columns zero) -- and evaluates the
REFERENCE-ONLY construction by dense linear algebra; `DenseJointOracle`
does the same for the JOINT construction.  The matrix-free pipeline must
agree with them at matched ridge and refinement: that is the package's
core correctness guarantee.  Cost is (side^2)^3, so small tiles only.

The following list pairs each construction with its equation in the paper.

* Response rows (Eq. "row", factorized as Eq. "static-centered-transfer"
  / "science-centered-transfer").  The centered transfer function W is evaluated
  EXACTLY: a transfer that carries a real-space ePSF is
  transported by BRUTE-FORCE quadrature of Eq. "kernel-transport" with
  the change of variables of Eq. "scene-transport",

      W_i(nu) = sum_k P_{u_k}(delta_k) h^2 j(u_k) / Omega_geo(u_i)
                exp(2 pi i nu . (Gamma(u_k) - Gamma(u_i))),

  u_k = u_i - delta_k, over the transfer's own ``epsf_samples(u_i)``
  (deltas, values, cell area h^2) mapped through the geometry's exact map
  Gamma (``mapping.forward``), j = |det D Gamma|, Omega_geo the receiving
  pixel's geometric solid angle (``geometry.geometric_solid_angle``; j(u_i)
  on a geometry without declared solid angles) for
  surface-brightness images, the only kind UNDULA takes -- one direct sum per pixel,
  independent of the NUFFT, the SVD compression and the bilinear
  coefficient field of the operator.  On an affine geometry without
  declared solid angles this is P(J^T nu), and the oracle keeps the
  analytic rows func(nu @ J) there for func-based transfers (exact for
  affine maps).  A func-only transfer on a non-affine geometry raises,
  and so does an explicit ``method="affine"`` there: no tile-centre
  Jacobian is ever used.
* The fit: H, rho (Eq. "gls-normal-equation"; joint Eq.
  "joint-normal-objects"), the exact k-round estimator of Eq.
  "static-refinement" (joint Eq. "joint-refinement") by its literal
  recursion (``f_rounds``), its closed form Q_{lam,k} of
  Eq. "regularized-reconstruction" (Eq. "joint-solution-map"), and at
  ridge 0 the exact choice Q_+ = H^+ of Eq. "scene-estimator" (Eq.
  "joint-scene-solution") by numpy's Moore-Penrose pseudoinverse.
* The adopted template triplet T of Eq. "joint-tangent-columns" with the
  ANALYTIC dipoles partial_i vartheta = -2 pi i nu_i vartheta (Eq.
  "scenespace"); the weighting operator script-M and Gram matrix
  calligraphic-G of Eq. "joint-deflated-precision" with the full triplet;
  the profiled amplitudes of Eq. "joint-inner-minimum".
  The triplet is the template set of EVERY method, as in the package
  and its dense independent calibration checks.
* Covariances for BOTH components (``component=``): "physical" (the
  default; Sigma, Xi of Eq. "physical-noise-covariances", read from each
  image's ``physical_noise`` and falling back to its ``noise`` when it has
  none, recorded in ``image_components``) and "scene-independent"
  (Sigma~, Xi~ of Eq. "practical-input-covariance-components"): Pi (Eq.
  "scene-covariance"; joint Eq. "joint-scene-covariance"), Upsilon_J (Eq.
  "joint-cross-covariance"), the difference covariance Delta at V = I (Eq.
  "cd"; joint Eq. "joint-cd", both cross terms); at the scene-independent
  pair Delta is script-C of Eq. "practical-background-covariance" (joint
  Eq. "joint-background-covariance").
* Photometry: the flux weight of Eq. "flux-weight" (joint
  Eq. "joint-flux-weight") with the PHYSICAL Delta, omega = Z
  (script-G^{-1})^{c1}, Z = Delta^+ T, script-G = T^H Z, its variance
  omega^H Delta omega = (script-G^{-1})^{11} (Eqs. "flux-variance" /
  "joint-flux-variance"); the weight at the scene-independent covariance
  (the same prescription with script-C, App. B (app:optimal-photometry) Eq. "om-optimal-weight" at
  the scene-independent pair) only under its own name,
  ``scene_independent_weight``; the zeta baseline of Eqs.
  "ideal-reference-weight" / "ideal-reference-snr" at Theta = Xi (V = I)
  of the same component.

Masked pixels stay as zero rows/columns (zero weight, zero variance);
covariance statements are read on the valid pixels.

`gaussian_transfer` / `gaussian_kernel` give the round-Gaussian ePSF used
throughout the tests and examples (detector-frequency transfer and its
real-space density).
"""
from __future__ import annotations

import numpy as np

from .modes import ModeSet
from .response import VaryingTransfer

__all__ = ["DenseOracle", "DenseJointOracle", "COMPONENTS", "PINV_RCOND",
           "gaussian_transfer", "gaussian_kernel", "moore_penrose",
           "regularized_solution_map", "refinement_estimates",
           "scene_estimate", "triplet_coefficients"]

#: The two covariance components of every oracle covariance.
COMPONENTS = ("physical", "scene-independent")

#: Relative singular-value cutoff of the Moore-Penrose pseudoinverse at
#: ridge 0 (numpy ``pinv`` rcond): eigenvalues of H below PINV_RCOND x
#: its largest are treated as the null space.
PINV_RCOND = 1e-12

_METHODS = ("auto", "exact", "affine")


def gaussian_transfer(sigma_psf: float):
    r"""Transfer of a round Gaussian ePSF of width sigma_psf (native px):
    P(nu) = exp(-2 pi^2 sigma^2 |nu|^2) (unit total flux).

    Paper
    -----
    Sec. 5.1 (sec:workform), Computable Responses.
      sigma_psf  the width of a round Gaussian test ePSF (no paper counterpart)
      returns    P(\bm\nu), the kernel's transfer at detector frequency; on an affine geometry
                   without declared solid angles the centered transfer function W_{i\alpha} is
                   P(J^{\rm T}\bm\nu_\alpha)
                   Eq. 108 (eq:static-centered-transfer)
    """

    def transfer(nu_xy):
        nu = np.atleast_2d(np.asarray(nu_xy, float))
        return np.exp(-2 * np.pi**2 * sigma_psf**2 * (nu**2).sum(axis=1))

    return transfer


def gaussian_kernel(sigma_psf: float):
    r"""Real-space density (per detector px^2) of the same round Gaussian
    ePSF at offsets delta = pixel centre - source (K, 2): the
    ``ConstantTransfer(epsf=...)`` form of `gaussian_transfer`.

    Paper
    -----
    Sec. 2.1 (sec:reference-pixel), Native-pixel responses on the shared plane.
      sigma_psf  the width of a round Gaussian test ePSF (no paper counterpart)
      returns    the effective response kernel \kappa_i(\bm u_i+\bm w) of that ePSF, a density per
                   detector px^2  Eq. 2 (eq:detector-sample)
    """

    def kernel(delta):
        d = np.atleast_2d(np.asarray(delta, float))
        return (np.exp(-(d**2).sum(axis=1) / (2 * sigma_psf**2))
                / (2 * np.pi * sigma_psf**2))

    return kernel


# ------------------------------------------------------------ solution maps
def moore_penrose(H, rcond=PINV_RCOND):
    r"""H^+, the Moore-Penrose pseudoinverse of a Hermitian normal matrix
    (numpy pinv): the exact choice Q_+ of Eq. "scene-estimator" (joint Q_{J,+}
    of Eq. "joint-scene-solution"), the solution of minimum coefficient norm.

    Paper
    -----
    Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing;
      Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
      H        H (joint H_{\rm J})
                 Eq. 28 (eq:gls-normal-equation), Eq. 79 (eq:joint-normal-objects)
      rcond    the numerical null-space cutoff (no paper counterpart)
      returns  Q_+ = H^+ (joint Q_{{\rm J},+} = H_{\rm J}^+)
                 Eq. 29 (eq:scene-estimator), Eq. 80 (eq:joint-scene-solution)
    Formula, Eq. 29 (eq:scene-estimator): \widehat f_{+}^{\,\alpha} = Q_{+}^{\alpha\beta}\rho_\beta,
      Q_{+} := H^+
    Formula, Eq. 80 (eq:joint-scene-solution): \widehat f_{{\rm J},+}^{\,\alpha} =
      Q_{{\rm J},+}^{\alpha\beta}(\rho_{\rm J})_\beta, Q_{{\rm J},+} := H_{\rm J}^{+}
    """
    return np.linalg.pinv(np.asarray(H), rcond=rcond, hermitian=True)


def regularized_solution_map(H, lam, refine, rcond=PINV_RCOND):
    r"""Dense Q_{lam,k} = H_lam^{-1} sum_{iota<=k} (lam H_lam^{-1})^iota
    (k = refine; Eq. "regularized-reconstruction", joint Eq.
    "joint-solution-map").  At lam = 0 the regularization is off and Q is
    the Moore-Penrose pseudoinverse H^+ (Eq. "scene-estimator" / Eq.
    "joint-scene-solution"; the refinement rounds are skipped).

    Paper
    -----
    Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing;
      Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
      H        H (joint H_{\rm J})
                 Eq. 28 (eq:gls-normal-equation), Eq. 79 (eq:joint-normal-objects)
      lam      \lambda
                 Eq. 30 (eq:static-ridged-normal-matrix), Eq. 81 (eq:joint-ridged-normal-matrix)
      refine   k  Eq. 31 (eq:static-refinement), Eq. 82 (eq:joint-refinement)
      rcond    the null-space cutoff at \lambda=0 (no paper counterpart)
      returns  Q_{\lambda,k} (joint Q_{{\rm J},\lambda,k}); Q_+ = H^+ at \lambda=0
                 Eq. 32 (eq:regularized-reconstruction), Eq. 83 (eq:joint-solution-map),
                 Eq. 29 (eq:scene-estimator), Eq. 80 (eq:joint-scene-solution)
    Formula, Eq. 32 (eq:regularized-reconstruction): Q_{\lambda,k} := H_\lambda^{-1}
      \sum_{\iota=0}^{k}(\lambda H_\lambda^{-1})^\iota
    Formula, Eq. 83 (eq:joint-solution-map): Q_{{\rm J},\lambda,k} := H_{{\rm J},\lambda}^{-1}
      \sum_{\iota=0}^{k}(\lambda H_{{\rm J},\lambda}^{-1})^{\iota}
    """
    n2 = H.shape[0]
    if lam == 0:
        return moore_penrose(H, rcond)
    Hl_inv = np.linalg.inv(H + lam * np.eye(n2))
    term = Hl_inv.copy()
    Q = Hl_inv.copy()
    for _ in range(int(refine)):
        term = lam * Hl_inv @ term
        Q = Q + term
    return Q


def refinement_estimates(H, rho, lam, refine):
    r"""The exact k-round estimator of Eq. "static-refinement" (joint Eq.
    "joint-refinement") by its LITERAL recursion, one dense solve per round:
    H_lam f_0 = rho, H_lam f_iota = rho + lam f_{iota-1}, iota = 1..k.
    Returns [f_0, ..., f_k] (every round is a full solve;
    f_k equals Q_{lam,k} rho of Eq. "regularized-reconstruction").  Defined
    for lam > 0 only; lam = 0 is the exact choice (`moore_penrose`).

    Paper
    -----
    Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing;
      Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
      H        H (joint H_{\rm J})
                 Eq. 28 (eq:gls-normal-equation), Eq. 79 (eq:joint-normal-objects)
      rho      \rho (joint \rho_{\rm J})
                 Eq. 28 (eq:gls-normal-equation), Eq. 79 (eq:joint-normal-objects)
      lam      \lambda > 0
                 Eq. 30 (eq:static-ridged-normal-matrix), Eq. 81 (eq:joint-ridged-normal-matrix)
      refine   k  Eq. 31 (eq:static-refinement), Eq. 82 (eq:joint-refinement)
      returns  [\widehat f_{\lambda,0}, ..., \widehat f_{\lambda,k}] (joint
                 \widehat f_{{\rm J},\lambda,\iota})
                 Eq. 31 (eq:static-refinement), Eq. 82 (eq:joint-refinement)
    Formula, Eq. 31 (eq:static-refinement):
      (H_\lambda)_{\alpha\beta}\widehat f_{\lambda,0}^{\,\beta} = \rho_\alpha,
      (H_\lambda)_{\alpha\beta}\widehat f_{\lambda,\iota}^{\,\beta} = \rho_\alpha +
      \lambda\delta_{\alpha\beta}\widehat f_{\lambda,\iota-1}^{\,\beta}, \iota=1,\ldots,k
    """
    lam = float(lam)
    if not lam > 0:
        raise ValueError("Eq. 'static-refinement' needs lam > 0; lam = 0 is the "
                         "exact choice H^+ of Eq. 'scene-estimator' "
                         "(undula.oracle.moore_penrose)")
    Hl = np.asarray(H) + lam * np.eye(H.shape[0])
    rho = np.asarray(rho)
    f_hat = np.linalg.solve(Hl, rho)
    out = [f_hat]
    for _ in range(int(refine)):
        f_hat = np.linalg.solve(Hl, rho + lam * f_hat)
        out.append(f_hat)
    return out


def scene_estimate(H, rho, lam, refine, rcond=PINV_RCOND):
    r"""The unified estimate f-hat = Q rho of Eq. "unified-solution-pair":
    H^+ rho at lam = 0 (exact choice), the k-round recursion at lam > 0.

    Paper
    -----
    Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing;
      Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
      H, rho       H, \rho (joint H_{\rm J}, \rho_{\rm J})
                     Eq. 28 (eq:gls-normal-equation), Eq. 79 (eq:joint-normal-objects)
      lam, refine  \lambda, k (\lambda=0: the exact choice)
                     Eq. 31 (eq:static-refinement), Eq. 82 (eq:joint-refinement),
                     Eq. 29 (eq:scene-estimator), Eq. 80 (eq:joint-scene-solution)
      returns      \widehat f = Q\rho (joint \widehat f_{\rm J} = Q_{\rm J}\rho_{\rm J})
                     Eq. 35 (eq:general-scene-reconstruction),
                     Eq. 86 (eq:joint-linear-reconstruction)
    Formula, Eq. 35 (eq:general-scene-reconstruction): \widehat f^\alpha = Q^{\alpha\beta}\rho_\beta
    """
    if lam == 0:
        return moore_penrose(H, rcond) @ np.asarray(rho)
    return refinement_estimates(H, rho, lam, refine)[-1]


def triplet_coefficients(modes: ModeSet, x):
    r"""(side^2, 3) coefficients [vartheta, partial_1 vartheta,
    partial_2 vartheta] of the unit point source at plane position x (Eq.
    "scenespace" and its analytic derivatives partial_i vartheta^alpha =
    -2 pi i nu_{alpha,i} vartheta^alpha); rendered through B-ring they are
    the adopted template triplet T of Eq. "joint-tangent-columns".

    Paper
    -----
    Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
      modes    the mode set \mathcal F_L (full coefficient grid)  Eq. 9 (eq:modelist)
      x        \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
      returns  \vartheta^\alpha(\check{\bm x}_{\star,b}), \partial_1\vartheta^\alpha,
                 \partial_2\vartheta^\alpha; through \mathring B_{\ell\alpha} they give T_{\ell c}
                 Eq. 10 (eq:scenespace), Eq. 17 (eq:joint-tangent-columns)
    Formula, Eq. 10 (eq:scenespace): \vartheta^\alpha(\bm x_\star) := \frac{1}{L^2}
      \exp\bigl(-2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm x_\star\bigr)
    """
    nu = modes.freqs_flat
    th = modes.point_source(np.asarray(x, float)).ravel()
    return np.column_stack([th, -2j * np.pi * nu[:, 0] * th,
                            -2j * np.pi * nu[:, 1] * th])


# ------------------------------------------------------------------ helpers
def _component(component) -> str:
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {COMPONENTS}, got "
                         f"{component!r}")
    return component


def _variances(exposure):
    """(w, scene-independent variance, physical variance, component) of one
    image, flat, zero on masked pixels: w = Sigma~^{-1} / Xi~^{-1} diagonal
    from ``noise``; the physical map from ``physical_noise`` (Eq.
    "physical-noise-covariances"), or ``noise`` when the image has none."""
    n = exposure.geometry.nsamp
    w = np.asarray(exposure.noise.weights(n), float)
    valid = w > 0
    var_si = np.where(valid, 1.0 / np.where(valid, w, 1.0), 0.0)
    pn = getattr(exposure, "physical_noise", None)
    if pn is None:
        return w, var_si, var_si, "scene-independent"
    v = np.asarray(pn.variances(n), float)
    return w, var_si, np.where(valid, v, 0.0), "physical"


def _psd_solve(Delta, R):
    """Delta^+ R for a positive-semidefinite Delta: the ordinary solve when
    Delta is positive definite (Cholesky succeeds), else the pseudoinverse."""
    try:
        np.linalg.cholesky(Delta)
        return np.linalg.solve(Delta, R)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(Delta, hermitian=True) @ R


def _calibrated_weight(Delta, T_trans):
    """Eq. "flux-weight" on the valid pixels: Z = Delta^+ T_trans,
    script-G = T_trans^H Z (K x K template calibration matrix), omega =
    Z (script-G^{-1})[:, 0], information 1 / (script-G^{-1})^{11}."""
    T_trans = np.asarray(T_trans, float).reshape(Delta.shape[0], -1)
    Z = _psd_solve(Delta, T_trans)
    G = T_trans.T @ Z
    Ginv = np.linalg.inv(G)
    return Z @ Ginv[:, 0], G, float(1.0 / Ginv[0, 0])


def _baseline_information(theta, T_trans):
    """I^inf = 1 / [(script-G^inf)^{-1}]^{11}, script-G^inf = T_trans^H Theta^+ T_trans
    with a diagonal Theta (Eqs. "ideal-reference-weight", "ideal-reference-snr")."""
    T_trans = np.asarray(T_trans, float).reshape(theta.size, -1)
    G = T_trans.T @ (T_trans / theta[:, None])
    return float(1.0 / np.linalg.inv(G)[0, 0])


def _embed(vec, sel, n):
    out = np.zeros(n)
    out[sel] = vec
    return out


class _LinearMap:
    """The declared affine map u -> J u of a legacy geometry (positions and
    a Jacobian only)."""

    is_affine = True

    def __init__(self, J):
        self.matrix = np.asarray(J, float)
        self._inv = np.linalg.inv(self.matrix)

    def forward(self, u):
        return np.atleast_2d(np.asarray(u, float)) @ self.matrix.T

    def inverse(self, x):
        return np.atleast_2d(np.asarray(x, float)) @ self._inv.T


def _area(mapping, u, step):
    """j(u) = |det D Gamma(u)| (plane units^2 per detector px^2): exact for an
    affine map, the mapping's own ``area`` otherwise (analytic where its
    Jacobian is, else central differences of the exact map with the stamp's
    sample spacing as the step, as the operator's evaluator does)."""
    u = np.atleast_2d(np.asarray(u, float))
    M = getattr(mapping, "matrix", None)
    if getattr(mapping, "is_affine", False) and M is not None:
        return np.full(u.shape[0], abs(float(np.linalg.det(M))))
    area = getattr(mapping, "area", None)
    if area is not None:
        return np.asarray(area(u, step=step), float)
    steps = np.broadcast_to(np.asarray(step, float), (2,))
    hx, hy = float(steps[0]), float(steps[1])
    f = [np.asarray(mapping.forward(u + e), float) for e in
         (np.array([hx, 0.0]), np.array([-hx, 0.0]), np.array([0.0, hy]),
          np.array([0.0, -hy]))]
    dx, dy = (f[0] - f[1]) / (2 * hx), (f[2] - f[3]) / (2 * hy)
    return np.abs(dx[:, 0] * dy[:, 1] - dy[:, 0] * dx[:, 1])


def _has_epsf(transfer) -> bool:
    he = getattr(transfer, "has_epsf", None)
    if he is not None:
        return bool(he)
    return callable(getattr(transfer, "epsf_samples", None))


def _consistent(transfer, geometry):
    """The transfer placed for the geometry's WCS type
    (``undula.response.consistent_transfer``, the same pair the operator
    uses): equal types place the declared origin, different types use the
    supplied offset, and a missing one raises.  A transfer without
    an array (a function) is returned as it is; so is an older duck-typed
    transfer the rule cannot read (the AttributeError / TypeError guard)."""
    try:
        from .response import consistent_transfer
    except ImportError:                          # pragma: no cover
        return transfer
    try:
        return consistent_transfer(transfer, geometry)[0]
    except (AttributeError, TypeError):          # pragma: no cover
        return transfer


# ------------------------------------------------------ reference-only oracle
class DenseOracle:
    r"""Exact dense evaluation of the reference-only construction on one
    tile (paper Sec. 3; ``component=`` selects the physical or the
    scene-independent covariance pair, see the module docstring).

    Paper
    -----
    Sec. 3 (sec:estimator), Differencing with the Reference-Only Construction.
      modes  the mode set \mathcal F_L on the full coefficient grid (out-of-band columns zero)
               Eq. 9 (eq:modelist)
      self   dense A, H, \rho, Q, \Pi, \Delta|_I and the flux weight
               Eq. 28 (eq:gls-normal-equation), Eq. 32 (eq:regularized-reconstruction),
               Eq. 44 (eq:scene-covariance), Eq. 46 (eq:cd), Eq. 49 (eq:flux-weight)
    """

    def __init__(self, modes: ModeSet):
        self.modes = modes
        self.band = modes.band.ravel()
        self.nu = modes.freqs_flat                     # (side^2, 2)
        self._k = np.arange(-modes.kmax, modes.kmax + 1)

    # -- response rows ----------------------------------------------------
    def rows(self, transfer, geometry, method="auto") -> np.ndarray:
        r"""Dense (Nsamp, side^2) response matrix of one exposure,
        A[i, alpha] = W_i(nu_alpha) e^{2 pi i nu_alpha . x_i} (Eqs. "row",
        "static-centered-transfer").  ``method``: "auto" (the operator's
        choice: exact transport for an ePSF-carrying varying transfer and
        for any transfer on a non-affine geometry, func(nu @ J) otherwise),
        "exact" (brute-force transport, needs ``epsf_samples``) or
        "affine" (func(nu @ J), exact only on an affine geometry, and
        refused with a ValueError on a non-affine one: the geometry's
        single Jacobian would be a tile-centre approximation, which is
        not allowed).

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          transfer  the pixel's effective response kernel, through its transfer
                      Eq. 2 (eq:detector-sample), Eq. 4 (eq:kernel-transport)
          geometry  the anchors \bm x_i = \Gamma_{a_i}(\bm u_i) and the map \Gamma
                      Eq. 1 (eq:detector-to-shared)
          method    'exact' (quadrature of the transport) or 'affine' (no paper counterpart)
                      Eq. 3 (eq:scene-transport), Eq. 4 (eq:kernel-transport)
          returns   A_{i\alpha} (or B_{\ell\alpha}, \mathring B_{\ell\alpha}), in the centered
                      factorization  Eq. 12 (eq:row), Eq. 108 (eq:static-centered-transfer)
        Formula, Eq. 12 (eq:row): A_{i\alpha} := \int_{\Omega}K_i(\bm x)
          \exp\bigl(2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm x\bigr)\,\mathrm d^2x
        """
        active = geometry.receiver_mask
        if not np.all(active):
            # Select receiving equations only. Each retained row still uses
            # the oracle's independent, complete kernel integral.
            from copy import copy
            rows = np.zeros((geometry.nsamp, len(self.nu)), dtype=complex)
            if not np.any(active):
                return rows
            selected = copy(geometry)
            selected.positions = geometry.positions[active]
            selected.detector_positions = geometry.detector_positions[active]
            selected._receiver_mask = np.frombuffer(
                np.ones(int(active.sum()), bool).tobytes(), bool
            )
            W = self.centered_transfer(transfer, selected, method=method)
            rows[active] = W * np.exp(2j * np.pi * (selected.positions @ self.nu.T))
            return rows
        W = self.centered_transfer(transfer, geometry, method=method)
        phase = np.exp(2j * np.pi * (np.asarray(geometry.positions, float)
                                     @ self.nu.T))
        return W * phase

    def centered_transfer(self, transfer, geometry, method="auto") -> np.ndarray:
        r"""The centered transfer function W (Nsamp, side^2) of Eq.
        "static-centered-transfer", band-masked (see `rows`).

        Paper
        -----
        Sec. 5.1 (sec:workform), Computable Responses.
          transfer, geometry
                          as in `rows`
          returns         the centered transfer function W_{i\alpha} (science
                            pixels W_{\ell\alpha}), zero outside \mathcal F_L
                            Eq. 108 (eq:static-centered-transfer),
                            Eq. 110 (eq:science-centered-transfer)
        Formula, Eq. 108 (eq:static-centered-transfer): A_{i\alpha} =
          W_{i\alpha}\exp\bigl(2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm x_i\bigr), W_{i\alpha} :=
          \int_{\Omega-\bm x_i}K_i(\bm x_i+\bm s)
          \exp\bigl(2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm s\bigr)\,\mathrm d^2s
        """
        if method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
        tr = _consistent(transfer, geometry)
        if method == "auto":
            method = "exact" if self._uses_exact(tr, geometry) else "affine"
        if method == "exact":
            return self._exact_profile(tr, geometry)
        return self._affine_profile(tr, geometry)

    @property
    def profile_factor(self):
        raise AttributeError(
            "DenseOracle.profile_factor was renamed to DenseOracle.centered_transfer"
        )

    @staticmethod
    def _uses_exact(transfer, geometry) -> bool:
        affine = bool(getattr(geometry, "is_affine", True))
        epsf = _has_epsf(transfer)
        if getattr(geometry, "has_geometric_solid_angle", False):
            if not epsf:
                raise ValueError("explicit geometric solid angles require a sampled ePSF")
            return True
        varying = isinstance(transfer, VaryingTransfer)
        if varying and epsf:
            return True
        if affine:
            # an ePSF-only constant transfer has no func(nu @ J): transport it
            return (not varying and epsf
                    and getattr(transfer, "func", 0) is None)
        if not epsf:
            raise ValueError(
                "this transfer has no real-space ePSF (epsf_samples), so it "
                "cannot be transported through a non-affine detector-to-plane "
                "map (Eq. 'kernel-transport'); the oracle never substitutes a "
                "tile-centre Jacobian")
        return True

    def _affine_profile(self, transfer, geometry):
        if getattr(geometry, "has_geometric_solid_angle", False):
            raise ValueError(
                "method='affine' cannot omit independently declared geometric solid "
                "angles; use method='auto' or method='exact' with a sampled ePSF")
        if not bool(getattr(geometry, "is_affine", True)):
            raise ValueError(
                "method='affine' evaluates the centered transfer as P(J^T nu) with the "
                "geometry's single Jacobian J, which is exact only for an affine "
                "detector-to-plane map; this geometry's map is not affine.  Use "
                "method='exact' (the brute-force transport of Eq. 'kernel-transport', "
                "which needs the transfer's epsf_samples) or method='auto' "
                "(no tile-centre Jacobian)")
        nu_det = self.nu @ np.asarray(geometry.jacobian, float)
        if isinstance(transfer, VaryingTransfer):
            W = np.stack([np.asarray(transfer.func(x, nu_det))
                          for x in geometry.positions])
            return W * self.band[None, :]
        if hasattr(transfer, "affine_transfer"):
            W = transfer.affine_transfer(nu_det, geometry)
        else:
            W = transfer(nu_det)
        W = np.asarray(W) * self.band
        return np.repeat(W[None, :], geometry.nsamp, axis=0)

    @staticmethod
    def _transport_frame(transfer, geometry):
        mapping = getattr(geometry, "mapping", None)
        if mapping is not None:
            U = getattr(geometry, "detector_positions", None)
            if U is None:
                U = mapping.inverse(geometry.positions)
            return mapping, np.atleast_2d(np.asarray(U, float))
        m_tr = getattr(transfer, "mapping", None)
        if m_tr is not None:
            return m_tr, np.atleast_2d(np.asarray(m_tr.inverse(geometry.positions),
                                                  float))
        if isinstance(transfer, VaryingTransfer):
            raise ValueError("a position-dependent ePSF needs the geometry's "
                             "mapping and detector positions")
        m = _LinearMap(geometry.jacobian)
        return m, m.inverse(geometry.positions)

    def _exact_profile(self, transfer, geometry):
        """Brute-force quadrature of Eq. "kernel-transport" per pixel (see the
        module docstring); the exponential is factorized exactly over the
        integer mode grid, exp(2 pi i (kx sx + ky sy) / L) = Ex Ey."""
        if not callable(getattr(transfer, "epsf_samples", None)):
            raise ValueError("the exact transport needs the transfer's "
                             "epsf_samples(u)")
        mapping, U = self._transport_frame(transfer, geometry)
        L, k, side = float(self.modes.L), self._k, self.modes.side
        W = np.empty((U.shape[0], side, side), complex)
        for i, u in enumerate(U):
            d, v, ca = transfer.epsf_samples(u)
            d = np.asarray(d, float).reshape(-1, 2)
            v = np.asarray(v, float).ravel()
            ca = float(ca)
            h = getattr(transfer, "sample_spacing", (np.sqrt(ca), np.sqrt(ca)))
            uk = u[None, :] - d
            s = (np.asarray(mapping.forward(uk), float)
                 - np.asarray(mapping.forward(u[None, :]), float)[0])
            wk = v * ca * _area(mapping, uk, h)
            wk = wk / float(geometry.geometric_solid_angle(u[None, :], step=h)[0])
            ex = np.exp((2j * np.pi / L) * np.outer(k, s[:, 0]))
            ey = np.exp((2j * np.pi / L) * np.outer(k, s[:, 1]))
            W[i] = (ey * wk[None, :]) @ ex.T           # [iy, ix]
        return W.reshape(U.shape[0], -1) * self.band[None, :]

    # -- reference build --------------------------------------------------
    def fit(self, exposures, ridge_rel=1e-6, refine=0):
        r"""Regularized GLS fit f_{lam,k} = Q_{lam,k} rho (exposures = list of
        ReferenceExposure), lam = ridge_rel x mean band diagonal of H (the
        package's relative-ridge convention; ridge_rel = 0 is the exact
        choice H^+).  Caches H, rho, lam, Q, the literal k-round estimates
        ``f_rounds`` (Eq. "static-refinement"), H[Sigma] and the per-exposure
        rows.  Returns the coefficient grid (side, side).

        Paper
        -----
        Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing.
          exposures  the reference exposures: R_i, A_{i\alpha}, \widetilde\Sigma and \Sigma
                       Eq. 13 (eq:R-finite), Eq. 43 (eq:physical-noise-covariances)
          ridge_rel  \lambda over the mean band diagonal of H (0: the exact choice)
                       Eq. 30 (eq:static-ridged-normal-matrix), Eq. 29 (eq:scene-estimator)
          refine     k                                         Eq. 31 (eq:static-refinement)
          returns    \widehat f_{\lambda,k} (\widehat f_+ at \lambda=0), as a grid
                       Eq. 32 (eq:regularized-reconstruction), Eq. 29 (eq:scene-estimator)
          .H, .rho   H_{\alpha\beta}, \rho_\alpha              Eq. 28 (eq:gls-normal-equation)
          .Q         Q_{\lambda,k} (Q_+ = H^+ at \lambda=0)
                       Eq. 32 (eq:regularized-reconstruction), Eq. 29 (eq:scene-estimator)
          .f_rounds  \widehat f_{\lambda,0}, ..., \widehat f_{\lambda,k}
                       Eq. 31 (eq:static-refinement)
        Formula, Eq. 32 (eq:regularized-reconstruction): \widehat f_{\lambda,k}^{\,\alpha} =
          Q_{\lambda,k}^{\alpha\beta}\rho_\beta, Q_{\lambda,k} := H_\lambda^{-1}
          \sum_{\iota=0}^{k}(\lambda H_\lambda^{-1})^\iota
        """
        n2 = self.modes.side ** 2
        H = np.zeros((n2, n2), complex)
        H_sig = np.zeros((n2, n2), complex)
        rho = np.zeros(n2, complex)
        self._rows_cache, self._ref_var, self._ref_phys = [], [], []
        self.image_components = []
        for exp in exposures:
            A = self.rows(exp.transfer, exp.geometry)
            w, var_si, var_ph, comp = _variances(exp)
            y = np.asarray(exp.image, float).ravel()
            Ga = A.conj().T @ (w[:, None] * A)
            H += Ga
            H_sig += Ga if comp != "physical" else \
                A.conj().T @ ((w * w * var_ph)[:, None] * A)   # H[Sigma]
            rho += A.conj().T @ (w * y)
            self._rows_cache.append((A, w))
            self._ref_var.append(var_si)
            self._ref_phys.append(var_ph)
            self.image_components.append(comp)
        lam = ridge_rel * float(np.real(np.diag(H))[self.band].mean())
        self.H, self.rho, self.lam, self.refine = H, rho, lam, int(refine)
        self._H_sig = H_sig
        self.Q = regularized_solution_map(H, lam, refine)
        self.f_hat = self.Q @ rho
        self.f_rounds = (refinement_estimates(H, rho, lam, refine) if lam > 0
                         else [self.f_hat])
        return self.f_hat.reshape(self.modes.side, self.modes.side)

    def resolvent(self) -> np.ndarray:
        r"""(H + lam I)^{-1} (dense): the RETIRED single-solve surrogate at the
        scene-independent covariance (kept as a dense reference).

        Paper
        -----
        Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing.
          returns  H_\lambda^{-1} (= Q_{\lambda,0})
                     Eq. 30 (eq:static-ridged-normal-matrix), Eq. 32 (eq:regularized-reconstruction)
        Beyond the paper: as a covariance (the retired single-solve surrogate for \Pi) it has no
          paper counterpart; the paper's \Pi is Eq. 44 (eq:scene-covariance).
        """
        n2 = self.modes.side ** 2
        return np.linalg.inv(self.H + self.lam * np.eye(n2))

    def scene_cov(self, covariance="exact", component="physical") -> np.ndarray:
        r"""Pi of Eq. "scene-covariance": Q H[Sigma] Q ('physical'), Q H Q
        ('scene-independent'), or the retired surrogate H_lam^{-1}
        (covariance='surrogate').

        ``covariance`` selects the solution map and accepts only 'exact'
        or 'surrogate'.  Use ``component`` to select 'physical' or
        'scene-independent'; passing either word as ``covariance`` raises.

        Paper
        -----
        Sec. 3.3 (sec:noise-performance), Difference-Image Statistics.
          covariance  'exact': the paper's \Pi; 'surrogate': the retired H_\lambda^{-1}
                        Eq. 44 (eq:scene-covariance)
          component   'physical': \Sigma; 'scene-independent': \widetilde\Sigma
                        Eq. 43 (eq:physical-noise-covariances),
                        Eq. 60 (eq:practical-input-covariance-components)
          returns     \Pi^{\alpha\beta} = (Q H[\Sigma] Q)^{\alpha\beta}
                        Eq. 44 (eq:scene-covariance), Eq. 127 (eq:normal-matrix-of-covariance)
        Formula, Eq. 44 (eq:scene-covariance): \Pi^{\alpha\beta} =
          \operatorname{Cov}(\widehat f^\alpha,\widehat f^\beta\mid f) =
          G^{\alpha i}\Sigma_{ij}\left(G^{\beta j}\right)^*
        Beyond the paper: ``covariance='surrogate'`` (the retired single-solve surrogate
          H_\lambda^{-1} for \Pi) has no paper counterpart; the paper's \Pi is
          Eq. 44 (eq:scene-covariance).
        """
        if covariance not in ("exact", "surrogate"):
            raise ValueError("covariance must be 'exact' or 'surrogate'; use "
                             "component='physical' or 'scene-independent' to select "
                             f"the noise component (got {covariance!r})")
        comp = _component(component)
        if covariance == "surrogate":
            return self.resolvent()
        if comp == "scene-independent":
            Hc = self.H
        else:
            Hc = getattr(self, "_H_sig", None)
            if Hc is None:
                # a fit copied by hand leaves H[Sigma] behind; returning
                # Q H Q in its place would be the scene-independent truth
                # under the physical name
                raise AttributeError(
                    "this oracle holds no H[Sigma] (the fit was not run on it): "
                    "the physical scene covariance needs it.  For a second "
                    "science exposure on the same fit use DenseOracle.share_fit()")
        return self.Q @ Hc @ self.Q

    def share_fit(self) -> "DenseOracle":
        """A second oracle holding THIS oracle's reference fit -- the normal
        matrices H and H[Sigma], the ridge, the solution map, the fitted
        scene and the per-exposure caches -- for another science exposure
        differenced against the same fit (the two-epoch case of
        `flux_cross_covariance`).  Use it instead of copying attributes by
        hand, which leaves H[Sigma] behind."""
        other = DenseOracle(self.modes)
        for name in ("H", "_H_sig", "rho", "lam", "refine", "Q", "f_hat", "f_rounds",
                     "_rows_cache", "_ref_var", "_ref_phys", "image_components"):
            if hasattr(self, name):
                setattr(other, name, getattr(self, name))
        return other

    def mean_map(self) -> np.ndarray:
        r"""P = Q H = G A (Eq. "general-scene-mean").

        Paper
        -----
        Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing.
          returns  P^\alpha{}_\beta = Q^{\alpha\gamma}H_{\gamma\beta}
                     Eq. 37 (eq:general-scene-mean)
        Formula, Eq. 37 (eq:general-scene-mean): P^\alpha{}_{\beta} :=
          Q^{\alpha\gamma}H_{\gamma\beta} = G^{\alpha i}A_{i\beta}
        """
        return self.Q @ self.H

    # -- science products -------------------------------------------------
    def science_system(self, science):
        r"""Cache the science rows, transient rows, weights and variances.

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          science  science exposure b                        Eq. 14 (eq:S)
          returns  self, holding B_{\ell\alpha}, \mathring B_{\ell\alpha}, \widetilde\Xi and \Xi
                     Eq. 12 (eq:row), Eq. 60 (eq:practical-input-covariance-components),
                     Eq. 43 (eq:physical-noise-covariances)
        """
        self.B = self.rows(science.transfer, science.geometry)
        tr = science.transient_transfer
        self.B_tr = self.B if tr is None else self.rows(tr, science.geometry)
        w, var_si, var_ph, comp = _variances(science)
        self.w_si, self.xi_var, self.xi_phys = w, var_si, var_ph
        self.science_component = comp
        self.science = science
        return self

    def subtract(self, science):
        r"""The difference S - B f-hat of a science exposure on its pixels,
        at V = I (sets the science system first, `science_system`).

        Paper
        -----
        Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing.
          science  science exposure b: S_\ell                Eq. 14 (eq:S)
          returns  S_\ell - B_{\ell\alpha}\widehat f^\alpha, the difference at V=I
                     Eq. 39 (eq:rendered-scene-subtraction), Eq. 123 (eq:native-difference)
        Formula, Eq. 39 (eq:rendered-scene-subtraction): D_p := V_p{}^\ell(S_\ell -
          B_{\ell\alpha}\widehat f^\alpha)
        """
        self.science_system(science)
        y = np.asarray(science.image, float).ravel()
        return y - (self.B @ self.f_hat).real

    def template(self, x_adopted) -> np.ndarray:
        r"""Unit-flux transient template t(x_adopted) on the science pixels
        (x_adopted = the paper's x-check_{*,b}).

        Paper
        -----
        Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
          x_adopted  \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
          returns    \check t_\ell =
                       \mathring B_{\ell\alpha}\vartheta^\alpha(\check{\bm x}_{\star,b})
                       Eq. 15 (eq:joint-adopted-template), Eq. 14 (eq:S)
        Formula, Eq. 15 (eq:joint-adopted-template): \check t_\ell :=
          \mathring K_\ell(\check{\bm x}_{\star,b})
        """
        vartheta = self.modes.point_source(x_adopted).ravel()
        return (self.B_tr @ vartheta).real

    def template_triplet(self, x_adopted) -> np.ndarray:
        r"""(Nsamp, 3) adopted template triplet T of Eq. "joint-tangent-columns"
        (analytic dipoles).

        Paper
        -----
        Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
          x_adopted  \check{\bm x}_{\star,b}       Eq. 15 (eq:joint-adopted-template)
          returns    T_{\ell c}, analytic dipoles  Eq. 17 (eq:joint-tangent-columns)
        Formula, Eq. 17 (eq:joint-tangent-columns): T_{\ell 1} :=
          \mathring K_\ell(\check{\bm x}_{\star,b}) = \check t_\ell, T_{\ell 2} :=
          \partial_1\mathring K_\ell(\check{\bm x}_{\star,b}), T_{\ell 3} :=
          \partial_2\mathring K_\ell(\check{\bm x}_{\star,b})
        """
        C = triplet_coefficients(self.modes, x_adopted)
        return (self.B_tr @ C).real

    def _xi(self, component):
        """Xi (physical) or Xi~ (scene-independent) diagonal, 0 on masked."""
        comp = _component(component)
        if not hasattr(self, "xi_var"):          # science system set by hand
            w = self.w_si
            self.xi_var = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), 0.0)
        return getattr(self, "xi_phys", self.xi_var) if comp == "physical" \
            else self.xi_var

    def delta_cov(self, covariance="exact", component="physical"):
        r"""Dense difference covariance Delta = Xi + B Pi B^H over the VALID
        science pixels (Eq. "cd" at V = I; at the scene-independent pair it is
        script-C of Eq. "practical-background-covariance"); returns
        (Delta, sel) with sel the valid flat indices.

        Paper
        -----
        Sec. 3.3 (sec:noise-performance), Difference-Image Statistics.
          covariance  'exact': the paper's \Pi; 'surrogate': the retired H_\lambda^{-1}
                        Eq. 44 (eq:scene-covariance)
          component   'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                        Eq. 43 (eq:physical-noise-covariances),
                        Eq. 60 (eq:practical-input-covariance-components)
          returns     (\Delta|_I, sel): \Delta|_I = \Xi + B\Pi B^\dagger on the valid pixels
                        (\mathcal C at the scene-independent pair)
                        Eq. 46 (eq:cd), Eq. 62 (eq:practical-background-covariance)
        Formula, Eq. 46 (eq:cd): \Delta_{pq} := \operatorname{Cov}(D_p,D_q\mid f,F_b) =
          V_p{}^\ell\left[B_{\ell\alpha}\Pi^{\alpha\beta}B_{m\beta}^* +
          \Xi_{\ell m}\right]\left(V_q{}^m\right)^*
        Beyond the paper: ``covariance='surrogate'`` (the retired single-solve surrogate
          H_\lambda^{-1} for \Pi) has no paper counterpart; the paper's \Pi is
          Eq. 44 (eq:scene-covariance).
        """
        sel = np.flatnonzero(self.w_si > 0)
        Bv = self.B[sel]
        Pi = self.scene_cov(covariance, component)
        Delta = np.diag(self._xi(component)[sel]) + (Bv @ Pi @ Bv.conj().T).real
        return Delta, sel

    def covariance_solve(self, d, covariance="exact", component="physical"):
        r"""w = Delta^+ d on the valid pixels, zero on masked ones (the
        Z = Delta^+ T of Eq. "flux-weight" column by column; not a whitening).

        Paper
        -----
        Sec. 3.4 (sec:flux-statistics), Transient-Flux Statistics.
          d        a science-pixel vector, e.g. a template column T_{\ell c}
                     Eq. 17 (eq:joint-tangent-columns)
          returns  (\Delta|_I)^+d on the valid pixels: with d = T_{\ell c}, the column Z^p{}_c at
                     V=I  Eq. 49 (eq:flux-weight)
        """
        Delta, sel = self.delta_cov(covariance, component)
        w = np.zeros(self.w_si.size)
        w[sel] = _psd_solve(Delta, np.asarray(d, float).ravel()[sel])
        return w

    def flux_weight(self, x_adopted, component="physical",
                    covariance="exact"):
        r"""The calibrated weight of Eq. "flux-weight" at V = I (full pixel
        length, zero on masked pixels) on the adopted template triplet, its
        template calibration matrix script-G (3 x 3) and information
        1 / (script-G^{-1})^{11}.  With component="physical" (default) Delta
        is the physical covariance; "scene-independent" gives the weight at
        script-C.

        Paper
        -----
        Sec. 3.4 (sec:flux-statistics), Transient-Flux Statistics.
          x_adopted  \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    (\omega^p, \mathscr G_b, \mathcal I_b) at V=I
                       Eq. 49 (eq:flux-weight), Eq. 52 (eq:flux-variance)
        Formula, Eq. 49 (eq:flux-weight): \omega^p := Z^p{}_c\,(\mathscr G_b^{-1})^{c1},
          (\mathscr G_b)_{cc'} := \mathscr T_{pc}^*Z^p{}_{c'}, Z^p{}_c :=
          (\Delta^+)^{pq}\mathscr T_{qc}
        """
        Delta, sel = self.delta_cov(covariance, component)
        T = self.template_triplet(x_adopted)[sel]
        om, G, info = _calibrated_weight(Delta, T)
        return _embed(om, sel, self.w_si.size), G, info

    def scene_independent_weight(self, x_adopted,
                                 covariance="exact"):
        r"""The weight at the SCENE-INDEPENDENT covariance script-C (App. B, app:optimal-photometry,
        Eq. "om-optimal-weight" at the scene-independent pair).  Its quoted
        variance must be `flux_variance` (physical), not 1 / information.

        Paper
        -----
        App. B (app:optimal-photometry), Covariance-Aware Linear Photometry.
          x_adopted  \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
          returns    (\omega^p, \mathscr G, \mathcal I) at \Delta=\mathcal C
                       Eq. B8 (eq:om-optimal-weight), Eq. 62 (eq:practical-background-covariance)
        Beyond the paper: the paper's flux weight uses the physical
          \Delta (Eq. 49 (eq:flux-weight)); the weight at \mathcal C is the same prescription at
          another covariance, kept for comparison.
        """
        return self.flux_weight(x_adopted, component="scene-independent",
                                covariance=covariance)

    def flux_variance(self, omega, component="physical", covariance="exact"):
        r"""omega^H Delta omega (Eq. "om-moments") of any weight (full length),
        at the physical (default) or scene-independent covariance.

        Paper
        -----
        App. B (app:optimal-photometry), Covariance-Aware Linear Photometry.
          omega      any fixed weight \mathfrak u^p            Eq. B7 (eq:om-moments)
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    (\mathfrak u^p)^*\Delta_{pq}\mathfrak u^q at V=I
                       Eq. B7 (eq:om-moments), Eq. 52 (eq:flux-variance)
        """
        Delta, sel = self.delta_cov(covariance, component)
        om = np.asarray(omega, float).ravel()[sel]
        return float(om @ Delta @ om)

    def flux(self, D, x_adopted, covariance="exact",
             component="physical"):
        r"""(flux, sigma, snr, information, zeta) at ``x_adopted`` with the
        weight of Eq. "flux-weight" on the adopted template triplet.  flux =
        Re[omega^H D] (Eq. "flux-estimator"), sigma^2 =
        (script-G^{-1})^{11} (Eq. "flux-variance"), snr = flux I^{1/2} (Eq.
        "transient-snr" at the estimate), zeta of Eq. "snr-retention" against
        I^inf of Eqs. "ideal-reference-weight" / "ideal-reference-snr" at
        Theta = Xi of the same component, with the same calibration
        templates.

        Paper
        -----
        Sec. 3.4 (sec:flux-statistics), Transient-Flux Statistics.
          D              the difference D_p (here at V=I)  Eq. 39 (eq:rendered-scene-subtraction)
          x_adopted      \check{\bm x}_{\star,b}  Eq. 15 (eq:joint-adopted-template)
          component      'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma,
                           \widetilde\Xi
                           Eq. 43 (eq:physical-noise-covariances),
                           Eq. 60 (eq:practical-input-covariance-components)
          returns        (flux, sigma, snr, information, zeta):
            flux         \widehat F_b = \Re[(\omega^p)^*D_p]       Eq. 48 (eq:flux-estimator)
            sigma        [(\mathscr G_b^{-1})^{11}]^{1/2}          Eq. 52 (eq:flux-variance)
            snr          \widehat F_b\,\mathcal I_b^{1/2}, the observed significance (not
                           \mathscr N_b)  Eq. 53 (eq:transient-snr)
            information  \mathcal I_b                              Eq. 52 (eq:flux-variance)
            zeta         \zeta_b against \mathcal I_b^\infty at \Theta = \Xi (V=I)
                           Eq. 57 (eq:snr-retention), Eq. 55 (eq:ideal-reference-weight),
                           Eq. 56 (eq:ideal-reference-snr)
        Formula, Eq. 48 (eq:flux-estimator): \widehat F_b :=
          \Re\left[\left(\omega^p\right)^*D_p\right]
        Differs from the paper: ``snr`` uses the estimate \widehat F_b, while the S/N \mathscr N_b
          := F_b\mathcal I_b^{1/2} of Eq. 53 (eq:transient-snr) takes the true flux.
        """
        Delta, sel = self.delta_cov(covariance, component)
        T = self.template_triplet(x_adopted)[sel]
        om, _, info = _calibrated_weight(Delta, T)
        flux = float(om @ np.asarray(D, float).ravel()[sel])
        info_inf = _baseline_information(self._xi(component)[sel], T)
        return (flux, info ** -0.5, flux * np.sqrt(info), info,
                np.sqrt(info / info_inf))

    def flux_cross_covariance(self, other: "DenseOracle", x_b, x_bp,
                              covariance="exact",
                              component="physical"):
        r"""Cov(F-hat(b), F-hat(b')) for two science systems sharing THIS
        oracle's reference fit (Eq. "crossepoch", b != b': Delta(b, b') =
        B(b) Pi B(b')^H), with the triplet weights of Eq. "flux-weight".
        The b = b' case is refused: the variance is ``flux``.

        Paper
        -----
        Sec. 3.4 (sec:flux-statistics), Transient-Flux Statistics.
          other      the oracle of science exposure b' (same reference fit)
          x_b, x_bp  \check{\bm x}_{\star,b}, \check{\bm x}_{\star,b'}
                       Eq. 15 (eq:joint-adopted-template)
          returns    \operatorname{Cov}(\widehat F_b,\widehat F_{b'}), b \ne b', with \Delta(b,b') =
                       B(b)\Pi B(b')^\dagger at V=I  Eq. 58 (eq:crossepoch)
        Formula, Eq. 58 (eq:crossepoch): \operatorname{Cov}(\widehat F_b,\widehat F_{b'}) =
          \Re\{[\omega^p(b)]^*\Delta_{pq}(b,b')\,\omega^q(b')\}, \Delta_{pq}(b,b') :=
          \operatorname{Cov}(D_p(b),D_q(b'))
        """
        if other is self:
            raise ValueError("flux_cross_covariance is the b != b' form of Eq. "
                             "'crossepoch'; use flux() for the variance")
        Pi = self.scene_cov(covariance, component)
        om_b = self.flux_weight(x_b, component=component, covariance=covariance)[0]
        om_bp = other.flux_weight(x_bp, component=component, covariance=covariance)[0]
        v_b = self.B.conj().T @ om_b
        v_bp = other.B.conj().T @ om_bp
        return float(np.real(v_b.conj() @ (Pi @ v_bp)))


# ---------------------------------------------------------------- joint oracle
class DenseJointOracle:
    r"""Exact dense evaluation of the joint construction on one tile (paper
    Sec. 4).

    After ``fit`` the science exposures are indexed by their position in
    the list; ``rows_cache[b]`` holds the dense objects of exposure b:
    ``B``, ``B_tr``, ``w`` (Xi~^{-1} diagonal), ``S``, ``x_adopted``, the
    triplet ``triplet`` (Nsamp, 3) of Eq. "joint-tangent-columns", the
    profiled columns ``T`` (the same triplet), ``U`` = Xi~^{-1} T, the
    Gram matrix ``gram`` (calligraphic-G of Eq. "joint-deflated-precision")
    and ``gram_inv``, the weighting operator ``M`` (script-M, over ALL
    pixels, zero rows/cols on masked ones), the adopted template ``t``
    (the triplet's first column) and the variances ``xi_var`` (Xi~) and
    ``xi_phys`` (Xi).  Every fit profiles the adopted template triplet
    (K = 3); the single-template (K = 1) route is not part of this package.

    Paper
    -----
    Sec. 4 (sec:noref), Differencing with the Joint Construction.
      modes          the mode set \mathcal F_L on the full coefficient grid  Eq. 9 (eq:modelist)
      rows_cache[b]  ``B``, ``B_tr``: B_{\ell\alpha}, \mathring B_{\ell\alpha}  Eq. 12 (eq:row)
                     ``w``, ``xi_var``, ``xi_phys``: \widetilde\Xi^{-1}, \widetilde\Xi, \Xi
                       Eq. 60 (eq:practical-input-covariance-components),
                       Eq. 43 (eq:physical-noise-covariances)
                     ``triplet`` = ``T``: T_{\ell c}; ``t``: \check t_\ell
                       Eq. 17 (eq:joint-tangent-columns), Eq. 15 (eq:joint-adopted-template)
                     ``U``: \widetilde\Xi^{-1}T; ``gram``: \mathcal G; ``M``: \mathcal M
                       Eq. 74 (eq:joint-deflated-precision)
    """

    def __init__(self, modes: ModeSet):
        self.modes = modes
        self.base = DenseOracle(modes)
        self.band = self.base.band

    def rows(self, transfer, geometry, method="auto"):
        r"""Dense response matrix of one exposure (`DenseOracle.rows`).

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          returns  A_{i\alpha} or B_{\ell\alpha} (as `DenseOracle.rows`)
                     Eq. 12 (eq:row), Eq. 108 (eq:static-centered-transfer)
        """
        return self.base.rows(transfer, geometry, method=method)

    def centered_transfer(self, transfer, geometry, method="auto"):
        r"""The centered transfer function of one exposure (`DenseOracle.centered_transfer`).

        Paper
        -----
        Sec. 5.1 (sec:workform), Computable Responses.
          returns  the centered transfer function W_{i\alpha} (as `DenseOracle.centered_transfer`)
                     Eq. 108 (eq:static-centered-transfer), Eq. 110 (eq:science-centered-transfer)
        """
        return self.base.centered_transfer(transfer, geometry, method=method)

    @property
    def profile_factor(self):
        raise AttributeError(
            "DenseJointOracle.profile_factor was renamed to DenseJointOracle.centered_transfer"
        )

    def fit(self, references, sciences, positions, ridge_rel=1e-6,
            refine=0):
        r"""The joint fit f_{J,lam,k} = Q_J rho_J (Eqs. "joint-normal-objects",
        "joint-solution-map"; ridge_rel = 0: Q_{J,+} = H_J^+ of Eq.
        "joint-scene-solution"), every science exposure profiling the adopted
        template triplet (K = 3), as ``fit_joint`` does.  Caches
        ``f_rounds`` (Eq. "joint-refinement", literal recursion), the
        reconstruction maps G_R, G_b (Eq. "joint-reconstruction-maps") and Pi
        (physical, Eq. "joint-scene-covariance").

        Paper
        -----
        Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
          references     R_i, A_{i\alpha}, \widetilde\Sigma and \Sigma
                           Eq. 13 (eq:R-finite), Eq. 43 (eq:physical-noise-covariances)
          sciences       S_\ell(\mathscr b), B_{\ell\alpha}, \mathring B_{\ell\alpha},
                           \widetilde\Xi and \Xi
                           Eq. 19 (eq:S-extended), Eq. 43 (eq:physical-noise-covariances)
          positions      \check{\bm x}_{\star,\mathscr b}  Eq. 15 (eq:joint-adopted-template)
          ridge_rel      \lambda over the mean band diagonal of H_{\rm J} (0: the exact choice)
                           Eq. 81 (eq:joint-ridged-normal-matrix), Eq. 80 (eq:joint-scene-solution)
          refine         k                                         Eq. 82 (eq:joint-refinement)
          returns        \widehat f_{{\rm J},\lambda,k} (\widehat f_{{\rm J},+} at \lambda=0), as a
                           grid  Eq. 83 (eq:joint-solution-map), Eq. 80 (eq:joint-scene-solution)
          .H, .rho       (H_{\rm J})_{\alpha\beta}, (\rho_{\rm J})_\alpha
                           Eq. 79 (eq:joint-normal-objects)
          .Q, .f_rounds  Q_{{\rm J},\lambda,k}; \widehat f_{{\rm J},\lambda,\iota}
                           Eq. 83 (eq:joint-solution-map), Eq. 82 (eq:joint-refinement)
          .G_R, .G_b     G_{\rm R}, G_{\mathscr b}  Eq. 87 (eq:joint-reconstruction-maps)
          .Pi            \Pi_{\rm J} (physical)  Eq. 94 (eq:joint-scene-covariance)
        Formula, Eq. 83 (eq:joint-solution-map): \widehat f_{{\rm J},\lambda,k}^{\,\alpha} =
          Q_{{\rm J},\lambda,k}^{\alpha\beta}(\rho_{\rm J})_\beta, Q_{{\rm J},\lambda,k} :=
          H_{{\rm J},\lambda}^{-1} \sum_{\iota=0}^{k}(\lambda H_{{\rm J},\lambda}^{-1})^{\iota}
        """
        K = 3
        self.n_columns = K
        n2 = self.modes.side ** 2
        pos = np.asarray(positions, float)
        if pos.ndim == 1:
            pos = np.repeat(pos[None, :], len(sciences), axis=0)
        H = np.zeros((n2, n2), complex)
        rho = np.zeros(n2, complex)
        self.ref_cache, self._ref_var, self._ref_phys = [], [], []
        self.image_components = []
        for exp in references:
            A = self.rows(exp.transfer, exp.geometry)
            w, var_si, var_ph, comp = _variances(exp)
            y = np.asarray(exp.image, float).ravel()
            H += A.conj().T @ (w[:, None] * A)
            rho += A.conj().T @ (w * y)
            self.ref_cache.append((A, w))
            self._ref_var.append(var_si)
            self._ref_phys.append(var_ph)
            self.image_components.append(comp)
        self.H_ref = H.copy()
        self.rows_cache = []
        for s, x_adopted in zip(sciences, pos):
            B = self.rows(s.transfer, s.geometry)
            B_tr = (B if s.transient_transfer is None
                    else self.rows(s.transient_transfer, s.geometry))
            w, var_si, var_ph, comp = _variances(s)
            S = np.asarray(s.image, float).ravel()
            triplet = (B_tr @ triplet_coefficients(self.modes, x_adopted)).real
            t = triplet[:, 0]                          # the adopted template t-check
            T = triplet                                # the profiled columns (K = 3)
            U = w[:, None] * T                         # Xi~^{-1} T
            gram = T.T @ U                             # calligraphic G
            gram_inv = np.linalg.inv(gram)
            M = np.diag(w) - U @ gram_inv @ U.T        # script-M
            H += B.conj().T @ M @ B
            rho += B.conj().T @ (M @ S)
            self.rows_cache.append(dict(
                B=B, B_tr=B_tr, w=w, t=t, M=M, S=S, x_adopted=x_adopted, T=T, U=U,
                gram=gram, gram_inv=gram_inv, triplet=triplet, n_columns=K,
                xi_var=var_si, xi_phys=var_ph))
            self.image_components.append(comp)
        lam = ridge_rel * float(np.real(np.diag(H))[self.band].mean())
        self.H, self.lam, self.refine = H, lam, int(refine)
        self.rho = rho
        self.Q = regularized_solution_map(H, lam, refine)
        self.f_hat = self.Q @ rho
        self.f_rounds = (refinement_estimates(H, rho, lam, refine) if lam > 0
                         else [self.f_hat])
        self.G_R = [self.Q @ A.conj().T @ np.diag(w) for A, w in self.ref_cache]
        self.G_b = [self.Q @ c["B"].conj().T @ c["M"] for c in self.rows_cache]
        self._Pi = {}
        self.Pi = self.scene_cov("physical")
        return self.f_hat.reshape(self.modes.side, self.modes.side)

    def mean_map(self):
        r"""P_J = Q_J H_J (dense), the mean map of the joint fit.

        Paper
        -----
        Sec. 4.2 (sec:joint-noise-performance), Difference-Image Statistics.
          returns  (P_{\rm J})^\alpha{}_\beta = Q_{\rm J}^{\alpha\gamma}(H_{\rm J})_{\gamma\beta}
                     Eq. 89 (eq:joint-scene-mean)
        Formula, Eq. 89 (eq:joint-scene-mean): (P_{\rm J})^\alpha{}_{\beta} :=
          Q_{\rm J}^{\alpha\gamma}(H_{\rm J})_{\gamma\beta}
        """
        return self.Q @ self.H

    def subtract(self, b: int):
        r"""The joint difference S - B f-hat_J of member b on its pixels, at
        V = I.

        Paper
        -----
        Sec. 4.2 (sec:joint-noise-performance), Difference-Image Statistics.
          b        the index of the science exposure being differenced
          returns  S_\ell - B_{\ell\alpha}\widehat f_{\rm J}^{\alpha}, the joint difference at V=I
                     Eq. 92 (eq:joint-difference), Eq. 123 (eq:native-difference)
        Formula, Eq. 92 (eq:joint-difference): (D_{\rm J})_p := V_p{}^\ell\bigl(S_\ell -
          B_{\ell\alpha}\widehat f_{\rm J}^{\alpha}\bigr)
        """
        c = self.rows_cache[b]
        return c["S"] - (c["B"] @ self.f_hat).real

    def template(self, b: int, x_adopted=None):
        r"""Unit-flux adopted template of member b at ``x_adopted`` (default:
        the adopted position of the fit).

        Paper
        -----
        Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
          b          the index of science exposure b
          x_adopted  \check{\bm x}_{\star,b} (default: the adopted position of the fit)
                       Eq. 15 (eq:joint-adopted-template)
          returns    \check t_\ell =
                       \mathring B_{\ell\alpha}\vartheta^\alpha(\check{\bm x}_{\star,b})
                       Eq. 15 (eq:joint-adopted-template), Eq. 10 (eq:scenespace)
        """
        c = self.rows_cache[b]
        if x_adopted is None:
            return c["t"]
        return (c["B_tr"] @ self.modes.point_source(x_adopted).ravel()).real

    def template_triplet(self, b: int, x_adopted=None):
        r"""(Nsamp, 3) triplet of exposure b at ``x_adopted`` (default its
        adopted position): Eq. "joint-tangent-columns", analytic dipoles.

        Paper
        -----
        Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
          b          the index of science exposure b
          x_adopted  \check{\bm x}_{\star,b}          Eq. 15 (eq:joint-adopted-template)
          returns    T_{\ell c}, analytic dipoles     Eq. 17 (eq:joint-tangent-columns)
        Formula, Eq. 17 (eq:joint-tangent-columns): T_{\ell 1} :=
          \mathring K_\ell(\check{\bm x}_{\star,b}) = \check t_\ell, T_{\ell 2} :=
          \partial_1\mathring K_\ell(\check{\bm x}_{\star,b}), T_{\ell 3} :=
          \partial_2\mathring K_\ell(\check{\bm x}_{\star,b})
        """
        c = self.rows_cache[b]
        if x_adopted is None:
            return c["triplet"]
        return (c["B_tr"] @ triplet_coefficients(self.modes, x_adopted)).real

    def _xi(self, b, component):
        c = self.rows_cache[b]
        return c["xi_phys"] if _component(component) == "physical" else c["xi_var"]

    def scene_cov(self, component="physical"):
        r"""Pi_J = sum_a G_R Sigma G_R^H + sum_b G_b Xi(b) G_b^H (Eq.
        "joint-scene-covariance") at the physical or scene-independent pair.

        Paper
        -----
        Sec. 4.2 (sec:joint-noise-performance), Difference-Image Statistics.
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    \Pi_{\rm J}^{\alpha\beta}                 Eq. 94 (eq:joint-scene-covariance)
        Formula, Eq. 94 (eq:joint-scene-covariance): \Pi_{\rm J}^{\alpha\beta} =
          G_{\rm R}^{\alpha i}\Sigma_{ij}(G_{\rm R}^{\beta j})^* + \sum_{\mathscr b\in\mathcal B}
          G_{\mathscr b}^{\alpha\ell}\,\Xi_{\ell m}(\mathscr b)\,(G_{\mathscr b}^{\beta m})^*
        """
        comp = _component(component)
        if comp not in self._Pi:
            ref = self._ref_phys if comp == "physical" else self._ref_var
            Pi = sum((G * v[None, :]) @ G.conj().T
                     for G, v in zip(self.G_R, ref))
            for b, G in enumerate(self.G_b):
                Pi = Pi + (G * self._xi(b, comp)[None, :]) @ G.conj().T
            self._Pi[comp] = Pi
        return self._Pi[comp]

    def cross_cov(self, b: int, component="physical"):
        r"""Upsilon_J(b) = Xi(b) G_b^H (Eq. "joint-cross-covariance") over ALL
        pixels (zero rows on masked pixels).

        Paper
        -----
        Sec. 4.2 (sec:joint-noise-performance), Difference-Image Statistics.
          b          the index of science exposure b
          component  'physical': \Xi; 'scene-independent': \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    \Upsilon_{{\rm J},\ell}{}^{\beta} over all pixels
                       Eq. 95 (eq:joint-cross-covariance)
        Formula, Eq. 95 (eq:joint-cross-covariance): \Upsilon_{{\rm J},\ell}{}^{\beta} :=
          \operatorname{Cov}(S_\ell,\widehat f_{\rm J}^{\beta}\mid f,\{F_{\mathscr b}\}) =
          \Xi_{\ell m}(G_b^{\beta m})^*
        """
        return self._xi(b, component)[:, None] * self.G_b[b].conj().T

    def delta_cov(self, b: int, component="physical"):
        r"""Dense Delta_J(b) (Eq. "joint-cd" at V = I, both negative cross
        terms) over the VALID pixels of exposure b; at the scene-independent
        pair it is script-C_J (Eq. "joint-background-covariance").  Returns
        (Delta, sel).

        Paper
        -----
        Sec. 4.2 (sec:joint-noise-performance), Difference-Image Statistics.
          b          the index of science exposure b
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    (\Delta_{\rm J}|_I, sel) on the valid pixels (\mathcal C_{\rm J} at the
                       scene-independent pair)
                       Eq. 96 (eq:joint-cd), Eq. 104 (eq:joint-background-covariance)
        Formula, Eq. 96 (eq:joint-cd): (\Delta_{\rm J})_{pq} :=
          \operatorname{Cov}\bigl((D_{\rm J})_p,(D_{\rm J})_q\mid f,\{F_{\mathscr b}\}\bigr) =
          V_p{}^\ell\bigl[B_{\ell\alpha}\Pi_{\rm J}^{\alpha\beta}B_{m\beta}^* -
          \Upsilon_{{\rm J},\ell}{}^{\beta}B_{m\beta}^* -
          B_{\ell\alpha}(\Upsilon_{{\rm J},m}{}^{\alpha})^* +
          \Xi_{\ell m}\bigr]\bigl(V_q{}^m\bigr)^*
        """
        c = self.rows_cache[b]
        sel = np.flatnonzero(c["w"] > 0)
        B = c["B"][sel]
        Ups = self.cross_cov(b, component)[sel]
        Delta = (np.diag(self._xi(b, component)[sel])
                 + B @ self.scene_cov(component) @ B.conj().T
                 - Ups @ B.conj().T - B @ Ups.conj().T)
        return Delta.real, sel

    def covariance_solve(self, b: int, d, component="physical"):
        r"""w = Delta_J(b)^+ d on the valid pixels of member b, zero on masked
        ones (a covariance solve, not the whitening).

        Paper
        -----
        Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux Statistics.
          b        the index of science exposure b
          d        a science-pixel vector, e.g. a template column T_{\ell c}
                     Eq. 17 (eq:joint-tangent-columns)
          returns  (\Delta_{\rm J}|_I)^+d on the valid pixels: with d = T_{\ell c}, the column
                     (Z_{\rm J})^p{}_c at V=I  Eq. 98 (eq:joint-flux-weight)
        """
        Delta, sel = self.delta_cov(b, component)
        w = np.zeros(self.rows_cache[b]["w"].size)
        w[sel] = _psd_solve(Delta, np.asarray(d, float).ravel()[sel])
        return w

    def flux_weight(self, b: int, x_adopted=None,
                    component="physical"):
        r"""The calibrated weight of Eq. "joint-flux-weight" at V = I (full
        length) on the adopted template triplet, its template calibration
        matrix script-G_J and information; physical Delta_J by default.

        Paper
        -----
        Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux Statistics.
          b          the index of science exposure b
          x_adopted  \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    (\omega_{\rm J}^p, \mathscr G_{{\rm J},b}, \mathcal I_{{\rm J},b}) at V=I
                       Eq. 98 (eq:joint-flux-weight), Eq. 100 (eq:joint-flux-variance)
        Formula, Eq. 98 (eq:joint-flux-weight): \omega_{\rm J}^p :=
          (Z_{\rm J})^p{}_c\,(\mathscr G_{{\rm J},b}^{-1})^{c1}, (\mathscr G_{{\rm J},b})_{cc'} :=
          \mathscr T_{pc}^*(Z_{\rm J})^p{}_{c'}, (Z_{\rm J})^p{}_c :=
          (\Delta_{\rm J}^+)^{pq}\mathscr T_{qc}
        """
        Delta, sel = self.delta_cov(b, component)
        T = self.template_triplet(b, x_adopted)[sel]
        om, G, info = _calibrated_weight(Delta, T)
        return _embed(om, sel, self.rows_cache[b]["w"].size), G, info

    def scene_independent_weight(self, b: int, x_adopted=None,):
        r"""The weight at the scene-independent covariance script-C_J, under
        its own name (see `DenseOracle.scene_independent_weight`).

        Paper
        -----
        App. B (app:optimal-photometry), Covariance-Aware Linear Photometry.
          b          the index of science exposure b
          x_adopted  \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
          returns    (\omega^p, \mathscr G, \mathcal I) at \Delta=\mathcal C_{\rm J}
                       Eq. B8 (eq:om-optimal-weight), Eq. 104 (eq:joint-background-covariance)
        Beyond the paper: the paper's joint flux weight uses the physical \Delta_{\rm J}
          (Eq. 98 (eq:joint-flux-weight)); the weight at \mathcal C_{\rm J} is the same prescription
          at another covariance, kept for comparison.
        """
        return self.flux_weight(b, x_adopted, component="scene-independent")

    def flux_variance(self, b: int, omega, component="physical"):
        r"""omega^H Delta_J(b) omega of any weight (full length).

        Paper
        -----
        App. B (app:optimal-photometry), Covariance-Aware Linear Photometry.
          b          the index of science exposure b
          omega      any fixed weight \mathfrak u^p            Eq. B7 (eq:om-moments)
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    (\mathfrak u^p)^*(\Delta_{\rm J})_{pq}\mathfrak u^q at V=I
                       Eq. B7 (eq:om-moments), Eq. 100 (eq:joint-flux-variance)
        """
        Delta, sel = self.delta_cov(b, component)
        om = np.asarray(omega, float).ravel()[sel]
        return float(om @ Delta @ om)

    def flux(self, b: int, D, x_adopted=None,
             component="physical"):
        r"""(flux, sigma, snr, I, zeta) with the weight of Eq.
        "joint-flux-weight" on the adopted template triplet, Eqs.
        "joint-flux-estimator", "joint-flux-variance", "joint-snr-retention".

        Paper
        -----
        Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux Statistics.
          b          the index of science exposure b
          D          the joint difference (D_{\rm J})_p (here at V=I)  Eq. 92 (eq:joint-difference)
          x_adopted  \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    (flux, sigma, snr, I, zeta):
            flux     \widehat F_{{\rm J},b} = \Re[(\omega_{\rm J}^p)^*(D_{\rm J})_p]
                       Eq. 97 (eq:joint-flux-estimator), Eq. 98 (eq:joint-flux-weight)
            sigma    [(\mathscr G_{{\rm J},b}^{-1})^{11}]^{1/2}  Eq. 100 (eq:joint-flux-variance)
            snr      \widehat F_{{\rm J},b}\,\mathcal I_{{\rm J},b}^{1/2}, the observed significance
                       (not \mathscr N_{{\rm J},b})  Eq. 101 (eq:joint-transient-snr)
            I        \mathcal I_{{\rm J},b}                    Eq. 100 (eq:joint-flux-variance)
            zeta     \zeta_{{\rm J},b} against \mathcal I_b^\infty at \Theta = \Xi (V=I)
                       Eq. 102 (eq:joint-snr-retention), Eq. 55 (eq:ideal-reference-weight),
                       Eq. 56 (eq:ideal-reference-snr)
        Formula, Eq. 97 (eq:joint-flux-estimator): \widehat F_{{\rm J},b} :=
          \Re\left[(\omega_{\rm J}^p)^*(D_{\rm J})_p\right]
        Differs from the paper: ``snr`` uses the estimate \widehat F_{{\rm J},b}, while the S/N
          \mathscr N_{{\rm J},b} := F_b\mathcal I_{{\rm J},b}^{1/2} of
          Eq. 101 (eq:joint-transient-snr) takes the true flux.
        """
        Delta, sel = self.delta_cov(b, component)
        T = self.template_triplet(b, x_adopted)[sel]
        om, _, info = _calibrated_weight(Delta, T)
        flux = float(om @ np.asarray(D, float).ravel()[sel])
        info_inf = _baseline_information(self._xi(b, component)[sel], T)
        return (flux, info ** -0.5, flux * np.sqrt(info), info,
                np.sqrt(info / info_inf))

    def template_weight(self, b: int):
        r"""The template weight at Xi~ (full length): the profiled
        U calG^{-1} e_1 of the triplet (the flux row of the profiled
        amplitudes, ``WeightedScienceExposure.profiled_weight``).

        Paper
        -----
        Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
          b        the index of science exposure b
          returns  \widetilde\Xi^{-1}T(\mathcal G^{-1})^{c1} (full length)
                     Eq. 74 (eq:joint-deflated-precision)
        Beyond the paper: the \widetilde\Xi-metric template weight
          \widetilde\Xi^{-1}T(\mathcal G^{-1})^{c1}, with the Gram matrix \mathcal G of
          Eq. 74 (eq:joint-deflated-precision) (the flux row of the amplitudes that attain the inner
          minimum of Eq. 73 (eq:joint-inner-minimum)), is not a photometric weight of the paper.
        """
        c = self.rows_cache[b]
        T = c["triplet"]
        U = c["w"][:, None] * T
        return U @ np.linalg.inv(T.T @ U)[:, 0]

    def flux_template_weight(self, b: int, D,
                             component="physical"):
        r"""Template-weight photometry (`template_weight`): (flux, sigma, snr,
        I, zeta) with the exact variance omega^H Delta_J omega (Eq.
        "om-moments"), I = 1 / variance, zeta against the baseline of the
        same (triplet) columns at Theta = Xi of the component.

        Paper
        -----
        Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux Statistics.
          b          the index of science exposure b
          D          the joint difference (D_{\rm J})_p (here at V=I)  Eq. 92 (eq:joint-difference)
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    (flux, sigma, snr, I, zeta) of the template weight \mathfrak u:
                       \widehat F[\mathfrak u] and the variance
                       (\mathfrak u^p)^*(\Delta_{\rm J})_{pq}\mathfrak u^q
                       Eq. B6 (eq:om-estimator-class), Eq. B7 (eq:om-moments)
        Beyond the paper: the \widetilde\Xi-metric template weight
          \widetilde\Xi^{-1}T(\mathcal G^{-1})^{c1}, with the Gram matrix \mathcal G of
          Eq. 74 (eq:joint-deflated-precision) (the flux row of the amplitudes that attain the inner
          minimum of Eq. 73 (eq:joint-inner-minimum)), is not a photometric weight of the paper.
        """
        om = self.template_weight(b)
        Delta, sel = self.delta_cov(b, component)
        var = float(om[sel] @ Delta @ om[sel])
        flux = float(om @ np.asarray(D, float).ravel())
        info = 1.0 / var
        T = self.rows_cache[b]["triplet"][sel]
        info_inf = _baseline_information(self._xi(b, component)[sel], T)
        return (flux, np.sqrt(var), flux / np.sqrt(var), info,
                np.sqrt(info / info_inf))

    def profiled_amplitudes(self, b: int, D=None):
        r"""The profiled amplitudes Phi-hat_b = calG^{-1} T^H Xi~^{-1} D of Eq.
        "joint-inner-minimum" at the fitted scene (D = S - B f-hat_J by
        default), over the fit's K columns; Phi-hat^1 is the template-weight
        flux of the profiled columns.

        Paper
        -----
        Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
          b        the index of science exposure b
          D        S_\ell - B_{\ell\alpha}g^\alpha (default g = \widehat f_{\rm J})
                     Eq. 71 (eq:joint-objective)
          returns  the amplitudes \varPhi^c that attain the inner minimum,
                     (\mathcal G^{-1})^{cc'}T_{\ell c'}^*(\widetilde\Xi^{-1})^{\ell m}D_m
                     Eq. 73 (eq:joint-inner-minimum), Eq. 74 (eq:joint-deflated-precision)
        """
        c = self.rows_cache[b]
        D = self.subtract(b) if D is None else np.asarray(D, float).ravel()
        return c["gram_inv"] @ (c["U"].T @ D)

    def omega(self, b: int, x_adopted=None, weight="optimal",
              component="physical"):
        r"""The weight of member b on the adopted template triplet: 'optimal'
        = Eq. "joint-flux-weight", 'template' = `template_weight`.

        Paper
        -----
        Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux Statistics.
          b          the index of science exposure b
          x_adopted  \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
          weight     'optimal': \omega_{\rm J}^p; 'template': the template weight
                       Eq. 98 (eq:joint-flux-weight)
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    the calibrated weight (full length)
                       Eq. 98 (eq:joint-flux-weight), Eq. 50 (eq:flux-weight-calibration)
        Beyond the paper: ``weight='template'``: the \widetilde\Xi-metric template weight
          \widetilde\Xi^{-1}T(\mathcal G^{-1})^{c1}, with the Gram matrix \mathcal G of
          Eq. 74 (eq:joint-deflated-precision) (the flux row of the amplitudes that attain the inner
          minimum of Eq. 73 (eq:joint-inner-minimum)), is not a photometric weight of the paper.
        """
        if weight == "template":
            return self.template_weight(b)
        return self.flux_weight(b, x_adopted, component=component)[0]

    def flux_cross_covariance(self, b: int, bp: int, x_b=None, x_bp=None,
                              weight="optimal",
                              component="physical"):
        r"""Cov(F-hat(b), F-hat(b')) of two joint-fit members, Eq.
        "joint-crossepoch" for b != b': Delta_J(b, b') = B(b) Pi_J B(b')^H -
        Upsilon_J(b) B(b')^H - B(b) Upsilon_J(b')^H.  b = b' is refused (the
        variance is ``flux``).

        Paper
        -----
        Sec. 4.3 (sec:joint-flux-statistics), Transient-Flux Statistics.
          b, bp      two science exposures b \ne b' of the joint fit
          x_b, x_bp  \check{\bm x}_{\star,b}, \check{\bm x}_{\star,b'}
                       Eq. 15 (eq:joint-adopted-template)
          weight     'optimal': \omega_{\rm J}^p; 'template': the template weight
                       Eq. 98 (eq:joint-flux-weight)
          component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                       Eq. 43 (eq:physical-noise-covariances),
                       Eq. 60 (eq:practical-input-covariance-components)
          returns    \operatorname{Cov}(\widehat F_{{\rm J},b},\widehat F_{{\rm J},b'}), with
                       \Delta_{\rm J}(b,b') = B(b)\Pi_{\rm J}B(b')^\dagger -
                       \Upsilon_{\rm J}(b)B(b')^\dagger - B(b)\Upsilon_{\rm J}(b')^\dagger at V=I
                       Eq. 103 (eq:joint-crossepoch), Eq. 94 (eq:joint-scene-covariance),
                       Eq. 95 (eq:joint-cross-covariance)
        Formula, Eq. 103 (eq:joint-crossepoch):
          \operatorname{Cov}(\widehat F_{{\rm J},b},\widehat F_{{\rm J},b'}) =
          \Re\{[\omega_{\rm J}^p(b)]^*(\Delta_{\rm J})_{pq}(b,b')\,\omega_{\rm J}^q(b')\}
        Beyond the paper: ``weight='template'``: the \widetilde\Xi-metric template weight
          \widetilde\Xi^{-1}T(\mathcal G^{-1})^{c1}, with the Gram matrix \mathcal G of
          Eq. 74 (eq:joint-deflated-precision) (the flux row of the amplitudes that attain the inner
          minimum of Eq. 73 (eq:joint-inner-minimum)), is not a photometric weight of the paper.
        """
        if b == bp:
            raise ValueError("flux_cross_covariance is the b != b' form of Eq. "
                             "'joint-crossepoch'; use flux() for the variance")
        cb, cbp = self.rows_cache[b], self.rows_cache[bp]
        om_b = self.omega(b, x_b, weight, component=component)
        om_bp = self.omega(bp, x_bp, weight, component=component)
        Bb, Bbp = cb["B"], cbp["B"]
        block = (Bb @ self.scene_cov(component) @ Bbp.conj().T
                 - self.cross_cov(b, component) @ Bbp.conj().T
                 - Bb @ self.cross_cov(bp, component).conj().T)
        return float(np.real(om_b.conj() @ block @ om_bp))
