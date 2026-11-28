"""The joint construction: static-scene fit using all exposures
(paper Sec. 4; its computable implementation is Sec. 5.3-5.4).

The static scene is fitted from the reference AND the science pixels
together.  For each science exposure b the transient enters through the
ADOPTED TEMPLATE TRIPLET T_{lc}, c in {1, 2, 3} (paper Sec. 2.3,
Eq. "joint-tangent-columns"): the adopted template t-check = K-ring at the
adopted position x-check_{*,b}, and the two dipole images partial_1 K-ring,
partial_2 K-ring, the partial derivatives of the transient kernel at that
position.  The three amplitudes A_b^c = (F_b, F_b d_{b,1}, F_b d_{b,2})
(Eq. "S-extended"; the paper's script A) enter the joint GLS objective
(Eq. "joint-objective") as free trial amplitudes varPhi_{script-b}, one
triple per science exposure, and are profiled out exactly
by the WEIGHTING OPERATOR (paper: the calligraphic M)

    M := Xi~^{-1} - Xi~^{-1} T G^{-1} T^dagger Xi~^{-1},
    G_{cc'} := T_c^dagger Xi~^{-1} T_c'   (the K x K Gram matrix: the
               paper's calligraphic G, not the template calibration
               matrix script-G of the photometry),

Eq. "joint-deflated-precision".  In plain words, M is the science
exposure's inverse scene-independent covariance Xi~^{-1} with the
triplet's pixel directions removed: it satisfies M T_c = 0 for every c
and M >= 0 (Eq. "joint-deflation-properties"), so a science exposure
constrains the scene through every weighted pixel direction EXCEPT the
K = 3 pixel directions the triplet can explain, and neither the
transient nor a first-order error of its adopted position can
contaminate the fit.  The triplet is the only supported template set:
the single-template (K = 1) operator Xi~^{-1} - u u^dagger / gram_11
(``nuisance=None``) is not part of the paper's template set and has been
removed.

Code names (this module and ``undula.photometry``): a
`WeightedScienceExposure` is one science exposure of the joint fit with
its weighting operator M (``apply_weighting_operator``); a
`JointSceneModel` holds them in ``weighted_science_exposures``, in the
order of its ``sciences`` (``science_index`` finds an exposure).  ``T``
is the triplet as an (Nsamp, 3) array, ``U = Xi~^{-1} T``, ``gram`` /
``gram_inv`` the 3 x 3 Gram matrix calligraphic-G of
Eq. "joint-deflated-precision" and its inverse. ``columns`` =
["flux", "dx", "dy"] names the adopted flux template and its two dipole
images. The triplet is fixed; no template-set selector is accepted.

The joint weighted normal equation H_J f = rho_J (Eq. "joint-normal-equation")
has

    H_J   = H   + sum_{script-b} B(script-b)^dagger M(script-b) B(script-b),
    rho_J = rho + sum_{script-b} B(script-b)^dagger M(script-b) S(script-b),

(Eq. "joint-normal-objects"), i.e. the reference-only pair plus one
weighted term per science exposure (script-b, the paper's family label,
runs over every fitted science exposure; an italic b is always the one
differenced).  The matrix-free action of H_J
(Eq. "static-matrix-free-action"; Table 1 action S2 = S1, R3, R4)
extends the reference-only
action by one forward / weighting-operator / adjoint sequence per
science exposure -- a type-2 NUFFT, a per-pixel weighting with a rank-K
subtraction (the K x K solve of Sec. 5.3, applied as the precomputed
``gram_inv``), and a type-1 NUFFT -- and the same ridge +
iterated-Tikhonov workflow with Jacobi preconditioner diag(H_{J,lam})
and warm starts (Eqs. "joint-ridged-normal-matrix" /
"joint-refinement", Sec. 5.3; actions S4 and S6) delivers
f-hat_{J,lam,k} = Q_{J,lam,k} rho_J (Eq. "joint-solution-map").

Downstream, the joint fit f-hat_J = Q_J rho_J
(Eq. "joint-linear-reconstruction") is a scene-blind linear map of
reference and science pixels jointly, with the reconstruction maps
G_R = Q_J A^dagger Sigma~^{-1} and
G_{script-b} = Q_J B(script-b)^dagger M(script-b) of
Eq. "joint-reconstruction-maps" (never formed in production); the
template protection G_{script-b} T_c = 0
(Eq. "joint-template-protection") follows from M T = 0.  Because a
science exposure enters its own
difference twice -- directly and through the fit -- its difference
covariance carries two cross terms (Eq. "joint-cd");
``undula.photometry`` and ``undula.exact_whitening`` evaluate them through
the action of Q_J supplied by `JointSceneModel` and this module's M,
as the cross vectors fraktur c = M Xi v and
fraktur b_J = Xi M B fraktur q_J of Eqs. "joint-cross-vector-c" and
"joint-cross-vector-b" (Sec. 5.4).

Candidate dependence: M(b), hence H_J, depends on the adopted template
triplet and therefore on the adopted position x-check_{*,b}.  One
`JointSceneModel` is one candidate-conditioned fit.

Scene-only members: a science exposure whose adopted template has no
valid pixel under it (t^H Xi~^{-1} t exactly zero) has nothing to
remove, so its weighting operator is the
plain inverse variance M = Xi~^{-1}, exactly a reference exposure's
term.  The fit keeps it at its place in the list as a scene-only member
(``WeightedScienceExposure.scene_only``, ``JointSceneModel.
scene_only_members``): it constrains the static scene, while its
transient flux, flux error, photometric weight and leverage do not
exist.  The other members are fitted and measured as usual.

The dipole images use the paper's analytic derivatives. Finite
differences provide an independent check. A fourth PSF-width column
(``NuisanceSpec(width=True)`` with ``ScienceExposure.width_transfer``,
which has no paper counterpart) is not supported.  Every round of the
joint fit and every later solve of the `JointSceneModel` is judged by
its true residual and raises `solve.ConvergenceError` when it misses its
tolerance, unless ``SceneFitConfig.allow_unconverged`` (not for a
solution-map solve at ridge = 0: that one raises whatever the option
says, naming the existence condition Null(H_J) in Null(B), applied in
`SceneModel`); at ridge = 0 the fit is the Moore-Penrose solution of
Eq. "joint-scene-solution", and each refinement round is solved for its
increment.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from ._banner import _show_banner_once
from .difference import ScienceExposure, template_position_columns
from .modes import ModeSet
from .operators import (
    ResponseOperator,
    _cpu_map,
    _device_split,
    _watch_flags,
    real_structure_diagonal,
)
from .reference import (
    ReferenceExposure,
    SceneFitConfig,
    SceneModel,
    _build_reference_operators,
    _check_exposure_identities,
    _distribute,
    _fit_streams,
    _round_check,
    _to_host,
    absolute_ridge,
)
from .solve import jacobi_precond, ridged_solve

logger = logging.getLogger("undula.joint")

__all__ = ["WeightedScienceExposure", "JointNormalOperator",
           "JointSceneModel", "fit_joint"]

def _single_attribute(name, what):
    """Error message for a removed K = 1 attribute ``name`` of
    `WeightedScienceExposure` (``what`` names its triplet counterpart)."""
    return (f"WeightedScienceExposure.{name} was removed with the "
            "single-template (K = 1) route: the exposure profiles the "
            "adopted template triplet of Eq. 'joint-tangent-columns' "
            f"only; its counterpart is {what}.")


class WeightedScienceExposure:
    r"""One science exposure of the joint fit with its weighting operator
    M(b) (paper Sec. 4.1, Eq. "joint-deflated-precision"): the exposure's
    response operator B(b), its adopted template triplet T_{lc} at the
    adopted position x-check_{*,b} (Eq. "joint-tangent-columns"), and M(b)
    applied matrix-free (``apply_weighting_operator``).

    M in plain words: the exposure's inverse scene-independent covariance
    Xi~^{-1} with the triplet's pixel directions removed,

        M = Xi~^{-1} - Xi~^{-1} T (T^H Xi~^{-1} T)^{-1} T^H Xi~^{-1},

    so that M T = 0 (Eq. "joint-deflation-properties"): the exposure's
    pixels constrain the static scene through every weighted direction
    except the K = 3 that the transient -- its flux and a first-order
    error of its adopted position -- can occupy.  B^H M B and B^H M S are
    the exposure's summands of the joint normal pair H_J, rho_J
    (Eq. "joint-normal-objects").

    Scene-only member.  When the adopted template has no valid pixel
    under it -- t^H Xi~^{-1} t is exactly zero, so the Gram matrix is
    zero and cannot be inverted -- there is
    nothing to remove: M = Xi~^{-1}, and B^H M B, B^H M S are exactly the
    terms the same exposure would add as a reference exposure.  The
    exposure then becomes a scene-only member (``scene_only = True``,
    ``scene_only_reason`` the reason in words) instead of stopping the
    fit: it constrains the static scene like a reference exposure, while
    its transient flux, flux error, photometric weight and leverage do
    not exist (photometry and the Monte Carlo flux products refuse it).
    Its normal-action methods are its response operator's own
    (``normal_term_apply``, ``normal_term_diag``, ...), so the fit is the one with this
    exposure passed among the references.  It has no triplet: ``T``,
    ``U``, ``gram``, ``gram_inv`` and ``cU`` are None, ``columns`` is
    empty and ``n_columns`` is 0; ``t`` is the adopted template, zero on
    every valid pixel.  The test is exact zero: a template that keeps
    only faint wings on valid pixels (the transient on a bad column) is a
    regular member with a large flux error, and a template whose Gram
    matrix has condition above 1e12 still raises.  Regular members have
    ``scene_only = False`` and ``scene_only_reason = None``.

    Attributes (see the module docstring): ``t`` the adopted template
    T_{l1} = K-ring(x-check), ``T`` the (Nsamp, 3) triplet,
    ``U = Xi~^{-1} T``, ``gram`` the 3 x 3 Gram matrix calligraphic-G of
    Eq. "joint-deflated-precision", ``gram_inv`` its inverse,
    ``cU_c = B^H U_c`` cached for the exact diagonal, ``columns`` the
    column names, ``x_adopted`` the adopted position.  The K = 1
    quantities ``weighted_template`` (Xi~^{-1} t), ``gram_11``
    (t^H Xi~^{-1} t), ``c`` (B^H Xi~^{-1} t) and their aliases ``u`` / ``J``
    were removed with the single-template route (reading one raises
    AttributeError naming its triplet counterpart).

    Parameters
    ----------
    modes    : ModeSet.
    science  : ScienceExposure (pixels S, geometry, transfer, noise, and
               optionally a distinct transient transfer -- the B-ring of
               Eq. "S"); kept as ``self.science`` (the exposure's image,
               from which consumers read its covariances).
    x_adopted : adopted transient position x-check_{*,b} (the paper's
               x-check_{*,b}) on the shared plane (2,), one per exposure.
    dtype, upsampfac : NUFFT precision and fine-grid factor of the
               science-side operators; ``fit_joint`` passes
               ``dtype='complex128'`` (only double precision is supported)
               and ``SceneFitConfig.nufft_upsampfac``, the reference
               operators' settings.

    Paper
    -----
    Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
      science    science exposure b of the fit: S_\ell, B_{\ell\alpha}, \mathring{B}_{\ell\alpha}
                 Eq. 14 (eq:S); \widetilde\Xi Eq. 60 (eq:practical-input-covariance-components)
      x_adopted  \check{\bm{x}}_{\star,b} Eq. 15 (eq:joint-adopted-template)
      T, t       T_{\ell c}, the adopted template triplet, and t = T_{\ell 1} = \check{t}_\ell
                 Eq. 17 (eq:joint-tangent-columns)
      U, gram    (\widetilde\Xi^{-1})^{\ell m}T_{mc} and \mathcal{G}_{cc'}
                 Eq. 74 (eq:joint-deflated-precision)
      apply_weighting_operator
                 \mathcal{M}, the weighting operator Eq. 74 (eq:joint-deflated-precision)
    Formula, Eq. 74 (eq:joint-deflated-precision):
      \mathcal M^{\ell m}:=(\widetilde\Xi^{-1})^{\ell m}
        -(\widetilde\Xi^{-1})^{\ell\ell'}T_{\ell'c}(\mathcal G^{-1})^{cc'}
        T_{m'c'}^{*}(\widetilde\Xi^{-1})^{m'm},
      \mathcal G_{cc'}:=T_{\ell''c}^{*}(\widetilde\Xi^{-1})^{\ell''m''}T_{m''c'}
    """

    def __init__(self, modes: ModeSet, science: ScienceExposure, x_adopted,
                 xp=None, backend="auto", eps=1e-9,
                 dtype="complex128", upsampfac=None, real_structure=False,
                 stream=None):
        self.xp = xp = np if xp is None else xp
        self.science = science
        self.modes = modes
        img = np.asarray(science.image, float)
        self.shape = img.shape if img.ndim == 2 else (img.size,)
        if img.size != science.geometry.nsamp:
            raise ValueError(
                f"science image has {img.size} pixels, geometry has "
                f"{science.geometry.nsamp} samples")
        w = science.noise.weights(science.geometry.nsamp)
        if not np.any(w > 0):
            raise ValueError("science exposure is fully masked")
        self.op = ResponseOperator(modes, science.geometry, science.transfer,
                                   weights=w, xp=xp, backend=backend, eps=eps,
                                   dtype=dtype, upsampfac=upsampfac,
                                   real_structure=real_structure,
                                   stream=stream)
        if science.transient_transfer is None:
            self.transient_op = self.op
        else:
            self.transient_op = ResponseOperator(
                modes, science.geometry, science.transient_transfer,
                weights=None, xp=xp, backend=backend, eps=eps,
                dtype=dtype, upsampfac=upsampfac,
                real_structure=real_structure, stream=stream)
        self.image = xp.asarray(img.ravel()).astype(complex)
        # x-check_{*,b}: a private read-only copy (the triplet below is
        # computed at this position once; a view of the caller's array
        # could be changed afterwards)
        self.x_adopted = np.array(x_adopted, dtype=float)
        self.x_adopted.setflags(write=False)
        # Xi~^{-1}, diagonal, ZERO on masked pixels (the paper excludes
        # masked pixels from the pixel vectors; a zero weight is the same)
        self.weights = self.op.weights
        coeff = xp.asarray(modes.point_source(self.x_adopted))  # vartheta
        t_adopted = self.transient_op.apply(coeff).real    # T_{l1} = t-check
        self.t = t_adopted.astype(complex)
        # the flux column must see valid pixels: (calligraphic G)_{11} =
        # t^H Xi~^{-1} t > 0, else the flux is not estimable (checked before
        # the conditioning test, which would call this case "degenerate").
        # Exactly zero makes a SCENE-ONLY member: nothing to remove,
        # M = Xi~^{-1}, a reference exposure's term.  A non-finite value
        # is an error, never a scene-only member.
        g11 = float(xp.vdot(self.t, self.weights * self.t).real)
        if not np.isfinite(g11):
            raise ValueError(
                "the transient template is not finite on valid science pixels; "
                "check the adopted position and the transient transfer")
        self.scene_only = not g11 > 0
        if self.scene_only:
            self.scene_only_reason = (
                "transient template has no support on valid science "
                "pixels; the transient flux is not estimable")
            self.columns = []
            # no triplet: every triplet quantity is absent, so a consumer
            # that still expects one fails loudly instead of silently
            self.T = self.U = self.gram = self.gram_inv = self.cU = None
            return
        self.scene_only_reason = None
        # -- the adopted template triplet T = [t-check, partial_1 K, partial_2 K] of
        # Eq. "joint-tangent-columns"; M annihilates every column.  Dipole
        # images by the paper's analytic derivatives
        # (difference.template_position_columns; analytic position
        # derivatives only).
        self.columns = ["flux", "dx", "dy"]
        pcols = template_position_columns(modes, self.transient_op,
                                          self.x_adopted, xp=xp)
        cols = [self.t] + [c.astype(complex) for c in pcols[1:]]
        self.T = xp.stack(cols, axis=1)                    # T_{lc}, (Nsamp, 3)
        self.U = self.weights[:, None] * self.T            # Xi~^{-1} T
        # the Gram matrix calligraphic-G of Eq. "joint-deflated-precision"
        self.gram = self.T.conj().T @ self.U               # G_{cc'} (3, 3)
        # conditioning first, so that a degenerate triplet raises this
        # message rather than the inversion's LinAlgError
        sv = np.asarray(
            _to_host(xp.linalg.svd(self.gram, compute_uv=False)), float)
        cond = float(sv.max() / sv.min()) if sv.min() > 0 else np.inf
        if not np.isfinite(cond) or cond > 1e12:
            raise ValueError(
                f"the adopted template triplet is degenerate (Gram matrix "
                f"condition {cond:.3g}); check the adopted position and "
                "the transient transfer")
        self.gram_inv = xp.linalg.inv(self.gram)
        # B^H U per column, for the exact diagonal of B^H M B
        self.cU = xp.stack([self.op.adjoint(self.U[:, j])
                            for j in range(self.T.shape[1])], axis=0)

    @property
    def n_columns(self) -> int:
        """Number of profiled template columns K: 3, the paper's adopted
        template triplet (Eq. "joint-deflated-precision"); 0 for a
        scene-only member, which profiles nothing."""
        return 0 if self.scene_only else int(self.T.shape[1])

    # -- removed K = 1 quantities --------------------------------------------
    @property
    def weighted_template(self):
        """Removed with the single-template route: raises AttributeError."""
        raise AttributeError(_single_attribute("weighted_template", "Xi~^{-1} t, the "
                                               "column U[:, 0] of the triplet"))

    @property
    def gram_11(self):
        """Removed with the single-template route: raises AttributeError."""
        raise AttributeError(_single_attribute("gram_11", "t^H Xi~^{-1} t, the entry "
                                               "gram[0, 0] of the triplet's Gram matrix"))

    @property
    def c(self):
        """Removed with the single-template route: raises AttributeError."""
        raise AttributeError(_single_attribute("c", "B^H Xi~^{-1} t, the row cU[0] of "
                                               "the triplet"))

    @property
    def u(self):
        """Removed alias of ``weighted_template``: raises AttributeError."""
        raise AttributeError(_single_attribute("u", "Xi~^{-1} t, the column U[:, 0] "
                                               "of the triplet"))

    @property
    def J(self):
        """Removed alias of ``gram_11``: raises AttributeError."""
        raise AttributeError(_single_attribute("J", "t^H Xi~^{-1} t, the entry "
                                               "gram[0, 0] of the triplet's Gram matrix"))

    # -- weighting operator ------------------------------------------------


    # -- the weighting operator M(b) (Eq. "joint-deflated-precision") -----
    def apply_weighting_operator(self, x):
        r"""M(b) x, the weighting operator of Eq. "joint-deflated-precision"
        applied to the pixel vector ``x``: Xi~^{-1} x minus its part along
        the weighted triplet, Xi~^{-1} x - U gram^{-1} (U^H x) with
        U = Xi~^{-1} T (one 3 x 3 solve, applied as ``gram_inv``).
        M T_c = 0 for every column c (Eq. "joint-deflation-properties").
        For a scene-only member, M = Xi~^{-1}: nothing is removed.

        Paper
        -----
        Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
          x        a science-pixel vector v_m of exposure b
          returns  \mathcal{M}^{\ell m}v_m, the weighting operator applied; \mathcal{M}T = 0 and
                   \mathcal{M} \succeq 0 Eq. 74 (eq:joint-deflated-precision),
                   Eq. 75 (eq:joint-deflation-properties)
        Formula, Eq. 74 (eq:joint-deflated-precision):
          \mathcal M^{\ell m}:=(\widetilde\Xi^{-1})^{\ell m}
            -(\widetilde\Xi^{-1})^{\ell\ell'}T_{\ell'c}(\mathcal G^{-1})^{cc'}
            T_{m'c'}^{*}(\widetilde\Xi^{-1})^{m'm},
          \mathcal G_{cc'}:=T_{\ell''c}^{*}(\widetilde\Xi^{-1})^{\ell''m''}T_{m''c'}
        Differs from the paper: the route only: the 3\times3 solve with \mathcal{G} that
          Sec. 5.3 (sec:matfree) counts for each \mathcal{M} action is applied as \mathcal{G}^{-1},
          formed once per exposure (gram_inv; a triplet whose Gram matrix has condition above 1e12
          is refused).
        """
        y = self.weights * x
        if self.scene_only:
            return y                          # M = Xi~^{-1}: nothing to remove
        return y - self.U @ (self.gram_inv @ (self.U.conj().T @ x))

    def weighted(self, x):
        r"""Xi~^{-1} x (the inverse scene-independent covariance alone,
        without removing the triplet's directions).

        Paper
        -----
        Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
          x        a science-pixel vector v_m of exposure b
          returns  (\widetilde\Xi^{-1})^{\ell m}v_m, the inverse scene-independent covariance of
                   Eq. 74 (eq:joint-deflated-precision) (zero on masked pixels)
        """
        return self.weights * x

    def apply_weighting_operator_many(self, x):
        r"""M(b) applied to a batch of (M, Nsamp) pixel vectors (see
        `apply_weighting_operator`).

        Paper
        -----
        Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing.
          x        a batch of science-pixel vectors of exposure b (leading axis)
          returns  \mathcal{M}^{\ell m}v_m for each Eq. 74 (eq:joint-deflated-precision)
        """
        y = self.weights * x
        if self.scene_only:
            return y                          # M = Xi~^{-1}: nothing to remove
        coef = (x @ self.xp.conj(self.U)) @ self.gram_inv.T    # (M, K)
        return y - coef @ self.U.T

    # -- normal-system pieces ---------------------------------------------
    def normal_term_apply(self, coeff):
        r"""B(b)^H M(b) B(b) coeff, this exposure's term of the H_J action
        (Eq. "static-matrix-free-action"): forward NUFFT, the weighting
        operator, plain adjoint NUFFT (the weighting sits inside M).
        ``coeff`` is the paper's trial coefficient vector h^alpha.  A
        scene-only member returns its response operator's own term
        B^H Xi~^{-1} B coeff, exactly what a reference exposure adds.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeff    h^\beta, a trial coefficient vector
          returns  B_{\ell\alpha}^*\mathcal{M}^{\ell m}B_{m\beta}h^\beta, this exposure's summand
                   of the H_{\rm J} action Eq. 120 (eq:static-matrix-free-action) (H_{\rm J} of
                   Eq. 79 (eq:joint-normal-objects))
        """
        if self.scene_only:
            return self.op.normal_term_apply(coeff)
        return self.op.adjoint(self.apply_weighting_operator(self.op.apply(coeff)))

    @property
    def gram_apply(self):
        raise AttributeError(
            "WeightedScienceExposure.gram_apply was renamed to "
            "WeightedScienceExposure.normal_term_apply"
        )

    def normal_term_apply_many(self, coeffs):
        r"""B^H M B coeffs on a batch of (M, side, side) mode grids.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeffs   a batch of trial coefficient vectors h^\beta
          returns  B_{\ell\alpha}^*\mathcal{M}^{\ell m}B_{m\beta}h^\beta for each, this exposure's
                   summand of Eq. 120 (eq:static-matrix-free-action)
        """
        if self.scene_only:
            return self.op.normal_term_apply_many(coeffs)  # a reference exposure's term
        return self.op.adjoint_many(
            self.apply_weighting_operator_many(self.op.apply_many(coeffs)))

    @property
    def gram_apply_many(self):
        raise AttributeError(
            "WeightedScienceExposure.gram_apply_many was renamed to "
            "WeightedScienceExposure.normal_term_apply_many"
        )

    # -- async variants (JointNormalOperator overlap) ---------------------
    # The (part, completion event) protocol of ResponseOperator._run_async,
    # so a JointNormalOperator can enqueue this exposure's normal term on the
    # science operator's private stream alongside the reference terms and
    # join everything once.

    def _normal_term_apply_async(self, coeff, watch=True):
        # ``watch``: whether this member folds the input grid into the
        # packed-input monitor (one member per normal action does,
        # `operators._watch_flags`)
        if self.scene_only:
            # a reference exposure's term, through the operator's own async form
            return self.op._normal_term_apply_async(coeff, watch=watch)
        return self.op._run_async(
            lambda: self.op.adjoint(
                self.apply_weighting_operator(self.op.apply(coeff, _watch=watch))))

    def _normal_term_apply_many_async(self, coeffs, watch=True):
        if self.scene_only:
            return self.op._normal_term_apply_many_async(coeffs, watch=watch)
        return self.op._run_async(
            lambda: self.op.adjoint_many(
                self.apply_weighting_operator_many(
                    self.op.apply_many(coeffs, _watch=watch))))

    def replicate(self, device_id):
        """This exposure's term B^H M B of the H_J action on another CUDA
        device (`JointNormalOperator.distribute`): a copy of its response
        operator there (`ResponseOperator.replicate`) with the weighted
        triplet U = Xi~^{-1} T and the inverse Gram matrix of Eq.
        "joint-deflated-precision".  The copy serves the normal action
        only (``normal_term_apply`` / ``normal_term_apply_many``); the exposure itself,
        with its image, templates and right-hand side, stays on its own
        device.  A scene-only member's term is its response operator's
        own B^H Xi~^{-1} B, so its copy is that operator's copy, as for a
        reference exposure."""
        if self.scene_only:
            return self.op.replicate(device_id)
        xp = self.xp
        op = self.op.replicate(device_id)      # completes the home streams first
        with xp.cuda.Device(int(device_id)):
            return _ScienceNormalTerm(xp, op, xp.asarray(self.U),
                                      xp.asarray(self.gram_inv))

    def normal_term_diag(self):
        r"""Exact diagonal of B^H M B, this exposure's term of the Jacobi
        preconditioner diag(H_{J,lam}) of Sec. 5.3 (the paper names the
        preconditioner; the expanded form below is ours):
        diag(B^H Xi~^{-1} B) - sum_{ij} (gram^{-1})_{ij} conj(cU_i) cU_j
        with cU_i = B^H U_i.  A scene-only member gives
        diag(B^H Xi~^{-1} B) alone, a reference exposure's term.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          returns  \operatorname{diag}(B^\dagger\mathcal{M}B), this exposure's summand of
                   \operatorname{diag}H_{\rm J} (Eq. 79 (eq:joint-normal-objects)), behind the
                   Jacobi preconditioner \operatorname{diag}(H_{{\rm J},\lambda}) named there
        """
        if self.scene_only:
            return self.op.normal_term_diag()
        xp = self.xp
        d = xp.zeros(self.cU.shape[1:], dtype=float)
        K = self.cU.shape[0]
        for i in range(K):
            for j in range(K):
                d = d + (self.gram_inv[i, j]
                         * xp.conj(self.cU[i]) * self.cU[j]).real
        return self.op.normal_term_diag() - d

    @property
    def gram_diag(self):
        raise AttributeError(
            "WeightedScienceExposure.gram_diag was renamed to "
            "WeightedScienceExposure.normal_term_diag"
        )

    def profiled_weight(self):
        r"""The "template weight": the flux row of the triplet-profiled
        GLS under the science weighting covariance alone -- the weight of
        Eq. "joint-flux-weight" (App. B app:optimal-photometry, Eq.
        "om-optimal-weight") at V = I with Xi~^{-1} in place of Delta_J^+,
        so that the columns Z_J become U and the template calibration
        matrix script-G_{J,b} becomes ``gram`` (calligraphic-G):
        omega = U gram^{-1} e_1 = Xi~^{-1} T (T^H Xi~^{-1} T)^{-1} e_1.
        It satisfies the calibration condition omega^H T_c = delta_{1c}
        (Eq. "flux-weight-calibration") but is NOT the
        covariance-optimal weight at finite (lam, k); its variance must
        be quoted as omega^H Delta_J omega (``measure_flux`` does so),
        never as (gram^{-1})_11, its variance under Xi~ alone.  Served by
        ``measure_flux(weight="template")``.  (The single-template K = 1
        form u / gram_11 is not supported.)
        A scene-only member has no such weight: ValueError.

        Paper
        -----
        App. B (app:optimal-photometry), Covariance-Aware Linear Photometry.
          returns  \omega^p = Z^p{}_c(\mathscr{G}^{-1})^{c1} with Z = \widetilde\Xi^{-1}T and
                   \mathscr{G} = T^\dagger\widetilde\Xi^{-1}T (the \mathcal{G} of
                   Eq. 74 (eq:joint-deflated-precision), gram): the weight of
                   Eq. B8 (eq:om-optimal-weight) for the science image at V = I with \widetilde\Xi
                   in place of \Delta, i.e. the no-subtraction baseline weight of
                   Eq. 55 (eq:ideal-reference-weight) with \widetilde\Xi in place of \Xi;
                   calibrated as in Eq. 50 (eq:flux-weight-calibration)
        Formula, Eq. B8 (eq:om-optimal-weight):
          \omega^p:=Z^p{}_c(\mathscr G^{-1})^{c1},
          \mathscr G_{cc'}:=\mathscr T_{pc}^*Z^p{}_{c'},
          \quad Z^p{}_c:=(\Delta^+)^{pq}\mathscr T_{qc}
        Beyond the paper: its use as a photometric weight on the difference: the paper's weight is
          Eq. 98 (eq:joint-flux-weight), with the physical \Delta_{\rm J}^+; this one is calibrated
          but not optimal there, so its variance is \omega^\dagger\Delta_{\rm J}\omega of
          Eq. B7 (eq:om-moments), never (\mathscr{G}^{-1})^{11}.
        """
        if self.scene_only:
            raise ValueError(
                "this science exposure is a scene-only member of the joint fit "
                f"({self.scene_only_reason}); it has no template weight and its "
                "transient flux is not measurable")
        return self.U @ self.gram_inv[:, 0]

    def rhs(self):
        r"""B(b)^H M(b) S(b): this exposure's term of rho_J
        (Eq. "matfree-rhs").  A scene-only member returns
        B^H Xi~^{-1} S through its response operator, the term a reference
        exposure adds to rho.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          returns  B_{\ell\alpha}^*\mathcal{M}^{\ell m}S_m, this exposure's summand of \rho_{\rm J}
                   Eq. 121 (eq:matfree-rhs) (Eq. 79 (eq:joint-normal-objects))
        """
        if self.scene_only:
            return self.op.adjoint_weighted(self.image)
        return self.op.adjoint(self.apply_weighting_operator(self.image))

    def render(self, coeff):
        r"""B(b) coeff, real pixel values (host array of the image shape).

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          coeff    a coefficient vector h^\alpha
          returns  B_{\ell\alpha}h^\alpha of exposure b, real part, image shaped
                   Eq. 114 (eq:science-render-nufft)
        """
        r = self.op.apply(coeff).real
        return np.asarray(_to_host(r)).reshape(self.shape)

    def template_host(self):
        r"""The adopted template T_{l1} = t-check as a host array of the
        image shape.

        Paper
        -----
        Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
          returns  the adopted template \check{t}_\ell = T_{\ell 1} of exposure b, image shaped
                   Eq. 15 (eq:joint-adopted-template)
        """
        return np.asarray(_to_host(self.t.real)).reshape(self.shape)


class _ScienceNormalTerm:
    """A fitted science exposure's term B^H M B of the H_J action on
    another CUDA device (`WeightedScienceExposure.replicate`): the copied
    response operator and the two arrays the weighting operator M of Eq.
    "joint-deflated-precision" needs, with the exposure's own methods.
    Built for regular members only (a scene-only member replicates as its
    response operator), hence ``scene_only = False``."""

    scene_only = False

    def __init__(self, xp, op, U, gram_inv):
        self.xp, self.op = xp, op
        self.weights = op.weights
        self.U, self.gram_inv = U, gram_inv

    apply_weighting_operator = WeightedScienceExposure.apply_weighting_operator
    apply_weighting_operator_many = WeightedScienceExposure.apply_weighting_operator_many
    normal_term_apply = WeightedScienceExposure.normal_term_apply
    normal_term_apply_many = WeightedScienceExposure.normal_term_apply_many
    _normal_term_apply_async = WeightedScienceExposure._normal_term_apply_async
    _normal_term_apply_many_async = WeightedScienceExposure._normal_term_apply_many_async


class JointNormalOperator:
    r"""H_J = H + sum_{script-b} B(script-b)^H M(script-b) B(script-b)
    (Eq. "joint-normal-objects"),
    assembled matrix-free from the reference normal operator and the
    weighted science exposures (``weighted_science_exposures``, one
    `WeightedScienceExposure` per fitted science exposure);
    interface-compatible with ``operators.NormalOperator``.

    Paper
    -----
    Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing; computed as in
      Sec. 5.3 (sec:matfree), Static-Scene Fit.
      reference_normal
                      H of the references Eq. 28 (eq:gls-normal-equation)
      weighted_science_exposures
                      one `WeightedScienceExposure` per fitted exposure
                      \mathscr b \in \mathcal{B}, with its \mathcal{M}(\mathscr b)
                      Eq. 74 (eq:joint-deflated-precision)
    Formula, Eq. 79 (eq:joint-normal-objects):
      (H_{\rm J})_{\alpha\beta}:=H_{\alpha\beta}
        +\sum_{\mathscr b\in\mathcal B}B_{\ell\alpha}^*\mathcal M^{\ell m}B_{m\beta},
      (\rho_{\rm J})_\alpha:=\rho_\alpha
        +\sum_{\mathscr b\in\mathcal B}B_{\ell\alpha}^*\mathcal M^{\ell m}S_m
    """

    def __init__(self, reference_normal, weighted_science_exposures):
        if weighted_science_exposures is None:
            raise TypeError("JointNormalOperator needs the weighted science "
                            "exposures (one WeightedScienceExposure per fitted "
                            "science exposure)")
        self.reference = reference_normal
        self.weighted_science_exposures = weighted_science_exposures
        self.xp = reference_normal.xp
        self._split = None               # set by `distribute` (several GPUs)
        self._watch_cache = None

    def _watch(self):
        """Which term folds an action's input into the packed-input monitor
        (`operators._watch_flags`: the first packed one), decided at the
        first action."""
        if self._watch_cache is None:
            self._watch_cache = _watch_flags(
                list(self.reference.operators) + list(self.weighted_science_exposures))
        return self._watch_cache

    def distribute(self, devices):
        r"""Spread the terms of `apply` / `apply_many` -- every reference
        exposure's A^H Sigma~^{-1} A and every fitted science exposure's
        B^H M B -- over several CUDA devices, as
        `operators.NormalOperator.distribute` does for the reference-only
        normal action (GPU only; opt-in through
        ``SceneFitConfig.gpu_devices``; the first device must be the one
        selected now).  Only the two normal actions use the copies on the
        other devices; `rhs`, `diag` and every direct use of an
        exposure's operator are unchanged.

        Beyond the paper: an execution option only.
        """
        if not hasattr(self.reference, "operators"):
            raise ValueError("distribute() needs a reference normal operator "
                             "that retains its per-exposure operators")
        self._split = _device_split(
            self.xp, list(self.reference.operators)
            + list(self.weighted_science_exposures), devices)

    def replica_operators(self):
        """(label, operator) of the copies `distribute` placed on other
        devices (empty without it)."""
        return [] if self._split is None else self._split.replica_operators()


    def apply(self, coeff):
        r"""H_J coeff (Eq. 'static-matrix-free-action'; Table 1 action S2).

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeff    h^\beta, a trial coefficient vector
          returns  (H_{\rm J})_{\alpha\beta}h^\beta (Table 1 (tab:actions) action S2)
                   Eq. 120 (eq:static-matrix-free-action)
        Formula, Eq. 120 (eq:static-matrix-free-action):
          (H_{\rm J})_{\alpha\beta}h^\beta=H_{\alpha\beta}h^\beta
            +\sum_{\mathscr b\in\mathcal B}B_{\ell\alpha}^*(\mathscr b)\,
            \mathcal M^{\ell m}(\mathscr b)\bigl[B_{m\beta}(\mathscr b)h^\beta\bigr]
        """
        if self._split is not None:
            return self._split.apply(coeff)
        if self.xp is np and hasattr(self.reference, "operators"):
            # CPU: one worker thread per member (`operators.cpu_action_threads`),
            # summed in the serial order
            parts = _cpu_map(lambda member: member.normal_term_apply(coeff),
                             list(self.reference.operators)
                             + list(self.weighted_science_exposures))
            out = parts[0]
            for part in parts[1:]:
                out = out + part
            return out
        if hasattr(self.reference, "operators"):
            # every member is enqueued on its operator's private stream
            # before any join; the caller stream then joins all events
            # and accumulates the results in serial order, adding each reference
            # first, then each science exposure, from left to right.
            members = list(self.reference.operators) + list(self.weighted_science_exposures)
            pairs = [member._normal_term_apply_async(coeff, watch=w)
                     for member, w in zip(members, self._watch())]
            self.reference._join(pairs)
            out = pairs[0][0]
            for part, _ in pairs[1:]:
                out = out + part
            return out
        out = self.reference.apply(coeff)
        for exposure in self.weighted_science_exposures:
            out = out + exposure.normal_term_apply(coeff)
        return out

    def apply_ridged(self, coeff, lam: float):
        r"""(H_J + lam I) coeff (Eqs. "joint-ridged-normal-matrix",
        "generic-ridged-action"; Table 1 action S4).

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeff    h^\beta, a trial coefficient vector
          lam      \lambda Eq. 81 (eq:joint-ridged-normal-matrix)
          returns  (H_{{\rm J},\lambda})_{\alpha\beta}h^\beta (Table 1 (tab:actions) action S4)
                   Eq. 119 (eq:generic-ridged-action)
        Formula, Eq. 119 (eq:generic-ridged-action):
          (H_{\oslash,\lambda})_{\alpha\beta}h^\beta
            =(H_{\oslash})_{\alpha\beta}h^\beta+\lambda\delta_{\alpha\beta}h^\beta
        """
        return self.apply(coeff) + lam * coeff

    def apply_many(self, coeffs):
        r"""H_J coeffs on a batch of (M, side, side) trial grids.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeffs   a batch of trial coefficient vectors h^\beta
          returns  (H_{\rm J})_{\alpha\beta}h^\beta for each Eq. 120 (eq:static-matrix-free-action)
        """
        if self._split is not None:
            return self._split.apply(coeffs, many=True)
        if self.xp is np and hasattr(self.reference, "operators"):
            parts = _cpu_map(lambda member: member.normal_term_apply_many(coeffs),
                             list(self.reference.operators)
                             + list(self.weighted_science_exposures))
            out = parts[0]
            for part in parts[1:]:
                out = out + part
            return out
        if hasattr(self.reference, "operators"):
            members = list(self.reference.operators) + list(self.weighted_science_exposures)
            pairs = [member._normal_term_apply_many_async(coeffs, watch=w)
                     for member, w in zip(members, self._watch())]
            self.reference._join(pairs)
            out = pairs[0][0]
            for part, _ in pairs[1:]:
                out = out + part
            return out
        out = self.reference.apply_many(coeffs)
        for exposure in self.weighted_science_exposures:
            out = out + exposure.normal_term_apply_many(coeffs)
        return out

    def apply_ridged_many(self, coeffs, lam: float):
        r"""(H_J + lam I) coeffs on a batch.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeffs   a batch of trial coefficient vectors h^\beta
          lam      \lambda Eq. 81 (eq:joint-ridged-normal-matrix)
          returns  (H_{{\rm J},\lambda})_{\alpha\beta}h^\beta for each
                   Eq. 119 (eq:generic-ridged-action)
        """
        return self.apply_many(coeffs) + lam * coeffs

    def rhs(self, reference_images):
        r"""rho_J = rho + sum_{script-b} B(script-b)^H M(script-b)
        S(script-b) (Eq. 'matfree-rhs').

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          reference_images
                   the reference pixels R_j Eq. 13 (eq:R-finite)
          returns  (\rho_{\rm J})_\alpha Eq. 121 (eq:matfree-rhs)
                   (Eq. 79 (eq:joint-normal-objects))
        Formula, Eq. 121 (eq:matfree-rhs):
          \rho_\alpha=A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}R_j,
          (\rho_{\rm J})_\alpha=\rho_\alpha
            +\sum\nolimits_{\mathscr b\in\mathcal B}B_{\ell\alpha}^*(\mathscr b)\,
            \mathcal M^{\ell m}(\mathscr b)\,S_m(\mathscr b)
        """
        out = self.reference.rhs(reference_images)
        for exposure in self.weighted_science_exposures:
            out = out + exposure.rhs()
        return out

    def diag(self):
        r"""Exact diagonal of H_J: the Sec. 5.3 Jacobi preconditioner
        diag(H_{J,lam}) (with lam added by ``solve.jacobi_precond``) and
        the scale of the relative ridge.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          returns  \operatorname{diag}H_{\rm J} (Eq. 79 (eq:joint-normal-objects)), from which the
                   Jacobi preconditioner \operatorname{diag}(H_{{\rm J},\lambda}) is formed and the
                   relative ridge is scaled
        """
        d = self.reference.diag()
        for exposure in self.weighted_science_exposures:
            d = d + exposure.normal_term_diag()
        # exactly symmetric under k -> -k when every term is packed
        # (`operators.real_structure_diagonal`: the packed solves then stay
        # exactly Hermitian)
        reference_ops = getattr(self.reference, "operators", None)
        if reference_ops is None:
            return d
        return real_structure_diagonal(
            list(reference_ops) + [e.op for e in self.weighted_science_exposures], d)


class JointSceneModel(SceneModel):
    r"""The regularized joint static-scene fit f-hat_{J,lam,k} and its cached
    machinery (paper Sec. 4.1 and 5.3).

    In addition to the `SceneModel` attributes (the reference exposures
    among them, as on a reference-only model), it holds the fitted
    science exposures (``sciences``, and ``science_exposures`` as a
    tuple in the same order), each with its weighting operator as a
    `WeightedScienceExposure` (``weighted_science_exposures``, same order;
    ``science_index`` finds an exposure's index), and the adopted
    position(s) (``positions``, (n_science, 2)); consumers read each
    image's covariances from the image.
    ``scene_only_members`` lists the indices b of the scene-only members
    (`WeightedScienceExposure.scene_only`): they stay at their place in
    these lists and constrain the scene, but have no measurable flux.
    ``normal_apply``, ``q_apply``, ``residual_filter`` and
    ``point_source_residual`` act with H_J in
    place of H (``q_apply`` is the joint solution map Q_{J,lam,k}, Table 1
    action S6); the regularization reading of Sec. 3.6 then carries over
    with the eigenbasis of H_J (Sec. 4.5).  This package's bias-cap
    diagnostic (beyond the paper) applies with the joint residual response
    C_J and V_J-bullet; ``residual_vs_separation`` shows the curve near the
    transient.
    Every solve is checked and recorded as on a `SceneModel`
    (``solve_records``).

    Paper
    -----
    Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing; computed as in
      Sec. 5.3 (sec:matfree), Static-Scene Fit (\oslash = J).
      coefficients  \widehat{f}_{{\rm J},\lambda,k}^{\,\alpha} Eq. 83 (eq:joint-solution-map)
      sciences      the fitted science exposures \mathscr b \in \mathcal{B} Eq. 19 (eq:S-extended)
      weighted_science_exposures
                    each with its weighting operator \mathcal{M}(\mathscr b)
                    Eq. 74 (eq:joint-deflated-precision)
      positions     \check{\bm{x}}_{\star,b}, one per fitted exposure
                    Eq. 15 (eq:joint-adopted-template)
      normal_apply  (H_{\rm J})_{\alpha\beta}h^\beta (Table 1 (tab:actions) action S2)
                    Eq. 120 (eq:static-matrix-free-action)
      q_apply       Q_{{\rm J},\lambda,k}^{\alpha\beta}g_\beta (action S6)
                    Eq. 122 (eq:solution-map-action)
      residual_filter
                    \delta - P_{\rm J}, with P_{\rm J} of Eq. 89 (eq:joint-scene-mean): minus the
                    error of Eq. 90 (eq:joint-scene-error), the factor of C_{\rm J}
                    Eq. 91 (eq:joint-residual-operator)
    Formula, Eq. 83 (eq:joint-solution-map):
      \widehat f_{{\rm J},\lambda,k}^{\,\alpha}
        =Q_{{\rm J},\lambda,k}^{\alpha\beta}(\rho_{\rm J})_\beta,
      Q_{{\rm J},\lambda,k}:=H_{{\rm J},\lambda}^{-1}
        \sum_{\iota=0}^{k}(\lambda H_{{\rm J},\lambda}^{-1})^{\iota}
    """

    branch = "joint"

    def __init__(self, modes, coefficients, joint_op, lam, diag, config,
                 fit_info, xp, sciences, weighted_science_exposures=None,
                 positions=None, references=()):
        if weighted_science_exposures is None or positions is None:
            raise TypeError("JointSceneModel needs the weighted science "
                            "exposures and the adopted positions")
        super().__init__(modes, coefficients, joint_op, lam, diag, config,
                         fit_info, xp, reference_exposures=references)
        self.sciences = list(sciences)
        self.science_exposures = tuple(sciences)
        self.weighted_science_exposures = list(weighted_science_exposures)
        # private and read-only: `DifferenceResult.x_adopted` reads it
        self.positions = np.array(positions, dtype=float)
        self.positions.setflags(write=False)


    @property
    def n_science(self) -> int:
        return len(self.weighted_science_exposures)

    @property
    def scene_only_members(self) -> tuple:
        """Indices b of the scene-only members: fitted science exposures
        whose adopted template has no valid pixel, so that they enter
        the fit with M = Xi~^{-1}, like a reference
        exposure, and their transient flux is not measurable.  Read from
        ``weighted_science_exposures``; empty when every member is
        regular."""
        return tuple(b for b, member in enumerate(self.weighted_science_exposures)
                     if getattr(member, "scene_only", False))

    def science_index(self, science: ScienceExposure):
        """Index b of a fitted science exposure (recognized by identity) in
        ``sciences`` and ``weighted_science_exposures``, or None if the
        exposure did not take part in the fit."""
        for b, s in enumerate(self.sciences):
            if s is science:
                return b
        return None


    def template(self, b: int):
        r"""Adopted template t-check of fitted exposure b (host array of
        the exposure's image shape).

        Paper
        -----
        Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
          b        the index of a fitted science exposure
          returns  its adopted template \check{t}_\ell = T_{\ell 1}, image shaped
                   Eq. 15 (eq:joint-adopted-template)
        """
        return self.weighted_science_exposures[b].template_host()


def _resolve_positions(positions, n_sci):
    """The adopted positions as a private (n_science, 2) array: a copy, so
    that a caller who later changes its own array cannot move the model's
    adopted positions away from the triplets the fit profiled out."""
    pos = np.array(positions, dtype=float)             # always a copy
    if pos.ndim == 1:
        if pos.shape != (2,):
            raise ValueError("positions must be (2,) or (n_science, 2)")
        return np.repeat(pos[None, :], n_sci, axis=0)
    if pos.shape != (n_sci, 2):
        raise ValueError(
            f"positions has shape {pos.shape}; expected (2,) or ({n_sci}, 2)")
    return pos


def fit_joint(modes: ModeSet, references: list[ReferenceExposure],
              sciences: list[ScienceExposure], positions,
              config: SceneFitConfig | None = None, xp=None,
              ) -> JointSceneModel:
    r"""Fit the static scene jointly to the reference and science
    exposures, with the three amplitudes of every science exposure's
    adopted template triplet profiled out exactly (the joint
    construction, paper Sec. 4.1; computable form Sec. 5.3).

    The reference and science lists represent independent observations.
    Repeated object identities within either list or across the two roles
    are rejected. Reusing a fitted science member for one or more difference
    products remains valid; it is not another entry in the fit.

    A science exposure whose adopted template has no valid pixel under it
    (t^H Xi~^{-1} t exactly zero) does not stop the fit: it stays in the
    list at its place as a scene-only member
    (`WeightedScienceExposure.scene_only`).  With nothing to remove, its
    weighting operator is the plain inverse variance Xi~^{-1}, exactly a
    reference exposure's term, so the fit equals the one with that
    exposure passed among the references.  Its transient flux, flux error,
    photometric weight and leverage do not exist (photometry refuses
    them); its difference and the difference's covariance remain
    available, and every other member is fitted and measured as usual.
    One WARNING is logged per scene-only member, and the model lists them
    in ``scene_only_members``.  A supported but nearly degenerate triplet
    (Gram matrix condition above 1e12) still raises ValueError.

    Parameters
    ----------
    modes      : ModeSet of the tile.
    references : list of ReferenceExposure (transient-free).
    sciences   : list of ScienceExposure; each carries a transient
                 term at the adopted position.
    positions  : the adopted transient position(s) x-check_{*,b} on the
                 shared plane (paper Sec. 2.3, Eq. "joint-adopted-template"):
                 (n_science, 2) for one adopted position per exposure,
                 or (2,) for one position shared by every science
                 exposure (the common sky coordinate of Sec. 2).  The
                 position comes from outside the fit -- an external
                 measurement, one of the two sources Sec. 2.3 names; the
                 triplet makes a first-order position error harmless
                 (Eq. "joint-shift-tangent").
    config     : SceneFitConfig (ridge, refine, tolerances, engine for
                 the reference part).
    xp         : numpy (default) or cupy.
    The absolute ridge follows the relative convention on the JOINT
    normal matrix, lambda = ridge x mean band diagonal of H_J.  The
    solve is the Sec. 5.3 workflow of Eq. "static-refinement-workflow"
    (Eq. "joint-refinement"), ``solve.ridged_solve``:
    Jacobi-preconditioned CG on diag(H_{J,lam}), round 0 from zero, and
    each refinement round solved for its increment
    r = rho_J - H_J f_{iota-1} from zero, with its tolerance relative to
    |r|.  Every round is judged by its true residual and raises
    `solve.ConvergenceError` when it misses ``config.tol``, unless
    ``config.allow_unconverged``.  At ridge = 0 the solve runs
    unpreconditioned from zero, yielding the Moore-Penrose solution of
    Eq. "joint-scene-solution", and the rounds are skipped.  Returns a
    `JointSceneModel`; form each exposure's difference with
    ``undula.subtract`` and measure with ``undula.measure_flux``.

    Paper
    -----
    Sec. 4.1 (sec:joint-fit), The Joint Static-Scene Fit and Differencing (the regularized choice);
      computed as in Sec. 5.3 (sec:matfree), Static-Scene Fit.
      modes       the retained mode set \mathcal{F}_L Eq. 9 (eq:modelist)
      references  the reference exposures: R_i, A_{i\alpha} Eq. 13 (eq:R-finite);
                  \widetilde\Sigma Eq. 27 (eq:gls-objective)
      sciences    the science exposures \mathscr b \in \mathcal{B} of the fit: S_\ell,
                  B_{\ell\alpha} Eq. 19 (eq:S-extended); \widetilde\Xi
                  Eq. 60 (eq:practical-input-covariance-components)
      positions   \check{\bm{x}}_{\star,b}, one per exposure or one shared
                  Eq. 15 (eq:joint-adopted-template)
      config      ridge (\lambda, relative to the mean band diagonal of H_{\rm J})
                  Eq. 81 (eq:joint-ridged-normal-matrix) and refine (k)
                  Eq. 82 (eq:joint-refinement)
      returns     a JointSceneModel holding \widehat{f}_{{\rm J},\lambda,k}^{\,\alpha}
                  =Q_{{\rm J},\lambda,k}^{\alpha\beta}(\rho_{\rm J})_\beta
                  Eq. 83 (eq:joint-solution-map), with H_{\rm J} and \rho_{\rm J} of
                  Eq. 79 (eq:joint-normal-objects); at ridge 0 the exact choice
                  Eq. 80 (eq:joint-scene-solution)
    Formula, Eq. 82 (eq:joint-refinement):
      (H_{{\rm J},\lambda})_{\alpha\beta}\widehat f_{{\rm J},\lambda,0}^{\,\beta}
        =(\rho_{\rm J})_\alpha,
      (H_{{\rm J},\lambda})_{\alpha\beta}\widehat f_{{\rm J},\lambda,\iota}^{\,\beta}
        =(\rho_{\rm J})_\alpha
        +\lambda\delta_{\alpha\beta}\widehat f_{{\rm J},\lambda,\iota-1}^{\,\beta},
        \quad \iota=1,\ldots,k
    Beyond Secs. 2-6, which take \lambda as an absolute scalar: the relative ridge (on
      diag H_J; `absolute_ridge`), the convention of the paper's demonstration sections; the
      stopping rule (see `solve.ridged_solve`): Secs. 2-6 name the CG method but no tolerance.
    """
    config = SceneFitConfig() if config is None else config
    if config.precision != 'double' or config.diagnostic_precision != 'double':
        raise ValueError('only double precision is supported')
    xp = np if xp is None else xp
    if not references:
        raise ValueError("fit_joint needs at least one reference exposure")
    if not sciences:
        raise ValueError("fit_joint needs at least one science exposure; "
                         "use fit_reference for the reference-only "
                         "construction")
    _check_exposure_identities(("reference", references), ("science", sciences))
    n_sci = len(sciences)
    pos = _resolve_positions(positions, n_sci)
    _show_banner_once()
    t0 = time.time()
    pool = _fit_streams(xp, config.gpu_streams, len(references) + n_sci)
    ref_ops, ref_normal = _build_reference_operators(
        modes, references, config, xp, streams=pool)
    weighted = [WeightedScienceExposure(
        modes, s, x_adopted, xp=xp, backend=config.nufft_backend,
        eps=config.nufft_eps,
        dtype="complex128",
        upsampfac=config.nufft_upsampfac,
        real_structure=getattr(config, "real_structure", False),
        stream=(pool[(len(ref_ops) + b) % len(pool)] if pool else None))
        for b, (s, x_adopted) in enumerate(zip(sciences, pos))]
    scene_only = [b for b, member in enumerate(weighted) if member.scene_only]
    for b in scene_only:
        logger.warning("joint fit: science exposure %d is a scene-only member (%s): it "
                       "constrains the static scene like a reference exposure (weighting "
                       "operator Xi~^{-1}), and its transient flux is not measurable",
                       b, weighted[b].scene_only_reason)
    joint = JointNormalOperator(ref_normal, weighted)
    _distribute(joint, config, xp)
    rho = joint.rhs([exp.image for exp in references])
    diag = joint.diag()
    lam = absolute_ridge(config, diag, modes, xp)
    logger.info("joint fit: %d reference + %d science exposures (%d scene-only), "
                "%d modes, ridge lambda=%.3e, refine k=%d, profiled "
                "template columns per exposure: %s",
                len(ref_ops), n_sci, len(scene_only), modes.n_band, lam,
                config.refine,
                next((m.columns for m in weighted if not m.scene_only), []))
    f_hat, infos = ridged_solve(
        joint.apply, rho, lam, precond=jacobi_precond(diag, lam, xp=xp),
        refine=config.refine, tol=config.tol, maxiter=config.maxiter, xp=xp,
        label="joint fit", on_round=_round_check(config))
    logger.info("joint fit solved in %.2fs (%s iterations, final true rel "
                "res %.2e)", time.time() - t0,
                "+".join(str(i.iterations) for i in infos),
                infos[-1].true_residual)
    model = JointSceneModel(modes, _to_host(f_hat), joint, lam, diag, config,
                            infos, xp, sciences, weighted, pos,
                            references=references)
    return model
