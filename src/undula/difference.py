"""Rendering onto the science exposure and the native difference.

Implements the differencing step of both constructions:

    D = S - B f-hat        (native difference, science-side V = I),

Eq. "rendered-scene-subtraction" for the reference-only fit (Section
3.2) and Eq. "joint-difference" for the joint fit (Section 4.2), both
computed as the native difference of Sec. 5.4 (Eq.
"native-difference", written with the construction label oslash:
D_oslash|_I = S - B f-hat_{oslash,lam,k}).  The fitted scene is
rendered through the science exposure's own response B -- one type-2
NUFFT per expansion term (Eq. "science-render-nufft", Table 1 action
R3) -- and subtracted in place;
the science pixels are never resampled.  This module's product is the
NATIVE difference, the science-side transformation V = I (Section 3.2:
"first form the native difference with V = I, then apply the
prescribed V"; its scene-independent covariance is the script-C of
Section 3.5, Eq. "practical-background-covariance", joint script-C_J
of Eq. "joint-background-covariance" -- not the residual
static-scene response C of Section 3.1), which keeps the science
epoch's sharp PSF.  The prescribed V is applied downstream to form the
delivered difference: the adopted whitening (``undula.whitening``;
``undula.exact_whitening`` for the exact one) in the paper's flow, or V = I in
the workflow's "identity" mode, where the native difference is the
delivered one; the covariance-aware photometry (``undula.photometry``)
carries the correlated noise.

A `ScienceExposure` may carry a distinct transient response transfer
(chromatic transients: the transient's SED differs from the host's),
used only for the adopted template t-check = B-ring vartheta(x-check_{*,b})
(Eq. "joint-adopted-template"; Eq. "S" renders the true template t the
same way at x_*), with vartheta the unit point-source coefficients of
Eq. "scenespace" and ``x_adopted`` the adopted transient position
x-check_{*,b}; the host rendering
always uses the
static-sky response.

For a `JointSceneModel`, ``subtract`` recognizes a science exposure that
took part in the fit (by identity) and records it with its weighting
operator (``DifferenceResult.weighted_science_exposure``, an
`undula.joint.WeightedScienceExposure`), so that the photometry can
include the two science-reconstruction cross terms of the joint
difference covariance (Eq. "joint-cd").  The joint
construction defines a difference only for its fitted exposures
(Eq. "joint-difference"): a science exposure that did NOT take part in
the joint fit is rejected by ``subtract`` (ValueError) -- refit with
``fit_joint`` including it, or difference it against a reference-only
`SceneModel`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .geometry import ExposureGeometry
from .noise import DiagonalNoise, check_physical_noise, finite_image
from .operators import ResponseOperator
from .reference import SceneModel

logger = logging.getLogger("undula.difference")

__all__ = ["ScienceExposure", "DifferenceResult", "subtract", "template_position_columns"]

@dataclass(frozen=True)
class ScienceExposure:
    r"""One calibrated science exposure: pixels S + geometry + response +
    its two noise covariances, with an optional distinct transient
    response transfer (the B-ring of the paper).

    noise          : the scene-independent science covariance Xi~ of Eq.
                     "practical-input-covariance-components" (the
                     covariance the joint fit weights with, Eq.
                     "joint-deflated-precision", and the one the
                     whitening targets) as variance map + mask.
    physical_noise : optional diagonal of the PHYSICAL science covariance
                     Xi of Eq. "physical-noise-covariances" (conditioned
                     on the scene and the transient flux), a `DiagonalNoise`
                     with the same length and valid-pixel mask as
                     ``noise``.  The physical map belongs to the image, so
                     the Monte Carlo, the physical covariance actions and
                     the photometric variance read it from here, for a
                     science image inside the joint fit and outside it
                     alike.  None: no physical map; a consumer that needs
                     one falls back to ``noise`` with a logged message.

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      image           S_\ell, the pixels of science exposure b Eq. 14 (eq:S)
      geometry        the map \Gamma_b and the plane positions \bm{x}_\ell = \Gamma_b(\bm{u}_\ell)
                      Eq. 1 (eq:detector-to-shared)
      transfer        the effective kernel K_\ell behind B_{\ell\alpha} Eq. 12 (eq:row), held as
                      the centered transfer function W_{\ell\alpha}
                      Eq. 110 (eq:science-centered-transfer)
      noise           \widetilde\Xi Eq. 60 (eq:practical-input-covariance-components), diagonal as
                      Sec. 5 (sec:computation) restricts it
      transient_transfer
                      the transient kernel \mathring{K}_\ell behind \mathring{B}_{\ell\alpha}
                      Eq. 7 (eq:science-kernel-transport), Eq. 12 (eq:row); None: \mathring{B} = B
      physical_noise  \Xi Eq. 43 (eq:physical-noise-covariances), diagonal
    """

    image: object
    geometry: ExposureGeometry
    transfer: object
    noise: DiagonalNoise
    transient_transfer: object = None
    physical_noise: DiagonalNoise | None = None

    def __post_init__(self):
        # Sec. 2 excludes flagged pixels throughout; a zero weight does that
        # only for finite values, so non-finite values under the mask are
        # zeroed and a non-finite value on a valid pixel is refused
        object.__setattr__(self, "image",
                           finite_image(self.image, self.noise, "science"))
        check_physical_noise(self.noise, self.physical_noise,
                             self.geometry.nsamp, "science exposure")
        valid = self.noise.valid(self.geometry.nsamp)
        if np.any(valid & ~self.geometry.receiver_mask):
            raise ValueError("noise validity includes excluded geometry receiving rows")
        object.__setattr__(self, "geometry", self.geometry.with_receiver_mask(valid))


class DifferenceResult:
    r"""The difference product of one science exposure.

    Attributes
    ----------
    difference : (image-shaped) identity-V difference D = S - B f-hat.  On
                 the exposure's masked pixels it holds the science value S
                 itself (nothing is rendered there, see ``rendered``); every
                 consumer in the package masks before it reads.
    rendered   : the rendered static scene B f-hat (same shape); zero on
                 masked pixels, which are not receiving rows of B.
    model      : the static-scene fit used (SceneModel or JointSceneModel).
    science    : the ScienceExposure (the differenced exposure; its
                 ``physical_noise`` is the Xi the physical products read).
    weighted_science_exposure : the exposure with its weighting operator
                 M of Eq. "joint-deflated-precision" (an
                 `undula.joint.WeightedScienceExposure`, holding its
                 response operators and adopted template triplet) when the
                 difference belongs to a joint fit in which this exposure
                 took part -- its covariance then carries the cross terms
                 of the joint construction (Eq. "joint-cd"); None
                 otherwise.
    converged  : property -- every round of the fit behind this
                 difference reached its tolerance (False only under
                 ``SceneFitConfig.allow_unconverged=True``);
                 ``fit_true_residual`` is the worst round's true residual.

    The science-side operators are cached for photometry; access them
    through ``science_operator`` / ``transient_operator``.

    Paper
    -----
    Sec. 5.4 (sec:computable-statistics), Native Difference and Its Covariances.
      difference  (D_\oslash|_I)_\ell, the native difference Eq. 123 (eq:native-difference):
                  Eq. 39 (eq:rendered-scene-subtraction) (joint Eq. 92 (eq:joint-difference)) at
                  V = I
      rendered    B_{\ell\alpha}\widehat{f}_{\oslash,\lambda,k}^{\,\alpha}
                  Eq. 114 (eq:science-render-nufft)
      model       the static-scene fit \widehat{f}_{\oslash,\lambda,k}: SceneModel (reference-only)
                  or JointSceneModel (J) Eq. 116 (eq:generic-regularized-fit)
      science     science exposure b Eq. 14 (eq:S)
      weighted_science_exposure
                  exposure b with its weighting operator \mathcal{M}
                  Eq. 74 (eq:joint-deflated-precision) when it took part in the joint fit; its
                  covariance then carries the cross terms of Eq. 96 (eq:joint-cd)
    """

    def __init__(self, difference, rendered, model, science, sci_op,
                 tr_op, shape, weighted_science_exposure=None):
        self.difference = difference
        self.rendered = rendered
        self.model = model
        self.science = science
        self.shape = shape
        self._sci_op = sci_op
        self._tr_op = tr_op
        self.weighted_science_exposure = weighted_science_exposure
        self._cache = {}          # photometry objects reused across calls


    @property
    def science_operator(self) -> ResponseOperator:
        r"""Static-sky response operator B of the science exposure,
        weighted by the science noise (weights = Xi~^{-1} diagonal,
        zero on masked pixels).

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          returns  B_{\ell\alpha} of exposure b Eq. 12 (eq:row) with its forward and adjoint
                   actions Eq. 114 (eq:science-render-nufft),
                   Eq. 115 (eq:science-adjoint-nufft-action); its weights are the diagonal of
                   \widetilde\Xi^{-1}
        """
        return self._sci_op

    @property
    def transient_operator(self) -> ResponseOperator:
        r"""Transient response operator (B-ring); equals the science
        operator when no distinct transient transfer was given.

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          returns  \mathring{B}_{\ell\alpha} of exposure b, the transient response Eq. 12 (eq:row)
                   of the kernel \mathring{K}_\ell Eq. 7 (eq:science-kernel-transport) (B when no
                   distinct transient transfer was given)
        """
        return self._tr_op

    @property
    def is_joint_member(self) -> bool:
        """True when this exposure took part in the joint fit it is
        differenced against."""
        return self.weighted_science_exposure is not None

    @property
    def converged(self) -> bool:
        """Every round of the static-scene fit behind this difference
        reached its tolerance in the true residual."""
        return all(i.converged for i in getattr(self.model, "fit_info", []))

    @property
    def fit_true_residual(self) -> float:
        """The worst true relative residual among the fit's rounds."""
        infos = getattr(self.model, "fit_info", [])
        return max((float(i.true_residual) for i in infos), default=0.0)

    @property
    def x_adopted(self):
        r"""The adopted transient position ``x_adopted`` (the paper's
        x-check_{*,b}, Eq. "joint-adopted-template") at which this
        exposure's transient template was profiled in the joint fit
        (None otherwise).

        Paper
        -----
        Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
          returns  \check{\bm{x}}_{\star,b}, the adopted position at which the joint fit profiled
                   this exposure's triplet Eq. 15 (eq:joint-adopted-template) (None outside a joint
                   fit)
        """
        if self.weighted_science_exposure is None:
            return None
        return self.weighted_science_exposure.x_adopted

    @property
    def fitted_position(self):
        raise AttributeError(
            "DifferenceResult.fitted_position was renamed to DifferenceResult.x_adopted"
        )

    def transient_template(self, x_adopted, flux=1.0):
        r"""The transient template K-ring(x) = B-ring vartheta(x) at any plane position x
        (Eq. "S": the true template t at x_*): the point transient as it appears in the science
        exposure, unit total flux scaled by ``flux``.  Evaluated at
        ``x_adopted`` (the paper's x-check_{*,b}) this is the paper's
        adopted template t-check = T_{l1} (Eqs. "joint-adopted-template",
        "joint-tangent-columns"); at V = I and the true position it is
        also the transformed template tau = V t written after Eq.
        "general-residual-operator". The source-amplitude convention rests on
        ``ModeSet.point_source`` (the 1/L^2 of Eq. "scenespace") and the supplied
        physical response calibration. A finite profile is not renormalized;
        its retained pixel flux need not equal the input source amplitude.
        Returns a host array of the exposure's image shape.  It is zero on
        the exposure's masked pixels: the mask is part of the receiving
        rows of the response, so the response renders nothing there.

        Paper
        -----
        Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
          x_adopted  \check{\bm{x}}_{\star,b} Eq. 15 (eq:joint-adopted-template), or any plane
                     position \bm{x}
          flux       a flux F_b scaling the unit-flux template Eq. 14 (eq:S)
          returns    F_b\,\mathring{K}_\ell(\bm{x})
                     =F_b\,\mathring{B}_{\ell\alpha}\vartheta^\alpha(\bm{x}), with \vartheta of
                     Eq. 10 (eq:scenespace); at \check{\bm{x}}_{\star,b} the adopted template
                     \check{t}_\ell = T_{\ell 1} Eq. 15 (eq:joint-adopted-template)
        Formula, Eq. 14 (eq:S):
          S_\ell=B_{\ell\alpha}f^\alpha+F_bt_\ell+\eta_\ell,
          t_\ell:=\mathring{B}_{\ell\alpha}\vartheta^\alpha(\bm x_\star)
            =\mathring{K}_\ell(\bm x_\star)
        """
        triplet = self._saved_columns(x_adopted)
        if triplet is not None:
            return triplet[:, 0].reshape(self.shape) * flux
        xp = self.model.xp
        coeff = xp.asarray(self.model.modes.point_source(x_adopted))
        t_adopted = self._tr_op.apply(coeff).real
        t_adopted = t_adopted.get() if hasattr(t_adopted, "get") else t_adopted
        return np.asarray(t_adopted).reshape(self.shape) * flux

    def _saved_columns(self, position):
        """The last rendered triplet, or the joint fit's triplet at its adopted point."""
        if type(self._tr_op) is not ResponseOperator:
            return None
        if hasattr(self._tr_op.nufft, "_check_device"):
            self._tr_op.nufft._check_device()
        point, columns = self._cache.get("triplet", (None, None))
        if columns is not None and np.array_equal(position, point):
            return columns
        member = self.weighted_science_exposure
        if (member is not None and getattr(member, "transient_op", None) is self._tr_op
                and not member.scene_only and np.array_equal(position, member.x_adopted)):
            columns = member.T.real
            if hasattr(columns, "get"):
                columns = columns.get()
            return np.asarray(columns, float)
        return None

    def template_columns(self, x_adopted):
        r"""The adopted template triplet T_{lc}, c = 1, 2, 3, of Sec. 2.3
        (Eq. "joint-tangent-columns"): the adopted template t-check and
        the two single-axis dipole images partial_1 K-ring, partial_2 K-ring at the
        adopted position ``x_adopted`` (the paper's x-check_{*,b}).  At
        V = I these are the transformed
        triplet script-T_{pc} = V T_{lc} of Sec. 3.4 (Eq.
        "transformed-transient-template") that the weight of Eq.
        "flux-weight" is calibrated against (Eq.
        "flux-weight-calibration"; App. B, app:optimal-photometry:
        c = 1 the flux template, c >= 2 the nuisance templates).

        The dipole images are the paper's ANALYTIC partial derivatives
        (`template_position_columns`: partial_i K-ring = B-ring partial_i vartheta
        with partial_i vartheta^alpha = -2 pi i nu_{alpha,i} vartheta^alpha,
        Eq. "scenespace"), the only supported construction.  It is the
        SAME construction whose directions the weighting operator of
        ``fit_joint`` removes, so the fit and the weight share one
        subspace.  Returns (columns,
        names) with ``columns`` an (Nsamp, 3) host array
        ``[t-check, dt/dx, dt/dy]`` (zero on the exposure's masked pixels, which
        are not receiving rows of the response), and ``names`` =
        ["flux", "dx", "dy"].

        Paper
        -----
        Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
          x_adopted  \check{\bm{x}}_{\star,b} Eq. 15 (eq:joint-adopted-template)
          returns    T_{\ell c}, c = 1, 2, 3 (host, zero on masked pixels; names flux, dx, dy)
                     Eq. 17 (eq:joint-tangent-columns); at V = I also the transformed triplet
                     \mathscr{T}_{pc} Eq. 47 (eq:transformed-transient-template)
        Formula, Eq. 17 (eq:joint-tangent-columns):
          T_{\ell 1}:=\mathring{K}_\ell(\check{\bm x}_{\star,b})=\check t_\ell,\quad
          T_{\ell 2}:=\partial_1\mathring{K}_\ell(\check{\bm x}_{\star,b}),\quad
          T_{\ell 3}:=\partial_2\mathring{K}_\ell(\check{\bm x}_{\star,b})
        """
        x_adopted = np.asarray(x_adopted, float)
        triplet = self._saved_columns(x_adopted)
        if triplet is not None:
            return triplet.copy(), ["flux", "dx", "dy"]
        xp = self.model.xp
        cols = template_position_columns(self.model.modes, self._tr_op,
                                         x_adopted, xp=xp)
        host = [np.asarray(c.get() if hasattr(c, "get") else c, float).ravel()
                for c in cols]
        triplet = np.stack(host, axis=1)
        if type(self._tr_op) is ResponseOperator:
            self._cache["triplet"] = x_adopted.copy(), triplet.copy()
        return triplet, ["flux", "dx", "dy"]


def template_position_columns(modes, transient_op, x, xp=None):
    r"""The adopted template triplet at the plane position ``x`` -- in the
    fit, the adopted position x-check_{*,b} (paper Sec. 2.3, Eq.
    "joint-tangent-columns") -- as device arrays
    ``[t-check, partial_1 K-ring, partial_2 K-ring]``. The adopted triplet is
    fixed for the fit and photometry.

    The derivatives are the paper's (Eq. "joint-tangent-columns"): they
    act on the unit point-source coefficients alone,
    partial_i vartheta^alpha(x) = -2 pi i nu_{alpha,i} vartheta^alpha(x) (Eq.
    "scenespace"), so each dipole image is one rendering of a modified
    coefficient grid through the transient response B-ring -- exact for
    any transfer.  ``nu`` is in cycles per shared-plane unit, so the
    derivatives are per unit of shared-plane displacement.

    The dipoles use analytic Fourier-space derivatives. Finite differences
    can check these derivatives but are unavailable as a dipole option.

    Paper
    -----
    Sec. 2.3 (sec:template-position), Transient Templates and Position Uncertainty.
      transient_op  \mathring{B}_{\ell\alpha} Eq. 12 (eq:row)
      x             a plane position; in the fit the adopted \check{\bm{x}}_{\star,b}
                    Eq. 15 (eq:joint-adopted-template)
      returns       [T_{\ell 1}, T_{\ell 2}, T_{\ell 3}] Eq. 17 (eq:joint-tangent-columns), with
                    \partial_i\mathring K_\ell=\mathring B_{\ell\alpha}\partial_i\vartheta^\alpha,
                    the derivative of \vartheta of Eq. 10 (eq:scenespace) taken analytically
    Formula, Eq. 17 (eq:joint-tangent-columns):
      T_{\ell 1}:=\mathring{K}_\ell(\check{\bm x}_{\star,b})=\check t_\ell,\quad
      T_{\ell 2}:=\partial_1\mathring{K}_\ell(\check{\bm x}_{\star,b}),\quad
      T_{\ell 3}:=\partial_2\mathring{K}_\ell(\check{\bm x}_{\star,b})
    """
    xp = np if xp is None else xp
    x = np.asarray(x, float)
    vartheta = modes.point_source(x)          # vartheta(x), (side, side)
    cols = [transient_op.apply(xp.asarray(vartheta)).real]    # T_{l1} = t-check
    return cols + _template_derivatives(modes, transient_op, vartheta, xp)


def _template_derivatives(modes, transient_op, vartheta, xp):
    """The two derivative columns of the same point source as the flux column."""
    cols = []
    NUx, NUy = modes.freqs
    for nu in (NUx, NUy):                     # T_{l2}, T_{l3} = partial_i K-ring
        cols.append(transient_op.apply(
            xp.asarray((-2j * np.pi) * nu * vartheta)).real)
    return cols


def subtract(model: SceneModel, science: ScienceExposure
             ) -> DifferenceResult:
    r"""Form the native difference of one science exposure (Eq.
    "native-difference").

    Renders the fitted scene through the science response and subtracts:
    D = S - B f-hat.  Masked science pixels keep their raw difference
    value in the image but carry zero weight in every downstream
    statistical product.

    With a `JointSceneModel`, the science exposure must be one of the
    fitted exposures (recognized by identity); its cached operators are
    reused and its difference is the joint difference D_J of
    Eq. "joint-difference".  The joint construction defines no
    difference for an exposure outside the fit -- refit with
    ``fit_joint`` including it, or use the reference-only
    construction.

    The tile model is periodic, which imposes TWO separate boundary
    conditions, with two different numbers.

    (1) FITTED pixels keep full weight at the seam.  The pixels
    either side of it are adjacent in the model, so a sky differing
    across opposite tile edges asks the band-limited scene for a step it
    cannot make, and the least-squares compromise rings into the interior
    as ~1/distance (~7% of the edge contrast at 1-2 px).  That static
    residual of a non-periodic sky is a known, unmitigated limitation: no
    gutter or weight taper is applied at the tile seam.

    (2) No REPORTED pixel may see a periodic copy.  Science pixels whose
    plane positions fall outside the [0, L) box see the wrapped scene (and
    wrapped transient template) outright, and pixels near the edge see it
    through the tail of their own response.  Report only the interior:
    clear of the response's roll-dependent reach
    (``WorkflowConfig.cutout_margin``).

    Paper
    -----
    Sec. 5.4 (sec:computable-statistics), Native Difference and Its Covariances.
      model    the fit \widehat{f}_{\oslash,\lambda,k}: SceneModel or JointSceneModel
               Eq. 116 (eq:generic-regularized-fit)
      science  science exposure b (S_\ell, B_{\ell\alpha}) Eq. 14 (eq:S); on a JointSceneModel one
               of the fitted exposures
      returns  a DifferenceResult holding (D_\oslash|_I)_\ell Eq. 123 (eq:native-difference), i.e.
               Eq. 39 (eq:rendered-scene-subtraction) (joint Eq. 92 (eq:joint-difference)) at
               V = I; the rendering is one forward action of B Eq. 114 (eq:science-render-nufft)
    Formula, Eq. 123 (eq:native-difference):
      (D_{\oslash}|_I)_\ell(b):=S_\ell(b)
        -B_{\ell\alpha}(b)\,\widehat f_{\oslash,\lambda,k}^{\,\alpha}
    """
    model.require_fitted_scene("subtract")
    xp = model.xp
    cfg = model.config
    img = np.asarray(science.image, float)
    shape = img.shape if img.ndim == 2 else (img.size,)
    if img.size != science.geometry.nsamp:
        raise ValueError(
            f"science image has {img.size} pixels, geometry has "
            f"{science.geometry.nsamp} samples")
    weighted = None
    if getattr(model, "branch", "reference") == "joint":
        b = model.science_index(science)
        if b is None:
            raise ValueError(
                "this science exposure did not take part in the joint fit; "
                "the joint construction differences only its fitted "
                "exposures (paper Eq. 'joint-difference') -- "
                "refit with fit_joint including it, or use the "
                "reference-only construction")
        weighted = model.weighted_science_exposures[b]
    if weighted is not None:
        sci_op, tr_op = weighted.op, weighted.transient_op
    else:
        w = science.noise.weights(science.geometry.nsamp)
        sci_op = ResponseOperator.from_config(
            model.modes, science.geometry, science.transfer, cfg, weights=w, xp=xp)
        if science.transient_transfer is None:
            tr_op = sci_op
        else:
            tr_op = ResponseOperator.from_config(
                model.modes, science.geometry, science.transient_transfer, cfg, xp=xp)
    rendered = sci_op.apply(model.device_coefficients()).real
    rendered = rendered.get() if hasattr(rendered, "get") else rendered
    rendered = np.asarray(rendered).reshape(shape)
    D = img.reshape(shape) - rendered
    logger.info("%s difference formed: %d science pixels, rendered RMS %.4g",
                "joint" if weighted is not None else "reference-only",
                img.size, float(np.sqrt(np.mean(rendered**2))))
    return DifferenceResult(D, rendered, model, science, sci_op, tr_op,
                            shape, weighted_science_exposure=weighted)
