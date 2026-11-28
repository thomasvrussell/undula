"""Monte Carlo noise propagation: the noise-realization ensemble of
paper Sec. 5.7.

The construction is a FIXED LINEAR map from the input images to the
difference and the flux (the static-scene fit of Sec. 5.3, the native
difference of Sec. 5.4, the adopted whitening of Sec. 5.5 and the
photometric weight of Sec. 5.6, all frozen before any draw), so noise
propagation is the data prescription applied to noise: draw
independent zero-mean reference and science noise, eps^(s) with
covariance Sigma and eta_b^(s) with covariance Xi_b for every science
exposure (Eq. "physical-noise-covariances"), and substitute them for
the data throughout (Sec. 5.7):

    reference-only:  e^(s) = Q_{lam,k} sum_a A_a^H Sigma~^{-1} eps_a^(s),
    joint:           e^(s) = Q_{J,lam,k} [ sum_a A_a^H Sigma~^{-1} eps_a^(s)
                         + sum_{script-b} B_{script-b}^H M_{script-b} eta_{script-b}^(s) ],
    either:          d_b^(s) = eta_b^(s) - B_b e^(s),  F_b^(s) = omega_b^H d_b^(s),

with script-b (the paper's family label) running over every fitted
science exposure and b the one differenced: e^(s) is Eq.
"generic-regularized-fit" with the right-hand side of Eq. "matfree-rhs"
evaluated on the noise (construction label oslash: omitted for the
reference-only construction, J for the joint one).

Cov(e) is then the fit covariance Pi (paper Eqs. "scene-covariance" /
"joint-scene-covariance") EXACTLY in expectation, with no stationarity
or surrogate approximation, for any (lam, k) and both constructions;
the joint cross terms of Eq. "joint-cd" appear automatically because
each eta_b is shared between the fit and its own difference -- Sec.
5.7: "each science-noise realization is used in both the static-scene
fit and the corresponding difference".  Every product -- the variance
map and the covariance of a selected region (the two products Sec. 5.7
names), the flux variance with photometric weights held fixed and the
cross-epoch (light-curve) flux covariance of Eqs. "crossepoch" /
"joint-crossepoch" (the two extensions of its footnote) -- is the
plain uncentered sample moment of the COMPLETE difference draws:
unbiased for any N_MC because the draws have zero mean, positive
semidefinite by construction, and of one form for the two
constructions.  A sampled variance has relative rms sqrt(2/N_MC), the
error bar half of that.  The flux variance so sampled is an
independent check of the direct calculation of Eq.
"computable-flux-variance"; the closed form of the cross-epoch
covariance (companion note light_curve_covariance) is not implemented.

Sec. 5.7 draws the noise from the physical covariances of Eq.
"physical-noise-covariances", in the diagonal specialization Section 5
states for the implementation (masked pixels carry zero weight, hence
zero noise).  Each image carries its own physical variance map,
``physical_noise`` of its `ReferenceExposure` / `ScienceExposure`, and
the ensemble reads it from
there: no variance argument is needed.  When no physical map is given
for an image, its noise is drawn from the scene-independent variance
recorded on that image when it was built (its ``noise``: Sigma~ or Xi~,
Eq. "practical-input-covariance-components"), which the model already
holds, so nothing needs to be passed for that case; because this module
is designed for the physical variance of the delivered difference
image, such a fallback announces itself with one logged warning naming
the images.  ``component="scene-independent"`` draws every image from its
``noise`` on purpose, silently.  ``NoiseEnsemble.component`` records
'physical', 'scene-independent' or 'mixed', and ``image_components`` the
per-image record.  The solution map keeps its scene-blind weighting
either way.

The reference-only construction would admit a cheaper variant: its
science noise never enters the fit, so the science term could be added
ANALYTICALLY -- Theta = V Xi V^H on the products, with only the
propagated reference term -B e^(s) sampled -- which removes the science
share from the sampling error at no extra solve.  It is deliberately
NOT implemented: paper Sec. 5.7 pushes complete draws through the same
prescription as the data for either construction, and this module
follows the paper rather than keep a second branch.

Each draw costs one fit-type solve at LOOSE tolerance (``tol`` = 1e-3 by
default), and that tolerance must be REACHED: every draw solve is judged
by its true residual and raises `solve.ConvergenceError` when it misses
it, unless ``SceneFitConfig.allow_unconverged`` (the ensemble then
records ``converged=False``).  At ``tol`` = 1e-3, rendered draws have
relative solver errors of order 1e-3 to 1e-2, which is negligible
against the Monte Carlo sampling error of the products (>= 7 % on a
variance at N_MC = 400, 14 % at 100).  The
draws are solved in lockstep multi-RHS chunks (``batch``): all
right-hand sides of a chunk share one batched operator application per
CG iteration (n_trans NUFFT plans), which is several times cheaper
than a serial loop on GPU (on CPU the chunk is kept cache-sized) while
producing the SAME ensemble for every batch size.  The ensemble is
drawn ONCE per fit and amortized over every epoch, candidate, and
product, including the full light-curve cross-epoch covariance matrix.

Products: `variance_map`, `covariance_disk`, `flux_variance`, and
`flux_light_curve_covariance` (the full cross-epoch flux covariance of
a set of difference products sharing this fit), all sample moments of
`NoiseEnsemble.difference_draws`.  With a transformation V (the adopted
whitening V-bullet) the flux products contract the WHITENED draws
V d^(s) with the delivered-frame weight; no weight is pulled back onto
the native draws.  Each product records its own component, the
covariance its draws describe (`NoiseEnsemble.product_component`:
'mixed' when the fit images and the product's science image were drawn
from different covariances; ``return_component=True``,
``CovarianceDisk.component``).
The dense small-tile oracles in ``undula.oracle`` provide an independent
check on the estimates.

`noise_absorption` runs the same engine for a different question: the
leverage score script-L_b of paper Sec. 6.1 (Eq. "mc-leverage") -- how
much of the differenced exposure's own noise the joint fit writes into
the scene and renders back into that exposure.

A scene-only member of a joint fit (`undula.joint.WeightedScienceExposure.
scene_only`: its adopted template has no valid pixel)
enters the draws like a reference exposure (M = Xi~^{-1}), and its
difference keeps its variance map and covariance blocks; its flux and
leverage do not exist, so `NoiseEnsemble.flux_variance`,
`NoiseEnsemble.flux_light_curve_covariance` and `noise_absorption`
refuse its product with ValueError naming the reason.
"""
from __future__ import annotations

import logging
import time
import weakref
from dataclasses import dataclass

import numpy as np

from .difference import DifferenceResult
from .noise import physical_variance
from .photometry import (
    _apply_weighting_many,
    _nested_summary,
    _reference_exposures,
    _refuse_scene_only,
    _science_index,
    _weighted_science_exposure,
    _weighted_science_exposures,
)
from .reference import SceneModel, _to_host
from .solve import check_converged

logger = logging.getLogger("undula.mc")

#: The two covariances a draw can come from (Eq.
#: "practical-input-covariance-components").
COMPONENTS = ("physical", "scene-independent")

_FALLBACK = (
    "%s: %d image(s) carry no physical variance map (physical_noise, the diagonal of "
    "Sigma / Xi of Eq. 'physical-noise-covariances'), so their noise is drawn from the "
    "scene-independent variance recorded on the image (Sigma~ / Xi~, Eq. "
    "'practical-input-covariance-components'): %s.  The products then describe the "
    "scene-independent covariance for those images.  Attach physical_noise="
    "DiagonalNoise(variance, mask=...) to each image for physical products, or request "
    "the scene-independent draws explicitly with component='scene-independent'.")


def _summary_component(components) -> str:
    comps = set(components)
    if comps == {"physical"}:
        return "physical"
    if comps <= {"scene-independent"}:
        return "scene-independent"
    return "mixed"


class _ObjectKeyed:
    """A cache keyed by the IDENTITY of a live object, held through a weak
    reference: an entry dies with its object, and a new object that happens
    to reuse a dead object's ``id`` never receives the dead object's entry.
    Works for unhashable objects (frozen dataclasses holding arrays)."""

    def __init__(self):
        self._d = {}

    def get(self, obj):
        hit = self._d.get(id(obj))
        if hit is None:
            return None
        ref, value = hit
        if ref() is obj:
            return value
        del self._d[id(obj)]              # a stale entry under a reused id
        return None

    def set(self, obj, value):
        key = id(obj)
        store = self._d

        def drop(dead, key=key, store=store):
            cur = store.get(key)
            if cur is not None and cur[0] is dead:
                del store[key]

        store[key] = (weakref.ref(obj, drop), value)

    def __len__(self):
        return sum(1 for ref, _ in list(self._d.values()) if ref() is not None)




@dataclass
class CovarianceDisk:
    r"""Dense difference-covariance block of the valid pixels within
    ``radius`` of ``center`` (image coordinates x = column, y = row).

    block   : (m, m) covariance;
    indices : flat image indices of the m pixels (row-major);
    center, radius : the request;
    component : the covariance the draws behind the block describe
              ('physical', 'scene-independent' or 'mixed';
              `NoiseEnsemble.product_component`).

    Paper
    -----
    Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
      block      the covariance matrix of a selected region: (\Delta^\bullet_\oslash)_{pq}
                   (delivered) or (\Delta_\oslash|_I)_{\ell m} (native)
                   Eq. 147 (eq:delivered-physical-covariance), Eq. 46 (eq:cd), Eq. 96 (eq:joint-cd)
      indices    the selected pixels p, q
      component  'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                   Eq. 43 (eq:physical-noise-covariances),
                   Eq. 60 (eq:practical-input-covariance-components)
    """

    block: np.ndarray
    indices: np.ndarray
    center: tuple
    radius: float
    component: str = None


def _science_pieces(diff: DifferenceResult):
    """(valid mask, Xi~ diagonal on valid pixels, plane positions), all host."""
    sci = diff.science_operator
    w = np.asarray(_to_host(sci.weights), float)
    valid = w > 0
    xi_si = np.where(valid, 1.0 / np.where(valid, w, 1.0), 0.0)
    return valid, xi_si, sci.geometry.positions


def _disk_indices(diff, center, radius):
    ny, nx = diff.shape
    cy, cx = float(center[1]), float(center[0])
    rr, cc = np.mgrid[0:ny, 0:nx]
    inside = (rr - cy) ** 2 + (cc - cx) ** 2 <= float(radius) ** 2
    valid, _, _ = _science_pieces(diff)
    sel = np.flatnonzero(inside.ravel() & valid)
    if sel.size == 0:
        raise ValueError("no valid pixels inside the requested disk")
    return sel, rr.ravel()[sel], cc.ravel()[sel]


__all__ = ["CovarianceDisk", "NoiseEnsemble", "draw_ensemble",
           "noise_absorption"]


def _trim_pool(xp):
    """Return cupy's cached pool blocks to the driver.  cuFINUFFT and
    cuFFT allocate their plan buffers OUTSIDE the cupy pool, so on
    large tiles a pool grown by the fit's temporaries starves them; a
    trim at chunk boundaries costs microseconds and keeps both
    allocators fed.  No-op on numpy."""
    get = getattr(xp, "get_default_memory_pool", None)
    if get is not None:
        get().free_all_blocks()


class NoiseEnsemble:
    r"""N_MC noise realizations of one static-scene fit, in mode space,
    with the science-noise draws that complete them into difference
    draws.

    Build with `draw_ensemble`.  Attributes: ``model``, ``n_mc`` (the
    paper's N_MC), ``seed``, ``draws`` (N_MC host coefficient grids of
    the fit noise e^(s)), ``component`` ('physical' when every image of
    the fit was drawn from its physical map, 'scene-independent' when
    every one was drawn from its scene-independent ``noise`` -- requested
    with ``component="scene-independent"`` or by fallback -- and 'mixed'
    otherwise; it covers the images of the FIT only -- the covariance a
    product's draws describe, its science image included, is
    `product_component`, which every product returns with
    ``return_component=True`` and `CovarianceDisk` records),
    ``image_components`` (per image of the fit, and per
    non-member science image once drawn), ``solve_records`` /
    ``converged`` (the draw and product-baseline solves), and, for a joint
    model, ``eta[b]`` -- the (N_MC, Nsamp) science-noise draws of
    fitted exposure b that entered the fit.  `science_draws` returns
    the science draws of any product (a member's ``eta[b]``, or fresh
    seed-reproducible draws for a non-member) and `difference_draws`
    the complete draws d^(s) = eta^(s) - B e^(s) that every product
    contracts (paper Sec. 5.7).

    Paper
    -----
    Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
      model           the frozen fit \widehat f_{\oslash,\lambda,k} =
                        Q_{\oslash,\lambda,k}\rho_\oslash  Eq. 116 (eq:generic-regularized-fit)
      n_mc            N_{\rm MC}, the number of realizations (the symbol of
                        Sec. 6.1 (sec:overfitting-certificate); the ensemble of
                        Sec. 5.7 (sec:monte-carlo))
      tol, maxiter    the draw solves Q_{\oslash,\lambda,k}g    Eq. 122 (eq:solution-map-action)
      component       'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                        Eq. 43 (eq:physical-noise-covariances),
                        Eq. 60 (eq:practical-input-covariance-components)


      .draws          the fit noise e^{(s)}, of covariance \Pi (joint: \Pi_{\rm J})
                        Eq. 44 (eq:scene-covariance), Eq. 94 (eq:joint-scene-covariance)
      .eta[b]         \eta^{(s)} of fitted science exposure \mathscr b (joint)
                        Eq. 43 (eq:physical-noise-covariances)
    Formula, Eq. 121 (eq:matfree-rhs), on the noise (R \to \epsilon^{(s)}, S \to \eta^{(s)}):
      \rho_\alpha = A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}R_j, (\rho_{\rm J})_\alpha =
      \rho_\alpha + \sum_{\mathscr b\in\mathcal B} B_{\ell\alpha}^*(\mathscr b)
      \mathcal M^{\ell m}(\mathscr b) S_m(\mathscr b)
    Differs from the paper: an image without a physical map (``physical_noise``) is drawn from the
      scene-independent variance recorded on it (\widetilde\Sigma or \widetilde\Xi of
      Eq. 60 (eq:practical-input-covariance-components)), with one logged warning, so for that image
      the products describe the first term of Eq. 61 (eq:practical-covariance-components) instead of
      \Sigma or \Xi of Eq. 43 (eq:physical-noise-covariances); ``component`` records it.
    """

    def __init__(self, model: SceneModel, n_mc: int, seed=0, tol=1e-3,
                 maxiter=None, batch=None, component="physical"):
        if not isinstance(component, str):
            raise TypeError(
                "NoiseEnsemble / draw_ensemble: component must be 'physical' or "
                "'scene-independent'; the variance maps are read from the images "
                "through exposure.physical_noise")
        if component not in COMPONENTS:
            raise ValueError(f"component {component!r} not in {COMPONENTS}")
        self.requested_component = component
        self.model = model
        if int(n_mc) < 1:
            raise ValueError(f"n_mc must be an integer >= 1, got {n_mc!r} (an "
                             "ensemble needs at least one draw)")
        self.n_mc = int(n_mc)
        self.seed = int(seed)
        # the draws' ridged solves are the fit's systems: at least the
        # fit's budget (``SceneModel._budget``)
        self.tol, self.maxiter = float(tol), int(model._budget(maxiter))
        xp = model.xp
        # CPU default 8, not 32: FINUFFT allocates the whole n_trans
        # fine-grid stack at once, and past ~8 tile-sized grids the
        # working set leaves CPU cache and larger batches slow down
        default = min(self.n_mc, 32 if xp is not np else 8)
        self.batch = default if batch is None else \
            max(1, min(int(batch), self.n_mc))
        normal = model._normal
        ref_normal = getattr(normal, "reference", normal)
        ops = getattr(ref_normal, "operators", None)
        if ops is None:
            raise ValueError("the fit's normal operator does not retain "
                             "per-exposure response operators")
        members = _weighted_science_exposures(model)
        rng = np.random.default_rng(seed)
        # noise is DRAWN from the physical variances of the images
        # (physical_noise, Eq. "physical-noise-covariances"), while the
        # solution map keeps its scene-blind Sigma~^{-1} weighting -- so
        # Cov(e) = Q_{lam,k} H[Sigma] Q_{lam,k} (joint: Q_{J,lam,k}
        # H_J[Sigma, Xi] Q_{J,lam,k}; Eqs. "normal-matrix-of-covariance" /
        # "joint-normal-matrix-of-covariance"), the propagated PHYSICAL
        # scene covariance.
        exposures = _reference_exposures(model)
        if len(exposures) != len(ops):
            exposures = [None] * len(ops)
        self.image_components = {}
        fallback = []

        def std_of(w, exposure, label):
            """Per-pixel noise STANDARD DEVIATION of one image: the square
            root of its diagonal physical variance (Sigma_ii or Xi_ll,
            the diagonal specialization of Sigma and Xi_b of Eq.
            "physical-noise-covariances"), read from the image, or of its
            scene-independent variance 1 / w~ (fallback / requested)."""
            pv = (None if (component == "scene-independent" or exposure is None)
                  else physical_variance(exposure))
            if pv is None:
                self.image_components[label] = "scene-independent"
                if component == "physical":
                    fallback.append(label)
                return np.where(w > 0, 1.0 / np.sqrt(np.where(w > 0, w, 1.0)), 0.0)
            if pv.size != w.size:
                raise ValueError(f"{label}: physical_noise has {pv.size} pixels for "
                                 f"{w.size}")
            self.image_components[label] = "physical"
            return np.where(w > 0, np.sqrt(pv), 0.0)

        ref_std = []
        for a, (op, exposure) in enumerate(zip(ops, exposures)):
            w = np.asarray(_to_host(op.weights), float)
            ref_std.append(std_of(
                w, exposure, f"reference exposure {a}"))
        sci_std = []
        for b, member in enumerate(members):
            w = np.asarray(_to_host(member.op.weights), float)
            sci_std.append(std_of(
                w, getattr(member, "science", None), f"science exposure {b} (fitted)"))
        # the variance each fitted science image was drawn from: also the
        # zeta baseline of a member (the baseline and the draws use one
        # variance)
        self._eta_variance = [s * s for s in sci_std]
        self.component = _summary_component(self.image_components.values())
        self._fit_components = dict(self.image_components)
        if fallback:
            logger.warning(_FALLBACK, "draw_ensemble", len(fallback), ", ".join(fallback))
        records = getattr(model, "solve_records", None)
        n_records = len(records) if records is not None else 0
        t0 = time.time()
        self.draws = []
        self.eta = [np.empty((self.n_mc, s.size)) for s in sci_std]
        iters, chunks = 0, 0
        for m0 in range(0, self.n_mc, self.batch):
            _trim_pool(xp)          # let the batched NUFFT plans breathe
            mc = min(self.batch, self.n_mc - m0)
            # draw the chunk's noise in the SAME per-draw order as a
            # serial loop, so the ensemble is seed-reproducible and
            # independent of the batch size
            # a short last chunk is zero-padded to the full batch so the
            # cached n_trans plans are reused (a zero draw converges
            # immediately and is frozen; no second plan set is built)
            eps_c = [np.zeros((self.batch, s.size)) for s in ref_std]
            eta_c = [np.zeros((self.batch, s.size)) for s in sci_std]
            for j in range(mc):     # eps^(s) = sqrt(Sigma_ii) z, eta^(s) = sqrt(Xi_ll) z
                for a, s in enumerate(ref_std):
                    eps_c[a][j] = rng.normal(size=s.size) * s
                for b, s in enumerate(sci_std):
                    eta_c[b][j] = rng.normal(size=s.size) * s
            rhs = xp.zeros(
                (self.batch, model.modes.side, model.modes.side), complex)
            for op, eps in zip(ops, eps_c):
                rhs += op.adjoint_weighted_many(
                    xp.asarray(eps).astype(complex))
            for b, (member, eta) in enumerate(zip(members, eta_c)):
                self.eta[b][m0:m0 + mc] = eta[:mc]
                rhs += member.op.adjoint_many(_apply_weighting_many(
                    member, xp.asarray(eta).astype(complex)))
            e, it = model.q_apply_many(rhs, tol=self.tol,
                                       maxiter=self.maxiter)
            iters += int(it)
            chunks += 1
            for row in e[:mc]:
                self.draws.append(np.asarray(_to_host(row)))
        logger.info("noise ensemble: N_MC=%d draws of the %s fit in %.1fs "
                    "(batch %d; mean %.0f lockstep CG iterations per "
                    "chunk; component %s)", self.n_mc,
                    getattr(model, "branch", "reference"),
                    time.time() - t0, self.batch, iters / max(chunks, 1),
                    self.component)
        # the draw solves: the model checks each one against ``tol`` in
        # the true residual and raises unless allow_unconverged;
        # the ensemble keeps their records and refuses an unconverged one
        # the model let through without that permission
        self.solve_records = list(records[n_records:]) if records is not None else []
        bad = [r for r in self.solve_records if not r.converged]
        allow = bool(getattr(getattr(model, "config", None), "allow_unconverged", False))
        if bad and not allow:
            check_converged(bad[0], allow_unconverged=False, label="Monte Carlo draws")
        self.converged = not bad
        if bad:
            logger.warning("noise ensemble: %d of %d draw solves did not reach tol "
                           "%.1e (allow_unconverged=True); the ensemble is marked "
                           "converged=False", len(bad), len(self.solve_records), self.tol)
        self._rendered = _ObjectKeyed()     # product -> rendered draws
        self._subseeds = _ObjectKeyed()     # science exposure -> sub-seed of its draws
        self._next_subseed = 0


    def _member_index(self, diff: DifferenceResult):
        """The index of the product's science exposure among the fitted
        science exposures of a joint model (its draws are ``eta[b]``), or
        None for a product whose science image is not in the fit."""
        if _weighted_science_exposure(diff) is None:
            return None
        return _science_index(self.model, diff.science)

    # -- rendered draws ---------------------------------------------------
    def rendered(self, diff: DifferenceResult) -> np.ndarray:
        r"""(N_MC, Nsamp) host array of the rendered fit-noise draws
        (B e^(s)).real on this difference product's science pixels,
        zero on masked pixels; cached per product, keyed by the product
        object through a weak reference so garbage-collected product ids
        are never aliased.

        Paper
        -----
        Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
          diff     science exposure b and its response B_{\ell\alpha}  Eq. 12 (eq:row)
          returns  B_{\ell\alpha}e^{(s)\alpha}, the rendering of the native difference applied to
                     the fit noise
                     Eq. 123 (eq:native-difference), Eq. 114 (eq:science-render-nufft)
        """
        hit = self._rendered.get(diff)
        if hit is not None:
            return hit
        if diff.model is not self.model:
            raise ValueError("the difference product belongs to a "
                             "different fit than this ensemble")
        xp = self.model.xp
        sci = diff.science_operator
        valid = np.asarray(_to_host(sci.weights), float) > 0
        rendered_draws = np.empty((self.n_mc, valid.size))
        side = self.model.modes.side
        for m0 in range(0, self.n_mc, self.batch):
            _trim_pool(xp)
            mc = min(self.batch, self.n_mc - m0)
            e_batch = xp.zeros((self.batch, side, side), complex)  # pad: reuse plans
            e_batch[:mc] = xp.asarray(np.stack(self.draws[m0:m0 + mc]))
            batch_rendered = sci.apply_many(e_batch).real
            rendered_draws[m0:m0 + mc] = np.asarray(_to_host(batch_rendered[:mc])) * valid
        self._rendered.set(diff, rendered_draws)
        return rendered_draws

    # -- science-noise and complete difference draws ----------------------
    def science_draws(self, diff: DifferenceResult) -> np.ndarray:
        r"""(N_MC, Nsamp) host array of the science-noise draws eta^(s)
        of this product's science exposure, zero on masked pixels.

        A joint-fit MEMBER returns the very draws that entered the fit
        (``eta[b]``, drawn at construction from the image's physical map
        or its fallback), so the fit and the difference share one
        realization and the science--scene cross terms of paper Eq.
        "joint-cd" are retained (the variance comes from the image's
        ``physical_noise``; there is no variance argument).  Any other product draws
        eta^(s) = sqrt(Xi) z^(s) from its image's physical map
        (``diff.science.physical_noise``), or from its scene-independent
        ``noise`` (Xi~) when it carries none -- with one warning per image
        -- or when the ensemble was drawn with
        ``component="scene-independent"``. The standard normals z^(s)
        are regenerated from a sub-seed of the ensemble seed that is
        fixed per science exposure (in order of first use), so repeated
        calls share one realization and the ensemble stays
        seed-reproducible.

        Paper
        -----
        Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
          diff     science exposure b

          returns  \eta^{(s)}_\ell, zero mean, covariance \Xi (a joint member: the draws of the fit)
                     Eq. 43 (eq:physical-noise-covariances)
        Differs from the paper: as in `NoiseEnsemble`, an image without a physical map is drawn from
          its scene-independent variance (\widetilde\Sigma or \widetilde\Xi of
          Eq. 60 (eq:practical-input-covariance-components)), which `product_component` reports.
        """
        b = self._member_index(diff)
        if b is not None:
            return self.eta[b]
        std = np.sqrt(self._science_variance(diff))
        entry = self._subseeds.get(diff.science)
        if entry is None:
            # monotonic, so a new exposure never inherits a dead one's sub-seed
            entry = dict(sub=self._next_subseed, warned=False)
            self._next_subseed += 1
            self._subseeds.set(diff.science, entry)
        rng = np.random.default_rng([self.seed, 104729, entry["sub"]])
        return rng.normal(size=(self.n_mc, std.size)) * std

    def _science_variance(self, diff: DifferenceResult) -> np.ndarray:
        """The flat variance (0 on masked pixels) the science draws of
        this product use: a member's variance drawn in the fit; else the
        image's physical map, or its
        scene-independent Xi~ (fallback, warned once per image, or
        requested).  It is also the variance of the zeta baseline of
        `flux_variance` (the baseline and the draws share one variance)."""
        b = self._member_index(diff)
        if b is not None:
            return self._eta_variance[b]
        valid, xi_si, _ = _science_pieces(diff)
        pv = (None if self.requested_component == "scene-independent"
              else physical_variance(diff.science))
        entry = self._subseeds.get(diff.science)
        label = ("differenced science exposure (not in the fit) #"
                 + str(entry["sub"] if entry is not None else self._next_subseed))
        if pv is None:
            self.image_components[label] = "scene-independent"
            if self.requested_component == "physical" and not (entry or {}).get("warned"):
                logger.warning(_FALLBACK, "NoiseEnsemble", 1, label)
                if entry is None:
                    entry = dict(sub=self._next_subseed, warned=True)
                    self._next_subseed += 1
                    self._subseeds.set(diff.science, entry)
                entry["warned"] = True
            return np.where(valid, xi_si, 0.0)
        self.image_components[label] = "physical"
        return np.where(valid, pv, 0.0)

    def product_component(self, diff: DifferenceResult) -> str:
        """'physical', 'scene-independent' or 'mixed': the covariance the
        complete draws of this product describe -- every image of the fit
        (whose draws enter through e^(s)) and the product's own science
        image (a product records its own component, which is 'mixed'
        when the fit images were drawn from their physical maps and a
        science image outside the fit from its scene-independent
        variance, or the reverse; ``component`` of the ensemble covers the
        fit images only).  Every product method returns it with
        ``return_component=True``."""
        comps = list(self._fit_components.values())
        if self._member_index(diff) is None:
            if (self.requested_component == "scene-independent"
                  or physical_variance(diff.science) is None):
                comps.append("scene-independent")
            else:
                comps.append("physical")
        return _summary_component(comps)

    def products_component(self, diffs) -> str:
        """The component of a product built from the draws of several
        difference products (the light-curve covariance): 'physical' or
        'scene-independent' when every image behind them was drawn from
        that covariance, else 'mixed'."""
        diffs = list(diffs)
        comps = [self.product_component(d) for d in diffs]
        if not comps:
            return _summary_component(self._fit_components.values())
        if len(set(comps)) == 1:
            return comps[0]
        return "mixed"

    def difference_draws(self, diff: DifferenceResult,
                         transform=None) -> np.ndarray:
        r"""(N_MC, Nsamp) host array of the COMPLETE difference draws
        d^(s) = eta^(s) - B e^(s) -- the data prescription applied to
        the noise, R -> eps^(s), S -> eta^(s) (paper Sec. 5.7) -- zero
        on masked pixels; with ``transform`` the delivered draws
        V-bullet d^(s) (Eq. "delivered-difference" applied to noise).
        Every product of this class is a plain sample moment of these
        draws, for either construction (Sec. 5.7).

        The reference-only construction would admit a cheaper variant:
        its science noise never enters the fit, so the science term
        could be added analytically (Theta = V Xi V^H on the products,
        only the propagated term -B e^(s) sampled), which removes the
        science share from the sampling error at no extra solve.  It is
        deliberately not implemented: paper Sec. 5.7 pushes complete
        draws through the same prescription as the data for either
        construction, and this module follows the paper rather than
        keep a second branch.

        Paper
        -----
        Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
          diff       science exposure b

          transform  \mathcal V^\bullet_\oslash, the adopted whitening
                       Eq. 142 (eq:adopted-whitening-action)
          returns    d^{(s)} = \eta^{(s)} - B e^{(s)}, the native difference with R
                       \to \epsilon^{(s)}, S \to \eta^{(s)}; with ``transform``,
                       \mathcal V^\bullet_\oslash d^{(s)}
                       Eq. 123 (eq:native-difference), Eq. 146 (eq:delivered-difference)
        Formula, Eq. 123 (eq:native-difference): (D_\oslash|_I)_\ell(b) := S_\ell(b) -
          B_{\ell\alpha}(b)\,\widehat f_{\oslash,\lambda,k}^{\,\alpha}
        Differs from the paper: as in `NoiseEnsemble`, an image without a physical map is drawn from
          its scene-independent variance (\widetilde\Sigma or \widetilde\Xi of
          Eq. 60 (eq:practical-input-covariance-components)), which `product_component` reports.
        """
        d = self.science_draws(diff) - self.rendered(diff)
        if transform is not None:
            d = np.stack([np.asarray(transform.apply(row), float)
                          for row in d])
        return d

    # -- products ---------------------------------------------------------
    def variance_map(self, diff: DifferenceResult,
                     transform=None, *, return_component=False, pixel_indices=None) -> np.ndarray:
        r"""Per-pixel variance of the difference image -- the first
        product of paper Sec. 5.7: the sample second moment of the
        complete draws; NaN on masked pixels.

        transform : optional `WhiteningTransform` V.  With it the map
             describes the DELIVERED product V D, from the whitened
             draws; in the background, where the scene-independent
             component dominates, a value near 1 is expected for an
             accurate whitening; this is a consistency check, the paper's
             assessment is Sec. 6.2, Eq. 157 (`whitening.whitening_check`).
        return_component : True returns (map, component), the covariance
             the draws of this product describe (`product_component`).
        pixel_indices : optional 1-D flat science-pixel indices; returns
             only their variances, as a flat array (NaN on masked pixels).

        Paper
        -----
        Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
          diff       science exposure b

          transform  \mathcal V^\bullet_\oslash, the adopted whitening
                       Eq. 142 (eq:adopted-whitening-action)
          returns    the variance map (\Delta^\bullet_\oslash)_{pp} (with ``transform``), else
                       (\Delta_\oslash|_I)_{\ell\ell}: N_{\rm MC}^{-1}\sum_s(d^{(s)})^2
                       Eq. 147 (eq:delivered-physical-covariance), Eq. 46 (eq:cd),
                       Eq. 96 (eq:joint-cd)
        Differs from the paper: as in `NoiseEnsemble`, an image without a physical map is drawn from
          its scene-independent variance (\widetilde\Sigma or \widetilde\Xi of
          Eq. 60 (eq:practical-input-covariance-components)), which ``return_component`` reports.
        """
        valid, _, _ = _science_pieces(diff)
        if pixel_indices is not None:
            pixel_indices = np.asarray(pixel_indices)
            if (pixel_indices.ndim != 1 or pixel_indices.dtype.kind not in 'iu'
                    or np.any(pixel_indices < 0) or np.any(pixel_indices >= valid.size)):
                raise ValueError('pixel_indices must be valid flattened science-pixel indices')
        d = self.difference_draws(diff, transform=transform)
        if pixel_indices is not None:
            d, valid = np.ascontiguousarray(d[:, pixel_indices]), valid[pixel_indices]
        var = (d * d).mean(axis=0)
        out = np.where(valid, var, np.nan)
        if pixel_indices is None:
            out = out.reshape(diff.shape)
        if return_component:
            return out, self.product_component(diff)
        return out

    def covariance_disk(self, diff: DifferenceResult, center, radius,
                        transform=None) -> CovarianceDisk:
        r"""Dense difference-covariance block of the valid pixels within
        ``radius`` of ``center`` -- the second product of paper Sec. 5.7
        ("the covariance matrix of a selected region", here a disk):
        the sample second moment of the complete draws restricted to
        the block, positive semidefinite by construction.  ``transform`` as in
        `variance_map`; with a transform the block describes the
        DELIVERED product.  The block records its ``component``.

        Paper
        -----
        Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
          diff            science exposure b
          center, radius  the selected region (a disk)

          transform       \mathcal V^\bullet_\oslash, the adopted whitening
                            Eq. 142 (eq:adopted-whitening-action)
          returns         the covariance matrix of the region: (\Delta^\bullet_\oslash)_{pq} (with
                            ``transform``), else (\Delta_\oslash|_I)_{\ell m}
                            Eq. 147 (eq:delivered-physical-covariance), Eq. 46 (eq:cd),
                            Eq. 96 (eq:joint-cd)
        Differs from the paper: as in `NoiseEnsemble`, an image without a physical map is drawn from
          its scene-independent variance (\widetilde\Sigma or \widetilde\Xi of
          Eq. 60 (eq:practical-input-covariance-components)), which the block's ``component``
          reports.
        """
        sel, _, _ = _disk_indices(diff, center, radius)
        d = self.difference_draws(diff, transform=transform)[:, sel]
        block = d.T @ d / self.n_mc
        return CovarianceDisk(block, sel, tuple(center), float(radius),
                              component=self.product_component(diff))

    def flux_variance(self, diff: DifferenceResult, positions=None,
                      omega=None, transform=None,
                      *, return_component=False):
        r"""Transient-flux variance of a calibrated weight -- the flux
        extension of the Sec. 5.7 footnote (photometric weights held
        fixed across realizations): the sample second moment of the
        weight contracted with the complete draws, an independent check
        of Eq. "computable-flux-variance" -- and the retention of THAT
        weight, zeta = [I_b^inf Var(F_omega)]^{-1/2}.  I_b^inf is the
        no-reference baseline of Eq. "ideal-reference-snr", built with
        the SAME calibration templates T as the weight, the adopted
        template triplet (Eq. "ideal-reference-weight"), and the SAME
        science variance Xi as the draws (the image's physical map, or its
        fallback): script-G_b^inf = T^H Xi^{-1} T and
        I_b^inf = 1 / [(script-G_b^inf)^{-1}]_11.  zeta equals the paper's
        zeta_b (Eq. "snr-retention") when ``omega`` is the covariance-aware
        weight of Eq. "flux-weight" on those templates, or, with a
        transform, the adopted weight of Eq. "local-weight" (Eq.
        "computable-snr"); no weight calibrated on them gives a larger
        value than the covariance-aware one.  Default weight (native
        only): the scene-blind template weight on the same triplet,
        Xi~^{-1} T (T^H Xi~^{-1} T)^{-1} e_1. Joint members default to
        their fitted position. A supplied ``omega`` is rescaled to unit
        response to the adopted template (t, or V t with a transform),
        then checked against the complete triplet calibration. A nonfinite,
        zero-response, or uncalibrated weight raises ValueError rather than
        reporting retention against an incompatible baseline.  The product
        of a scene-only member of a joint fit has no transient flux:
        ValueError naming the reason.


        transform : optional `WhiteningTransform` V-bullet (or any V with
             ``apply`` / ``adjoint``) for a weight frozen in the DELIVERED
             coordinates, e.g. `support_weight(..., transform=V)`.  The
             WHITENED draws V d^(s) (`difference_draws(transform=V)`) are
             contracted with omega itself (never pulled back onto the
             native draws), the template is tau = V T, and the baseline is
             formed in the
             same output space, script-G^inf = tau^H (V Xi V^H)^+ tau (Eq.
             "ideal-reference-weight"), by checked conjugate gradients.  A
             transform requires ``omega``.

        Returns (variance, zeta) arrays; with ``return_component=True``
        (variance, zeta, component), the covariance the draws describe
        (`product_component`).
        The transformed baseline's solve records join ``solve_records``
        and the model's records; ``converged`` includes them.

        Paper
        -----
        Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
          positions   \check{\bm x}_{\star,b}                   Eq. 15 (eq:joint-adopted-template)
          omega       (\omega^\bullet_\oslash)^p with ``transform``, else a native calibrated weight
                        \omega^p
                        Eq. 150 (eq:local-weight), Eq. 49 (eq:flux-weight),
                        Eq. 98 (eq:joint-flux-weight)

          transform   \mathcal V^\bullet_\oslash, the adopted whitening
                        Eq. 142 (eq:adopted-whitening-action)
          returns     (variance, zeta):
            variance  \operatorname{Var}(\widehat F_{\oslash,b}) of the frozen weight, sampled
                        Eq. 154 (eq:computable-flux-variance), Eq. 52 (eq:flux-variance),
                        Eq. 100 (eq:joint-flux-variance)
            zeta      \zeta_b (joint \zeta_{{\rm J},b}) of that weight, against
                        \mathcal I_b^\infty at \Theta = V\Xi V^\dagger
                        Eq. 57 (eq:snr-retention), Eq. 102 (eq:joint-snr-retention),
                        Eq. 55 (eq:ideal-reference-weight), Eq. 56 (eq:ideal-reference-snr),
                        Eq. 45 (eq:science-side-transformation);
                        Eq. 155 (eq:computable-snr): with ``transform`` and the adopted
                        weight of Eq. 150, the retention factor of Sec. 5.6 (Eq. 155 over
                        Eq. 56 under V = \mathcal V^\bullet_\oslash)
        Differs from the paper: as in `NoiseEnsemble`, an image without a physical map is drawn from
          its scene-independent variance (\widetilde\Sigma or \widetilde\Xi of
          Eq. 60 (eq:practical-input-covariance-components)), which ``return_component`` reports.
        Beyond the paper: without ``omega`` (native) the weight is the \widetilde\Xi-metric template
          weight \widetilde\Xi^{-1}T(\mathcal G^{-1})^{c1}, with the Gram matrix \mathcal G of
          Eq. 74 (eq:joint-deflated-precision), which the paper does not use for photometry; for any
          weight other than the covariance-aware one of Eq. 49 (eq:flux-weight) (joint
          Eq. 98 (eq:joint-flux-weight)) or the adopted weight of Eq. 150 (eq:local-weight),
          zeta is the ratio of Eq. 57 (eq:snr-retention) formed with that weight's variance.
        """

        _refuse_scene_only(diff, "NoiseEnsemble.flux_variance")
        if transform is not None and omega is None:
            raise ValueError(
                "flux_variance(transform=V) needs omega, the delivered-frame weight "
                "to check (e.g. photometry.support_weight(..., transform=V)); the "
                "default template weight is a native-frame weight")
        valid, xi_si, _ = _science_pieces(diff)
        xi_b = self._science_variance(diff)       # the variance of the draws
        d = None  # Defer draw evaluation until the weight passes calibration.
        if positions is None:
            if diff.x_adopted is None:
                raise ValueError("positions is required unless the "
                                 "exposure is a joint-fit member")
            positions = diff.x_adopted
        pos = np.atleast_2d(np.asarray(positions, float))
        var = np.empty(pos.shape[0])
        zeta = np.empty(pos.shape[0])
        inv_b = np.where(valid, 1.0 / np.where(valid, xi_b, 1.0), 0.0)
        w_si = np.where(valid, 1.0 / np.where(valid, xi_si, 1.0), 0.0)
        for i, x_adopted in enumerate(pos):
            T, _ = diff.template_columns(x_adopted)
            T = np.where(valid[:, None], np.asarray(T, float), 0.0)
            if transform is None:
                # the baseline of Eq. "ideal-reference-snr", profiled over the
                # same calibration templates as the weight: G_inf is the
                # baseline's template calibration matrix script-G_b^inf
                G_inf = T.T @ (inv_b[:, None] * T)
                G_inf_inv = np.linalg.inv(G_inf)
                if not G_inf_inv[0, 0] > 0:
                    raise ValueError("the baseline information at "
                                     f"{x_adopted} is not positive")
                info_inf = float(1.0 / G_inf_inv[0, 0])
                if omega is None:
                    U = w_si[:, None] * T
                    G = T.T @ U
                    om = U @ np.linalg.solve(G, np.eye(T.shape[1])[:, 0])
                else:
                    om = np.asarray(omega, float).ravel()
                om = _calibrated_mc_weight(om, T)
            else:
                from .photometry import _transformed_baseline

                T_trans = np.stack([np.asarray(transform.apply(T[:, j]), float).ravel()
                                    for j in range(T.shape[1])], axis=1)   # script-T = V T
                om = _calibrated_mc_weight(omega, T_trans)
                baseline_records = []
                info_inf = _transformed_baseline(
                    transform, xi_b, T_trans, 1e-10, max(1000, 4 * T_trans.shape[0]),
                    bool(getattr(getattr(self.model, "config", None),
                                 "allow_unconverged", False)),
                    label="Monte Carlo zeta baseline", records=baseline_records)
                self.solve_records.extend(baseline_records)
                model_records = getattr(self.model, "solve_records", None)
                if model_records is not None:
                    for record in baseline_records:
                        model_records.append(record)
                self.converged = all(record.converged for record in self.solve_records)
            if d is None:
                d = self.difference_draws(diff, transform=transform)
            a = d @ om                         # F^(s) = omega^H d^(s) (whitened d with V)
            v = float((a * a).mean())
            var[i] = v
            zeta[i] = np.sqrt(1.0 / (v * info_inf))
        if return_component:
            return var, zeta, self.product_component(diff)
        return var, zeta

    def flux_light_curve_covariance(self, diffs, omegas,
                                    transforms=None, *,
                                    return_component=False) -> np.ndarray:
        r"""The full cross-epoch flux covariance matrix of a set of
        difference products sharing this ensemble's fit (Eqs.
        "crossepoch" / "joint-crossepoch" of Secs. 3.4 / 4.3, estimated
        as the Sec. 5.7 footnote allows, with the weights held fixed):
        the sample moments <F_b^(s) F_b'^(s)> of the weights contracted
        with the complete draws, shared reference noise (and, for joint
        members, the science noise of every fitted exposure) included.

        diffs  : list of DifferenceResult (same fit).
        omegas : list of calibrated flat weights, one per product.
        transforms : optional list of one `WhiteningTransform` per
                 product (entries may be None; a single transform is
                 accepted only when every product belongs to the same
                 science exposure, and refused otherwise: the adopted
                 whitening is frozen per exposure) declaring that the
                 corresponding weight lives in DELIVERED coordinates:
                 that weight is contracted with the WHITENED draws
                 V d^(s) of its product (the same statistic as pulling
                 the weight back onto native draws, by
                 Eq. "om-pullback-moments").
        return_component : True returns (matrix, component), the
                 covariance the draws of all the products describe
                 (`products_component`).

        A product of a scene-only member of the joint fit has no flux,
        hence no entry in the light curve: ValueError naming the product
        and the reason.

        Paper
        -----
        Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
          diffs       the science exposures b, b' of one fit
          omegas      \omega^p(b) (native) or (\omega^\bullet_\oslash)^p(b) (delivered)
                        Eq. 49 (eq:flux-weight), Eq. 98 (eq:joint-flux-weight),
                        Eq. 150 (eq:local-weight)

          transforms  \mathcal V^\bullet_\oslash(b) for delivered weights
                        Eq. 142 (eq:adopted-whitening-action)
          returns     \operatorname{Cov}(\widehat F_b,\widehat F_{b'}) for every pair, sampled
                        Eq. 58 (eq:crossepoch), Eq. 103 (eq:joint-crossepoch)
        Formula, Eq. 58 (eq:crossepoch): \operatorname{Cov}(\widehat F_b,\widehat F_{b'}) =
          \Re\{[\omega^p(b)]^*\Delta_{pq}(b,b')\,\omega^q(b')\}, \Delta_{pq}(b,b') :=
          \operatorname{Cov}(D_p(b),D_q(b'))
        Formula, Eq. 103 (eq:joint-crossepoch):
          \operatorname{Cov}(\widehat F_{{\rm J},b},\widehat F_{{\rm J},b'}) =
          \Re\{[\omega_{\rm J}^p(b)]^*(\Delta_{\rm J})_{pq}(b,b')\,\omega_{\rm J}^q(b')\}
        Differs from the paper: as in `NoiseEnsemble`, an image without a physical map is drawn from
          its scene-independent variance (\widetilde\Sigma or \widetilde\Xi of
          Eq. 60 (eq:practical-input-covariance-components)), which ``return_component`` reports.
        """
        n = len(diffs)
        if len(omegas) != n:
            raise ValueError("need one weight per difference product")
        for i, diff in enumerate(diffs):
            _refuse_scene_only(diff, f"NoiseEnsemble.flux_light_curve_covariance "
                                     f"(product {i})")
        if transforms is None or not isinstance(transforms, (list, tuple)):
            # one transform serves several products only when they are
            # products of ONE science exposure: the adopted whitening (and
            # the identity's output mask) is frozen per exposure, and
            # another exposure's map would whiten these draws silently
            if transforms is not None and len(
                    {id(getattr(d, "science", d)) for d in diffs}) > 1:
                raise ValueError(
                    "one transform was given for products of different science "
                    "exposures; the adopted whitening is frozen per exposure, so "
                    "pass a list with one transform per product")
            transforms = [transforms] * n
        elif len(transforms) != n:
            raise ValueError("need one transform per difference product")
        proj = []
        for i, (diff, om, V) in enumerate(zip(diffs, omegas, transforms)):
            om = np.asarray(om, float).ravel()
            proj.append(self.difference_draws(diff, transform=V) @ om)
        flux_cov = np.empty((n, n))
        for i in range(n):
            for j in range(i, n):
                flux_cov[i, j] = flux_cov[j, i] = float((proj[i] * proj[j]).mean())
        if return_component:
            return flux_cov, self.products_component(diffs)
        return flux_cov


def draw_ensemble(model: SceneModel, n_mc: int, seed=0, tol=1e-3,
                  maxiter=None, batch=None, component="physical") -> NoiseEnsemble:
    r"""Draw a `NoiseEnsemble` of n_mc noise realizations of one fit
    (the paper's N_MC; see the module docstring).  Every product is a
    sample moment of complete difference draws, so a variance carries a
    relative rms of sqrt(2/N_MC) and an error bar half of that: N_MC =
    100 gives ~7% on a flux error bar, 800 gives ~2.5%; maps average
    further over pixels.
    ``maxiter`` caps each ridged solve of the draws; the default is the
    fit's own budget, max(300, SceneFitConfig.maxiter).  Each draw solve
    must reach ``tol``.

    component : 'physical' (default): each image is drawn from its
        physical variance map ``physical_noise`` (Eq.
        "physical-noise-covariances"), and an image without one from the
        scene-independent variance recorded on it (its ``noise``), with
        ONE logged warning naming those images.  'scene-independent':
        every image from its ``noise`` (Sigma~ / Xi~, Eq.
        "practical-input-covariance-components"), silently.  The
        ensemble records ``component`` ('physical' / 'scene-independent'
        / 'mixed') and ``image_components``.

    batch : draws solved per lockstep multi-RHS CG chunk (default
        min(N_MC, 32) on GPU, min(N_MC, 8) on CPU, where larger
        chunks fall out of cache and run slower).  The chunked
        applications share one n_trans NUFFT plan, which is where the
        speed over a serial loop comes from; the drawn ensemble is
        IDENTICAL for every batch size (same seed, same per-draw noise
        sequence, per-column CG iterates).  Larger batches are faster
        until memory binds: a chunk holds ~6 batch-sized mode-grid
        vectors during CG.

    Paper
    -----
    Sec. 5.7 (sec:monte-carlo), Complementary Monte Carlo Noise Propagation.
      model           the frozen fit \widehat f_{\oslash,\lambda,k} =
                        Q_{\oslash,\lambda,k}\rho_\oslash  Eq. 116 (eq:generic-regularized-fit)
      n_mc            N_{\rm MC}, the number of realizations (the symbol of
                        Sec. 6.1 (sec:overfitting-certificate); the ensemble of
                        Sec. 5.7 (sec:monte-carlo))
      tol, maxiter    the draw solves Q_{\oslash,\lambda,k}g    Eq. 122 (eq:solution-map-action)
      component       'physical': \Sigma, \Xi; 'scene-independent': \widetilde\Sigma, \widetilde\Xi
                        Eq. 43 (eq:physical-noise-covariances),
                        Eq. 60 (eq:practical-input-covariance-components)


      returns         the draws behind \Pi (\Pi_{\rm J}) and \Delta (\Delta_{\rm J})
                        Eq. 44 (eq:scene-covariance), Eq. 94 (eq:joint-scene-covariance),
                        Eq. 46 (eq:cd), Eq. 96 (eq:joint-cd)
    Formula, Eq. 44 (eq:scene-covariance): \Pi^{\alpha\beta} =
      G^{\alpha i}\Sigma_{ij}(G^{\beta j})^*
    Formula, Eq. 94 (eq:joint-scene-covariance): \Pi_{\rm J}^{\alpha\beta} =
      G_{\rm R}^{\alpha i}\Sigma_{ij}(G_{\rm R}^{\beta j})^* + \sum_{\mathscr b\in\mathcal B}
      G_{\mathscr b}^{\alpha\ell}\,\Xi_{\ell m}(\mathscr b)\,(G_{\mathscr b}^{\beta m})^*
    Differs from the paper: an image without a physical map (``physical_noise``) is drawn from the
      scene-independent variance recorded on it (\widetilde\Sigma or \widetilde\Xi of
      Eq. 60 (eq:practical-input-covariance-components)), with one logged warning, so for that image
      the products describe the first term of Eq. 61 (eq:practical-covariance-components) instead of
      \Sigma or \Xi of Eq. 43 (eq:physical-noise-covariances); ``component`` records it.
    """
    if n_mc is None:
        raise TypeError("draw_ensemble() missing required argument n_mc")
    return NoiseEnsemble(model, n_mc, seed=seed, tol=tol, maxiter=maxiter,
                         batch=batch, component=component)


def noise_absorption(model: SceneModel, diff: DifferenceResult,
                     n_mc: int = 16, seed=0,
                     tol=1e-3, maxiter=None, batch=None,
                     component="physical", *, return_convergence=False):
    r"""The leverage score of paper Sec. 6.1 (Eq. "mc-leverage"): how much
    of the differenced science exposure's OWN noise the joint static-
    scene fit renders back into that exposure, from noise realizations.

    The fit is linear, so its response to noise does not depend on the
    sky.  As Sec. 6.1 prescribes: draw ``n_mc`` realizations eta_{ls} of
    the exposure's pixel noise (independent per pixel, from its
    diagonal covariance Xi: the image's physical variance map, see
    ``component``), set the noise of every other exposure to zero, push
    each realization through the FROZEN joint solution map, and render
    the fitted scene back into the exposure, before any science
    transformation: the rendered-back image
    theta_{ls} = B_b Q_{J,lam,k} B_b^H M_b eta_s.  Returns a dict:

      leverage  : the paper's script-L_b of Eq. "mc-leverage", the mean
                  over draws and valid pixels of eta_{ls} theta_{ls} /
                  Xi_ll -- unity for complete overfitting, towards zero
                  where the absorption is weak (the paper's N_b counts
                  the science pixel vector, which excludes flagged
                  pixels throughout, Sec. 2: the valid pixels);
      leverage_power : the power-weighted variant sum eta theta /
                  sum Xi_ll (a ratio of sums over pixels; equal to
                  ``leverage`` for homoscedastic Xi) -- a software
                  diagnostic beyond the paper, kept for the identity
                  below;
      absorbed  : E||theta||^2 / E||eta||^2 -- the absorbed share of the
                  noise power (beyond the paper);
      left      : E||eta - theta||^2 / E||eta||^2 -- the remaining share;
                  left = noise_power - 2 leverage_power + absorbed holds
                  exactly on the same draws;
      per_pixel : (shape) map of E[theta_l^2] / Xi_ll, NaN on masked
                  pixels -- the per-pixel absorbed share;
      noise_power : the drawn ||eta||^2 over its expectation (~1; the
                  Monte Carlo scale of the shares);
      component : the covariance of the draws, 'physical' or
                  'scene-independent' (also in the zero result below:
                  the covariance the draws would use);
      n_mc, seconds.

    component : 'physical' (default): the draws use the diagonal Xi of
         Eq. "physical-noise-covariances" read from the exposure's image
         (``physical_noise``), or, when the image carries none, its
         scene-independent ``noise`` Xi~ with one logged warning;
         'scene-independent': Xi~, silently.  Validated first, whatever
         the exposure.
    return_convergence : True returns (result, convergence), the summary
         of the draw solves behind the score (keys ``solves``,
         ``iterations``, ``true_residual_max``, ``converged``; the same
         summary as ``SceneModel._summary_since``).

    For an exposure that did not take part in the fit (reference-only
    differences, or a non-member) the absorbed share, the leverage and
    leverage_power are 0 and ``left`` is 1: nothing of its
    noise is in the scene.  A scene-only member of the joint fit (its
    adopted template has no valid pixel) has no leverage score:
    ValueError naming the reason.  ~ n_mc joint solves, batched
    like `draw_ensemble`.

    Paper
    -----
    Sec. 6.1 (sec:overfitting-certificate), Probing Overfitting in the Joint Construction.
      model      the joint fit and its solution map Q_{{\rm J},\lambda,k}
                   Eq. 83 (eq:joint-solution-map)
      diff       science exposure b, being differenced
      n_mc       N_{\rm MC}                                Eq. 156 (eq:mc-leverage)

      component  'physical': \Xi; 'scene-independent': \widetilde\Xi
                   Eq. 43 (eq:physical-noise-covariances),
                   Eq. 60 (eq:practical-input-covariance-components)
      returns    a dict; its ``leverage`` is the leverage score \mathscr L_b
                   Eq. 156 (eq:mc-leverage)
    Formula, Eq. 156 (eq:mc-leverage): \mathscr L_b := \frac{1}{N_{\rm MC}} \sum_{s=1}^{N_{\rm MC}}
      \frac{1}{N_b} \sum_{\ell=1}^{N_b} \frac{\eta_{\ell s}\,\theta_{\ell s}}{\Xi_{\ell\ell}}
    Differs from the paper: Sec. 6.1 (sec:overfitting-certificate) draws from the exposure's noise
      covariance \Xi; an exposure without a physical map is drawn from its scene-independent
      \widetilde\Xi (Eq. 60 (eq:practical-input-covariance-components)), with one logged warning,
      and ``component`` records it.
    Beyond the paper: ``leverage_power``, ``absorbed``, ``left``, ``per_pixel`` and ``noise_power``
      are software diagnostics with no paper counterpart.
    """
    t0 = time.time()
    if not isinstance(component, str) or component not in COMPONENTS:
        raise ValueError(f"component {component!r} not in {COMPONENTS}")
    _refuse_scene_only(diff, "noise_absorption", what="the leverage score does not exist")
    records = getattr(model, "solve_records", None)
    mark = len(records) if records is not None else 0
    xp = model.xp
    valid = np.asarray(_to_host(diff.science_operator.weights), float) > 0
    shape = diff.shape
    b = _science_index(model, diff.science)
    member = None if b is None else _weighted_science_exposures(model)[b]
    image = diff.science if member is None else getattr(member, "science", diff.science)
    w = np.asarray(_to_host(diff.science_operator.weights if member is None
                            else member.op.weights), float).ravel()
    # the diagonal covariance Xi of the draws (Sec. 6.1): the image's
    # physical variance map, else (fallback or requested) the
    # scene-independent variance 1/w~ recorded on the image
    pv = None if component == "scene-independent" else physical_variance(image)
    if pv is not None:
        used = "physical"
    else:
        used = "scene-independent"

    def _finish(out):
        if return_convergence:
            return out, _nested_summary(model, mark)
        return out

    n_mc = int(n_mc)
    if b is None or n_mc <= 0:
        return _finish(dict(absorbed=0.0, left=1.0, leverage=0.0, leverage_power=0.0,
                            noise_power=1.0, n_mc=0, seconds=0.0,
                            per_pixel=np.where(valid, 0.0, np.nan).reshape(shape),
                            component=used))
    if pv is not None:
        var = np.where(w > 0, pv, 0.0)
    else:
        var = np.where(w > 0, 1.0 / np.where(w > 0, w, 1.0), 0.0)
        if component == "physical":
            logger.warning(_FALLBACK, "noise_absorption", 1,
                           f"science exposure {b} (fitted, differenced)")
    std = np.sqrt(var)
    default = min(n_mc, 32 if xp is not np else 8)
    batch = default if batch is None else max(1, min(int(batch), n_mc))
    rng = np.random.default_rng(seed)
    sci = diff.science_operator
    side = model.modes.side
    num_abs = num_left = num_lev = num_eta = num_lev_pix = 0.0
    pix = np.zeros(std.size)
    # N_MC tr(Xi): the expected noise power of the draws (valid pixels)
    den = n_mc * float(np.sum(var * valid))
    # N_b of Eq. "mc-leverage": the science pixel vector counts valid pixels only (Sec. 2)
    n_valid = int(valid.sum())
    inv_var = np.where(valid, 1.0 / np.where(valid, var, 1.0), 0.0)
    for m0 in range(0, n_mc, batch):
        _trim_pool(xp)
        mc = min(batch, n_mc - m0)
        eta = np.zeros((batch, std.size))
        for j in range(mc):
            eta[j] = rng.normal(size=std.size) * std
        # B_b^H M_b eta_s
        rhs = member.op.adjoint_many(
            _apply_weighting_many(member, xp.asarray(eta).astype(complex)))
        e, _ = model.q_apply_many(rhs, tol=tol, maxiter=maxiter)   # Q_J (...)
        E = xp.zeros((batch, side, side), complex)
        E[:mc] = e[:mc]
        # theta_s = B_b Q_J B_b^H M_b eta_s: the rendered-back image
        theta = np.asarray(_to_host(sci.apply_many(E).real))[:mc] * valid
        eta = eta[:mc] * valid
        num_abs += float(np.sum(theta ** 2))
        num_left += float(np.sum((eta - theta) ** 2))
        num_lev += float(np.sum(eta * theta))
        num_lev_pix += float(np.sum(eta * theta * inv_var))     # Eq. "mc-leverage"
        num_eta += float(np.sum(eta ** 2))
        pix += np.sum(theta ** 2, axis=0)
    per_pixel = np.where(valid, pix / n_mc * inv_var, np.nan).reshape(shape)
    out = dict(absorbed=num_abs / den, left=num_left / den,
               leverage=num_lev_pix / (n_mc * n_valid),
               leverage_power=num_lev / den, noise_power=num_eta / den,
               per_pixel=per_pixel, n_mc=n_mc, seconds=time.time() - t0,
               component=used)
    logger.info("leverage score of the fitted exposure (%d draws): "
                "leverage %.3f (power-weighted %.3f), absorbed %.3f, "
                "left %.3f in %.1fs", n_mc, out["leverage"],
                out["leverage_power"], out["absorbed"], out["left"],
                out["seconds"])
    return _finish(out)

def _calibrated_mc_weight(omega, templates):
    """Normalize a frozen weight and enforce the full template calibration."""
    om = np.asarray(omega, float).ravel()
    if om.size != templates.shape[0] or not np.all(np.isfinite(om)):
        raise ValueError("omega must be a finite weight in the template domain")
    amplitude = float(om @ templates[:, 0])
    if not np.isfinite(amplitude) or amplitude == 0:
        raise ValueError("omega must have a finite nonzero flux response")
    om = om / amplitude
    response = templates.T @ om
    expected = np.zeros(templates.shape[1])
    expected[0] = 1.0
    if (not np.all(np.isfinite(om)) or not np.all(np.isfinite(response))
            or np.max(np.abs(response - expected)) > 1e-6):
        raise ValueError(f"omega is not calibrated to the complete template triplet: {response}")
    return om

