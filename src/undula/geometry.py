"""Exposure geometry on the shared plane.

An exposure enters the estimator through the exact detector-to-plane map
Gamma_e of Eq. "detector-to-shared" (paper Sec. 2): the plane position
of every pixel centre, x_i = Gamma(u_i), and -- for the profile factor W
of Eq. "static-centered-transfer" -- the map itself, through which the
effective kernel is transported by composition with the FULL inverse map
(Eq. "kernel-transport", an exact change of coordinates; the scene
transforms as a density, Eq. "scene-transport").  The package evaluates
that transport exactly: every sample of the detector-frame kernel is
mapped through Gamma, with its own local area factor j(u) = |det D Gamma(u)|,
and no Jacobian linearization enters anywhere (``undula.response``).  The
paper's only approximation of the profile factor is its SVD compression
(Eq. "static-transfer-compression").

A mapping is any object with

    forward(u)  -> x      (N, 2) detector pixels -> (N, 2) plane units
    inverse(x)  -> u      its inverse
    jacobian(u, step=...) -> (N, 2, 2), rows d x / d u
    area(u, step=...)     -> (N,) |det D Gamma|
    is_affine             True when Gamma is affine (then the transport
                          reduces EXACTLY to W(nu) = |det J| P(J^T nu))

`AffineMapping` is exact; `DistortedMapping` composes a mapping with a
displacement field on the plane (inverse by Newton iteration);
`WCSMapping` composes an exposure WCS with the tile's plane WCS (built by
``undula.io.wcs_geometry``).  For a non-affine map without an analytic
derivative the Jacobian is the fourth-order central difference of the
exact map, [8 (G(u+h) - G(u-h)) - (G(u+2h) - G(u-2h))] / (12 h), with
step h = ``FD_STEP`` (the transport uses the stamp's own sample spacing,
see ``undula.response``); its truncation error is (h^4 / 30) max|d^5
Gamma| per entry and its rounding error about 1.5 eps_Gamma / h, where
eps_Gamma is the evaluation precision of Gamma itself (about 1e-10 px
for an astropy WCS round trip): below 1e-9 relative for the NIRCam SIP
solutions at h = 0.25 px.

`ExposureGeometry` is the container the solvers consume.  Coordinate
conventions: plane positions are in native science-pixel units of the
tile, positions[:, 0] = x pairs with image columns,
positions[:, 1] = y with rows; detector positions likewise (x = column,
y = row, 0-based) in the frame of the exposure's own detector (the frame
of its ePSF grid, when it has one).

The WCS position type.  A WCS sends one detector position, eta, to the
sky direction of a star whose reference chief ray lands at r (W: eta -> s).
``wcs_position_type`` says what eta is:

  "gaussian-window-centroid"  the WCS was fitted to Gaussian-windowed
                              centroids of stars (SExtractor's windowed
                              positions and the like)
  "first-moment-centroid"     the WCS was fitted to first-moment centroids
  "chief-ray"                 the WCS uses the reference chief-ray landing
                              point itself, eta = r, as in a simulation
                              whose WCS is computed from the geometry

A WCS fitted by PSF fitting has no type of its own: it takes the type of
the origin of the PSF model that was fitted, "chief-ray" for an STPSF
model, whose origin is the reference chief-ray landing point, and the
matching centroid type for an empirical PSF centred on its own centroid.

Synthetic geometries (``ExposureGeometry(...)``, ``.affine``,
``.distorted``) default to "chief-ray"; the level-2 interface
(``undula.io``) has no default, since only whoever made the WCS can say
what it uses.  PSF arrays stay anchored at the landing point r, and an
array transfer is accepted only on a geometry of type "chief-ray".  A
geometry on a centroid-type WCS is first composed with H: r -> eta = r + c,
c being the WCS offset vector measured on the effective PSF of the WCS
reference stars' spectral shape (`ReferenceChiefRayMapping`, built by
``undula.io.level2.reference_chief_ray_geometry``): the map is then the
reference chief-ray projection S = W o H, and the geometry's type reads
"chief-ray".  ``undula.response.consistent_transfer`` only validates the
match and moves no array.  Eqs. "detector-to-shared" and "detector-sample"
take WCS and ePSF as exactly known, i.e. referring to the same point of
the star's image: in the note's words, Gamma_e is built on S.

The geometric solid angle (the note's Omega_geo, Figure 5: the sky solid
angle whose reference chief rays land in a pixel) is the divisor of a
surface-brightness kernel, kappa_i(r) = e_r(u_i - r) / Omega_geo,i
(Figure 8).  A geometry on a real WCS gives it in steradians, so a fitted
point-source amplitude is a flux density (MJy for an image in MJy/sr).  A
synthetic geometry has no sky: it measures the solid angle by the pixel's
area on the plane, and its amplitudes are in image units x plane units.
"""
from __future__ import annotations

import copy
import logging
import threading

import numpy as np

logger = logging.getLogger("undula.geometry")

__all__ = ["AffineMapping", "DistortedMapping", "ExposureGeometry",
           "WCSMapping", "ReferenceChiefRayMapping", "FD_STEP", "WCS_POSITION_TYPES",
           "INVERSE_NOISE_FLOOR", "INVERSE_MAX_RESIDUAL", "normalize_wcs_position_type"]

#: Default central-difference step (detector px) of the Jacobian of a
#: non-affine map (see the module docstring for its error).
FD_STEP = 0.25

#: The WCS position types: what detector position the WCS uses for a star.
#: Two are centroids of the star's image; "chief-ray" is the reference
#: chief-ray landing point itself.
WCS_POSITION_TYPES = ("first-moment-centroid", "gaussian-window-centroid", "chief-ray")

#: What to declare, in plain words (used by every "no default" message).
WCS_TYPE_HELP = ("'gaussian-window-centroid' or 'first-moment-centroid' for a WCS fitted to "
                 "centroids of stars (which of the two is the estimator of that fit), "
                 "'chief-ray' for a WCS that uses the reference chief-ray landing point, as "
                 "in a simulation; a WCS fitted by PSF fitting takes the type of the origin "
                 "of the fitted PSF model, 'chief-ray' for an STPSF model")


def normalize_wcs_position_type(wcs_position_type, *, allow_none=False,
                                what="wcs_position_type=...", stacklevel=3):
    """The declared WCS position type, checked.

    Returns one of ``WCS_POSITION_TYPES``.  Removed names and values are
    rejected.  ``None`` is returned when ``allow_none`` (the type is then
    declared elsewhere), and otherwise raises: there is no default WCS
    position type."""
    if wcs_position_type is None:
        if allow_none:
            return None
        raise ValueError(
            f"{what}: the WCS position type is required ({WCS_TYPE_HELP}).  There is no "
            "default: only whoever made the WCS can say which detector position it uses "
            "for a star")
    if not isinstance(wcs_position_type, str) or wcs_position_type not in WCS_POSITION_TYPES:
        raise ValueError(f"{what}: the WCS position type must be one of {WCS_POSITION_TYPES} "
                         f"({WCS_TYPE_HELP}), got {wcs_position_type!r}")
    return wcs_position_type

#: The Newton inverses iterate to 1e-12 plane units, or stop at the evaluation-
#: noise floor of Gamma when the residual stalls below this bound (an astropy
#: WCS round trip is good to ~1e-9 px).  A final residual above it is warned
#: about ...
INVERSE_NOISE_FLOOR = 1e-8
#: ... and one above this bound raises: that far off, the detector positions
#: would misplace the kernel samples and the ePSF-grid lookups of the exact
#: transport (the phase error is 2 pi nu |J| times the residual).
INVERSE_MAX_RESIDUAL = 1e-6

_CHUNK = 1 << 20          # points per forward-map evaluation chunk
_AFFINE_STEP = 16.0       # central-difference step (px) of an affine WCS map


def _check_inverse(err, r, x, name, maxiter):
    """The convergence guard of the Newton inverses: silent at or below
    ``INVERSE_NOISE_FLOOR``, a warning up to ``INVERSE_MAX_RESIDUAL``,
    an error above (never a silent non-converged inverse)."""
    if not err > INVERSE_NOISE_FLOOR:
        return
    per = np.abs(np.asarray(r, float)).max(axis=1)
    worst = int(np.argmax(per))
    msg = (f"{name}.inverse did not converge: max residual {err:.2e} plane px after "
           f"{maxiter} Newton iterations, at {int((per > INVERSE_NOISE_FLOOR).sum())} of "
           f"{per.size} points (worst at plane ({x[worst, 0]:.3f}, {x[worst, 1]:.3f}))")
    if err > INVERSE_MAX_RESIDUAL:
        raise ValueError(msg + f", above the {INVERSE_MAX_RESIDUAL:g}-px bound: the "
                         "detector positions would misplace the kernel samples of the "
                         "exact transport.  Check that the points lie in "
                         "the map's valid domain")
    logger.warning("%s, above the %g-px noise floor (bound %g px)", msg,
                   INVERSE_NOISE_FLOOR, INVERSE_MAX_RESIDUAL)


def _as_points(u):
    p = np.asarray(u, float)
    if p.ndim == 1:
        p = p[None, :]
    if p.ndim != 2 or p.shape[1] != 2:
        raise ValueError(f"points must be (N, 2), got shape {np.shape(u)}")
    return p


def _d4(fp1, fm1, fp2, fm2, h):
    """Fourth-order central difference from f(x +- h), f(x +- 2h)."""
    return (8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * h)


class _Mapping:
    """Shared machinery: central-difference Jacobian and Newton inverse."""

    is_affine = False
    #: True when ``jacobian`` is analytic (no finite differences).
    jacobian_is_exact = False

    def forward(self, u):                        # pragma: no cover - abstract
        raise NotImplementedError

    def jacobian(self, u, step=FD_STEP):
        r"""(N, 2, 2) Jacobian d x / d u by the fourth-order central
        difference of the EXACT forward map with the given step (detector
        px; error in the module docstring); J[:, :, 0] is d x / d u_x,
        J[:, :, 1] is d x / d u_y.

        Paper
        -----
        Sec. 2.1 (sec:reference-pixel), Native-pixel responses on the shared plane.
          u            detector positions \bm u
          returns      D\Gamma_e(\bm u), the derivative of the map of
                       Eq. 1 (eq:detector-to-shared), whose |\det| is the area factor
                       of the change of variables of Eq. 3 (eq:scene-transport)
        Beyond the paper: the fourth-order central difference of the exact map with
          step ``step``, a numerical setting the paper does not fix.
        """
        p = _as_points(u)
        hx, hy = np.broadcast_to(np.asarray(step, float), (2,))
        if not (np.isfinite(hx) and np.isfinite(hy) and hx > 0 and hy > 0):
            raise ValueError("finite-difference step must be positive finite scalar or (x, y)")
        n = p.shape[0]
        ex, ey = np.array([hx, 0.0]), np.array([0.0, hy])
        stencil = np.concatenate([p + ex, p - ex, p + 2 * ex, p - 2 * ex,
                                  p + ey, p - ey, p + 2 * ey, p - 2 * ey])
        f = self.forward(stencil).reshape(8, n, 2)
        J = np.empty((n, 2, 2))
        J[:, :, 0] = _d4(f[0], f[1], f[2], f[3], hx)
        J[:, :, 1] = _d4(f[4], f[5], f[6], f[7], hy)
        return J

    def area(self, u, step=FD_STEP):
        r"""Local area factor j(u) = |det D Gamma(u)| (plane units^2 per
        detector px^2).

        Paper
        -----
        Sec. 2.1 (sec:reference-pixel), Native-pixel responses on the shared plane.
          u            detector positions \bm u
          returns      |\det D\Gamma_e(\bm u)|, the area factor of the change of
                       variables of Eq. 3 (eq:scene-transport)
        Formula, Eq. 3 (eq:scene-transport):
          f(\bm x)\,\mathrm d^2x = f_a(\bm u)\,\mathrm d^2u,  \bm x = \Gamma_a(\bm u)
        """
        J = self.jacobian(u, step=step)
        return np.abs(J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0])

    def thread_replicas(self, n):
        """``n`` mappings of the same map, one for each of ``n`` threads that
        want to evaluate it side by side, or None when the mapping cannot
        make them; the caller then evaluates this mapping on one thread, as
        before.  The base class makes none: only a mapping that knows what
        its own evaluation writes (`WCSMapping`: the scratch state of its
        WCS objects) can say what a second thread needs."""
        return None

    def _newton(self, x, u0, tol=1e-12, maxiter=30):
        """Refine u0 to Gamma(u) = x by Newton iteration on the exact
        forward map.  Stops at max |Gamma(u) - x| <= tol plane units or at
        the evaluation-noise floor of Gamma (the residual stops falling
        below ``INVERSE_NOISE_FLOOR``); the achieved residual is stored in
        ``last_inverse_residual``.  Not converged after ``maxiter``: a
        warning above the noise floor, an error above
        ``INVERSE_MAX_RESIDUAL`` (`_check_inverse`)."""
        x = _as_points(x)
        u = _as_points(u0).copy()
        prev = np.inf
        err = np.inf
        r = np.zeros_like(x)
        for _ in range(int(maxiter)):
            r = self.forward(u) - x
            err = float(np.abs(r).max()) if r.size else 0.0
            if err <= tol or (err >= 0.5 * prev and err < INVERSE_NOISE_FLOOR):
                break
            prev = err
            J = self.jacobian(u)
            u = u - np.linalg.solve(J, r[..., None])[..., 0]
        else:
            r = self.forward(u) - x          # the residual of the final iterate
            err = float(np.abs(r).max()) if r.size else 0.0
        self.last_inverse_residual = err
        _check_inverse(err, r, x, type(self).__name__, maxiter)
        return u


class AffineMapping(_Mapping):
    r"""The exact affine map x = (u - c) M^T + c + offset.

    ``matrix`` M is d x / d u; ``center`` c (default 0) and ``offset``
    reproduce the parametrization of `ExposureGeometry.affine` so that
    its positions are bit-identical to ``forward`` of its lattice.

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      matrix       D\Gamma_e = J, constant   Eq. 1 (eq:detector-to-shared)
      forward      \bm x = \Gamma_e(\bm u), an affine detector-to-plane map
                   Eq. 1 (eq:detector-to-shared)
      inverse      \Gamma_e^{-1}, through which the kernel is transported
                   Eq. 4 (eq:kernel-transport)
      area         |\det J|, the area factor of Eq. 3 (eq:scene-transport)
    """

    is_affine = True
    jacobian_is_exact = True

    def __init__(self, matrix, offset=(0.0, 0.0), center=None):
        self.matrix = np.asarray(matrix, float)
        if self.matrix.shape != (2, 2):
            raise ValueError(f"matrix must be (2, 2), got {self.matrix.shape}")
        self.offset = np.asarray(offset, float)
        self.center = (np.zeros(2) if center is None
                       else np.asarray(center, float))
        self._inv = np.linalg.inv(self.matrix)

    def forward(self, u):
        p = _as_points(u)
        return (p - self.center) @ self.matrix.T + self.center + self.offset

    def inverse(self, x):
        q = _as_points(x)
        return (q - self.center - self.offset) @ self._inv.T + self.center

    def jacobian(self, u, step=None):
        p = _as_points(u)
        return np.broadcast_to(self.matrix, (p.shape[0], 2, 2)).copy()

    def area(self, u, step=None):
        p = _as_points(u)
        return np.full(p.shape[0], abs(float(np.linalg.det(self.matrix))))


class DistortedMapping(_Mapping):
    r"""``base`` followed by a known displacement field on the plane:
    Gamma(u) = y + field(y), y = base(u).

    field           : callable (N, 2) plane positions -> (N, 2)
                      displacements (plane units).
    field_jacobian  : optional callable (N, 2) -> (N, 2, 2), the exact
                      derivative of ``field``; when given (and the base
                      is exact) the Jacobian is analytic, otherwise a
                      central difference of the composed map.
    The inverse solves y + field(y) = x by Newton iteration to ``tol``
    (default 1e-12 plane units), then inverts the base.

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      base, field  \Gamma_e = (identity + field) o base, the exact detector-to-plane
                   map of a distorted exposure   Eq. 1 (eq:detector-to-shared)
      inverse      \Gamma_e^{-1}, through which the kernel is transported
                   Eq. 4 (eq:kernel-transport)
      jacobian, area
                   D\Gamma_e and its |\det|, the area factor of
                   Eq. 3 (eq:scene-transport)
    Beyond the paper: the Newton tolerance ``tol`` / ``maxiter`` of the inverse
      and, without ``field_jacobian``, the central-difference derivative:
      numerical settings the paper does not fix.
    """

    is_affine = False

    def __init__(self, base, field, field_jacobian=None, *, tol=1e-12,
                 maxiter=50):
        self.base = base
        self.field = field
        self.field_jacobian = field_jacobian
        self.tol = float(tol)
        self.maxiter = int(maxiter)
        self.jacobian_is_exact = (field_jacobian is not None
                                  and getattr(base, "jacobian_is_exact",
                                              False))

    def forward(self, u):
        y = self.base.forward(u)
        return y + np.asarray(self.field(y), float)

    def jacobian(self, u, step=FD_STEP):
        if not self.jacobian_is_exact:
            return super().jacobian(u, step=step)
        p = _as_points(u)
        y = self.base.forward(p)
        D = np.asarray(self.field_jacobian(y), float)
        return (np.eye(2)[None] + D) @ self.base.jacobian(p)

    def inverse(self, x):
        r"""Solve y + field(y) = x by Newton iteration to ``tol``, then invert
        the base; a final residual above ``INVERSE_NOISE_FLOOR`` is warned
        about, one above ``INVERSE_MAX_RESIDUAL`` raises (`_check_inverse`).

        Paper
        -----
        Sec. 2.1 (sec:reference-pixel), Native-pixel responses on the shared plane.
          x            plane positions \bm x
          returns      \bm u = \Gamma_e^{-1}(\bm x), the inverse map of the kernel
                       transport   Eq. 4 (eq:kernel-transport)
        Beyond the paper: the Newton tolerance and the residual guards
          (``INVERSE_NOISE_FLOOR``, ``INVERSE_MAX_RESIDUAL``).
        """
        q = _as_points(x)
        y = q - np.asarray(self.field(q), float)
        err = np.inf
        r = np.zeros_like(q)
        for _ in range(self.maxiter):
            r = y + np.asarray(self.field(y), float) - q
            err = float(np.abs(r).max()) if r.size else 0.0
            if err <= self.tol:
                break
            if self.field_jacobian is not None:
                D = np.asarray(self.field_jacobian(y), float)
            else:
                h = FD_STEP
                D = np.empty((y.shape[0], 2, 2))
                for k in range(2):
                    e = np.zeros(2)
                    e[k] = h
                    D[:, :, k] = (np.asarray(self.field(y + e), float)
                                  - np.asarray(self.field(y - e), float)) / (2 * h)
            M = np.eye(2)[None] + D
            y = y - np.linalg.solve(M, r[..., None])[..., 0]
        else:
            r = y + np.asarray(self.field(y), float) - q     # the final iterate
            err = float(np.abs(r).max()) if r.size else 0.0
        self.last_inverse_residual = err
        _check_inverse(err, r, q, type(self).__name__, self.maxiter)
        return self.base.inverse(y)


#: Astropy WCS evaluation mutates the object's internal scratch state, so
#: two threads must never evaluate one WCS object at the same time (they
#: corrupt one another's results).  A `WCSMapping` therefore owns private
#: copies of its two WCS objects and serializes its own evaluations with
#: its own lock; mappings of different exposures run concurrently without
#: contention.  This process-wide lock remains for copying the caller's
#: objects when a mapping is built, and for a mapping whose WCS objects
#: cannot be copied.
_WCS_LOCK = threading.RLock()


class ReferenceChiefRayMapping(_Mapping):
    """An exposure's map to the plane through the reference chief-ray projection.

    ``base`` is the map built on the WCS as delivered (a `WCSMapping`: the
    WCS projection W followed by the plane's projection).  ``wcs_offset_vector``
    holds c(r), measured on the effective PSF of the WCS reference stars'
    spectral shape, independently of any static or transient PSF.  This
    mapping sends a source position r first to eta = r + c(r) and then
    through ``base``.  The geometric solid angles are not modified here.  The
    chain-rule determinant is used only by the transport quadrature.

    Note
    ----
    Figure 7 (a practical recipe for reference chief-ray projection).
      wcs_offset_vector.forward   H: r -> eta = r + c
      forward                     S = W o H, "Reference Chief-Ray Projection
                                  Reconstructed from the WCS and the WCS Offset
                                  Vector", followed by the plane's projection
    Figure 6 writes the map to the shared tangent plane x = (G o S)(r); it is
    the paper's Gamma_e, Eq. 1 (eq:detector-to-shared), built on S.
    """

    def __init__(self, base, wcs_offset_vector):
        if isinstance(base, ReferenceChiefRayMapping):
            raise ValueError("the WCS offset vector has already been applied")
        if wcs_offset_vector.wcs_position_type == "chief-ray":
            raise ValueError("a chief-ray WCS is the reference chief-ray projection already "
                             "(eta = r, c = 0): there is no H to compose")
        self.base, self.wcs_offset_vector = base, wcs_offset_vector
        self.is_affine = bool(base.is_affine and np.all(
            wcs_offset_vector.offsets == wcs_offset_vector.offsets[0, 0]))
        self.jacobian_is_exact = bool(getattr(base, "jacobian_is_exact", False)
                                      or base.is_affine)
        if self.is_affine:
            self.matrix = base.jacobian(
                wcs_offset_vector.source_positions.reshape(-1, 2)[:1])[0]

    def forward(self, u):
        return self.base.forward(self.wcs_offset_vector.forward(_as_points(u)))

    def inverse(self, x):
        return self.wcs_offset_vector.inverse(self.base.inverse(x))

    def jacobian(self, u, step=FD_STEP):
        points = _as_points(u)
        _, derivative = self.wcs_offset_vector._interpolate(points)
        return self.base.jacobian(self.wcs_offset_vector.forward(points), step=step) @ (
            derivative + np.eye(2))

    def thread_replicas(self, n):
        """Replicas of the base mapping, each composed with this mapping's WCS
        offset vector (the vector is only read during an evaluation, so all
        of them share it).  None when the base makes none, and for a
        subclass, whose map this class cannot rebuild."""
        if type(self) is not ReferenceChiefRayMapping:
            return None
        make_replicas = getattr(self.base, "thread_replicas", None)
        bases = make_replicas(n) if make_replicas is not None else None
        if bases is None:
            return None
        return [ReferenceChiefRayMapping(base, self.wcs_offset_vector) for base in bases]


class WCSMapping(_Mapping):
    r"""Gamma = plane_wcs^{-1} o exposure_wcs: an exposure's pixels on the
    tile's tangent plane, through the FULL exposure WCS (distortion
    included), as Eq. "detector-to-shared" defines it.

    exposure_wcs : astropy-WCS-like object with pixel_to_world /
                   world_to_pixel (0-based pixels).
    plane_wcs    : the tile's plane WCS (``TileDefinition.plane_wcs()``).
    origin       : detector coordinates of exposure_wcs's pixel (0, 0):
                   u = pixel + origin.  A subarray WCS placed with the
                   subarray's corner as origin gives detector positions
                   in the frame of the full detector (the frame of its
                   ePSF grid).

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      exposure_wcs, plane_wcs
                   \Gamma_e: the exposure's WCS composed with the gnomonic projection
                   of the shared plane \Omega   Eq. 1 (eq:detector-to-shared)
      inverse      \Gamma_e^{-1}, through which the kernel is transported
                   Eq. 4 (eq:kernel-transport)
      jacobian, area
                   D\Gamma_e and its |\det|, the area factor of
                   Eq. 3 (eq:scene-transport)
    Beyond the paper: the Newton refinement of the WCS inverse (to 1e-12 plane
      px) and the fourth-order central-difference derivative of a non-affine
      map: numerical settings the paper does not fix.
    """

    #: the process-wide lock (the module-level `_WCS_LOCK`, re-entrant):
    #: held while the caller's WCS objects are copied, and used in place
    #: of the mapping's own lock when they cannot be copied
    _WCS_LOCK = _WCS_LOCK

    def __init__(self, exposure_wcs, plane_wcs, origin=(0.0, 0.0)):
        # private copies and a private lock (see `_WCS_LOCK` above): the
        # caller's objects -- one plane WCS is typically shared by every
        # exposure of a tile -- are never evaluated by this mapping
        try:
            with _WCS_LOCK:
                self.exposure_wcs = copy.deepcopy(exposure_wcs)
                self.plane_wcs = copy.deepcopy(plane_wcs)
            self._lock = threading.RLock()
        except Exception:  # noqa: BLE001 - an object that cannot be copied
            self.exposure_wcs = exposure_wcs
            self.plane_wcs = plane_wcs
            self._lock = _WCS_LOCK
        self.origin = np.asarray(origin, float)
        self._affine = None
        self._matrix = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_lock"] = state["_lock"] is _WCS_LOCK      # a lock is not picklable
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._lock = _WCS_LOCK if state["_lock"] else threading.RLock()

    def thread_replicas(self, n):
        """``n`` further mappings of the same two WCS objects, each with
        private copies and a lock of its own like this one, so that ``n``
        threads can evaluate one exposure's map concurrently when building
        the fine transport lattice. The copies are
        made here, on the calling thread and under this mapping's lock: no
        thread evaluates the objects while they are copied, and no worker
        thread ever copies a WCS. For TAN and SIP headers, the copies give
        bitwise identical results to the original. Returns None for subclasses
        whose maps cannot be rebuilt, or when copying is unavailable and all
        replicas would have to share the same process-wide lock."""
        if type(self) is not WCSMapping or self._lock is _WCS_LOCK:
            return None
        with self._lock:
            replicas = [WCSMapping(self.exposure_wcs, self.plane_wcs, origin=self.origin)
                        for _ in range(max(0, int(n)))]
        if any(replica._lock is _WCS_LOCK for replica in replicas):
            return None
        return replicas

    def solid_angle(self, u):
        """Native-pixel solid angles (sr) at detector positions ``u``,
        integrated on the celestial sphere from this mapping's exposure
        WCS (`_wcs_pixel_solid_angle`), under the mapping's lock."""
        with self._lock:
            return _wcs_pixel_solid_angle(self.exposure_wcs,
                                          np.asarray(u) - self.origin)

    def _linear_part(self):
        """The constant d x / d u of an AFFINE map: the fourth-order central
        difference is exact at any step for a linear map, and a long step
        (``_AFFINE_STEP``) keeps the rounding of the WCS evaluation (~5e-10
        px) at ~1e-11 relative, where the transport's step h would amplify
        it to ~1e-9 (a sample-to-sample noise in the area factor)."""
        if self._matrix is None:
            self._matrix = _Mapping.jacobian(self, self.origin[None],
                                             step=_AFFINE_STEP)[0]
        return self._matrix

    def jacobian(self, u, step=FD_STEP):
        if self.is_affine:
            p = _as_points(u)
            return np.broadcast_to(self._linear_part(), (p.shape[0], 2, 2)).copy()
        return super().jacobian(u, step=step)

    def area(self, u, step=FD_STEP):
        if self.is_affine:
            p = _as_points(u)
            return np.full(p.shape[0],
                           abs(float(np.linalg.det(self._linear_part()))))
        return super().area(u, step=step)

    def forward(self, u):
        p = _as_points(u) - self.origin
        out = np.empty_like(p)
        for s in range(0, p.shape[0], _CHUNK):
            q = p[s:s + _CHUNK]
            with self._lock:
                sky = self.exposure_wcs.pixel_to_world(q[:, 0], q[:, 1])
                px, py = self.plane_wcs.world_to_pixel(sky)
            out[s:s + _CHUNK, 0] = px
            out[s:s + _CHUNK, 1] = py
        return out

    def inverse(self, x):
        q = _as_points(x)
        with self._lock:
            sky = self.plane_wcs.pixel_to_world(q[:, 0], q[:, 1])
            ux, uy = self.exposure_wcs.world_to_pixel(sky)
            u0 = np.stack([np.atleast_1d(ux), np.atleast_1d(uy)], axis=1) \
                + self.origin
            # astropy's iterative inverse stops at ~1e-4 px for SIP
            # solutions: refine on the exact forward map
            return self._newton(q, u0)

    @property
    def is_affine(self) -> bool:
        """True only when Gamma is affine by construction: both WCS are
        pure linear gnomonic (TAN) projections, with no SIP / lookup-table
        distortion, about the SAME tangent point and pole in the same
        celestial frame -- then both project the sky onto one tangent
        plane and the pixel-to-pixel map is linear.  Anything else
        (a different tangent point, SIP, a gwcs object) is non-affine
        and goes through the exact transport."""
        if self._affine is None:
            with self._lock:                 # it calls wcs.set() on both objects
                self._affine = bool(_same_tangent_plane(self.exposure_wcs,
                                                        self.plane_wcs))
        return self._affine


def _pure_tan(w) -> bool:
    try:
        ct = [str(c).upper() for c in w.wcs.ctype]
    except AttributeError:
        return False
    if ct != ["RA---TAN", "DEC--TAN"]:
        return False
    for attr in ("sip", "cpdis1", "cpdis2", "det2im1", "det2im2"):
        if getattr(w, attr, None) is not None:
            return False
    return True


def _same_tangent_plane(a, b) -> bool:
    if not (_pure_tan(a) and _pure_tan(b)):
        return False
    try:
        a.wcs.set()
        b.wcs.set()
        if not (np.array_equal(np.asarray(a.wcs.crval, float),
                               np.asarray(b.wcs.crval, float))
                and float(a.wcs.lonpole) == float(b.wcs.lonpole)
                and float(a.wcs.latpole) == float(b.wcs.latpole)):
            return False
        from astropy.wcs.utils import wcs_to_celestial_frame

        fa, fb = wcs_to_celestial_frame(a), wcs_to_celestial_frame(b)
        return fa.is_equivalent_frame(fb)
    except Exception:  # noqa: BLE001 - anything unrecognized is non-affine
        return False


def _wcs_pixel_solid_angle(wcs, points):
    """Native-pixel solid angles in sr, integrated on the celestial sphere.

    The shared TAN plane's Jacobian is deliberately not used. Unit-vector
    derivatives avoid RA wrap and the pole singularity; 3-by-3 Gauss-Legendre
    quadrature integrates the angular Jacobian over each receiving pixel.
    The derivative stencil is fourth order at 0.5 detector pixel. These are
    numerical integration settings, not a replacement of local areas by an
    average PIXAR value. Convergence assumes a smooth WCS.
    """
    p = np.atleast_2d(np.asarray(points, float))
    t, w = np.polynomial.legendre.leggauss(3)
    result = np.zeros(len(p))

    def vectors(q):
        # The high-level celestial coordinate respects the WCS world-axis
        # order. Raw all_pix2world outputs need not be (longitude, latitude).
        sky = wcs.pixel_to_world(q[:, 0], q[:, 1])
        return np.asarray(sky.cartesian.xyz.value).T

    h = 0.5
    for i in range(3):
        for j in range(3):
            q = p + [t[i] / 2, t[j] / 2]
            derivatives = []
            for d in ([h, 0.0], [0.0, h]):
                d = np.asarray(d)
                derivatives.append((8 * (vectors(q + d) - vectors(q - d))
                                    - vectors(q + 2*d) + vectors(q - 2*d)) / (12*h))
            result += w[i] * w[j] / 4 * np.linalg.norm(np.cross(*derivatives), axis=1)
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("WCS has nonpositive or nonfinite geometric solid angles")
    return result


class ExposureGeometry:
    r"""Sample geometry of one exposure on the tile.

    positions          : (Nsamp, 2) plane coordinates x_i = Gamma(u_i) of
                         the exposure's pixel centres (native science-pixel
                         units, tile frame), distortion included.
    jacobian           : (2, 2) linear part d x / d u at the tile centre.
                         A derived diagnostic: the response is evaluated
                         by the exact transport, and ``jacobian`` enters
                         only the affine case, where it is the map's exact
                         linear part.
    detector_positions : (Nsamp, 2) detector coordinates u_i of the pixel
                         centres, in the frame of ``mapping`` (and of the
                         exposure's ePSF grid).  Default: ``mapping.inverse
                         (positions)`` when a mapping is given.
    mapping            : REQUIRED, the exact detector-to-plane map Gamma of
                         Eq. "detector-to-shared". An affine lattice declares
                         AffineMapping explicitly; positions and one local
                         Jacobian cannot declare a non-affine transport.
    receiver_mask      : optional flat valid-pixel mask. False excludes an
                         entire receiving measurement row, not any part of
                         another row's kernel or source integration domain.
                         Reporting coordinates and dimensions remain intact.
    geometric_solid_angle : optional callable of detector coordinates u
                         returning the geometric solid angle of a virtual
                         pixel centred at u (the note's Omega_geo(u), Figure
                         5), in steradians on a real WCS.  It is the divisor
                         of a surface-brightness kernel and is independent
                         of mapping.area, the transport Jacobian.  A
                         WCSMapping supplies spherical pixel footprints in
                         steradians by default.  A synthetic map without this
                         callable has no sky and uses mapping.area, the
                         pixel's area in plane units.
    area_provenance    : optional metadata describing the geometric solid
                         angles and their calibration; it never rescales pixels.
    wcs_position_type  : one of ``WCS_POSITION_TYPES``: what detector
                         position this geometry's map uses.
                         Synthetic geometries (an affine or a distorted
                         model map) default to "chief-ray", which a
                         simulation's WCS is by construction.  A geometry on
                         a real WCS (``mapping`` a `WCSMapping`) has no
                         default and raises without it, as the level-2
                         interface (``undula.io.level2.place_exposure``)
                         does: only whoever made the WCS can declare its
                         type.  Once the reference chief-ray projection is
                         reconstructed (``mapping`` a
                         `ReferenceChiefRayMapping`) the type is "chief-ray".

    Construction inputs are fixed for the lifetime of a geometry and its
    response operators. Keep the mapping, WCS and state behind a callable
    geometric_solid_angle unchanged; arbitrary caller callbacks cannot be copied
    into immutable snapshots. After changing calibration or geometry,
    rebuild the geometry and its transfers/operators rather than updating
    a provider used by an existing cached expansion.

    Paper
    -----
    Sec. 5.1 (sec:workform), Computable Responses.
      positions    \bm x_i = \Gamma_{a_i}(\bm u_i) (science: \bm x_\ell = \Gamma_b(\bm u_\ell)),
                   the anchor of the phase factor of Eq. 108 (eq:static-centered-transfer)
      detector_positions
                   \bm u_i, the native detector-coordinate centres
                   Sec. 5.1 (sec:workform)
      mapping      \Gamma_e, the exact detector-to-plane map, through which the
                   effective kernels are transported
                   Eq. 1 (eq:detector-to-shared), Eq. 4 (eq:kernel-transport)
      receiver_mask
                   the valid pixels: flagged pixels are excluded from the pixel vectors
                   Sec. 2 (sec:model)
      nsamp        the number of the exposure's pixels, flagged ones included (they
                   enter with zero weight); the paper's N_b, or the exposure's share of
                   N_R, counts only the valid ones
                   Sec. 2 (sec:model), Sec. 2.1 (sec:reference-pixel)
    Beyond the paper: ``jacobian`` (the linear part at the tile centre: a
      diagnostic, and the exact linear part of an affine map);
      ``wcs_position_type`` (no paper equation; aligns the PSF origin with
      the WCS); ``geometric_solid_angle`` (the "pixelwise multiplicative unit
      conversion" of Sec. 2.1 is 1 / Omega_geo,i
      for a surface-brightness image).
    """

    def __init__(self, positions, jacobian=None, *, detector_positions=None,
                 mapping=None, wcs_position_type=None, geometric_solid_angle=None,
                 area_provenance=None, receiver_mask=None):
        self._geometric_solid_angle = geometric_solid_angle
        self.area_provenance = dict(area_provenance or {})
        if geometric_solid_angle is None and isinstance(mapping, WCSMapping):
            # A geometry on a real WCS always has its geometric solid angles,
            # in steradians. A shared-plane determinant is not a spherical footprint.
            self._geometric_solid_angle = mapping.solid_angle
            self.area_provenance = dict(source="WCS native-pixel spherical footprint",
                                        geometric_solid_angle_units="sr",
                                        transport_area="separate detector-to-plane Jacobian")
        self.positions = np.atleast_2d(np.asarray(positions, float))
        if self.positions.ndim != 2 or self.positions.shape[1] != 2:
            raise ValueError(
                f"positions must be (Nsamp, 2), got {self.positions.shape}"
            )
        mask = (np.ones(self.nsamp, dtype=bool) if receiver_mask is None
                else np.asarray(receiver_mask, dtype=bool))
        if mask.shape != (self.nsamp,):
            raise ValueError("receiver_mask must have shape (Nsamp,)")
        self._receiver_mask = np.frombuffer(mask.tobytes(), dtype=bool)
        if wcs_position_type is None:
            if isinstance(mapping, WCSMapping):
                raise ValueError(
                    "ExposureGeometry on a real WCS (mapping=WCSMapping(...)) needs the WCS "
                    f"position type: pass wcs_position_type= ({WCS_TYPE_HELP}); only whoever "
                    "made the WCS can declare it")
            wcs_position_type = "chief-ray"  # a synthetic map: the simulation's WCS
        self.wcs_position_type = normalize_wcs_position_type(
            wcs_position_type, what="ExposureGeometry(wcs_position_type=...)")
        self.mapping = mapping
        if detector_positions is None and mapping is not None:
            detector_positions = mapping.inverse(self.positions)
        self.detector_positions = (
            None if detector_positions is None
            else np.atleast_2d(np.asarray(detector_positions, float)))
        if self.detector_positions is not None and \
                self.detector_positions.shape != self.positions.shape:
            raise ValueError(
                f"detector_positions have shape "
                f"{self.detector_positions.shape}, positions "
                f"{self.positions.shape}")
        if jacobian is None and mapping is not None:
            if getattr(mapping, "is_affine", False) and \
                    hasattr(mapping, "matrix"):
                jacobian = mapping.matrix
            else:
                box = self.detector_positions
                c = 0.5 * (box.min(axis=0) + box.max(axis=0))
                jacobian = mapping.jacobian(c[None])[0]
        self.jacobian = (
            np.eye(2) if jacobian is None else np.asarray(jacobian, float)
        )
        if self.jacobian.shape != (2, 2):
            raise ValueError(
                f"jacobian must be (2, 2), got {self.jacobian.shape}"
            )
        if mapping is None:
            raise ValueError(
                "ExposureGeometry requires mapping=AffineMapping(J, offset=...) "
                "for an affine lattice, or its exact non-affine map; the deprecated "
                "positions/Jacobian/detector_positions-only form was removed")

    def __setstate__(self, state):
        # Restore the same owned, immutable mask after pickle or deepcopy.
        self.__dict__.update(state)
        mask = np.asarray(self._receiver_mask, dtype=bool)
        self._receiver_mask = np.frombuffer(mask.tobytes(), dtype=bool)

    @property
    def receiver_mask(self):
        """Immutable measurement-row validity; it never clips source support."""
        return self._receiver_mask

    def with_receiver_mask(self, mask):
        """Return a geometry with additional excluded receiving rows.

        Coordinates and calibrated maps retain their identity. A removed row
        does not change any retained row's full-domain kernel integral.
        """
        from copy import copy
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.nsamp,):
            raise ValueError("receiver_mask must have shape (Nsamp,)")
        mask = mask & self.receiver_mask
        if np.array_equal(mask, self.receiver_mask):
            return self
        geometry = copy(self)
        geometry._receiver_mask = np.frombuffer(mask.tobytes(), dtype=bool)
        return geometry

    @property
    def has_geometric_solid_angle(self):
        return self._geometric_solid_angle is not None

    def geometric_solid_angle(self, u, step=FD_STEP):
        """The geometric solid angle of a virtual pixel centred at u.

        This is the divisor of a surface-brightness kernel *after* the pixel
        window: kappa_u(r) = e_r(u - r) / Omega_geo(u) (the note's Figures 5
        and 8).  It is not the detector-to-plane Jacobian in the transport
        numerator (eq:scene-transport).  A real Level-2 placement supplies
        calibrated solid angles in steradians.  A synthetic geometry has no
        sky: it measures the solid angle by the pixel's area on the plane,
        in which unit these two numbers coincide.
        """
        p = _as_points(u)
        if self._geometric_solid_angle is None:
            if self.mapping is None:
                value = np.full(len(p), abs(np.linalg.det(self.jacobian)))
            else:
                value = self.mapping.area(p, step=step)
        else:
            value = self._geometric_solid_angle(p)
        value = np.broadcast_to(np.asarray(value, float), (len(p),))
        if not np.all(np.isfinite(value)) or np.any(value <= 0):
            raise ValueError("geometric solid angles must be positive and finite")
        return value

    @property
    def nsamp(self) -> int:
        return self.positions.shape[0]

    @property
    def is_affine(self) -> bool:
        """Whether the declared detector-to-plane map is affine.

        A distinct geometric solid angle may still vary between
        pixels; that case needs the sampled response even on an affine map.
        """
        return bool(self.mapping.is_affine)

    @classmethod
    def affine(cls, nc: int, rotation_deg: float = 0.0, offset=(0.0, 0.0),
               shear=None, center=None,
               wcs_position_type: str = "chief-ray") -> "ExposureGeometry":
        r"""Regular nc x nc detector lattice mapped through a rotation
        (about the tile center), an optional extra 2x2 (shear/scale),
        and an arbitrary offset.  The mapping is the exact
        `AffineMapping`; the stored Jacobian is exactly the applied
        linear map.  ``wcs_position_type`` defaults to "chief-ray" (a
        synthetic WCS uses the chief-ray landing point by construction).

        Paper
        -----
        Sec. 2 (sec:model), The data model.
          rotation_deg, shear, offset, center
                       the affine map \Gamma_e of the lattice
                       Eq. 1 (eq:detector-to-shared)
          returns      the exposure: \bm x_i = \Gamma_e(\bm u_i) of the nc x nc
                       detector lattice \bm u_i   Eq. 1 (eq:detector-to-shared)
        Beyond the paper: ``wcs_position_type``.
        """
        wcs_position_type = normalize_wcs_position_type(
            wcs_position_type, what="ExposureGeometry.affine(wcs_position_type=...)")
        th = np.radians(rotation_deg)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        A = R if shear is None else R @ np.asarray(shear, float)
        c0 = (np.array([nc / 2.0, nc / 2.0]) if center is None
              else np.asarray(center, float))
        mm = np.stack(np.meshgrid(np.arange(nc), np.arange(nc)),
                      axis=-1).reshape(-1, 2).astype(float)
        x = (mm - c0) @ A.T + c0 + np.asarray(offset, float)
        mapping = AffineMapping(A, offset=offset, center=c0)
        return cls(x, A, detector_positions=mm, mapping=mapping,
                   wcs_position_type=wcs_position_type)

    def distorted(self, field, field_jacobian=None) -> "ExposureGeometry":
        r"""Apply a known distortion field(positions) -> (Nsamp, 2)
        displacements on the plane: positions move exactly (as before),
        and the mapping becomes the composition `DistortedMapping`, whose
        inverse is solved by Newton iteration to 1e-12 px, so the
        response of the new geometry is evaluated by the exact transport.
        ``jacobian`` keeps the base value (a diagnostic only).  The geometric
        solid angles and their provenance are retained.

        Paper
        -----
        Sec. 2 (sec:model), The data model.
          field        the distortion: \Gamma_e = (identity + field) o the present map
                       Eq. 1 (eq:detector-to-shared)
          returns      the distorted exposure, \bm x_i = \Gamma_e(\bm u_i), whose kernel
                       transport uses the full \Gamma_e   Eq. 4 (eq:kernel-transport)
        """
        base = self.mapping
        det = self.detector_positions
        return ExposureGeometry(
            self.positions + field(self.positions), self.jacobian,
            detector_positions=det,
            mapping=DistortedMapping(base, field, field_jacobian),
            wcs_position_type=self.wcs_position_type,
            geometric_solid_angle=self._geometric_solid_angle,
            area_provenance=self.area_provenance, receiver_mask=self.receiver_mask)
