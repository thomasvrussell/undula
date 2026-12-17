"""Pixel-response transfers, full-map transport quadrature, and SVD compression.

Implements the centered transfer function ``W_i(nu)`` of Sec. 5.1
(Eqs. "static-centered-transfer", "science-centered-transfer"), where pixel
``i`` responds to scene mode ``nu`` as ``W_i(nu) e^{2 pi i nu . x_i}``. The
phase factor carries the exact pixel center ``x_i = Gamma(u_i)``, while
``W_i`` is the Fourier transform of the recentred effective kernel transported
through the full inverse map (Eqs. "kernel-transport", "scene-transport"):

    W_i(nu) = sum_k P_{u_k}(delta_k) hx * hy * j(u_k) / Omega_geo,i
              * exp(2 pi i nu . (Gamma(u_k) - Gamma(u)))

where ``delta_k = pixel center - source position`` (detector pixels),
``u_k = u - delta_k`` is the source coordinate (gridded ePSFs are bilinearly
interpolated at each ``u_k``, never frozen at ``u``), ``hx * hy`` is the
sample cell area, ``j(u) = |det D Gamma(u)|`` is the transport area factor,
and ``Omega_geo,i`` is the receiving pixel's geometric solid angle (steradians
when spherical footprints are provided by the geometry, as in the level-2
workflow; ``j(u_i)`` otherwise). UNDULA expects calibrated
surface-brightness images (convert count-rate images first via
`undula.io.count_rate_to_surface_brightness`). No Jacobian linearization enters
the transport; "exact" in internal path names refers to evaluating the full
supplied map rather than a local affine approximation.

Representations
---------------
- `ConstantTransfer` : One exposure-wide ePSF. Uses the rank-1 shortcut
  ``W(nu) = func(J^T nu)`` only on an affine geometry without a distinct
  geometric solid angle; non-affine or real-WCS geometries use exact node
  quadrature and SVD compression (requiring a real-space kernel).
- `VaryingTransfer` / `GriddedEPSFTransfer` : Separable truncated-SVD
  expansion ``W_i(nu) ~= sum_r z_i^r calW_r(nu)``
  (Eqs. "static-transfer-compression", "science-transfer-compression"). Build
  nodes sit on the stamp's oversampled detector lattice over the exposure's
  detector bounding box, evaluating ``Gamma`` and 4th-order finite-difference
  ``j`` once per exposure, computing each node's ``W`` by type-1 NUFFT at
  ``TRANSFER_NUFFT_EPS`` (1e-12), and interpolating ``z_i^r`` bilinearly in
  detector coordinates (plane coordinates for the affine callable path).

Diagnostics and Conventions
---------------------------
- Every exact expansion records ``truncation_`` (first discarded singular
  value ratio), ``interpolation_error_`` (exact vs. compressed error at cell
  centers, warned if tolerance is missed when ``rank is None``), NUFFT
  accuracy, and `band_checks` (out-of-band power beyond ``nu_c`` and stamp
  oversampling ``os > nu_opt + nu_c ||J||``).
- Model-based transfers expose ``epsf_samples(u) -> (deltas, values, cell_area)``
  (before division by ``Omega_geo,i``) for `exact_centered_transfer` and the
  dense oracle.
- Array transfers hold the effective PSF times detector fine-cell area with
  the reference chief-ray landing point at the exact array center; all spectral
  families share one geometry (with any WCS centroid offset ``H: r -> r + c``
  applied in the geometry, never by shifting PSF arrays), and division by
  ``Omega_geo,i`` enters only during kernel construction.
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
import weakref
from concurrent import futures

import numpy as np

from .geometry import ReferenceChiefRayMapping, normalize_wcs_position_type
from .geometry import WCSMapping as WCSMapping
from .preparation import _stamp_snapshot

logger = logging.getLogger("undula.response")

__all__ = ["ConstantTransfer", "VaryingTransfer", "EPSFTransfer",
           "GriddedEPSFTransfer", "PSF_GAUGES",
           "WINDOW_FWHM_TO_SIGMA",
           "TRANSFER_NUFFT_EPS", "OUT_OF_BAND_TOL", "BAND_LIMIT_TOL",
           "band_checks", "consistent_transfer", "exact_centered_transfer",
           "first_moment", "windowed_centroid"]

#: The supported instrument recipes retain their physical chief-ray anchor.
PSF_GAUGES = ("chief-ray",)

#: SExtractor's windowed centroid sets its Gaussian window from the
#: half-light radius r50 as sigma_w = 2 r50 / WINDOW_FWHM_TO_SIGMA (the
#: FWHM of a Gaussian over its sigma, 2 sqrt(2 ln 2), as SExtractor writes
#: it).
WINDOW_FWHM_TO_SIGMA = 2.3548

#: Outer rounds of `windowed_centroid` (the half-light radius about the
#: current centre, then the windowed centroid) before it gives up.
_WINDOW_ROUNDS_MAX = 50

#: Halvings of the bisection that solves the enclosed sum of
#: `_half_light_radius` for half the total (the radius to rounding).
_R50_BISECTIONS = 60

#: Tolerance of the type-1 NUFFT that evaluates the profile factor at a
#: build node (the stamp sum itself is exact; this is its evaluation).
TRANSFER_NUFFT_EPS = 1e-12

#: Relative power of the transfer beyond the band limit nu_c above which
#: the band limit is not justified: a warning fires.
OUT_OF_BAND_TOL = 1e-6

#: Amplitude, relative to W(0), below which a stamp's own spectrum is
#: treated as zero when its band limit nu_opt is measured.
BAND_LIMIT_TOL = 1e-6

_NUFFT_THRESHOLD = 1500      # _stamp_dft: switch to the NUFFT evaluator above this
_DIRECT_CHUNK = 2 ** 22      # direct sums: complex entries per chunk


# ----------------------------------------------------------------- stamps
def _sampling_xy(value):
    """Positive finite samples per detector pixel, ordered (x, y).

    A scalar denotes square sampling; an explicit pair retains the actual
    rectangular sample coordinates. Array storage remains [y, x].
    """
    a = np.asarray(value, float).ravel()
    if a.size == 1:
        a = np.repeat(a, 2)
    if a.size != 2 or not np.all(np.isfinite(a)) or np.any(a <= 0):
        raise ValueError(f"oversample must be positive finite scalar or (x, y), got {value!r}")
    return a


def _sample_steps(model):
    return np.broadcast_to(np.asarray(model.step, float), (2,))


def _stamp_dft(stamp, oversample, center):
    """DFT evaluator of one stamp: nu (Nmode, 2) -> complex (Nmode,).

    W(nu) = sum_p psf[p] e^{-2 pi i nu . u_p} with u_p = (p - o) / os the
    offset of sample p from the origin o = ``center`` (0-based (x, y);
    default the exact array centre) in native pixels.  The stamp values
    are read as they are: the origin enters only the positions u_p.
    The negative sign follows from the reflected recentered kernel
    kappa_i(u_i + w) = ePSF(-w). An asymmetric diffraction spike reveals
    a sign error that a symmetric PSF would hide. This is the affine
    limit of the exact transport (``nu`` = J^T nu_plane).

    Evaluation: direct (exact) sums for small mode sets; for large mode
    sets (production tiles evaluate millions of modes) the same sum IS
    a type-2 NUFFT over the stamp's uniform fine grid -- exact to the
    requested eps (1e-12), thousands of times faster than the direct
    einsum.
    """
    stamp = np.asarray(stamp, float)
    if stamp.ndim != 2:
        raise ValueError(f"ePSF stamp must be 2-d, got shape {stamp.shape}")
    ny, nx = stamp.shape
    # Unpack center (x, y) in reverse order to match the stamp's [row=y, col=x].
    # A square stamp with a centered ePSF would hide an axis swap.
    cy, cx = ((ny - 1) / 2.0, (nx - 1) / 2.0) if center is None \
        else (center[1], center[0])
    os_x, os_y = _sampling_xy(oversample)
    ux = (np.arange(nx) - cx) / os_x
    uy = (np.arange(ny) - cy) / os_y

    def dft_direct(nu):
        ex = np.exp(-2j * np.pi * nu[:, 0:1] * ux[None, :])  # (Nmode, nx)
        ey = np.exp(-2j * np.pi * nu[:, 1:2] * uy[None, :])  # (Nmode, ny)
        return np.einsum("my,yx,mx->m", ey, stamp, ex)

    def dft_nufft(nu):
        # sum_p S[py,px] e^{-2pi i (nu_x(px-cx) + nu_y(py-cy))/os}
        #   = e^{+2pi i (nu_x cx + nu_y cy)/os - phase of centered grid}
        # via finufft type-2 on the (ny, nx) stamp with centered modes
        # k = p - n//2 and points theta = 2 pi nu / os:
        import finufft

        thx = np.ascontiguousarray(2 * np.pi * nu[:, 0] / os_x)
        thy = np.ascontiguousarray(2 * np.pi * nu[:, 1] / os_y)
        vals = finufft.nufft2d2(thy, thx, stamp.astype(complex),
                                isign=-1, eps=1e-12, nthreads=1)
        # residual center phase: k = p - n//2, u = (k + n//2 - c)/os
        dx, dy = nx // 2 - cx, ny // 2 - cy
        return vals * np.exp(-2j * np.pi * (nu[:, 0] * dx / os_x
                                            + nu[:, 1] * dy / os_y))

    def dft(nu):
        if nu.shape[0] >= _NUFFT_THRESHOLD:
            try:
                return dft_nufft(nu)
            except ImportError:
                logger.info("finufft unavailable: falling back to the "
                            "direct stamp DFT (%d modes -- slow)",
                            nu.shape[0])
        return dft_direct(nu)

    return dft


# ------------------------------------------------ the two helpers
def _measured_array(stamp, what):
    """A finite 2-d array with a positive sum (the helpers' input check)."""
    E = np.asarray(stamp, float)
    if E.ndim != 2:
        raise ValueError(f"{what}: the PSF array must be 2-d, got shape {E.shape}")
    if not np.all(np.isfinite(E)):
        raise ValueError(f"{what}: the PSF array contains non-finite values (NaN or inf)")
    if not float(E.sum()) > 0:
        raise ValueError(f"{what}: the PSF array must have a positive sum")
    return E


def _block_sums(E, n):
    """Sliding n x n block sums of E: entry (j, i) is the sum of
    E[j:j + n, i:i + n], the ePSF at the sub-pixel position of that
    block (whose centre is sample (i + (n - 1) / 2, j + (n - 1) / 2))."""
    c = np.cumsum(np.cumsum(np.pad(E, ((1, 0), (1, 0))), axis=0), axis=1)
    return c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]


def _centroid_epsf_samples(stamp, oversample, pixel_integrated, what):
    """``(epsf, px, py)``: the ePSF values epsf (ny', nx') and the positions of
    their columns / rows in NATIVE px from the exact array centre. For
    unequal or noninteger sampling a true native box is used. An ordinary
    integer square optics-level array (``pixel_integrated=False``) is summed over every
    n_os x n_os block, each sum placed at its block centre (the pixel
    integration, exact for an integer oversampling: the measurement only,
    the model never uses these sums); an ePSF array is used as it is."""
    E = _measured_array(stamp, what)
    os_x, os_y = _sampling_xy(oversample)
    if pixel_integrated:
        epsf = E
    elif os_x == os_y and os_x == int(os_x):
        n = int(os_x)
        if n > min(E.shape):
            raise ValueError(f"{what}: the array holds no {n} x {n} block")
        epsf = _block_sums(E, n)
    else:
        from .io.adapters import effective_psf
        epsf = effective_psf(E, oversample)
    ny, nx = epsf.shape
    px = (np.arange(nx) - (nx - 1) / 2.0) / os_x
    py = (np.arange(ny) - (ny - 1) / 2.0) / os_y
    return epsf, px, py


def _half_light_radius(epsf, px, py, c):
    """The radius r50 about c (native px) that holds half of the sum of B,
    each value spread over its cell of the sample grid (sides dx, dy: the
    spacing of ``px``, ``py``, 1 / n_os native px).  The share of a cell
    inside the circle of radius r is the linear ramp
    clip((r - rho) / w + 1/2, 0, 1), rho the distance of the cell's centre
    from c and w = (|X| dx + |Y| dy) / rho the cell's extent along the
    radial direction (X, Y the centre's offsets from c; w = max(dx, dy) at
    rho = 0).  The enclosed sum is solved for half the total by bisection
    (``_R50_BISECTIONS`` halvings; with negative values the sum need not
    be monotone, and the bisection returns a radius where it crosses half
    the total).  The enclosed sum changes continuously with r and c, so
    r50 does not jump with the sample lattice.  Unlike a raw sorted
    cumulative sum of sample values at their centre radii, which jumps by
    several percent under sub-sample centre shifts on oversampled PSFs,
    this smooth ramp estimator varies continuously (by at most ~0.3 % on
    an n_os = 4 analytic PSF)."""
    epsf = np.asarray(epsf, float)
    px, py = np.asarray(px, float), np.asarray(py, float)
    steps = [abs(float(p[1] - p[0])) for p in (px, py) if p.size > 1] or [1.0]
    dx = abs(float(px[1] - px[0])) if px.size > 1 else steps[0]
    dy = abs(float(py[1] - py[0])) if py.size > 1 else steps[0]
    X = px[None, :] - float(c[0])
    Y = py[:, None] - float(c[1])
    rho = np.hypot(X, Y)
    w = np.where(rho > 0, (np.abs(X) * dx + np.abs(Y) * dy) / np.where(rho > 0, rho, 1.0),
                 max(dx, dy))
    # cells sorted by rho: those with rho <= r - w_max / 2 are wholly inside the circle
    # (a prefix sum), those with rho >= r + w_max / 2 wholly outside; only the ring
    # between takes the ramp (the same sum, evaluated in O(ring) per radius)
    k = np.argsort(rho, axis=None, kind="stable")
    rho, w, v = rho.ravel()[k], w.ravel()[k], epsf.ravel()[k]
    cum = np.concatenate(([0.0], np.cumsum(v)))
    h = 0.5 * float(w.max())
    half = 0.5 * float(v.sum())

    def enclosed(r):
        i0 = int(np.searchsorted(rho, r - h, side="right"))
        i1 = int(np.searchsorted(rho, r + h, side="left"))
        ramp = np.clip((r - rho[i0:i1]) / w[i0:i1] + 0.5, 0.0, 1.0)
        return float(cum[i0]) + float(v[i0:i1] @ ramp)

    lo, hi = 0.0, float(rho[-1]) + 2.0 * h          # hi: every cell inside
    for _ in range(_R50_BISECTIONS):
        mid = 0.5 * (lo + hi)
        if enclosed(mid) < half:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _windowed_iteration(epsf, px, py, c, sigma, tol, maxiter, what):
    """SExtractor's windowed-centroid loop: with the Gaussian window of
    width ``sigma`` centred on c, move c by twice the window-weighted mean
    offset, c <- c + 2 sum w (d - c) / sum w, until the step is below
    ``tol`` native px (the window is separable, so each step is two
    matrix-vector products).  Returns ``(c, steps)``."""
    x, y = float(c[0]), float(c[1])
    inv = 1.0 / (2.0 * sigma * sigma)
    for it in range(1, int(maxiter) + 1):
        dx, dy = px - x, py - y
        gx, gy = np.exp(-dx * dx * inv), np.exp(-dy * dy * inv)
        epsf_gx = epsf @ gx
        s = float(gy @ epsf_gx)
        if not s > 0:
            raise ValueError(f"{what}: the window at ({x:.3f}, {y:.3f}) native px holds "
                             "no positive weight")
        ex = 2.0 * float(gy @ (epsf @ (gx * dx))) / s
        ey = 2.0 * float((gy * dy) @ epsf_gx) / s
        x += ex
        y += ey
        if math.hypot(ex, ey) < tol:
            return np.array([x, y]), it
    raise RuntimeError(f"{what}: the windowed centroid did not converge in {maxiter} "
                       f"steps (last step {math.hypot(ex, ey):.2e} native px, tolerance "
                       f"{tol:g})")


def windowed_centroid(stamp, oversample, *, pixel_integrated=False, r50=None, tol=1e-4,
                      maxiter=500):
    """Measure a Gaussian-window centroid relative to the exact array centre.

    The returned x,y displacement is in fine-array samples. Divide by the
    actual x,y oversampling to obtain native detector pixels. This helper
    measures the supplied image; it does not identify the astrometric gauge
    of an observed WCS. :func:`undula.preparation.measure_wcs_offset_vector` applies
    this estimator to e_r(u - r) / Omega_geo(u) for a surface-brightness image.
    It never shifts the physical profile e_r; the calibration displacement
    belongs to geometry.

    ``pixel_integrated=True`` measures an effective profile directly.
    Otherwise integer-oversampling block sums provide the measurement's
    native-pixel integral. This operation is only for measurement and does
    not modify or prepare the caller's array. ``r50`` is the native-pixel
    half-light radius setting sigma=2*r50/2.3548; by default a cell-coverage
    radius and centroid are solved together. The window is part of the
    estimator and must match the chosen calibration convention.

    Iterations use twice the Gaussian-weighted mean displacement, as in
    SExtractor's window-position equations, with tolerance in native pixels.
    No SExtractor/sep detection, background, threshold, or binary is invoked.
    Agreement with any sampled catalogue centroid is phase-, window-, and
    source-dependent; a noiseless profile measurement is not an astrometric
    accuracy guarantee. Signed samples are retained in the centroid sum;
    the auxiliary half-light-radius calculation also retains signed samples,
    whose enclosed sum need not be monotone.
    """
    what = "windowed_centroid"
    epsf, px, py = _centroid_epsf_samples(stamp, oversample, pixel_integrated, what)
    tol = float(tol)
    if not tol > 0:
        raise ValueError(f"{what}: tol must be positive, got {tol!r}")
    c = np.zeros(2)
    if r50 is not None:
        r = float(r50)
        if not r > 0:
            raise ValueError(f"{what}: r50 must be positive, got {r50!r}")
        c, _ = _windowed_iteration(epsf, px, py, c, 2.0 * r / WINDOW_FWHM_TO_SIGMA, tol,
                                   maxiter, what)
    else:
        for _ in range(_WINDOW_ROUNDS_MAX):
            r = _half_light_radius(epsf, px, py, c)
            new, _ = _windowed_iteration(epsf, px, py, c, 2.0 * r / WINDOW_FWHM_TO_SIGMA,
                                         tol, maxiter, what)
            moved = float(np.hypot(*(new - c)))
            c = new
            if moved < tol:
                break
        else:
            raise RuntimeError(f"{what}: the half-light radius and the centroid did not "
                               f"settle in {_WINDOW_ROUNDS_MAX} rounds")
    os_x, os_y = _sampling_xy(oversample)
    return float(c[0] * os_x), float(c[1] * os_y)


def first_moment(stamp):
    """Measure the finite-array first moment in fine-array x,y samples.

    The origin is the exact array centre, including half-integer centres
    for even dimensions. All signed samples enter the numerator and total;
    the total must be positive. No clipping or normalization is performed.
    The result depends on retained support and is not automatically the
    centroid convention of a galaxy catalogue or a WCS. A probability
    interpretation requires nonnegative weights, while the signed moment
    remains algebraically defined. The WCS offset vector is measured on
    e_r / Omega_geo, rather than on bare e_r, when the calibrated image is
    surface brightness.
    """
    E = _measured_array(stamp, "first_moment")
    ny, nx = E.shape
    s = float(E.sum())
    x = np.arange(nx) - (nx - 1) / 2.0
    y = np.arange(ny) - (ny - 1) / 2.0
    return float(E.sum(axis=0) @ x) / s, float(E.sum(axis=1) @ y) / s


def _array_snapshot(values):
    """Own numeric construction data independently of caller workspace reuse."""
    out = np.array(values, dtype=float, copy=True)
    out.setflags(write=False)
    return out


#: What to declare for a PSF array, in plain words.
PSF_TYPE_HELP = ("psf_gauge='chief-ray': the source position of a NIRCam OVERDIST or "
                 "Roman OVERSAMP stamp, the reference chief-ray landing point at the "
                 "array centre; a WCS fitted to centroids is handled by the WCS offset "
                 "vector, in the geometry")


def _check_psf_gauge(psf_gauge, *, required, what="psf_gauge"):
    """The declared PSF type: one of ``PSF_GAUGES``; None only where it is
    not ``required`` (a function transfer, which carries no array).  An
    array whose type is not declared is refused."""
    if psf_gauge is None:
        if not required:
            return None
        raise ValueError(
            f"{what}: a PSF array must declare its type, {PSF_TYPE_HELP}; an undeclared "
            "type is refused because UNDULA cannot tell which point of "
            "a star's image the array's origin is.  A transfer given only as a function "
            "(ConstantTransfer(func), VaryingTransfer(func)) carries no array and needs "
            "no declaration")
    if not isinstance(psf_gauge, str) or psf_gauge not in PSF_GAUGES:
        raise ValueError(f"psf_gauge must be one of {PSF_GAUGES}, got {psf_gauge!r}")
    return psf_gauge


def _analytic_record(wcs_position_type, declared=None):
    """The record of a transfer without an array: nothing to place."""
    wcs = normalize_wcs_position_type(wcs_position_type, allow_none=True, stacklevel=4)
    if declared is not None and wcs is not None and declared != wcs:
        raise ValueError(
            f"the function transfer's declared PSF type {declared!r} differs from the "
            f"WCS position type {wcs!r}: a function has no array centre to move; its "
            "declared type must match the WCS position type, or omit the psf_gauge "
            "declaration")
    rec = dict(action="analytic", psf_gauge="analytic", wcs_position_type=wcs,
               array_recentered_downstream=False)
    if declared is not None:
        rec["declared_psf_gauge"] = declared
    return rec


def _hat(g, t, j):
    """Tent (bilinear) weight of node j of the strictly increasing node
    vector g at coordinates t: the partition of unity whose products
    are bilinear interpolation between neighbouring nodes."""
    w = np.zeros(np.shape(t))
    if j > 0:
        a, b = g[j - 1], g[j]
        m = (t > a) & (t <= b)
        w[m] = (t[m] - a) / (b - a)
    if j < g.size - 1:
        a, b = g[j], g[j + 1]
        m = (t >= a) & (t < b)
        w[m] = (b - t[m]) / (b - a)
    return w


def _tent_run(g, t, j):
    """``(w, run)``: the tent weights ``w = _hat(g, t, j)`` of node j at the
    1-D coordinates t, and the slice ``run`` from their first to their last
    nonzero entry (None when every weight is zero).  Every weight outside
    ``run`` is exactly zero.  For sorted coordinates the run is the tent's
    support; for unsorted ones it may hold zeros, which are then multiplied
    like any other weight."""
    w = _hat(g, t, j)
    nonzero = np.flatnonzero(w)
    if nonzero.size == 0:
        return w, None
    return w, slice(int(nonzero[0]), int(nonzero[-1]) + 1)


def _lattice_axes(source):
    """``(x, y)`` when the (ny, nx, 2) coordinates ``source`` are those of a
    Cartesian lattice -- every row holds the same x values and every column
    the same y values, compared exactly -- else None.  A NaN is unequal to
    itself, so coordinates holding one are never taken for a lattice."""
    if source.ndim != 3 or source.shape[0] == 0 or source.shape[1] == 0:
        return None
    x, y = source[0, :, 0], source[:, 0, 1]
    if not (np.all(source[..., 0] == x) and np.all(source[..., 1] == y[:, None])):
        return None
    return x, y


class _StampModel:
    """Chief-ray profiles interpolated at each physical SOURCE position.

    The calibration displacement belongs to the common geometry, never to
    individual spectral fields. All stamps retain their original sample lattice.
    """

    def __init__(self, stamps, oversample, origins, grid_x=None,
                 grid_y=None, *, extrapolation="raise",
                 source_field_bounds=None):
        S = np.asarray(stamps, float)
        if S.ndim == 2:
            S = S[None, None]
        if S.ndim != 4:
            raise ValueError(f"stamps must be (ny_g, nx_g, ny, nx), got {S.shape}")
        if not np.all(np.isfinite(S)):
            raise ValueError("the ePSF stamp contains non-finite values (NaN "
                             "or inf): a NaN would propagate silently into "
                             "every transfer; clean the stamp first")
        self.stamps = _stamp_snapshot(S)
        os_xy = _sampling_xy(oversample)
        self.oversample = float(os_xy[0]) if os_xy[0] == os_xy[1] else tuple(os_xy)
        self.step = 1.0 / os_xy
        O = np.asarray(origins, float)
        if O.shape == (2,):
            O = np.broadcast_to(O, S.shape[:2] + (2,)).copy()
        if O.shape != S.shape[:2] + (2,):
            raise ValueError(f"origins must be {S.shape[:2] + (2,)}, got {O.shape}")
        if not np.all(np.isfinite(O)):
            raise ValueError("origins must be finite")
        self.origins = _array_snapshot(O)
        centre = np.array([(S.shape[-1] - 1) / 2, (S.shape[-2] - 1) / 2])
        if not np.allclose(O, centre, rtol=0, atol=1e-12):
            raise ValueError("response arrays must already be centered on the source position r "
                             "(the reference chief-ray landing point); UNDULA never moves an "
                             "array origin: a WCS fitted to centroids is handled by the WCS "
                             "offset vector in the geometry "
                             "(undula.preparation.measure_wcs_offset_vector)")
        if (grid_x is None) != (grid_y is None):
            raise ValueError("give both grid_x and grid_y, or neither")
        if grid_x is not None:
            gx = np.asarray(grid_x, float)
            gy = np.asarray(grid_y, float)
            if S.shape[:2] != (gy.size, gx.size):
                raise ValueError(
                    f"stamps must be (len(grid_y), len(grid_x), ny, nx) = "
                    f"({gy.size}, {gx.size}, ...), got {S.shape}")
            if gx.size < 2 or gy.size < 2:
                raise ValueError("ePSF grid needs at least 2 x 2 fiducial points")
            if np.any(np.diff(gx) <= 0) or np.any(np.diff(gy) <= 0):
                raise ValueError("grid_x and grid_y must be strictly increasing")
            self.grid_x, self.grid_y = _array_snapshot(gx), _array_snapshot(gy)
            self.placed_positions = _array_snapshot(np.stack(np.meshgrid(gx, gy), axis=-1))
        else:
            if S.shape[:2] != (1, 1):
                raise ValueError("a stamp grid needs grid_x and grid_y")
            self.grid_x = self.grid_y = None
        if extrapolation not in ("raise", "nearest"):
            raise ValueError("extrapolation must be 'raise' or 'nearest', "
                             f"got {extrapolation!r}")
        self.extrapolation = extrapolation
        self.shape = S.shape[2:]
        self.boundary = None
        if extrapolation == "nearest":
            if source_field_bounds is None or not self.is_grid:
                raise ValueError("nearest source-field continuation requires an explicit "
                                 "source_field_bounds and a physical field grid")
            from .preparation import _SourceFieldBoundary
            self.boundary = _SourceFieldBoundary(source_field_bounds, self.shape,
                self.origins, self.oversample)
        elif source_field_bounds is not None:
            raise ValueError("source_field_bounds declares nearest continuation; "
                             "use extrapolation='nearest'")
        self.extrapolated = dict(max_excess_px=0.0, max_weight_fraction=0.0)
        self._metadata_lock = threading.Lock()
        if self.boundary is not None:
            self.extrapolated.update(self.boundary.to_dict())

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_metadata_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._metadata_lock = threading.Lock()

    @property
    def is_grid(self) -> bool:
        return self.grid_x is not None

    def groups(self):
        """[(origin (2,), members [(iy, ix), ...])], fiducials grouped by
        identical origin."""
        out = []
        for iy in range(self.stamps.shape[0]):
            for ix in range(self.stamps.shape[1]):
                o = self.origins[iy, ix]
                for og, mem in out:
                    if og[0] == o[0] and og[1] == o[1]:
                        mem.append((iy, ix))
                        break
                else:
                    out.append((o.copy(), [(iy, ix)]))
        return out

    def _axis_weights(self, g, t, axis_name):
        """Clipped coordinates and the extrapolation record for one axis."""
        lo, hi = g[0], g[-1]
        out = (t < lo) | (t > hi)
        if not np.any(out):
            return t, out, 0.0
        excess = float(max(lo - t.min(), t.max() - hi, 0.0))
        if self.boundary is not None:
            raise ValueError("on-detector source position is outside the physical-profile "
                             "grid; extend its nodes; nearest continuation only applies "
                             "beyond source_field_bounds")
        if self.extrapolation == "raise":
            raise ValueError(
                f"the ePSF grid covers detector {axis_name} in [{lo:g}, {hi:g}], "
                f"but a kernel sample's source position lies {excess:.3g} px "
                f"outside it (at {axis_name} = {t.min() if t.min() < lo else t.max():.3f}): "
                "no silent clamping.  Extend the ePSF grid beyond "
                "the exposure's footprint by the stamp half-width, or pass "
                "extrapolation='nearest' with explicit source_field_bounds "
                "for bounded optical continuation outside the calibrated detector)")
        return np.clip(t, lo, hi), out, excess

    def values(self, members, sx, sy, rows=None, cols=None):
        """Quadrature weights (stamp values, i.e. density x h^2) of the
        samples whose source coordinates are sx (per stamp column) and sy
        (per stamp row): the stamp of a single-stamp model, else sum over
        ``members`` of the bilinear weights of each fiducial at the source
        positions times its stamp.  ``rows`` / ``cols`` (slices)
        restrict the result to a sub-window of the stamp, sx / sy then
        being the source coordinates of that sub-window."""
        rows = slice(None) if rows is None else rows
        cols = slice(None) if cols is None else cols
        if not self.is_grid:
            return self.stamps[0, 0][rows, cols]
        if self.boundary is not None:
            points = np.stack(np.meshgrid(sx, sy), axis=-1)
            source, excess = self.source_coordinates(points)
            return self.source_values(members, source, excess, rows, cols)
        sxc, outx, ex = self._axis_weights(self.grid_x, sx, "x")
        syc, outy, ey = self._axis_weights(self.grid_y, sy, "y")
        val = self._bilinear_sum(members, sxc, syc, rows, cols)
        if ex or ey:
            aff = outy[:, None] | outx[None, :]
            tot = float(np.abs(val).sum())
            frac = float(np.abs(val[aff]).sum()) / tot if tot > 0 else 0.0
            # Diagnostic reductions do not evaluate WCS scratch state.
            with self._metadata_lock:
                rec = self.extrapolated
                rec["max_excess_px"] = max(rec["max_excess_px"], ex, ey)
                rec["max_weight_fraction"] = max(rec["max_weight_fraction"], frac)
        return val

    def source_coordinates(self, points):
        """Physical-field lookup coordinates and bounded continuation distances.

        Only optical-field coordinates are projected. The transported source
        coordinates remain unchanged in the response evaluator.
        """
        if self.boundary is not None:
            _, source, excess = self.boundary.coordinates(points)
            self.boundary.check_grid(source, self.grid_x, self.grid_y)
            source = np.clip(source, [self.grid_x[0], self.grid_y[0]],
                             [self.grid_x[-1], self.grid_y[-1]])
        else:
            geometric = np.asarray(points, float)
            x, _, _ = self._axis_weights(self.grid_x, geometric[..., 0], "x")
            y, _, _ = self._axis_weights(self.grid_y, geometric[..., 1], "y")
            source = np.stack([x, y], axis=-1)
            excess = np.abs(geometric - source)
        return source, excess

    def _bilinear_sum(self, members, x, y, rows, cols):
        """sum over ``members`` (iy, ix) of hat_iy(y_j) hat_ix(x_i) times the
        stamp window of that fiducial, for source coordinates that separate
        into one x per stamp column and one y per stamp row: (y.size, x.size).

        A fiducial's tent weight vanishes outside the two grid cells next to
        it, so along each axis its weights are nonzero on one short run of
        samples only (`_tent_run`), and the fiducial adds to the window
        formed by its two runs and to nothing else.  The sum is that of
        0.7.3 bit for bit, where every fiducial was multiplied over the
        whole stamp window: each product is formed in the same order,
        (hat_y hat_x) times the stamp value, and the fiducials are added in
        the order of ``members``; what is skipped are terms (0 times a
        finite stamp value) = +-0.0, and adding +-0.0 changes no bit of a
        sum that starts at +0.0 (such a sum is never -0.0). The two forms
        therefore give byte-for-byte identical results."""
        along_x = {i: _tent_run(self.grid_x, x, i) for i in {ix for _, ix in members}}
        along_y = {i: _tent_run(self.grid_y, y, i) for i in {iy for iy, _ in members}}
        return self._weighted_stamp(members, along_x, along_y, (y.size, x.size), rows, cols)

    def _weighted_stamp(self, members, along_x, along_y, shape, rows, cols):
        """Sum the products of the two tent weights in fiducial order."""
        val = np.zeros(shape)
        for iy, ix in members:
            (wx, run_x), (wy, run_y) = along_x[ix], along_y[iy]
            if run_x is None or run_y is None:
                continue
            val[run_y, run_x] += (wy[run_y, None] * wx[None, run_x]
                                  * self.stamps[iy, ix][rows, cols][run_y, run_x])
        return val

    def source_values(self, members, source, excess, rows, cols):
        """Evaluate the same physical field using already checked coordinates.

        The coordinates of a stamp window are those of a Cartesian lattice
        whenever the continuation acts on each axis by itself (the bounded
        field's projection does): every row then has the same x and every
        column the same y, and the sum is taken along the two axes
        (`_bilinear_sum`).  That is decided by comparing the values, never
        assumed; any other ``source`` takes the general sum below."""
        axes = _lattice_axes(source)
        if axes is not None:
            val = self._bilinear_sum(members, axes[0], axes[1], rows, cols)
        else:
            val = np.zeros(source.shape[:-1])
            # Each axis weight is shared by every member along the other axis.
            # Preserve multiplication and accumulation order for nonzero members.
            x_weights, y_weights = {}, {}
            for iy, ix in members:
                if ix not in x_weights:
                    wx = _hat(self.grid_x, source[..., 0], ix)
                    x_weights[ix] = (wx, bool(np.any(wx)))
                if iy not in y_weights:
                    wy = _hat(self.grid_y, source[..., 1], iy)
                    y_weights[iy] = (wy, bool(np.any(wy)))
                wx, active_x = x_weights[ix]
                wy, active_y = y_weights[iy]
                if not (active_x and active_y):
                    continue
                weight = wx * wy
                if np.any(weight):
                    val += weight * self.stamps[iy, ix][rows, cols]
        maximum = float(np.max(excess))
        if maximum:
            self._record_excess(val, maximum, np.any(excess > 0, axis=-1))
        return val

    def _record_excess(self, val, maximum, affected):
        """Update the continuation diagnostics of this physical field."""
        total = float(np.abs(val).sum())
        fraction = float(np.abs(val[affected]).sum()) / total if total > 0 else 0.0
        with self._metadata_lock:
            record = self.extrapolated
            record["max_excess_px"] = max(record["max_excess_px"], maximum)
            record["max_weight_fraction"] = max(record["max_weight_fraction"], fraction)

    def support(self, iy, ix):
        """((xlo, xhi), (ylo, yhi)): the source positions where fiducial
        (iy, ix) has a nonzero bilinear weight; unbounded beyond the grid's
        edge nodes, where the extrapolation policy decides (raise, or hold
        the edge value).  A single stamp is supported everywhere."""
        if not self.is_grid:
            return (-np.inf, np.inf), (-np.inf, np.inf)
        out = []
        for g, j in ((self.grid_x, ix), (self.grid_y, iy)):
            lo = -np.inf if j == 0 else float(g[j - 1])
            hi = np.inf if j == g.size - 1 else float(g[j + 1])
            out.append((lo, hi))
        return tuple(out)

    def deltas(self, origin):
        """(dx (nx,), dy (ny,)) stamp offsets delta = pixel - source of
        the lattice with the given origin (detector px)."""
        ny, nx = self.shape
        hx, hy = _sample_steps(self)
        return (np.arange(nx) - origin[0]) * hx, (np.arange(ny) - origin[1]) * hy

    def check_cover(self, U):
        """Check selected receivers or a proposed numerical build envelope.

        The caller excludes invalid measurements before enforcing receiver
        coverage. Shared numerical nodes can still support retained kernels.
        This check never masks source positions inside a retained row's
        full-domain kernel integral.
        """
        if not self.is_grid:
            return
        U = np.asarray(U, float)
        if self.boundary is not None:
            bounds = self.boundary.bounds
            if np.any(U < bounds[:, 0] - 1e-9) or np.any(U > bounds[:, 1] + 1e-9):
                raise ValueError("the exposure contains receiving pixels outside "
                                 "source_field_bounds; optical continuation does not "
                                 "move or create observed detector pixels")
            _, projected, _ = self.boundary.coordinates(U)
            self.boundary.check_grid(projected, self.grid_x, self.grid_y)
            return
        for k, (g, name) in enumerate(((self.grid_x, "x"), (self.grid_y, "y"))):
            lo, hi = float(U[:, k].min()), float(U[:, k].max())
            if lo < g[0] - 1e-9 or hi > g[-1] + 1e-9:
                raise ValueError(
                    f"the ePSF grid covers detector {name} in [{g[0]:g}, "
                    f"{g[-1]:g}] but the selected receiving positions span [{lo:.2f}, "
                    f"{hi:.2f}]: the grid must cover the selected receivers "
                    "and required numerical nodes (no silent clamping); check that "
                    "the grid and the geometry use the same detector frame")

    def representative(self):
        """The central fiducial stamp."""
        iy, ix = self.stamps.shape[0] // 2, self.stamps.shape[1] // 2
        return self.stamps[iy, ix]

    def fiducial_stamps(self):
        """[((iy, ix), stamp)] of every fiducial (the band guards check each)."""
        return [((iy, ix), self.stamps[iy, ix])
                for iy in range(self.stamps.shape[0])
                for ix in range(self.stamps.shape[1])]

    def centres(self):
        """(2,) the exact geometric centre (x, y) of every stamp, 0-based
        (the reference point of the two numbers)."""
        ny, nx = self.shape
        return np.array([(nx - 1) / 2.0, (ny - 1) / 2.0])


class _AnalyticEPSFModel:
    """A real-space analytic ePSF for the transport quadrature (tests
    and toys): values P_u(delta) on a square grid of half-width
    ``radius`` and spacing ``step`` detector px.  Unlike a stamp (which IS
    the ePSF model), this sampling is a discretization of the user's
    ePSF: exact for band-limited profiles sampled finely enough, and
    stated as such."""

    extrapolation = "none"

    def __init__(self, epsf, radius, step, *, varying):
        if radius is None or not float(radius) > 0:
            raise ValueError("a real-space ePSF needs epsf_radius > 0 "
                             "(detector px)")
        self.epsf = epsf
        self.step = float(step)
        self.oversample = 1.0 / self.step
        n = int(np.ceil(float(radius) / self.step))
        self.n = n
        self.shape = (2 * n + 1, 2 * n + 1)
        self.varying = bool(varying)
        self.is_grid = False
        self.extrapolated = dict(max_excess_px=0.0, max_weight_fraction=0.0)
        d = (np.arange(2 * n + 1) - n) * self.step
        DX, DY = np.meshgrid(d, d)
        self._D = np.stack([DX.ravel(), DY.ravel()], axis=1)
        if not self.varying:
            v = np.asarray(epsf(self._D), float).reshape(self.shape)
            if not np.all(np.isfinite(v)):
                raise ValueError("the ePSF returned non-finite values")
            self._stamp = v * self.step ** 2

    def groups(self):
        return [(np.array([float(self.n), float(self.n)]), None)]

    def support(self, iy, ix):
        return (-np.inf, np.inf), (-np.inf, np.inf)

    def values(self, members, sx, sy, rows=None, cols=None):
        rows = slice(None) if rows is None else rows
        cols = slice(None) if cols is None else cols
        if not self.varying:
            return self._stamp[rows, cols]
        D = self._D.reshape(self.shape + (2,))[rows, cols].reshape(-1, 2)
        SX, SY = np.meshgrid(sx, sy)
        U = np.stack([SX.ravel(), SY.ravel()], axis=1)
        v = np.asarray(self.epsf(U, D), float).reshape(SX.shape)
        return v * self.step ** 2

    def deltas(self, origin):
        d = (np.arange(2 * self.n + 1) - origin[0]) * self.step
        return d, d.copy()

    def check_cover(self, U):
        return

    def representative(self, u=None):
        if not self.varying:
            return self._stamp
        u = np.zeros(2) if u is None else np.asarray(u, float)
        dx, dy = self.deltas(np.array([self.n, self.n], float))
        return self.values(None, u[0] - dx, u[1] - dy)

    def fiducial_stamps(self):
        """[((0, 0), the sampled kernel)]: an analytic kernel has one stamp
        (a varying kernel is sampled at the detector origin)."""
        return [((0, 0), self.representative())]


# ------------------------------------------------------ transfer classes
def _frequency_key(nu):
    """Represent a Cartesian grid by its axes only when every bit agrees."""
    side = int(np.sqrt(len(nu)))
    if side and nu.shape == (side * side, 2) and nu.dtype == np.float64:
        # View float64 as uint64 bit patterns so -0.0/+0.0 and NaN payloads
        # are keyed by exact bitwise equality rather than float equality.
        bits = nu.view(np.uint64).reshape(side, side, 2)
        x, y = bits[0, :, 0], bits[:, 0, 1]
        if np.all(bits[..., 0] == x) and np.all(bits[..., 1] == y[:, None]):
            return x.tobytes(), y.tobytes()
    return nu.tobytes()


class _ExactTransport:
    """Mixin: kernel samples, exact expansion (cached), band guards and
    validation of the already prepared reference convention."""

    _model = None
    mapping = None
    psf_gauge = None

    def _init_state(self):
        self.rank_ = None                        # set by the last expansion
        self.truncation_ = None                  # s_R / s_0 discarded ratio
        self.interpolation_error_ = None         # mid-cell representation error
        self.record_ = None                      # the last expansion's record
        self._cache = weakref.WeakKeyDictionary()
        self._checks = {}
        self._band_positions = None              # func(x, nu) positions of the band guard
        # 'cpu' | 'gpu' | 'auto': the device the node evaluation's
        # type-1 NUFFTs (`nufft.type1_sum`) run on.  The default is the
        # host; the workflow sets it from its gpu switch
        # (`workflow._psf_transfer`).
        self.nufft_device = "cpu"

    @property
    def is_array_based(self) -> bool:
        """True when the transfer is built from a PSF ARRAY (a stamp or a
        grid of stamps): its type must be declared."""
        return isinstance(self._model, _StampModel)

    def _init_gauge(self, psf_gauge):
        """Declare the reference already embodied by the centered psi array."""
        self.psf_gauge = _check_psf_gauge(psf_gauge, required=True,
                                          what=type(self).__name__)

    def _validate_reference(self, wcs_position_type):
        """Validate alignment without changing arrays, origins, or geometry."""
        if not self.is_array_based:
            return self, _analytic_record(wcs_position_type, self.psf_gauge)
        wcs = normalize_wcs_position_type(wcs_position_type,
                                          what="the geometry's WCS position type")
        if self.psf_gauge != wcs:
            raise ValueError(
                f"the PSF arrays are anchored at the {self.psf_gauge!r} landing point, but "
                f"the geometry's WCS position type is {wcs!r}; reconstruct the reference "
                "chief-ray projection first (undula.io.level2.reference_chief_ray_geometry); "
                "the core does not apply origin corrections")
        record = dict(action="validated", psf_gauge=self.psf_gauge, wcs_position_type=wcs,
                      reference="array centre", array_recentered_downstream=False)
        return self, record

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_cache"] = None
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._cache = weakref.WeakKeyDictionary()
        if "nufft_device" not in d:
            self.nufft_device = "cpu"

    @property
    def has_epsf(self) -> bool:
        """True when the transfer carries a real-space model (a stamp, a
        stamp grid, or an analytic ePSF) for the exact transport."""
        return self._model is not None

    @property
    def has_kernel(self):
        raise AttributeError(f"{type(self).__name__}.has_kernel was renamed to has_epsf")

    @property
    def sample_spacing(self):
        """Actual detector-axis fine-grid steps (x, y), in native pixels."""
        if self._model is None:
            raise AttributeError("a frequency-only transfer has no sampled real-space ePSF")
        return tuple(_sample_steps(self._model))

    @property
    def kernel_samples(self):
        raise AttributeError(f"{type(self).__name__}.kernel_samples was renamed to epsf_samples")

    def epsf_samples(self, u):
        r"""The sampled profile needed for full-map quadrature at receiver u:
        ``(deltas (K, 2), values (K,), cell_area)`` with deltas = pixel
        centre - source position (detector px), values = P_{u - delta}
        (delta) (native-pixel-integrated profile values before the receiving
        divisor; for a grid, interpolated at each sample's source position)
        and cell_area = hx * hy. With the geometry's mapping Gamma and
        j = |det D Gamma|,
        W(nu) = cell_area sum_k values_k j(u - delta_k) / Omega_geo,i
        exp(2 pi i nu . (Gamma(u - delta_k) - Gamma(u))). Here Omega_geo,i is
        the geometric solid angle of the fixed receiving pixel (steradians
        on a real WCS). A synthetic geometry without a sky sets
        Omega_geo,i = j(u). The returned values have not yet been divided by
        it.

        Paper
        -----
        Sec. 5.1 (sec:workform), Computable Responses.
          u            the detector-coordinate centre \bm u_i of a pixel (or build
                       node), \bm x_i = \Gamma_a(\bm u_i)   Sec. 5.1 (sec:workform)
          returns      offsets, integrated-profile values and fine-cell area, which
                       form \kappa_i after the fixed receiving divisor is applied;
                       full-map quadrature then evaluates W_{i\alpha}
                       Eq. 2 (eq:detector-sample), Eq. 4 (eq:kernel-transport)
        """
        if self._model is None:
            raise NotImplementedError(
                f"{type(self).__name__} built from a detector-frequency "
                "callable alone has no real-space ePSF; pass epsf= (or "
                "use a stamp-based transfer) for the exact transport")
        m = self._model
        u = np.asarray(u, float).ravel()
        cell_area = float(np.prod(_sample_steps(m)))
        D, V = [], []
        for origin, members in m.groups():
            dx, dy = m.deltas(origin)
            vals = m.values(members, u[0] - dx, u[1] - dy)
            DX, DY = np.meshgrid(dx, dy)
            D.append(np.stack([DX.ravel(), DY.ravel()], axis=1))
            V.append(np.asarray(vals, float).ravel() / cell_area)
        return np.concatenate(D), np.concatenate(V), cell_area

    def uses_exact(self, geometry) -> bool:
        """Whether the operator evaluates this transfer on ``geometry`` by
        the exact transport (a model-based varying transfer always; any
        transfer on a non-affine geometry)."""
        raise NotImplementedError

    def _expansion_key(self, L, shape, frequencies, band, geometry):
        """Identity of the response on this mode set and these receiving rows."""
        return (float(L), shape, frequencies, band, id(getattr(geometry, "mapping", None)),
                id(self.mapping), id(getattr(geometry, "_geometric_solid_angle", None)),
                self.rank, float(self.tol), int(self.grid), int(self.thin_at),
                self.nufft_device, geometry.receiver_mask.tobytes())

    def _has_cached_expansion(self, modes, geometry, *, frequencies=None, band=None) -> bool:
        """Whether this transfer already caches an exact expansion for ``(modes, geometry)``
        without an instance-level ``expansion`` override or mismatched mapping."""
        if ("expansion" in vars(self)
                or not self.uses_exact(geometry)
                or (self.mapping is not None and self.mapping is not geometry.mapping)):
            return False
        if frequencies is None:
            axis = (np.arange(-modes.kmax, modes.kmax + 1) / modes.L).tobytes()
            frequencies = (axis, axis)
        if band is None:
            band = modes.band.tobytes()
        key = self._expansion_key(modes.L, (modes.side ** 2, 2), frequencies, band, geometry)
        return key in self._cache.get(geometry, {})

    def expansion(self, L, nu_flat, geometry, band=None):
        r"""Exact node evaluation + SVD compression of the profile factor
        on ``geometry`` (cached per geometry object).  Returns ``(basis,
        field, record)``: basis (R, Nmode) script-W rows, field the
        bilinear coefficient field over DETECTOR positions, record the
        build diagnostics.  Raises for a func-only transfer.

        Paper
        -----
        Sec. 5.1 (sec:workform), Computable Responses.
          L, nu_flat, band
                       the tile side L and the retained frequencies \bm\nu_\alpha of
                       \mathcal F_L   Eq. 9 (eq:modelist)
          geometry     \bm x_i = \Gamma_a(\bm u_i) and the map \Gamma_a through which
                       every kernel sample is transported
                       Eq. 1 (eq:detector-to-shared), Eq. 4 (eq:kernel-transport)
          returns      basis \mathcal W^{(a)}_{r\alpha} (rows r = 1..r_{W,a}) and field
                       z_i{}^r (bilinear between the build nodes, of the detector
                       position), W_{i\alpha} being exact at the nodes
                       Eq. 108 (eq:static-centered-transfer),
                       Eq. 109 (eq:static-transfer-compression)
        Formula, Eq. 109 (eq:static-transfer-compression):
          W_{i\alpha} \simeq z_i{}^r\,\mathcal W^{(a)}_{r\alpha},  r = 1, \ldots, r_{W,a}
        Beyond the paper: the record (rank, first discarded singular-value ratio,
          interpolation error at cell centres, NUFFT accuracy of the node
          evaluation); numerical settings Sec. 5.1 (sec:workform) does not fix: the
          node evaluation's NUFFT tolerance ``TRANSFER_NUFFT_EPS`` and, for a map
          without an analytic derivative, the area factor |\det D\Gamma_a| of
          Eq. 3 (eq:scene-transport) by fourth-order central differences of the exact
          map; the rank is capped at ``MAX_PSF_TRANSPORT_RANK`` = 8:
          an explicit rank above it raises, and with ``rank=None``
          the cap can leave the tolerance unmet (warned by `_check_representation`).
        """
        if self._model is None:
            raise ValueError(
                f"{type(self).__name__} has no real-space ePSF, so it cannot "
                "be transported through a non-affine detector-to-plane map "
                "(Eq. 'kernel-transport' is a change of coordinates of the "
                "kernel itself), or onto a geometry with an explicit geometric "
                "solid angle (every real-WCS geometry).  Pass epsf= (a "
                "real-space ePSF) or use a "
                "stamp-based transfer (undula.io.epsf_transfer / "
                "gridded_epsf_transfer); a tile-centre Jacobian is never used "
                "in its place")
        mapping, all_receivers = _transport_frame(self, geometry)
        active = geometry.receiver_mask
        U = all_receivers[active]
        nu = np.asarray(nu_flat, float)
        if not len(U):
            # No measurement rows: no kernel/transport evaluation is needed.
            # Two harmless numerical labels keep the persistent field format.
            basis = np.zeros((1, len(nu)), dtype=np.complex128)
            field = _BilinearField([0., 1.], [0., 1.], np.zeros((2, 2, 1), complex))
            field.frame = "detector"
            rec = dict(path="empty receiving rows", frame="detector", rank=1,
                       truncation=0., interpolation_error=0., tolerance=float(self.tol),
                       interpolation_within_tolerance=True, seconds=0.,
                       receiving_rows=0, reporting_rows=int(geometry.nsamp),
                       build_envelope="none")
            self.rank_, self.truncation_, self.interpolation_error_ = 1, 0., 0.
            self.record_ = rec
            return basis, field, rec
        bnd = None if band is None else np.asarray(band, bool).ravel()
        key = self._expansion_key(L, nu.shape, _frequency_key(nu),
                                  None if bnd is None else bnd.tobytes(), geometry)
        try:
            per = self._cache.setdefault(geometry, {})
        except TypeError:               # geometry not weak-referenceable
            per = {}
        if key in per:
            basis, field, rec = per[key]
        else:
            self._model.check_cover(U)
            # Preserve the established numerical interpolation mesh when its
            # envelope is supported, even if some measurements are excluded.
            # These are shared quadrature/interpolation nodes, not extra data
            # rows. Unsupported padding must not enlarge the build envelope.
            build_positions = U
            envelope = "active receiving bounds"
            if not np.all(active):
                try:
                    self._model.check_cover(all_receivers)
                except ValueError:
                    pass
                else:
                    build_positions = all_receivers
                    envelope = "supported reporting bounds"
            basis, field, rec = _exact_expansion(
                self._model, mapping, build_positions, L, nu, bnd,
                geometric_solid_angle=geometry.geometric_solid_angle,
                rank=self.rank, tol=self.tol,
                grid=self.grid, thin_at=self.thin_at,
                device=self.nufft_device)
            rec = dict(rec, receiving_rows=int(np.count_nonzero(active)),
                       reporting_rows=int(geometry.nsamp), build_envelope=envelope)
            basis.setflags(write=False)
            per[key] = (basis, field, rec)
        self.rank_ = rec["rank"]
        self.truncation_ = rec["truncation"]
        self.interpolation_error_ = rec["interpolation_error"]
        self.record_ = rec
        return basis, field, rec

    def detector_positions(self, geometry):
        """Detector positions of the geometry's pixels in the frame of the
        transport (the geometry's own, or the transfer's mapping)."""
        return _transport_frame(self, geometry)[1]

    def band_checks(self, cutoff, jacobian):
        r"""The band guards of this transfer (cached per cutoff and Jacobian;
        warnings are logged once): `band_checks` of its real-space model
        (a stamp, a grid of stamps, an analytic kernel), or, for a transfer
        given only as a function, the out-of-band guard of
        `_function_band_checks`.

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          cutoff       \nu_c   Eq. 9 (eq:modelist)
          returns      the fraction of the transfer's power beyond \nu_c, which vanishes
                       when \nu_c bounds the Fourier support of the transported kernel,
                       as Sec. 2.2 (sec:finite-scene) chooses it
        Beyond the paper: the thresholds ``OUT_OF_BAND_TOL`` and ``BAND_LIMIT_TOL``,
          and the stamp's oversampling condition os > nu_opt + nu_c ||J|| (its sums
          are the kernel's transform only then); ``jacobian`` is the tile-centre
          linear part of the map, used by these diagnostics only.
        """
        J = np.asarray(jacobian, float)
        key = (float(cutoff), tuple(np.round(J.ravel(), 12)))
        if key not in self._checks:
            if self._model is not None:
                self._checks[key] = band_checks(self._model, cutoff, J,
                                                label=type(self).__name__)
            elif getattr(self, "func", None) is not None:
                self._checks[key] = _function_band_checks(
                    self._band_evaluators(), cutoff, J, label=type(self).__name__)
            else:
                return None
        return self._checks[key]

    def _band_evaluators(self):
        """[(label, f)] with f(mu (K, 2)) -> the transfer at detector
        frequencies mu: one for a constant function transfer."""
        return [("constant", self.func)]


class ConstantTransfer(_ExactTransport):
    r"""One exposure-wide response transfer.

    Parameters
    ----------
    func : callable, optional
        ``func(nu_xy)`` returns a complex transfer of shape (Nmode,) at
        detector frequencies (Nmode, 2) in cycles per native pixel. On an
        affine geometry without a distinct receiving-area divisor the
        rank-1 path evaluates ``nu_plane @ J`` on one grid.
    epsf, epsf_radius, epsf_step : optional
        Integrated profile ``epsf(delta) -> (K,)`` at offsets delta = pixel
        centre - source, shape (K, 2). Exact transport samples a square
        grid of half-width ``epsf_radius`` (positive finite radius required
        whenever ``epsf`` is supplied) and spacing ``epsf_step`` in detector
        pixels. Choose adequate support and quadrature. Non-affine geometry
        or an explicit geometric solid angle requires this profile.
    psf_gauge : optional
        Analytic transfers have no array to place. The "analytic" record
        stores any declaration as ``declared_psf_gauge``. A declaration must
        match the WCS type when both are given. `EPSFTransfer` requires it.
    rank, tol, grid, thin_at : optional
        SVD compression controls for exact transport, as in `VaryingTransfer`.

    Notes
    -----
    **Fourier sign convention.** For the recentered detector-frame profile
    k(w) = ePSF(-w), use

        P(mu) = integral k(w) e^{+2 pi i mu . w} d^2w,
        W(nu) = P(J^T nu).

    This is the negative-sign Fourier transform of the ePSF itself. In
    Eq. "static-centered-transfer" the affine transport's |det J| cancels
    the surface-brightness divisor when both use the same plane area.
    `undula.io.epsf_transfer` implements this convention. Check parity with
    the direct Fourier sum for an asymmetric stamp.

    Supply ``func``, or ``epsf`` together with a positive ``epsf_radius``.
    For a function alone, `band_checks` evaluates the function itself. Keep
    callable and mapping state fixed. Rebuild the transfer, geometry and
    operators after model or calibration changes.

    Paper
    -----
    Sec. 5.1 (sec:workform), Computable Responses.
      self         the centered transfer function W_{i\alpha} (the profile factor of
                   Eq. 108 (eq:static-centered-transfer)) of a kernel the same for
                   every pixel; science pixels: Eq. 110 (eq:science-centered-transfer)
      func         the transform of the recentred detector-frame kernel; on an affine
                   map W_{i\alpha} = func(J^T\bm\nu_\alpha) for every pixel
      epsf         the integrated physical profile before the fixed receiving divisor,
                   sampled on a grid (``epsf_radius``, ``epsf_step``) to construct
                   the effective kernel \kappa_i and evaluate its transport
                   Eq. 2 (eq:detector-sample), Eq. 4 (eq:kernel-transport)
      rank, tol, grid, thin_at
                   r_{W,a}, the tolerance that sets it, the modest grid of tile
                   positions and the two-stage build, on a non-affine map
                   Eq. 109 (eq:static-transfer-compression)
    Formula, Eq. 108 (eq:static-centered-transfer) (second line):
      W_{i\alpha} := \int_{\Omega-\bm x_i} K_i(\bm x_i+\bm s)
                     \exp(2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm s)\,\mathrm d^2s
    Beyond the paper: ``psf_gauge`` (a function or an analytic kernel
      carries no array, so its record says "analytic"); the band guard
      (`band_checks`).
    """

    def __init__(self, func=None, *, epsf=None, epsf_radius=None,
                 epsf_step=0.125,
                 psf_gauge=None, rank=None, tol=1e-4, grid=12, thin_at=8000,
                 **kwargs):
        for old, new in (("kernel", "epsf"),
                         ("kernel_radius", "epsf_radius"),
                         ("kernel_step", "epsf_step")):
            if old in kwargs:
                raise TypeError(
                    f"ConstantTransfer({old}=...) was renamed to ConstantTransfer({new}=...)"
                )
        if kwargs:
            bad = next(iter(kwargs))
            raise TypeError(
                f"ConstantTransfer.__init__() got an unexpected keyword argument {bad!r}"
            )
        self.func = func
        self.psf_gauge = _check_psf_gauge(psf_gauge, required=False)
        self.rank, self.tol = rank, float(tol)
        self.grid, self.thin_at = int(grid), int(thin_at)
        self._init_state()
        if epsf is not None:
            self._model = _AnalyticEPSFModel(epsf, epsf_radius, epsf_step,
                                             varying=False)
        if func is None and self._model is None:
            raise ValueError("ConstantTransfer needs func or epsf")

    def __call__(self, nu_xy):
        if self.func is None:
            raise TypeError("this ConstantTransfer has no detector-frequency "
                            "callable; the operator evaluates it from its "
                            "kernel (affine: its stamp DFT)")
        return self.func(nu_xy)

    def uses_exact(self, geometry) -> bool:
        return not geometry.is_affine or geometry.has_geometric_solid_angle

    def affine_transfer(self, nu_det, geometry):
        r"""P on the affine rank-1 path: ``func(nu_det)`` when a callable is
        given (the direct callable path), else the DFT of the kernel's
        stamp.

        Paper
        -----
        Sec. 5.1 (sec:workform), Computable Responses.
          nu_det       J^T\bm\nu_\alpha, the retained frequencies in cycles per detector
                       pixel   Eq. 9 (eq:modelist)
          geometry     the affine map \Gamma_a
                       Eq. 1 (eq:detector-to-shared)
          returns      W_{i\alpha} on an affine map, the same for every pixel (the rank-1
                       case r_{W,a} = 1, z_i{}^1 = 1)   Eq. 108 (eq:static-centered-transfer)
        """
        if self.func is not None:
            return self.func(nu_det)
        m = self._model
        n = np.array([m.n, m.n], float)
        dft = _stamp_dft(m.representative(), m.oversample, n)
        return dft(np.atleast_2d(np.asarray(nu_det, float)))


class EPSFTransfer(ConstantTransfer):
    r"""One integrated, chief-ray anchored physical response e_r.

    ``stamp`` stores fine-grid response values times cell area hx*hy; pixel
    integration is complete. Its exact geometric array centre represents the
    physical chief ray and must agree with the corrected geometry. ``center``
    can restate that exact centre but cannot move it. No finite sum is
    normalized, and signed samples are preserved.

    ``oversample`` is a scalar or an actual (x,y) pair. Non-affine and
    separately calibrated-area geometries use exact kernel
    transport. ``rank``, ``tol``, ``grid`` and ``thin_at`` control its numerical
    representation, not physical origin placement.

    Paper: Section 2 assumes a known kappa_i and geometry; Section 5.1
    factorizes its transported response into the centered profile factor
    W_i(nu) and the sample-position phase. This constructor supplies the
    physical e_r from which that kernel representation is built.
    """

    def __init__(self, stamp, oversample, center=None, *,
                 psf_gauge=None, rank=None, tol=1e-4, grid=12, thin_at=8000):
        st = _array_snapshot(stamp)
        if st.ndim != 2:
            raise ValueError(f"ePSF stamp must be 2-d, got shape {st.shape}")
        if not np.all(np.isfinite(st)):
            raise ValueError("the ePSF stamp contains non-finite values (NaN "
                             "or inf): a NaN would propagate silently into "
                             "every transfer; clean the stamp first")
        _check_psf_gauge(psf_gauge, required=True, what="EPSFTransfer")
        dft = _stamp_dft(st, oversample, center)

        def transfer(nu_xy):
            return dft(np.atleast_2d(np.asarray(nu_xy, float)))

        super().__init__(transfer, rank=rank, tol=tol,
                         grid=grid, thin_at=thin_at)
        ny, nx = st.shape
        centre = np.array([(nx - 1) / 2.0, (ny - 1) / 2.0])
        origin = (centre.copy() if center is None
                  else np.array([float(center[0]), float(center[1])]))
        self.stamp = st
        self.center = _array_snapshot(origin)
        self._model = _StampModel(st, oversample, origin)
        self.oversample = self._model.oversample
        self._init_gauge(psf_gauge)



class VaryingTransfer(_ExactTransport):
    r"""Spatially varying pixel-response transfer via low-rank SVD (Sec. 5.1).

    Compresses the centered transfer function ``W_i(nu)`` into a separable
    expansion (Eq. "static-transfer-compression"). Construction inputs define
    a fixed model: rebuild the transfer, geometry, and response operators if
    the underlying callable or calibration changes.

    Parameters
    ----------
    func : callable or None, optional
        Affine-only callable ``func(x, nu_xy) -> (Nmode,)`` evaluated at tile
        position ``x`` and detector frequencies ``nu_xy = nu_plane @ J``
        (cycles per native pixel). Function-only transfers still run
        `band_checks` at the build-grid corners and center.
    rank : int or None, default None
        Fixed expansion rank ``r_{W,a}``, or ``None`` to choose from ``tol``.
        Capped at ``MAX_PSF_TRANSPORT_RANK = 8`` (higher explicit values raise;
        with ``rank=None``, hitting the cap warns if tolerance is unmet).
    tol : float, default 1e-4
        Relative singular-value cutoff retaining spatial modes with
        ``s_r / s_0 > tol`` (sets ``truncation_`` and checked against cell-center
        ``interpolation_error_`` after ``expand``).
    grid : int, default 12
        Side of the build grid of sampled positions (paper demonstrations in
        Sec. 7.2 (sec:roman-example) and Sec. 8.2 (sec:jwst-results) use 17).
    thin_at : int, default 8000
        Mode-count threshold above which a two-stage interpolative build runs:
        SVD on a point-symmetric thinned mode subset (closed under
        ``nu -> -nu`` to preserve Hermitian symmetry), followed by full-mode
        evaluations at ``R`` volume-pivoted positions.
    epsf : callable or None, optional
        Real-space ePSF ``epsf(u_src, delta) -> (K,)`` (density per detector
        pixel squared); when supplied, always uses exact full-map transport.
    epsf_radius : float or None, optional
        Positive sampling radius required when ``epsf`` is supplied.
    epsf_step : float, default 0.125
        Sampling step in detector pixels for ``epsf``.
    psf_gauge : str or None, optional
        Optional for callable/analytic kernels (recorded as ``'analytic'``);
        required for array-based `GriddedEPSFTransfer`.

    Paper
    -----
    Sec. 5.1 (sec:workform), Computable Responses.
      self         the centered transfer function W_{i\alpha} (the profile factor of
                   Eq. 108 (eq:static-centered-transfer)), varying from pixel to pixel,
                   compressed by Eq. 109 (eq:static-transfer-compression); science
                   pixels: Eq. 110 (eq:science-centered-transfer),
                   Eq. 111 (eq:science-transfer-compression)
      func         W_{i\alpha} at the plane position of a pixel, as a function of the
                   detector frequency J^T\bm\nu_\alpha (affine maps only)
      epsf         the integrated profile at source position ``u_src``; its values at
                   fixed receivers, divided by their receiving factors, define
                   \kappa_i. Sampled on a grid (``epsf_radius``, ``epsf_step``)
                   for transport   Eq. 2 (eq:detector-sample), Eq. 4 (eq:kernel-transport)
      rank         r_{W,a} (science: r_{W,b})   Eq. 109 (eq:static-transfer-compression)
      tol          the tolerance the rank is chosen to meet: the singular values at
                   the build nodes above tol times the largest   Sec. 5.1 (sec:workform)
      grid         the side of the modest grid of tile positions at which W_{i\alpha}
                   is evaluated (the build nodes: on the stamp's detector lattice over
                   the exposure's detector box, z_i{}^r bilinear in detector
                   coordinates; plane positions on the func path)
                   Sec. 5.1 (sec:workform)
      thin_at      the mode count above which the footnote's two-stage build applies
                   (the subspace from a subset of Fourier modes, then full
                   evaluations at a few selected positions)   Sec. 5.1 (sec:workform)
      expand       the basis \mathcal W^{(a)}_{r\alpha} and the coefficients z_i{}^r
                   Eq. 109 (eq:static-transfer-compression)
    Formula, Eq. 109 (eq:static-transfer-compression):
      W_{i\alpha} \simeq z_i{}^r\,\mathcal W^{(a)}_{r\alpha},  r = 1, \ldots, r_{W,a}
    Beyond the paper: ``truncation_`` (the first discarded singular-value ratio) and
      ``interpolation_error_`` (the representation error at cell centres, warned
      about when it misses ``tol``); ``psf_gauge``; the band guard
      (`band_checks`); the rank is capped at ``MAX_PSF_TRANSPORT_RANK`` = 8:
      an explicit rank above it raises, and with ``rank=None`` the cap can
      leave the tolerance unmet (warned by `_check_representation`).
    """

    def __init__(self, func=None, rank=None, tol=1e-4, grid=12, thin_at=8000,
                 *, epsf=None, epsf_radius=None, epsf_step=0.125,
                 psf_gauge=None, **kwargs):
        for old, new in (("kernel", "epsf"),
                         ("kernel_radius", "epsf_radius"),
                         ("kernel_step", "epsf_step")):
            if old in kwargs:
                raise TypeError(
                    f"VaryingTransfer({old}=...) was renamed to VaryingTransfer({new}=...)"
                )
        if kwargs:
            bad = next(iter(kwargs))
            raise TypeError(
                f"VaryingTransfer.__init__() got an unexpected keyword argument {bad!r}"
            )
        self.func = func
        self.rank = _check_rank(rank)
        self.tol = float(tol)
        self.grid = int(grid)
        self.thin_at = int(thin_at)
        self.psf_gauge = _check_psf_gauge(psf_gauge, required=False)
        self._init_state()
        if epsf is not None:
            self._model = _AnalyticEPSFModel(epsf, epsf_radius, epsf_step,
                                             varying=True)

    def _band_evaluators(self):
        """[(position, f)]: the function at the corners and the centre of
        the plane build grid of the last expansion (the tile origin before
        any expansion)."""
        pos = self._band_positions
        if pos is None:
            pos = np.zeros((1, 2))
        return [(tuple(float(t) for t in x),
                 (lambda mu, x=np.asarray(x, float): self.func(x, mu))) for x in pos]

    def uses_exact(self, geometry) -> bool:
        return (self._model is not None or not geometry.is_affine
                or geometry.has_geometric_solid_angle)

    def expand(self, L, nu_flat, jacobian, band=None, extent=None):
        r"""Build the expansion for one solver instance.

        Returns ``(basis, field)``: basis is (R, Nmode) (rows are the
        paper's script-W basis vectors calW_r on the flattened mode
        list), field maps sample positions (Ns, 2) -> (Ns, R)
        coefficient values z_i^r (Eq. "static-transfer-compression";
        z carries the singular values, the basis rows are the
        unit-norm right singular vectors in the single-stage build; the
        two-stage build extends them to the full mode list by least
        squares, so they are not unit norm there).  ``band``: optional
        boolean mask on the mode list; out-of-band basis entries are
        zero and the transfer is never evaluated there.

        ``jacobian`` is either an ``ExposureGeometry`` -- then a
        model-based transfer, or any transfer on a non-affine geometry, is
        built by the exact transport and ``field`` takes DETECTOR
        positions (the geometry's ``detector_positions``) -- or, for the
        affine callable path on an affine geometry, its 2 x 2 Jacobian, with
        ``extent`` = optional ((xmin, xmax), (ymin, ymax)) PLANE build-grid
        range (rotated exposures place samples outside the [0, L] tile
        box, so the solvers pass the sample bounding box) and ``field``
        taking plane positions.

        Paper
        -----
        Sec. 5.1 (sec:workform), Computable Responses.
          L, nu_flat, band
                       the tile side L and the retained frequencies \bm\nu_\alpha of
                       \mathcal F_L   Eq. 9 (eq:modelist)
          jacobian     the exposure's geometry (\bm x_i = \Gamma_a(\bm u_i) and the map
                       \Gamma_a), or on the func path the constant D\Gamma_a of an
                       affine map   Eq. 1 (eq:detector-to-shared)
          extent       the span of the modest grid of tile positions (func path)
                       Sec. 5.1 (sec:workform)
          returns      basis \mathcal W^{(a)}_{r\alpha} and field z_i{}^r (bilinear
                       between the build nodes)   Eq. 109 (eq:static-transfer-compression),
                       Eq. 111 (eq:science-transfer-compression)
        Formula, Eq. 109 (eq:static-transfer-compression):
          W_{i\alpha} \simeq z_i{}^r\,\mathcal W^{(a)}_{r\alpha},  r = 1, \ldots, r_{W,a}
        """
        from .geometry import ExposureGeometry

        if isinstance(jacobian, ExposureGeometry):
            geometry = jacobian
            if self.uses_exact(geometry):
                basis, field, _ = self.expansion(L, nu_flat, geometry, band=band)
                return basis, field
            if extent is None:
                pos = geometry.positions
                extent = ((pos[:, 0].min(), pos[:, 0].max()),
                          (pos[:, 1].min(), pos[:, 1].max()))
            jacobian = geometry.jacobian
        elif self._model is not None:
            raise TypeError("a sampled VaryingTransfer.expand needs ExposureGeometry; "
                            "the deprecated Jacobian-only sampled path was removed")
        if self.func is None:
            raise TypeError("this VaryingTransfer has neither func nor epsf")
        return self._expand_legacy(L, nu_flat, jacobian, band, extent)

    def _expand_legacy(self, L, nu_flat, jacobian, band, extent):
        """The affine callable build (func at nu @ J, plane build grid),
        exact on an affine geometry, plus the mid-cell interpolation-error
        estimate."""
        NB = self.grid
        if extent is None:
            gx = gy = np.linspace(0.0, float(L), NB)
        else:
            (x0, x1), (y0, y1) = extent
            gx = np.linspace(float(x0), float(x1), NB)
            gy = np.linspace(float(y0), float(y1), NB)
        XB = np.stack(np.meshgrid(gx, gy, indexing="ij"),
                      axis=-1).reshape(-1, 2)
        # the positions the function's band guard evaluates
        self._band_positions = np.array([[gx[0], gy[0]], [gx[-1], gy[0]], [gx[0], gy[-1]],
                                         [gx[-1], gy[-1]],
                                         [0.5 * (gx[0] + gx[-1]), 0.5 * (gy[0] + gy[-1])]])
        nu_all = np.asarray(nu_flat)
        sel_band = (np.ones(nu_all.shape[0], bool) if band is None
                    else np.asarray(band, bool))
        nu_det = nu_all[sel_band] @ np.asarray(jacobian)
        n_mode = nu_det.shape[0]
        thin = max(1, int(np.ceil(n_mode / self.thin_at)))
        # stage 1: thinned sampling -> SVD -> rank + coefficient fields.  The
        # subset is closed under j -> n_mode - 1 - j, i.e. nu -> -nu on the
        # point-symmetric mode list, so a real kernel's samples come in
        # conjugate pairs and the SVD keeps W(-nu) = conj W(nu)
        sub = np.arange(0, n_mode, thin)
        sub = np.union1d(sub, n_mode - 1 - sub)
        WB = np.stack([np.asarray(self.func(x, nu_det[sub])) for x in XB])
        U, S, Vh = np.linalg.svd(WB, full_matrices=False)
        if self.rank is None:
            R = min(max(1, int(np.sum(S > self.tol * S[0]))), MAX_PSF_TRANSPORT_RANK)
        else:
            R = min(int(_check_rank(self.rank)), S.size)
        self.rank_ = R
        self.truncation_ = float(S[R] / S[0]) if R < S.size else 0.0
        logger.debug("varying-transfer expansion: rank %d (of %d), thin %d",
                     R, S.size, thin)
        coef = U[:, :R] * S[:R]                            # (NB^2, R)
        if thin == 1:
            basis_band = Vh[:R]
        else:
            # stage 2: full-resolution basis from R exact evaluations at
            # volume-pivoted positions (interpolative reconstruction; the
            # pivots of the rank-R block stop at R, so the solve is square)
            rows = _pivot_rows(U[:, :R], min(R + 2, NB * NB))
            Wsel = np.stack([np.asarray(self.func(XB[i], nu_det))
                             for i in rows])
            basis_band, *_ = np.linalg.lstsq(coef[rows], Wsel, rcond=None)
        if band is None:
            basis = basis_band
        else:
            basis = np.zeros((R, nu_all.shape[0]), dtype=basis_band.dtype)
            basis[:, sel_band] = basis_band
        field = _BilinearField(gx, gy, coef.reshape(NB, NB, R))
        # the representation error at cell centres, beside truncation_
        mids = _mid_points(gx, gy)
        if mids.shape[0]:
            W_mid = np.stack([np.asarray(self.func(x, nu_det[sub])) for x in mids])
            W_rep = np.asarray(field(mids)) @ basis_band[:, sub]
            scale = float(np.abs(W_mid).max())
            self.interpolation_error_ = (float(np.abs(W_mid - W_rep).max()) / scale
                                         if scale > 0 else 0.0)
        else:
            self.interpolation_error_ = 0.0
        self.record_ = dict(path="legacy-expansion", frame="plane",
                            rank=R, truncation=self.truncation_,
                            interpolation_error=self.interpolation_error_,
                            tolerance=float(self.tol),
                            interpolation_within_tolerance=bool(
                                self.interpolation_error_ <= self.tol),
                            nodes=[NB, NB], n_mid=int(mids.shape[0]))
        _check_representation(self.record_, self.rank, self.tol, "varying transfer")
        return basis, field


class GriddedEPSFTransfer(VaryingTransfer):
    r"""Physical chief-ray profiles on a geometric parameter grid.

    ``stamps`` has shape (len(grid_y), len(grid_x), ny, nx) and contains
    response values times detector fine-cell area. The physical chief ray is at
    every array's exact centre; ``origins`` may only restate those centres.
    Source-position interpolation follows the kernel of paper Section 2,
    not one interpolation at the receiving pixel.

    Profiles retain physical chief-ray anchors. Any WCS centroid correction
    belongs to the exposure's common geometry, shared by all spectral families.
    Field sampling convergence remains an explicit numerical requirement.

    ``psf_gauge`` must match the geometry. The official detector-boundary rule
    is ``extrapolation='nearest'`` with ``source_field_bounds`` giving the
    calibrated pixel-center span ((xmin,xmax),(ymin,ymax)) in the geometric
    field frame. It continues the interpolated physical profile
    at the nearest boundary point, retaining the actual source location. The halo
    follows the actual prepared support and fine-lattice
    rounding. Missing on-detector field coverage still raises. Without a declared
    detector domain, ``extrapolation='raise'`` requires full grid coverage.
    ``mapping`` can supply the exact
    detector-to-plane map. Other parameters control the Section 5.1
    transfer representation, as in VaryingTransfer.
    """

    def __init__(self, stamps, grid_x, grid_y, oversample, *, origins=None,
                 mapping=None,
                 psf_gauge=None, extrapolation="raise",
                 source_field_bounds=None,
                 rank=None, tol=1e-4, grid=12, thin_at=8000):
        S = np.asarray(stamps, float)
        if S.ndim != 4:
            raise ValueError(f"stamps must be (ny_g, nx_g, ny, nx), got {S.shape}")
        ny, nx = S.shape[2:]
        centre = np.array([(nx - 1) / 2.0, (ny - 1) / 2.0])
        super().__init__(None, rank=rank, tol=tol, grid=grid, thin_at=thin_at)
        self._model = _StampModel(S, oversample, centre if origins is None else origins,
                                  grid_x, grid_y, extrapolation=extrapolation,
                                  source_field_bounds=source_field_bounds)
        self._init_gauge(psf_gauge)
        self.mapping = mapping
        self.oversample = self._model.oversample

    @property
    def stamps(self):
        return self._model.stamps

    @property
    def grid_x(self):
        return self._model.grid_x

    @property
    def grid_y(self):
        return self._model.grid_y

    @property
    def origins(self):
        return self._model.origins



# ------------------------------------------------ the rule of the declared types
def consistent_transfer(transfer, geometry):
    """Return the already prepared transfer and its alignment validation record.

    No array, origin, field label, or WCS is changed here. Array references
    must already match the geometry, and constructor validation requires their
    origin at the exact array centre. No reference placement happens anywhere
    in UNDULA: a WCS fitted to centroids enters through the WCS offset vector
    in the geometry.
    """
    wcs = getattr(geometry, "wcs_position_type", None)
    if not isinstance(transfer, _ExactTransport):
        return transfer, _analytic_record(wcs)
    return transfer._validate_reference(wcs)


# ------------------------------------------------------------ band guards
def _fiducial_power(model, sampling, inverse, cutoff, threshold):
    """The band extent and out-of-band power of each nonzero fiducial.

    The stamps of a grid share one detector frequency mesh. Only their
    FFTs and reductions are independent. Keep the order of the fiducials
    when taking maxima, including ties.
    """
    def masks(shape):
        ny, nx = shape
        x = np.fft.fftfreq(nx)[None, :] * sampling[0]
        y = np.fft.fftfreq(ny)[:, None] * sampling[1]
        x, y = np.broadcast_arrays(x, y)
        nu = np.einsum("ab,bij->aij", inverse, np.stack([x, y]))
        return np.hypot(x, y), np.hypot(nu[0], nu[1]) > float(cutoff)

    def measure(entry):
        index, stamp = entry
        samples = np.asarray(stamp, float)
        total = abs(float(samples.sum()))
        if total == 0:
            return None
        radius, outside = common if common is not None else masks(samples.shape)
        amp = np.abs(np.fft.fft2(samples)) / total
        keep = amp > threshold
        extent = float(radius[keep].max()) if np.any(keep) else 0.0
        power = amp ** 2
        return index, extent, float(power[outside].sum() / power.sum())

    entries = model.fiducial_stamps()
    common = None
    if type(model) is _StampModel and len(entries) > 1:
        from .operators import _cpu_map

        common = masks(model.shape)
        results = _cpu_map(measure, entries)
    else:
        results = map(measure, entries)
    return [row for row in results if row is not None]


def band_checks(model, cutoff, jacobian, *, band_tol=BAND_LIMIT_TOL,
                oob_tol=OUT_OF_BAND_TOL, label="transfer"):
    r"""Guards the paper's band limit rests on, from the kernel's own
    stamp spectrum P(mu) (cycles per native px, the stamp's FFT grid):

    * out-of-band power: the fraction of the transfer's power
      at plane frequencies |nu| > nu_c, nu = J^{-T} mu (Sec. 2.2 chooses
      nu_c to bound the Fourier support of every transported effective
      response kernel, so this fraction should vanish); warns above
      ``oob_tol``;
    * oversampling: the stamp's sums are the continuous transform only
      when os > nu_opt + nu_c ||J|| (no alias of the stamp's own passband,
      of radius nu_opt = where its amplitude falls below ``band_tol`` x
      W(0), reaches the frequencies the tile uses); warns otherwise.

    Every fiducial stamp of a grid is checked (the worst one is reported
    and named in the warning; the per-fiducial values are recorded).
    ``jacobian`` is the tile-centre diagnostic of the geometry (the
    guards are diagnostics, not computed quantities).  Returns a dict.

    Paper
    -----
    Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
      model        samples of the effective PSF e_r (a stamp, a grid of stamps, an
                   analytic kernel), from which \kappa_i is formed with the receiving
                   divisor   Eq. 2 (eq:detector-sample)
      cutoff       \nu_c   Eq. 9 (eq:modelist)
      returns      the fraction of the transfer's power beyond \nu_c, which vanishes when
                   \nu_c bounds the Fourier support of the transported kernel, as
                   Sec. 2.2 (sec:finite-scene) chooses it
    Beyond the paper: the thresholds ``oob_tol`` and ``band_tol``, and the stamp's
      oversampling condition os > nu_opt + nu_c ||J||, under which its sums are the
      kernel's transform; ``jacobian`` (the tile-centre linear part) serves these
      diagnostics only.
    """
    J = np.asarray(jacobian, float)
    os_xy = _sampling_xy(model.oversample)
    os_ = float(os_xy.min())
    rec = dict(cutoff=float(cutoff), oversample=os_xy.tolist(), band_tol=band_tol,
               out_of_band_tol=oob_tol)
    smax = float(np.linalg.svd(J, compute_uv=False)[0])
    Jit = np.linalg.inv(J).T
    per = _fiducial_power(model, os_xy, Jit, cutoff, band_tol)
    if not per:
        rec.update(nu_opt=None, out_of_band_power=None, margin=None)
        return rec
    i_oob = int(np.argmax([p[2] for p in per]))
    i_opt = int(np.argmax([p[1] for p in per]))
    oob, nu_opt = per[i_oob][2], per[i_opt][1]
    need = nu_opt + float(cutoff) * smax
    rec.update(nu_opt=nu_opt, jacobian_norm=smax, needed_oversample=need,
               margin=os_ - need, out_of_band_power=oob, n_fiducials=len(per),
               worst_out_of_band_fiducial=list(per[i_oob][0]),
               worst_band_fiducial=list(per[i_opt][0]),
               out_of_band_power_per_fiducial=[[list(p[0]), p[2]] for p in per],
               nu_opt_per_fiducial=[[list(p[0]), p[1]] for p in per])
    where = "" if len(per) == 1 else f" (fiducial {tuple(per[i_oob][0])} of {len(per)})"
    if oob > oob_tol:
        logger.warning(
            "%s: %.2e of the transfer's power lies beyond the band limit "
            "nu_c = %.4g cycles/px (tolerance %.0e)%s: the retained modes do not "
            "carry the whole response (Sec. 2.2: nu_c must bound the Fourier support "
            "of every transported response kernel; enlarge the cutoff until the "
            "out-of-band residual is negligible)", label, oob,
            float(cutoff), oob_tol, where)
    if not os_ > need:
        where = "" if len(per) == 1 else f" (fiducial {tuple(per[i_opt][0])} of {len(per)})"
        logger.warning(
            "%s: stamp oversampling %.3g does not exceed nu_opt + nu_c ||J|| = "
            "%.3g + %.3g%s: the stamp's alias images reach the tile's frequencies "
            "and its sums are not the kernel's transform (use a finer stamp)",
            label, os_, nu_opt, float(cutoff) * smax, where)
    return rec


#: The function band guard evaluates on a (n x n) grid of detector
#: frequencies, of half-width at least ``_FUNCTION_BAND_MU0`` cycles per
#: native px and doubled until the transfer on the grid's edge falls below
#: ``BAND_LIMIT_TOL`` x W(0), at most ``_FUNCTION_BAND_MU_CAP``.
_FUNCTION_BAND_N = 257
_FUNCTION_BAND_MU0 = 2.0
_FUNCTION_BAND_MU_CAP = 16.0


def _function_band_checks(evaluators, cutoff, jacobian, *, band_tol=BAND_LIMIT_TOL,
                          oob_tol=OUT_OF_BAND_TOL, label="transfer"):
    """The out-of-band guard of `band_checks` for a transfer given only as a
    function: the fraction of the transfer's power
    at plane frequencies |nu| > nu_c, nu = J^{-T} mu, from the function
    evaluated on a square grid of detector frequencies mu (cycles per
    native px) that holds its power (the half-width grows until the
    amplitude on the grid's edge is below ``band_tol`` x W(0), up to 16
    cycles per px; a function that never falls off, such as a point-like
    PSF, is flagged ``grid_holds_the_power=False``).  ``evaluators``:
    [(label, f)] with f(mu (K, 2)) -> (K,), one per position of a varying
    function; the worst is reported.  A function has no samples, so the
    stamp's oversampling condition does not apply.  Warns above
    ``oob_tol``; returns a dict."""
    J = np.asarray(jacobian, float)
    smax = float(np.linalg.svd(J, compute_uv=False)[0])
    Jit = np.linalg.inv(J).T
    rec = dict(cutoff=float(cutoff), source="function", band_tol=band_tol,
               out_of_band_tol=oob_tol, oversample=None, margin=None)
    mu_max = max(_FUNCTION_BAND_MU0, 4.0 * float(cutoff) * smax)
    n = _FUNCTION_BAND_N
    while True:
        mu = np.linspace(-mu_max, mu_max, n)
        MUX, MUY = np.meshgrid(mu, mu)
        pts = np.stack([MUX.ravel(), MUY.ravel()], axis=1)
        NU = pts @ Jit.T
        out = np.hypot(NU[:, 0], NU[:, 1]) > float(cutoff)
        r = np.hypot(pts[:, 0], pts[:, 1])
        edge = np.zeros((n, n), bool)
        edge[[0, -1], :] = True
        edge[:, [0, -1]] = True
        edge = edge.ravel()
        per, edge_amp = [], 0.0
        for where, f in evaluators:
            W0 = abs(complex(np.asarray(f(np.zeros((1, 2))), complex).ravel()[0]))
            if W0 == 0:
                continue
            amp = np.abs(np.asarray(f(pts), complex).ravel()) / W0
            p2 = amp ** 2
            above = amp > band_tol
            per.append((where, float(r[above].max()) if np.any(above) else 0.0,
                        float(p2[out].sum() / p2.sum())))
            edge_amp = max(edge_amp, float(amp[edge].max()))
        if not per or edge_amp < band_tol or mu_max >= _FUNCTION_BAND_MU_CAP:
            break
        mu_max = min(2.0 * mu_max, _FUNCTION_BAND_MU_CAP)
    rec.update(detector_frequency_half_width=float(mu_max), grid_points=[n, n],
               edge_amplitude=edge_amp, grid_holds_the_power=bool(edge_amp < band_tol))
    if not per:
        rec.update(nu_opt=None, out_of_band_power=None)
        return rec
    i_oob = int(np.argmax([p[2] for p in per]))
    oob = per[i_oob][2]
    rec.update(nu_opt=max(p[1] for p in per), out_of_band_power=oob,
               jacobian_norm=smax, n_positions=len(per),
               worst_out_of_band_position=per[i_oob][0],
               out_of_band_power_per_position=[[p[0], p[2]] for p in per])
    if oob > oob_tol:
        where = "" if len(per) == 1 else f" (at position {per[i_oob][0]} of {len(per)})"
        logger.warning(
            "%s: %.2e of the transfer's power lies beyond the band limit nu_c = %.4g "
            "cycles/px (tolerance %.0e)%s: the retained modes do not carry the whole "
            "response (Sec. 2.2: nu_c must bound the Fourier support of every "
            "transported response kernel; enlarge the cutoff until the out-of-band "
            "residual is negligible); a function transfer, evaluated on detector "
            "frequencies up to %.3g cycles/px", label, oob, float(cutoff), oob_tol, where,
            mu_max)
    return rec


# ------------------------------------------------------- exact evaluator
def _transport_frame(transfer, geometry):
    """(mapping, detector positions) of the transport: the geometry's own
    mapping, or else the transfer's (its inverse gives the detector
    positions); a legacy geometry with neither is refused for a grid
    model (detector positions matter) and read as the declared affine map
    for a position-independent kernel."""
    from .geometry import AffineMapping

    m_geo = getattr(geometry, "mapping", None)
    m_tr = getattr(transfer, "mapping", None)
    if m_geo is not None:
        U = geometry.detector_positions
        if m_tr is not None and m_tr is not m_geo:
            lo, hi = U.min(axis=0), U.max(axis=0)
            probe = np.array([lo, hi, [lo[0], hi[1]], [hi[0], lo[1]],
                              0.5 * (lo + hi)])
            d = float(np.abs(m_geo.forward(probe) - m_tr.forward(probe)).max())
            if d > 1e-6:
                raise ValueError(
                    f"the transfer's own detector-to-plane map and the "
                    f"geometry's disagree by {d:.3g} plane px on the "
                    "exposure's pixels: the ePSF grid's detector frame differs "
                    "from the geometry's (a subarray or detector offset?)")
        return m_geo, U
    if m_tr is not None:
        return m_tr, m_tr.inverse(geometry.positions)
    model = getattr(transfer, "_model", None)
    if model is not None and (getattr(model, "is_grid", False)
                              or getattr(model, "varying", False)):
        raise ValueError(
            "this transfer's ePSF depends on the detector position, but the "
            "geometry carries no detector-to-plane mapping (a legacy geometry "
            "built from positions and a Jacobian), so the detector frame of the "
            "ePSF is not defined: build it with mapping= (undula.io.wcs_geometry, "
            "ExposureGeometry.affine, or mapping=AffineMapping(...))")
    mapping = AffineMapping(geometry.jacobian)
    return mapping, mapping.inverse(geometry.positions)


def _mode_grid(nu_all, L):
    """kmax when ``nu_all`` is the (side, side) mode grid of ModeSet
    (L, kmax) in its row-major order, else None."""
    n = nu_all.shape[0]
    side = int(round(np.sqrt(n)))
    if side * side != n or side % 2 == 0:
        return None
    kmax = (side - 1) // 2
    axis = np.arange(-kmax, kmax + 1) / L
    grid = nu_all.reshape(side, side, 2)
    if ((np.all(axis == grid[..., 0]) and np.all(axis[:, None] == grid[..., 1]))
            or (np.allclose(axis, grid[..., 0], rtol=0, atol=1e-13)
                and np.allclose(axis[:, None], grid[..., 1], rtol=0, atol=1e-13))):
        return kmax
    return None


def _lattice_nodes(lo, hi, n, h):
    """Integer lattice indices m (node = m h) of an n-node axis spanning
    [lo, hi], snapped outward at the ends and to the nearest lattice
    point inside."""
    a = int(np.floor(lo / h + 1e-9))
    b = int(np.ceil(hi / h - 1e-9))
    if b <= a:
        b = a + 1
    t = np.linspace(a, b, max(int(n), 2))
    return np.unique(np.round(t).astype(np.int64))


def _mid_lattice(mx, my):
    """Lattice points nearest the centres of a deterministic sample of
    cells (every cell for a small grid, else the two diagonals)."""
    cx = (mx[:-1] + mx[1:]) // 2
    cy = (my[:-1] + my[1:]) // 2
    if cx.size * cy.size <= 25:
        return np.stack(np.meshgrid(cx, cy, indexing="ij"), -1).reshape(-1, 2)
    t = np.linspace(0.0, 1.0, max(cx.size, cy.size))
    ix = np.round(t * (cx.size - 1)).astype(int)
    iy = np.round(t * (cy.size - 1)).astype(int)
    pts = np.concatenate([np.stack([cx[ix], cy[iy]], 1),
                          np.stack([cx[ix], cy[::-1][iy]], 1)])
    return np.unique(pts, axis=0)


def _mid_points(gx, gy):
    """Plane positions of cell centres (legacy build): the same sample."""
    cx = 0.5 * (gx[:-1] + gx[1:])
    cy = 0.5 * (gy[:-1] + gy[1:])
    if cx.size * cy.size <= 25:
        return np.stack(np.meshgrid(cx, cy, indexing="ij"), -1).reshape(-1, 2)
    t = np.linspace(0.0, 1.0, max(cx.size, cy.size))
    ix = np.round(t * (cx.size - 1)).astype(int)
    iy = np.round(t * (cy.size - 1)).astype(int)
    pts = np.concatenate([np.stack([cx[ix], cy[iy]], 1),
                          np.stack([cx[ix], cy[::-1][iy]], 1)])
    return np.unique(pts, axis=0)


_FD_MARGIN = 2               # lattice neighbours of the fourth-order stencil


def _needed(starts, n):
    """Sorted unique lattice indices covering, for every start s, the
    window [s - (n - 1) - 2, s + 2] (the samples plus two neighbours on
    each side for the fourth-order central-difference area factor)."""
    starts = np.asarray(starts, np.int64)
    m = _FD_MARGIN
    lo = int(starts.min()) - (n - 1) - m
    hi = int(starts.max()) + m
    mark = np.zeros(hi - lo + 1, bool)
    for s in np.unique(starts):
        mark[s - (n - 1) - m - lo: s + m + 1 - lo] = True
    return np.flatnonzero(mark).astype(np.int64) + lo


def _lattice_area(x_plane, qx, qy, h):
    """|det D Gamma| on a compact lattice grid x_plane (nqy, nqx, 2) by the
    fourth-order central difference with step h (the stencil of
    ``geometry._Mapping.jacobian``), NaN wherever the four neighbours on
    an axis are not consecutive lattice points (never at a sample)."""
    hx, hy = np.broadcast_to(np.asarray(h, float), (2,))
    jac_area = np.full(x_plane.shape[:2], np.nan)
    if x_plane.shape[0] < 5 or x_plane.shape[1] < 5:
        return jac_area
    # Bound the four derivative arrays, keeping a two-row stencil on either side.
    rows = max(1, (1 << 16) // len(qx))
    for start in range(2, len(qy) - 2, rows):
        stop = min(start + rows, len(qy) - 2)
        jac_area[start:stop, 2:-2] = _area_block(x_plane[start-2:stop+2], hx, hy)
    okx = np.zeros(qx.size, bool)
    okx[2:-2] = (qx[4:] - qx[:-4]) == 4
    oky = np.zeros(qy.size, bool)
    oky[2:-2] = (qy[4:] - qy[:-4]) == 4
    jac_area[:, ~okx] = np.nan
    jac_area[~oky, :] = np.nan
    return jac_area


def _area_block(x_plane, hx, hy):
    """Fourth-order determinant on the interior of a lattice block."""
    def d4x(k):
        return (8.0 * (x_plane[2:-2, 3:-1, k] - x_plane[2:-2, 1:-3, k])
                - (x_plane[2:-2, 4:, k] - x_plane[2:-2, :-4, k])) / (12.0 * hx)

    def d4y(k):
        return (8.0 * (x_plane[3:-1, 2:-2, k] - x_plane[1:-3, 2:-2, k])
                - (x_plane[4:, 2:-2, k] - x_plane[:-4, 2:-2, k])) / (12.0 * hy)

    return np.abs(d4x(0) * d4y(1) - d4y(0) * d4x(1))


class _BuildThreads:
    """The worker threads of ONE exact-transport build: an ordered map over
    its independent pieces, the build nodes and the row blocks of a lattice.

    ``count`` = 1 is the serial build of 0.7.3: the map is a plain loop on
    the calling thread.  With more, the pieces run on up to ``count``
    threads between ``__enter__`` and ``__exit__``.  The results come back
    in the order of the items, so whatever is assembled from them is bit for
    bit the serial result.  A piece that raises is re-raised on the calling
    thread -- the first in item order, the one a serial loop would have
    met -- after the pieces already running have ended and the waiting ones
    were withdrawn: no thread still reads the build's lattices when the
    error leaves.

    ``device_id``: on a build that uses the GPU transform, the CuPy device
    that was current on the calling thread.  A new thread starts on device
    0, and `undula.nufft.type1_sum` works on the current device, so every
    piece selects that device first.
    """

    def __init__(self, count=1, device_id=None):
        self.count = max(1, int(count))
        self._device_id = device_id
        self._pool = None

    def __enter__(self):
        if self.count > 1:
            self._pool = futures.ThreadPoolExecutor(
                max_workers=self.count, thread_name_prefix="undula-transport")
        return self

    def __exit__(self, *exc):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        return False

    def _piece(self, fn, item):
        if self._device_id is None:
            return fn(item)
        import cupy

        with cupy.cuda.Device(self._device_id):
            return fn(item)

    def map(self, fn, items):
        """``[fn(item) for item in items]``, on the build's threads when it has any."""
        items = list(items)
        if self._pool is None or len(items) < 2:
            return [fn(item) for item in items]
        running = [self._pool.submit(self._piece, fn, item) for item in items]
        try:
            return [piece.result() for piece in running]
        finally:
            for piece in running:
                piece.cancel()
            futures.wait(running)


#: Smallest block of lattice points worth a thread of its own when a build
#: fills a fine lattice with the map Gamma: a lattice is split into at most
#: (its points // this) row blocks, so one below twice this size is filled on
#: the calling thread, as in 0.7.3.
_LATTICE_BLOCK_POINTS = 1 << 17


def _cartesian_points(x, y):
    """A row-major lattice of detector positions without the two intermediate grids."""
    points = np.empty((len(y), len(x), 2))
    points[..., 0] = x
    points[..., 1] = y[:, None]
    return points.reshape(-1, 2)


def _lattice_forward(mapping, Ux, Uy, threads):
    r"""Gamma on the Cartesian lattice Ux x Uy of detector positions:
    ``x_plane`` (Uy.size, Ux.size, 2), the map evaluated in chunks of at most
    2^20 points.

    On one thread the rows are taken in order, as in 0.7.3.  With the
    build's threads (`_BuildThreads`) and a mapping that makes private
    replicas of itself (`undula.geometry._Mapping.thread_replicas`: a
    `WCSMapping`, or a `ReferenceChiefRayMapping` on one), the rows are
    split into contiguous blocks, one replica and one thread per block.  The
    map is evaluated point by point, so the split changes no bit of the
    result.  The replicas are made here, on the calling
    thread, before any block starts.  A mapping that makes none -- an
    affine or analytic map, a WCS that cannot be copied -- is evaluated on
    the calling thread.

    Paper
    -----
    Sec. 2.1 (sec:reference-pixel), Native-pixel responses on the shared plane.
      mapping      \Gamma_e, evaluated at the kernel samples \bm u_k of every
                   build node   Eq. 1 (eq:detector-to-shared)
    """
    x_plane = np.empty((Uy.size, Ux.size, 2))
    rows = max(1, (1 << 20) // max(Ux.size, 1))

    def fill(block):
        gamma, first, last = block
        for s in range(first, last, rows):
            e = min(s + rows, last)
            if type(gamma) is ReferenceChiefRayMapping:
                mapped = gamma._forward_lattice(Ux, Uy[s:e])
            else:
                mapped = gamma.forward(_cartesian_points(Ux, Uy[s:e]))
            x_plane[s:e] = mapped.reshape(e - s, len(Ux), 2)

    n_blocks = min(threads.count, Uy.size, x_plane[..., 0].size // _LATTICE_BLOCK_POINTS)
    # a mapping written outside `undula.geometry` need not know about replicas
    make_replicas = getattr(mapping, "thread_replicas", None) if n_blocks > 1 else None
    replicas = make_replicas(n_blocks) if make_replicas is not None else None
    if not replicas:
        fill((mapping, 0, Uy.size))
        return x_plane
    edges = np.linspace(0, Uy.size, len(replicas) + 1).astype(int)
    threads.map(fill, [(gamma, int(a), int(b))
                       for gamma, a, b in zip(replicas, edges[:-1], edges[1:]) if b > a])
    return x_plane


class _SourceAxis:
    """Tent weights for the requested spans of a bounded optical field.

    The geometry lattice extends beyond the stamp by a derivative stencil.
    Only the stamp itself may be projected onto the calibrated field.
    """

    def __init__(self, model, members, axis, positions):
        self.boundary = model.boundary
        self.axis = axis
        self.positions = positions
        self.grid = (model.grid_x, model.grid_y)[axis]
        self.indices = sorted({pair[1 - axis] for pair in members})
        self._windows = {}
        self._lock = threading.Lock()

    def window(self, span):
        """Look up one span in stamp order, shared by all nodes with this span."""
        key = span.start, span.stop
        with self._lock:
            if key not in self._windows:
                points = self.positions[span][::-1]
                values, excess = self.boundary.project_axis(points, self.axis, self.grid)
                weights = {i: _tent_run(self.grid, values, i) for i in self.indices}
                self._windows[key] = weights, excess, float(excess.max())
            return self._windows[key]


class _NodeEvaluator:
    """W at build nodes on the stamp lattice by the exact transport:
    Gamma and A evaluated once on the fine detector grid of each stamp
    origin, one type-1 NUFFT (or a direct sum) per node.

    ``threads`` (`_BuildThreads`, default one thread) fills the lattices
    with Gamma here; `values` of different nodes may then be called from
    those threads side by side: a node reads the lattices and writes nothing
    but the source-coordinate cache of a bounded field, which fills under
    one lock per lattice (`_source_coordinates`)."""

    def __init__(self, model, mapping, m_nodes, L, kmax, nu_list,
                 geometric_solid_angle=None, eps=TRANSFER_NUFFT_EPS,
                 device="cpu", threads=None):
        self.model, self.mapping = model, mapping
        self.device = device
        threads = _BuildThreads() if threads is None else threads
        self.nufft_backend = None
        self.h = h = _sample_steps(model)
        hx, hy = h
        self.L, self.kmax, self.nu_list = float(L), kmax, nu_list
        self.eps = eps
        self._plans = threading.local()
        self.m = np.asarray(m_nodes, np.int64)
        self.u = self.m * h
        exact_J = bool(getattr(mapping, "jacobian_is_exact", False)
                       or getattr(mapping, "is_affine", False))
        self.area_step = None if exact_J else h
        self.x_node = mapping.forward(self.u)
        self.jac_node = mapping.area(self.u, step=h)
        self.omega_geo = (geometric_solid_angle(self.u, step=h) if geometric_solid_angle is not None
                          else self.jac_node)
        ny, nx = model.shape
        self.groups = []
        for origin, members in model.groups():
            fl = np.floor(origin).astype(np.int64)
            fr = origin - fl
            qx = _needed(self.m[:, 0] + fl[0], nx)
            qy = _needed(self.m[:, 1] + fl[1], ny)
            # the source positions where this lattice's fiducials carry
            # weight: fiducials whose bilinear support misses the whole
            # footprint are dropped, and the lattice is clipped to the
            # union of the supports (plus the difference stencil), so a
            # grid placed per node (one origin per fiducial) costs
            # only the fiducials that reach the tile
            lim = [np.inf, -np.inf, np.inf, -np.inf]     # xlo, xhi, ylo, yhi
            if members is not None:
                kept = []
                fx0, fx1 = (qx[0] + fr[0]) * hx, (qx[-1] + fr[0]) * hx
                fy0, fy1 = (qy[0] + fr[1]) * hy, (qy[-1] + fr[1]) * hy
                for iy, ix in members:
                    (xa, xb), (ya, yb) = model.support(iy, ix)
                    if xb <= fx0 or xa >= fx1 or yb <= fy0 or ya >= fy1:
                        continue
                    kept.append((iy, ix))
                    lim = [min(lim[0], xa), max(lim[1], xb),
                           min(lim[2], ya), max(lim[3], yb)]
                if not kept:
                    continue
                members = kept
            else:
                lim = [-np.inf, np.inf, -np.inf, np.inf]
            big = np.iinfo(np.int64).max // 4
            qsx = (int(np.ceil(lim[0] / hx - fr[0])) if np.isfinite(lim[0]) else -big,
                   int(np.floor(lim[1] / hx - fr[0])) if np.isfinite(lim[1]) else big)
            qsy = (int(np.ceil(lim[2] / hy - fr[1])) if np.isfinite(lim[2]) else -big,
                   int(np.floor(lim[3] / hy - fr[1])) if np.isfinite(lim[3]) else big)
            qx = qx[(qx >= qsx[0] - _FD_MARGIN) & (qx <= qsx[1] + _FD_MARGIN)]
            qy = qy[(qy >= qsy[0] - _FD_MARGIN) & (qy <= qsy[1] + _FD_MARGIN)]
            if qx.size == 0 or qy.size == 0:
                continue
            Ux = (qx + fr[0]) * hx
            Uy = (qy + fr[1]) * hy
            x_plane = _lattice_forward(mapping, Ux, Uy, threads)
            rows = max(1, (1 << 20) // max(qx.size, 1))
            if exact_J:
                jac_area = np.empty((qy.size, qx.size))
                for s in range(0, qy.size, rows):
                    pts = _cartesian_points(Ux, Uy[s:s + rows])
                    jac_area[s:s + rows] = mapping.area(pts).reshape(-1, len(Ux))
            else:
                # fourth-order central differences on the lattice (step
                # h): the stencil of mapping.jacobian(u, step=h); valid
                # wherever the neighbours are consecutive lattice points,
                # which holds at every sample by construction of _needed
                jac_area = _lattice_area(x_plane, qx, qy, h)
            group = dict(origin=origin, members=members, fl=fl, qx=qx, qy=qy,
                         x_plane=x_plane, jac_area=jac_area, qsx=qsx, qsy=qsy,
                         deltas=model.deltas(origin))
            if self.nu_list is None and type(model) is _StampModel and model.boundary is not None:
                group["axes"] = (_SourceAxis(model, members, 0, Ux),
                                 _SourceAxis(model, members, 1, Uy))
            self.groups.append(group)
        if not self.groups:
            raise ValueError("no ePSF fiducial reaches the exposure's footprint")
        # one lock per lattice for the source-coordinate cache (kept beside the
        # groups, which stay plain records)
        self._source_locks = {id(g): threading.Lock() for g in self.groups}
        # at most one stamp window per lattice per node (zero weights dropped)
        self.n_samples = ny * nx * len(self.groups)
        self.lattice_points = sum(g["x_plane"].shape[0] * g["x_plane"].shape[1]
                                  for g in self.groups)

    def _source_coordinates(self, g, sl):
        """Reuse physical source-field coordinates at identical fine-lattice points.

        Populate only requested stamp windows. Geometry finite-difference
        neighbors and unused Cartesian grid cells must never query the optical
        field: their coverage is not required by a receiving-pixel kernel.

        Nodes evaluated on the build's threads share this cache, so a window
        is looked up and filled under the lock of its lattice.  The views
        returned stay valid afterwards without it: a later call writes only
        points that were still missing, never a point of a window that was
        already handed out.
        """
        with self._source_locks[id(g)]:
            if "source_valid" not in g:
                g["source_valid"] = np.zeros(g["jac_area"].shape, dtype=bool)
                g["source"] = np.empty(g["x_plane"].shape)
                g["source_excess"] = np.empty(g["x_plane"].shape)
            valid = g["source_valid"][sl]
            source = g["source"][sl]
            excess = g["source_excess"][sl]
            missing = ~valid
            if np.any(missing):
                yy, xx = np.nonzero(missing)
                fr = g["origin"] - g["fl"]
                points = np.column_stack([
                    (g["qx"][sl[1]][xx] + fr[0]) * self.h[0],
                    (g["qy"][sl[0]][yy] + fr[1]) * self.h[1]])
                source[missing], excess[missing] = self.model.source_coordinates(points)
                valid[missing] = True
        return source[::-1, ::-1], excess[::-1, ::-1]

    def samples(self, i):
        """(points (K, 2) = Gamma(u_k) - Gamma(u), weights (K,)) of node i:
        the stamp window of the node on each lattice, restricted to the
        fiducials' supports (outside them every weight is exactly zero)."""
        ny, nx = self.model.shape
        P, Wt = [], []
        ux, uy = self.u[i]
        for g in self.groups:
            # lattice indices q = m - p + floor(origin) of the stamp samples
            # p = 0..n-1, restricted to the support (a contiguous range)
            hx_ = self.m[i, 0] + g["fl"][0]
            hy_ = self.m[i, 1] + g["fl"][1]
            ax, bx = max(hx_ - nx + 1, g["qsx"][0]), min(hx_, g["qsx"][1])
            ay, by = max(hy_ - ny + 1, g["qsy"][0]), min(hy_, g["qsy"][1])
            if ax > bx or ay > by:
                continue
            jax, jbx = np.searchsorted(g["qx"], [ax, bx])
            jay, jby = np.searchsorted(g["qy"], [ay, by])
            sl = (slice(jay, jby + 1), slice(jax, jbx + 1))
            x_plane = g["x_plane"][sl][::-1, ::-1]
            jac_area = g["jac_area"][sl][::-1, ::-1]
            cols = slice(hx_ - bx, hx_ - ax + 1)            # stamp columns p
            rows = slice(hy_ - by, hy_ - ay + 1)
            dx, dy = g["deltas"]
            if "axes" in g:
                x, y = g["axes"]
                wx, ex, xmax = x.window(sl[1])
                wy, ey, ymax = y.window(sl[0])
                vals = self.model._weighted_stamp(g["members"], wx, wy,
                                                  (ey.size, ex.size), rows, cols)
                if xmax or ymax:
                    affected = (ex > 0) | (ey[:, None] > 0)
                    self.model._record_excess(vals, max(xmax, ymax), affected)
            elif self.model.is_grid and self.model.boundary is not None:
                source, excess = self._source_coordinates(g, sl)
                vals = self.model.source_values(g["members"], source, excess, rows, cols)
            else:
                vals = self.model.values(g["members"], ux - dx[cols], uy - dy[rows],
                                         rows=rows, cols=cols)
            w = vals * jac_area / self.omega_geo[i]
            keep = w != 0
            if len(self.groups) == 1 and keep.all():
                return (x_plane - self.x_node[i]).reshape(-1, 2), w.ravel()
            P.append((x_plane - self.x_node[i])[keep])
            Wt.append(w[keep])
        if not P:
            return np.zeros((0, 2)), np.zeros(0)
        if len(P) == 1:
            return P[0], Wt[0]
        return np.concatenate(P), np.concatenate(Wt)

    def values(self, i, band_idx, sub=None):
        """W of node i at the in-band modes (indices into the full list)."""
        pts, w = self.samples(i)
        if not np.all(np.isfinite(w)):
            raise RuntimeError("non-finite transport weight (area factor "
                               "evaluated off the lattice)")
        if self.nu_list is None:
            from .nufft import _selected_host_modes, _type1_gpu_ready, type1_sum

            indices = band_idx if sub is None else band_idx[sub]
            if self.device == "cpu" or (self.device == "auto" and not _type1_gpu_ready()):
                self.accuracy, self.nufft_backend = self.eps, "finufft"
                return _selected_host_modes(self._plans, self.L, self.kmax, pts, w,
                                            self.eps, indices)
            info = {}
            F, acc = type1_sum(self.L, self.kmax, pts, w, isign=+1,
                               eps=self.eps, device=self.device, info=info,
                               mode_indices=indices)
            self.accuracy = acc
            self.nufft_backend = info.get("backend")
            return F
        self.accuracy = 0.0
        self.nufft_backend = "direct"
        return _direct_sum(pts, w, self.nu_list if sub is None else self.nu_list[sub])


def _direct_sum(pts, w, nu):
    """sum_k w_k exp(2 pi i nu . pts_k) for every nu (chunked); the
    matmuls run under `_EXACT_BLAS_LOCK` (concurrent multithreaded BLAS
    corrupts results)."""
    out = np.empty(nu.shape[0], complex)
    step = max(1, _DIRECT_CHUNK // max(pts.shape[0], 1))
    for s in range(0, nu.shape[0], step):
        with _EXACT_BLAS_LOCK:
            out[s:s + step] = np.exp(2j * np.pi * (pts @ nu[s:s + step].T)).T @ w
    return out


#: The exact transport's serialization of numpy BLAS calls.  The
#: environment's pthreads OpenBLAS corrupts results when the SVD /
#: lstsq / matmuls below run from several Python worker threads at once
#: (concurrent multi-threaded BLAS calls can corrupt outputs while
#: FINUFFT is unaffected).  Only the BLAS calls take the lock -- the
#: node transforms and sample assembly of the build carry none.
#: Using a lock avoids the per-call library scan by threadpool_limits,
#: which can be expensive on a shared filesystem.
_EXACT_BLAS_LOCK = threading.Lock()

#: Hard cap on the retained transport rank: production
#: uses 5; the PSF-variation model is not accurate enough to justify more
#: than 8 terms, and every extra term costs transforms and GPU memory.
MAX_PSF_TRANSPORT_RANK = 8


def _check_rank(rank):
    """Refuse an explicit transport rank above `MAX_PSF_TRANSPORT_RANK` or
    below 1 (rank 0 would retain no singular vectors and yield an all-zero
    response)."""
    if rank is not None and int(rank) > MAX_PSF_TRANSPORT_RANK:
        raise ValueError(f"PSF transport rank {int(rank)} exceeds the cap "
                         f"MAX_PSF_TRANSPORT_RANK = {MAX_PSF_TRANSPORT_RANK} "
                         "(production uses 5)")
    if rank is not None and int(rank) < 1:
        raise ValueError(f"PSF transport rank must be at least 1, got {int(rank)}")
    return rank


def _numpy_uses_openblas() -> bool:
    """True when numpy's configured BLAS is OpenBLAS or a generic BLAS
    wrapper (such as conda-forge's ``blas``) that may link OpenBLAS at
    runtime (best-effort read of ``np.show_config``; False when it is
    known to be another backend such as Accelerate/MKL/BLIS or cannot be
    told)."""
    try:
        cfg = np.show_config(mode="dicts")
    except Exception:
        try:
            import contextlib
            import io

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                np.show_config()
            cfg = buf.getvalue()
        except Exception:
            return False
    if isinstance(cfg, dict) and "Build Dependencies" in cfg:
        blas = (cfg.get("Build Dependencies") or {}).get("blas") or {}
        name = str(blas.get("name", "")).strip().lower()
        openblas_cfg = str(blas.get("openblas configuration", "")).strip().lower()
        if "openblas" in name or "openblas" in openblas_cfg:
            return True
        return name in ("blas", "cblas")
    return "openblas" in str(cfg).lower()


def _warn_unconfined_blas():
    """One import-time note: when numpy's BLAS is a multithreaded OpenBLAS
    and OPENBLAS_NUM_THREADS is unset, warn that parallel transport
    builds (several `_exact_expansion` calls in worker threads) should
    run with OPENBLAS_NUM_THREADS=1.  The lock above already confines the
    BLAS calls; the environment variable makes the whole process safe."""
    try:
        if os.environ.get("OPENBLAS_NUM_THREADS") is not None:
            return
        if not _numpy_uses_openblas():
            return
    except Exception:
        return
    logger.warning(
        "numpy's BLAS is OpenBLAS and OPENBLAS_NUM_THREADS is unset: a "
        "multithreaded OpenBLAS called from parallel worker threads (the "
        "exact transport's build pool) corrupts numpy SVD / lstsq / "
        "matmul results.  The exact transport serializes its own BLAS "
        "calls, but set OPENBLAS_NUM_THREADS=1 when running the parallel "
        "transport for the rest of the pipeline")


_warn_unconfined_blas()


#: Threads for exact-transport builds when neither ``UNDULA_CPU_THREADS``
#: nor ``OMP_NUM_THREADS`` states a number.  A build has hundreds of
#: independent nodes (17 x 17 at the production setting), far more than the
#: handful of exposure terms of a normal action, so the rule of
#: `undula.operators.cpu_action_threads` -- as many threads as terms -- needs
#: a bound here; eight is the count the examples and the workflow's loader
#: already use.
BUILD_THREADS_DEFAULT = 8

#: Gridded builds that share a budget above one thread, one with the
#: host transform and two with the GPU transform (there the
#: node transforms of one build wait on the device while the other evaluates
#: its lattice on the host).  Every build holds its fine lattices -- Gamma,
#: the area factor and the source coordinates at every stamp sample its
#: nodes read -- so this number, not the size of a caller's worker pool,
#: bounds the memory of the builds.
BUILDS_AT_ONCE = {"cpu": 1, "gpu": 2}
_BUILD_GATES = {kind: threading.BoundedSemaphore(n) for kind, n in BUILDS_AT_ONCE.items()}


def build_thread_count():
    """CPU thread budget for the nodes and lattices of gridded builds.

    Use ``UNDULA_CPU_THREADS``, else the outer team of ``OMP_NUM_THREADS``.
    A missing or malformed setting gives `BUILD_THREADS_DEFAULT`.  As in
    `undula.operators.cpu_action_threads`, the budget is capped by the CPUs
    available to the process and is one when OpenBLAS is unconfined."""
    from .operators import _blas_confined

    count = BUILD_THREADS_DEFAULT
    requested = os.environ.get("UNDULA_CPU_THREADS")
    if requested:
        # int() alone accepts underscores such as "2_44" and non-ASCII digits.
        if requested.isascii() and requested.strip().isdecimal():
            try:
                count = int(requested)  # UNDULA_CPU_THREADS=0 still clamps to 1 below
            except ValueError:  # more digits than int() accepts
                pass
    else:
        omp = os.environ.get("OMP_NUM_THREADS", "")
        if omp:
            # OpenMP accepts a comma-separated list of nested team sizes; validate
            # every entry before adopting the outer team size.
            parts = omp.split(",")
            if all(p.isascii() and p.strip().isdecimal() for p in parts):
                try:
                    sizes = [int(p) for p in parts]
                    if min(sizes) > 0:
                        count = sizes[0]
                except ValueError:  # more digits than int() accepts
                    pass
    if count <= 1 or (not _blas_confined() and _numpy_uses_openblas()):
        return 1
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or 1
    return max(1, min(count, available))


def _exact_expansion(model, mapping, U, L, nu_all, band, *,
                     rank, tol, grid, thin_at, geometric_solid_angle=None,
                     device="cpu"):
    """Node grid on the stamp lattice over the detector box of U, exact W
    at every node, the paper's SVD compression (Eq.
    "static-transfer-compression", two-stage build of its footnote), and
    the interpolation-error estimate at cell centres.  The numpy BLAS
    calls run under `_EXACT_BLAS_LOCK` (a multithreaded OpenBLAS called
    from parallel build workers corrupts their results).

    Threads (0.7.4).  For a gridded ePSF the nodes of the three passes
    (the build nodes on the thinned modes, the pivot nodes on every mode,
    the cell centres) and the row blocks of the fine lattice are independent.
    With a budget above one, each build takes one of the `BUILDS_AT_ONCE`
    places of its kind and its share of the threads (`_BuildThreads`).
    Two GPU builds thus share the CPU budget and still take a place each
    when their share is one thread, to bound the memory of the lattices.
    A budget of one or a non-grid model keeps the serial build of 0.7.3
    on the calling thread.  A user's ePSF may reuse a work array or depend
    on that thread's numpy error settings.
    The rows of W are stacked in node order, so the SVD, the basis and the
    coefficient field are those of the serial build bit for bit with the
    host transform (FINUFFT on one thread repeats its bits), and to the
    device's own run-to-run rounding with cuFINUFFT."""
    count = build_thread_count() if model.is_grid else 1
    if count <= 1:
        return _build_expansion(
            _BuildThreads(), model, mapping, U, L, nu_all, band, rank=rank, tol=tol,
            grid=grid, thin_at=thin_at, geometric_solid_angle=geometric_solid_angle,
            device=device)
    kind, device_id = "cpu", None
    if device in ("gpu", "auto"):
        from .nufft import _type1_gpu_ready

        if _type1_gpu_ready():
            import cupy

            kind = "gpu"
            device_id = int(cupy.cuda.runtime.getDevice())
            count = max(1, count // BUILDS_AT_ONCE[kind])
        elif device == "gpu":
            # Let `type1_sum` report the unavailable GPU on the calling thread.
            kind, count = "gpu", 1
    with _BUILD_GATES[kind], _BuildThreads(count, device_id) as threads:
        return _build_expansion(
            threads, model, mapping, U, L, nu_all, band, rank=rank, tol=tol,
            grid=grid, thin_at=thin_at, geometric_solid_angle=geometric_solid_angle,
            device=device)


def _sample_rows(threads, ev, band_idx, sub, start, count):
    """Each node fills one disjoint row of the sample matrix in node order."""
    samples = np.empty((count, len(sub)), complex)

    def fill(i):
        samples[i] = ev.values(start + i, band_idx, sub=sub)

    threads.map(fill, range(count))
    return samples


def _thin_svd(samples, thin):
    """The same thin SVD on either mesh. Only the full mesh uses its right factor."""
    with _EXACT_BLAS_LOCK:
        left, singular, right = np.linalg.svd(samples, full_matrices=False)
    if thin > 1:
        del right
        return left, singular, None
    return left, singular, right


def _build_expansion(threads, model, mapping, U, L, nu_all, band, *,
                     rank, tol, grid, thin_at, geometric_solid_angle, device):
    """The build of `_exact_expansion` on the given threads (`_BuildThreads`)."""
    t0 = time.perf_counter()
    n_all = nu_all.shape[0]
    sel_band = np.ones(n_all, bool) if band is None else band
    band_idx = np.flatnonzero(sel_band)
    kmax = _mode_grid(nu_all, float(L))
    nu_list = None if kmax is not None else nu_all[sel_band]
    h = _sample_steps(model)
    hx, hy = h
    mx = _lattice_nodes(U[:, 0].min(), U[:, 0].max(), grid, hx)
    my = _lattice_nodes(U[:, 1].min(), U[:, 1].max(), grid, hy)
    nodes = np.stack(np.meshgrid(mx, my, indexing="ij"), -1).reshape(-1, 2)
    mids = _mid_lattice(mx, my)
    n_nodes = nodes.shape[0]
    ev = _NodeEvaluator(model, mapping, np.vstack([nodes, mids]), L, kmax,
                        nu_list, geometric_solid_angle=geometric_solid_angle,
                        device=device, threads=threads)
    n_mode = band_idx.size
    thin = max(1, int(np.ceil(n_mode / thin_at)))
    sub = np.arange(0, n_mode, thin)
    sub = np.union1d(sub, n_mode - 1 - sub)
    held = np.empty(0, int)
    if thin > 1 and len(mids):
        held = np.setdiff1d(np.arange(thin // 2, n_mode, thin), sub)
    both = np.union1d(sub, held)
    WB = _sample_rows(threads, ev, band_idx, sub, 0, n_nodes)
    W_both = None
    if threads._pool is not None and len(mids):
        # The SVD uses one of the build's own threads. The other threads
        # can already measure the independent midpoint rows.
        factor = threads._pool.submit(_thin_svd, WB, thin)
        del WB
        W_both = _sample_rows(threads, ev, band_idx, both, n_nodes, len(mids))
        U_, S, Vh = factor.result()
        del factor
    else:
        U_, S, Vh = _thin_svd(WB, thin)
        del WB
    s0 = float(S[0]) if S.size else 0.0
    if rank is None:
        R = max(1, int(np.sum(S > tol * s0))) if s0 > 0 else 1
        R = min(R, MAX_PSF_TRANSPORT_RANK)
    else:
        R = min(int(_check_rank(rank)), S.size)
    truncation = float(S[R] / s0) if (R < S.size and s0 > 0) else 0.0
    coef = U_[:, :R] * S[:R]
    if thin == 1:
        basis_band = Vh[:R]
    else:
        with _EXACT_BLAS_LOCK:               # _pivot_rows's A @ a matmuls
            rows = _pivot_rows(U_[:, :R], min(R + 2, n_nodes))
        Wsel = np.stack(threads.map(lambda node: ev.values(node, band_idx), rows))
        with _EXACT_BLAS_LOCK:
            basis_band, *_ = np.linalg.lstsq(coef[rows], Wsel, rcond=None)
    basis = np.zeros((R, n_all), dtype=basis_band.dtype)
    basis[:, sel_band] = basis_band
    field = _BilinearField(mx * hx, my * hy, coef.reshape(mx.size, my.size, R))
    field.frame = "detector"
    interp = 0.0
    interp_held = None
    if mids.shape[0]:
        # ``held``: as many modes again, half a stride away from ``sub``.  The
        # subspace was estimated on ``sub``; on every other mode the two-stage
        # basis is an interpolative extension from the pivot nodes, whose error
        # the estimate on ``sub`` alone cannot see.  Both subsets are read from
        # the same node transforms; the record of ``sub`` is unchanged.
        if W_both is None:
            W_both = _sample_rows(threads, ev, band_idx, both, n_nodes, len(mids))
        W_mid = W_both[:, np.searchsorted(both, sub)]
        with _EXACT_BLAS_LOCK:
            z_mid = np.asarray(field(mids * h))
            W_rep = z_mid @ basis_band[:, sub]
        scale = float(np.abs(W_mid).max())
        interp = float(np.abs(W_mid - W_rep).max()) / scale if scale > 0 else 0.0
        if held.size and scale > 0:
            with _EXACT_BLAS_LOCK:
                W_rep_held = z_mid @ basis_band[:, held]
            interp_held = float(np.abs(
                W_both[:, np.searchsorted(both, held)] - W_rep_held).max()) / scale
    dt = time.perf_counter() - t0
    spacing = [float(np.diff(mx).mean() * hx) if mx.size > 1 else 0.0,
               float(np.diff(my).mean() * hy) if my.size > 1 else 0.0]
    acc = float(getattr(ev, "accuracy", TRANSFER_NUFFT_EPS))
    rec = dict(path="exact-transport", frame="detector", rank=R,
               truncation=truncation, interpolation_error=interp,
               # the same error on modes the basis was not estimated on (None
               # for a single-stage build); a record only: the tolerance flag
               # below still reads ``interpolation_error``
               interpolation_error_heldout_modes=interp_held,
               tolerance=float(tol), interpolation_within_tolerance=bool(interp <= tol),
               singular_values=(S[:min(8, S.size)] / s0).tolist() if s0 > 0 else [],
               nodes=[int(mx.size), int(my.size)],
               node_spacing_px=spacing,
               n_mid=int(mids.shape[0]), n_samples_per_node=int(ev.n_samples),
               n_lattices=len(ev.groups), lattice_points=int(ev.lattice_points),
               thin=int(thin), n_mode=int(n_mode),
               transfer_nufft_accuracy=acc,
               transfer_nufft_backend=getattr(ev, "nufft_backend", None),
               area_factor=("exact" if ev.area_step is None
                            else "fourth-order central differences, step "
                                 f"{np.asarray(ev.area_step).tolist()} px"),
               extrapolation=dict(policy=getattr(model, "extrapolation", "none"),
                                  **getattr(model, "extrapolated", {})),
               seconds=dt)
    logger.info("exact transport: %d x %d nodes, %d samples/node, rank %d "
                "(truncation %.2e, interpolation %.2e), %.2f s",
                mx.size, my.size, ev.n_samples, R, truncation, interp, dt)
    _check_representation(rec, rank, tol, "exact transport")
    if acc > float(tol):
        logger.warning(
            "exact transport: the node evaluator's NUFFT accuracy %.1e is looser than "
            "the SVD tolerance %.0e it serves (the node transforms run FINUFFT or "
            "cuFINUFFT at TRANSFER_NUFFT_EPS, with no gridding fallback, so a "
            "tolerance below that accuracy cannot be guaranteed)", acc, float(tol))
    return basis, field, rec


def _check_representation(rec, rank, tol, what):
    """Check the representation error of the compressed, interpolated
    profile factor at cell centres against the tolerance of Sec. 5.1
    ("chosen to meet a specified approximation tolerance"); warned when
    the rank is chosen by that tolerance.  The warning names
    `MAX_PSF_TRANSPORT_RANK` when that cap, not the tolerance, set the
    rank."""
    interp = float(rec.get("interpolation_error") or 0.0)
    if rank is None and interp > float(tol):
        truncation = float(rec.get("truncation") or 0.0)
        if truncation > float(tol):
            # with rank=None the rank is min(#(s_r / s_0 > tol), cap): a first
            # discarded ratio above tol means that the cap set it
            cause = ("the rank is capped at MAX_PSF_TRANSPORT_RANK = %d while the "
                     "singular values at the nodes call for more (first discarded "
                     "ratio %.2e > tol): that truncation alone misses the tolerance, "
                     "and a denser build grid (grid=) does not lower it"
                     % (MAX_PSF_TRANSPORT_RANK, truncation))
        else:
            cause = ("the rank is chosen from the singular values at the nodes (s_r / "
                     "s_0 > tol), and the bilinear interpolation of z between nodes "
                     "adds to the error; a denser build grid (grid=) lowers that part")
        logger.warning(
            "%s: the compressed, interpolated profile factor misses the tolerance at "
            "cell centres (representation error %.2e > tol %.0e at rank %d, %s build "
            "nodes): %s", what, interp,
            float(tol), int(rec.get("rank", 0)),
            " x ".join(str(n) for n in rec.get("nodes", [])), cause)


def exact_centered_transfer(transfer, geometry, u, nu):
    r"""The centered transfer function of Eq. "static-centered-transfer" by the exact
    transport, as a DIRECT sum over ``epsf_samples`` (no lattice, no
    NUFFT): W (len(u), len(nu)) at detector positions u (N, 2) for
    plane frequencies nu (M, 2).  The dense-oracle / brute-force form of
    the evaluator the operator uses (after the rule of the declared types,
    `consistent_transfer`).

    Paper
    -----
    Sec. 5.1 (sec:workform), Computable Responses.
      transfer     samples of the effective PSF e_r (a stamp, a grid of stamps, an
                   analytic kernel), from which \kappa_i is formed with the receiving
                   divisor   Eq. 2 (eq:detector-sample)
      geometry     the map \Gamma_a, through which every kernel sample is transported
                   Eq. 1 (eq:detector-to-shared), Eq. 4 (eq:kernel-transport)
      u            detector-coordinate centres \bm u_i, \bm x_i = \Gamma_a(\bm u_i)
                   Sec. 5.1 (sec:workform)
      nu           plane frequencies \bm\nu_\alpha   Eq. 9 (eq:modelist)
      returns      W_{i\alpha}, the centered transfer function, uncompressed
                   Eq. 108 (eq:static-centered-transfer)
    Formula, Eq. 108 (eq:static-centered-transfer) (second line):
      W_{i\alpha} := \int_{\Omega-\bm x_i} K_i(\bm x_i+\bm s)
                     \exp(2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm s)\,\mathrm d^2s
    Beyond the paper: the area factor |\det D\Gamma_a| of Eq. 3 (eq:scene-transport)
      at the kernel samples is the mapping's own (analytic, or fourth-order central
      differences of the exact map).
    """
    tr, _ = consistent_transfer(transfer, geometry)
    mapping, _ = _transport_frame(tr, geometry)
    u = np.atleast_2d(np.asarray(u, float))
    nu = np.atleast_2d(np.asarray(nu, float))
    h = tr._model.step
    out = np.empty((u.shape[0], nu.shape[0]), complex)
    x0 = mapping.forward(u)
    omega0 = geometry.geometric_solid_angle(u, step=h)
    i = 0
    while i < u.shape[0]:
        # batch pixels so each forward / area call sees ~1e6 points
        batch, n = [], 0
        while i < u.shape[0] and (not batch or n < (1 << 20)):
            d, v, ca = tr.epsf_samples(u[i])
            batch.append((i, u[i] - d, v * ca))
            n += d.shape[0]
            i += 1
        UK = np.concatenate([b[1] for b in batch])
        XK = mapping.forward(UK)
        area_k = mapping.area(UK, step=h)
        s = 0
        for j, uk, w in batch:
            k = uk.shape[0]
            out[j] = _direct_sum(XK[s:s + k] - x0[j], w * area_k[s:s + k] / omega0[j], nu)
            s += k
    return out


def __getattr__(name):
    if name == "exact_profile_factor":
        raise AttributeError(
            "undula.response.exact_profile_factor was renamed to "
            "undula.response.exact_centered_transfer"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")



def _pivot_rows(U, k):
    """Greedy volume-maximizing row selection (LU-style pivoting on the
    left singular block): up to k independent rows of U that keep the coefficient
    submatrix well conditioned for the interpolative solve.  Handles
    complex U (complex-basis expansions) without discarding phases."""
    A = np.asarray(U).astype(complex).copy()
    rows = []
    for _ in range(min(k, *A.shape)):
        norms = np.abs(A * A.conj()).sum(axis=1).real
        norms[rows] = 0
        i = int(np.argmax(norms))
        nrm = np.sqrt(norms[i])
        if nrm < 1e-14:
            break
        rows.append(i)
        a = A[i] / nrm
        A -= np.outer(A @ a.conj(), a)
    return rows


class _BilinearField:
    """Bilinear interpolation of per-position coefficient vectors from a
    tensor grid nodes_x x nodes_y (coef of shape (NBx, NBy, R), axis 0
    along x, axis 1 along y); points outside the grid are clamped (the
    solvers build the grid over the sample bounding box, so clamping
    only ever acts at floating-point margins).  ``frame`` records whether
    the nodes are plane (legacy build) or detector (exact transport)
    positions."""

    frame = "plane"

    def __init__(self, nodes_x, nodes_y, coef):
        self.nodes = (np.asarray(nodes_x, float), np.asarray(nodes_y, float))
        self.coef = np.asarray(coef)

    def __call__(self, pts):
        c = self.coef
        p = np.asarray(pts, float)
        idx, frac = [], []
        for ax in range(2):
            nd = self.nodes[ax]
            q = np.clip(p[:, ax], nd[0], nd[-1])
            i = np.clip(np.searchsorted(nd, q) - 1, 0, nd.size - 2)
            f = (q - nd[i]) / (nd[i + 1] - nd[i])
            idx.append(i)
            frac.append(f[:, None])
        ix, iy = idx
        fx, fy = frac
        return ((1 - fx) * (1 - fy) * c[ix, iy]
                + fx * (1 - fy) * c[ix + 1, iy]
                + (1 - fx) * fy * c[ix, iy + 1]
                + fx * fy * c[ix + 1, iy + 1])
