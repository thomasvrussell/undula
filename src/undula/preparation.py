"""The effective PSF at its source positions, and the WCS offset vector.

Notation.  This module is part of UNDULA's STPSF and WCS interface and uses the
notation of the space-telescope note ("From Photons to Level 2 Pixel Values for
Space-Based Telescopes"), Figures 5, 7 and 8, not the paper's:

    r           the source position: the reference chief-ray landing point, a
                detector position in native pixels (Figures 7 and 8)
    e_r         the effective PSF of a source at r, e_r = e~_r * Pi (Figure 8)
    Omega_geo   the geometric solid angle of a pixel [sr]: Omega_geo(u) is the
                sky solid angle subtended by a virtual pixel centred at u, and
                Omega_geo,i = Omega_geo(u_i) is the sky solid angle whose
                reference chief rays land in pixel i (Figure 5)
    kappa_u(r)  the generalized effective response kernel (Figure 8),
                kappa_u(r) = e_r(u - r) / Omega_geo(u)   [1/sr]
    eta         the detector position used by the WCS for a star whose
                reference chief ray lands at r (Figure 7); what it is, is the
                ``wcs_position_type``
    c           the WCS offset vector, c = eta - r (Figure 7)
    H           H: r -> eta = r + c.  With the WCS projection W: eta -> s, the
                reference chief-ray projection is S = W o H (Figure 7)

The arrays kept here hold e_r times the area of a detector fine cell, at the
exact centre of the array (Figure 8: "the source position r lies at the exact
centre" of the stamp).  No array is shifted, renormalized or integrated over
the pixel a second time.  The WCS offset vector belongs to the WCS, never to a
PSF: it is measured once per exposure on the effective PSF of the WCS
reference stars' spectral shape, and the geometry composes W with H.
"""
from __future__ import annotations

import copy
import threading
import weakref
from dataclasses import dataclass

import numpy as np

from .geometry import normalize_wcs_position_type

_STAMP_BUFFERS = weakref.WeakValueDictionary()
_STAMP_LOCK = threading.Lock()


def _stamp_snapshot(stamps):
    """Share the samples of identical C-contiguous cubes, never their array metadata.

    The key is the immutable storage itself. Equality checks every byte, and
    the last view to go releases both the buffer and its entry. Keep the
    original layout of other arrays, including the order of their reductions.
    """
    stamps = np.asarray(stamps, float)
    if stamps.ndim != 4 or not stamps.flags.c_contiguous:
        return _snapshot(stamps)
    # Deduplicate identical C-contiguous cubes by raw immutable bytes: if the
    # cube already views an interned bytes buffer of exact length, reuse it
    # directly without copying; WeakValueDictionary drops unreferenced entries.
    base = stamps.base
    if (type(base) is np.ndarray and isinstance(base.base, bytes)
            and len(base.base) == stamps.nbytes):
        data = base.base
    else:
        data = stamps.tobytes()
    with _STAMP_LOCK:
        buffer = _STAMP_BUFFERS.get(data)
        if buffer is None:
            buffer = np.frombuffer(data, dtype=float)
            _STAMP_BUFFERS[data] = buffer
    return buffer.reshape(stamps.shape)


def _snapshot(value):
    result = np.array(value, dtype=float, copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError("preparation coordinates and samples must be finite")
    result.setflags(write=False)
    return result


def _sampling(value):
    result = np.asarray(value, dtype=float).ravel()
    if result.size == 1:
        result = np.repeat(result, 2)
    if result.shape != (2,) or not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("oversample must be a positive finite scalar or (x, y) pair")
    return result


def _node_values(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape == (2,):
        result = np.broadcast_to(result, shape + (2,))
    elif result.shape == (np.prod(shape), 2):
        result = result.reshape(shape + (2,))
    if result.shape != shape + (2,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must have shape (2,) or {shape + (2,)}")
    return _snapshot(result)


def _source_field_bounds(value):
    """Axis-wise calibrated pixel-center bounds in geometric detector coordinates."""
    bounds = np.asarray(value, dtype=float)
    if (bounds.shape != (2, 2) or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 0] >= bounds[:, 1])):
        raise ValueError("source_field_bounds must be ((xmin,xmax),(ymin,ymax)) "
                         "with finite increasing calibrated pixel-center bounds")
    return _snapshot(bounds)


class _SourceFieldBoundary:
    """Bounded nearest continuation of a physical field, never of source coordinates."""

    def __init__(self, bounds, shape, origins, oversample):
        self.bounds = _source_field_bounds(bounds)
        self.step = 1 / _sampling(oversample)
        origin = np.asarray(origins, float).reshape(-1, 2)
        last = np.asarray(shape[::-1], float) - 1
        self.support = np.max(np.maximum(origin, last - origin), axis=0) * self.step
        # Numerical receiver nodes round outward by less than one fine sample.
        # Geometry-only finite-difference neighbors do not query the optical field.
        self.halo = self.support + self.step

    def project(self, geometric):
        points = np.asarray(geometric, float)
        if points.shape[-1:] != (2,):
            raise ValueError("source-field coordinates must be finite (...,2) points")
        return self._project(points, slice(None))

    def _project(self, points, axis):
        if not np.all(np.isfinite(points)):
            raise ValueError("source-field coordinates must be finite (...,2) points")
        projected = np.clip(points, self.bounds[axis, 0], self.bounds[axis, 1])
        excess = np.abs(points - projected)
        if np.any(excess > self.halo[axis] + 1e-9):
            raise ValueError("source-field continuation exceeds its prepared-support halo; "
                             f"allowed per-axis excess {self.halo.tolist()} native pixels")
        return projected, excess

    def project_axis(self, points, axis, grid):
        """Bound only the requested rows or columns of a Cartesian stamp window."""
        projected, excess = self._project(points, axis)
        self._check_extent(projected, grid[0], grid[-1], "physical-profile")
        return np.clip(projected, grid[0], grid[-1]), excess

    def coordinates(self, positions):
        geometric = np.asarray(positions, float)
        projected, excess = self.project(geometric)
        return geometric, projected, excess

    @staticmethod
    def check_grid(points, grid_x, grid_y, name="physical-profile"):
        lo = np.array([grid_x[0], grid_y[0]])
        hi = np.array([grid_x[-1], grid_y[-1]])
        _SourceFieldBoundary._check_extent(points, lo, hi, name)

    @staticmethod
    def _check_extent(points, lo, hi, name):
        if np.any(points < lo - 1e-9) or np.any(points > hi + 1e-9):
            raise ValueError(f"on-detector source position is outside the {name} grid; "
                             "extend its physical nodes to cover the exposure and "
                             "required on-detector source support; nearest continuation "
                             "only applies beyond source_field_bounds")

    def to_dict(self):
        return dict(
            source_field_bounds=self.bounds.tolist(),
            bounds_convention="calibrated detector pixel-center span",
            halo_xy=self.halo.tolist(),
            prepared_support_xy=self.support.tolist(),
            numeric_receiver_rounding_xy=self.step.tolist(),
            continuation="nearest boundary of the interpolated geometric source field",
            source_continuation=(
                "physical source location is retained; only field lookup is bounded"
            ),
        )


@dataclass(frozen=True)
class WCSOffsetVector:
    """The WCS offset vector c(r) of one exposure, on its source positions r.

    ``source_positions`` are the source positions r (reference chief-ray
    landing points, native detector pixels), not pixel-array indices.
    ``offsets`` are the WCS offset vectors c = eta - r at those positions, in
    native pixels.  ``wcs_position_type`` says what eta is, one of
    ``undula.geometry.WCS_POSITION_TYPES``; for "chief-ray" the WCS uses the
    landing point itself, eta = r, and every offset is zero.

    A single node is a constant offset.  A grid is a rectangular mesh of
    source positions with a bilinearly interpolated offset; the WCS positions
    eta of its nodes are generally not rectangular.  ``forward`` is the map
    H: r -> eta = r + c(r) and ``inverse`` solves that piecewise-bilinear
    map.  Outside the mesh the offset is held at the edge; the response model
    separately enforces its own rule for the effective PSF there.

    Note
    ----
    Figure 7 (a practical recipe for reference chief-ray projection).
      source_positions   r, the reference chief-ray landing point
      offsets            c, "c is called the WCS offset vector"; c = eta - r
      forward            H: r -> eta = r + c
      wcs_position_type  "the type of eta": the centroid defined by the first
                         moment or by a Gaussian window; or eta = r
    """

    source_positions: np.ndarray
    offsets: np.ndarray
    wcs_position_type: str
    metadata: dict | None = None

    def __post_init__(self):
        positions = np.asarray(self.source_positions, dtype=float)
        offsets = np.asarray(self.offsets, dtype=float)
        if positions.shape == (2,):
            positions = positions[None, None]
        if offsets.shape == (2,):
            offsets = offsets[None, None]
        if positions.ndim != 3 or positions.shape[-1] != 2 or offsets.shape != positions.shape:
            raise ValueError("source positions and WCS offset vectors must be (ny, nx, 2)")
        if positions.shape[:2] != (1, 1):
            if min(positions.shape[:2]) < 2:
                raise ValueError("a field of WCS offset vectors needs at least 2 by 2 nodes")
            gx, gy = positions[0, :, 0], positions[:, 0, 1]
            if (np.any(np.diff(gx) <= 0) or np.any(np.diff(gy) <= 0)
                    or not np.allclose(positions[..., 0], gx[None], rtol=0, atol=1e-10)
                    or not np.allclose(positions[..., 1], gy[:, None], rtol=0, atol=1e-10)):
                raise ValueError("source positions must form an increasing tensor grid")
        object.__setattr__(self, "source_positions", _snapshot(positions))
        object.__setattr__(self, "offsets", _snapshot(offsets))
        eta_type = normalize_wcs_position_type(
            self.wcs_position_type, what="WCSOffsetVector(wcs_position_type=...)")
        if eta_type == "chief-ray" and np.any(offsets):
            raise ValueError("a chief-ray WCS uses the landing point itself, eta = r: "
                             "its WCS offset vector is zero")
        object.__setattr__(self, "wcs_position_type", eta_type)
        object.__setattr__(self, "metadata", copy.deepcopy(self.metadata or {}))
        if self.is_grid:
            # The Jacobian of a bilinear 2-D map has an affine determinant
            # within each cell, so its extrema occur at cell corners. Positive
            # corners exclude a local fold in the declared coordinate map.
            gx, gy = self.grid_x, self.grid_y
            for iy in range(len(gy) - 1):
                for ix in range(len(gx) - 1):
                    points = np.array([[gx[ix], gy[iy]], [gx[ix + 1], gy[iy]],
                                       [gx[ix], gy[iy + 1]], [gx[ix + 1], gy[iy + 1]]])
                    _, derivative = self._interpolate(points, cell=(iy, ix))
                    if np.any(np.linalg.det(derivative + np.eye(2)) <= 0):
                        raise ValueError("the WCS offset vectors fold a cell of source positions")

    @property
    def is_grid(self):
        return self.source_positions.shape[:2] != (1, 1)

    @property
    def grid_x(self):
        return self.source_positions[0, :, 0]

    @property
    def grid_y(self):
        return self.source_positions[:, 0, 1]

    @property
    def wcs_positions(self):
        """The detector positions eta = r + c used by the WCS, at the nodes."""
        return self.source_positions + self.offsets

    @staticmethod
    def _cell_axis(values, nodes, index=None):
        """Lower node, interpolation fraction and cell width along one axis."""
        values = np.clip(values, nodes[0], nodes[-1])
        if index is None:
            index = np.clip(np.searchsorted(nodes, values, side="right") - 1, 0, len(nodes) - 2)
        width = nodes[index + 1] - nodes[index]
        return index, (values - nodes[index]) / width, width

    def _forward_lattice(self, x, y):
        """H on a Cartesian lattice, interpolating first along x as in _interpolate."""
        result = np.empty((len(y), len(x), 2))
        if self.is_grid:
            ix, tx, _ = self._cell_axis(x, self.grid_x)
            iy, ty, _ = self._cell_axis(y, self.grid_y)
            horizontal = ((1 - tx[:, None]) * self.offsets[:, ix]
                          + tx[:, None] * self.offsets[:, ix + 1])
            result[:] = (1 - ty[:, None, None]) * horizontal[iy]
            result += ty[:, None, None] * horizontal[iy + 1]
        else:
            result[:] = self.offsets[0, 0]
        result[..., 0] += x
        result[..., 1] += y[:, None]
        return result.reshape(-1, 2)

    def _interpolate(self, positions, cell=None, source_field_bounds=None, *, gradient=True):
        points = np.asarray(positions, dtype=float)
        if points.shape[-1:] != (2,) or not np.all(np.isfinite(points)):
            raise ValueError("source positions must be finite (..., 2) coordinates")
        if not self.is_grid:
            derivative = np.zeros(points.shape[:-1] + (2, 2)) if gradient else None
            return np.broadcast_to(self.offsets[0, 0], points.shape).copy(), derivative
        original = points
        if source_field_bounds is not None:
            bounds = np.asarray(source_field_bounds, float)
            points = np.clip(points, bounds[:, 0], bounds[:, 1])
        gx, gy = self.grid_x, self.grid_y
        x, y = points[..., 0], points[..., 1]
        iy, ix = (None, None) if cell is None else cell
        ix, tx, hx = self._cell_axis(x, gx, ix)
        iy, ty, hy = self._cell_axis(y, gy, iy)
        v00, v10 = self.offsets[iy, ix], self.offsets[iy, ix + 1]
        v01, v11 = self.offsets[iy + 1, ix], self.offsets[iy + 1, ix + 1]
        value = ((1 - ty)[..., None] * ((1 - tx)[..., None] * v00 + tx[..., None] * v10)
                 + ty[..., None] * ((1 - tx)[..., None] * v01 + tx[..., None] * v11))
        if not gradient:
            return value, None
        derivative = np.empty(points.shape[:-1] + (2, 2))
        derivative[..., :, 0] = (((1 - ty)[..., None] * (v10 - v00)
                                 + ty[..., None] * (v11 - v01)) / np.asarray(hx)[..., None])
        derivative[..., :, 1] = (((1 - tx)[..., None] * (v01 - v00)
                                 + tx[..., None] * (v11 - v10)) / np.asarray(hy)[..., None])
        derivative[..., :, 0] *= ((x >= gx[0]) & (x <= gx[-1]))[..., None]
        derivative[..., :, 1] *= ((y >= gy[0]) & (y <= gy[-1]))[..., None]
        if source_field_bounds is not None:
            for axis in range(2):
                derivative[..., :, axis] *= ((original[..., axis] >= bounds[axis, 0])
                    & (original[..., axis] <= bounds[axis, 1]))[..., None]
        return value, derivative

    def offset(self, positions, *, source_field_bounds=None):
        """The WCS offset vector c(r), native pixels, at source positions r."""
        bounds = None if source_field_bounds is None else _source_field_bounds(source_field_bounds)
        return self._interpolate(positions, source_field_bounds=bounds, gradient=False)[0]

    def forward(self, positions, *, source_field_bounds=None):
        """H: r -> eta = r + c(r), the detector position used by the WCS."""
        points = np.asarray(positions, dtype=float)
        return points + self.offset(points, source_field_bounds=source_field_bounds)

    def inverse(self, positions, *, tolerance=1e-10, maxiter=30, source_field_bounds=None):
        """The inverse of H: the source position r of a WCS position eta."""
        target = np.asarray(positions, dtype=float)
        bounds = None if source_field_bounds is None else _source_field_bounds(source_field_bounds)
        guess = target - self._interpolate(target, source_field_bounds=bounds, gradient=False)[0]
        for _ in range(int(maxiter)):
            delta, derivative = self._interpolate(guess, source_field_bounds=bounds)
            residual = guess + delta - target
            jac = derivative + np.eye(2)
            det = np.linalg.det(jac)
            if np.any(det <= 0):
                raise ValueError("H is not locally invertible at a requested position")
            if np.max(np.abs(residual), initial=0.0) <= tolerance:
                return guess
            step = np.empty_like(residual)
            step[..., 0] = (jac[..., 1, 1] * residual[..., 0]
                            - jac[..., 0, 1] * residual[..., 1]) / det
            step[..., 1] = (jac[..., 0, 0] * residual[..., 1]
                            - jac[..., 1, 0] * residual[..., 0]) / det
            guess = guess - step
        raise RuntimeError("the inverse of H did not converge; inspect the WCS offset vectors")

    def to_dict(self):
        """JSON-safe representation for a record or a saved product."""
        return dict(schema="undula.wcs-offset-vector.v1",
                    source_positions=self.source_positions.tolist(),
                    offsets=self.offsets.tolist(),
                    wcs_position_type=self.wcs_position_type,
                    metadata=copy.deepcopy(self.metadata))

    @classmethod
    def from_dict(cls, value):
        if value.get("schema") != "undula.wcs-offset-vector.v1":
            raise ValueError("unsupported WCS-offset-vector schema; measure it again")
        return cls(value["source_positions"], value["offsets"],
                   value["wcs_position_type"], value.get("metadata"))


@dataclass(frozen=True)
class PreparedResponse:
    """The effective PSF e_r at its source positions r, with its provenance.

    ``stamps`` hold e_r times the area of a detector fine cell: one array, or
    a (ny, nx, height, width) field on a grid of source positions.  The
    source position lies at the exact centre of every array (``origins``, in
    (x, y) sample coordinates), as STPSF builds its stamps.  ``oversample`` is
    the number of samples per native pixel along (x, y): the reciprocals of
    the sampling pitches w and h.  The pixel window is in e_r already, once.
    The division by the geometric solid angle Omega_geo is not: it belongs to
    the exposure's geometry.  No WCS offset vector is kept here either: it
    belongs to the WCS (`WCSOffsetVector`), not to a PSF.

    Note
    ----
    Figure 8 (a practical recipe for STPSF).
      stamps       the effective PSF e_r = e~_r * Pi, sampled at the pitches w, h
      origins      "the source position r lies at the exact centre" of the array
      metadata["source_positions"]   r, the detector position of each array
    """

    stamps: np.ndarray
    oversample: tuple[float, float]
    origins: np.ndarray
    metadata: dict

    def __post_init__(self):
        stamps = np.asarray(self.stamps, dtype=float)
        if stamps.ndim not in (2, 4) or min(stamps.shape) < 1 or not np.all(np.isfinite(stamps)):
            raise ValueError("prepared stamps must be finite nonempty 2-D or 4-D arrays")
        if np.any(stamps.sum(axis=(-2, -1)) <= 0):
            raise ValueError("prepared stamps must retain positive total weight")
        shape = stamps.shape[:2] if stamps.ndim == 4 else (1, 1)
        origins = _node_values(self.origins, shape, "prepared origins")
        centre = (np.asarray(stamps.shape[-2:][::-1]) - 1) / 2
        if not np.allclose(origins, centre, rtol=0, atol=1e-12):
            raise ValueError("the source position must lie at the exact centre of each array")
        object.__setattr__(self, "stamps", _stamp_snapshot(stamps))
        object.__setattr__(self, "oversample", tuple(_sampling(self.oversample)))
        object.__setattr__(self, "origins",
                           _snapshot(origins[0, 0] if stamps.ndim == 2 else origins))
        object.__setattr__(self, "metadata", copy.deepcopy(self.metadata))

    @property
    def is_grid(self):
        """Whether the effective PSF is a field on a grid of source positions."""
        return self.stamps.ndim == 4

    @property
    def source_positions(self):
        """The source positions r of the arrays, shape (ny, nx, 2)."""
        shape = self.stamps.shape[:2] if self.is_grid else (1, 1)
        return _node_values(self.metadata["source_positions"], shape, "source_positions")

    @property
    def grid_x(self):
        return self.source_positions[0, :, 0]

    @property
    def grid_y(self):
        return self.source_positions[:, 0, 1]


def _solid_angle_values(provider, points):
    result = np.asarray(provider(points.reshape(-1, 2)), dtype=float)
    if result.size == 1:
        result = np.full(points.shape[:-1], float(result.ravel()[0]))
    else:
        result = result.reshape(points.shape[:-1])
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("Omega_geo must return positive finite geometric solid angles")
    return result


def measure_wcs_offset_vector(stamps, oversample, *, wcs_position_type, origins=None,
                              source_positions=None, Omega_geo=None,
                              gaussian_window_r50=None):
    """The recipe for the WCS offset vector c, for every source position r.

    The recipe takes the effective PSF e_r of the WCS reference stars'
    spectral shape, forms the profile kappa_u(r) = e_r(u - r) / Omega_geo(u),
    takes its centroid eta by the type of eta the WCS was made with, and
    returns c = eta - r.  No array is shifted.  The stellar flux density and
    the WCS itself are not needed.

    stamps             e_r times the detector fine-cell area: one array, or a
                       (ny, nx, height, width) field
    oversample         samples per native pixel along (x, y)
    wcs_position_type  the type of eta (``undula.geometry.WCS_POSITION_TYPES``).
                       "first-moment-centroid" and "gaussian-window-centroid"
                       measure that centroid.  "chief-ray" states eta = r and
                       returns zero offsets; nothing is measured
    origins            (x, y) sample coordinates of r in each array; default
                       the exact array centre
    source_positions   r of each array, native detector pixels
    Omega_geo          callable u -> Omega_geo(u), the geometric solid angle
                       of a virtual pixel centred at u.  Needed for a
                       centroid type (UNDULA takes surface-brightness images
                       only).  Only its variation
                       across the stamp acts on a centroid, so any constant
                       factor is harmless
    gaussian_window_r50  the half-light radius in native pixels that sets the
                       Gaussian window (full width at half maximum 2 r50);
                       None takes it from the profile itself

    Returns a `WCSOffsetVector` in native pixels.  It is computed from the
    kernel model and needs no fit; it is not an empirical astrometric
    calibration of an observed WCS.

    Note
    ----
    Figure 7, "The recipe for the WCS offset vector c, for a given r, when eta
    is a centroid".
      Inputs     r, psi_WCS -> e_r;  Omega_geo(u)
      Profile    e_r(u - r) / Omega_geo(u)
      Centroid   eta
      Offset     c = eta - r
    """
    from .response import _half_light_radius, first_moment, windowed_centroid

    if isinstance(stamps, PreparedResponse):
        raise ValueError("pass the arrays of the effective PSF with their sampling and "
                         "source positions, not a PreparedResponse")
    values = np.asarray(stamps, dtype=float)
    if values.ndim == 2:
        values = values[None, None]
    if values.ndim != 4 or min(values.shape) < 1 or not np.all(np.isfinite(values)):
        raise ValueError("effective PSF arrays must be finite 2-D or (ny,nx,height,width) arrays")
    if np.any(values.sum(axis=(-2, -1)) <= 0):
        raise ValueError("each effective PSF array must retain positive total weight")
    sampling = _sampling(oversample)
    eta_type = normalize_wcs_position_type(
        wcs_position_type, what="measure_wcs_offset_vector(wcs_position_type=...)")
    r50 = gaussian_window_r50
    if r50 is not None:
        r50 = float(r50)
        if not np.isfinite(r50) or r50 <= 0:
            raise ValueError("gaussian_window_r50 must be positive and finite")
        if eta_type != "gaussian-window-centroid":
            raise ValueError("gaussian_window_r50 belongs to "
                             "wcs_position_type='gaussian-window-centroid'")
    shape = values.shape[:2]
    centre = (np.array(values.shape[-2:][::-1]) - 1) / 2
    origin = _node_values(centre if origins is None else origins, shape, "origins")
    if source_positions is None:
        if shape != (1, 1):
            raise ValueError("a field of effective PSFs requires its source_positions")
        positions = np.zeros((1, 1, 2))
    else:
        positions = _node_values(source_positions, shape, "source_positions")
    eta_is_centroid = eta_type != "chief-ray"
    if eta_is_centroid and (Omega_geo is None or source_positions is None):
        raise ValueError("the profile e_r(u - r) / Omega_geo(u) of a surface-brightness image "
                         "requires source_positions and Omega_geo")
    offsets = np.zeros(shape + (2,))
    details = []
    if eta_is_centroid:
        for index in np.ndindex(shape):
            profile = values[index]
            record = {}
            xx, yy = np.meshgrid(
                (np.arange(profile.shape[1]) - origin[index][0]) / sampling[0],
                (np.arange(profile.shape[0]) - origin[index][1]) / sampling[1])
            u = positions[index] + np.stack((xx, yy), axis=-1)
            solid_angle = _solid_angle_values(Omega_geo, u)
            # kappa_u(r) = e_r(u - r) / Omega_geo(u)   (Figure 7, "Profile")
            profile = profile / solid_angle
            record["geometric_solid_angle_range"] = [float(solid_angle.min()),
                                                     float(solid_angle.max())]
            if eta_type == "first-moment-centroid":
                centroid = np.asarray(first_moment(profile))
            else:
                centroid = np.asarray(windowed_centroid(
                    profile, tuple(sampling), pixel_integrated=True, r50=r50,
                    tol=1e-10, maxiter=20000))
                radius = float(r50) if r50 is not None else _half_light_radius(
                    profile, (np.arange(profile.shape[1]) - centre[0]) / sampling[0],
                    (np.arange(profile.shape[0]) - centre[1]) / sampling[1], centroid / sampling)
                record["r50_native_pixels"] = radius
            # c = eta - r   (Figure 7, "Offset"); the centroid is counted from the
            # array centre in samples, r sits at ``origin``
            offsets[index] = (centroid + centre - origin[index]) / sampling
            record["wcs_offset_vector_native_pixels"] = offsets[index].tolist()
            details.append(record)
    profile_name = None
    if eta_is_centroid:
        profile_name = "e_r(u - r) / Omega_geo(u)"
    return WCSOffsetVector(positions, offsets, eta_type, dict(
        recipe="space-telescope note, Figure 7: c = eta - r",
        wcs_position_type=eta_type,
        gaussian_window_r50=r50, measurements=details, profile=profile_name,
        input_shape=list(values.shape[-2:]), input_origins=origin.tolist(),
        sample_spacing_native_pixels=(1 / sampling).tolist(),
        measurement_support="full supplied finite effective PSF array",
        physical_wcs_calibration_claimed=False,
        interpolation_applied=False, pixel_integration_repeated=False))


def prepare_response(stamps, oversample, *, origins=None, source_positions=None):
    """Record effective PSF arrays e_r with their source positions r.

    The arrays hold e_r times the detector fine-cell area.  The recipe that
    made them has applied the pixel window exactly once (Figure 8 of the
    note: e_r = e~_r * Pi), and the source position is the exact centre of
    every array.  Nothing is normalized, clipped, shifted or resampled here,
    and no centroid is measured: the WCS offset vector is measured separately
    (`measure_wcs_offset_vector`) and enters through the exposure's geometry.
    """
    if isinstance(stamps, PreparedResponse):
        raise ValueError("response is already prepared; reload it without preparing twice")
    values = np.asarray(stamps, dtype=float)
    single = values.ndim == 2
    if single:
        values = values[None, None]
    if (values.ndim != 4 or min(values.shape) < 1 or not np.all(np.isfinite(values))
            or np.any(values.sum(axis=(-2, -1)) <= 0)):
        raise ValueError("effective PSF arrays must be finite positive-total 2D or 4D arrays")
    sampling = _sampling(oversample)
    shape = values.shape[:2]
    centre = (np.asarray(values.shape[-2:][::-1]) - 1) / 2
    origin = _node_values(centre if origins is None else origins, shape, "origins")
    if not np.allclose(origin, centre, rtol=0, atol=1e-12):
        raise ValueError("the source position must lie at the exact centre of each array")
    if source_positions is None:
        if shape != (1, 1):
            raise ValueError("a field of effective PSFs requires its source_positions")
        positions = np.zeros((1, 1, 2))
    else:
        positions = _node_values(source_positions, shape, "source_positions")
    sums = values.sum(axis=(-2, -1)).tolist()
    metadata = dict(
        schema="undula.prepared-response.v4",
        anchor="source position r (reference chief-ray landing point) at the exact array centre",
        input_shape=list(values.shape[-2:]), output_shape=list(values.shape[-2:]),
        input_origins=origin.tolist(),
        output_origins=(origin[0, 0] if single else origin).tolist(),
        sample_spacing_native_pixels=(1 / sampling).tolist(),
        source_positions=positions.tolist(), input_sums=sums, output_sums=sums,
        finite_normalization=False, negative_samples_clipped=False,
        pixel_integration_repeated=False, geometric_solid_angle_in_stored_profile=False,
        field_interpolation=dict(
            method="bilinear effective PSF in source positions" if not single
            else "constant effective PSF"),
        wcs_offset_vector="not stored with a PSF; it belongs to the exposure's geometry")
    return PreparedResponse(values[0, 0] if single else values, tuple(sampling),
                            origin[0, 0] if single else origin, metadata)
