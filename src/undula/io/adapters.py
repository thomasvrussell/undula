"""Adapters from physical inputs to the paper's complete response operators.

``effective_psf`` applies the pixel window to a no-pixel profile (the
space-telescope note's Figure 8: e_r = e~_r * Pi).  The transfer adapters
accept effective PSFs anchored at their source position, the reference
chief-ray landing point; for a WCS fitted to centroids, reconstruct the
reference chief-ray projection first (`undula.io.level2.
reference_chief_ray_geometry`).  Samples contain the effective PSF times the
detector fine-cell area.  The geometric solid angles stay with the geometry
and divide the complete kernel once.  The exact detector-to-plane transport
has its own quadrature Jacobian, which is distinct from that unit conversion.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..geometry import ExposureGeometry, WCSMapping, normalize_wcs_position_type
from ..response import (
    ConstantTransfer,  # noqa: F401  (re-exported for callers of the old module)
    EPSFTransfer,
    GriddedEPSFTransfer,
    _stamp_dft,  # noqa: F401  (re-exported: tests and callers use adapters._stamp_dft)
)

if TYPE_CHECKING:
    from ..response import VaryingTransfer

logger = logging.getLogger("undula.io")

__all__ = ["EFFECTIVE_PSF_PAD_MIN",
           "TileDefinition", "effective_psf", "epsf_transfer", "gridded_epsf_transfer",
           "tile_definition", "wcs_geometry", "wcs_rectangle_geometry"]


@dataclass(frozen=True)
class TileDefinition:
    r"""The shared tangent-plane frame of one tile.

    center_ra, center_dec : tangent point (deg, ICRS).
    plane_scale           : shared-plane coordinate unit in arcsec (typically
                            the native science pixel scale).
    L                     : tile side in plane units.
    position_angle        : orientation of the plane +y axis, deg E of N.

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      center_ra, center_dec, position_angle, plane_scale
                   the tangent point, orientation and coordinate scale of the
                   shared plane \Omega   Sec. 2 (sec:model)
      L            the side L of the fundamental tile \mathcal T_L
                   Sec. 2.2 (sec:finite-scene)
      plane_wcs    the gnomonic projection associated with \Omega, which each
                   exposure's WCS composes into \Gamma_e   Eq. 1 (eq:detector-to-shared)
    """

    center_ra: float
    center_dec: float
    plane_scale: float
    L: int
    position_angle: float = 0.0

    @property
    def pixel_scale(self):
        raise AttributeError(
            "TileDefinition.pixel_scale was renamed to TileDefinition.plane_scale "
            "(shared-plane coordinate unit in arcsec)"
        )

    def plane_wcs(self):
        r"""The tile's own astropy WCS: plane coords (x, y) in [0, L).

        Paper
        -----
        Sec. 2 (sec:model), The data model.
          returns      the gnomonic projection associated with the shared plane
                       \Omega, in plane coordinates of the tile \mathcal T_L;
                       composed with an exposure's WCS it gives \Gamma_e
                       Eq. 1 (eq:detector-to-shared)
        """
        from astropy.wcs import WCS

        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [self.center_ra, self.center_dec]
        w.wcs.crpix = [self.L / 2 + 1, self.L / 2 + 1]   # FITS 1-based
        scale = self.plane_scale / 3600.0
        pa = np.radians(self.position_angle)
        w.wcs.cd = scale * np.array(
            [[-np.cos(pa), np.sin(pa)], [np.sin(pa), np.cos(pa)]])
        return w


def tile_definition(center, plane_scale=None, L=None,
                    position_angle=0.0, **kwargs) -> TileDefinition:
    r"""Build a TileDefinition from a SkyCoord (or (ra, dec) in deg).

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      center, plane_scale, position_angle
                   the tangent point, coordinate scale and orientation of the
                   shared plane \Omega   Sec. 2 (sec:model)
      L            the side L of the tile \mathcal T_L   Sec. 2.2 (sec:finite-scene)
    """
    if "pixel_scale" in kwargs:
        raise TypeError(
            "tile_definition(..., pixel_scale=...) was renamed to plane_scale=..."
        )
    if kwargs:
        raise TypeError(
            f"tile_definition() got an unexpected keyword argument {next(iter(kwargs))!r}"
        )
    if plane_scale is None or L is None:
        raise TypeError("tile_definition() requires plane_scale and L")
    try:
        ra, dec = float(center.ra.deg), float(center.dec.deg)
    except AttributeError:
        ra, dec = float(center[0]), float(center[1])
    return TileDefinition(ra, dec, float(plane_scale), int(L),
                          float(position_angle))


def wcs_geometry(exposure_wcs, tile: TileDefinition, shape,
                 margin: float = 0.0, *, fitted: bool = True,
                 origin=(0.0, 0.0), wcs_position_type: str | None = None,
                 wcs_offset_vector=None):
    r"""Place one exposure's pixels on the tile's shared plane.

    exposure_wcs : the exposure's astropy WCS (full distortion).
    shape        : (ny, nx) of the exposure's pixel array.
    origin       : detector coordinates of that array's pixel (0, 0): the
                   geometry's ``detector_positions`` are pixel + origin,
                   in the frame of the exposure's ePSF grid (a subarray
                   cut from a detector passes its corner).  Default 0.
    wcs_position_type : REQUIRED, the WCS position type (what detector
                   position the WCS uses for a star):
                   "gaussian-window-centroid" or "first-moment-centroid"
                   for a WCS fitted to centroids of stars, "chief-ray" for
                   a WCS that uses the reference chief-ray landing point (a
                   simulation; or a WCS fitted by PSF fitting with an STPSF
                   model).  No default: only whoever made the WCS can
                   declare it.  Removed spellings are refused.
    wcs_offset_vector : the exposure's WCS offset vector c, for a centroid
                   type (`undula.io.level2.reference_chief_ray_geometry`
                   measures it).  The geometry is then built on the
                   reference chief-ray projection S = W o H and its type
                   reads "chief-ray".
    margin       : plane border in plane units, POSITIVE OUTWARD: the kept
                   box is [-margin, L + margin).  A NEGATIVE margin
                   SHRINKS the box away from the periodic seam; the default
                   0 places the box up to the seam.
    fitted       : True (default) = these pixels enter a fit, so only
                   ``margin <= 0`` is allowed: a positive margin would keep
                   pixels beyond the tile, which the periodic model wraps.
                   Pass False ONLY for a placement whose own edge is not a
                   fit boundary -- the delivered science cutout, whose tile
                   coverage the caller checks instead. Rectangular reporting
                   uses ``wcs_rectangle_geometry`` and masks outside-tile cells.

    The periodic tile seam receives no special treatment (no gutter and no
    weight taper): every fitted pixel keeps its full weight up to the seam.
    Known limitation: a sky that differs across opposite tile edges asks the
    periodic model for a step between two samples the model treats as
    adjacent; the least-squares compromise rings into the interior as
    ~1/distance, so a static residual can appear away from the seam.

    REPORTING is a separate condition with a separate number: the
    valid delivered pixels must lie on the tile. A native rectangle retains
    its configured size and masks outside-tile cells. This reporting mask
    is not a seam taper or a guarantee against periodic-boundary artifacts.

    Returns ``(geometry, index)``: an ExposureGeometry whose positions
    are the plane coordinates of every exposure pixel landing inside
    the tile box [-margin, L + margin)^2 (with their detector positions
    and the exact mapping Gamma = plane^{-1} o exposure WCS, Eq.
    "detector-to-shared"), and the flat indices of those pixels in the
    exposure array (use them to extract image, variance, and mask values
    in matching order).  The Jacobian stored with the geometry is the
    finite-difference Jacobian at the tile centre, kept as a
    diagnostic (and as the exact linear part when the map is affine).

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      exposure_wcs the exposure's WCS, composed with the gnomonic projection of
                   the shared plane \Omega into \Gamma_e   Eq. 1 (eq:detector-to-shared)
      tile         \Omega and the tile \mathcal T_L   Sec. 2.2 (sec:finite-scene)
      margin, fitted
                   the padding of the periodic tile: "in practice the tile is padded
                   and only its interior is retained"   Sec. 2.2 (sec:finite-scene)
      returns      the geometry: \bm x_i = \Gamma_e(\bm u_i), the detector positions
                   \bm u_i and the map \Gamma_e, through which the effective kernels
                   are transported   Eq. 1 (eq:detector-to-shared),
                   Eq. 4 (eq:kernel-transport), Eq. 7 (eq:science-kernel-transport);
                   the indices of the pixels kept
    Beyond Secs. 2-6: ``wcs_position_type`` and ``wcs_offset_vector`` (no
      paper equation; they align the PSF origin with the WCS; applied in the
      paper's JWST demonstration, Sec. 8.1 (sec:jwst-reduction)); the
      tile-centre Jacobian stored with the geometry (a diagnostic).
    """
    from astropy.wcs import WCS  # noqa: F401  (import check)

    wcs_position_type = normalize_wcs_position_type(
        wcs_position_type, what="wcs_geometry(wcs_position_type=...)")
    margin = float(margin)
    if fitted and margin > 0:
        raise ValueError(
            f"margin={margin:g} keeps fitted pixels beyond the periodic tile "
            "box, which the model wraps to the opposite edge; pass "
            "margin <= 0, or fitted=False for a placement whose own edge is "
            "not a fit boundary (a delivered cutout).")
    plane = tile.plane_wcs()
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    origin = np.asarray(origin, float)
    detector_all = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(float) + origin
    mapping = WCSMapping(exposure_wcs, plane, origin=origin)
    if wcs_offset_vector is not None:
        if wcs_position_type == "chief-ray":
            raise ValueError("a chief-ray WCS uses the landing point itself (eta = r): it "
                             "has no WCS offset vector to apply")
        if wcs_offset_vector.wcs_position_type != wcs_position_type:
            raise ValueError(
                f"the WCS offset vector was measured for a WCS of position type "
                f"{wcs_offset_vector.wcs_position_type!r}, not {wcs_position_type!r}")
        from ..geometry import ReferenceChiefRayMapping
        mapping = ReferenceChiefRayMapping(mapping, wcs_offset_vector)
        wcs_position_type = "chief-ray"
    positions_all = mapping.forward(detector_all)
    px, py = positions_all.T
    inside = ((px > -margin - 0.5) & (px < tile.L + margin - 0.5)
              & (py > -margin - 0.5) & (py < tile.L + margin - 0.5))
    index = np.flatnonzero(inside)
    if index.size == 0:
        raise ValueError("no exposure pixels land on the tile; check tile and WCS")
    positions, detector = positions_all[index], detector_all[index]
    center = mapping.inverse(np.array([[tile.L/2, tile.L/2]]))
    J = mapping.jacobian(center)[0]
    logger.info("wcs_geometry: %d of %d pixels kept (tile box shrunk by "
                "%.1f px, %s), |det J| = %.4f, %s map", index.size, px.size,
                -margin, "fitted" if fitted else "not fitted",
                abs(np.linalg.det(J)),
                "affine" if mapping.is_affine else "non-affine (exact transport)")
    return ExposureGeometry(positions, J, detector_positions=detector,
                            mapping=mapping, wcs_position_type=wcs_position_type), index


def wcs_rectangle_geometry(exposure_wcs, tile: TileDefinition, shape, *,
                           origin=(0.0, 0.0), wcs_position_type: str | None = None,
                 wcs_offset_vector=None):
    """Return a complete native rectangle and its flat in-tile validity mask.

    Positions retain their exact WCS coordinates, including points outside the
    periodic tile; they are never clipped, wrapped, or resampled. The caller
    must intersect the returned mask with detector/DQ validity and pass that
    identical mask to the fitting and physical noise models. Pixels outside
    the tile are reporting placeholders, not observations of the periodic scene.
    Nonfinite WCS positions are rejected because response evaluation needs a
    finite coordinate for every rectangle entry, including masked entries.
    """
    # Reuse the exact WCS mapping and detector-coordinate conventions. Infinite
    # placement margin selects every finite coordinate; it does not authorize
    # statistical weight outside the tile, which the returned mask excludes.
    geometry, index = wcs_geometry(exposure_wcs, tile, shape, margin=np.inf,
                                  fitted=False, origin=origin, wcs_position_type=wcs_position_type,
                                  wcs_offset_vector=wcs_offset_vector)
    size = int(np.prod(shape))
    if index.size != size or not np.array_equal(index, np.arange(size)):
        raise ValueError("the native rectangle contains nonfinite WCS positions")
    positions = geometry.positions
    inside = np.all((positions > -0.5) & (positions < tile.L - 0.5), axis=1)
    if not np.any(inside):
        raise ValueError("no rectangle pixels land on the tile")
    return geometry, inside


#: `effective_psf` pads the stamp by at least this many NATIVE pixels on
#: every side (the pixel box reaches half a pixel beyond the stamp's edge;
#: a charge-diffusion Gaussian of sigma s reaches 6 s more).
EFFECTIVE_PSF_PAD_MIN = 2.0


def effective_psf(stamp, oversample, charge_diffusion=None, *, pad=None) -> np.ndarray:
    r"""Convert an optics-only PSF stamp into an EFFECTIVE PSF stamp.

    Explicit pre-processing utility: the UNDULA transfer builders below
    assume their input stamp already IS the effective PSF (pixel
    integration and detector charge diffusion included, as in empirical
    Anderson-King / photutils ePSFs -- which, however, store oversample^2
    times UNDULA's stamp normalization; see the ePSF convention rule in
    ``undula.io._level2.stamps`` (block comment 'ePSF models')).  Raw
    oversampled optical PSFs (e.g. STPSF/WebbPSF calc_psf OVERSAMP /
    OVERDIST output) are NOT effective PSFs. Supported NIRCam OVERDIST
    must use prepare_stpsf_overdist first: it converts angular density
    pointwise before calling this native-box integrator. STPSF psf_grid files
    are already pixel-integrated (STPSF applies its own native-pixel box) and
    must NOT pass through it.

    stamp            : 2-d detector-coordinate optical profile. This linear
                       operation preserves whatever amplitude/weight convention
                       it receives; it performs no angular-unit conversion.
    oversample       : positive finite scalar or (x, y) sample rates
                       per native detector pixel. Array storage is [y, x].
    charge_diffusion : optional Gaussian charge-diffusion sigma in
                       NATIVE pixels, applied after pixel integration.
    pad              : zero samples added on every side before the
                       convolution; default the reach of the windows,
                       ceil(oversample x max(2, 0.5 + 6 charge_diffusion)),
                       i.e. at least two native pixels.

    Returns the LINEAR convolution: the stamp is zero-padded by ``pad``
    samples on every side and the whole padded array is returned, shape
    (ny + 2 pad, nx + 2 pad), with the SAME geometric centre (so an origin
    given as an offset from the array centre is unchanged; an origin given
    in the input's 0-based coordinates moves by ``pad``).  The light the
    pixel box moves beyond the stamp's edge stays in the padding instead of
    wrapping around at the opposite edge.  Both
    convolutions are applied in the Fourier domain of the padded fine grid
    (zero-phase, no even-box centering shift): the native-pixel top-hat
    becomes sinc(nu_x) sinc(nu_y) and the diffusion a Gaussian factor.
    Both windows equal one at zero frequency, so the sum of the returned
    array equals the stamp sum to rounding, and the stamp's normalization
    is kept (no renormalization happens here).  The
    sampled box has slowly decaying tails; with the default pad the result
    agrees with a pad of a whole stamp width to 6e-10 of the peak on an
    STPSF NIRCam F090W stamp of 101 native px at oversampling 4 (the
    circular convolution: 2.7e-6), and to 1e-6 on a 41-px stamp.

    Paper
    -----
    Sec. 2.1 (sec:reference-pixel), Native-pixel responses on the shared plane.
      stamp        the optical PSF, oversampled
      charge_diffusion
                   the charge diffusion, as a Gaussian of this sigma (native px)
      returns      the effective PSF from which the effective kernel \kappa_i is
                   read: the optical PSF with pixel integration and charge
                   diffusion (the unit conversion excepted)   Eq. 2 (eq:detector-sample)
    Beyond the paper: the models of the two effects (a native-pixel top-hat and a
      Gaussian diffusion, which Sec. 2.1 (sec:reference-pixel) names without
      modelling) and the zero padding ``pad``.
    """
    stamp = np.asarray(stamp, float)
    if stamp.ndim != 2:
        raise ValueError(f"PSF stamp must be 2-d, got shape {stamp.shape}")
    from ..response import _sampling_xy
    os_x, os_y = _sampling_xy(oversample)
    if charge_diffusion is not None and (not np.isfinite(charge_diffusion)
                                         or charge_diffusion < 0):
        raise ValueError("charge_diffusion must be finite and nonnegative")
    if pad is None:
        reach = max(EFFECTIVE_PSF_PAD_MIN, 0.5 + 6.0 * float(charge_diffusion or 0.0))
        px, py = int(math.ceil(os_x * reach)), int(math.ceil(os_y * reach))
    else:
        px, py = np.broadcast_to(np.asarray(pad), (2,))
        if px != int(px) or py != int(py) or min(px, py) < 0:
            raise ValueError("pad must be nonnegative integer scalar or (x, y)")
        px, py = int(px), int(py)
    padded = np.pad(stamp, ((py, py), (px, px)))
    ny, nx = padded.shape
    # Detector frequencies use the actual axis sampling. The sinc box has
    # physical width 1 on both axes even when their fine-grid steps differ.
    fx = np.fft.fftfreq(nx)[None, :] * os_x
    fy = np.fft.fftfreq(ny)[:, None] * os_y
    window = np.sinc(fx) * np.sinc(fy)
    if charge_diffusion is not None:
        s = float(charge_diffusion)
        window = window * np.exp(-2 * np.pi**2 * s**2 * (fx**2 + fy**2))
    return np.fft.ifft2(np.fft.fft2(padded) * window).real


def epsf_transfer(stamp, oversample, center=None, *,
                  psf_gauge=None,
                  rank=None, tol=1e-4,
                  build_grid=12) -> EPSFTransfer:
    r"""Build a transfer from one constant effective PSF.

    Samples contain e_r times detector fine-cell area. The source position, the
    reference chief-ray landing point, is the array centre; ``center`` may only
    repeat that centre. Raw STPSF stamps need their instrument recipe first
    (the pixel window, once). The geometry must already be the reference
    chief-ray projection (WCS position type "chief-ray"). No array is
    normalized, integrated or shifted by this adapter. The division by the
    geometric solid angle enters the complete kernel during construction.

    Paper: detector-sample defines the complete receiving-pixel response;
    kernel-transport composes it with the inverse detector-to-plane map,
    K_i = kappa_i o Gamma_a^{-1}.
    ``rank``, ``tol`` and ``build_grid`` control static-transfer-compression.
    """
    return EPSFTransfer(stamp, oversample, center=center,
                        psf_gauge=psf_gauge,
                        rank=rank, tol=tol, grid=build_grid)


def gridded_epsf_transfer(stamps, grid_x, grid_y, oversample, exposure_wcs=None,
                          tile: TileDefinition | None = None, rank=None, tol=1e-4,
                          center=None, build_grid=12, *,
                          psf_gauge=None, extrapolation="raise",
                          source_field_bounds=None,
                          origin=(0.0, 0.0),
                          thin_at=8000) -> "VaryingTransfer":
    r"""Build a varying transfer from integrated WCS-referenced profiles.

    ``grid_x`` and ``grid_y`` identify the physical tensor-grid nodes.
    Interpolation uses physical source coordinates under the common calibrated
    geometry. All arrays retain their chief-ray anchors and original amplitude.
    A finite array must not be divided by its sum.

    ``exposure_wcs`` and ``tile`` optionally supply the detector-to-plane map.
    ``origin`` is that map's detector offset, not a PSF reference correction.
    ``extrapolation='raise'`` requires source support within the field grid;
    'nearest' requires ``source_field_bounds=((xmin,xmax),(ymin,ymax))`` in
    the grid's geometric frame and continues only beyond that calibrated
    pixel-center span, within the derived prepared-support halo. On-detector
    field coverage remains mandatory. ``center`` can only repeat
    the array centre. The geometric solid angles stay with the pixels.

    Paper: detector-sample, kernel-transport and static-transfer-compression
    define the response, transport and numerical representation respectively.
    """
    stamps_arr = np.asarray(stamps, float)
    if stamps_arr.ndim != 4:
        raise ValueError(f"stamps must be (len(grid_y), len(grid_x), ny, nx), "
                         f"got {stamps_arr.shape}")
    mapping = None
    if exposure_wcs is not None:
        if tile is None:
            raise ValueError("exposure_wcs needs the tile to define the map")
        mapping = WCSMapping(exposure_wcs, tile.plane_wcs(), origin=origin)
    origins = None if center is None else np.array([float(center[0]),
                                                     float(center[1])])
    return GriddedEPSFTransfer(stamps_arr, grid_x, grid_y, oversample, origins=origins,
                               mapping=mapping,
                               psf_gauge=psf_gauge, extrapolation=extrapolation,
                               source_field_bounds=source_field_bounds,
                               rank=rank,
                               tol=tol, grid=build_grid, thin_at=thin_at)
