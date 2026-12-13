"""Placing a level-2 exposure on the tile (`undula.io.level2`).

The tile of an exposure (`tile_from_exposure`), `PlacedExposure` and
`place_exposure`, with the detector offset, the geometric solid angles and the
check that a box is covered.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ...geometry import (
    WCS_TYPE_HELP,
    ExposureGeometry,
    _wcs_pixel_solid_angle,
    normalize_wcs_position_type,
)
from ..adapters import TileDefinition, tile_definition, wcs_geometry, wcs_rectangle_geometry
from .exposure import Level2Exposure

logger = logging.getLogger("undula.io.level2")


#: tile_from_exposure refuses a pixel grid whose axes are skewed by more
#: than this (degrees; NIRCam's linear terms: at most 0.25 deg) ...
SKEW_MAX_DEG = 1.0
#: ... or whose axis scales differ by more than this fraction (NIRCam:
#: at most 0.6 %): the 'pixel-grid' orientation and the workflow's radii
#: in plane units assume a near-square, near-orthogonal grid.
ASPECT_MAX = 0.02


def tile_from_exposure(
    exp: Level2Exposure, ra, dec, L, orientation="north", plane_scale=None, **kwargs
) -> TileDefinition:
    r"""The shared plane centred on (ra, dec): plane unit = the exposure's
    native pixel scale and north-up axes by default ('north'). The generic
    adapter also accepts an explicit 'pixel-grid' orientation. Delivered arrays
    always retain their native detector grid, independently of the shared plane.
    East-left parity is required.

    Guards: the WCS axes must be (RA, Dec) in that order -- a
    solution with swapped or non-equatorial axes defeats both the angle
    formula and the parity test; the pixel grid's linear terms may be
    skewed by at most ``SKEW_MAX_DEG`` and its two axis scales may differ
    by at most ``ASPECT_MAX`` for the explicit 'pixel-grid' approximation.
    North-up placement uses the exact WCS and does not impose those two
    approximation guards. Axis order, parity, and native scale checks remain.
    ``plane_scale`` may only restate the exposure's own scale: another
    plane unit would break the workflow's detector-pixel offset arithmetic
    (distances = cutout pixel offsets x the plane-unit scale); build such
    a tile with `undula.io.tile_definition` directly.  (A fitted flux does
    not depend on the plane unit: the kernel is divided by the geometric
    solid angle of the receiving pixel in steradians.)

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      ra, dec, orientation
                   the tangent point and orientation of the shared plane \Omega
                   Sec. 2 (sec:model)
      L            the side L of the tile \mathcal T_L   Sec. 2.2 (sec:finite-scene)
      returns      \Omega, with the exposure's native pixel as its coordinate scale;
                   its gnomonic projection enters every \Gamma_e
                   Eq. 1 (eq:detector-to-shared)
    """
    if "pixel_scale" in kwargs:
        raise TypeError(
            "tile_from_exposure(..., pixel_scale=...) was renamed to plane_scale=..."
        )
    if kwargs:
        raise TypeError(
            f"tile_from_exposure() got an unexpected keyword argument {next(iter(kwargs))!r}"
        )
    if orientation not in {"north", "pixel-grid"}:
        raise ValueError("orientation must be north or pixel-grid")
    w = exp.wcs
    ct = getattr(getattr(w, "wcs", None), "ctype", None)
    if ct is not None:
        c1, c2 = str(ct[0]).upper(), str(ct[1]).upper()
        if not (c1.startswith("RA") and c2.startswith("DEC")):
            raise ValueError(
                f"exposure WCS axes are ({ct[0]!r}, {ct[1]!r}); the tile convention "
                "needs (RA, Dec) on axes (1, 2) -- swapped or non-equatorial axes "
                "defeat the orientation formula and the parity test")
    cd = w.pixel_scale_matrix
    if np.linalg.det(cd) > 0:
        raise ValueError(
            "exposure WCS has east-right parity; the tile convention assumes east-left"
        )
    a, b = np.asarray(cd, float)[:, 0], np.asarray(cd, float)[:, 1]
    na, nb = float(np.hypot(*a)), float(np.hypot(*b))
    skew = float(np.degrees(np.arcsin(min(1.0, abs(float(a @ b)) / (na * nb)))))
    aspect = na / nb - 1.0
    if orientation == "pixel-grid" and (skew > SKEW_MAX_DEG or abs(aspect) > ASPECT_MAX):
        raise ValueError(
            f"exposure pixel grid is skewed by {skew:.3f} deg with axis-scale ratio "
            f"{1 + aspect:.4f} (limits {SKEW_MAX_DEG:g} deg, {ASPECT_MAX:.0%}): the "
            "'pixel-grid' tile orientation and the plane-unit arithmetic assume a "
            "near-square, near-orthogonal pixel grid")
    if plane_scale is not None and abs(float(plane_scale) / exp.pixel_scale - 1.0) > 1e-9:
        raise ValueError(
            f"plane_scale={plane_scale!r} differs from the exposure's {exp.pixel_scale:.6g} "
            "arcsec: a different plane unit breaks the workflow's plane-offset arithmetic "
            "(cutout pixel offsets x the plane scale); build such a tile with "
            "undula.io.tile_definition directly")
    logger.info("tile_from_exposure: pixel grid skew %.3f deg, axis-scale ratio %.4f",
                skew, 1 + aspect)
    pa = float(np.degrees(np.arctan2(cd[0, 1], cd[1, 1]))) if orientation == "pixel-grid" else 0.0
    return tile_definition((ra, dec), plane_scale or exp.pixel_scale, int(L), position_angle=pa)


@dataclass
class PlacedExposure:
    r"""An exposure's pixels on the tile: flat vectors (``shape`` None) or a
    rectangular cutout (``shape`` = (ny, nx)) whose outside-tile and
    off-detector cells have zero statistical weight.  ``geometry`` is the ExposureGeometry (with
    the exact
    detector-to-plane map and detector positions in the frame of the full
    detector, offset ``detector_origin`` from the subarray); ``index`` the
    flat indices into the (sub)array the vectors were taken from.

    `reference_exposure` / `science_exposure` build the exposures the fits
    consume, carrying BOTH covariances of the image: ``noise`` = the
    scene-independent variance ``var_scene_independent`` (Sigma~ / Xi~ of
    Eq. "practical-input-covariance-components"; it weights the fit) and
    ``physical_noise`` = the physical variance ``var_phys`` (the diagonal
    of Sigma / Xi of Eq. "physical-noise-covariances", floored at the
    scene-independent one by `noise_split`). The variance field names
    distinguish the physical and fit-weighting covariances.

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      image        the pixel vector R_i (reference) or S_\ell (science)
                   Eq. 13 (eq:R-finite), Eq. 14 (eq:S)
      var_scene_independent
                   the diagonal of \widetilde\Sigma or \widetilde\Xi
                   Eq. 60 (eq:practical-input-covariance-components)
      var_phys     the diagonal of \Sigma or \Xi   Eq. 43 (eq:physical-noise-covariances)
      mask         the valid pixels   Sec. 2 (sec:model)
      geometry     \bm x_i = \Gamma_e(\bm u_i), \bm u_i and \Gamma_e
                   Eq. 1 (eq:detector-to-shared)
    """

    image: np.ndarray
    var_scene_independent: np.ndarray
    var_phys: np.ndarray
    mask: np.ndarray
    geometry: ExposureGeometry
    index: np.ndarray
    shape: tuple | None
    box: tuple  # (x0, x1, y0, y1) of the subarray in the exposure
    header: object  # WCS header of the subarray (astropy Header)
    target_xy: tuple  # (x, y) of the tile centre in the subarray, 0-based
    n_masked: int
    detector_origin: tuple = (0.0, 0.0)  # full-detector (x, y) of the subarray's pixel (0, 0)
    coverage: float | None = None  # fraction of the fitted tile box the placed pixels cover
    n_off_detector: int = 0  # rectangular reporting pixels with no detector sample
    n_off_tile: int = 0  # rectangle pixel centers outside the periodic tile

    def noise_models(self):
        r"""``(noise, physical_noise)``: DiagonalNoise(var_scene_independent,
        mask) and DiagonalNoise(var_phys, mask) (masked entries of the
        physical map carry a positive placeholder; the mask gives them zero
        weight).

        Paper
        -----
        Sec. 3.5 (sec:practical-v), Scene-Independent Whitening.
          returns      noise: the diagonal of \widetilde\Sigma or \widetilde\Xi
                       Eq. 60 (eq:practical-input-covariance-components);
                       physical_noise: the diagonal of \Sigma or \Xi
                       Eq. 43 (eq:physical-noise-covariances)
        """
        from ...noise import DiagonalNoise

        noise = DiagonalNoise(self.var_scene_independent, mask=self.mask)
        physical = DiagonalNoise(np.where(self.mask, self.var_phys, 1.0), mask=self.mask)
        return noise, physical

    def reference_exposure(self, transfer):
        """A `ReferenceExposure` with ``noise`` and ``physical_noise``."""
        from ...reference import ReferenceExposure

        noise, physical = self.noise_models()
        return _with_physical_noise(
            ReferenceExposure,
            dict(image=self.image, geometry=self.geometry, transfer=transfer, noise=noise),
            physical, "reference")

    def science_exposure(self, transfer, transient_transfer=None):
        """A ScienceExposure with the placed image and both variance models."""
        from ...difference import ScienceExposure

        noise, physical = self.noise_models()
        image = self.image.reshape(self.shape) if self.shape is not None else self.image
        return _with_physical_noise(
            ScienceExposure,
            dict(image=image, geometry=self.geometry, transfer=transfer, noise=noise,
                 transient_transfer=transient_transfer),
            physical, "science")


def _with_physical_noise(cls, kwargs, physical, role):
    """Construct the current exposure API with its required physical variance."""
    return cls(**kwargs, physical_noise=physical)


def _box_wcs(w, x0, x1, y0, y1):
    """The WCS of the pixel box ``[y0:y1, x0:x1]`` of ``w``: its pixel (0, 0) is
    pixel (x0, y0) of ``w``, also when the box starts beyond the detector edge
    (x0 or y0 negative: a delivered cutout at the edge).

    ``w[y0:y1, x0:x1]`` cannot be used for such a box.  Since astropy 8.0.2 a
    negative start counts from the far end of the axis, as for NumPy arrays,
    which moved the box by the detector's size; before, astropy shifted the
    reference pixel by the start itself.  So the slice starts at the edge, and
    the rest of the offset moves the reference pixels exactly as astropy's slice
    does: CRPIX, the SIP reference pixel and the CRVAL of the distortion tables.
    """
    from astropy.wcs import Sip

    sub = w[slice(max(y0, 0), y1), slice(max(x0, 0), x1)]
    before = (max(-x0, 0), max(-y0, 0))      # pixels the box starts before the edge
    if any(before):
        for axis, d in enumerate(before):
            sub.wcs.crpix[axis] += d
            for table in (sub.cpdis1, sub.cpdis2, sub.det2im1, sub.det2im2):
                if table is not None:
                    table.crval[axis] += d
        if sub.sip is not None:
            sub.sip = Sip(sub.sip.a, sub.sip.b, sub.sip.ap, sub.sip.bp,
                          np.asarray(sub.sip.crpix, float) + np.asarray(before, float))
    return sub


def _detector_offset(exp) -> tuple:
    """(x, y) of the SCI array's pixel (0, 0) on the full detector: the JWST
    subarray start SUBSTRT1/2 (1-based) minus one; (0, 0) when absent."""
    out = []
    for key in ("SUBSTRT1", "SUBSTRT2"):
        v = None
        for hd in (exp.header_primary, exp.header_sci):
            if hd is not None and key in hd:
                v = hd[key]
                break
        out.append(float(v) - 1.0 if v is not None else 0.0)
    return tuple(out)


def _geometric_solid_angle_model(exp, tile, detector_origin):
    """Return Omega_geo(u) in steradians and its Level-2 calibration provenance.

    Omega_geo(u) is the solid angle of a virtual pixel centred at u,
    independent of the tile. Calibrated SCI and ERR remain untouched.
    PHOTMJSR is recorded for provenance and never reapplied.

    With AREA, Omega_geo,i = AREA[i] x PIXAR_SR at native pixel centres.
    Between centres, Omega_geo(u) = I[AREA](u) x PIXAR_SR with bilinear
    interpolation of AREA. A lone PIXAR_SR is never expanded into a constant
    map. Dividing by Omega_geo,i gives the pixelwise sky-solid-angle unit
    conversion of Sec. 2.1 (sec:reference-pixel).

    When ``exp.area is None`` (e.g. Roman WFI Level-2 or FITS without AREA),
    ``_wcs_pixel_solid_angle`` integrates ``exp.wcs`` directly without composing
    the offset map ``H: r -> r + c(r)``. Using ``exp.wcs`` directly is exact for
    a chief-ray WCS. For a centroid-type WCS, this omits only the map's shift
    and local stretch. Across tested Roman WFI F106 and JWST NIRCam F090W
    detectors (including full-detector corners), this fallback kept the relative
    solid-angle error < 0.01% for Roman WFI F106 and < 0.04% for JWST NIRCam
    F090W. Real JWST Level-2 products supply AREA x PIXAR_SR and bypass it.
    """
    offset = np.asarray(detector_origin, float)
    ny, nx = exp.shape
    probe = np.stack(np.meshgrid(np.linspace(0, nx-1, 3),
                                 np.linspace(0, ny-1, 3)), -1).reshape(-1, 2)
    wcs_solid_angles = _wcs_pixel_solid_angle(exp.wcs, probe)
    record = dict(geometric_solid_angle_units="sr",
                  transport_area="separate detector-to-plane Jacobian",
                  photometric_scale_reapplied=False,
                  calibration={k: exp.meta.get(k) for k in
                               ("PIXAR_SR", "PIXAR_A2", "PHOTMJSR", "S_PHOTOM",
                                "R_AREA", "R_PHOTOM", "CRDS_CTX")})
    if exp.area is None:
        def Omega_geo(u):
            return _wcs_pixel_solid_angle(exp.wcs, np.asarray(u) - offset)
        record.update(source="WCS native-pixel spherical footprint",
                      wcs_solid_angle_range_sr=[float(wcs_solid_angles.min()),
                                                float(wcs_solid_angles.max())])
        if exp.pixar_sr is not None:
            record["wcs_to_average_pixar_ratio_range"] = (
                np.array([wcs_solid_angles.min(), wcs_solid_angles.max()])
                / exp.pixar_sr).tolist()
    else:
        from scipy.ndimage import map_coordinates
        a = np.asarray(exp.area, float)
        if a.shape != exp.shape or not np.all(np.isfinite(a)) or np.any(a <= 0):
            raise ValueError("AREA must match SCI and contain positive finite relative pixel areas")
        if exp.pixar_sr is None or not np.isfinite(exp.pixar_sr) or exp.pixar_sr <= 0:
            raise ValueError("a calibrated AREA image requires positive finite PIXAR_SR")
        def sample(p):
            return (map_coordinates(a, [p[:, 1], p[:, 0]], order=1,
                                    mode="nearest", prefilter=False) * exp.pixar_sr)
        def Omega_geo(u):
            return sample(np.asarray(u) - offset)
        ratios = sample(probe) / wcs_solid_angles
        record.update(source="AREA times PIXAR_SR",
                      interpolation="bilinear between native centers; nearest boundary extension",
                      area_to_wcs_ratio_range=[float(ratios.min()), float(ratios.max())],
                      area_to_wcs_max_relative_difference=float(np.max(abs(ratios-1))))
        # Report the measured consistency; there is no invented universal
        # calibration tolerance or rescaling of either the image or AREA.
        logger.info("AREA x PIXAR_SR / WCS footprint range %.9g to %.9g",
                    ratios.min(), ratios.max())
    return Omega_geo, record


def place_exposure(
    exp: Level2Exposure,
    tile: TileDefinition,
    mask,
    var_scene_independent=None,
    var_phys=None,
    cutout=None,
    margin_px=None,
    wcs_position_type=None,
    wcs_offset_vector=None,
) -> PlacedExposure:
    r"""Map an exposure onto the tile plane.

    var_scene_independent, var_phys : the scene-independent and physical
             variances of `noise_split` (image shape).
    cutout : None -> every exposure pixel that lands on the tile, as
             flat vectors (references, and science members that are not
             differenced); an int S -> an S x S cutout centred on the tile
             centre (the differenced science exposure: delivered images keep
             its native grid). Pixels outside the tile or beyond the detector
             footprint remain on this reporting grid but are masked in both
             covariance models and have zero statistical weight;
             they are not fabricated detector measurements.
    margin_px : half-side (exposure pixels) of the box searched for the
             flat placement; default large enough to cover the tile at any
             rotation (L, or L x the plane-to-exposure pixel ratio / sqrt 2
             when the exposure pixel is much finer than the plane unit).
             TILE COVERAGE CHECK: if the box, rather than the
             exposure's own edge, cuts pixels that land on the fitted tile
             box, the placement raises instead of silently truncating it.
    wcs_position_type : the WCS position type recorded on the geometry:
             "gaussian-window-centroid" or "first-moment-centroid"
             for a WCS fitted to centroids of stars, "chief-ray" for a WCS
             that uses the reference chief-ray landing point (a simulation;
             or a WCS fitted by PSF fitting with an STPSF model).  NO
             default: this argument, else the type given to `read_level2`;
             neither raises.
    wcs_offset_vector : the WCS offset vector c of this exposure
             (`undula.io.level2.reference_chief_ray_geometry`), for a
             centroid type: the geometry is then built on the reference
             chief-ray projection S = W o H and its type reads "chief-ray".

    The geometry carries the exact detector-to-plane map with detector
    positions in the frame of the full detector: subarray
    pixel + (box corner + the product's SUBSTRT offset), the frame of an
    STPSF ePSF grid (``detector_origin``).

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      tile         the shared plane \Omega and the tile \mathcal T_L
                   Sec. 2.2 (sec:finite-scene)
      mask         the valid pixels   Sec. 2 (sec:model)
      var_scene_independent, var_phys
                   the diagonals of \widetilde\Sigma / \widetilde\Xi and of \Sigma / \Xi
                   Eq. 60 (eq:practical-input-covariance-components),
                   Eq. 43 (eq:physical-noise-covariances)
      cutout       the grid of the differenced science exposure, to which the
                   difference image is registered   Sec. 3.1 (sec:operator)
      returns      the pixel vectors on the plane, \bm x_i = \Gamma_e(\bm u_i)
                   Eq. 1 (eq:detector-to-shared)
    Beyond Secs. 2-6: ``wcs_position_type`` (no paper equation; it serves
      the consistency of the PSF's origin with the WCS) and
      ``wcs_offset_vector`` (both applied in the paper's JWST
      demonstration, Sec. 8.1 (sec:jwst-reduction)) and
      ``margin_px`` (the placement's search box).
    """
    if var_scene_independent is None or var_phys is None:
        raise TypeError("place_exposure needs var_scene_independent and var_phys "
                        "(the two variances of noise_split)")
    wcs_position_type = normalize_wcs_position_type(wcs_position_type, allow_none=True,
                                    what="place_exposure(wcs_position_type=...)")
    own = getattr(exp, "wcs_position_type", None)
    if wcs_position_type is None:
        wcs_position_type = own
    elif own is not None and own != wcs_position_type:
        raise ValueError(f"place_exposure(wcs_position_type={wcs_position_type!r}) contradicts "
                         f"the WCS position type {own!r} given to read_level2 for {exp.path}")
    if wcs_position_type is None:
        raise ValueError(
            f"place_exposure: the WCS position type of {exp.path} is not declared.  Pass "
            f"wcs_position_type= here or to read_level2: {WCS_TYPE_HELP}.  There is no "
            "default: only whoever made the WCS can say "
            "which detector position it uses for a star")
    w = exp.wcs
    from astropy.coordinates import SkyCoord
    center = SkyCoord(tile.center_ra, tile.center_dec, unit="deg", frame="icrs")
    x, y = w.world_to_pixel(center)
    x, y = float(x), float(y)
    ny, nx = exp.shape
    if wcs_offset_vector is not None:
        detector_offset = np.asarray(_detector_offset(exp), float)
        chief_ray = (
            wcs_offset_vector.inverse(np.array([[x, y]]) + detector_offset)[0] - detector_offset
        )
        x, y = float(chief_ray[0]), float(chief_ray[1])
    xi, yi = int(round(x)), int(round(y))
    if cutout is not None:
        side_cutout = int(cutout)
        if side_cutout <= 0:
            raise ValueError('cutout must have a positive side length')
        y0, x0 = yi - side_cutout // 2, xi - side_cutout // 2
        y1, x1 = y0 + side_cutout, x0 + side_cutout
        if min(y1, ny) <= max(y0, 0) or min(x1, nx) <= max(x0, 0):
            raise ValueError('the science cutout has no overlap with the detector')
    else:
        if margin_px:
            half_box = int(margin_px)
        else:
            # the tile's half-diagonal in exposure pixels is (L / sqrt 2) scale_ratio
            # with scale_ratio = plane / exposure pixel scale; L covers it up to sqrt 2
            scale_ratio = float(tile.plane_scale) / float(exp.pixel_scale)
            half_box = (int(tile.L) if scale_ratio <= np.sqrt(2.0)
                        else int(np.ceil(tile.L * scale_ratio / np.sqrt(2.0))) + 2)
        y0, y1 = max(yi - half_box, 0), min(yi + half_box, ny)
        x0, x1 = max(xi - half_box, 0), min(xi + half_box, nx)
    sl = (slice(y0, y1), slice(x0, x1))
    wsub = _box_wcs(w, x0, x1, y0, y1)
    sx0, sy0 = _detector_offset(exp)
    origin = (float(x0) + sx0, float(y0) + sy0)
    if cutout is not None:
        geom, in_tile = wcs_rectangle_geometry(
            wsub, tile, shape=(y1-y0, x1-x0), origin=origin, wcs_position_type=wcs_position_type,
            wcs_offset_vector=wcs_offset_vector)
        idx = np.arange(geom.nsamp)
    else:
        geom, idx = wcs_geometry(wsub, tile, shape=(y1 - y0, x1 - x0), margin=0.0,
                                 origin=origin, wcs_position_type=wcs_position_type,
            wcs_offset_vector=wcs_offset_vector)
        _check_box_coverage(wsub, tile, (y1 - y0, x1 - x0), (x0, x1, y0, y1), (nx, ny),
                            0.0, mapping=geom.mapping, origin=origin)
    geom._geometric_solid_angle, geom.area_provenance = _geometric_solid_angle_model(
        exp, tile, (sx0, sy0))
    # Keep the full reporting grid, including unobserved detector-edge cells.
    # Only the actual detector intersection is copied: negative array slices
    # must never wrap around and import pixels from the opposite detector edge.
    n_off_detector = 0
    if cutout is not None:
        ax0, ax1 = max(x0, 0), min(x1, nx)
        ay0, ay1 = max(y0, 0), min(y1, ny)
        source = (slice(ay0, ay1), slice(ax0, ax1))
        destination = (slice(ay0-y0, ay1-y0), slice(ax0-x0, ax1-x0))
        n_off_detector = (y1-y0)*(x1-x0) - (ay1-ay0)*(ax1-ax0)

        def sel(a):
            a = np.asarray(a)
            padded = np.zeros((y1-y0, x1-x0), dtype=a.dtype)
            padded[destination] = a[source]
            return padded.ravel()[idx]
    else:
        sel = lambda a: np.asarray(a)[sl].ravel()[idx]  # noqa: E731
    in_tile = in_tile if cutout is not None else np.ones(idx.size, dtype=bool)
    on_detector = sel(np.ones(exp.shape, dtype=bool)).astype(bool)
    m = sel(mask).astype(bool) & in_tile & on_detector
    geom = geom.with_receiver_mask(m)
    img = np.where(m, sel(exp.sci), 0.0)
    # Every fitted pixel keeps its full weight up to the tile seam.
    var_si = np.where(m, sel(var_scene_independent), 1.0)
    vp = np.where(m, sel(var_phys), 0.0)
    # covered fraction of the fitted tile box (plane units^2 per pixel = |det J|)
    area = abs(float(np.linalg.det(geom.jacobian))) * int(np.count_nonzero(in_tile & on_detector))
    side = float(tile.L)
    coverage = float(min(1.0, area / side**2)) if side > 0 else None
    logger.info("place_exposure: %d pixels, %.1f%% of the %s tile box", idx.size,
                100 * (coverage or 0.0), "fitted" if cutout is None else "whole")
    return PlacedExposure(
        img,
        var_si,
        vp,
        m,
        geom,
        idx,
        (y1 - y0, x1 - x0) if cutout is not None else None,
        (x0, x1, y0, y1),
        wsub.to_header(relax=True),
        (x - x0, y - y0),
        int((~m).sum()),
        origin,
        coverage,
        n_off_detector,
        int(np.count_nonzero(~in_tile)),
    )


def _check_box_coverage(wsub, tile, shape, box, full_shape, margin, *, mapping=None, origin=(0,0)):
    """Raise when the placement box -- not the exposure's own edge -- cuts
    pixels that land on the fitted tile box (preventing silent truncation): every
    box-edge row / column interior to the exposure array must map outside the
    kept box [margin - 0.5, L - margin - 0.5)."""
    ny, nx = shape
    x0, x1, y0, y1 = box
    NX, NY = full_shape
    edges = []
    if x0 > 0:
        edges.append((np.zeros(ny), np.arange(ny)))
    if x1 < NX:
        edges.append((np.full(ny, nx - 1.0), np.arange(ny)))
    if y0 > 0:
        edges.append((np.arange(nx), np.zeros(nx)))
    if y1 < NY:
        edges.append((np.arange(nx), np.full(nx, ny - 1.0)))
    if not edges:
        return
    ex = np.concatenate([e[0] for e in edges]).astype(float)
    ey = np.concatenate([e[1] for e in edges]).astype(float)
    if mapping is None:
        px, py = tile.plane_wcs().world_to_pixel(wsub.pixel_to_world(ex, ey))
    else:
        px, py = mapping.forward(np.stack((ex, ey), axis=1) + origin).T
    margin = float(margin)
    inside = ((px > margin - 0.5) & (px < tile.L - margin - 0.5)
              & (py > margin - 0.5) & (py < tile.L - margin - 0.5))
    if np.any(inside):
        raise ValueError(
            f"place_exposure: the {nx}x{ny} placement box truncates the tile coverage "
            f"({int(inside.sum())} box-edge pixels land on the fitted tile box): pass a "
            "larger margin_px (the exposure's pixels are finer than the plane's, or the "
            "WCS is strongly distorted)")
