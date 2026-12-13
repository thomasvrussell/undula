"""Reading and preparing PSF stamps (`undula.io.level2`).

The ePSF conventions and the stamp checks (pixel integration, normalization,
`check_stamp_sums`), the STPSF product metadata and the PSF and WCS types,
and the prepared-response inputs (`_prepared_input`, `_prepared_transfer`,
`_reload_prepared`) that the transfer builders use.
"""

from __future__ import annotations

import logging
import os
import re

import numpy as np

from ...geometry import normalize_wcs_position_type
from ...response import PSF_GAUGES, PSF_TYPE_HELP, EPSFTransfer, GriddedEPSFTransfer, _sampling_xy

logger = logging.getLogger("undula.io.level2")


#: Diagnostic threshold for differences between finite prepared-profile sums.
#: A difference can reflect support or response shape; it is not by itself
#: evidence of a multiplicative calibration error and is never normalized away.
STAMP_SUM_SPREAD_MAX = 1e-3


# ------------------------------------------------------------ ePSF models
#
# Physical response and storage conventions.
# Core stamp entries are P(delta) * hx * hy, where P is a fine-grid
# native-pixel-integrated unit-source response. Quadrature area is storage,
# not an additional physical pixel integration. Unequal hx/hy are retained.
# A finite stamp need not enclose the whole source: preserving its amplitude
# preserves its missing wings. The upper sum guard is only a scale check.
#
# A NIRCam OVERDIST stamp holds the shares of its OVERSAMP cells (the
# space-telescope note's Figure 8: P_OD). prepare_stpsf_overdist multiplies
# them by the local sky area ratio omega_SIAF / Omega_OS at every cell, which
# gives the no-pixel effective PSF, applies the pixel window once, which gives
# the effective PSF e_r, and stores e_r times the detector fine-cell area. It
# keeps the effects already supplied by OVERDIST; the area ratio after those
# effects is the adopted ordering approximation. The result is never
# normalized by a finite total. The division by the geometric solid angle
# Omega_geo enters separately at the core, through
# geometry.geometric_solid_angle, after the pixel window. It is not
# mapping.area, which stays in the transport numerator. SCI/ERR retain their
# calibrated units and PHOTMJSR is not repeated.
#
# Existing STPSF grids were already smoothed with an integer Box2DKernel.
# Preserve that legitimate input route without a second integration, record
# its legacy convention and physical_calibration_validated=False, and do not
# silently claim it realizes the raw-OVERDIST physical preparation contract.
#
# * "stpsf-psf-grid": an STPSF / WebbPSF ``psf_grid`` FITS cube (DET_YX{i} keys;
#   stpsf.gridded_library.CreatePSFLibrary).  STPSF convolves every fiducial with
#   the native-pixel box (Box2DKernel(width=oversample)) and multiplies it by
#   oversample^2 "as expected by photutils.GriddedPSFModel"; the file then stores
#   the photutils model's data, SORTED by (y, x), y first, while the DET_YX{i} =
#   "(y, x)" keys stay in STPSF's computation order.  Slab k is therefore the
#   fiducial at the k-th position of the (y, x)-sorted list, which is how
#   photutils' webbpsf_reader read the file up to photutils 3.0 (checked on an
#   STPSF 2.1.0 grid against the in-memory model: exact).  stpsf.utils.
#   to_griddedpsfmodel, and webbpsf_reader from photutils 3.1 on, pair slab i
#   with DET_YX{i} and transpose the off-diagonal fiducials (STPSF 2.3.1 still
#   writes the files this way); pass such a file by its path, not as a
#   photutils model read from it.  Read as pixel-integrated, the stamps
#   divided by oversample^2.
# * "photutils": a photutils GriddedPSFModel or ImagePSF-like object (``data`` and
#   ``oversampling``): an ePSF by definition (pixel-integrated) whose array sums to
#   the product of the oversampling factors times the enclosed energy (photutils'
#   evaluate returns flux x the interpolated value).  Read as pixel-integrated,
#   divided by that product.
# * "arrays": npz, mapping, tuple, 2-d array or EPSFGrid, taken in UNDULA's
#   convention as given; the caller declares ``pixel_integrated`` (default False:
#   an optics-level stamp such as STPSF's OVERSAMP / OVERDIST extensions), or a
#   mapping / npz carries a ``pixel_integrated`` flag.
# * "stpsf-calc-psf": a single-stamp FITS file from STPSF's calc_psf, read by its
#   extension: OVERSAMP / OVERDIST are optics-level (not pixel-integrated),
#   DET_SAMP / DET_DIST detector-sampled (pixel-integrated at oversampling 1;
#   poppy writes OVERSAMP = 1 into their headers); also the ``.npz`` grid of raw
#   calc_psf stamps that `undula.io.write_epsf_grid` writes (``pixel_integrated``
#   False: optics-level), which the loaders hand to the instrument's recipe.
# * "stpsf-prepared": the output of an STPSF recipe (`undula.io.prepare_stpsf_overdist`,
#   `prepare_stpsf_grid`, `prepare_stpsf_roman`, `prepare_stpsf_roman_grid`): the
#   effective PSF e_r with the pixel window in it once, times the detector fine-cell
#   area; it cannot receive the pixel window a second time.
#
# Pixel integration: ``pixel_integrated=None`` (default) takes the convention of
# the input.  A declaration contradicting a psf_grid, a photutils input or a
# mapping's own flag raises (the pixel window would be applied twice, or the stamp
# read as optics-level); one contradicting an STPSF calc_psf extension warns.
# Normalization: see `_normalization`.
#
# The PSF type: every PSF array declares which point of a star's image its
# origin is.  An STPSF product declares it through its own header
# (`_stpsf_product`: the chief ray at the array centre); any other input needs
# ``psf_gauge``; an undeclared type raises.

#: The ePSF conventions the loaders record (see the rule above).
EPSF_CONVENTIONS = ("stpsf-psf-grid", "photutils", "arrays", "stpsf-calc-psf", "stpsf-prepared")

#: Default upper input-scale guard after storage conversion.
#: This five-percent allowance is configurable, not a photometric accuracy
#: guarantee, a universal brightness normalization or a missing-wing repair.
STAMP_SUM_MAX = 1.05

_SELF_DESCRIBING = ("stpsf-psf-grid", "photutils", "stpsf-prepared")
_OPTICS_EXTENSIONS = ("OVERSAMP", "OVERDIST")
_DETECTOR_EXTENSIONS = ("DET_SAMP", "DET_DIST")


def _stamp_hdu(path, extname):
    """(data, header, primary header, extname) of the stamp HDU in a FITS file."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as h:
        if extname is not None:
            hd = h[extname]
        elif "OVERDIST" in h and _stpsf_product(h["OVERDIST"].header, h[0].header) is not None:
            # The supported physical route is the distorted detector profile,
            # not the first (usually undistorted OVERSAMP) image in calc_psf;
            # for the WFI it is OVERSAMP (the WFI recipe adds the detector effects).
            wfi = str(_meta_value(h["OVERDIST"].header, "INSTRUME") or "").upper() == "WFI"
            hd = h["OVERSAMP"] if wfi and "OVERSAMP" in h else h["OVERDIST"]
        else:
            hd = next(x for x in h if x.data is not None and np.ndim(x.data) == 2)
        return (np.array(hd.data, float), hd.header.copy(), h[0].header.copy(),
                (hd.name or "").upper())


def _header_value(key, *headers):
    for hd in headers:
        if hd is not None and key in hd:
            return hd[key]
    return None


def _meta_value(meta, key):
    """``meta[key]`` looked up case-insensitively in an astropy Header or a
    mapping (photutils and STPSF lower-case the keys of a model's meta), with a
    (value, comment) tuple -- the meta of STPSF's in-memory GriddedPSFModel --
    unwrapped; None when absent."""
    if meta is None or not hasattr(meta, "keys"):
        return None
    want = str(key).upper()
    for k in list(meta.keys()):
        if str(k).upper() == want:
            v = meta[k]
            if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], str):
                v = v[0]
            return v
    return None


def _fits_psf_grid(path, extname=None) -> bool:
    """True when a FITS file is an STPSF psf_grid (DET_YX0 in the chosen HDU)."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as h:
        hdus = [h[extname]] if extname is not None else list(h)
        return any("DET_YX0" in hd.header for hd in hdus)


def _resolve_pixel_integrated(declared, source, convention, extname, what):
    """The pixel integration of the stamps: the input's own convention
    (``source``: True / False, or None for bare arrays, which the caller
    declares) unless a declaration contradicts it (see the convention rule
    above): against a psf_grid, a photutils ePSF or a mapping's own
    ``pixel_integrated`` flag it raises; against an STPSF calc_psf extension
    it warns and the declaration stands."""
    if source is None:
        return bool(declared) if declared is not None else False
    if declared is None or bool(declared) == bool(source):
        return bool(source)
    if convention != "stpsf-calc-psf":
        why = ("its stamps are already pixel-integrated (STPSF convolves every "
               "psf_grid fiducial with the native-pixel box; a photutils ePSF is one by "
               "definition), so the pixel window would be applied twice"
               if convention in _SELF_DESCRIBING else
               f"the input declares pixel_integrated={bool(source)} itself")
        raise ValueError(
            f"pixel_integrated={bool(declared)} contradicts the {convention!r} convention "
            f"of this ePSF {what}: {why}.  Pass pixel_integrated=None (the input's own "
            "convention)")
    if not declared:
        return False             # a detector-sampled extension: warning follows below
    logger.warning(
        "the ePSF %s comes from the optics-level STPSF extension %r (no pixel "
        "integration) but is passed with pixel_integrated=True: the native-pixel "
        "window is then missing from the kernel", what, extname)
    return True


def _check_charge_diffusion(charge_diffusion, pixel_integrated, what):
    """``charge_diffusion`` rides on the pixel integration (`effective_psf`):
    for stamps that are already pixel-integrated it would be dropped, so the
    combination is refused rather than silently ignored."""
    if pixel_integrated and charge_diffusion is not None:
        raise ValueError(
            f"charge_diffusion={charge_diffusion!r} is applied together with the pixel "
            f"integration (effective_psf), but this ePSF {what} is already pixel-"
            "integrated, so it would be ignored; pass charge_diffusion=None (a "
            "simulator's own diffusion is already in its ePSF)")


def _warn_detector_sampled(extname, oversample, pixel_integrated, what="stamp"):
    """Guard against double pixel integration: a stamp already sampled on
    detector pixels (STPSF's DET_SAMP / DET_DIST extensions, or any stamp at
    oversampling 1: binned to native pixels, hence pixel-integrated) must not
    get the pixel window a second time."""
    if pixel_integrated:
        return False
    flagged = (extname or "").upper() in _DETECTOR_EXTENSIONS or \
        np.all(_sampling_xy(oversample) == 1)
    if flagged:
        logger.warning(
            "the ePSF %s looks detector-sampled (extension %r, oversampling %s) but is "
            "passed with pixel_integrated=False: the pixel window would be applied twice. "
            "A detector-sampled PSF (STPSF DET_SAMP / DET_DIST, or any stamp at "
            "oversampling 1) is already binned to native pixels; pass "
            "pixel_integrated=True, or use the oversampled OVERDIST extension",
            what, extname, _sampling_xy(oversample).tolist())
    return flagged


def _normalization(sums, normaliz, stamp_normalization, stamp_sum_max, what, *, stpsf=False):
    """Check the declared storage scale while preserving finite amplitude.

    The upper bound is a representation sanity check, not a flux-accuracy
    requirement. It can be disabled with None. No finite PSF is renormalized.
    """
    if stamp_normalization != "preserve":
        raise ValueError("finite PSF arrays must preserve their original amplitude; "
                         "unit-sum normalization is forbidden")
    if stamp_sum_max is not None:
        if not np.isfinite(stamp_sum_max) or stamp_sum_max <= 0:
            raise ValueError("stamp_sum_max must be positive finite or None")
    sums = np.atleast_1d(np.asarray(sums, float))
    if not np.all(np.isfinite(sums)) or np.any(sums <= 0):
        raise ValueError(f"{what} totals must be positive and finite")
    protected = bool(stpsf or normaliz is not None)
    if (stamp_normalization == "preserve" and stamp_sum_max is not None
            and sums.max() > stamp_sum_max):
        raise ValueError(f"{what} sum {sums.max():.6g} exceeds stamp_sum_max={stamp_sum_max:g} "
                         "after storage conversion; verify the representation or explicitly "
                         "set its applicable bound (None disables this input-scale guard)")
    return sums, protected


def check_stamp_sums(sums, *, spread_max=STAMP_SUM_SPREAD_MAX, labels=None) -> dict:
    r"""Record differences between finite prepared-profile sums.

    A spread can reflect retained support, field-dependent shape or an input
    scale discrepancy. This diagnostic does not require all finite integrals
    to coincide and never prescribes renormalization or a scalar area fix.

    sums       : one number per exposure (or a mapping label -> sum).
    spread_max : the largest max - min accepted (``STAMP_SUM_SPREAD_MAX``).
    labels     : optional names of the exposures, for the record and the
                 message.
    Logs ONE warning when max - min > ``spread_max``; returns the record
    (``n``, ``sums``, ``labels``, ``min``, ``max``, ``spread``,
    ``spread_max``, ``within``, ``min_label``, ``max_label``).

    Paper
    -----
    Sec. 5.1 (sec:workform), Computable Responses.
      sums         the kernels' scales: W_{i\alpha} at \bm\nu = 0 of each exposure's
                   transfer (its stamp sum)   Eq. 108 (eq:static-centered-transfer)
    Beyond the paper: no paper equation; a consistency check of the kernels'
      normalization across the exposures of one fit.
    """
    if hasattr(sums, "keys"):
        if labels is not None:
            raise TypeError("pass labels= or a mapping label -> sum, not both")
        labels = [str(k) for k in sums.keys()]
        sums = list(sums.values())
    s = np.asarray(sums, float).ravel()
    if labels is not None:
        labels = [str(x) for x in labels]
        if len(labels) != s.size:
            raise ValueError(f"{len(labels)} labels for {s.size} stamp sums")
    if not np.all(np.isfinite(s)):
        raise ValueError("the stamp sums contain non-finite values")
    spread_max = float(spread_max)
    rec = dict(n=int(s.size), sums=s.tolist(), labels=labels, spread_max=spread_max)
    if s.size == 0:
        rec.update(min=None, max=None, spread=0.0, within=True, min_label=None,
                   max_label=None)
        return rec
    i_lo, i_hi = int(np.argmin(s)), int(np.argmax(s))
    spread = float(s[i_hi] - s[i_lo])
    names = labels if labels is not None else [f"exposure {i}" for i in range(s.size)]
    rec.update(min=float(s[i_lo]), max=float(s[i_hi]), spread=spread,
               within=bool(spread <= spread_max), min_label=names[i_lo], max_label=names[i_hi])
    if spread > spread_max:
        logger.warning(
            "the stamp sums of the %d exposures of this fit differ by %.2e (%s %.5f to %s "
            "%.5f; diagnostic limit %.0e). Inspect the original amplitude convention, "
            "retained support and preparation provenance. Different finite-window losses "
            "can change these sums without changing the unit-source amplitude. Do not "
            "renormalize the arrays or replace the spatial area conversion by a scalar.",
            s.size, spread, names[i_lo], s[i_lo], names[i_hi], s[i_hi], spread_max)

    return rec


def _resolve_wcs_position_type(wcs_position_type, geometry):
    """Resolve the declared WCS position type and reject contradictory inputs.

    With no geometry, a loader keeps the type it was told, if any. The core
    only validates it against the anchor of the PSF arrays.
    """
    wcs_position_type = normalize_wcs_position_type(wcs_position_type, allow_none=True,
                                                    stacklevel=4)
    if geometry is not None:
        g = normalize_wcs_position_type(getattr(geometry, "wcs_position_type", None),
                                        allow_none=True, stacklevel=4)
        if wcs_position_type is not None and g is not None and wcs_position_type != g:
            raise ValueError(f"wcs_position_type={wcs_position_type!r} conflicts with the "
                             f"geometry's wcs_position_type={g!r}")
        if wcs_position_type is None:
            wcs_position_type = g
    return wcs_position_type


# STPSF / WebbPSF products declare their PSF type through the FITS header.
# STPSF's writer (stpsf_core.SpaceTelescopeInstrument._get_fits_header, 2.1.0)
# puts VERSION ("STPSF software version") and DATAVERS ("STPSF reference data files
# version") on every calc_psf extension and every psf_grid file (gridded_library
# copies them), beside poppy's OVERSAMP / DET_SAMP; WebbPSF wrote the same keys.  A
# source offset (options['source_offset_*']) leaves no keyword, only poppy's
# HISTORY line "Tilted wavefront by X=..., Y=... arcsec" (calc_psf files; psf_grid
# files copy no HISTORY).
_STPSF_SOFTWARE = ("STPSF", "WEBBPSF")
_TILT = re.compile(r"Tilted wavefront by\s*X\s*=\s*([-+0-9.eE]+)\s*,\s*Y\s*=\s*([-+0-9.eE]+)")


def _meta_comment(meta, key):
    """The comment of ``meta[key]`` (an astropy Header's card comment, or the
    second element of a (value, comment) tuple), or ''."""
    if meta is None or not hasattr(meta, "keys"):
        return ""
    want = str(key).upper()
    for k in list(meta.keys()):
        if str(k).upper() == want:
            comments = getattr(meta, "comments", None)
            if comments is not None:
                try:
                    return str(comments[k])
                except (KeyError, IndexError):
                    return ""
            v = meta[k]
            return str(v[1]) if isinstance(v, tuple) and len(v) == 2 else ""
    return ""


def _history(meta):
    """The HISTORY lines of a header or a meta mapping."""
    if meta is None or not hasattr(meta, "keys"):
        return []
    if hasattr(meta, "comments"):                       # an astropy Header
        return [str(h) for h in meta["HISTORY"]] if "HISTORY" in meta else []
    v = _meta_value(meta, "HISTORY")
    if v is None:
        return []
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]


def _stpsf_product(*headers):
    """The record of an STPSF / WebbPSF product, or None: recognized by
    DATAVERS, or by a VERSION whose comment names STPSF / WebbPSF, beside
    poppy's OVERSAMP or DET_SAMP.  ``source_offset_arcsec`` is the source
    offset poppy recorded in HISTORY ("Tilted wavefront by X=, Y=" arcsec;
    None when there is none)."""
    found = None
    for hd in headers:
        if hd is None or not hasattr(hd, "keys"):
            continue
        optics = (_meta_value(hd, "OVERSAMP") is not None
                  or _meta_value(hd, "DET_SAMP") is not None)
        datavers = _meta_value(hd, "DATAVERS")
        vcomment = _meta_comment(hd, "VERSION").upper()
        named = any(s in vcomment for s in _STPSF_SOFTWARE)
        if optics and (datavers is not None or named):
            found = dict(software="STPSF" if "WEBBPSF" not in vcomment else "WebbPSF",
                         version=_meta_value(hd, "VERSION"), data_version=datavers,
                         instrument=_meta_value(hd, "INSTRUME"),
                         detector=_meta_value(hd, "DET_NAME") or _meta_value(hd, "DETECTOR"),
                         filter=_meta_value(hd, "FILTER"),
                         distorted=_meta_value(hd, "DISTORT"))
            break
    if found is None:
        return None
    tilts = []
    for hd in headers:
        for line in _history(hd):
            m = _TILT.search(line)
            if m:
                tilts.append((float(m.group(1)), float(m.group(2))))
    found["source_offset_arcsec"] = tilts[0] if tilts else None
    return found


def _resolve_psf_gauge(psf_gauge, stpsf, what, *, from_center=False):
    """``(psf_gauge, source)``: the declared PSF type ("declared"), else an
    STPSF product's own ("header": the chief ray at the array centre), else
    a ValueError naming the declaration.  A declaration that
    contradicts an STPSF header raises, and so does a header recording a
    source offset (its chief ray is then not at the array centre; the STPSF
    recipes in io/stpsf.py and io/stpsf_roman.py do not support source offsets)."""
    if stpsf is not None:
        off = stpsf.get("source_offset_arcsec")
        if off is not None and (off[0] != 0.0 or off[1] != 0.0):
            raise ValueError(
                f"the {what}'s header is an STPSF product computed for a source offset of "
                f"X = {off[0]:g}, Y = {off[1]:g} arcsec (poppy HISTORY 'Tilted wavefront by "
                "...'): its chief ray is not at the array centre, which an STPSF file "
                "declares by construction.  A source offset is not supported yet (the "
                "supported centered-product contract excludes source offsets); "
                "compute the stamp without "
                "source_offset_* options")
    if psf_gauge is not None:
        if not isinstance(psf_gauge, str) or psf_gauge not in PSF_GAUGES:
            raise ValueError(f"psf_gauge must be one of {PSF_GAUGES}, got {psf_gauge!r}")
        if stpsf is not None and psf_gauge != "chief-ray" and not from_center:
            raise ValueError(
                f"psf_gauge={psf_gauge!r} contradicts the {what}'s header: it is an "
                f"{stpsf['software']} product (VERSION {stpsf['version']!r}), whose origin "
                "is the chief ray at the array centre.  Pass psf_gauge=None (the header's "
                "type) or 'chief-ray'")
        return psf_gauge, "declared"
    if stpsf is not None:
        return "chief-ray", "header"
    raise ValueError(
        f"the PSF {what} does not declare its type: pass "
        f"{PSF_TYPE_HELP}.  An STPSF / WebbPSF FITS file declares it through its header "
        "(VERSION / DATAVERS beside OVERSAMP / DET_SAMP); a bare array or another "
        "product cannot")



def _image_psf_like(obj) -> bool:
    """A photutils ImagePSF-like single ePSF: a 2-d ``data`` array and an
    ``oversampling`` (and no ``grid_xypos``, which a GriddedPSFModel has)."""
    return (hasattr(obj, "oversampling") and hasattr(obj, "data")
            and not hasattr(obj, "grid_xypos") and np.ndim(getattr(obj, "data")) == 2)


def _sampling_record(value):
    xy = _sampling_xy(value)
    return float(xy[0]) if xy[0] == xy[1] else tuple(float(v) for v in xy)


def _photutils_oversampling(obj, oversample, what):
    """(oversampling, storage scale) of a photutils ePSF: the isotropic factor
    and the product of the two factors the array sum carries."""
    ovs = np.atleast_1d(np.asarray(getattr(obj, "oversampling", oversample), float))
    if oversample is not None:
        ovs = np.atleast_1d(np.asarray(oversample, float))
    if ovs.size not in (1, 2) or not np.all(np.isfinite(ovs)) or np.any(ovs <= 0):
        raise ValueError(f"{what}: no usable oversampling ({ovs.tolist()}); pass oversample=")
    # photutils orders axes (y, x); UNDULA uses coordinate order (x, y).
    if ovs.size == 1:
        xy = np.repeat(ovs, 2)
    elif oversample is not None:
        xy = ovs
    else:
        xy = ovs[::-1]
    value = float(xy[0]) if xy[0] == xy[1] else tuple(xy)
    return value, float(np.prod(xy))


def _prepared_input(value):
    """Recognize an already prepared effective PSF before any raw-input interpretation."""
    from ...preparation import PreparedResponse
    from ..prepared import is_prepared_response, read_prepared_response, validate_prepared_response
    if isinstance(value, PreparedResponse):
        validate_prepared_response(value)
        return value
    if isinstance(value, (str, os.PathLike)) and is_prepared_response(value):
        return read_prepared_response(value)
    return None


#: A prepared effective PSF is anchored at its source position, the reference
#: chief-ray landing point: the one PSF type of the array door.
_PREPARED_PSF_GAUGE = "chief-ray"


def _prepared_transfer(prepared, geometry, *,
                       rank=None, tol=1e-4, build_grid=12, extrapolation="raise",
                       source_field_bounds=None):
    """Construct the complete response from an already prepared effective PSF."""
    from ..prepared import validate_prepared_response
    validate_prepared_response(prepared)
    target = _resolve_wcs_position_type(None, geometry) or _PREPARED_PSF_GAUGE
    if target != _PREPARED_PSF_GAUGE:
        raise ValueError(
            f"the geometry's WCS position type is {target!r}: a prepared effective PSF is "
            "anchored at the reference chief-ray landing point; reconstruct the reference "
            "chief-ray projection first (reference_chief_ray_geometry)")
    common = dict(psf_gauge=_PREPARED_PSF_GAUGE,
                  rank=rank, tol=tol, grid=build_grid)
    if prepared.stamps.ndim == 2:
        tr = EPSFTransfer(prepared.stamps, prepared.oversample,
                          **common)
        model = "constant"
    else:
        nodes = np.asarray(prepared.metadata["source_positions"], float)
        gx, gy = nodes[0, :, 0], nodes[:, 0, 1]
        tr = GriddedEPSFTransfer(prepared.stamps, gx, gy, prepared.oversample,
                                source_field_bounds=source_field_bounds,
                                extrapolation=extrapolation, **common)
        model = "varying"
        if geometry is not None and geometry.detector_positions is not None:
            active = geometry.receiver_mask
            if np.any(active):
                tr._model.check_cover(geometry.detector_positions[active])
    tr.prepared_response = prepared
    sums = prepared.stamps.sum(axis=(-2, -1))
    info = dict(psf_model=model, psf_gauge=_PREPARED_PSF_GAUGE,
                psf_gauge_source="prepared product", wcs_position_type=target,
                gauge_action="prepared and validated", pixel_integrated_input=True,
                oversample=_sampling_record(prepared.oversample),
                sample_spacing_xy=(1 / _sampling_xy(prepared.oversample)).tolist(),
                effective_shape=list(prepared.stamps.shape[-2:]),
                center=np.asarray(prepared.origins).tolist(),
                convention="undula-prepared-response", normalized=False,
                stamp_normalization="preserve", stamp_sum=float(np.mean(sums)),
                stamp_sum_used=float(np.mean(sums)),
                preparation=prepared.metadata.get("physical_preparation"),
                prepared_response=prepared.metadata,
                stamp_sum_at="constant profile" if model == "constant" else "fiducial mean")
    if model == "varying":
        info.update(grid_x=gx.tolist(), grid_y=gy.tolist(),
                    source_field_boundary=(None if tr._model.boundary is None else
                                           tr._model.boundary.to_dict()),
                    n_fiducials=[len(gy), len(gx)],
                    stamp_sum_per_fiducial=sums.tolist(),
                    stamp_sum_used_per_fiducial=sums.tolist())
    return tr, info


def _reload_prepared(prepared, geometry, *, psf_gauge, wcs_position_type,
                     pixel_integrated, charge_diffusion, stamp_normalization,
                     rank=None, tol=1e-4, build_grid=12,
                     extrapolation="raise", oversample=None, source_position=None,
                     source_field_bounds=None):
    if oversample is not None and not np.allclose(
            _sampling_xy(oversample), prepared.oversample, rtol=1e-13, atol=0):
        raise ValueError("a prepared response cannot override its recorded sampling")
    if source_position is not None:
        positions = np.asarray(prepared.metadata["source_positions"], float)
        if positions.size != 2 or not np.allclose(
                source_position, positions.ravel(), rtol=0, atol=1e-12):
            raise ValueError("a prepared response cannot override its source position")
    if pixel_integrated is False or charge_diffusion is not None:
        raise ValueError("a prepared response is already pixel-integrated; "
                         "do not repeat detector operations")
    if stamp_normalization != "preserve":
        raise ValueError("a prepared response must preserve its original finite amplitude")
    requested = _resolve_wcs_position_type(wcs_position_type, geometry)
    if requested is not None and requested != _PREPARED_PSF_GAUGE:
        raise ValueError(
            f"wcs_position_type={requested!r}: a prepared effective PSF is anchored at the "
            "reference chief-ray landing point; reconstruct the reference chief-ray "
            "projection first (reference_chief_ray_geometry)")
    if psf_gauge is not None and psf_gauge != _PREPARED_PSF_GAUGE:
        raise ValueError("a prepared effective PSF is anchored at the chief-ray landing point; "
                         "psf_gauge can only restate 'chief-ray'")
    return _prepared_transfer(prepared, geometry,
                              rank=rank, tol=tol, build_grid=build_grid,
                              extrapolation=extrapolation, source_field_bounds=source_field_bounds)


def _header_record(header):
    """Retain FITS provenance in JSON-safe values, including HISTORY cards."""
    out = {}
    for key, value in dict(header or {}).items():
        if isinstance(value, np.generic):
            value = value.item()
        if not isinstance(value, (str, int, float, bool, type(None), list, tuple, dict)):
            value = str(value)
        out[str(key)] = value
    return out


def _calibration_position(source_position, physical, header, geometry):
    if source_position is not None:
        return np.asarray(source_position, float)
    if physical and physical.get("source_detector_xy") is not None:
        return np.asarray(physical["source_detector_xy"], float)
    if (header and _meta_value(header, "DET_X") is not None
            and _meta_value(header, "DET_Y") is not None):
        return np.array([_meta_value(header, "DET_X"), _meta_value(header, "DET_Y")], float)
    if geometry is not None and geometry.detector_positions is not None:
        u = geometry.detector_positions
        return (u.min(axis=0) + u.max(axis=0)) / 2
    return None
