"""The NIRCam recipe for STPSF: from an OVERDIST stamp to the effective PSF.

Notation.  This module is part of UNDULA's STPSF and WCS interface.  It
follows Figure 8 of the space-telescope note ("From Photons to Level 2 Pixel
Values for Space-Based Telescopes"; the page "A practical recipe for STPSF -
JWST/NIRCam") line by line, in the figure's own words and letters, not in the
paper's:

    P_OD(l)     the PSF stamp, OVERDIST[l]                     [dimensionless]
    r           the detector position, r := (DET_X, DET_Y)     [px]; "the
                source position r lies at the exact centre of the OVERDIST
                array"
    w, h        the sampling pitches, PIXELSCL / XSciScale and
                PIXELSCL / YSciScale                           [px];
                STPSF 2.3 samples OVERDIST at one pitch instead,
                w = h = PIXELSCL / ((XSciScale + YSciScale) / 2), and the
                recipe takes the rule from the stamp's VERSION
    Omega_OS    the OVERSAMP cell area, (pi / 648000)^2 x PIXELSCL^2   [sr]
    W_SIAF      the prior WCS: SIAF with the exposure's pointing, u -> s
    omega_SIAF  the local sky area per pixel, |det dW_SIAF / du|   [sr px^-2]
    e~_r        the no-pixel effective PSF,
                e~_r(u_l - r) = [omega_SIAF(u_l) / Omega_OS] P_OD(l)   [px^-2]
    e_r         the effective PSF, e_r = e~_r * Pi             [dimensionless]
    Omega_geo   the geometric solid angle of a pixel ("detector pixel area"
                in the figure's table), Omega_geo,i = AREA[i] x PIXAR_SR   [sr]
    kappa_i(r)  the effective response kernel,
                kappa_i(r) = e_r(u_i - r) / Omega_geo,i        [sr^-1]
    kappa_u(r)  the generalized effective response kernel,
                kappa_u(r) = e_r(u - r) / Omega_geo(u)         [sr^-1]

What this module does: the request (`request_nircam_psf_stamp`), the
quantities of the stamp, the no-pixel effective PSF and the pixel window
(`prepare_stpsf_overdist`, `prepare_stpsf_grid`).  What it leaves to the
exposure: the division by Omega_geo, which needs the exposure's ``AREA`` and
``PIXAR_SR`` and is done once by its geometry when the kernel is built; and
the WCS offset vector (`undula.preparation.measure_wcs_offset_vector`).

The PSF stamp includes pointing jitter, charge diffusion and coupling,
without pixel integration; they are kept as supplied.  Applying the local sky
area ratio after those detector effects is the adopted ordering
approximation.  A stamp is never divided by its sum: its missing wings stay
missing.
"""

from __future__ import annotations

import importlib.metadata
import logging
import re
import threading
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger("undula.io.stpsf")

#: The STPSF versions on which each recipe of this package was checked against
#: STPSF's own source and products, by instrument (a stamp's INSTRUME, in
#: capitals; 2.1.0, 2.3.0 and 2.3.1 have been verified on real stamps).  A
#: checked version is one whose stamps the recipe reads correctly; it need
#: not give the PSF of another checked version (`check_stpsf_version` says
#: what 2.3.1 changed).  A stamp of another version is used all the same,
#: with one warning per version and instrument and the version kept in the
#: record.
STPSF_CHECKED_VERSIONS = {"NIRCAM": ("2.1.0", "2.3.0", "2.3.1"),
                          "WFI": ("2.1.0", "2.3.0", "2.3.1")}

#: the (version, instrument) pairs already warned about
_WARNED_VERSIONS = set()
_WARNED_LOCK = threading.Lock()

#: The two rules for the NIRCam sampling pitches, by the stamp's STPSF version
#: (`_samples_at_one_pitch`), as the record states them.
_PITCH_RULES = {
    False: "w := PIXELSCL / XSciScale, h := PIXELSCL / YSciScale (Figure 8; STPSF up to 2.2)",
    True: "w = h := PIXELSCL / ((XSciScale + YSciScale) / 2) (STPSF 2.3 and later)",
}
_MAJOR_MINOR = re.compile(r"\s*v?(\d+)\.(\d+)")

#: one ``pysiaf.Siaf`` container per instrument, shared by the parallel
#: loaders (a fresh Siaf parses the SIAF database in ~0.4 s per call)
_SIAF_CACHE = {}
_SIAF_LOCK = threading.Lock()


def _siaf(instrument):
    """The cached ``pysiaf.Siaf`` of an instrument (thread-safe)."""
    siaf = _SIAF_CACHE.get(instrument)
    if siaf is None:
        import pysiaf
        with _SIAF_LOCK:
            siaf = _SIAF_CACHE.get(instrument)
            if siaf is None:
                siaf = _SIAF_CACHE[instrument] = pysiaf.Siaf(instrument)
    return siaf


@dataclass(frozen=True)
class PreparedSTPSF:
    """The effective PSF e_r of one PSF stamp, with the record of its recipe.

    ``stamp`` holds e_r times the area of a detector fine cell (``w h``),
    on the stamp's own sampling: ``oversample`` is (1 / w, 1 / h), the
    reciprocals of the sampling pitches.  The pixel window is in it, once.
    ``origin`` is the source position r in the array's (x, y) sample
    coordinates: its exact centre.  The array is not divided by the
    geometric solid angle and not by its sum, and it is not shifted.
    """

    stamp: np.ndarray
    oversample: tuple[float, float]
    origin: tuple[float, float]
    metadata: dict
    header: object = None


def _value(header, key, default=None):
    value = header.get(key, header.get(key.lower(), default))
    return value[0] if isinstance(value, tuple) else value


def check_stpsf_version(version, what="the PSF stamp", instrument=None):
    """Whether ``version`` is one the recipe was checked on; warn once if not.

    instrument  the stamp's INSTRUME ("NIRCam", "WFI"; any case): the recipe
                meant.  None: the version counts as checked only when every
                recipe was checked on it.

    Returns True or False, or None when the stamp carries no version.  A
    version outside ``STPSF_CHECKED_VERSIONS`` is not refused: STPSF changes
    between releases what a stamp contains (2.3 samples a NIRCam OVERDIST at
    one pitch, keeps the fraction of a WFI position, mirrors the WFI pupil,
    halves the WFI jitter and adds its own detector effects to a WFI
    OVERDIST), so the recipe should be checked against that release before
    its numbers are trusted; the warning says so once per version and
    instrument.

    A checked version does not mean an unchanged PSF.  STPSF 2.3.1 writes
    every keyword the two recipes read as 2.3.0 does, and its NIRCam stamp
    is the one of 2.3.0 (bit for bit on the stamp compared).  It builds the
    WFI wavefront differently: the field-dependent aberration enters before
    the exit-pupil inversion, and the OPD map is the one of the stamp's own
    detector.  A WFI stamp of 2.3.1 is therefore another PSF than the 2.3.0
    stamp of the same request: at F129 the core's offset from the stamp
    centre changes sign (a shift of 0.04 to 0.06 px) and about 30 % of the
    light sits elsewhere.  Simulated images and the
    kernels that difference them must come from one STPSF version.
    """
    if version is None or str(version).strip() == "":
        return None
    version = str(version).strip()
    if instrument is None:
        key = None
        checked = sorted(set.intersection(*(set(v) for v in STPSF_CHECKED_VERSIONS.values())))
        whose = "the recipes of this package were"
    else:
        key = str(instrument).strip().upper()
        checked = list(STPSF_CHECKED_VERSIONS.get(key, ()))
        whose = f"the {key} recipe of this package was"
    if version in checked:
        return True
    with _WARNED_LOCK:
        first = (version, key) not in _WARNED_VERSIONS
        _WARNED_VERSIONS.add((version, key))
    if first:
        # "2.1.0", "2.1.0 and 2.3.0", "2.1.0, 2.3.0 and 2.3.1"
        listed = " and ".join(filter(None, (", ".join(checked[:-1]), *checked[-1:])))
        told = (f"{whose} checked on STPSF {listed} only" if checked else
                f"this package has no recipe checked for {key}")
        logger.warning(
            "%s comes from STPSF %s; %s. The stamp is used as it is. Check the recipe "
            "against that release (what its extension contains, where its detector position "
            "is) before trusting the kernel.", what, version, told)
    return False


def _samples_at_one_pitch(version):
    """Whether STPSF of this VERSION samples OVERDIST at one pitch.

    STPSF up to 2.2 takes w := PIXELSCL / XSciScale, h := PIXELSCL / YSciScale
    (the note's Figure 8); STPSF 2.3 takes w = h := PIXELSCL / ((XSciScale +
    YSciScale) / 2) (``stpsf/distortion.py``, ``osamp``).  A (major, minor)
    of at least (2, 3) takes the second rule; any other version, an
    unreadable or missing one included, takes Figure 8's.
    """
    match = None if version is None else _MAJOR_MINOR.match(str(version))
    return match is not None and (int(match.group(1)), int(match.group(2))) >= (2, 3)


def _request_psf_stamp(instrument, x_init, y_init, *, source, fov_pixels, oversample,
                       extension, options):
    """The two lines of the note's "Request a PSF stamp", for any instrument."""
    if options.get("normalize", "first") != "first":
        raise ValueError("the recipe asks STPSF with normalize='first'; a stamp is never "
                         "normalized to its own sum")
    options = dict(options, normalize="first")
    instrument.detector_position = (x_init, y_init)
    hdul = instrument.calc_psf(source=source, fov_pixels=fov_pixels, oversample=oversample,
                               **options)
    try:
        if extension not in hdul:
            raise ValueError(f"STPSF returned no {extension} extension")
        hdu = hdul[extension]
        stamp = np.array(hdu.data, dtype=float, copy=True)
        header = hdu.header.copy()
    finally:
        close = getattr(hdul, "close", None)
        if close is not None:
            close()
    if str(_value(header, "NORMALIZ", "first")) != "first":
        raise ValueError(f"STPSF's {extension} stamp records NORMALIZ = "
                         f"{_value(header, 'NORMALIZ')!r}, not 'first'")
    if _value(header, "DET_X") is None or _value(header, "DET_Y") is None:
        raise ValueError(f"STPSF's {extension} stamp carries no DET_X, DET_Y: its detector "
                         "position r is unknown")
    check_stpsf_version(_value(header, "VERSION"), f"the {extension} stamp",
                        _value(header, "INSTRUME"))
    return stamp, header


def request_nircam_psf_stamp(nircam, x_init, y_init, *, source, fov_pixels, oversample,
                             **options):
    """Ask STPSF for one NIRCam PSF stamp, as the note's Figure 8 does.

    nircam      an ``stpsf.NIRCam`` instrument with its detector and filter
                set (and whatever else the caller configures: wavefront,
                jitter, data paths).  This function only sets the position
                and makes the call.
    x_init, y_init   the detector position asked for [px].  STPSF drops the
                fractional parts, adds 0.5 to both if the stamp has an even
                number of detector pixels, and writes the result to DET_X
                and DET_Y: that pair, not the pair asked for, is r.
    source      the spectrum (a synphot source), which sets the spectral
                weights of the stamp
    fov_pixels  the size of the stamp in detector pixels, (ny, nx)
    oversample  the number of stamp cells per detector pixel
    options     further ``calc_psf`` arguments (for example ``nlambda``).
                ``normalize`` may only be "first".

    Returns ``(P_OD, header)``: the OVERDIST array and its header, ready for
    `prepare_stpsf_overdist`.

    Note
    ----
    Figure 8, "Request a PSF stamp".
        nircam.detector_position = (x_init, y_init)
        hdul = nircam.calc_psf(source=spectrum, fov_pixels=(ny, nx),
                               oversample=oversample, normalize="first")
      PSF stamp   P_OD(l) := OVERDIST[l]; it includes pointing jitter, charge
                  diffusion and coupling, without pixel integration
    """
    P_OD, header = _request_psf_stamp(nircam, x_init, y_init, source=source,
                                      fov_pixels=fov_pixels, oversample=oversample,
                                      extension="OVERDIST", options=options)
    if str(_value(header, "INSTRUME", "NIRCAM")).upper() != "NIRCAM":
        raise ValueError("request_nircam_psf_stamp needs an stpsf.NIRCam instrument")
    return P_OD, header


def _resolve_aperture(header):
    """Resolve the geometry and verify embedded polynomial coefficients.

    A version label alone is insufficient: STPSF products can name a newer
    SIAF release while retaining identical aperture polynomials. When release
    labels differ, all available stored inverse coefficients must match.
    A product without such evidence is refused rather than assigned another
    release's geometry silently.
    """
    try:
        import pysiaf
    except ImportError as exc:
        raise ImportError("NIRCam OVERDIST preparation requires pysiaf") from exc
    name = _value(header, "APERNAME")
    if not name:
        raise ValueError("OVERDIST needs APERNAME to resolve its sample coordinates")
    aperture = _siaf("NIRCam")[str(name)]
    embedded = []
    for key in header:
        match = re.fullmatch(r"(?:DIST|COEF)?(X|Y)(\d)(\d)", str(key).upper())
        if match:
            axis, i, j = match.groups()
            attr = f"Idl2Sci{axis}{i}{j}"
            if hasattr(aperture, attr):
                embedded.append((key, attr))
    # STPSF's ordinary FITS names are COEF_Xij / COEF_Yij.
    for key in header:
        match = re.fullmatch(r"COEF_([XY])(\d)(\d)", str(key).upper())
        if match:
            axis, i, j = match.groups()
            embedded.append((key, f"Idl2Sci{axis}{i}{j}"))
    for key, attr in embedded:
        if not np.isclose(
            float(_value(header, key)), float(getattr(aperture, attr)), rtol=2e-12, atol=1e-14
        ):
            raise ValueError(f"OVERDIST geometry mismatch: {key} disagrees with {name} {attr}")
    actual = str(getattr(pysiaf, "JWST_PRD_VERSION", "unknown"))
    declared = str(_value(header, "SIAF_VER", "unknown"))
    if (
        declared != "unknown"
        and declared != actual
        and len(embedded) < (int(aperture.Sci2IdlDeg) + 1) * (int(aperture.Sci2IdlDeg) + 2)
    ):
        raise ValueError(
            f"OVERDIST SIAF release {declared} differs from installed {actual}; "
            "insufficient embedded coefficients to verify the geometry"
        )
    return aperture, dict(
        aperture=str(name),
        siaf_declared=declared,
        siaf_resolved=actual,
        verified_coefficients=len(embedded),
        pysiaf_version=importlib.metadata.version("pysiaf"),
    )


def prepare_stpsf_overdist(stamp, header, *, aperture=None, wcs_position_type=None,
                           gaussian_window_r50=None, Omega_geo=None):
    """The effective PSF e_r of one NIRCam PSF stamp P_OD (Figure 8 of the note).

    stamp, header   the OVERDIST array P_OD and its header, as STPSF returns
                    them (`request_nircam_psf_stamp`)
    aperture        an explicitly supplied matching SIAF aperture; when
                    omitted, the stamp's APERNAME is resolved with pysiaf and
                    cross-checked against the coefficients in the header
    wcs_position_type   None (default): nothing more.  A centroid type
                    ("first-moment-centroid", "gaussian-window-centroid")
                    also measures the WCS offset vector c of this stamp's own
                    spectrum and puts it in the record.  It shifts nothing
                    and corrects no WCS; an exposure's WCS offset vector is
                    measured on the stamps of the WCS reference stars'
                    spectral shape (`undula.io.level2.reference_chief_ray_geometry`)
    gaussian_window_r50, Omega_geo
                    passed to `undula.preparation.measure_wcs_offset_vector`
                    for that measurement; a surface-brightness image needs
                    ``Omega_geo``, the callable u -> Omega_geo(u)

    The steps, in the figure's order.  The sampling pitches w, h follow from
    PIXELSCL and the SIAF scales, by the rule of the stamp's STPSF version
    (the notation block; the record's ``sampling_pitches_rule``); they need
    not equal 1 / OVERSAMP nor each other.  The stamp's cells hold shares;
    the no-pixel effective PSF is their density on the detector, the local
    sky area ratio omega_SIAF(u_l) / Omega_OS at every cell times P_OD(l).
    The pixel window is then applied once, as the integral of the
    band-limited interpolant of the samples (`undula.io.adapters.effective_psf`:
    sinc(nu_x) sinc(nu_y) at the actual axis frequencies); finite sampling and
    zero padding need their convergence checks.  The division by Omega_geo is
    left to the exposure's geometry.  Detector effects already in OVERDIST are
    neither undone nor repeated.

    Returns a `PreparedSTPSF`.

    Note
    ----
    Figure 8 (a practical recipe for STPSF - JWST/NIRCam).
      PSF stamp             P_OD(l) := OVERDIST[l]
      Detector position     r := (DET_X, DET_Y), at the exact centre of the array
      Sampling pitches      w := PIXELSCL / XSciScale,  h := PIXELSCL / YSciScale
      OVERSAMP cell area    Omega_OS := (pi / 648000)^2 x PIXELSCL^2
      Local sky area per pixel   omega_SIAF(u) := |det dW_SIAF / du|; "the
                            Jacobian comes from sci_to_idl (arcsec)"
      No-pixel effective PSF     e~_r(u_l - r) = [omega_SIAF(u_l) / Omega_OS] P_OD(l)
      Effective PSF         e_r = e~_r * Pi
    Left to the exposure's geometry:
      Effective Response Kernel  kappa_i(r) = e_r(u_i - r) / Omega_geo,i
    """
    from pysiaf.utils import polynomial

    from .adapters import effective_psf
    from .level2 import _resolve_psf_gauge, _stpsf_product

    P_OD = np.asarray(stamp, float)
    if P_OD.ndim != 2 or not np.all(np.isfinite(P_OD)):
        raise ValueError("OVERDIST must be a finite two-dimensional array")
    if str(_value(header, "INSTRUME", "")).upper() != "NIRCAM":
        raise ValueError("this recipe is for NIRCam OVERDIST stamps only")
    if str(_value(header, "EXTNAME", "OVERDIST")).upper() != "OVERDIST":
        raise ValueError("the recipe requires the raw OVERDIST stamp, not an integrated product")
    product = _stpsf_product(header)
    if product is not None:
        _resolve_psf_gauge(None, product, "OVERDIST")
    if aperture is None:
        aperture, provenance = _resolve_aperture(header)
    else:
        declared_name = _value(header, "APERNAME")
        if declared_name is not None and str(declared_name) != str(aperture.AperName):
            raise ValueError("explicit SIAF aperture contradicts OVERDIST APERNAME")
        provenance = dict(
            aperture=str(getattr(aperture, "AperName", "explicit")),
            geometry_source="explicit matching SIAF aperture",
        )
    stpsf_version = _value(header, "VERSION")
    version_checked = check_stpsf_version(stpsf_version, "the OVERDIST stamp", "NIRCam")
    PIXELSCL = float(_value(header, "PIXELSCL", np.nan))       # arcsec per OVERSAMP cell
    r = np.array([_value(header, "DET_X", np.nan), _value(header, "DET_Y", np.nan)], float)
    scales = np.array([aperture.XSciScale, aperture.YSciScale], float)   # arcsec per px
    if not (
        np.isfinite(PIXELSCL)
        and PIXELSCL > 0
        and np.all(np.isfinite(r))
        and np.all(np.isfinite(scales))
        and np.all(scales > 0)
    ):
        raise ValueError(
            "OVERDIST needs finite DET_X/DET_Y, positive PIXELSCL and SIAF axis scales"
        )
    # Sampling pitches [px], by the rule of the stamp's STPSF version.  Figure 8
    # (STPSF up to 2.2):  w := PIXELSCL / XSciScale,  h := PIXELSCL / YSciScale.
    # STPSF 2.3 samples OVERDIST at one pitch (stpsf/distortion.py, osamp):
    #     w = h := PIXELSCL / ((XSciScale + YSciScale) / 2).
    one_pitch = _samples_at_one_pitch(stpsf_version)
    pitches = PIXELSCL / (np.full(2, 0.5 * (scales[0] + scales[1])) if one_pitch else scales)
    w, h = pitches
    ny, nx = P_OD.shape
    # "The source position r lies at the exact centre of the OVERDIST array."
    centre = np.array([(nx - 1) / 2, (ny - 1) / 2])
    # The detector positions u_l of the cells.
    x, y = np.meshgrid(
        r[0] + (np.arange(nx) - centre[0]) * w,
        r[1] + (np.arange(ny) - centre[1]) * h,
    )
    # Local sky area per pixel, omega_SIAF(u_l) = |det dW_SIAF / du|: the Jacobian
    # of sci_to_idl, here in arcsec^2 per px^2 (it does not depend on the pointing).
    coefficients = aperture.get_polynomial_coefficients()
    cx, cy = coefficients["Sci2IdlX"], coefficients["Sci2IdlY"]
    x, y = x - aperture.XSciRef, y - aperture.YSciRef
    omega_SIAF = np.abs(
        polynomial.dpdx(cx, x, y) * polynomial.dpdy(cy, x, y)
        - polynomial.dpdy(cx, x, y) * polynomial.dpdx(cy, x, y)
    )
    if not np.all(np.isfinite(omega_SIAF)) or np.any(omega_SIAF <= 0):
        raise ValueError("OVERDIST footprint has an invalid local sky area per pixel")
    # OVERSAMP cell area, in the same angular unit (arcsec^2); the figure gives it
    # in steradians, Omega_OS = (pi / 648000)^2 x PIXELSCL^2. Only the ratio enters.
    Omega_OS = PIXELSCL**2
    arcsec2 = (np.pi / 648000.0) ** 2
    # No-pixel effective PSF [px^-2]:
    #     e~_r(u_l - r) = [omega_SIAF(u_l) / Omega_OS] P_OD(l)
    e_tilde = P_OD / Omega_OS * omega_SIAF
    # Effective PSF [dimensionless]:  e_r = e~_r * Pi   (the pixel window, once)
    e_r = effective_psf(e_tilde, tuple(1 / pitches))
    # Stored as e_r times the area w h of a detector fine cell.
    cell_area = float(w * h)
    prepared = e_r * cell_area
    out_origin = centre + [(prepared.shape[1] - nx) / 2, (prepared.shape[0] - ny) / 2]
    metadata = dict(
        **provenance,
        source_header={
            k: _value(header, k)
            for k in (
                "INSTRUME",
                "FILTER",
                "DET_NAME",
                "APERNAME",
                "VERSION",
                "DATAVERS",
                "NORMALIZ",
                "BUNIT",
                "PIXELSCL",
                "OVERSAMP",
                "JITRTYPE",
                "JITRSIGM",
                "CHDFTYPE",
                "CHDFSIGM",
                "IPCINST",
                "IPCFILE",
                "PPCFILE",
            )
        },
        recipe="space-telescope note, Figure 8: STPSF - JWST/NIRCam",
        preparation="NIRCam direct OVERDIST",
        stpsf_version=None if stpsf_version is None else str(stpsf_version),
        stpsf_version_checked=version_checked,
        stpsf_checked_versions=list(STPSF_CHECKED_VERSIONS["NIRCAM"]),
        input_state="PSF stamp P_OD: the shares of the OVERSAMP cells",
        output_state="effective PSF e_r times the detector fine-cell area",
        Omega_OS_arcsec2=Omega_OS,
        Omega_OS_sr=Omega_OS * arcsec2,
        sampling_pitches_rule=_PITCH_RULES[one_pitch],
        sampling_pitches_w_h=pitches.tolist(),
        detector_fine_cell_area=cell_area,
        source_detector_xy=r.tolist(),
        header_oversample=_value(header, "OVERSAMP"),
        omega_SIAF_range_arcsec2_per_px2=[float(omega_SIAF.min()), float(omega_SIAF.max())],
        omega_SIAF_range_sr_per_px2=[float(omega_SIAF.min() * arcsec2),
                                     float(omega_SIAF.max() * arcsec2)],
        original_sum=float(P_OD.sum()),
        prepared_sum=float(prepared.sum()),
        finite_normalization=False,
        integration=("the pixel window, once: native 1-by-1 sinc box on the actual "
                     "rectangular grid; the fine-grid function is retained"),
        detector_effects="preserved as supplied",
        area_order="after existing detector spreading (adopted approximation)",
        geometric_solid_angle=("not in this array: the exposure's geometry divides by "
                               "Omega_geo once, when the kernel is built"),
        kernel="kappa_i(r) = e_r(u_i - r) / Omega_geo,i [1/sr]",
    )
    if wcs_position_type is not None:
        from ..preparation import measure_wcs_offset_vector
        measured = measure_wcs_offset_vector(
            prepared, tuple(1 / pitches), wcs_position_type=wcs_position_type,
            origins=out_origin, source_positions=r, Omega_geo=Omega_geo,
            gaussian_window_r50=gaussian_window_r50)
        metadata["wcs_offset_vector"] = measured.to_dict()
    metadata["wcs_offset_vector_computed"] = wcs_position_type is not None
    metadata["profile_shift_applied"] = False
    return PreparedSTPSF(prepared, tuple(1 / pitches), tuple(out_origin), metadata, dict(header))


def prepare_stpsf_grid(stamps, grid_x, grid_y, header, *, aperture=None):
    """The effective PSF of a grid of NIRCam PSF stamps, one source position each.

    All stamps share the instrument aperture and the OVERSAMP cell size of
    ``header``.  The source positions ``grid_x``, ``grid_y`` replace DET_X,
    DET_Y, so the local sky area per pixel is taken at every stamp's own
    cells and each finite stamp keeps its own missing light.  The returned
    EPSFGrid is marked as holding the pixel window already, and cannot
    receive it a second time.  The core interpolates these arrays at each
    kernel sample's source position (eq:detector-sample), not merely at the
    receiving pixel.
    """
    from .level2 import EPSFGrid

    a = np.asarray(stamps, float)
    gx, gy = np.asarray(grid_x, float), np.asarray(grid_y, float)
    if a.ndim != 4 or a.shape[:2] != (len(gy), len(gx)):
        raise ValueError("raw OVERDIST grid must have shape (len(grid_y), len(grid_x), ny, nx)")
    rows, records = [], []
    for iy, y in enumerate(gy):
        row = []
        for ix, x in enumerate(gx):
            hd = dict(header)
            hd.update(DET_X=float(x), DET_Y=float(y), EXTNAME="OVERDIST")
            prepared = prepare_stpsf_overdist(a[iy, ix], hd, aperture=aperture)
            row.append(prepared.stamp)
            records.append(dict(index=[iy, ix], **prepared.metadata))
        rows.append(row)
    return EPSFGrid(
        np.asarray(rows),
        gx,
        gy,
        prepared.oversample,
        dict(header),
        "prepared raw OVERDIST nodes",
        "OVERDIST",
        "stpsf-prepared",
        True,
        preparation=dict(
            recipe="space-telescope note, Figure 8: STPSF - JWST/NIRCam",
            preparation="NIRCam direct OVERDIST grid",
            nodes=records,
            finite_normalization=False,
            integration_state="already integrated",
            physical_preparation="local sky area ratio at every cell, then the pixel window",
        ),
    )
