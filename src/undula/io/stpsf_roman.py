"""The Roman/WFI recipe for STPSF: from an OVERSAMP stamp to the effective PSF.

Notation.  This module is part of UNDULA's STPSF and WCS interface.  It
follows Figure 8 of the space-telescope note ("From Photons to Level 2 Pixel
Values for Space-Based Telescopes"; the page "A practical recipe for STPSF -
Roman/WFI") line by line, in the figure's own words and letters, not in the
paper's:

    P_OS(l)     the PSF stamp, OVERSAMP[l]                     [dimensionless]
    r           the detector position, r := (DET_X, DET_Y)     [px]; "the
                source position r lies at the exact centre of the OVERSAMP
                array"
    w, h        the sampling pitches, w = h := 1 / oversample  [px]
    p_r         the band-weighted PSF, p_r(u_l - r) = P_OS(l) / (w h)   [px^-2]
    C           the charge diffusion kernel, applied here, once
    e~_r        the no-pixel effective PSF, e~_r = p_r * C     [px^-2]
    e_r         the effective PSF, e_r = e~_r * Pi             [dimensionless]
    Omega_geo   the geometric solid angle of a pixel           [sr]
    kappa_i(r)  the effective response kernel,
                kappa_i(r) = e_r(u_i - r) / Omega_geo,i        [sr^-1]

The PSF stamp contains pointing jitter, without charge diffusion, coupling or
pixel integration.  The recipe adds the selected charge diffusion once and
the pixel window once.  The arrays here hold shares of the cells, that is
the densities above times the cell area w h; a stamp is never divided by its
sum.  The division by Omega_geo (UNDULA takes surface-brightness images
only) is left to the exposure's geometry, which takes the solid
angles from the exposure's WCS.
"""
from __future__ import annotations

import re

import numpy as np

from .stpsf import (
    STPSF_CHECKED_VERSIONS,
    PreparedSTPSF,
    _request_psf_stamp,
    _value,
    check_stpsf_version,
)

ROMAN_RECIPE = "roman-wfi-oversamp-v1"
OU_CD_SCALE = 0.3279
OU_CD_COMPONENTS = ((0.17519, 0.4522), (0.53146, 0.8050), (0.29335, 1.4329))
OU_CD_MIXTURE = tuple((weight, coefficient * OU_CD_SCALE)
                      for weight, coefficient in OU_CD_COMPONENTS)


def roman_diffusion_components(spec, pixel_scale):
    """Return Gaussian-mixture weights and native-pixel standard deviations.

    None or zero disables diffusion. ``openuniverse`` selects one three-Gaussian
    mixture. A scalar gives a Gaussian sigma in arcsec; an explicit Gaussian
    mapping uses ``sigma_native`` or ``sigma_arcsec``. Fixed sampled kernels
    are accepted by :func:`roman_no_pixel_effective_psf` instead of this helper.
    """
    if spec is None or (np.isscalar(spec) and not isinstance(spec, str) and spec == 0):
        return None
    if isinstance(spec, str) and spec == "openuniverse":
        return list(OU_CD_MIXTURE)
    if isinstance(spec, str):
        raise ValueError(
            "unknown charge_diffusion; use 'openuniverse', a Gaussian, a fixed kernel, or None"
        )
    if isinstance(spec, dict):
        if spec.get("kind") != "gaussian":
            raise ValueError("Gaussian diffusion requires kind='gaussian'")
        if ("sigma_native" in spec) == ("sigma_arcsec" in spec):
            raise ValueError(
                "Gaussian diffusion requires exactly one of sigma_native or sigma_arcsec"
            )
        sigma = (float(spec["sigma_native"]) if "sigma_native" in spec
                 else float(spec["sigma_arcsec"]) / float(pixel_scale))
    else:
        sigma = float(spec) / float(pixel_scale)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Gaussian diffusion sigma must be finite and nonnegative")
    return [(1.0, sigma)] if sigma else None


def apply_roman_diffusion(stamp, oversample, components):
    """Apply one finite-window mixture, preserving the established Roman arithmetic."""
    from scipy.ndimage import gaussian_filter
    image = np.asarray(stamp, float)
    if components is None:
        return image.copy()
    out = np.zeros_like(image, dtype=float)
    for weight, sigma in components:
        out += weight * gaussian_filter(image, sigma * oversample, mode="constant", cval=0.0)
    return out


def _fixed_kernel(stamp, oversample, specification):
    """Apply a declared discrete linear kernel without silently changing its sum."""
    from scipy.signal import fftconvolve
    if not isinstance(specification, dict) or specification.get("kind") != "kernel":
        raise ValueError("A supplied detector kernel requires kind='kernel', values, and sampling")
    kernel = np.asarray(specification.get("values"), float)
    if (kernel.ndim != 2 or min(kernel.shape) < 1 or any(n % 2 != 1 for n in kernel.shape)
            or not np.all(np.isfinite(kernel))):
        raise ValueError(
            "A detector kernel must be finite with odd two-dimensional shape and a centered origin"
        )
    if not np.isclose(kernel.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError(
            "A detector spreading kernel must sum to one; it is never silently normalized"
        )
    sampling = specification.get("sampling")
    if sampling == "native":
        expanded = np.zeros(((kernel.shape[0]-1)*oversample+1,
                             (kernel.shape[1]-1)*oversample+1))
        expanded[::oversample, ::oversample] = kernel
        kernel = expanded
    elif sampling == "fine":
        if specification.get("oversample") != oversample:
            raise ValueError("A fine-grid detector kernel must declare the matching oversample")
    else:
        raise ValueError("A detector kernel must declare sampling='native' or 'fine'")
    return fftconvolve(stamp, kernel, mode="same")


def _raw_contract(stamp, header):
    image = np.asarray(stamp, float)
    if image.ndim != 2 or min(image.shape) < 2 or not np.all(np.isfinite(image)):
        raise ValueError("Roman OVERSAMP requires finite two-dimensional samples")
    if str(_value(header, "INSTRUME", "")).upper() != "WFI":
        raise ValueError("Roman adoption supports STPSF WFI OVERSAMP only")
    if str(_value(header, "EXTNAME", "")).upper() != "OVERSAMP":
        raise ValueError(
            "Roman adoption requires raw OVERSAMP, never OVERDIST or a prepared psf_grid"
        )
    detector = str(_value(header, "DETECTOR", ""))
    if re.fullmatch(r"(?:SCA|WFI)\d{2}", detector) is None or not _value(header, "FILTER"):
        raise ValueError("Roman OVERSAMP requires its detector and filter identity")
    os = float(_value(header, "OVERSAMP", np.nan))
    if not np.isfinite(os) or os < 1 or os != int(os):
        raise ValueError("Roman OVERSAMP must specify positive integer oversampling")
    os = int(os)
    if float(_value(header, "DET_SAMP", os)) != os:
        raise ValueError("Roman OVERSAMP and DET_SAMP disagree")
    pitch = float(_value(header, "PIXELSCL", np.nan))
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Roman OVERSAMP needs a positive PIXELSCL")
    if str(_value(header, "NORMALIZ", "")) != "first":
        raise ValueError(
            "Roman OVERSAMP requires normalize='first'; finite images are not normalized"
        )
    # Detector position r := (DET_X, DET_Y): the position of the array's exact
    # centre, which STPSF writes for every instrument.
    position = np.array([_value(header, "DET_X", np.nan), _value(header, "DET_Y", np.nan)], float)
    if not np.all(np.isfinite(position)):
        raise ValueError("Roman OVERSAMP needs DET_X, DET_Y, its detector position r "
                         "(the position of the array's exact centre)")
    # DETXPIXL, DETYPIXL is the position the optics were computed for; STPSF adds
    # 0.5 to both to get DET_X, DET_Y when the stamp has an even number of
    # detector pixels. Checked only, never used as r.
    asked = [_value(header, "DETXPIXL"), _value(header, "DETYPIXL")]
    if all(v is not None for v in asked):
        expected = 0.5 if (image.shape[0] / os) % 2 == 0 else 0.0
        if not np.allclose(position - np.asarray(asked, float), expected, rtol=0, atol=1e-9):
            raise ValueError(
                f"Roman OVERSAMP: DET_X, DET_Y = {position.tolist()} and DETXPIXL, DETYPIXL = "
                f"{[float(v) for v in asked]} do not differ by {expected:g} px, as a stamp of "
                f"{image.shape[0] / os:g} detector pixels requires")
    if (any(_value(header, key) not in (None, False, 0, "", "None", "none", "N/A")
            for key in ("CHDFTYPE", "CHDFSIGM", "IPCINST", "IPCFILE", "PPCFILE"))
            or bool(_value(header, "PIXINT", False))):
        raise ValueError(
            "Roman OVERSAMP already declares detector effects or pixel integration; refusing "
            "double application"
        )
    if not np.isfinite(image.sum()) or image.sum() <= 0:
        raise ValueError("Roman OVERSAMP must retain positive finite source amplitude")
    return image, os, pitch * os, position.tolist()


def request_wfi_psf_stamp(wfi, x_init, y_init, *, source, fov_pixels, oversample, **options):
    """Ask STPSF for one Roman/WFI PSF stamp, as the note's Figure 8 does.

    wfi         an ``stpsf.roman.WFI`` instrument with its detector and
                filter set (and whatever else the caller configures).  This
                function only sets the position and makes the call.
    x_init, y_init   the detector position asked for [px].  STPSF 2.1 drops
                the fractional parts (STPSF 2.3 keeps them), adds 0.5 to both
                if the stamp has an even number of detector pixels, and
                writes the result to DET_X and DET_Y: that pair, not the pair
                asked for, is r.
    source, fov_pixels, oversample, options   as for
                `undula.io.stpsf.request_nircam_psf_stamp`

    Returns ``(P_OS, header)``: the OVERSAMP array and its header, ready for
    `prepare_stpsf_roman`.

    Note
    ----
    Figure 8 (continued), "Request a PSF stamp".
        wfi.detector_position = (x_init, y_init)
        hdul = wfi.calc_psf(source=spectrum, fov_pixels=(ny, nx),
                            oversample=oversample, normalize="first")
      PSF stamp   P_OS(l) := OVERSAMP[l]; it contains pointing jitter without
                  charge diffusion, coupling, or pixel integration
    """
    P_OS, header = _request_psf_stamp(wfi, x_init, y_init, source=source,
                                      fov_pixels=fov_pixels, oversample=oversample,
                                      extension="OVERSAMP", options=options)
    if str(_value(header, "INSTRUME", "WFI")).upper() != "WFI":
        raise ValueError("request_wfi_psf_stamp needs an stpsf.roman.WFI instrument")
    return P_OS, header


def roman_no_pixel_effective_psf(stamp, header, *, diffusion=None, coupling=None):
    """The no-pixel effective PSF of one WFI PSF stamp, with its record.

    Takes the OVERSAMP array P_OS and returns e~_r = p_r * C as shares of
    the cells, that is e~_r times the cell area w h, where p_r = P_OS / (w h)
    is the band-weighted PSF and C the selected charge diffusion.  A truth
    renderer consumes these shares and applies its pixel window while
    drawing.  No SIAF warp, amplitude restoration, shift, or division by the
    geometric solid angle occurs here.  Coupling is an explicit fixed linear
    kernel; this function does not imply a calibrated Roman IPC or PPC model.

    Note
    ----
    Figure 8 (continued; a practical recipe for STPSF - Roman/WFI).
      PSF stamp               P_OS(l) := OVERSAMP[l]
      Detector position       r := (DET_X, DET_Y)
      Sampling pitches        w = h := 1 / oversample
      Band-weighted PSF       p_r(u_l - r) = P_OS(l) / (w h)
      No-pixel effective PSF  e~_r = p_r * C
    """
    image, os, scale, position = _raw_contract(stamp, header)
    stpsf_version = _value(header, "VERSION")
    version_checked = check_stpsf_version(stpsf_version, "the OVERSAMP stamp", "WFI")
    original_sum = float(image.sum())
    if isinstance(diffusion, dict) and diffusion.get("kind") == "kernel":
        result = _fixed_kernel(image, os, diffusion)
        diffusion_record = dict(diffusion)
    else:
        components = roman_diffusion_components(diffusion, scale)
        result = apply_roman_diffusion(image, os, components)
        diffusion_record = dict(kind="gaussian-mixture" if components else "disabled",
                                components=components)
    if coupling is not None:
        result = _fixed_kernel(result, os, coupling)
    record = dict(
        recipe=ROMAN_RECIPE,
        note="space-telescope note, Figure 8 (continued): STPSF - Roman/WFI",
        instrument="Roman WFI",
        source_extension="OVERSAMP",
        stpsf_version=None if stpsf_version is None else str(stpsf_version),
        stpsf_version_checked=version_checked,
        stpsf_checked_versions=list(STPSF_CHECKED_VERSIONS["WFI"]),
        source_detector_xy=position,
        sampling_pitches_w_h=[1 / os, 1 / os],
        detector_fine_cell_area=1 / os**2,
        anchor="source position r at the exact array centre",
        geometric_solid_angle=("not in this array: the exposure's geometry divides by "
                               "Omega_geo once, when the kernel is built"),
        finite_normalization=False,
        input_state="PSF stamp P_OS: the shares of the OVERSAMP cells",
        output_state="no-pixel effective PSF e~_r times the detector fine-cell area",
        native_pixel_integrations=0,
        original_sum=original_sum,
        prepared_sum=float(result.sum()),
        detector_effects=dict(
            optical_jitter="retained from producer",
            intrinsic_distortion="retained; no additional SIAF image warp",
            added_diffusion=diffusion_record,
            added_coupling=coupling,
            application_count=1,
        ),
        source_header={
            key: _value(header, key)
            for key in (
                "INSTRUME",
                "FILTER",
                "DETECTOR",
                "VERSION",
                "DATAVERS",
                "NORMALIZ",
                "PIXELSCL",
                "OVERSAMP",
                "DET_SAMP",
                "DET_X",
                "DET_Y",
                "DETXPIXL",
                "DETYPIXL",
                "JITRTYPE",
                "JITRSIGM",
            )
        },
    )
    return result, record


def integrate_roman_pixel(over, oversample):
    """The pixel window, once: e_r = e~_r * Pi, on Roman's existing odd grid.

    ``over`` holds the no-pixel effective PSF as shares of the cells
    (`roman_no_pixel_effective_psf`).  The window is the integral of an
    interpolant of those samples over a 1-by-1 detector pixel (GalSim's
    ``InterpolatedImage`` convolved with ``Pixel(1)``).  Raw 650-by-650
    OVERSAMP samples at oversampling 10 and half-width 32 yield the
    established 641-by-641 array.  GalSim no_pixel drawing stores the
    fine-cell area once.  The finite source amplitude is preserved.
    """
    import galsim
    os = int(oversample)
    if os < 1 or os != oversample:
        raise ValueError("Roman pixel integration requires positive integer oversampling")
    image = np.asarray(over, float)
    if image.ndim != 2 or image.shape[0] != image.shape[1] or not np.all(np.isfinite(image)):
        raise ValueError("Roman pixel integration requires a finite square pre-pixel image")
    half = (image.shape[0] // os - 1) // 2
    npix = 2 * half * os + 1
    profile = galsim.InterpolatedImage(galsim.Image(np.ascontiguousarray(image), scale=1/os))
    effective = galsim.Convolve(profile, galsim.Pixel(1.0))
    return effective.drawImage(nx=npix, ny=npix, scale=1/os, method="no_pixel").array.astype(float)


def prepare_stpsf_roman(stamp, header, *, diffusion=None, coupling=None,
                       wcs_position_type=None, gaussian_window_r50=None, Omega_geo=None):
    """The effective PSF e_r of one WFI PSF stamp P_OS (Figure 8 of the note).

    stamp, header   the OVERSAMP array P_OS and its header, as STPSF returns
                    them (`request_wfi_psf_stamp`)
    diffusion       the charge diffusion C, applied once: "openuniverse", a
                    Gaussian, a fixed kernel, or None
    coupling        an optional fixed linear kernel, applied once after C
    wcs_position_type   None (default): nothing more.  A centroid type also
                    measures the WCS offset vector c of this stamp's own
                    spectrum and puts it in the record.  It shifts nothing
                    and corrects no WCS (see `prepare_stpsf_overdist`)
    gaussian_window_r50, Omega_geo
                    passed to `undula.preparation.measure_wcs_offset_vector`
                    for that measurement; a surface-brightness image needs
                    ``Omega_geo``

    Returns a `PreparedSTPSF`.

    Note
    ----
    Figure 8 (continued; a practical recipe for STPSF - Roman/WFI).
      Band-weighted PSF       p_r(u_l - r) = P_OS(l) / (w h)
      No-pixel effective PSF  e~_r = p_r * C
      Effective PSF           e_r = e~_r * Pi
    Left to the exposure's geometry:
      Effective Response Kernel  kappa_i(r) = e_r(u_i - r) / Omega_geo,i
    """
    over, metadata = roman_no_pixel_effective_psf(stamp, header, diffusion=diffusion,
                                                  coupling=coupling)
    os = int(_value(header, "OVERSAMP"))
    prepared = integrate_roman_pixel(over, os)
    origin = tuple((np.asarray(prepared.shape[::-1])-1)/2)
    metadata.update(
        output_state="effective PSF e_r times the detector fine-cell area",
        native_pixel_integrations=1,
        prepared_sum=float(prepared.sum()),
        integration=(
            "the pixel window, once: GalSim InterpolatedImage and one Pixel(1), no_pixel "
            "drawing on the retained odd grid"
        ),
        wcs_offset_vector_computed=wcs_position_type is not None,
        profile_shift_applied=False,
    )
    if wcs_position_type is not None:
        from ..preparation import measure_wcs_offset_vector
        measured = measure_wcs_offset_vector(
            prepared, (float(os), float(os)), wcs_position_type=wcs_position_type,
            origins=origin, source_positions=metadata["source_detector_xy"],
            Omega_geo=Omega_geo,
            gaussian_window_r50=gaussian_window_r50)
        metadata["wcs_offset_vector"] = measured.to_dict()
    return PreparedSTPSF(prepared, (float(os), float(os)), origin, metadata, dict(header))


#: the keys of the detector position the optics were computed for, which
#: belong to one node only (`prepare_stpsf_roman_grid`)
_NODE_ONLY_KEYS = ("DETXPIXL", "DETYPIXL")


def prepare_stpsf_roman_grid(stamps, grid_x, grid_y, header, *, diffusion=None, coupling=None):
    """The effective PSF of a grid of WFI PSF stamps, one source position each.

    The WFI twin of `undula.io.stpsf.prepare_stpsf_grid`.  All stamps share
    the detector, the filter and the OVERSAMP sampling of ``header``.  The
    source positions ``grid_x``, ``grid_y`` replace DET_X, DET_Y at every
    node (DETXPIXL, DETYPIXL, which belong to one node only, are left out),
    and every node goes through `prepare_stpsf_roman`: the charge diffusion
    C once, then the pixel window once; each finite stamp keeps its own
    missing light.  The returned EPSFGrid is marked as holding the pixel
    window already, and cannot receive it a second time.

    stamps      the OVERSAMP arrays P_OS, (len(grid_y), len(grid_x), ny, nx)
    diffusion, coupling   as for `prepare_stpsf_roman`, the same at every node

    Note
    ----
    Figure 8 (continued; a practical recipe for STPSF - Roman/WFI), at every
    node:
      Detector position       r := (DET_X, DET_Y)
      Band-weighted PSF       p_r(u_l - r) = P_OS(l) / (w h)
      No-pixel effective PSF  e~_r = p_r * C
      Effective PSF           e_r = e~_r * Pi
    """
    from .level2 import EPSFGrid

    a = np.asarray(stamps, float)
    gx, gy = np.asarray(grid_x, float), np.asarray(grid_y, float)
    if a.ndim != 4 or a.shape[:2] != (len(gy), len(gx)):
        raise ValueError("raw OVERSAMP grid must have shape (len(grid_y), len(grid_x), ny, nx)")
    shared = {k: v for k, v in dict(header).items() if str(k).upper() not in _NODE_ONLY_KEYS}
    rows, records = [], []
    for iy, y in enumerate(gy):
        row = []
        for ix, x in enumerate(gx):
            hd = dict(shared)
            hd.update(DET_X=float(x), DET_Y=float(y), EXTNAME="OVERSAMP")
            prepared = prepare_stpsf_roman(a[iy, ix], hd, diffusion=diffusion, coupling=coupling)
            row.append(prepared.stamp)
            records.append(dict(index=[iy, ix], **prepared.metadata))
        rows.append(row)
    return EPSFGrid(
        np.asarray(rows),
        gx,
        gy,
        prepared.oversample,
        dict(header),
        "prepared raw OVERSAMP nodes",
        "OVERSAMP",
        "stpsf-prepared",
        True,
        preparation=dict(
            recipe=ROMAN_RECIPE,
            note="space-telescope note, Figure 8 (continued): STPSF - Roman/WFI",
            preparation="WFI direct OVERSAMP grid",
            nodes=records,
            finite_normalization=False,
            integration_state="already integrated",
            physical_preparation="the charge diffusion C once, then the pixel window",
        ),
    )
