"""A grid of STPSF PSF stamps over a detector: the requests and the stored file.

Notation.  This module is part of UNDULA's STPSF and WCS interface.  It
repeats the first box of the space-telescope note's Figure 8, "Request a PSF
stamp", at every node of a tensor grid of detector positions, in the
figure's words:

    P_OD(l), P_OS(l)   the PSF stamp of a node, OVERDIST[l] (NIRCam) or
                       OVERSAMP[l] (Roman/WFI)                 [dimensionless]
    r                  the detector position of a node, r := (DET_X, DET_Y)
                       [px], the exact centre of its array

It prepares nothing.  The stamps stay raw, and the recipes run when the
loaders read the file (`undula.io.level2.epsf_transfer_from_grid`: NIRCam
OVERDIST nodes go to `undula.io.prepare_stpsf_grid`, WFI OVERSAMP nodes to
`undula.io.prepare_stpsf_roman_grid`).  A pipeline's own bookkeeping
(fingerprints, caches, provenance contracts, parallel requests) stays in the
pipeline.
"""
from __future__ import annotations

import json
import numbers
import re
from pathlib import Path

import numpy as np

#: The keys every node of a grid must share: one instrument configuration and
#: one sampling, whatever the detector position.  The keys that do change with
#: the position (DET_X, DET_Y, DETXPIXL, DETYPIXL, DET_V2, DET_V3, the pupil
#: file of a WFI field point, JITRSTRL) are not compared.
_SHARED_KEYS = ("INSTRUME", "DETECTOR", "DET_NAME", "APERNAME", "FILTER", "PUPIL", "EXTNAME",
                "PIXELSCL", "OVERSAMP", "DET_SAMP", "NORMALIZ", "VERSION", "DATAVERS",
                "SIAF_VER", "DISTORT", "OPD_FILE", "OPDSLICE", "PUPILOPD", "NWAVES",
                "JITRTYPE", "JITRSIGM", "CHDFTYPE", "CHDFSIGM", "IPCINST", "IPCFILE",
                "PPCFILE")
#: and the wavelengths, weights and SIAF distortion coefficients of a stamp
_SHARED_PATTERN = re.compile(r"(?:WAVE|WGHT)\d+|COEF_[XY]\d\d")
#: numbers in those keys must agree to this relative difference, text exactly.
#: STPSF 2.3 can vary the wavelength weights WGHTn of a fixed spectrum in the
#: last binary digit (~1e-16 relative) from one call to the next; 1e-12 is far
#: above that rounding and far below any change of spectrum.
_NUMBER_RTOL = 1e-12

#: the storage convention of the written file: raw calc_psf stamps, read by
#: their extension (see the ePSF convention rule in `undula.io._level2.stamps`,
#: block comment 'ePSF models')
_CONVENTION = "stpsf-calc-psf"


def _axis(values, name):
    """A one-dimensional increasing list of detector positions [px]."""
    a = np.asarray(values, float)
    if a.ndim != 1 or a.size < 1 or not np.all(np.isfinite(a)) or np.any(np.diff(a) <= 0):
        raise ValueError(f"{name} must be a one-dimensional increasing list of finite "
                         "detector positions [px]")
    return a


def _agree(value, first):
    """Whether a node's value of a shared key agrees with the first node's:
    equal, or two real numbers within the relative _NUMBER_RTOL."""
    if value == first:
        return True
    real = all(isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))
               for v in (value, first))
    return real and abs(value - first) <= _NUMBER_RTOL * max(abs(value), abs(first))


def request_psf_stamp_grid(request, instrument, grid_x, grid_y, *, source, fov_pixels,
                           oversample, **options):
    """One STPSF request per node of the tensor grid grid_x, grid_y [detector px].

    request     `undula.io.request_nircam_psf_stamp` or
                `undula.io.request_wfi_psf_stamp`
    instrument  the configured stpsf instrument (detector and filter set by
                the caller)
    grid_x, grid_y   the detector positions asked for along x and along y
                [px], each increasing
    source, fov_pixels, oversample, options
                handed to ``request`` at every node: the spectrum, the stamp
                size (ny, nx) in detector pixels, the stamp cells per
                detector pixel, further ``calc_psf`` arguments

    Returns ``(stamps, grid_x, grid_y, header)``: stamps[len(grid_y),
    len(grid_x), ny, nx], the raw PSF stamps; grid_x, grid_y as STPSF wrote
    them, the DET_X, DET_Y of the nodes, which must form the tensor grid
    asked for after STPSF's own rounding (one value per column and one per
    row, each less than a pixel from the position asked for, still
    increasing), else a ValueError; header of the first node, after checking
    that the keys every node must share (instrument, detector, aperture,
    filter, extension, sampling, versions, OPD, jitter, detector effects,
    and the WAVE, WGHT and COEF keys) agree: text exactly, numbers to a
    relative 1e-12, since STPSF 2.3 rounds the wavelength weights of one
    spectrum differently in the last binary digit from one call to the next.
    `write_epsf_grid` stores the result.

    Note
    ----
    Figure 8, "Request a PSF stamp", at every node (x_init, y_init):
        instrument.detector_position = (x_init, y_init)
        hdul = instrument.calc_psf(source=spectrum, fov_pixels=(ny, nx),
                                   oversample=oversample, normalize="first")
      Detector position   r := (DET_X, DET_Y)
    """
    from .stpsf import _value

    gx, gy = _axis(grid_x, "grid_x"), _axis(grid_y, "grid_y")
    stamps, headers = [], []
    for y in gy:
        for x in gx:
            stamp, header = request(instrument, float(x), float(y), source=source,
                                    fov_pixels=fov_pixels, oversample=oversample, **options)
            stamps.append(np.asarray(stamp, float))
            headers.append(header)
    if len({s.shape for s in stamps}) != 1:
        raise ValueError("the stamps of the grid differ in shape")
    first = headers[0]
    shared = _SHARED_KEYS + tuple(k for k in first.keys()
                                 if _SHARED_PATTERN.fullmatch(str(k).upper()))
    for k, header in enumerate(headers[1:], 1):
        iy, ix = divmod(k, gx.size)
        for key in shared:
            value, value_first = _value(header, key), _value(first, key)
            if not _agree(value, value_first):
                raise ValueError(
                    f"the stamp asked for at ({gx[ix]:g}, {gy[iy]:g}) differs from the first "
                    f"in {key}: {value!r} against {value_first!r}; the nodes of one grid "
                    "share one instrument configuration and one sampling (text exactly, "
                    f"numbers to a relative {_NUMBER_RTOL:g})")
    r = np.array([[float(_value(h, "DET_X")), float(_value(h, "DET_Y"))] for h in headers])
    r = r.reshape(gy.size, gx.size, 2)
    written_x, written_y = r[0, :, 0], r[:, 0, 1]
    if not (np.array_equal(r[..., 0], np.broadcast_to(written_x[None, :], r.shape[:2]))
            and np.array_equal(r[..., 1], np.broadcast_to(written_y[:, None], r.shape[:2]))):
        raise ValueError("the DET_X, DET_Y that STPSF wrote do not form a tensor grid: one "
                         "column of nodes must share DET_X, one row DET_Y")
    if np.any(np.abs(written_x - gx) >= 1) or np.any(np.abs(written_y - gy) >= 1):
        raise ValueError("STPSF wrote a detector position a pixel or more away from the one "
                         "asked for")
    if np.any(np.diff(written_x) <= 0) or np.any(np.diff(written_y) <= 0):
        raise ValueError(
            "after STPSF's rounding two columns or two rows of the grid fall on one detector "
            f"position (DET_X {written_x.tolist()}, DET_Y {written_y.tolist()}); space the "
            "nodes by at least one pixel")
    return np.stack(stamps).reshape(gy.size, gx.size, *stamps[0].shape), written_x, written_y, first


def write_epsf_grid(path, stamps, grid_x, grid_y, header):
    """Write the grid in the file layout that read_epsf_grid already reads.

    The layout is the ``.npz`` one of `undula.io.level2.read_epsf_grid`
    (``path`` must end in ``.npz``): ``stamps`` (len(grid_y), len(grid_x),
    ny, nx), ``grid_x``, ``grid_y`` [detector px], ``oversample`` (the
    header's OVERSAMP), ``header_json`` (the header; HISTORY and COMMENT as
    text), ``pixel_integrated`` False and ``convention`` "stpsf-calc-psf":
    raw PSF stamps as calc_psf returned them, as `request_psf_stamp_grid`
    gives them.  The loaders hand such a file to the instrument's recipe (a
    NIRCam OVERDIST, a WFI OVERSAMP).  The arrays are written as they are:
    never normalized, shifted or integrated.  The file appears complete or
    not at all (a temporary file beside it, then a rename).

    Returns the path written.
    """
    from .._atomic import atomic_path
    from ._level2.stamps import _header_record
    from .stpsf import _value

    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError(f"{path}: write_epsf_grid writes the .npz layout of read_epsf_grid; "
                         "give a path ending in .npz")
    a = np.asarray(stamps, float)
    gx, gy = _axis(grid_x, "grid_x"), _axis(grid_y, "grid_y")
    if a.ndim != 4 or a.shape[:2] != (gy.size, gx.size) or not np.all(np.isfinite(a)):
        raise ValueError("stamps must be finite, of shape (len(grid_y), len(grid_x), ny, nx)")
    oversample = _value(header, "OVERSAMP")
    if oversample is None:
        raise ValueError("the header carries no OVERSAMP: the sampling of the stamps is unknown")
    payload = json.dumps(_header_record(header))
    with atomic_path(path) as temporary:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, stamps=a, grid_x=gx, grid_y=gy,
                                oversample=np.array(float(oversample)),
                                header_json=np.array(payload),
                                pixel_integrated=np.array(False),
                                convention=np.array(_CONVENTION))
    return path
