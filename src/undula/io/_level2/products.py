"""Units and the product files (`undula.io.level2`).

The solid angle of the shared-plane coordinate unit, the conversion to Jy and AB
magnitudes, and the writing and reading of the products and the summary.

A fitted point-source amplitude on a real WCS is a flux density: the kernel
of a surface-brightness image is divided by the geometric solid angle of the
receiving pixel in steradians (the space-telescope note's Figure 8,
kappa_i(r) = e_r(u_i - r) / Omega_geo,i), so that pixel value = flux density
x kernel (the note's Figure 5).  For an image in MJy/sr the amplitude is in MJy.  It
does not depend on the shared-plane coordinate unit.

Paper: Sec. 2.1 (sec:reference-pixel) and Sec. 8.1 (sec:jwst-reduction)
apply this per-steradian unit conversion to calibrated MJy/sr exposures, so
a fitted amplitude is directly in MJy and flux_to_jy multiplies by 1e6 only;
plane_unit_sr(tile) records the shared-plane unit solid angle Omega_0.
"""

from __future__ import annotations

import json
import logging
import os
import re

import numpy as np

from ..adapters import TileDefinition

logger = logging.getLogger("undula.io.level2")

_COUNT_UNIT_RE = re.compile(
    r"(?:^|[^A-Za-z])(counts?|cts?|dn|adu|electrons?|e-|photons?|ph)(?:$|[^A-Za-z0-9])",
    re.IGNORECASE,
)
_MJY_PER_SR_RE = re.compile(r"MJy\s*(?:/\s*sr|\s+sr(?:\*\*-1|\^-1|-1))")


def _is_mjy_per_sr(bunit) -> bool:
    """Case-sensitive test for surface brightness in ``MJy/sr`` (`10^6 Jy/sr`)."""
    if not isinstance(bunit, str):
        return False
    text = bunit.strip()
    if not text:
        return False
    try:
        from astropy import units as u
    except ImportError:
        return bool(_MJY_PER_SR_RE.fullmatch(text))
    try:
        unit = u.Unit(text)
    except (ValueError, TypeError):
        return False
    return bool(unit == (u.MJy / u.sr))


def _count_unit_error(what: str, bunit) -> ValueError:
    return ValueError(
        f"{what}: {bunit!r} is a count or count-rate unit; UNDULA takes calibrated "
        "surface-brightness images only (convert count-rate products first with "
        "undula.io.count_rate_to_surface_brightness)"
    )


def validate_surface_brightness_unit(bunit, *, what: str = "bunit"):
    """Parse ``bunit`` with case-sensitive SI prefixes and verify surface brightness."""
    if not isinstance(bunit, str) or not bunit.strip():
        raise ValueError(
            f"{what}: expected a nonempty surface-brightness unit string, got {bunit!r}"
        )
    text = bunit.strip()
    if _COUNT_UNIT_RE.search(text):
        raise _count_unit_error(what, bunit)
    try:
        from astropy import units as u
    except ImportError:
        if "/" not in text and "sr" not in text and "beam" not in text and "arcsec" not in text:
            raise ValueError(
                f"{what}: {bunit!r} is not a surface-brightness unit (expected flux or "
                "intensity per solid angle, e.g. 'MJy/sr')"
            )
        return text
    try:
        unit = u.Unit(text)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{what}: unrecognized physical unit {bunit!r}") from exc
    dec = unit.decompose()
    count_bases = {
        base
        for name in ("DN", "adu", "ct", "pix", "ph", "electron")
        if (base := getattr(u, name, None)) is not None
    }
    if set(dec.bases) & count_bases:
        raise _count_unit_error(what, bunit)
    powers = dict(zip(dec.bases, dec.powers))
    has_solid_angle = powers.get(u.rad) == -2 or powers.get(getattr(u, "beam", None)) == -1
    if not has_solid_angle or len(powers) < 2:
        raise ValueError(
            f"{what}: {bunit!r} is not a surface-brightness unit (expected flux or "
            "intensity per solid angle, e.g. 'MJy/sr'; convert count-rate images first "
            "with undula.io.count_rate_to_surface_brightness)"
        )
    return unit


def plane_unit_sr(tile: TileDefinition) -> float:
    """Nominal shared-plane coordinate-unit solid angle, with the exact arcsec-to-radian factor."""
    return (float(tile.plane_scale) * np.pi / (180.0 * 3600.0)) ** 2


def flux_to_jy(flux, bunit="MJy/sr") -> float:
    """A fitted point-source flux density (image units x steradian: MJy for
    JWST products in MJy/sr) -> Jy."""
    if not _is_mjy_per_sr(bunit):
        raise ValueError(f"unit conversion implemented for MJy/sr only, got {bunit!r}")
    return float(flux) * 1e6


def ab_mag(flux_jy) -> float | None:
    return float(-2.5 * np.log10(flux_jy / 3631.0)) if flux_jy > 0 else None


# ------------------------------------------------------------------- products
def write_products(
    out_dir,
    products: dict,
    summary: dict | None = None,
    header=None,
    select=None,
    prefix="",
    overwrite=True,
    dtype=np.float32,
) -> list:
    """Write delivered products one array per FITS file, plus summary.json.

    products : {name: array} or {name: (array, header)}; the array is
               written as the primary HDU of ``{prefix}{name}.fits`` with
               the given header (default: ``header``, e.g. the science
               cutout's WCS) and BUNIT/EXTNAME cards.  Names are the
               filenames, so spell them the way the files should read
               (``undula.workflow`` uses lower-case words, e.g.
               ``native_difference``, ``delivered_difference``); the name
               is kept verbatim in the ``PRODUCT`` card, which
               `read_products` keys on.
    select   : optional iterable of names to write (default: all).
    Returns the list of files written.
    """
    from astropy.io import fits

    os.makedirs(out_dir, exist_ok=True)
    written = []
    selected = None if select is None else set(select)
    names = [n for n in products if selected is None or n in selected]
    for name in names:
        val = products[name]
        arr, hdr = val if isinstance(val, tuple) else (val, header)
        h = fits.Header(hdr).copy() if hdr is not None else fits.Header()
        h["EXTNAME"] = name.upper()[:68]
        h["PRODUCT"] = (name, "UNDULA delivered product")
        data = np.asarray(arr)
        if data.dtype.kind == "f" and dtype is not None:
            data = data.astype(dtype)
        path = os.path.join(out_dir, f"{prefix}{name}.fits")
        from ..._atomic import atomic_path
        if not overwrite and os.path.exists(path):
            raise FileExistsError(path)
        with atomic_path(path) as temporary:
            fits.PrimaryHDU(data, header=h).writeto(temporary, overwrite=True)
        written.append(path)
    if summary is not None:
        from ..._atomic import atomic_path
        summary_path = os.path.join(out_dir, f"{prefix}summary.json")
        if not overwrite and os.path.exists(summary_path):
            raise FileExistsError(summary_path)
        with atomic_path(summary_path) as temporary:
            with open(temporary, "w") as fh:
                json.dump(summary, fh, indent=1, default=_json_default)
        written.append(os.path.join(out_dir, f"{prefix}summary.json"))
    logger.info("wrote %d product files to %s", len(written), out_dir)
    return written


def write_summary_text(out_dir, text, prefix=""):
    """Write an already-encoded summary to ``{prefix}summary.json``
    atomically -- the same file `write_products(summary=...)` writes,
    for callers that encode it themselves."""
    from ..._atomic import atomic_path

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{prefix}summary.json")
    with atomic_path(path) as temporary:
        with open(temporary, "w") as fh:
            fh.write(text)
    return path


def read_products(out_dir, names=None, prefix=""):
    """Read products written by `write_products`: returns ``(arrays, headers,
    summary)`` with arrays keyed by name (files ``{prefix}{name}.fits``)."""
    import glob

    from astropy.io import fits

    arrays, headers = {}, {}
    files = (
        glob.glob(os.path.join(out_dir, f"{prefix}*.fits"))
        if names is None
        else [os.path.join(out_dir, f"{prefix}{n}.fits") for n in names]
    )
    for f in sorted(files):
        if os.path.basename(f).startswith(".") or ".tmp" in os.path.basename(f):
            continue
        with fits.open(f, memmap=False) as h:
            name = h[0].header.get("PRODUCT", os.path.basename(f)[len(prefix) : -5])
            arrays[name] = np.array(h[0].data)
            headers[name] = h[0].header.copy()
    sp = os.path.join(out_dir, f"{prefix}summary.json")
    summary = json.load(open(sp)) if os.path.exists(sp) else None
    return arrays, headers, summary


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def __getattr__(name):
    if name == "plane_pixel_sr":
        raise AttributeError(
            "plane_pixel_sr was renamed to plane_unit_sr (shared-plane coordinate-unit solid angle)"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
