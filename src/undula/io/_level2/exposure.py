"""Reading a calibrated level-2 exposure (`undula.io.level2`).

`Level2Exposure` and `read_level2`, the masks (`mask_from_dq` with JWST's DQ
bits, `valid_mask`) and the split of the noise into its scene-independent and
physical parts (`noise_split`).
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field

import numpy as np

from ...geometry import normalize_wcs_position_type

logger = logging.getLogger("undula.io.level2")


_UNSET = object()

# JWST DQ bit definitions (jwst.datamodels.dqflags.pixel); other pipelines
# may pass their own mapping to `mask_from_dq`.
JWST_DQ_BITS = {
    "DO_NOT_USE": 0,
    "SATURATED": 1,
    "JUMP_DET": 2,
    "DROPOUT": 3,
    "OUTLIER": 4,
    "PERSISTENCE": 5,
    "AD_FLOOR": 6,
    "CHARGELOSS": 7,
    "UNRELIABLE_ERROR": 8,
    "NON_SCIENCE": 9,
    "DEAD": 10,
    "HOT": 11,
    "WARM": 12,
    "LOW_QE": 13,
    "RC": 14,
    "TELEGRAPH": 15,
    "NONLINEAR": 16,
    "BAD_REF_PIXEL": 17,
    "NO_FLAT_FIELD": 18,
    "NO_GAIN_VALUE": 19,
    "NO_LIN_CORR": 20,
    "NO_SAT_CHECK": 21,
    "UNRELIABLE_BIAS": 22,
    "UNRELIABLE_DARK": 23,
    "UNRELIABLE_SLOPE": 24,
    "UNRELIABLE_FLAT": 25,
    "OPEN": 26,
    "ADJ_OPEN": 27,
    "FLUX_ESTIMATED": 28,
    "MSA_FAILED_OPEN": 29,
    "OTHER_BAD_PIXEL": 30,
    "REFERENCE_PIXEL": 31,
}


@dataclass
class Level2Exposure:
    """One calibrated exposure: arrays, WCS, and the metadata the framework
    reads.  ``var_*`` planes may be None when the product lacks them.
    ``wcs_position_type`` is the WCS position type the reader was told
    (one of ``undula.geometry.WCS_POSITION_TYPES``; None =
    not declared yet, and `place_exposure` then needs it)."""

    path: str
    sci: np.ndarray
    err: np.ndarray
    dq: np.ndarray | None
    var_rnoise: np.ndarray | None
    var_poisson: np.ndarray | None
    var_flat: np.ndarray | None
    wcs: object
    header_primary: object
    header_sci: object
    pixel_scale: float  # arcsec per pixel (from the CD/PC matrix)
    pixar_sr: float | None  # pixel solid angle, sr (BUNIT MJy/sr products)
    meta: dict = field(default_factory=dict)
    wcs_position_type: str | None = None  # the declared WCS position type (no default)
    area: np.ndarray | None = None  # AREA: relative pixel area (Omega_geo = AREA x PIXAR_SR)

    @property
    def shape(self):
        return self.sci.shape


def read_level2(
    path,
    sci="SCI",
    err="ERR",
    dq="DQ",
    var_rnoise="VAR_RNOISE",
    var_poisson="VAR_POISSON",
    var_flat="VAR_FLAT",
    wcs="auto",
    meta_keys=(
        "DETECTOR",
        "FILTER",
        "PUPIL",
        "DATE-OBS",
        "TIME-OBS",
        "EFFEXPTM",
        "INSTRUME",
        "BUNIT",
    ),
    *,
    wcs_position_type=None,
    bunit: str | None = None,
) -> Level2Exposure:
    """Read a level-2 product.  Missing optional extensions become None.

    wcs : 'auto' (astropy WCS from the SCI header -- a TAN(-SIP) solution
          as written by JWST and most pipelines) or an astropy WCS object.
          GWCS objects are not supported because the downstream helpers
          (`tile_from_exposure`, `place_exposure`, the workflow) rely on
          the astropy WCS API (`pixel_scale_matrix`, slicing, `to_header`).
    wcs_position_type : the WCS position type:
          "gaussian-window-centroid" or "first-moment-centroid" for a WCS
          fitted to centroids of stars (the JWST pipeline's alignment and
          an astrometric registration measure source centroids), "chief-ray"
          for a WCS that uses the reference chief-ray landing point, as in
          a simulation.  There is NO default: it is kept on the exposure
          and used by `place_exposure`, which refuses to place an exposure
          whose WCS position type nobody declared (pass it here or there).
    """
    from astropy.io import fits
    from astropy.wcs import WCS

    wcs_position_type = normalize_wcs_position_type(wcs_position_type, allow_none=True,
                                    what="read_level2(wcs_position_type=...)")
    if isinstance(wcs, str) and wcs == "gwcs":
        raise ValueError(
            "read_level2(wcs='gwcs') was removed: the downstream helpers need "
            "the astropy WCS API (pixel_scale_matrix, slicing, to_header), "
            "which a GWCS object does not provide.  Use wcs='auto' (the SCI "
            "header's TAN-SIP solution) or pass an astropy WCS object")
    with fits.open(path, memmap=False) as h:
        names = {hd.name for hd in h}

        def get(name):
            if name is None or name not in names:
                return None
            return np.array(h[name].data, float)

        S = get(sci)
        if S is None:
            raise ValueError(f"{path}: no {sci!r} extension")
        E = get(err)
        if E is None:
            raise ValueError(f"{path}: no {err!r} extension (an error plane is required)")
        D = h[dq].data.astype(np.uint32) if dq in names else None
        hp, hs = h[0].header, h[sci].header
        if isinstance(wcs, str) and wcs == "auto":
            w = WCS(hs)
        elif isinstance(wcs, str):
            raise ValueError(f"wcs must be 'auto' or an astropy WCS object, got {wcs!r}")
        else:
            w = wcs
        try:
            cd = w.pixel_scale_matrix
            scale = float(np.sqrt(abs(np.linalg.det(cd))) * 3600.0)
        except AttributeError:
            scale = float(hs.get("PIXAR_A2", hp.get("PIXAR_A2", np.nan))) ** 0.5
        pixar = hs.get("PIXAR_SR", hp.get("PIXAR_SR"))
        meta = {k: hp.get(k, hs.get(k)) for k in meta_keys}
        meta.update({k: hs.get(k, hp.get(k)) for k in
                     ("PIXAR_SR", "PIXAR_A2", "PHOTMJSR", "S_PHOTOM",
                      "R_AREA", "R_PHOTOM", "CRDS_CTX")})
        ext_bunits = {
            "SCI": hs.get("BUNIT", hp.get("BUNIT")),
            "ERR": h[err].header.get("BUNIT") if err is not None and err in names else None,
        }
        for vkey, vname in (
            ("VAR_RNOISE", var_rnoise),
            ("VAR_POISSON", var_poisson),
            ("VAR_FLAT", var_flat),
        ):
            ext_bunits[vkey] = (
                h[vname].header.get("BUNIT") if vname is not None and vname in names else None
            )
        meta["extension_bunits"] = ext_bunits
        _validate_extension_bunits(path, ext_bunits, expected_bunit=bunit)
        return Level2Exposure(
            path,
            S,
            E,
            D,
            get(var_rnoise),
            get(var_poisson),
            get(var_flat),
            w,
            hp,
            hs,
            scale,
            float(pixar) if pixar is not None else None,
            meta,
            wcs_position_type,
            get("AREA"),
        )


def _validate_extension_bunits(path, ext_bunits: dict, *, expected_bunit: str | None = None):
    """Verify SCI, ERR and variance extension BUNIT cards with case-sensitive SI prefixes."""
    from astropy import units as u

    from .products import _COUNT_UNIT_RE, _count_unit_error, validate_surface_brightness_unit

    expected_unit = None
    if expected_bunit is not None:
        expected_unit = validate_surface_brightness_unit(expected_bunit, what="bunit")
    sci_raw = ext_bunits.get("SCI")
    sci_text = str(sci_raw).strip() if sci_raw is not None else ""
    if expected_unit is not None and not sci_text:
        raise ValueError(
            f"{path}: SCI header has no BUNIT card; expected {expected_bunit!r}"
        )
    sci_unit = (
        validate_surface_brightness_unit(sci_text, what=f"{path} SCI BUNIT")
        if sci_text
        else None
    )
    if expected_unit is not None and sci_unit != expected_unit:
        raise ValueError(
            f"{path}: SCI BUNIT {sci_raw!r} does not match declared bunit {expected_bunit!r}"
        )
    ref_unit = expected_unit if expected_unit is not None else sci_unit
    ref_label = expected_bunit if expected_bunit is not None else sci_raw

    err_raw = ext_bunits.get("ERR")
    err_text = str(err_raw).strip() if err_raw is not None else ""
    if err_text:
        err_unit = validate_surface_brightness_unit(err_text, what=f"{path} ERR BUNIT")
        if ref_unit is not None and err_unit != ref_unit:
            raise ValueError(
                f"{path}: ERR BUNIT {err_raw!r} does not match surface-brightness unit "
                f"{ref_label!r}"
            )

    squared_re = re.compile(r"^\(\s*(.+?)\s*\)\s*(?:\*\*|\^)\s*2$")
    for vname in ("VAR_RNOISE", "VAR_POISSON", "VAR_FLAT"):
        vraw = ext_bunits.get(vname)
        vtext = str(vraw).strip() if vraw is not None else ""
        if not vtext:
            continue
        if _COUNT_UNIT_RE.search(vtext):
            raise _count_unit_error(f"{path} {vname} BUNIT", vraw)
        m = squared_re.match(vtext)
        if m is not None:
            inner = validate_surface_brightness_unit(
                m.group(1), what=f"{path} {vname} BUNIT"
            )
            vunit = inner**2
        else:
            try:
                vunit = u.Unit(vtext)
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"{path} {vname} BUNIT: unrecognized unit {vraw!r}"
                ) from exc
        if ref_unit is not None and vunit != (ref_unit**2):
            raise ValueError(
                f"{path}: {vname} BUNIT {vraw!r} does not match squared surface-brightness "
                f"unit ({ref_label!r})**2"
            )


def check_exposure_bunit(exp: Level2Exposure, bunit: str) -> None:
    """Verify a loaded `Level2Exposure` against a run's declared surface-brightness unit."""
    ext_bunits = dict((exp.meta or {}).get("extension_bunits") or {})
    if "SCI" not in ext_bunits:
        hs = getattr(exp, "header_sci", None) or {}
        hp = getattr(exp, "header_primary", None) or {}
        ext_bunits["SCI"] = hs.get("BUNIT", hp.get("BUNIT", (exp.meta or {}).get("BUNIT")))
    _validate_extension_bunits(exp.path, ext_bunits, expected_bunit=bunit)


def mask_from_dq(dq, flags=("DO_NOT_USE", "OUTLIER"), bits=None) -> np.ndarray:
    """Boolean BAD-pixel mask from a DQ plane: True where any of the named
    flags (or integer bit numbers) is set.  ``bits`` maps names to bit
    numbers (default: the JWST convention)."""
    bits = JWST_DQ_BITS if bits is None else bits
    dq = np.asarray(dq).astype(np.uint32)
    bad = np.zeros(dq.shape, bool)
    for f in flags:
        b = f if isinstance(f, (int, np.integer)) else bits[f]
        bad |= (dq & np.uint32(1 << int(b))) > 0
    return bad


def _load_mask(extra, shape):
    """External mask -> boolean BAD array: an array (nonzero = bad), or a
    FITS path (first image HDU with data, nonzero = bad)."""
    if extra is None:
        return np.zeros(shape, bool)
    if isinstance(extra, (str, os.PathLike)):
        from astropy.io import fits

        with fits.open(extra, memmap=False) as h:
            for hd in h:
                if hd.data is not None and np.ndim(hd.data) == 2:
                    extra = np.array(hd.data)
                    break
            else:
                raise ValueError(f"{extra}: no 2-d image HDU")
    m = np.asarray(extra)
    if m.shape != tuple(shape):
        raise ValueError(f"external mask has shape {m.shape}, exposure {tuple(shape)}")
    return m != 0


def valid_mask(
    exp: Level2Exposure,
    dq_flags=("DO_NOT_USE", "OUTLIER"),
    extra=None,
    dq_bits=None,
    require_finite=True,
) -> np.ndarray:
    r"""The boolean VALID mask the fit uses (True = pixel enters with its
    weight; False = zero weight, exact exclusion).

    dq_flags : DQ flags that mark a pixel bad (JWST default: DO_NOT_USE --
               the level-2 bad-pixel state -- and OUTLIER, the cosmic rays
               flagged by a grouped outlier-detection run; a bare `cal`
               file carries no OUTLIER bits and the DQ mask alone applies).
               Ignored when the product has no DQ plane.
    extra    : an additional BAD mask (array or FITS path, nonzero = bad),
               e.g. a user's own cosmic-ray or artifact mask.
    require_finite : also reject non-finite SCI/ERR and ERR <= 0.

    Paper
    -----
    Sec. 2 (sec:model), The data model.
      returns      the valid pixels, those that enter the pixel vectors R_i / S_\ell:
                   "Pixels flagged as unusable by the calibration or data-quality
                   masks are excluded from the reference and science pixel vectors
                   throughout"   Sec. 2 (sec:model)
    Beyond the paper: which flags mark a pixel unusable (``dq_flags``, ``extra``,
      ``require_finite``).
    """
    bad = np.zeros(exp.shape, bool)
    if exp.dq is not None and dq_flags:
        bad |= mask_from_dq(exp.dq, dq_flags, dq_bits)
    bad |= _load_mask(extra, exp.shape)
    if require_finite:
        bad |= ~(np.isfinite(exp.sci) & np.isfinite(exp.err) & (exp.err > 0))
    return ~bad


#: The scene-independent variance policies of `noise_split`.
NOISE_POLICIES = ("components", "err-floor")


def noise_split(exp: Level2Exposure, mask, policy="components", region=None, sigma_clip=3.0,
                *, info=None):
    r"""The two variances the framework needs, per pixel (image shape): the
    split of Sec. 3.5 -- the scene-independent covariance Sigma~ / Xi~ (Eq.
    "practical-input-covariance-components"; it weights the fit), and the
    full error plane with source Poisson noise, the physical Sigma / Xi of
    the quoted products (Eq. "physical-noise-covariances", in its diagonal
    specialization).

    scene-independent variance Sigma~ / Xi~ (defines the fit's weighting)
        'components' : VAR_RNOISE per pixel (read noise: pixel-dependent,
                       scene-independent) + the exposure's SKY Poisson
                       level (sigma-clipped median of VAR_POISSON over
                       valid pixels of ``region``; sources are sparse, so
                       the median is the sky) + median VAR_FLAT.  This is
                       the split JWST's variance planes make possible.
        'err-floor'  : when no component planes exist: the sigma-clipped
                       median of ERR^2 over ``region`` (a constant); a
                       per-pixel scene-dependent ERR must NOT weight the
                       fit (scene blindness).
    physical variance Sigma / Xi (scene-dependent; quoted products only)
        max(ERR^2, scene-independent variance) pixel by pixel (source
        Poisson included).  Eq. "practical-input-covariance-components"
        splits the physical covariance as Sigma = Sigma~ + Sigma' with
        Sigma' >= 0 (Xi likewise); with ERR^2 = VAR_RNOISE + VAR_POISSON +
        VAR_FLAT the raw remainder ERR^2 - Sigma~ is >= 0 at sources but
        negative wherever the per-pixel VAR_POISSON + VAR_FLAT estimate falls
        below the sum of their medians (about half of the sky pixels when
        VAR_POISSON carries estimation noise).  The physical variance is
        floored at the scene-independent one on every pixel where the latter
        is defined (``ok``), which enforces the paper's split pixel by pixel
        and changes nothing at sources.  Pixels
        valid but outside ``ok`` keep ERR^2 (they carry no scene-independent
        variance).  The floor RAISES the mean physical variance of the sky
        pixels above the (unbiased) mean ERR^2, by about 0.4 x the scatter of
        the VAR_POISSON estimate times its share of ERR^2. In synthetic
        level-2 data (read noise 1e-4, sky Poisson 3e-4), the increase was
        4.4 % for 15 % scatter and 8.8 % for 30 % scatter. This raises a
        background-dominated flux error by about 2-4 %. Each call logs the
        increment and returns it in ``info``.

    region : optional boolean array selecting the pixels used for the
             medians (e.g. the tile footprint); default: all valid pixels.
             NB: under 'components' the per-pixel scene-independent variance
             is also NaN outside ``region``, so those pixels drop out of ``ok``.
    info   : optional dict, filled with the flooring record: ``n_fitted``,
             ``n_floored``, ``mean_physical_increment`` (mean physical
             variance / mean ERR^2 - 1 over ``ok``), ``policy``.
    Returns ``(var_scene_independent, var_phys, ok)``: the two variances
    with masked pixels set to 1.0 and 0.0 respectively (a strictly positive
    placeholder for the scene-independent variance -- the mask carries the
    zero weight), and ``ok``, the VALID mask the fit must use: ``mask``
    further restricted to pixels whose scene-independent variance is finite
    and positive.

    Paper
    -----
    Sec. 3.5 (sec:practical-v), Scene-Independent Whitening.
      returns      var_scene_independent: the diagonal of \widetilde\Sigma (reference)
                   or \widetilde\Xi (science)
                   Eq. 60 (eq:practical-input-covariance-components);
                   var_phys: the diagonal of \Sigma or \Xi
                   Eq. 43 (eq:physical-noise-covariances);
                   ok: the valid pixels of the fit   Sec. 2 (sec:model)
    Beyond Secs. 2-6: the recipe that builds both diagonals from the level-2
      variance planes (``policy`` "components" or "err-floor", ``region``,
      ``sigma_clip``; Secs. 2-6 take both covariances as known; applied in the
      paper's JWST demonstration, Sec. 8.1 (sec:jwst-reduction)), and the
      pixel-wise floor that enforces \Sigma' \succeq 0 (\Xi' likewise) of
      Eq. 60 (eq:practical-input-covariance-components).
    """
    if policy not in NOISE_POLICIES:
        raise ValueError(f"noise policy {policy!r} is not one of {NOISE_POLICIES}")
    from astropy.stats import sigma_clipped_stats

    valid = np.asarray(mask, bool)
    sel = valid if region is None else (valid & np.asarray(region, bool))
    var_phys = np.where(valid, exp.err**2, 0.0)
    have = exp.var_rnoise is not None and exp.var_poisson is not None
    if policy == "components" and have:
        good = sel & np.isfinite(exp.var_rnoise) & np.isfinite(exp.var_poisson)
        _, sky, _ = sigma_clipped_stats(exp.var_poisson[good], sigma=sigma_clip, maxiters=5)
        flat = 0.0
        if exp.var_flat is not None:
            _, flat, _ = sigma_clipped_stats(
                exp.var_flat[good & np.isfinite(exp.var_flat)], sigma=sigma_clip, maxiters=5
            )
        var_si_raw = np.where(good, exp.var_rnoise, np.nan) + float(sky) + float(flat)
        logger.info(
            "noise split (components): sky Poisson %.3e, flat %.3e, median read %.3e",
            sky,
            flat,
            float(np.nanmedian(exp.var_rnoise[good])),
        )
    else:
        if policy == "components":
            logger.warning(
                "no VAR_RNOISE/VAR_POISSON planes: the scene-independent variance "
                "falls back to the clipped median of ERR^2 (constant)"
            )
        _, med, _ = sigma_clipped_stats(exp.err[sel] ** 2, sigma=sigma_clip, maxiters=5)
        var_si_raw = np.where(valid, float(med), np.nan)
    ok = np.isfinite(var_si_raw) & (var_si_raw > 0) & valid
    var_si = np.where(ok, var_si_raw, 1.0)
    # Enforce Sigma' = Sigma - Sigma~ >= 0 pixel by pixel (Eq.
    # "practical-input-covariance-components").
    raw = var_phys
    low = ok & (var_phys < var_si)
    var_phys = np.where(low, var_si, var_phys)
    n_ok = int(ok.sum())
    base = float(raw[ok].mean()) if n_ok else 0.0
    inc = float(var_phys[ok].mean()) / base - 1.0 if base > 0 else 0.0
    logger.info("noise split: physical variance floored at the scene-independent one on "
                "%d of %d fitted pixels, raising its mean over the fitted pixels by "
                "%.2f %% above the mean ERR^2", int(low.sum()), n_ok, 100.0 * inc)
    if info is not None:
        info.update(policy=policy if (policy != "components" or have) else "err-floor",
                    n_fitted=n_ok, n_floored=int(low.sum()), mean_physical_increment=inc,
                    floored_fraction=float(low.sum()) / n_ok if n_ok else 0.0,
                    sigma_clip=float(sigma_clip), max_clip_iterations=5,
                    covariance_model="pipeline-derived native diagonal approximation",
                    physical_rule="maximum of ERR squared and scene-independent variance")
        if policy == "components" and have:
            info.update(sky_poisson_median=float(sky), flat_median=float(flat))
        else:
            info["err_squared_median"] = float(med)
    return var_si, var_phys, ok
