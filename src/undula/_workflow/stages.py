"""The steps of the level-2 workflow after the fit (`undula.workflow`).

From the native difference on (`_flow_after_fit`): the science-side
transformation V and the delivered difference, the detection scores, the
whitening check (mode 1), a fitted-scene diagnostic of the static-scene bias,
the photometry, the fitted-scene bias noise, the Monte Carlo, the leverage
score and the optional bias cap (beyond the paper), with the products and
records they write; the native products, FITS
header and fit record of a run; and `load_whitening_kernels`, which rebuilds
the frozen V from its product.  These steps look their helpers up in this
module, so a test that replaces one of them patches this module
(``undula._workflow.stages``, bound as ``undula.workflow.stages``).
"""

from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path

import numpy as np

from .._atomic import atomic_path
from ..detection import score_map, score_positions
from ..mc import draw_ensemble, noise_absorption
from ..photometry import (
    PhysicalDifferenceCovariance,
    _scene_only_note,
    delivered_variance,
    physical_retention,
    support_weight,
)
from ..reference import transform_name
from ..whitening import (
    IdentityTransform,
    WhiteningTransform,
    sample_window_kernels,
)
from .configuration import _IDENTITY, _IDENTITY_CHECK_NOTE, _IDENTITY_WHITENING_NOTE
from .loading import _local_sample_positions, _plane_distance, _reference_cutout
from .output import _host, _mark, _Output, _solve_summary, _step_record

logger = logging.getLogger("undula.workflow")


# ------------------------------------------------------------------ the steps
def _probe(cfg, diff):
    """The window kernels of V-bullet (Sec. 5.5): W1 / W2 covariance columns,
    with the correlation range xi_c inferred from C unless given and a
    warning if the beyond-range share exceeds the configured limit."""
    return sample_window_kernels(diff, window=cfg.window, n_probe=cfg.n_probe,
                                 tol=min(cfg.covariance_tol, cfg.xi_c_fraction / 10),
                                 maxiter=cfg.covariance_maxiter, xi_c=cfg.xi_c,
                                 xi_c_fraction=cfg.xi_c_fraction, window_min=cfg.window_min,
                                 beyond_range_share_max=cfg.beyond_range_share_max,
                                 max_reprobes=cfg.max_reprobes,
                                 batch_probes=cfg.probe_batching,
                                 xi_c_leakage=cfg.xi_c_leakage,
                                 probe_spacing_ratio=cfg.probe_spacing_ratio,
                                 transient_exclusion_radius=cfg.transient_exclusion_radius)


def _whitening_record(kernels, V):
    """The layout and correlation range of the frozen kernels: the range
    record of `WindowKernels.range_record` (xi_c, how it was set, the probing
    rounds, per window the range the columns read, the share beyond xi_c and
    the lag counts), the window layout and the
    zero-lag correction."""
    rep = kernels.correction_summary()
    rel = np.asarray(rep["relative_increase"], float)
    rec = dict(transform_name=transform_name(V))
    rec.update(kernels.range_record())
    rec.update(
        windows=int(len(kernels.origins)),
        window=int(kernels.window),
        stride=int(kernels.stride),
        pad=int(getattr(kernels, "pad", 0)),
        layout=dict(shape=[int(s) for s in kernels.shape],
                    origins=np.asarray(kernels.origins).tolist(),
                    sizes=np.asarray(kernels.sizes).tolist()),
        probes=int(sum(len(p) for p in kernels.probes)) if kernels.probes is not None else None,
        zero_lag_increase_windows=int(rep["n_corrected"]),
        zero_lag_increase_max_relative=float(np.max(rel)) if rel.size else 0.0,
        raw_spectrum_min=float(np.min(kernels.raw_spectrum_min)),
    )
    return rec


def _background_whitening_step(cfg, diff, delivered, valid, center):
    from astropy.stats import mad_std, sigma_clipped_stats
    from scipy.ndimage import binary_dilation

    from ..whitening import background_whitening_check

    delivered, valid = np.asarray(delivered, float), np.asarray(valid, bool)
    if delivered.ndim != 2 or valid.shape != delivered.shape:
        raise ValueError('background whitening image and validity mask must have the same 2D shape')
    if cfg.background_mask_path is not None:
        from astropy.io import fits

        supplied = np.asarray(fits.getdata(cfg.background_mask_path))
        if supplied.shape != delivered.shape:
            raise ValueError('background FITS mask shape must match the delivered image')
        selected = valid & np.isfinite(supplied) & (supplied > 0)
        mask_record = dict(source='supplied FITS mask', path=str(cfg.background_mask_path))
    else:
        scene = np.asarray(diff.rendered, float)
        if scene.shape != delivered.shape:
            raise ValueError('background scene model shape must match the delivered image')
        candidates = valid & np.isfinite(scene)
        values = scene[candidates]
        median = float(np.median(values)) if values.size else 0.
        scale = float(mad_std(values)) if values.size else 0.
        floor = np.finfo(float).eps * max(1., float(np.max(np.abs(values))) if values.size else 0.)
        threshold = cfg.background_source_sigma * max(scale, floor)
        sources = candidates & (np.abs(scene - median) > threshold)
        if cfg.background_mask_dilation:
            sources = binary_dilation(sources, iterations=cfg.background_mask_dilation)
        selected = candidates & ~sources
        mask_record = dict(source='static-scene model', median=median, mad_std=scale,
                           threshold=threshold, source_sigma=cfg.background_source_sigma,
                           dilation_pixels=cfg.background_mask_dilation)
    if center is not None and cfg.background_exclusion_radius > 0:
        center = np.asarray(center, float)
        if center.shape != (2,) or not np.all(np.isfinite(center)):
            raise ValueError('background exclusion center must be a finite native pixel pair')
        yy, xx = np.indices(delivered.shape)
        selected &= np.hypot(xx - center[0], yy - center[1]) > cfg.background_exclusion_radius
    mask_record.update(exclusion_center_xy=None if center is None else np.asarray(center).tolist(),
                       exclusion_radius_pixels=cfg.background_exclusion_radius,
                       selected_before_data_finiteness=int(selected.sum()))
    record = background_whitening_check(delivered, selected, max_lag=cfg.background_max_lag)
    values = delivered[selected & np.isfinite(delivered)]
    record.update(mask=mask_record, covariance_actions=0,
                  clipped_std=(float(sigma_clipped_stats(values, sigma=3., maxiters=5)[2])
                               if values.size else None),
                  note='Data-only diagnostic, not a covariance certificate. Source selection '
                       'does not use delivered pixel amplitudes; moments and lag pairs are '
                       'unclipped. Residual sources, selection and finite sampling can affect '
                       'these measurements. The separate clipped scatter is a legacy summary.')
    return record, selected


def _whitening_check_step(cfg, diff, V, kernels, x_check):
    """The Sec. 6.2 check (Eq. "wc-whitening-error") at the
    deterministic pixel sample of `whitening.whitening_check` (mode 1)."""
    from .. import whitening

    model = diff.model
    mark, t0 = _mark(model), time.time()
    res = whitening.whitening_check(diff, V, kernels, x_adopted=x_check,
                             n_per_class=cfg.whitening_check_per_class,
                             tol=cfg.covariance_tol, maxiter=cfg.covariance_maxiter)
    out = {k: res[k] for k in ("pixels", "classes", "variance_departure", "max_offdiagonal",
                               "rms_offdiagonal", "summary") if k in res}
    for k in ("variance_departure", "max_offdiagonal", "rms_offdiagonal"):
        if k in out:
            out[k] = np.asarray(out[k], float).tolist()
    if "pixels" in out:
        out["pixels"] = [[int(p[0]), int(p[1])] for p in out["pixels"]]
    out["transient_pixel_included"] = x_check is not None
    out.update(_solve_summary(model, mark, t0))
    return out, res.get("residual")


#: The note the records of the fitted-scene bias carry at ridge zero.
#: There the fitted scene lies in the range of the normal matrix, which the
#: residual filter delta - P annihilates, so the diagnostic is zero whatever
#: the true bias is.
ZERO_RIDGE_BIAS_NOTE = ("zero by construction at ridge 0: the residual filter annihilates the "
                        "fitted scene there, so this diagnostic cannot determine the actual bias")


def _zero_ridge_bias_note(model):
    """`ZERO_RIDGE_BIAS_NOTE` for a model fitted at ridge zero, else None."""
    return ZERO_RIDGE_BIAS_NOTE if float(getattr(model, "lam", 1.0)) == 0.0 else None


def _flux_unit(cfg):
    """The unit of ``flux`` and ``fluxerr`` in a photometry row.

    A surface-brightness image on a real WCS: the image unit times steradian,
    because the kernel is divided by the geometric solid angle of the pixel
    in steradians (the space-telescope note's Figures 5 and 8); MJy for an
    image in MJy/sr.  UNDULA takes surface-brightness images only; a
    flat-fielded count-rate image is converted first with
    `undula.io.count_rate_to_surface_brightness`."""
    from ..io._level2.products import _is_mjy_per_sr

    unit = str(cfg.bunit).strip()
    return "MJy" if _is_mjy_per_sr(unit) else f"({unit}) sr"


def _flux_conversion(cfg):
    """Whether a fitted flux can be converted to Jy and AB magnitudes,
    and the note the photometry record carries when it cannot.

    The only conversion defined is surface brightness in MJy/sr
    (`io.level2.flux_to_jy`).  For any other unit the
    photometry rows report ``flux`` and ``fluxerr`` in ``flux_unit`` and leave
    ``flux_jy``, ``fluxerr_jy`` and ``mag`` empty.  Returns (convertible, note)."""
    from ..io._level2.products import _is_mjy_per_sr

    if _is_mjy_per_sr(str(cfg.bunit)):
        return True, None
    return False, (f"no conversion to Jy is defined for the image unit {cfg.bunit!r}; "
                   "flux and fluxerr are in image units times steradian (flux_unit)")


def _unmeasurable_photometry_row(diff, xq, x_first, tile, zval, conversion_note, note,
                                 flux_unit=None):
    """The photometry row of a position whose transient flux does not exist:
    the differenced exposure is a scene-only member of the joint fit
    (``note`` says why in words).  It has the keys of a measured row
    (`_photometry_rows`), with ``flux_measurable`` False, the reason, and None
    wherever a measured row holds a computed value; no weight is formed and no
    covariance action is spent.  ``converged`` is None (there is no flux whose
    solves could converge); the fit and difference keep their own flags."""
    model = diff.model
    reason = "scene-only-member"
    row = dict(
        x0=[float(xq[0]), float(xq[1])],
        offset_from_x0_mas=float(np.hypot(*(xq - x_first))) * tile.plane_scale * 1000,
        flux=None, flux_unit=flux_unit, flux_jy=None, mag=None, fluxerr=None, fluxerr_jy=None,
        flux_conversion_note=conversion_note,
        flux_measurable=False, flux_unmeasurable_reason=note,
        snr=None, variance_exact=None, variance_unconverged=None, variance_component=None,
        converged=None,
        fit_converged=bool(getattr(model, "fit_converged", diff.converged)),
        difference_converged=bool(diff.converged),
        weight_converged=None, variance_converged=None, bias_converged=None,
        weight_solve_summary=None, bias_solve_summary=None, variance_action=None,
        variance_true_residual_max=None,
        bias_fitted_scene=None, bias_fitted_scene_unconverged=None,
        bias_fitted_scene_fraction=None, bias_fitted_scene_note=None,
        support_radius_px=None, support_npix=None, cg_iterations=None,
        covariance_actions=0, weight=None, route=None, columns=[],
        information=None, information_calibration=None,
        zeta=None, zeta_reason=reason, retention=dict(reason=reason, note=note))
    if zval is not None:
        row["zmap_value"] = zval
    return row


def _photometry_rows(cfg, diff, S, tile, V, delivered_flat, positions, bias_flat, phys,
                     *, bias_info=None):
    """The photometry of Sec. 5.6 at each reported position, on the DELIVERED
    difference (V-bullet D in mode 1, D itself with V = I in mode 2): the
    support-confined weight of the adopted template triplet through V (Eqs.
    "photometric-columns", "local-weight"), the flux (Eq. "computable-flux"),
    its physical variance by one covariance action (Eq.
    "computable-flux-variance"; ``variance_component`` is the covariance the
    action reports), and the fitted-scene bias diagnostic omega .
    difference_bias (Eq. "computable-flux-bias" evaluated with f-hat in place
    of f, beyond the paper; does not measure the true bias; matches
    `diagnostics.fitted_scene_bias`).  ``positions``
    are (name, position, detection-map value or None) triples; the value is
    written as ``zmap_value`` when detection is requested in either mode.

    ``snr`` is the observed S/N, flux / fluxerr: the measured flux of Eq. 152
    (eq:computable-flux) over the square root of Eq. 154
    (eq:computable-flux-variance), as the paper's JWST section quotes it.  The
    S/N of Eq. 155 (eq:computable-snr) takes the true flux F_b; it equals
    F_b / fluxerr.

    The row's convergence flag covers the fit, difference, weight, propagated
    variance and reported fitted-scene bias. Each prerequisite also has its own
    flag. A failed prerequisite withholds a validated flux error; the separate
    variance_action record preserves the computed quadratic form and its own
    solve status. A strict retention-baseline failure still raises, carrying
    the independently computed rows in the exception's checkpoint diagnostics.

    Every row carries ``flux_measurable`` and ``flux_unmeasurable_reason``.
    When the differenced exposure is a scene-only member of the joint fit
    (its adopted template has no valid pixel) its transient flux does not
    exist: the row is written without a weight or a covariance action, with
    ``flux_measurable`` False, the reason in words, and None for the flux,
    its error, Jy, magnitude, S/N, variance, information, retention and bias
    (just as Jy and magnitude remain empty for an image unit other than
    MJy/sr); no photometric weight is returned.
    """
    from ..io.level2 import ab_mag, flux_to_jy

    convertible, conversion_note = _flux_conversion(cfg)
    flux_unit = _flux_unit(cfg)
    from ..solve import ConvergenceError

    model = diff.model
    rows, weights = {}, {}
    x_first = np.asarray(positions[0][1], float)
    scene_only_note = _scene_only_note(diff)
    for name, xq, zval in positions:
        xq = np.asarray(xq, float)
        if scene_only_note is not None:
            rows[name] = _unmeasurable_photometry_row(
                diff, xq, x_first, tile, zval, conversion_note, scene_only_note,
                flux_unit=flux_unit)
            continue
        det = {}
        mark_w = _mark(model)
        om, calibration_information = support_weight(
            diff, xq, phys, transform=V, radius=cfg.support_radius,
                               iterations=cfg.support_iterations, details=det)
        weight_info = _solve_summary(model, mark_w)
        mark = _mark(model)
        var = float(delivered_variance(phys, om, transform=V))   # one covariance action
        rec = _solve_summary(model, mark)
        fit_converged = bool(getattr(model, "fit_converged", diff.converged))
        difference_converged = bool(diff.converged)
        weight_converged = bool(weight_info["converged"])
        variance_converged = bool(rec["converged"])
        bias_converged = (None if bias_flat is None else
                          bool(bias_info is not None and bias_info.get("converged", False)))
        prerequisites = dict(fit=fit_converged, difference=difference_converged,
                             weight=weight_converged, variance=variance_converged)
        if bias_flat is not None:
            prerequisites["bias"] = bias_converged
        converged = all(prerequisites.values())
        flux = float(np.asarray(om, float) @ delivered_flat)      # Eq. "computable-flux"
        bias = float(np.asarray(om, float) @ bias_flat) if bias_flat is not None else None
        ferr = math.sqrt(var) if (converged and np.isfinite(var) and var > 0) else None
        # Jy and magnitudes exist only where a conversion is defined
        f_jy = flux_to_jy(flux, cfg.bunit) if convertible else None
        row = dict(
            x0=[float(xq[0]), float(xq[1])],
            offset_from_x0_mas=float(np.hypot(*(xq - x_first))) * tile.plane_scale * 1000,
            flux=flux,
            flux_unit=flux_unit,
            flux_jy=f_jy,
            mag=(ab_mag(f_jy) if convertible else None),
            fluxerr=ferr,
            fluxerr_jy=(flux_to_jy(ferr, cfg.bunit)
                        if (convertible and ferr is not None) else None),
            flux_conversion_note=conversion_note,
            flux_measurable=True,
            flux_unmeasurable_reason=None,
            snr=(flux / ferr if ferr else None),
            variance_exact=(var if converged else None),
            variance_unconverged=(None if converged else var),
            variance_component=getattr(phys, "component", None),
            converged=converged,
            fit_converged=fit_converged,
            difference_converged=difference_converged,
            weight_converged=weight_converged,
            variance_converged=variance_converged,
            bias_converged=bias_converged,
            weight_solve_summary=weight_info,
            bias_solve_summary=(dict(bias_info) if bias_info is not None else None),
            variance_action=dict(rec, value=var, component=getattr(phys, "component", None)),
            variance_true_residual_max=rec["true_residual_max"],
            bias_fitted_scene=(bias if converged else None),
            bias_fitted_scene_unconverged=(None if converged else bias),
            bias_fitted_scene_fraction=(bias / flux if (converged and bias is not None
                                                        and flux) else None),
            bias_fitted_scene_note=(None if bias_flat is None
                                    else _zero_ridge_bias_note(diff.model)),
            support_radius_px=det.get("radius"),
            support_npix=det.get("npix"),
            cg_iterations=det.get("iterations"),
            covariance_actions=int(det.get("covariance_actions", 0) or 0) + 1,
            weight="triplet",
            route="support-cg",
            columns=list(det.get("columns", ["flux"])),
        )
        row["information"] = (1.0 / var if converged and np.isfinite(var) and var > 0
                              and getattr(phys, "component", None) == "physical" else None)
        row["information_calibration"] = (
            float(calibration_information)
            if calibration_information is not None
            and np.isfinite(calibration_information) and calibration_information > 0 else None)
        variance_info = dict(rec, component=getattr(phys, "component", None),
                             converged=weight_converged and variance_converged)
        if converged:
            try:
                zeta, retention = physical_retention(
                    diff, xq, om, transform=V, variance=var, variance_info=variance_info,
                    tol=cfg.covariance_tol, maxiter=cfg.covariance_maxiter)
            except ConvergenceError as exc:
                # The baseline is additional work. Preserve already computed
                # flux/variance evidence while retaining the strict error policy.
                failure = dict(getattr(exc, "diagnostics", None) or {})
                row.update(zeta=None, zeta_reason="unconverged-science-baseline",
                           retention=dict(reason="unconverged-science-baseline",
                                          variance=var, variance_info=variance_info,
                                          baseline_error=failure))
                completed = dict(rows)
                completed[name] = row
                exc.diagnostics = dict(failure, photometry_rows=completed,
                                       photometry_failed_row=name)
                raise
        else:
            failed = [key for key, ok in prerequisites.items() if not ok]
            if not fit_converged or not difference_converged:
                reason = "unconverged-scene-fit"
            elif not weight_converged:
                reason = "unconverged-weight-solve"
            elif not variance_converged:
                reason = "unconverged-variance-action"
            else:
                reason = "unconverged-fitted-scene-bias"
            zeta, retention = float("nan"), dict(
                reason=reason, failed_prerequisites=failed, variance=var,
                variance_info=variance_info, baseline_solve_summary=None)
        row["zeta"] = float(zeta) if np.isfinite(zeta) else None
        row["zeta_reason"] = retention.get("reason")
        row["retention"] = retention
        if zval is not None:
            row["zmap_value"] = zval
        rows[name] = row
        weights[name] = dict(omega=np.asarray(om, float).ravel(), position=xq,
                             route="support-cg", columns=list(det.get("columns", ["flux"])))
    return rows, weights


def _deliver_and_measure(cfg, diff, S, tile, x_adopted, valid, shape, *, x_check=None,
                         out=None):
    """The Section 5 flow from the delivered difference on (Secs. 5.5, 5.6
    and, in mode 1, the Sec. 6.2 check): the adopted science-side
    transformation V (mode 1: the frozen V-bullet, kernels from W1 / W2
    covariance columns with xi_c inferred; mode 2: V = I), the delivered
    difference V D, the requested detection scores and (mode 1) whitening check,
    the fitted-scene diagnostic of the static-scene bias of the delivered
    difference (``difference_bias``, evaluated with f-hat in place of f; does
    not measure the true bias), and the photometry at the adopted position (and,
    for a reference-only fit, at the detection-map peak).  One frozen map serves
    every product; it is returned under ``transform`` for the Monte Carlo and
    the optional bias cap (beyond the paper).  Each product is handed to
    ``out`` as soon as it is complete."""
    out = _Output(cfg) if out is None else out
    ny, nx = shape
    D = np.asarray(diff.difference, float)
    model = diff.model
    steps = out.steps
    res = dict(products={}, summary={}, transform=None, kernels=None, weights={}, steps=steps)
    identity = cfg.science_side_transformation == _IDENTITY
    # -- the science-side transformation V: ONE frozen map
    if identity:
        V, kernels = IdentityTransform(valid=S.mask, shape=shape), None
        rec = dict(transform_name=transform_name(V), skipped=True,
                   note=_IDENTITY_WHITENING_NOTE)
    else:
        with out.step("whitening"):
            mark, t0 = _mark(model), time.time()
            kernels = _probe(cfg, diff)
            V = WhiteningTransform(kernels, valid=S.mask)
            steps.setdefault("whitening", {}).update(_solve_summary(model, mark, t0))
            rec = _whitening_record(kernels, V)
            rec["seconds"] = steps["whitening"]["seconds"]
        out.put_kernels(kernels, V)
    res["transform"], res["kernels"] = V, kernels
    out.summary["whitening"] = rec
    # -- the delivered difference V D|_I (Eq. "delivered-difference"); a COPY for the
    # product, which is NaN-masked, while the photometry contracts delivered_flat itself
    with out.step("delivered_difference"):
        delivered_flat = np.asarray(V.apply(D.ravel() * S.mask), float).ravel()
        delivered = delivered_flat.reshape(ny, nx).copy()
        delivered[~valid] = np.nan
    res["products"]["delivered_difference"] = delivered
    out.put("delivered_difference", delivered)
    zmap = None
    detection = None
    check = None
    if "detection_map" in out.select:
        with out.step("detection_map"):
            mark, t0 = _mark(model), time.time()
            grid = {}
            if cfg.detection_half_width is not None:
                geometry = diff.science_operator.geometry
                center = np.asarray(geometry.mapping.inverse(np.asarray(x_adopted)[None, :]))[0]
                origin = center - geometry.detector_positions[0] - cfg.detection_half_width
                side = 2 * round(cfg.detection_half_width / cfg.detection_spacing) + 1
                grid = dict(origin=origin, shape=(side, side))
            detection = score_map(diff, spacing=cfg.detection_spacing, transform=V,
                                  covariance="physical", tol=cfg.covariance_tol,
                                  maxiter=cfg.covariance_maxiter, **grid)
            zmap = detection.image
            steps.setdefault("detection_map", {}).update(_solve_summary(model, mark, t0))
            invalid = {}
            for reason in detection.reasons:
                if reason is not None:
                    invalid[reason] = invalid.get(reason, 0) + 1
            # Provenance already carries a normalization field. Merge explicitly
            # so the workflow's human-readable explanation cannot collide with it.
            out.summary["detection_map"] = {
                **detection.provenance,
                "produced": True,
                "valid_candidates": int(np.count_nonzero(detection.valid)),
                "invalid_reasons": invalid,
                "normalization": "pointwise propagated physical noise standard deviation",
                "interpretation": "local score; no full-search false-alarm calibration",
            }
            res["detection"] = detection
            res["products"]["detection_map"] = zmap
        out.put("detection_map", zmap, _detection_header(out.header, detection))
        _save_detection_coordinates(out, detection)
    else:
        out.summary["detection_map"] = dict(produced=False, reason="product-not-requested")
    if not identity:
        # the whitened images: optional products, mode 1 only
        closure = None
        white_sci = white_mod = None
        if "whitened_science" in out.select:
            white_sci = np.asarray(V.apply(np.asarray(S.image, float).ravel()),
                                   float).reshape(ny, nx)
            white_sci[~valid] = np.nan
            res["products"]["whitened_science"] = white_sci
            out.put("whitened_science", white_sci)
        if "whitened_scene_model" in out.select:
            white_mod = np.asarray(V.apply(np.asarray(diff.rendered, float).ravel()),
                                   float).reshape(ny, nx)
            white_mod[~valid] = np.nan
            res["products"]["whitened_scene_model"] = white_mod
            out.put("whitened_scene_model", white_mod)
        if white_sci is not None and white_mod is not None:
            closure = float(np.nanmax(np.abs((white_sci - white_mod) - delivered)))
        from astropy.stats import sigma_clipped_stats

        x_cat = np.array([tile.L / 2.0, tile.L / 2.0])
        zstd = None
        if cfg.background_whitening_check or "whitened_background_std" in out.select:
            with out.step("background_whitening_check"):
                background, _ = _background_whitening_step(
                    cfg, diff, delivered, valid, S.target_xy)
            rec["background_check"] = background
            if "whitened_background_std" in out.select:
                rec["whitened_background_std"] = background["clipped_std"]
        if detection is not None:
            radii = np.linalg.norm(detection.positions - x_cat, axis=1) * tile.plane_scale
            selection = detection.valid & (radii > 1.0) & (radii < 2.5)
            if np.any(selection):
                _, _, zstd = sigma_clipped_stats(detection.scores[selection], sigma=3.0,
                                                 maxiters=5)
        rec.update(zmap_bg_std=(float(zstd) if zstd is not None else None),
                   one_map_closure=closure)
        # -- the Sec. 6.2 check --------------------------------------------------
        if cfg.whitening_check or "covariance_residual" in out.select:
            with out.step("whitening_check"):
                check, resid_cube = _whitening_check_step(cfg, diff, V, kernels, x_check)
            steps.setdefault("whitening_check", {}).update(_step_record(check))
            if resid_cube is not None:
                cube = np.asarray(resid_cube, float)
                res["products"]["covariance_residual"] = cube
                out.put("covariance_residual", cube)
    else:
        check = dict(skipped=True, note=_IDENTITY_CHECK_NOTE)
        if cfg.background_whitening_check:
            rec['background_check'] = dict(skipped=True, note=_IDENTITY_CHECK_NOTE)
    if check is not None:
        rec["check"] = check
    # -- difference_bias: mu(f-hat) = V B (delta - P) f-hat, a fitted-scene
    # diagnostic of Eq. "difference-conditional-mean" / "joint-difference-mean"
    # with the adopted V and f-hat in place of f (does not measure the true bias):
    # the residual filter (lam H_lam^{-1})^(k+1) = delta - P, rendered (R3),
    # restricted to the valid pixels, then one application of V (W3 / W4; V = I in mode 2)
    bias_flat = None
    with out.step("difference_bias"):
        mark, t0 = _mark(model), time.time()
        if hasattr(model, "residual_filter"):
            r = diff.science_operator.apply(
                model.residual_filter(model.device_coefficients(),
                                      tol=cfg.resolved_diagnostic_tol,
                                      maxiter=cfg.maxiter))
            resid = _host(r).real.ravel() * S.mask
            bias_flat = np.asarray(V.apply(resid), float).ravel()
        steps.setdefault("difference_bias", {}).update(_solve_summary(model, mark, t0))
        if bias_flat is not None and _zero_ridge_bias_note(model) is not None:
            steps["difference_bias"]["note"] = ZERO_RIDGE_BIAS_NOTE
    if bias_flat is not None:
        bias_img = np.where(valid, bias_flat.reshape(ny, nx), np.nan)
        res["products"]["difference_bias"] = bias_img
        out.put("difference_bias", bias_img)
    # Score coordinates describe hypothesized source positions, not centroids
    # measured from a transformed response. Evaluate x0 directly instead of
    # borrowing the score of its nearest display pixel.
    x0 = np.asarray(x_adopted, float)
    positions = [("x0", x0, None)]
    peak_radius = None
    if detection is not None:
        with out.step("detection_positions"):
            adopted_score = score_positions(diff, x0, transform=V, covariance="physical",
                                             tol=cfg.covariance_tol, maxiter=cfg.covariance_maxiter)
            z0 = float(adopted_score.scores[0]) if adopted_score.valid[0] else None
            positions = [("x0", x0, z0)]
            peak_radius = (float(cfg.peak_radius_arcsec) / tile.plane_scale
                           if cfg.peak_radius_arcsec is not None else float(cfg.peak_radius_px))
            x_cat = np.array([tile.L / 2.0, tile.L / 2.0])
            distances = np.linalg.norm(detection.positions - x_cat, axis=1)
            near = detection.valid & (distances <= peak_radius)
            if near.any():
                # Brightening and fading are equally meaningful signed residuals.
                candidates = np.flatnonzero(near)
                index = candidates[np.argmax(np.abs(detection.scores[candidates]))]
                peak = dict(position=detection.positions[index].tolist(),
                            detector_position=detection.detector_positions[index].tolist(),
                            score=float(detection.scores[index]), radius_plane_pixels=peak_radius,
                            selection="largest-absolute-score-within-catalogue-radius")
                if diff.weighted_science_exposure is None:
                    positions.append(("zmap_peak", detection.positions[index], peak["score"]))
                    peak["photometry"] = "reported"
                else:
                    # The joint fit protects only its adopted triplet. A correct
                    # off-position detection response includes scene absorption;
                    # calibrating its flux with the unattenuated triplet would
                    # not in general be unbiased. Keep the candidate for an
                    # explicitly protected refit, not a misleading flux row.
                    peak["photometry"] = "requires-fit-protecting-candidate-position"
                out.summary["detection_map"]["peak"] = peak
            else:
                out.summary["detection_map"]["peak"] = None
            out.summary["detection_map"]["adopted_score"] = z0
            out.summary["detection_map"]["adopted_score_reason"] = adopted_score.reasons[0]
    # -- the photometry of Sec. 5.6 at the full physical covariance (maps on the images)
    with out.step("photometry"):
        mark, t0 = _mark(model), time.time()
        phys = PhysicalDifferenceCovariance(
            diff, tol=cfg.covariance_tol, maxiter=cfg.covariance_maxiter
        )
        rows, weights = _photometry_rows(cfg, diff, S, tile, V, delivered_flat, positions,
                                         bias_flat, phys,
                                         bias_info=steps["difference_bias"])
        steps.setdefault("photometry", {}).update(_solve_summary(model, mark, t0))
    res["weights"] = weights
    out.summary["photometry"] = rows
    transient_products = {"delivered_transient_model", "delivered_transient_residual"}
    if (transient_products.intersection(out.select)
            and not rows["x0"].get("flux_measurable", True)):
        # A scene-only member has no transient flux, so no transient
        # component to deliver; recorded, not raised.
        for name in sorted(transient_products.intersection(out.select)):
            out.summary.setdefault("products_info", {})[name] = dict(
                produced=False, reason="scene-only-member",
                note=rows["x0"].get("flux_unmeasurable_reason"))
    elif transient_products.intersection(out.select):
        with out.step("delivered_transient_products"):
            row = rows["x0"]
            if not row["converged"] or not np.isfinite(row["flux"]):
                raise RuntimeError("transient products require converged "
                                   "adopted-position photometry")
            native = np.asarray(diff.transient_template(x0, flux=row["flux"]), float).ravel()
            native = np.where(S.mask, native, 0.0)
            component = np.asarray(V.apply(native), float).ravel()
            meta = dict(row="x0", position=x0.tolist(), source_amplitude=row["flux"],
                        transform_name=transform_name(V),
                        interpretation=("adopted-position flux component; "
                                        "no position or dipole refit"),
                        noise_calibration="residual is not an independent null-noise realization")
            arrays = {"delivered_transient_model": component,
                      "delivered_transient_residual": delivered_flat - component}
            for name, values in arrays.items():
                if name in out.select:
                    result = np.where(valid, values.reshape(shape), np.nan)
                    res["products"][name] = result
                    out.summary.setdefault("products_info", {})[name] = dict(meta)
                    out.put(name, result)
    if weights and "photometric_weight" in out.select:
        cube, meta = _weight_product(weights, shape, valid)
        out.summary.setdefault("products_info", {})["photometric_weight"] = meta
        if out.out_dir is not None:
            from astropy.io import fits

            hdr = fits.Header(out.header).copy() if out.header is not None else fits.Header()
            hdr["ROUTE"] = "support-cg"
            for m in meta:
                hdr[f"ROW{m['plane'] + 1}"] = m["row"]
                hdr[f"XPOS{m['plane'] + 1}"] = m["position"][0]
                hdr[f"YPOS{m['plane'] + 1}"] = m["position"][1]
            out.put("photometric_weight", cube, hdr)
    rec.update(
        photometry_route="support-cg",
        photometry_covariance_seconds=steps["photometry"]["seconds"],
        photometry_covariance_actions=int(sum(r["covariance_actions"] for r in rows.values())),
        bias_seconds=steps["difference_bias"]["seconds"],
    )
    if peak_radius is not None:
        rec["peak_radius_px"] = peak_radius
    res["summary"].update(whitening=rec, photometry=rows)
    out.checkpoint("delivered_measurements")
    return res


def _expected_mc_seconds(model, mc_tol, n_draws):
    """Estimate the Monte Carlo time from the fit's CG seconds.

    Each draw applies the solution map (k + 1 ridged solves).  Scale the fit's
    ``sum(CGInfo.seconds)`` by the log tolerance ratio and number of draws.
    Batching can reduce this cost; per-call overhead and changes in solve
    difficulty can increase it, so this is an estimate, not an upper bound.
    Returns (estimate, the fit's CG seconds).
    """
    t_cg = float(sum(float(getattr(i, "seconds", 0.0) or 0.0)
                     for i in getattr(model, "fit_info", []) or []))
    tol_fit = float(getattr(model.config, "tol", 1e-6))
    scale = min(1.0, math.log10(max(mc_tol, 1e-16)) / math.log10(max(tol_fit, 1e-16)))
    return float(n_draws) * t_cg * max(scale, 0.05), t_cg


def _fitted_scene_bias_noise_step(cfg, model, diff, V, weights):
    """Propagate the fixed production diagnostic through physical covariance.

    This scalar adjoint calculation is independent of the optional Monte Carlo
    field validation, including its draw count and requested noise component.
    """
    if not cfg.fitted_scene_bias_noise:
        return None
    note = _scene_only_note(diff)
    if note is not None:
        # A scene-only member has no photometric weight, so there is no
        # flux bias to propagate; recorded, not raised.
        return dict(method="deterministic-adjoint-physical-covariance",
                    component="physical", positions={}, skipped=True,
                    reason="scene-only-member", note=note)
    if V is None or not weights:
        raise ValueError(
            "fitted_scene_bias_noise requires the delivered transform and production weight"
        )
    from ..diagnostics import fitted_scene_bias_noise

    mark, t0 = _mark(model), time.time()
    records = {key: fitted_scene_bias_noise(
        model, diff, weight["omega"], transform=V,
        tol=cfg.resolved_diagnostic_tol)
        for key, weight in weights.items()}
    result = dict(method="deterministic-adjoint-physical-covariance",
                  component="physical", positions=records)
    result.update(_solve_summary(model, mark, t0))
    return result


def _validation_center(diff, x_adopted):
    center = np.asarray(x_adopted, float)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError('localized validation requires the initial/given transient position')
    geometry = diff.science_operator.geometry
    detector = np.asarray(geometry.mapping.inverse(center[None]), float)[0]
    local = detector - geometry.detector_positions[0]
    ny, nx = diff.shape
    if (not np.all(np.isfinite(local)) or np.any(local < -.5)
            or np.any(local > np.array([nx, ny]) - .5)):
        raise ValueError('localized validation center lies outside the science image')
    return center, detector, local


def _local_disk_sample_positions(cfg, diff, x_adopted):
    center, detector, local = _validation_center(diff, x_adopted)
    radius, count = float(cfg.bias_cap_radius), int(cfg.bias_cap_n_positions)
    ny, nx = diff.shape
    lower = np.maximum(local - radius, -.5)
    upper = np.minimum(local + radius, np.array([nx, ny]) - .5)
    rng = np.random.default_rng(cfg.bias_cap_seed)
    samples = []
    while sum(len(p) for p in samples) < count:
        candidates = rng.uniform(lower, upper, (max(64, 2 * count), 2))
        samples.append(candidates[np.sum((candidates - local)**2, axis=1) <= radius**2])
    pixels = np.concatenate(samples)[:count]
    geometry = diff.science_operator.geometry
    detector_positions = pixels + geometry.detector_positions[0]
    positions = geometry.mapping.forward(detector_positions)
    rec = dict(scope='local-sampled-disk', center_source='initial/given transient position',
               center_plane=center.tolist(), center_detector=detector.tolist(),
               radius_pixels=radius, radius_frame='native science pixels',
               n_positions=count, seed=int(cfg.bias_cap_seed),
               sampling='uniform area in disk intersected with the science-image footprint',
               footprint_clipped=bool(np.any(local - radius < -.5)
                                      or np.any(local + radius > np.array([nx, ny]) - .5)),
               positions_detector=detector_positions.tolist())
    return positions, rec


def _monte_carlo_step(cfg, model, diff, V, weights, shape, valid, *, x_adopted=None):
    """The Monte Carlo of Sec. 5.7: complete noise draws from the physical
    covariances on the images, the variance map of the delivered difference
    and the flux variance of each production weight through V, beside the
    exact one (Table 1 P5 / P6); every product records the covariance its
    own draws describe."""
    n_mc = int(cfg.n_mc)
    if (n_mc <= 0 or V is None
            or "delivered_difference_variance_mc" not in cfg.products):
        return None, None
    if cfg.mc_cutout_size is not None:
        raise ValueError('mc_cutout_size is archived; the MC variance map is full-frame')
    est, t_cg = _expected_mc_seconds(model, cfg.resolved_mc_tol, n_mc)
    msg = (f"undula.workflow: Monte Carlo of Sec. 5.7, {n_mc} draws: estimate "
           f"~{est:.0f} s (from the fit's CG solves, {t_cg:.1f} s; n_mc=0 turns it off)")
    logger.info(msg)
    print(msg, flush=True)
    mark, t0 = _mark(model), time.time()
    ens = draw_ensemble(model, n_mc, seed=cfg.mc_seed, tol=cfg.resolved_mc_tol, batch=cfg.mc_batch,
                        component=cfg.mc_component)
    values, vmap_component = ens.variance_map(diff, transform=V, return_component=True)
    vmap = np.where(valid, np.asarray(values, float).reshape(shape), np.nan)
    region = dict(scope='full-frame', shape=list(shape), origin_xy=[0, 0],
                  propagation_domain='all reference and science images; full scene',
                  science_noise='drawn explicitly, including reference-only construction')
    flux_var, flux_component = {}, {}
    for key, w in weights.items():
        var_mc, _, comp = ens.flux_variance(diff, positions=w["position"], omega=w["omega"],
                                            transform=V, return_component=True)
        flux_var[key] = float(np.ravel(var_mc)[0])
        flux_component[key] = comp
    rel = math.sqrt(2.0 / n_mc)
    out = dict(n_mc=n_mc, seed=int(cfg.mc_seed), tol=float(cfg.resolved_mc_tol),
               component=getattr(ens, "component", None),
               image_components=getattr(ens, "image_components", None),
               variance_map_component=vmap_component,
               sampling_error_relative=rel, expected_seconds=est,
               expected_seconds_is="estimate", fit_cg_seconds=t_cg,
               variance_map_median=(float(np.nanmedian(vmap))
                                    if np.isfinite(vmap).any() else None),
               variance_map_region=region,
               flux_variance=flux_var, flux_variance_component=flux_component)
    out.update(_solve_summary(model, mark, t0))
    return out, vmap


def _leverage_step(cfg, model, diff):
    """The leverage score of Sec. 6.1 (Eq. "mc-leverage") for a joint member
    (the fit's response to the member's own noise, before any science-side
    transformation: the same in both modes).  A scene-only member (whose
    adopted template has no valid pixel) has no leverage score: the step is
    skipped and the record says why."""
    if int(cfg.leverage_n_mc) <= 0 or getattr(diff, "weighted_science_exposure", None) is None:
        return None
    note = _scene_only_note(diff)
    if note is not None:
        return dict(skipped=True, reason="scene-only-member", note=note, leverage=None)
    mark, t0 = _mark(model), time.time()
    res = noise_absorption(model, diff, n_mc=int(cfg.leverage_n_mc), seed=cfg.mc_seed,
                           tol=cfg.resolved_mc_tol, batch=cfg.mc_batch, component=cfg.mc_component)
    out = {k: (float(v) if isinstance(v, (float, np.floating)) else v)
           for k, v in res.items() if k != "per_pixel"}
    out.update(_solve_summary(model, mark, t0))
    return out


def _bias_cap_step(cfg, model, diff, V, x_adopted, *, out=None):
    """This package's bias-cap diagnostic (beyond the paper: the point-source
    residual ratio over the tile sweep, restricted to the positions the
    science exposure covers): the frozen V-bullet in mode 1, V = I in
    mode 2 (labelled so), and, beside it, the local sub-pixel sample of the
    same ratio around the adopted position.

    Every sampled position retains its numerator and denominator norm beside
    the ratio and solve summary. Undefined samples raise; neither maxima nor
    metadata discard them. An output owner checkpoints a completed global
    sweep before the optional local diagnostic starts, so a later failure
    preserves the completed scientific result.
    """
    if not cfg.bias_cap or V is None:
        return None, None
    mark, t0 = _mark(model), time.time()
    sci = diff.science_operator
    if cfg.bias_cap_radius is not None:
        positions, local = _local_disk_sample_positions(cfg, diff, x_adopted)
        ratios, convergence = model.point_source_residual(
            sci, positions, transform=V, tol=cfg.resolved_tol, maxiter=cfg.maxiter,
            return_convergence=True, batch=cfg.bias_cap_batch)
        ratios = np.asarray(ratios, float)
        name = transform_name(V)
        local.update(positions=positions.tolist(), ratios=ratios.tolist(), max=float(ratios.max()),
                     x_worst=positions[int(np.argmax(ratios))].tolist(),
                     response_norms=convergence['response_norms'], transform_name=name,
                     requested_tol=float(cfg.resolved_tol), maxiter=int(cfg.maxiter),
                     batch_size=convergence['batch_size'],
                     definition=(
                         'sample of the point-source residual ratio with the adopted V '
                         '(beyond the paper)'
                     ),
                     note='local sampled maximum, not a tile-wide universal bias cap')
        local.update(_solve_summary(model, mark, t0))
        return None, local
    sweep = model.worst_point_source_residual(
        sci, n_field=cfg.bias_cap_n_field, transform=V, tol=cfg.resolved_tol,
        maxiter=cfg.maxiter, return_convergence=True)
    cap, x_worst, positions, ratios = sweep[:4]
    name = getattr(sweep, "transform_name", None) or transform_name(V)
    definition = ("point-source residual sweep maximum with V = I "
                  "(science_side_transformation='identity'; beyond the paper)"
                  if name == _IDENTITY else
                  "point-source residual sweep maximum with the frozen V-bullet "
                  "(beyond the paper)")
    region = getattr(sweep, "region", None)
    n_field = getattr(sweep, "n_field", None)
    rec = dict(definition=definition, transform_name=name,
               max=float(cap), x_worst=np.asarray(x_worst, float).tolist(),
               n_positions=int(len(ratios)),
               positions=np.asarray(positions, float).tolist(),
               ratios=np.asarray(ratios, float).tolist(),
               response_norms=sweep.response_norms,
               requested_tol=float(cfg.resolved_tol), maxiter=int(cfg.maxiter),
               n_field=(list(n_field) if n_field is not None else cfg.bias_cap_n_field),
               n_sub=int(getattr(sweep, "n_sub", None)
                         or int(math.ceil(2.0 * float(cfg.cutoff))) + 1),
               margin=getattr(sweep, "margin", None),
               region=([list(r) for r in region] if region is not None else None))
    # The sweep keeps only positions the science exposure covers.
    def _listed(a):
        return None if a is None else np.asarray(a, float).tolist()
    rec.update(n_sweep_points=getattr(sweep, "n_sweep_points", None),
               n_covered=getattr(sweep, "n_covered", None),
               uncovered_positions=_listed(getattr(sweep, "uncovered_positions", None)),
               n_inverse_failed=getattr(sweep, "n_inverse_failed", None),
               inverse_failed_positions=_listed(getattr(sweep, "inverse_failed_positions", None)),
               coverage_rule=getattr(sweep, "coverage_rule", None))
    rec.update(_solve_summary(model, mark, t0))
    if out is not None:
        out.summary["bias_cap"] = rec
        out.checkpoint("bias_cap_global")
    mark, t0 = _mark(model), time.time()
    lpos, n_sub, spacing = _local_sample_positions(cfg, x_adopted)
    loc, local_convergence = model.point_source_residual(
        sci, lpos, transform=V, tol=cfg.resolved_tol, maxiter=cfg.maxiter,
        return_convergence=True)
    loc = np.asarray(loc, float)
    local = dict(positions=lpos.tolist(), ratios=loc.tolist(), max=float(loc.max()),
                 n_sub=n_sub, spacing_px=spacing, transform_name=name,
                 response_norms=local_convergence["response_norms"],
                 requested_tol=float(cfg.resolved_tol), maxiter=int(cfg.maxiter),
                 note=(
                     "a local sample of the point-source residual ratio (beyond the paper), "
                     "not the tile-wide bias cap"
                 ))
    local.update(_solve_summary(model, mark, t0))
    return rec, local


# ------------------------------------------------------------------ products
def _detection_header(header, detection):
    """Express the supplied image WCS on the detection score's sampling grid.

    Fine pixel index p corresponds to native local coordinate origin + spacing*p.
    Scaling CRPIX and CD/CDELT together preserves that relation. SIP polynomial
    coefficients also change because their input and output offsets are in pixel
    units. No PSF is shifted. The accompanying coordinate artifact retains the
    exact detector-to-plane mapping used by the scorer, independently of how
    faithfully a supplied FITS header represents a mission's full WCS model.
    """
    from astropy.io import fits

    result = fits.Header(header).copy() if header is not None else fits.Header()
    spacing = float(detection.grid_spacing)
    origin = detection.grid_origin
    if "CTYPE1" in result or "CRPIX1" in result:
        for axis in (1, 2):
            native_reference = float(result.get(f"CRPIX{axis}", 0.0))
            result[f"CRPIX{axis}"] = (native_reference-1-origin[axis-1])/spacing+1
        cd_keys = [key for key in result if re.fullmatch(r"CD[12]_[12]", key)]
        if cd_keys:
            for key in cd_keys:
                result[key] = float(result[key])*spacing
        else:
            for axis in (1, 2):
                result[f"CDELT{axis}"] = float(result.get(f"CDELT{axis}", 1.0))*spacing
        for key in list(result):
            match = re.fullmatch(r"(?:A|B|AP|BP)_(\d+)_(\d+)", key)
            if match:
                degree = int(match[1])+int(match[2])
                result[key] = float(result[key])*spacing**(degree-1)
    for axis, name in enumerate(("SN_X", "SN_Y")):
        if name in result:
            result[name] = (float(result[name])-origin[axis])/spacing
    result["BUNIT"] = ("", "dimensionless pointwise score")
    result["DETMETH"] = "complete-response"
    result["DETSTEP"] = (spacing, "native detector pixels per score sample")
    result["DETORGX"] = (float(origin[0]), "local detector x of score index zero")
    result["DETORGY"] = (float(origin[1]), "local detector y of score index zero")
    result["SIGTYPE"] = ("pointwise", "not a global search false-alarm probability")
    return result


def _save_detection_coordinates(out, detection):
    """Publish the exact coordinates behind a selected score map.

    The companion file is part of the detection product: a dense plot can never
    silently redefine the source/WCS origin or be interpreted as native pixels.
    Neither source positions nor response centroids are inferred from the plot.
    """
    if out.out_dir is None:
        return
    name = "detection_coordinates.npz"
    with out.step("write_detection_coordinates"):
        with atomic_path(Path(out.out_dir) / name) as temporary:
            with open(temporary, "wb") as handle:
                np.savez(handle, plane_positions=detection.positions,
                         detector_positions=detection.detector_positions,
                         grid_x=detection.grid_x, grid_y=detection.grid_y,
                         grid_shape=np.asarray(detection.grid_shape),
                         grid_spacing=float(detection.grid_spacing),
                         grid_origin=np.asarray(detection.grid_origin),
                         valid=detection.valid.reshape(detection.grid_shape))
        out.artifacts.append(name)
        out.summary.setdefault("products_info", {})["detection_map"] = dict(
            coordinates=name, score_units="pointwise sigma",
            coordinate_units="plane positions and native detector positions, each in pixels",
            spacing_native_pixels=float(detection.grid_spacing),
            origin_local_detector=list(detection.grid_origin),
            shape=list(detection.grid_shape))


def load_whitening_kernels(path):
    r"""Rebuild the frozen `WhiteningTransform` V-bullet from a
    ``whitening_kernels.npz`` product, including its correlation-range data
    (`WindowKernels.range_kwargs`, absent in older files).

    Paper
    -----
    Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
      path        the kernels \varrho^{\square}_{\oslash,n} (missing lags filled), the windows
                  \mathsf W_n and the valid pixels of one run
                  Eqs. 143 (eq:sampled-kernel), 144 (eq:corrected-kernel)
      returns     the frozen \mathcal V^\bullet_{\oslash}      Eq. 142 (eq:adopted-whitening-action)
    """
    from .. import whitening

    z = np.load(path, allow_pickle=False)
    shape = tuple(int(s) for s in z["shape"])
    window, xi_c, stride = int(z["window"]), int(z["xi_c"]), int(z["stride"])
    tiling = whitening.window_tiling(shape, window, xi_c, stride=stride)
    if not (np.array_equal(np.asarray(tiling.origins), z["origins"])
            and np.array_equal(np.asarray(tiling.sizes), z["sizes"])):
        raise ValueError("the stored window layout does not match window_tiling(shape, "
                         "window, xi_c, stride=...) of this release")
    probes = [[] for _ in range(len(tiling))]
    for i, r, c in np.asarray(z["probes"]).reshape(-1, 3):
        probes[int(i)].append((int(r), int(c)))
    frac = float(z["xi_c_fraction"])
    kernels = whitening.WindowKernels(
        str(z["component"]), tiling, z["kernels"], source=str(z["source"]),
        space=str(z["space"]), probes=probes,
        counts=(z["counts"] if z["counts"].size else None),
        supplied_lags=z["supplied_lags"],
        xi_c_source=(str(z["xi_c_source"]) or "given"),
        xi_c_fraction=(frac if np.isfinite(frac) else None),
        **whitening.WindowKernels.range_kwargs(z))
    return WhiteningTransform(kernels, valid=z["valid"])


def _weight_product(weights, shape, valid):
    """The ``photometric_weight`` cube: one delivered-frame omega per
    photometry row, with the row names and positions for the header."""
    ny, nx = shape
    keys = list(weights)
    cube = np.stack([np.where(valid, weights[k]["omega"].reshape(ny, nx), np.nan)
                     for k in keys])
    meta = [dict(plane=i, row=k, position=np.asarray(weights[k]["position"], float).tolist(),
                 route=weights[k]["route"], columns=list(weights[k]["columns"]))
            for i, k in enumerate(keys)]
    return cube, meta


def _common_products_and_stats(cfg, diff, S, tile, valid, shape):
    """The images of the native side (science, scene model, native difference,
    mask, the two variances) and the native statistics block (RMS of the
    native difference against the propagated science noise in the core and
    in a background annulus: data-quality numbers, no photometry)."""
    ny, nx = shape
    D = np.asarray(diff.difference, float)
    Dn = np.where(valid, D, np.nan)
    rendered_nan = np.where(valid, np.asarray(diff.rendered, float), np.nan)
    rr = _plane_distance(S, shape, tile, np.array([tile.L / 2.0, tile.L / 2.0])) * tile.plane_scale
    core = valid & (rr <= 0.5)
    bg = valid & (rr > 1.0) & (rr < 2.5)
    err_p = np.sqrt(np.where(valid, S.var_phys.reshape(ny, nx), np.nan))

    def rms(a):
        a = a[np.isfinite(a)]
        return float(np.sqrt(np.mean(a ** 2))) if a.size else None

    stats = dict(
        rms_diff_bg=rms(Dn[bg]),
        rms_sci_noise_bg=rms(err_p[bg]),
        rms_diff_core=rms(Dn[core]),
        rms_sci_noise_core=rms(err_p[core]),
        rms_model_core=rms(rendered_nan[core]),
        median_diff_bg=(float(np.nanmedian(Dn[bg])) if np.isfinite(Dn[bg]).any() else None),
    )
    stats["propagated_bg"] = (
        math.sqrt(max(stats["rms_diff_bg"] ** 2 - stats["rms_sci_noise_bg"] ** 2, 0.0))
        if stats["rms_diff_bg"] is not None and stats["rms_sci_noise_bg"] is not None
        else None)
    products = {
        "science": np.where(valid, S.image.reshape(ny, nx), np.nan),
        "scene_model": rendered_nan,
        "native_difference": Dn,
        "mask": valid.astype(np.int16),
        "science_variance_scene_independent": np.where(
            valid, S.var_scene_independent.reshape(ny, nx), np.nan),
        "science_variance_physical": np.where(valid, S.var_phys.reshape(ny, nx), np.nan),
    }
    return products, stats


def _header(S, tile, cfg, extra, target_info=None):
    """Record image units and preparation provenance, never a pending correction."""
    from astropy.io import fits

    hdr = fits.Header(S.header).copy()
    from .. import __version__

    hdr["UNDULA"] = __version__
    hdr["TILE_L"] = tile.L
    hdr["CUTOFF"] = cfg.cutoff
    hdr["RIDGE"] = cfg.ridge
    hdr["REFINE"] = cfg.refine
    hdr["SSTRANS"] = (cfg.science_side_transformation, "science-side transformation V")
    hdr["SN_X"], hdr["SN_Y"] = (
        (float(S.target_xy[0]), "0-based x of the tile centre in this cutout"),
        (float(S.target_xy[1]), "0-based y"),
    )
    hdr["BUNIT"] = cfg.bunit
    if target_info is not None:
        psf = target_info.get("psf") or {}
        for key, field, comment in (("PSFTYPE", "psf_gauge", "anchor of the PSF arrays"),
                                    ("PSFTYPSR", "psf_gauge_source", "declared or header")):
            if psf.get(field) is not None:
                hdr[key] = (str(psf[field]), comment)
        if target_info.get("wcs_position_type") is not None:
            hdr["WCSTYPE"] = (str(target_info["wcs_position_type"]),
                              "WCS position type: what the WCS uses")
        if psf.get("pixel_integrated_input") is not None:
            hdr["PSFPREP"] = (True, "pixel window applied once; arrays not shifted")
        projection = target_info.get("reference_chief_ray_projection") or {}
        hdr["WCSCAL"] = (bool(projection.get("applied", False)),
                         "WCS offset vector applied: geometry on S = W o H")
    for k, v in extra.items():
        hdr[k] = v
    return hdr


def _fit_record(model, t_fit, fitcfg, *, workflow_cfg=None, **extra):
    infos = list(getattr(model, "fit_info", []))
    if workflow_cfg is not None:
        extra.update(tol_source="ridge-scaled" if workflow_cfg.tol is None else "given",
                     mc_tol=workflow_cfg.resolved_mc_tol,
                     mc_tol_source=("fixed 1e-3"
                        if workflow_cfg.mc_tol is None else "given"))
    return dict(seconds=t_fit,
                cg_seconds=float(sum(float(getattr(i, "seconds", 0.0) or 0.0) for i in infos)),
                iterations=[int(i.iterations) for i in infos],
                true_residuals=[float(getattr(i, "true_residual", np.nan)) for i in infos],
                zero_iteration_rounds=[k for k, i in enumerate(infos) if int(i.iterations) == 0],
                converged=bool(getattr(model, "converged", True)
                               and all(getattr(i, "converged", True) for i in infos)),
                lambda_abs=model.lam, precision=getattr(fitcfg, "precision", None),
                tol=float(fitcfg.tol), nufft_eps=float(fitcfg.nufft_eps),
                # joint fit: members with no template support, which serve the scene only
                scene_only_members=list(getattr(model, "scene_only_members", None) or []),
                **extra)


def _flow_after_fit(cfg, model, diff, S, tile, valid, shape, x_adopted, *, joint=False,
                    out=None):
    """Every step after the difference: the science-side transformation and
    the delivered difference, the check (mode 1), the bias, the photometry,
    the diagnostic noise, the Monte Carlo, the leverage, the bias cap. Each product is handed to
    ``out`` when it is complete, and each record enters ``out.summary`` when
    its step is done.  Returns (w, extra summary)."""
    out = _Output(cfg) if out is None else out
    w = _deliver_and_measure(cfg, diff, S, tile, x_adopted, valid, shape,
                             x_check=(np.asarray(x_adopted, float) if joint else None),
                             out=out)
    V = w["transform"]
    extra = {}
    with out.step("fitted_scene_bias_noise"):
        diagnostic_noise = _fitted_scene_bias_noise_step(cfg, model, diff, V, w["weights"])
    if diagnostic_noise is not None:
        for key, record in diagnostic_noise["positions"].items():
            row = w["summary"]["photometry"][key]
            row["bias_fitted_scene_noise_std"] = record["std"]
            row["bias_fitted_scene_noise_variance"] = record["variance"]
            row["bias_fitted_scene_noise_component"] = record["component"]
            row["bias_fitted_scene_noise_method"] = record["method"]
            row["bias_fitted_scene_noise_converged"] = record["converged"]
            row["bias_fitted_scene_noise_provenance"] = record
        w["steps"].setdefault("fitted_scene_bias_noise", {}).update(_step_record(diagnostic_noise))
        extra["fitted_scene_bias_noise"] = diagnostic_noise
        out.summary["fitted_scene_bias_noise"] = diagnostic_noise
        out.checkpoint("fitted_scene_bias_noise")
    mc = None
    if "delivered_difference_variance_mc" in out.select and cfg.n_mc > 0:
        with out.step("monte_carlo"):
            mc, vmap = _monte_carlo_step(cfg, model, diff, V, w["weights"], shape, valid,
                                        x_adopted=x_adopted)
    else:
        w["steps"]["monte_carlo"] = dict(status="skipped", reason=(
            "product-not-requested" if "delivered_difference_variance_mc" not in out.select
            else "n_mc=0"))
    if mc is not None:
        w["products"]["delivered_difference_variance_mc"] = vmap
        out.put("delivered_difference_variance_mc", vmap)
        w["steps"].setdefault("monte_carlo", {}).update(_step_record(mc))
        rel = mc["sampling_error_relative"]
        for key, row in w["summary"].get("photometry", {}).items():
            v = mc["flux_variance"].get(key)
            row["variance_mc"] = v
            row["variance_mc_relative_error"] = rel
            row["variance_mc_component"] = mc["flux_variance_component"].get(key)
            ve = row.get("variance_exact")
            row["variance_mc_ratio"] = (v / ve if (v is not None and ve) else None)
        extra["monte_carlo"] = mc
        out.summary["monte_carlo"] = mc
    if joint:
        with out.step("leverage"):
            lev = _leverage_step(cfg, model, diff)
        if lev is not None:
            w["steps"].setdefault("leverage", {}).update(_step_record(lev))
            extra["leverage"] = lev
            out.summary["leverage"] = lev
    cap = local = None
    if cfg.bias_cap and V is not None:
        with out.step("bias_cap"):
            cap, local = _bias_cap_step(cfg, model, diff, V, x_adopted, out=out)
    else:
        w["steps"]["bias_cap"] = dict(
            status="skipped",
            reason="bias_cap=False" if not cfg.bias_cap else "no-transform",
        )
    if cap is not None:
        extra["bias_cap"] = cap
        w["steps"].setdefault("bias_cap", {}).update(_step_record(cap))
        out.summary['bias_cap'] = cap
    if local is not None:
        extra["residual_local_sample"] = local
        w["steps"]["residual_local_sample"] = dict(_step_record(local), status="complete")
        out.summary['residual_local_sample'] = local
    precision_record = dict(mode='double', requested=cfg.diagnostic_precision)
    out.summary['diagnostic_precision'] = extra['diagnostic_precision'] = precision_record
    out.checkpoint("post_fit_products")
    w["_shape_valid"] = (shape, valid)
    return w, extra


def _put_reference_example(out, references, cfg):
    """The ``reference_example`` product: one reference as flown, for display."""
    if references and "reference_example" in out.select and out.out_dir is not None:
        with out.step("reference_example"):
            img, hdr0 = _reference_cutout(references[0], cfg)
        out.put("reference_example", img, hdr0)
