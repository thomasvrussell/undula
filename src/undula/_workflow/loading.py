"""The inputs of the level-2 workflow (`undula.workflow`).

The level-2 exposures and their PSF families under the exposure's common
geometry (`_load`, `_psf_transfer`), the tile (`_tile`), the adopted
positions, the reference cutout shown as flown, the stamp-sum record and the
packed-route check of the fitted model's response operators.  The threaded
loader `_load_many`, its worker count and the flag `_BLAS_CONFINED` are in
the module `undula.workflow` itself, so callers that wrap or monkeypatch
`_load` and `_tile` take effect uniformly.
"""

from __future__ import annotations

import math
import os

import numpy as np

from ..geometry import normalize_wcs_position_type
from .configuration import ExposureSpec, WorkflowConfig


def _require_wcs_type(cfg):
    """The level-2 route requires an explicit WCS position type (no default)."""
    return normalize_wcs_position_type(
        cfg.wcs_position_type,
        what="WorkflowConfig.wcs_position_type (required on the level-2 route)")


def _psf_transfer(cfg: WorkflowConfig, spec: ExposureSpec, role: str, geometry, prepared=None):
    """Prepare one spectral family's PSF on the exposure's one geometry."""
    from ..io import level2 as l2

    prefix = "" if role == "static" else role + "_"
    grid = getattr(spec, prefix + "epsf_grid")
    stamp = getattr(spec, prefix + "stamp")
    if grid is None and stamp is None:
        return None, None
    source = grid if grid is not None else stamp
    ready = prepared if prepared is not None else l2._prepared_input(source)
    common = dict(stamp_sum_max=cfg.stamp_sum_max,
                  psf_gauge="chief-ray", rank=cfg.psf_transport_rank,
                  tol=cfg.psf_transport_tol, build_grid=cfg.psf_transport_grid)
    if cfg.stamp_pixel_integrated is not None:
        common["pixel_integrated"] = cfg.stamp_pixel_integrated
    if cfg.psf_broaden is not None:
        common["charge_diffusion"] = cfg.psf_broaden
    if grid is not None:
        if spec.source_field_bounds is not None:
            common.update(extrapolation="nearest", source_field_bounds=spec.source_field_bounds)
        tr, info = l2.epsf_transfer_from_grid(ready if ready is not None else grid,
                                             geometry, extname=cfg.grid_extname, **common)
        info = dict(info or {}, transfer="gridded", declared_constant=False)
    else:
        if not spec.psf_constant:
            raise ValueError("a single PSF stamp requires psf_constant=True; provide an epsf_grid")
        tr, info = l2.epsf_transfer_from_stamp(ready if ready is not None else stamp,
            oversample=None if ready is not None else cfg.stamp_oversample,
            extname=cfg.stamp_extname, geometry=geometry,
            source_position=spec.psf_source_position, **common)
        info = dict(info or {}, transfer="constant", declared_constant=True)
    info["transport_configuration"] = dict(rank=cfg.psf_transport_rank,
        tolerance=cfg.psf_transport_tol, build_grid=cfg.psf_transport_grid,
        scope="numerical transport compression; not physical PSF field nodes")
    if hasattr(tr, "nufft_device"):
        tr.nufft_device = "gpu" if cfg.gpu else "cpu"
    return tr, info


def _load(cfg: WorkflowConfig, spec: ExposureSpec, tile, cutout, kind):
    """Level-2 product -> placed arrays + the exposure object + info."""
    from ..io import level2 as l2

    exp = l2.read_level2(spec.path, bunit=cfg.bunit)
    l2.check_exposure_bunit(exp, cfg.bunit)
    mask = l2.valid_mask(exp, dq_flags=cfg.dq_flags, extra=spec.extra_mask)
    noise_info = {"domain": "full valid native image before cutout"}
    var_si, vp, ok = l2.noise_split(exp, mask, policy=cfg.noise_policy, info=noise_info)
    # The type of eta of this exposure's WCS: the exposure's own, else the run's.
    eta_type = spec.wcs_position_type or cfg.wcs_position_type
    placed = l2.place_exposure(exp, tile, ok, var_si, vp, cutout=cutout,
                               wcs_position_type=eta_type)
    # The reference chief-ray projection S = W o H (the note's Figure 7). For
    # a chief-ray WCS it is the WCS itself; for a centroid type the WCS offset
    # vector is measured on the stamps of the WCS reference stars' spectral shape.
    r50 = None
    if eta_type == "gaussian-window-centroid":
        r50 = (spec.wcs_gaussian_window_r50 if spec.wcs_gaussian_window_r50 is not None
               else cfg.wcs_gaussian_window_r50)
    elif spec.wcs_gaussian_window_r50 is not None:
        raise ValueError(f"{spec.path}: wcs_gaussian_window_r50 belongs to "
                         "wcs_position_type='gaussian-window-centroid'")
    corrected, projection_info = l2.reference_chief_ray_geometry(
        placed.geometry,
        spec.wcs_epsf_grid if eta_type != "chief-ray" else None,
        wcs_gaussian_window_r50=r50,
        source_field_bounds=spec.source_field_bounds,
        # the loader options of the PSF families (`_psf_transfer`): the
        # effective PSF prepared here is handed to the static family below
        pixel_integrated=cfg.stamp_pixel_integrated,
        stamp_sum_max=cfg.stamp_sum_max,
        extname=cfg.grid_extname,
        charge_diffusion=cfg.psf_broaden,
    )
    wcs_effective_psf = None
    if projection_info["applied"]:
        wcs_effective_psf = corrected.wcs_effective_psf
        placed = l2.place_exposure(exp, tile, ok, var_si, vp, cutout=cutout,
            wcs_position_type=eta_type,
            wcs_offset_vector=corrected.mapping.wcs_offset_vector)
        if not (spec.epsf_grid is spec.wcs_epsf_grid or
                isinstance(spec.epsf_grid, (str, os.PathLike)) and
                str(spec.epsf_grid) == str(spec.wcs_epsf_grid)):
            wcs_effective_psf = None
    tr, tr_info = _psf_transfer(cfg, spec, "static", placed.geometry, wcs_effective_psf)
    if tr is None:
        raise ValueError(f"{spec.path}: no PSF model (ExposureSpec.epsf_grid, or stamp "
                         "with psf_constant=True)")
    # prewarm the band-check cache here, in the loading thread, so the
    # ResponseOperator construction later does not pay it serially
    # (cached per (cutoff, jacobian) on the transfer; ModeSet keeps
    # cfg.cutoff verbatim, so this key is the operator's)
    if hasattr(tr, "band_checks"):
        tr.band_checks(cfg.cutoff, placed.geometry.jacobian)
    trt = trt_info = None
    if kind == "science":
        trt, trt_info = _psf_transfer(cfg, spec, "transient", placed.geometry)
        if trt is not None and hasattr(trt, "band_checks"):
            trt.band_checks(cfg.cutoff, placed.geometry.jacobian)
        obj = placed.science_exposure(tr, transient_transfer=trt)
    else:
        obj = placed.reference_exposure(tr)
    info = dict(
        file=os.path.basename(spec.path),
        label=spec.label,
        detector=exp.meta.get("DETECTOR"),
        date=exp.meta.get("DATE-OBS"),
        exptime=exp.meta.get("EFFEXPTM"),
        pixel_scale=exp.pixel_scale,
        n_reporting=int(placed.image.size),
        n_on_tile=int(placed.image.size - placed.n_off_tile),
        n_masked=placed.n_masked,
        n_off_detector=placed.n_off_detector,
        n_off_tile=placed.n_off_tile,
        det_j=float(np.linalg.det(placed.geometry.jacobian)),
        wcs_position_type=eta_type,
        psf=tr_info,
        transient_psf=trt_info,
        reference_chief_ray_projection=projection_info,
        physical_noise=getattr(obj, "physical_noise", None) is not None,
        noise_split=noise_info,
    )
    return exp, placed, obj, info


def _packed_records(model, diff=None, where="workflow"):
    """Check the packed-route input monitor of every response operator of
    the model -- reference, science and transient -- (raising past
    `undula.operators.PACKED_INPUT_ASYMMETRY_LIMIT`, which points at
    ``packed_transforms=False``), check the cross-operator monitor that
    covers operators built ad hoc outside the model's set, and return
    their `packed_report`s plus the global maximum for the summary."""
    from ..operators import check_packed, check_packed_global

    ops = {}
    normal = getattr(model, "_normal", None)
    # JointNormalOperator keeps its reference NormalOperator on
    # ``reference``; a plain reference-only NormalOperator is itself.
    ref_normal = getattr(normal, "reference", normal)
    for i, op in enumerate(getattr(ref_normal, "operators", None) or []):
        ops[f"reference[{i}]"] = op
    for i, member in enumerate(getattr(model, "weighted_science_exposures",
                                      None) or []):
        ops[f"science[{i}]"] = member.op
        if member.transient_op is not member.op:
            ops[f"transient[{i}]"] = member.transient_op
    # copies of the normal action's terms on other devices (gpu_devices)
    replicas = getattr(normal, "replica_operators", None)
    for name, op in (replicas() if callable(replicas) else []):
        ops[name] = op
    if diff is not None:
        for name, op in (("science[difference]", diff.science_operator),
                         ("transient[difference]", diff.transient_operator)):
            if op is not None and all(op is not o for o in ops.values()):
                ops[name] = op
    check_packed(ops, where)
    records = {name: op.packed_report() for name, op in ops.items()}
    # keys starting with '_' cannot collide with an operator name
    records["_global_max_input_asymmetry"] = check_packed_global(where)
    return records


def _stamp_sum_check(infos) -> dict:
    """Record finite-profile sum differences without changing their amplitude."""
    from ..io import level2 as l2

    sums, labels = [], []
    for info in infos:
        psf = info.get("psf") or {}
        s = psf.get("stamp_sum_used")
        if s is not None:
            sums.append(float(s))
            labels.append(str(info.get("file")))
    return l2.check_stamp_sums(sums, labels=labels)


def _tile(cfg: WorkflowConfig, target_path):
    from ..io import level2 as l2

    exp = l2.read_level2(target_path)
    return l2.tile_from_exposure(exp, cfg.ra, cfg.dec, cfg.L, orientation="north"), exp


def _sky_to_plane(tile, sky):
    """(ra, dec) pairs (deg) -> plane positions through the tile's WCS."""
    sky = np.atleast_2d(np.asarray(sky, float))
    x, y = tile.plane_wcs().all_world2pix(sky[:, 0], sky[:, 1], 0)
    return np.stack([np.atleast_1d(x), np.atleast_1d(y)], axis=1).astype(float)


def _adopted_positions(cfg, tile, n_sci=None, required=False):
    """The adopted transient position(s) x-check_{*,b} (Eq.
    "joint-adopted-template"): one common plane position or one per
    science exposure, from ``x0_plane`` or ``x0_sky``.
    Returns (positions (2,) or (n, 2), record) or (None, None)."""
    if cfg.x0_plane is not None:
        pos = np.asarray(cfg.x0_plane, float)
        frame = "plane"
    elif cfg.x0_sky is not None:
        pos = _sky_to_plane(tile, cfg.x0_sky)
        pos = pos[0] if np.asarray(cfg.x0_sky, float).ndim == 1 else pos
        frame = "sky"
    elif required:
        raise ValueError(
            "the joint construction needs the adopted transient position(s) as input "
            "(Sec. 2.3: an external measurement): pass WorkflowConfig.x0_sky="
            "(ra, dec) -- or x0_sky=(cfg.ra, cfg.dec) for the catalogue position -- or "
            "x0_plane; one common position or one per science exposure")
    else:
        return None, None
    if pos.ndim == 1 and pos.shape != (2,):
        raise ValueError(f"adopted position has shape {pos.shape}; expected (2,) or (n, 2)")
    if pos.ndim == 2 and (pos.shape[1] != 2 or (n_sci is not None and pos.shape[0] != n_sci)):
        raise ValueError(f"adopted positions have shape {pos.shape}; expected (2,) or "
                         f"({n_sci}, 2), one per science exposure")
    rec = dict(source="external", frame=frame, common=bool(pos.ndim == 1),
               plane=pos.tolist(),
               sky=(np.asarray(cfg.x0_sky, float).tolist() if cfg.x0_sky is not None else None))
    return pos, rec


def _reference_cutout(spec: ExposureSpec, cfg: WorkflowConfig, half_arcsec=2.4):
    """One reference as flown: a cutout around the target on its own grid."""
    from astropy.io import fits
    from astropy.wcs import WCS

    from ..io.level2 import mask_from_dq

    with fits.open(spec.path, memmap=False) as h:
        w = WCS(h["SCI"].header)
        x, y = w.all_world2pix([cfg.ra], [cfg.dec], 0)
        x, y = float(x[0]), float(y[0])
        sc = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600)
        H = int(round(half_arcsec / sc))
        xi, yi = int(round(x)), int(round(y))
        sl = (slice(max(yi - H, 0), yi + H + 1), slice(max(xi - H, 0), xi + H + 1))
        img = np.array(h["SCI"].data[sl], float)
        if "DQ" in h:
            bad = mask_from_dq(h["DQ"].data[sl], cfg.dq_flags)
            img[bad] = np.nan
        img[~np.isfinite(img)] = np.nan
        hdr = w[sl].to_header(relax=True)
    hdr["EXPOSURE"] = os.path.basename(spec.path)
    hdr["SN_X"], hdr["SN_Y"] = x - sl[1].start, y - sl[0].start
    hdr["PIXSCALE"] = (sc, "arcsec")
    hdr["SSTRANS"] = (cfg.science_side_transformation, "science-side transformation V")
    return img, hdr


def _local_sample_positions(cfg, x_adopted):
    """Sub-pixel phase grid around the adopted position (this package's
    rule): n_sub = ceil(2 nu_c) + 1 phases per axis at offsets i / n_sub,
    spacing below the resolution bound 1 / (2 nu_c).  A LOCAL sample of
    the point-source residual ratio (beyond the paper), not the tile-wide
    bias cap."""
    n_sub = int(math.ceil(2.0 * float(cfg.cutoff))) + 1
    offs = np.arange(n_sub) / float(n_sub)
    pos = np.array([np.asarray(x_adopted, float) + [dx, dy]
                    for dy in offs for dx in offs])
    return pos, n_sub, 1.0 / n_sub


def _plane_distance(S, shape, tile, x_ref):
    """Distance (plane px) of every science pixel from the plane position
    ``x_ref``, through the science geometry (no index arithmetic)."""
    pos = np.asarray(S.geometry.positions, float)
    return np.hypot(pos[:, 0] - x_ref[0], pos[:, 1] - x_ref[1]).reshape(shape)
