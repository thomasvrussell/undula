"""End-to-end constructions from calibrated level-2 exposures.

This module provides the end-to-end production flow for calibrated
level-2 exposures, reducing a run to a configuration and a trigger:

    from undula.workflow import ExposureSpec, WorkflowConfig, run_reference_only, run_joint
    refs   = [ExposureSpec(path, epsf_grid=grid_path, wcs_epsf_grid=wcs_grid_path) for ...]
    target = ExposureSpec(sci_path, epsf_grid=..., transient_epsf_grid=..., wcs_epsf_grid=...)
    wcs_position_type = ...  # what the WCS uses: how the WCS of the products was made
    cfg    = WorkflowConfig(ra=..., dec=..., L=256, cutoff=1.25, ridge=0.004, refine=1,
                            wcs_position_type=wcs_position_type)
    summary = run_reference_only(cfg, refs, target, out_dir)
    cfg_j  = WorkflowConfig(ra=..., dec=..., wcs_position_type=wcs_position_type,
                            x0_sky=(ra_sn, dec_sn))
    summary = run_joint(cfg_j, refs, [target, *other_science], target, out_dir_joint)

Everything JWST-specific is confined to the level-2 reader defaults
(``undula.io.level2``); every policy is a field of `WorkflowConfig`.
The package never calls a PSF simulator: ePSF grids (or, for a PSF
declared constant over the tile, single stamps) are inputs.  The WCS
position type of the level-2 products (``WorkflowConfig.wcs_position_type``:
what the detector position used by the WCS is; the space-telescope note's
Figure 7) has no default.  PSF arrays stay anchored at their source position,
the reference chief-ray landing point.  For a WCS fitted to centroids, the
distinct wcs_epsf_grid holds the PSF stamps of the WCS reference stars'
spectral shape; the WCS offset vector measured on it turns the exposure's
geometry into the reference chief-ray projection, once, and all static and
transient families share that geometry.  No spectral family is shifted to
its own centroid.  That one spectral shape stands for all reference stars:
a model assumption, not an empirical recalibration of the WCS.
The main flow receives the resulting complete responses.

The two modes (never mixed).  The science-side transformation V (paper
Sec. 3: "We refer to V as the science-side transformation") is
``WorkflowConfig.science_side_
transformation``:

    "scene-independent-whitening"  (default, mode 1, the paper's flow): V is
        the frozen local-stationary whitening V-bullet of Sec. 5.5, and the
        delivered difference is the whitened one.  Everything quoted is
        computed on the delivered difference; the native difference is an
        intermediate product, and nothing measured on it stands in for a
        delivered-difference product (no photometry of any kind on it).
    "identity"  (mode 2, an implementation option the paper does not
        advertise): V = I is declared, the native difference IS the
        delivered difference (paper Sec. 3: "form the native difference
        with V = I"), and every step runs exactly as in mode 1 with V = I
        (`whitening.IdentityTransform`): the delivered difference, the
        fitted-scene bias diagnostic, the photometry with its physical error and observed S/N,
        the Monte Carlo, the leverage score and the optional bias cap (beyond
        the paper, labelled V = I).  The Sec. 6.2 whitening check has nothing to check and is
        skipped with a note in the summary. The optional detection score
        uses the same complete-response construction in both modes.

``snr`` is the observed S/N, flux / fluxerr: the measured flux of Eq. 152
(eq:computable-flux) over the square root of Eq. 154
(eq:computable-flux-variance), as the paper's JWST section quotes it.  The
S/N of Eq. 155 (eq:computable-snr) takes the true flux F_b; it equals
F_b / fluxerr.

The mode is written to the summary (``science_side_transformation``)
and to every product header (``SSTRANS``).

Each run follows the computational flow of Section 5 (sec:computation)
for its construction (companion note action_flow, Part II reference-only,
Part III joint; action labels of Table 1): back-projected data (R2 /
R2, R4; Eq. "matfree-rhs") -> static-scene fit (S5 / S6; Eq.
"static-refinement-workflow") -> native difference (R3; Eq.
"native-difference", an intermediate product) -> delivered difference
(mode 1: W3 / W4, the window kernels of V-bullet sampled once from
W1 / W2 covariance columns, Eq. "sampled-kernel", with the correlation
range xi_c inferred from C; mode 2: V = I) -> in mode 1, on request
(``whitening_check=True``), the whitening check of Sec. 6.2 (Eq.
"wc-whitening-error") -> a fitted-scene diagnostic of the static-scene bias of the
delivered difference (``difference_bias``: mu of Eq.
"difference-conditional-mean" / mu_J of Eq. "joint-difference-mean" evaluated with
the adopted V and the fitted scene f-hat in place of f; beyond the paper, does
not measure the true bias) -> the photometry
of Sec. 5.6 (transformed triplet, linear solves, template calibration
matrix and weight, Eqs. "photometric-columns" / "local-weight"; flux, Eq.
"computable-flux"; flux variance, Eq. "computable-flux-variance", one
physical covariance action; with the diagnostic rows omega . difference_bias,
Eq. "computable-flux-bias" evaluated with f-hat in place of f) -> on
request (``fitted_scene_bias_noise=True``) the fitted-scene bias noise ->
on request (product ``delivered_difference_variance_mc``) the Monte Carlo of Sec. 5.7
(variance map of the delivered difference and the flux variance of the
production weight, beside the exact one) -> for a joint member the
leverage score of Sec. 6.1 (Eq. "mc-leverage") -> optionally this package's
bias-cap sweep (``bias_cap=True``, beyond the paper).  The adopted template triplet
(paper Eq. "joint-tangent-columns")
is the only template set, in the joint fit and in the photometry.

Precision and tolerances: double precision only, with the fit tolerance
following the ridge, tol = min(1e-6, 1e-3 x ridge), and the optional
Monte Carlo draws at mc_tol = 1e-3 (see `WorkflowConfig`).
The former single and mixed precision routes are not supported.
Every solve records its true residual; the summary lists iterations and
true residuals per step, and an unconverged action raises
``solve.ConvergenceError`` (``allow_unconverged=True`` marks the product
instead and no ``fluxerr`` is quoted from it).

Products are published atomically, one array per FITS file, with a running
``summary.json`` checkpoint at each stage. A run requires a new or empty
output directory and claims it exclusively. Fit coefficients and their
metadata are saved immediately after the fit, so later failures retain the
completed fit. The summary distinguishes running, failed and complete runs;
failed stages preserve and re-raise the original exception.
``cfg.products`` selects the following canonical names:

    science                 the science cutout (masked pixels NaN)
    scene_model             the fitted static scene rendered through the science
                            response, B f-hat
    native_difference       the native difference S - B f-hat (Eq. "native-difference"):
                            an INTERMEDIATE product in mode 1
    delivered_difference    the delivered difference V D (Eq. "delivered-difference"),
                            the paper's final product: V-bullet D in mode 1, the native
                            difference itself in mode 2
    difference_bias         fitted-scene diagnostic of Eq. 42 / Eq. 93 (beyond the paper):
                            V B (delta - P) f-hat; does not measure the true bias
    photometric_weight      the delivered-frame weights omega, one plane per photometry
                            row (rows, positions and route in the header and in
                            summary['products_info'])
    whitening_kernels       (npz, mode 1) the window covariance kernels varrho-hat_{oslash,n}
                            from which the adopted whitening is built: the WindowKernels
                            kernels, tiling, zero-lag corrections and range data, enough to
                            rebuild the WhiteningTransform (`load_whitening_kernels`)
    delivered_difference_variance_mc  (on request) Monte Carlo variance of the delivered
                            difference (Sec. 5.7)
    detection_map           (on request) complete-response pointwise score in sigma
                            units, on a configurable grid (default 0.25 native pixel);
                            one covariance action per candidate, so bound the grid
                            (``detection_half_width``). See `undula.detection`.
    mask                    valid-pixel mask of the cutout
    science_variance_scene_independent  scene-independent variance of the cutout (Xi~)
    science_variance_physical  physical variance of the cutout (Xi)
    reference_example       one reference exposure as flown (own grid), for display

Optional products (written only when named in ``cfg.products``):

    whitened_science        (mode 1 only) V-bullet S
    whitened_scene_model    (mode 1 only) V-bullet B f-hat, the same frozen map
                            (V S - V B f = V D)
    covariance_residual     (mode 1) the columns script-E e_q of the Sec. 6.2 check at
                            its sampled pixels (a cube)
    whitened_background_std (mode 1) source-masked background scatter and unclipped
                            lag correlations of the delivered difference, in summary.whitening only
    delivered_transient_model  V T_{l1} F-hat at the adopted position: the flux component
                            of the delivered difference (no position or dipole refit)
    delivered_transient_residual  the delivered difference minus that component

Under "identity" the whitened images are the ``science`` and
``scene_model`` products themselves, and requesting them raises.

"""

from __future__ import annotations

# Every name the former single module bound stays importable from here (tests,
# examples and external drivers use private names); the imports marked noqa
# are such re-exports.
import contextlib  # noqa: F401
import hashlib  # noqa: F401
import json  # noqa: F401
import logging
import math  # noqa: F401
import os
import re  # noqa: F401
import socket  # noqa: F401
import time
import uuid  # noqa: F401
from dataclasses import asdict, dataclass, field  # noqa: F401
from datetime import datetime, timezone  # noqa: F401
from pathlib import Path

import numpy as np

from ._atomic import atomic_path  # noqa: F401
from ._banner import _show_banner_once
from ._workflow import configuration, loading, output, stages  # noqa: F401
from ._workflow.configuration import (  # noqa: F401
    _IDENTITY,
    _IDENTITY_CHECK_NOTE,
    _IDENTITY_WHITENING_NOTE,
    _SUPERSEDED_ROUTES,
    _WHITENED_IMAGES,
    _WHITENING,
    ALL_PRODUCTS,
    MC_TOL_DEFAULT,
    OPTIONAL_PRODUCTS,
    PHOTOMETRY_ROUTES,
    ExposureSpec,
    WorkflowConfig,
    _fit_config,
    _xp,
)
from ._workflow.loading import (  # noqa: F401
    _adopted_positions,
    _load,
    _local_sample_positions,
    _packed_records,
    _plane_distance,
    _psf_transfer,
    _reference_cutout,
    _require_wcs_type,
    _sky_to_plane,
    _stamp_sum_check,
    _tile,
)
from ._workflow.output import (  # noqa: F401
    _encode_summary,
    _host,
    _mark,
    _Output,
    _product_header,
    _save_whitening_kernels,
    _solve_summary,
    _step_record,
)
from ._workflow.stages import (  # noqa: F401
    ZERO_RIDGE_BIAS_NOTE,
    _background_whitening_step,
    _bias_cap_step,
    _common_products_and_stats,
    _deliver_and_measure,
    _detection_header,
    _expected_mc_seconds,
    _fit_record,
    _fitted_scene_bias_noise_step,
    _flow_after_fit,
    _flux_conversion,
    _header,
    _leverage_step,
    _local_disk_sample_positions,
    _monte_carlo_step,
    _photometry_rows,
    _probe,
    _put_reference_example,
    _save_detection_coordinates,
    _unmeasurable_photometry_row,
    _validation_center,
    _weight_product,
    _whitening_check_step,
    _whitening_record,
    _zero_ridge_bias_note,
    load_whitening_kernels,
)
from .detection import score_map, score_positions  # noqa: F401
from .difference import subtract
from .geometry import normalize_wcs_position_type  # noqa: F401
from .joint import fit_joint
from .mc import draw_ensemble, noise_absorption  # noqa: F401
from .operators import _blas_confined
from .photometry import (  # noqa: F401
    PhysicalDifferenceCovariance,
    _scene_only_note,
    delivered_variance,
    physical_retention,
    support_weight,
)
from .reference import (  # noqa: F401
    SceneFitConfig,
    fit_reference,
    transform_name,
)
from .response import PSF_GAUGES  # noqa: F401
from .whitening import (  # noqa: F401
    BEYOND_RANGE_SHARE_MAX,
    MAX_REPROBES,
    PROBE_SPACING_RATIO,
    SCIENCE_SIDE_TRANSFORMATIONS,
    XI_C_FRACTION,
    XI_C_LEAKAGE,
    IdentityTransform,
    WhiteningTransform,
    WindowKernels,
    sample_window_kernels,
)

logger = logging.getLogger("undula.workflow")

__all__ = ["ExposureSpec", "WorkflowConfig", "run_reference_only", "run_joint",
           "ALL_PRODUCTS", "OPTIONAL_PRODUCTS", "PHOTOMETRY_ROUTES",
           "load_whitening_kernels"]


# The runs, the threaded exposure loader and its BLAS flag are defined in this
# module, not in one of its pieces in ``undula._workflow``.  Callers and
# tests can replace ``_tile``, ``_load`` and ``_BLAS_CONFINED`` on this
# module, and a function looks its globals up in the module that defines it,
# so only functions defined here see those replacements.  The
# steps after the fit are in ``undula._workflow.stages``, bound here as
# ``stages``; a test that replaces one of their helpers patches that module.

#: True while a caller has confined BLAS to one thread (for instance after
#: setting a threadpoolctl or environment limit): only then may exposure
#: loading and
#: the CPU normal action (`undula.operators.cpu_action_threads`) run
#: multithreaded -- an unconfined OpenBLAS corrupts concurrent numpy
#: linear algebra (undula.response._EXACT_BLAS_LOCK exists for that same
#: reason).  Do NOT probe thread pools here: threadpoolctl's library scan
#: costs minutes on CFS mounts.
_BLAS_CONFINED = False


def _load_workers(cfg, n_jobs):
    """The worker count `_load_many` actually uses: ``cfg.load_workers``
    (capped at the job count) when BLAS is provably single-threaded --
    `_BLAS_CONFINED` set by the session that confined it, or
    OPENBLAS_NUM_THREADS=1 -- and 1 otherwise (load_workers=1 is the
    serial path exactly)."""
    requested = int(getattr(cfg, "load_workers", 1) or 1)
    if requested <= 1 or n_jobs <= 1:
        return 1
    if _blas_confined():
        return min(requested, n_jobs)
    return 1


def _load_many(cfg, jobs):
    """One run's exposure loads -- (spec, tile, cutout, kind) quadruples --
    in input order, on up to ``cfg.load_workers`` threads when BLAS is
    confined (`_load_workers`), serially otherwise.  The module-global
    `_load` is looked up at call time, so callers that replace or wrap it
    on this module are honoured in the worker threads too.
    The first worker exception is re-raised and the pool shut down."""
    loader = globals()["_load"]
    workers = _load_workers(cfg, len(jobs))
    if workers <= 1:
        if len(jobs) > 1 and int(getattr(cfg, "load_workers", 1) or 1) > 1:
            logger.warning("exposure loading runs serially: BLAS is not "
                        "confined (OPENBLAS_NUM_THREADS=1 or a confined "
                        "session sets _BLAS_CONFINED)")
        return [loader(cfg, *job) for job in jobs]
    logger.info("loading %d exposures on %d worker threads",
                len(jobs), workers)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="undula-load")
    try:
        futures = [pool.submit(loader, cfg, *job) for job in jobs]
        return [f.result() for f in futures]
    finally:
        # after the first failure the loads still queued are dropped, so the
        # error surfaces at once (the loads already running finish)
        pool.shutdown(wait=True, cancel_futures=True)


def _start(cfg, out_dir, construction):
    out = _Output(cfg, out_dir)
    out.summary.update(construction=construction, ra=cfg.ra, dec=cfg.dec,
                       science_side_transformation=cfg.science_side_transformation,
                       config=asdict(cfg), steps={})
    out.write_summary()
    return out


def _finish(out, model, T0):
    """Publish final diagnostics, then explicitly record lifecycle completion."""
    with out.step("finish"):
        out.summary["converged"] = bool(
            getattr(model, "converged", True)
            and all(record.get("converged", True) for record in out.steps.values())
        )
        out.summary["total_seconds"] = time.time() - T0
    if "workflow" in out.steps:
        out.steps["workflow"].update(status="complete", finished_at=out._now())
    out.summary.update(status="complete", completed_at=out._now(), active_stage=None)
    out.write_summary()
    return out.summary


# ------------------------------------------------------------ reference-only
def _file_identity_keys(path):
    """Path and, when available, filesystem identity for one input observation.

    Resolving without requiring existence also supports mocked file readers.
    Stat follows symlinks; device/inode identity additionally catches hard links.
    No image data or PSF arrays are read or compared.
    """
    resolved = Path(path).resolve(strict=False)
    keys = [("path", str(resolved))]
    try:
        status = resolved.stat()
    except OSError:
        pass
    else:
        keys.append(("inode", status.st_dev, status.st_ino))
    return tuple(keys)


def _check_workflow_observations(references, target, sciences=None):
    """Reject repeated input files and return the joint target's science index.

    The target is an output selection from the joint science list, not an
    additional observation. Reference-only differencing instead requires its
    target to be independent of all reference files. Every registry is local
    to this run, so the same observations can serve other runs and products.
    """
    groups = (("reference", references),
              ("target", [target]) if sciences is None else ("science", sciences))
    seen = {}
    science_keys = []
    for role, specs in groups:
        for index, spec in enumerate(specs):
            keys = _file_identity_keys(spec.path)
            for key in keys:
                if key in seen:
                    previous_role, previous_index, previous_path = seen[key]
                    raise ValueError(
                        f"Duplicate observation: {role}[{index}] ({os.fspath(spec.path)!r}) "
                        f"and {previous_role}[{previous_index}] ({previous_path!r}) "
                        "name the same input file. Each observation may occur only "
                        "once across the reference and science inputs; remove the "
                        "repeated input explicitly.")
            for key in keys:
                seen[key] = (role, index, os.fspath(spec.path))
            if role == "science":
                science_keys.append(set(keys))
    if sciences is not None:
        target_keys = set(_file_identity_keys(target.path))
        for index, keys in enumerate(science_keys):
            if not target_keys.isdisjoint(keys):
                return index
        raise ValueError("target must be one of the science exposures (the same input file)")
    return None


def run_reference_only(
    cfg: WorkflowConfig, references, target: ExposureSpec, out_dir, x0_plane=None
) -> dict:
    r"""The reference-only construction (paper Sec. 3, computed as in
    Sec. 5) on one target science exposure, in the order of the
    reference-only flow of Section 5: static-scene fit (R2, S5) -> native
    difference (R3) -> delivered difference (mode 1: W3, kernels from W1
    columns with xi_c inferred; mode 2: V = I) -> in mode 1, on request, the Sec. 6.2
    whitening check -> the photometry of Sec. 5.6 with the physical flux
    variance and the fitted-scene bias diagnostic through ``difference_bias`` -> on request the
    fitted-scene bias noise -> on request the
    Monte Carlo of Sec. 5.7 -> the optional bias-cap sweep (beyond the paper).  The
    adopted position is the target's catalogue position (the tile centre)
    unless ``x0_plane`` (or ``cfg.x0_plane`` / ``cfg.x0_sky``) is given.
    Products are written as each is complete; the summary is checkpointed
    at every step and closed at the end or at a failed step.  Returns the summary (also
    written), with the in-memory handles ``_model`` and
    ``_target_exposure``.

    Paper
    -----
    Sec. 5 (sec:computation), Matrix-Free Computation.
      references  the reference exposures a \in \mathcal A, with pixel values R_i,
                  i = 1..N_R                              Eq. 13 (eq:R-finite)
      target      the science exposure b, S_\ell                     Eq. 14 (eq:S)
      x0_plane    the adopted transient position \check\xv_{\star,b}
                                                          Eq. 15 (eq:joint-adopted-template)
      returns     the summary of the steps below (the products are written per step):
      fit         \widehat f_{\lambda,k} from the back-projected data (R2; S3, S5)
                  Eqs. 116 (eq:generic-regularized-fit), 118 (eq:static-refinement-workflow),
                  121 (eq:matfree-rhs), 122 (eq:solution-map-action)
      native_difference  D|_I (R3; an intermediate product), the difference at V = I
                  Eq. 39 (eq:rendered-scene-subtraction), Eq. 123 (eq:native-difference)
      delivered_difference  D^\bullet=\mathcal V^\bullet D|_I (W3), its kernels sampled from
                  W1 columns of \mathcal C     Eqs. 143 (eq:sampled-kernel),
                                               146 (eq:delivered-difference)
      whitening check  the columns of \mathscr E at a pixel sample (mode 1)
                                                          Eq. 157 (eq:wc-whitening-error)
      photometry  \omega^\bullet and \mathscr G^\bullet_b from the transformed triplet and the
                  photometric columns, the flux \widehat F_b and its variance by one action
                  of \Delta^\bullet (P5)   Eqs. 148 (eq:transformed-triplet),
                  149 (eq:photometric-columns), 150 (eq:local-weight),
                  152 (eq:computable-flux), 154 (eq:computable-flux-variance);
                  zeta  the S/N retention of Sec. 5.6, Eq. 155 (eq:computable-snr) over
                  Eq. 56 (eq:ideal-reference-snr) under V = \mathcal V^\bullet, as in
                  Eq. 57 (eq:snr-retention) / Eq. 102 (eq:joint-snr-retention);
                  information  1/Var of Eq. 154
      difference_bias  \mu^\bullet(\widehat f)=\mathcal V^\bullet B(\delta-P)\widehat f,
                  a fitted-scene diagnostic (beyond the paper; does not measure the true bias)
                  of Eq. 41 (eq:gls-residual-operator) and Eq. 42 (eq:difference-conditional-mean);
                  \delta-P in the closed form (\lambda H_\lambda^{-1})^{k+1} (k + 1 ridged
                  solves; avoids cancellation in Q(H\widehat f)-\widehat f of
                  Sec. 5.6 (sec:computable-photometry) at loose tolerances)
      bias rows   \mathscr B^\bullet_b(\widehat f)=\Re[(\omega^\bullet)^*\mu^\bullet(\widehat f)],
                  a fitted-scene diagnostic of Eq. 153 (eq:computable-flux-bias) (beyond the paper;
                  does not measure the true bias)
      variance_mc  the Monte Carlo variance map of D^\bullet and the flux variance of the
                  production weight                               Sec. 5.7 (sec:monte-carlo)
    Beyond the paper: the fitted scene \widehat f in place of f in the ``bias_fitted_scene`` rows
      and in ``difference_bias`` (a diagnostic; does not measure the true bias); the optional
      point-source residual sweep (`bias_cap`) and its local sample around the adopted position
      (`residual_local_sample`); mode 2 (V = I, `whitening.IdentityTransform`); the
      detection map and its complete-response scores (`undula.detection`),
      ``whitened_background_std``, the native statistics block and the reference residuals.
    """
    _check_workflow_observations(references, target)
    _show_banner_once()
    T0 = time.time()
    from .modes import ModeSet
    from .operators import reset_packed_monitor

    reset_packed_monitor()   # limit the global monitor to this run
    out = _start(cfg, out_dir, "reference-only")
    with out.step("workflow"):
        summary = out.summary
        with out.step("load"):
            _require_wcs_type(cfg)
            tile, _ = _tile(cfg, target.path)
            modes = ModeSet(L=cfg.L, cutoff=cfg.cutoff)
            plane_sr = (tile.plane_scale * np.pi / (180.0 * 3600.0)) ** 2
            cutout = cfg.L - 2 * cfg.cutout_margin
            logger.info('tile L=%d (%.2f"), scale %.5f"/px, PA %.3f; %d modes', cfg.L,
                        cfg.L * tile.plane_scale, tile.plane_scale, tile.position_angle,
                        modes.n_band)
            jobs = ([(target, tile, cutout, "science")]
                    + [(spec, tile, None, "reference") for spec in references])
            summary["steps"]["load"]["load_workers"] = _load_workers(
                cfg, len(jobs))
            loaded = _load_many(cfg, jobs)
            _, S, science, info_s = loaded[0]
            refs, infos = [], [info_s]
            for _, P, ref, info in loaded[1:]:
                refs.append(ref)
                infos.append(info)
            ny, nx = S.shape
            x_cat = np.array([cfg.L / 2.0, cfg.L / 2.0])
            if x0_plane is not None:
                x_adopted = np.asarray(x0_plane, float)
                pos_rec = dict(source="external", frame="plane", common=True,
                               plane=x_adopted.tolist())
            else:
                x_adopted, pos_rec = _adopted_positions(cfg, tile)
                if x_adopted is None:
                    x_adopted = x_cat
                    pos_rec = dict(source="catalogue", frame="sky", common=True,
                                   plane=x_cat.tolist(), sky=[cfg.ra, cfg.dec])
            if np.shape(x_adopted) != (2,):
                raise ValueError("the reference-only construction takes one adopted position, "
                                 f"got shape {np.shape(x_adopted)}")
            summary.update(
                target=info_s["file"],
                reference=[i["file"] for i in infos[1:]],
                exposures=infos,
                stamp_sums=_stamp_sum_check(infos),
                tile=dict(L=cfg.L, scale_arcsec=tile.plane_scale,
                          position_angle=tile.position_angle, cutoff=cfg.cutoff,
                          n_modes=int(modes.n_band), plane_unit_sr=plane_sr,
                          science_cutout=[ny, nx]))
        with out.step("header"):
            out.header = _header(S, tile, cfg, {"CONSTR": "reference-only"}, info_s)
        fitcfg = _fit_config(cfg)
        with out.step("fit"):
            t1 = time.time()
            model = fit_reference(modes, refs, fitcfg, xp=_xp(cfg))
            t_fit = time.time() - t1
        fitrec = _fit_record(model, t_fit, fitcfg, workflow_cfg=cfg)
        summary["fit"] = fitrec
        # merged into the record `step("fit")` opened (keeps its started_at and
        # finished_at; the measured fit time replaces the step's own clock)
        summary["steps"].setdefault("fit", {}).update(
            {k: fitrec[k] for k in ("seconds", "cg_seconds", "iterations",
                                    "true_residuals", "converged")}, status="complete")
        # the packed-route check first: it can refuse the fit, and the scene
        # sidecar is meant to stand on its own after later failures
        summary["packed_transforms"] = _packed_records(
            model, where="run_reference_only fit")
        out.save_scene(model, fitrec)
        with out.step("difference"):
            diff = subtract(model, science)
            valid = S.mask.reshape(ny, nx)
            ref_stats = []
            coeff = model.device_coefficients()
            for spec_info, r, op in zip(infos[1:], refs, model._normal.operators):
                rend = _host(op.apply(coeff)).real
                m = r.noise.mask
                chi = ((np.asarray(r.image) - rend)[m]
                       / np.sqrt(1.0 / r.noise.weights(r.geometry.nsamp)[m]))
                ref_stats.append(dict(file=spec_info["file"],
                                      chi_rms=float(np.sqrt(np.mean(chi**2)))))
            products, stats = _common_products_and_stats(cfg, diff, S, tile, valid, (ny, nx))
        summary.update(reference_residuals=ref_stats, native_difference=stats,
                       x0=dict(plane=np.asarray(x_adopted, float).tolist(),
                               catalog_plane=x_cat.tolist(), positions=pos_rec))
        for name, arr in products.items():
            out.put(name, arr)
        _put_reference_example(out, references, cfg)
        _flow_after_fit(cfg, model, diff, S, tile, valid, (ny, nx), x_adopted, out=out)
        summary["published_mag"] = cfg.published_mag
        summary["packed_transforms"] = _packed_records(
            model, diff, where="run_reference_only")
        _finish(out, model, T0)
        summary["_model"] = model  # in-memory handles, not written
        summary["_target_exposure"] = science
        return summary


# --------------------------------------------------------------------- joint
def run_joint(
    cfg: WorkflowConfig,
    references,
    sciences,
    target: ExposureSpec,
    out_dir,
) -> dict:
    r"""The joint construction (paper Sec. 4, computed as in Sec. 5)
    differencing ``target`` (one of ``sciences``): the adopted position(s)
    are INPUTS (``cfg.x0_plane`` or ``cfg.x0_sky``, one common position or
    one per science exposure, Eq. "joint-adopted-template") -> joint fit
    over every science exposure,
    profiling the adopted template triplet (R2, R4; S6) -> native
    difference (R3) -> the flow of `run_reference_only` from the delivered
    difference on (mode 1: kernels from C_J, on request the whitening check including
    the transient pixel; mode 2: V = I) -> the leverage score of Sec. 6.1
    -> the optional bias-cap sweep (beyond the paper).  Products are written as each is
    complete; the summary is checkpointed at every step and closed at the end or at a failed step.

    Paper
    -----
    Sec. 5 (sec:computation), Matrix-Free Computation.
      references  the reference exposures a \in \mathcal A, with pixel values R_i,
                  i = 1..N_R                              Eq. 13 (eq:R-finite)
      sciences    the science exposures of the fit, b over \mathcal B, each with its
                  adopted template triplet T_{\ell c}   Eq. 17 (eq:joint-tangent-columns),
                                                        Eq. 19 (eq:S-extended)
      target      the science exposure b being differenced   Eq. 19 (eq:S-extended)
      cfg.x0_plane / cfg.x0_sky  the adopted positions \check\xv_{\star,b}
                                                          Eq. 15 (eq:joint-adopted-template)
      returns     the summary of the steps below (the products are written per step):
      fit         \widehat f_{{\rm J},\lambda,k}, the triplet profiled out through the
                  weighting operator \mathcal M (R2, R4; S4, S6)
                  Eqs. 74 (eq:joint-deflated-precision), 82 (eq:joint-refinement),
                  116 (eq:generic-regularized-fit), 118 (eq:static-refinement-workflow),
                  121 (eq:matfree-rhs), 122 (eq:solution-map-action)
      native_difference  D_{\rm J}|_I (R3; an intermediate product), the joint difference at
                  V = I             Eq. 92 (eq:joint-difference), Eq. 123 (eq:native-difference)
      delivered_difference  D^\bullet_{\rm J}=\mathcal V^\bullet_{\rm J}D_{\rm J}|_I (W4), its
                  kernels sampled from W2 columns of \mathcal C_{\rm J}
                  Eqs. 143 (eq:sampled-kernel), 146 (eq:delivered-difference)
      whitening check  the columns of \mathscr E_{\rm J}, the transient pixel included
                  (mode 1)                                Eq. 157 (eq:wc-whitening-error)
      photometry  \omega^\bullet_{\rm J} and \mathscr G^\bullet_{{\rm J},b}, the flux and its
                  variance by one action of \Delta^\bullet_{\rm J} (P6)
                  Eqs. 148 (eq:transformed-triplet), 149 (eq:photometric-columns),
                  150 (eq:local-weight), 152 (eq:computable-flux),
                  154 (eq:computable-flux-variance);
                  zeta  the S/N retention of Sec. 5.6, Eq. 155 (eq:computable-snr) over
                  Eq. 56 (eq:ideal-reference-snr) under V = \mathcal V^\bullet_{\rm J}, as in
                  Eq. 57 (eq:snr-retention) / Eq. 102 (eq:joint-snr-retention);
                  information  1/Var of Eq. 154
      difference_bias  \mu^\bullet_{\rm J}(\widehat f)=\mathcal V^\bullet_{\rm J}B(\delta-P_{\rm J})
                  \widehat f, a fitted-scene diagnostic (beyond the paper; does not measure the
                  true bias) of Eq. 91 (eq:joint-residual-operator) and
                  Eq. 93 (eq:joint-difference-mean);
                  \delta-P_{\rm J} in the closed form (\lambda H_{{\rm J},\lambda}^{-1})^{k+1}
                  (avoids cancellation in Q_{\rm J}(H_{\rm J}\widehat f)-\widehat f of
                  Sec. 5.6 (sec:computable-photometry) at loose tolerances)
      bias rows   \mathscr B^\bullet_{{\rm J},b}(\widehat f), a fitted-scene diagnostic of
                  Eq. 153 (eq:computable-flux-bias) (beyond the paper; does not measure the true
                  bias)
      variance_mc  the Monte Carlo of Sec. 5.7 (sec:monte-carlo), each science draw used in
                  the fit and in the difference
      leverage    \mathscr L_b of the differenced exposure       Eq. 156 (eq:mc-leverage)
    Beyond the paper: the fitted scene \widehat f in place of f in the ``bias_fitted_scene`` rows
      and in ``difference_bias`` (a diagnostic; does not measure the true bias); the optional
      point-source residual sweep (`bias_cap`) and its local sample around the adopted position
      (`residual_local_sample`); mode 2 (V = I, `whitening.IdentityTransform`); the
      detection map and its complete-response scores (`undula.detection`),
      ``whitened_background_std``, the native statistics block and ``model_at_x0``.
    """
    target_index = _check_workflow_observations(references, target, sciences)
    _show_banner_once()
    T0 = time.time()
    from .modes import ModeSet
    from .operators import reset_packed_monitor

    reset_packed_monitor()   # limit the global monitor to this run
    out = _start(cfg, out_dir, "joint")
    with out.step("workflow"):
        summary = out.summary
        with out.step("load"):
            _require_wcs_type(cfg)
            tile, _ = _tile(cfg, target.path)
            modes = ModeSet(L=cfg.L, cutoff=cfg.cutoff)
            plane_sr = (tile.plane_scale * np.pi / (180.0 * 3600.0)) ** 2
            cutout = cfg.L - 2 * cfg.cutout_margin
            positions, pos_rec = _adopted_positions(cfg, tile, n_sci=len(sciences), required=True)
            jobs = ([(spec, tile, None, "reference") for spec in references]
                    + [(spec, tile, cutout if b == target_index else None,
                        "science") for b, spec in enumerate(sciences)])
            summary["steps"]["load"]["load_workers"] = _load_workers(
                cfg, len(jobs))
            loaded = _load_many(cfg, jobs)
            refs, infos = [], []
            for _, P, ref, info in loaded[:len(references)]:
                refs.append(ref)
                infos.append(info)
            sci_objs, sci_infos, S_target, target_obj, b_target = [], [], None, None, None
            target_info = None
            for b, (_, P, s, info) in enumerate(loaded[len(references):]):
                sci_objs.append(s)
                sci_infos.append(info)
                if b == target_index:
                    S_target, target_obj, b_target, target_info = P, s, b, info
            if S_target is None:
                raise ValueError("target must be one of the science exposures")
            ny, nx = S_target.shape
            summary.update(
                target=os.path.basename(target.path),
                reference=[i["file"] for i in infos],
                science=[i["file"] for i in sci_infos],
                exposures=infos + sci_infos,
                stamp_sums=_stamp_sum_check(infos + sci_infos),
                tile=dict(L=cfg.L, scale_arcsec=tile.plane_scale,
                          position_angle=tile.position_angle, cutoff=cfg.cutoff,
                          n_modes=int(modes.n_band), plane_unit_sr=plane_sr,
                          science_cutout=[ny, nx]))
        x_adopted = (np.asarray(positions, float) if np.ndim(positions) == 1
                     else np.asarray(positions, float)[b_target])
        with out.step("header"):
            out.header = _header(S_target, tile, cfg,
                                 {"CONSTR": "joint", "X0_X": float(x_adopted[0]),
                                  "X0_Y": float(x_adopted[1])}, target_info)
        fitcfg = _fit_config(cfg)
        with out.step("fit"):
            t1 = time.time()
            model = fit_joint(modes, refs, sci_objs, positions, fitcfg, xp=_xp(cfg))
            t_fit = time.time() - t1
        fitrec = _fit_record(model, t_fit, fitcfg, workflow_cfg=cfg,
                             n_reference=len(refs), n_science=len(sci_objs))
        summary["fit"] = fitrec
        # merged into the record `step("fit")` opened (keeps its started_at and
        # finished_at; the measured fit time replaces the step's own clock)
        summary["steps"].setdefault("fit", {}).update(
            {k: fitrec[k] for k in ("seconds", "cg_seconds", "iterations",
                                    "true_residuals", "converged")}, status="complete")
        # the packed-route check first: it can refuse the fit, and the scene
        # sidecar is meant to stand on its own after later failures
        summary["packed_transforms"] = _packed_records(
            model, where="run_joint fit")
        out.save_scene(model, fitrec)
        with out.step("difference"):
            diff = subtract(model, target_obj)
            valid = S_target.mask.reshape(ny, nx)
            products, stats = _common_products_and_stats(cfg, diff, S_target, tile, valid,
                                                         (ny, nx))
        member = getattr(diff, "weighted_science_exposure", None)
        x0_cat = np.array([cfg.L / 2.0, cfg.L / 2.0])
        summary.update(
            triplet_columns=(list(member.columns) if member is not None else None),
            x0=dict(plane=np.asarray(x_adopted, float).tolist(), catalog_plane=x0_cat.tolist(),
                    offset_from_catalog_mas=float(np.hypot(*(np.asarray(x_adopted) - x0_cat)))
                    * tile.plane_scale * 1000,
                    positions=pos_rec),
            native_difference=stats)
        for name, arr in products.items():
            out.put(name, arr)
        _put_reference_example(out, references, cfg)
        # the rendered static scene at the adopted position (a read-out of scene_model)
        with out.step("model_at_x0"):
            dist = _plane_distance(S_target, (ny, nx), tile, x_adopted)
            i0 = int(np.argmin(np.where(valid, dist, np.inf)))
            summary["model_at_x0"] = float(products["scene_model"].ravel()[i0])
        _flow_after_fit(cfg, model, diff, S_target, tile, valid, (ny, nx), x_adopted,
                        joint=True, out=out)
        summary["published_mag"] = cfg.published_mag
        summary["packed_transforms"] = _packed_records(
            model, diff, where="run_joint")
        _finish(out, model, T0)
        summary["_model"] = model  # in-memory handle, not written
        return summary


def __getattr__(name):
    if name == "probe_local_covariance":
        raise AttributeError(
            "undula.workflow.probe_local_covariance was renamed to "
            "undula.workflow.sample_window_kernels"
        )
    if name == "LocalCovariance":
        raise AttributeError(
            "undula.workflow.LocalCovariance was renamed to "
            "undula.workflow.WindowKernels"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
