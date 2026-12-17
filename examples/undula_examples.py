"""Helpers for UNDULA's example notebooks and for ``run_example.py``.

The four notebooks in this folder follow the paper's demonstrations; they call UNDULA's fit,
subtraction, whitening and photometry (Roman) or Level-2 workflow (JWST) directly, and use this
module for the data folders (``examples/data/<case>/``), the Roman array route
(`RomanArrays`, `prebuild_responses`), the JWST workflow inputs and parallel PSF-response
prebuilder (`workflow_inputs`, `parallel_psf_workflow`), the printout (`report`) and the figures.
``run_example.py`` runs a whole case from the command line with the same code (`main` below).

The JWST cases go through the Level-2 workflow (`undula.workflow`), which reads calibrated files.
The Roman cases build the exposures from arrays (`undula.ReferenceExposure`, `ScienceExposure`) and
call the fit, the subtraction, the whitening and the photometry one by one: the route for data that
does not come as JWST-style files.

``--backend cpu`` (the default) runs a case on a 128 x 128 tile with all its exposures, unless
``--size`` says otherwise; ``--backend gpu`` (an NVIDIA GPU with CUDA 12 and the ``gpu`` extra) runs
it at the paper's 512 x 512. A smaller tile is a slightly different measurement of the same
supernova (for the paper cases, within a few hundredths of its error), so only a run at the paper's
size is compared with the paper run's numbers. Nothing here imports numpy or UNDULA at import time,
so `setup_environment` can set the process environment first.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = ("roman_reference_only", "roman_joint", "jwst_reference_only", "jwst_joint")
CPU_SIZE = 128
AB_ZERO_POINT_JY = 3631.0


def ab_mag(flux_jy, error_jy):
    """AB magnitude and its 1-sigma error; None for a flux that is not positive."""
    if not flux_jy > 0:
        return None, None
    return -2.5 * math.log10(flux_jy / AB_ZERO_POINT_JY), 2.5 / math.log(10) * error_jy / flux_jy


class Case:
    """One example case: its data folder, its settings (``config.json``) and the paper run's
    numbers (``expected.json``)."""

    def __init__(self, name, data=None):
        self.name = name
        self.bundle = Path(data or HERE / "data") / name
        if not (self.bundle / "config.json").is_file():
            raise FileNotFoundError(f"no data for {name} in {self.bundle.parent}: see "
                                    "examples/README.md")
        self.config = json.loads((self.bundle / "config.json").read_text())
        path = self.bundle / "expected.json"
        self.expected = json.loads(path.read_text()) if path.is_file() else None
        self.paper_size = int(self.config["tile"]["L"] if self.config["route"] == "arrays"
                              else self.config["workflow"]["L"])

    def tile_size(self, backend, size=None):
        """The tile side: the paper's on the GPU, 128 on the CPU, unless ``size`` is given."""
        return int(size or (self.paper_size if backend == "gpu"
                            else min(CPU_SIZE, self.paper_size)))


def setup_environment(case):
    """Process settings, set before UNDULA is imported, each only where the user has not set it: one
    BLAS thread (UNDULA warns about threaded OpenBLAS); at most eight threads for UNDULA's CPU
    operator actions (``UNDULA_CPU_THREADS``); one OpenMP thread (``OMP_NUM_THREADS``), because the
    parallelism comes from Python worker threads (the PSF-response builds, the exposure loading and
    the operator actions, up to eight each) and an OpenMP library called inside each of them must
    not start eight threads of its own (every FINUFFT call passes its own thread count); and at
    most two concurrent GPU transforms (keeping GPU NUFFT plans within a 40 GB card, as in the
    paper). None of them changes a number."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("UNDULA_CPU_THREADS", "8")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for key, value in (case.config.get("environment") or {}).items():
        os.environ.setdefault(key, str(value))


# ------------------------------------------------------- the workflow route (JWST files)
def workflow_inputs(case, gpu, size, variance_map=False, leverage=True, whitening_check=False):
    """The `WorkflowConfig` and exposures of a JWST case: the paper run's own settings, the tile
    side ``size``, and the optional products (the Monte Carlo variance map of the delivered
    difference, the leverage score of a joint member, the whitening check)."""
    from undula.workflow import ExposureSpec, WorkflowConfig
    bundle, config = case.bundle, case.config

    def spec(entry):
        return ExposureSpec(
            path=str(bundle / entry["path"]), epsf_grid=str(bundle / entry["epsf_grid"]),
            wcs_epsf_grid=str(bundle / entry["wcs_epsf_grid"]),
            transient_epsf_grid=(str(bundle / entry["transient_epsf_grid"])
                                 if entry.get("transient_epsf_grid") else None),
            source_field_bounds=entry["source_field_bounds"], label=entry["label"])

    values = dict(config["workflow"], gpu=gpu)
    if not gpu:
        from undula.response import build_thread_count

        load_workers = int(values.get("load_workers", WorkflowConfig.load_workers) or 1)
        values["load_workers"] = max(1, min(load_workers, build_thread_count()))
    if size != values["L"]:
        values.update(L=size, window=min(values["window"], size),
                      window_min=min(values["window_min"], size))
    omitted = {"delivered_difference_variance_mc", "difference_bias"}
    products = [p for p in values["products"] if p not in omitted]
    if variance_map:
        products.append("delivered_difference_variance_mc")
    values.update(products=products, leverage_n_mc=16 if leverage else 0,
                  fitted_scene_bias_noise=False, whitening_check=bool(whitening_check))
    cfg = WorkflowConfig(**values)
    references = [spec(e) for e in config["references"]]
    sciences = [spec(e) for e in config["sciences"]]
    return cfg, references, sciences, spec(config["target"])


def _array_digest(arr):
    import hashlib

    import numpy as np
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _available_cpus():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _response_workers(gpu, n_jobs, cap=8):
    """Worker count for parallel ``transfer.expansion(...)`` builds.

    Each node transform runs on one thread: through cuFINUFFT on GPU, while host threads assemble
    samples, and on CPU as a one-thread FINUFFT call (``undula.nufft.type1_sum``). Up to ``cap``
    workers, at most one per CPU available to this process, therefore keep the active threads
    within those CPUs on either device. Since 0.7.4 a build runs its own nodes on threads and
    UNDULA admits one build at a time on the CPU and two on a GPU
    (`undula.response.BUILDS_AT_ONCE`), so the workers beyond that wait for their turn and the
    peak memory no longer grows with their number: on an 8-core machine the CPU examples peak at
    about 3.2 to 4.1 GB (down from 4 to 6 GB in 0.7.3).
    """
    from undula.response import build_thread_count

    return max(1, min(int(cap), _available_cpus(), build_thread_count(), int(n_jobs)))


class parallel_psf_workflow:
    """Run UNDULA's Level-2 workflow with parallel PSF-response prebuilding, in-memory STPSF node
    deduplication, and scoped Astropy warning suppression.

    1. Deduplicates raw PSF-grid reads and per-node ``prepare_stpsf_overdist`` across exposures
       that share the same detector/filter PSF file, and prebuilds all exposures'
       ``transfer.expansion(...)`` on worker threads before the fit constructs
       ``ResponseOperator`` serially.
    2. Temporarily disables Astropy's thread-unsafe ``sys.modules`` warnings logger and silences
       routine ``FITSFixedWarning`` / ``VerifyWarning`` / ``pysiaf`` PRD chatter inside the block.
    Changes run time only, never a number."""

    _last_timings = None

    def __init__(self):
        self.prep_seconds = 0.0
        self.response_seconds = 0.0

    def __enter__(self):
        import contextlib
        import importlib
        import io
        import warnings
        from concurrent.futures import Future, ThreadPoolExecutor
        from contextlib import nullcontext
        from threading import RLock

        if "pysiaf" not in sys.modules:
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                try:
                    import pysiaf  # noqa: F401
                except Exception:
                    pass
        import numpy as np
        from astropy import log
        from astropy.io.fits.verify import VerifyWarning
        from astropy.wcs import FITSFixedWarning

        import undula.io as io_mod
        import undula.io.level2 as level2_mod
        import undula.io.stpsf as stpsf_mod
        import undula.workflow as wf_mod
        from undula.modes import ModeSet

        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            try:
                stpsf_mod._siaf("NIRCam")
            except Exception:
                pass

        self._catch_warnings = warnings.catch_warnings()
        self._catch_warnings.__enter__()
        warnings.filterwarnings("ignore", category=FITSFixedWarning)
        warnings.filterwarnings("ignore", category=VerifyWarning)
        self._log = log
        self._restore = (log.warnings_logging_enabled()
                         and warnings.showwarning == log._showwarning)
        if self._restore:
            log.disable_warnings_logging()

        self.prep_seconds = 0.0
        self.response_seconds = 0.0
        parallel_psf_workflow._last_timings = None
        lock = RLock()
        raw_grids: dict = {}
        prep_stamps: dict = {}

        orig_read = level2_mod.read_epsf_grid
        grid_mod = importlib.import_module(orig_read.__module__)
        orig_prepare = stpsf_mod.prepare_stpsf_overdist
        orig_io_prepare = getattr(io_mod, "prepare_stpsf_overdist", None)
        orig_load_many = wf_mod._load_many
        self._patched = (level2_mod, grid_mod, orig_read, stpsf_mod, io_mod,
                         orig_prepare, orig_io_prepare, wf_mod, orig_load_many)

        def cached_read_grid(source, *, extname=None, oversample=None):
            if not isinstance(source, (str, Path)):
                return orig_read(source, extname=extname, oversample=oversample)
            key = (str(Path(source).resolve()), extname, oversample)
            with lock:
                fut = raw_grids.get(key)
                owner = fut is None
                if owner:
                    fut = Future()
                    raw_grids[key] = fut
            if owner:
                try:
                    grid = orig_read(source, extname=extname, oversample=oversample)
                    grid.stamps.setflags(write=False)
                    fut.set_result(grid)
                except BaseException as exc:
                    fut.set_exception(exc)
                    with lock:
                        raw_grids.pop(key, None)
                    raise
            return fut.result()

        def cached_prepare_overdist(stamp, header, *, aperture=None, wcs_position_type=None,
                                    gaussian_window_r50=None, Omega_geo=None):
            if (
                aperture is not None
                or wcs_position_type is not None
                or gaussian_window_r50 is not None
                or Omega_geo is not None
            ):
                return orig_prepare(
                    stamp, header, aperture=aperture, wcs_position_type=wcs_position_type,
                    gaussian_window_r50=gaussian_window_r50, Omega_geo=Omega_geo,
                )
            hdr_key = json.dumps(dict(header), sort_keys=True, separators=(",", ":"), default=str)
            key = (_array_digest(np.asarray(stamp, float)), hdr_key)
            with lock:
                fut = prep_stamps.get(key)
                owner = fut is None
                if owner:
                    fut = Future()
                    prep_stamps[key] = fut
            if owner:
                try:
                    prepared = orig_prepare(stamp, header)
                    prepared.stamp.setflags(write=False)
                    fut.set_result(prepared)
                except BaseException as exc:
                    fut.set_exception(exc)
                    with lock:
                        prep_stamps.pop(key, None)
                    raise
            return fut.result()

        def load_many_and_prebuild(cfg, jobs):
            t_p0 = time.perf_counter()
            loaded = orig_load_many(cfg, jobs)
            self.prep_seconds += time.perf_counter() - t_p0
            modes = ModeSet(L=cfg.L, cutoff=cfg.cutoff)
            band_flat = modes.band.ravel()
            seen = set()
            build_jobs = []
            for _, _, obj, _ in loaded:
                exp_lock = RLock()
                for tr in (getattr(obj, "transfer", None),
                           getattr(obj, "transient_transfer", None)):
                    if (
                        tr is not None
                        and id(tr) not in seen
                        and hasattr(tr, "expansion")
                        and getattr(tr, "_model", None) is not None
                    ):
                        seen.add(id(tr))
                        build_jobs.append((tr, obj.geometry, exp_lock))
            if build_jobs:
                t_r0 = time.perf_counter()
                cap = wf_mod._load_workers(cfg, len(build_jobs))
                workers = _response_workers(bool(cfg.gpu), len(build_jobs), cap=cap)
                xp = wf_mod._xp(cfg)
                device = None if xp is np else xp.cuda.runtime.getDevice()

                def build(item):
                    tr, geom, exp_lock = item
                    scope = nullcontext() if device is None else xp.cuda.Device(device)
                    with scope, exp_lock:
                        tr.expansion(modes.L, modes.freqs_flat, geom, band=band_flat)

                if workers > 1:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        list(pool.map(build, build_jobs))
                else:
                    for item in build_jobs:
                        build(item)
                self.response_seconds += time.perf_counter() - t_r0
            parallel_psf_workflow._last_timings = (self.prep_seconds, self.response_seconds)
            return loaded

        level2_mod.read_epsf_grid = cached_read_grid
        if getattr(grid_mod, "read_epsf_grid", None) is orig_read:
            grid_mod.read_epsf_grid = cached_read_grid
        stpsf_mod.prepare_stpsf_overdist = cached_prepare_overdist
        if orig_io_prepare is orig_prepare:
            io_mod.prepare_stpsf_overdist = cached_prepare_overdist
        wf_mod._load_many = load_many_and_prebuild
        return self

    def __exit__(self, *exc):
        (level2_mod, grid_mod, orig_read, stpsf_mod, io_mod,
         orig_prepare, orig_io_prepare, wf_mod, orig_load_many) = self._patched
        wf_mod._load_many = orig_load_many
        stpsf_mod.prepare_stpsf_overdist = orig_prepare
        if orig_io_prepare is orig_prepare:
            io_mod.prepare_stpsf_overdist = orig_io_prepare
        level2_mod.read_epsf_grid = orig_read
        grid_mod.read_epsf_grid = orig_read
        if self._restore:
            self._log.enable_warnings_logging()
        self._catch_warnings.__exit__(*exc)
        return False


def workflow_stage_seconds(summary, pw=None):
    """Per-stage wall-clock breakdown from ``summary['steps']``: ``prep`` (file reading,
    placement, WCS offset measurement and effective-PSF preparation, outside Paper Figure 6's
    clock), ``responses`` (parallel PSF-response compilation), ``load_responses``
    (``prep + responses``), ``fit`` (operator initialization, CG scene fit and subtraction),
    ``whitening``, ``photometry``, ``core`` (``fit + whitening + photometry``), plus optional
    ``leverage`` and ``mc_map``."""
    steps = summary.get("steps") or {}
    cfg = summary.get("config") or {}

    def sec(name):
        return float((steps.get(name) or {}).get("seconds") or 0.0)
    load_resp = sec("load")
    fit_s = sec("fit") + sec("difference")
    whiten_s = sec("whitening") + sec("delivered_difference")
    phot_s = sec("photometry")
    out = dict(
        load_responses=load_resp,
        fit=fit_s,
        whitening=whiten_s,
        photometry=phot_s,
        core=fit_s + whiten_s + phot_s,
    )
    timings = (
        (pw.prep_seconds, pw.response_seconds)
        if pw is not None
        else parallel_psf_workflow._last_timings
    )
    if timings is not None and 0.0 <= float(timings[1]) <= load_resp + 1.0:
        resp_s = min(float(timings[1]), load_resp)
        out["prep"] = max(0.0, load_resp - resp_s)
        out["responses"] = resp_s
    if int(cfg.get("leverage_n_mc") or 0) > 0 and (steps.get("leverage") or {}).get("seconds"):
        out["leverage"] = sec("leverage")
    mc_raw = (steps.get("monte_carlo") or {}).get("seconds")
    if mc_raw is not None and "delivered_difference_variance_mc" in (cfg.get("products") or ()):
        out["mc_map"] = float(mc_raw)
    return out


def workflow_images(out):
    """The 2-D products a workflow run wrote (FITS, NaN where nothing is delivered) and the WCS of
    the science cutout."""
    import warnings

    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning
    images = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        for path in sorted(Path(out).glob("*.fits")):
            with fits.open(path) as h:
                data = h[0].data if h[0].data is not None else h[1].data
                header = h[0].header if h[0].data is not None else h[1].header
                if data is not None and np.ndim(data) == 3 and np.shape(data)[0] == 1:
                    data = data[0]                 # one plane per adopted position (one position)
                if data is not None and np.ndim(data) == 2:
                    images[path.stem] = np.asarray(data, float)
                    if path.stem == "delivered_difference":
                        images["_wcs"] = WCS(header)
    return images


def workflow_reference_box(case, size):
    """Square cutout of side ``size`` around the tile centre on the first reference exposure's own
    native detector grid, its WCS, and the YYYY-MM-DD dates of the reference and science files."""
    import warnings

    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning

    from undula.io.level2 import mask_from_dq

    wf = case.config["workflow"]
    ref_path = case.bundle / case.config["references"][0]["path"]
    sci_path = case.bundle / case.config["target"]["path"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        with fits.open(sci_path, memmap=False) as hs:
            sci_date = str(hs[0].header.get("DATE-BEG") or hs[0].header.get("DATE-OBS") or "")[:10]
        with fits.open(ref_path, memmap=False) as hr:
            ref_date = str(hr[0].header.get("DATE-BEG") or hr[0].header.get("DATE-OBS") or "")[:10]
            sci_hdr = hr["SCI"].header.copy()
            w = WCS(sci_hdr)
            raw = np.asarray(hr["SCI"].data, float)
            if "DQ" in hr:
                bad = mask_from_dq(hr["DQ"].data, wf["dq_flags"])
                raw = np.where(bad, np.nan, raw)
            x, y = sky_to_pixel(w, wf["ra"], wf["dec"])
            S = int(size)
            x0, y0 = int(round(x)) - S // 2, int(round(y)) - S // 2
            ny, nx = raw.shape
            box = np.full((S, S), np.nan, float)
            sx0, sx1 = max(x0, 0), min(x0 + S, nx)
            sy0, sy1 = max(y0, 0), min(y0 + S, ny)
            if sx1 > sx0 and sy1 > sy0:
                box[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = raw[sy0:sy1, sx0:sx1]
            if "CRPIX1" in sci_hdr:
                sci_hdr["CRPIX1"] = float(sci_hdr["CRPIX1"]) - x0
            if "CRPIX2" in sci_hdr:
                sci_hdr["CRPIX2"] = float(sci_hdr["CRPIX2"]) - y0
            w_box = WCS(sci_hdr)
            w_box.array_shape = (S, S)
    return box, w_box, ref_date, sci_date


def workflow_psf_filtered_diff(case, out, images, size, coverage_min=0.95):
    """Matched-filter correlation <V R_Delta, D_dot> = <R_Delta, V^H D_dot> of the delivered
    whitened difference with the whitened local science PSF (paper Figure 5)."""
    import contextlib
    import io
    import warnings

    import numpy as np
    from astropy.io import fits
    from astropy.wcs import FITSFixedWarning
    from scipy.fft import fft2, ifft2
    from scipy.interpolate import RegularGridInterpolator

    if "pysiaf" not in sys.modules:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                import pysiaf  # noqa: F401
            except Exception:
                pass
    from undula._workflow.loading import _adopted_positions, _load, _tile
    from undula._workflow.stages import load_whitening_kernels

    delivered = np.asarray(images["delivered_difference"], float)
    valid = np.isfinite(delivered)
    ny, nx = delivered.shape
    V = load_whitening_kernels(Path(out) / "whitening_kernels.npz")
    vh = np.asarray(V.adjoint(np.where(valid, delivered, 0.0).ravel()), float).reshape(ny, nx)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        cfg, _, _, target_spec = workflow_inputs(case, False, int(size))
        tile, _ = _tile(cfg, target_spec.path)
        _, placed, sci_obj, _ = _load(cfg, target_spec, tile, int(size), "science")
        tr = sci_obj.transient_transfer or sci_obj.transfer
        pos = _adopted_positions(cfg, tile, required=True)[0]
        u = np.asarray(sci_obj.geometry.mapping.inverse(pos[None, :]), float)[0]
        deltas, values, cell_area = tr.epsf_samples(u)
        weights = np.asarray(values, float) * float(cell_area)
        with fits.open(target_spec.path, memmap=False) as h:
            if "AREA" in h and h["AREA"].data is not None:
                area = np.asarray(h["AREA"].data, float)
                sci_hdr = h["SCI"].header if "SCI" in h else h[0].header
                ox = float(h[0].header.get("SUBSTRT1") or sci_hdr.get("SUBSTRT1") or 1) - 1.0
                oy = float(h[0].header.get("SUBSTRT2") or sci_hdr.get("SUBSTRT2") or 1) - 1.0
                ay, ax_c = np.arange(area.shape[0]), np.arange(area.shape[1])
                interp = RegularGridInterpolator(
                    (ay, ax_c), area, bounds_error=False, fill_value=float(np.nanmedian(area))
                )
                sample_yx = np.column_stack([u[1] - oy + deltas[:, 1], u[0] - ox + deltas[:, 0]])
                weights = weights / interp(sample_yx)

    fft_shape = (2 * ny + 1, 2 * nx + 1)
    fy = np.fft.fftfreq(fft_shape[0])
    fx = np.fft.fftfreq(fft_shape[1])
    ux, ix_inv = np.unique(np.round(deltas[:, 0], 12), return_inverse=True)
    uy, iy_inv = np.unique(np.round(deltas[:, 1], 12), return_inverse=True)
    grid = np.zeros((len(uy), len(ux)), float)
    np.add.at(grid, (iy_inv, ix_inv), weights)
    optical = (np.exp(-2j * np.pi * np.outer(fy, uy)) @ grid) @ np.exp(
        -2j * np.pi * np.outer(fx, ux)
    ).T
    otf = optical / float(optical[0, 0].real)

    def correlate(img, trans):
        return ifft2(fft2(img, s=trans.shape) * trans.conj()).real[:ny, :nx]

    energy = ifft2(otf).real ** 2
    coverage = correlate(valid.astype(float), fft2(energy)) / energy.sum()
    return np.where(valid & (coverage >= float(coverage_min)), correlate(vh, otf), np.nan)


def run_workflow(bundle, config, gpu, size, out):
    from undula.workflow import run_joint, run_reference_only
    case = Case(Path(bundle).name, Path(bundle).parent)
    cfg, references, sciences, target = workflow_inputs(case, gpu, size, leverage=False)
    with parallel_psf_workflow() as pw:
        if config["construction"] == "joint":
            summary = run_joint(cfg, references, sciences, target, str(out))
        else:
            summary = run_reference_only(cfg, references, target, str(out))
    x0 = summary["photometry"]["x0"]
    return dict(flux_jy=x0["flux_jy"], flux_error_jy=x0["fluxerr_jy"], snr=x0["snr"],
                retention=x0["zeta"], position_plane=summary["x0"]["plane"],
                fit_converged=bool(summary["fit"]["converged"]), tile_size=cfg.L,
                seconds=summary.get("total_seconds"),
                stage_seconds=workflow_stage_seconds(summary, pw))


# ------------------------------------------------------- the array route (Roman arrays)
class RomanArrays:
    """The exposures of a Roman bundle on one north-up tile, built as the paper's Roman demo builds
    them: references through the pixels that land on the tile, the differenced science exposure as
    a square box on its own grid, every PSF from the raw WFI grid through UNDULA's WFI recipe."""

    def __init__(self, bundle, config, gpu, size):
        from threading import RLock

        import galsim  # noqa: F401
        import numpy as np

        import undula
        from undula.io.adapters import TileDefinition
        self.np, self.undula = np, undula
        self.bundle, self.config, self.gpu = bundle, config, gpu
        data = np.load(bundle / config["exposures"], allow_pickle=False)
        self.epochs = [int(e) for e in data["epochs"]]
        self.row = {e: i for i, e in enumerate(self.epochs)}
        self.images, self.variances = data["images"], data["variances"]
        self.physical_variances, self.masks = data["physical_variances"], data["masks"]
        self.headers, self.det_offset = [str(h) for h in data["headers"]], data["det_offset"]
        self.noiseless_images = (data["noiseless_images"]
                                 if "noiseless_images" in data.files else None)
        self.noiseless_transient = (data["noiseless_transient"]
                                    if "noiseless_transient" in data.files else None)
        self.has_noiseless = self.noiseless_images is not None
        self.shape = self.images.shape[1:]
        tile = config["tile"]
        self.L = int(size)
        self.box = min(int(config["science_box"]), self.L)
        self.tile = TileDefinition(float(tile["ra"]), float(tile["dec"]),
                                   float(tile["pixel_scale"]), self.L, 0.0)
        self.modes = undula.ModeSet(L=self.L, cutoff=float(tile["cutoff"]))
        self.grids = {}
        self._roman_nodes = {}
        self._roman_lock = RLock()
        self._transfer_lock = RLock()
        self.response_seconds = 0.0

    def wcs(self, k):
        from astropy.io import fits
        from astropy.wcs import WCS
        w = WCS(fits.Header.fromstring(self.headers[self.row[k]], sep="\n"))
        w.array_shape = self.shape
        return w

    def reference_box_image(self, k):
        """Square box of side `self.box` around the tile centre on reference k's own grid."""
        np = self.np
        sl, wsub, _ = self.science_box(k)
        i = self.row[k]
        m = np.asarray(self.masks[i], bool)[sl]
        return np.where(m, np.asarray(self.images[i][sl], float), np.nan), wsub

    def reference_noiseless(self, k, reuse=None):
        """Noise-free twin of reference exposure k, reusing geometry, noise and PSF transfer."""
        if self.noiseless_images is None:
            raise ValueError("this bundle does not contain noiseless_images")
        np, undula = self.np, self.undula
        _, idx = self.on_tile(k)
        i = self.row[k]
        m = np.asarray(self.masks[i], bool).ravel()[idx]
        vals = np.where(m, self.noiseless_images[i].ravel()[idx], 0.0)
        if reuse is not None:
            return undula.ReferenceExposure(
                vals, reuse.geometry, reuse.transfer, reuse.noise,
                physical_noise=reuse.physical_noise)
        geometry, _ = self.on_tile(k)
        return undula.ReferenceExposure(
            vals, geometry,
            self.transfer(k, self.config["psf"]["static"], geometry),
            self._noise(k, self.variances[i].ravel()[idx], m),
            physical_noise=self._noise(k, self.physical_variances[i].ravel()[idx], m))

    def science_noiseless(self, k, reuse=None):
        """Noise-free twin of the differenced science exposure k, reusing geometry and transfers."""
        if self.noiseless_images is None:
            raise ValueError("this bundle does not contain noiseless_images")
        np, undula = self.np, self.undula
        geometry, m, sl, (x0, y0) = self.science_geometry(k)
        S, i = self.box, self.row[k]
        vals = np.where(m.reshape(S, S), self.noiseless_images[i][sl], 0.0)
        if reuse is not None:
            return undula.ScienceExposure(
                vals, reuse.geometry, reuse.transfer, reuse.noise,
                transient_transfer=reuse.transient_transfer,
                physical_noise=reuse.physical_noise)
        psf = self.config["psf"]
        return undula.ScienceExposure(
            vals, geometry,
            self.transfer(k, psf["static"], geometry, sub=(x0, y0)),
            self._noise(k, self.variances[i][sl].ravel(), m),
            transient_transfer=self.transfer(k, psf["transient"][str(k)], geometry, sub=(x0, y0)),
            physical_noise=self._noise(k, self.physical_variances[i][sl].ravel(), m))

    def science_on_tile_noiseless(self, k, reuse=None):
        """Noise-free twin of an on-tile joint science exposure k, reusing transfers."""
        if self.noiseless_images is None:
            raise ValueError("this bundle does not contain noiseless_images")
        np, undula = self.np, self.undula
        _, idx = self.on_tile(k)
        i = self.row[k]
        m = np.asarray(self.masks[i], bool).ravel()[idx]
        vals = np.where(m, self.noiseless_images[i].ravel()[idx], 0.0)
        if reuse is not None:
            return undula.ScienceExposure(
                vals, reuse.geometry, reuse.transfer, reuse.noise,
                transient_transfer=reuse.transient_transfer,
                physical_noise=reuse.physical_noise)
        geometry, _ = self.on_tile(k)
        psf = self.config["psf"]
        return undula.ScienceExposure(
            vals, geometry,
            self.transfer(k, psf["static"], geometry),
            self._noise(k, self.variances[i].ravel()[idx], m),
            transient_transfer=self.transfer(k, psf["transient"][str(k)], geometry),
            physical_noise=self._noise(k, self.physical_variances[i].ravel()[idx], m))

    def noiseless_transient_box(self, k=None):
        """Noise-free injected transient on the differenced science box of the target exposure."""
        if self.noiseless_transient is None:
            return None
        target = int(self.config["target"])
        k = target if k is None else int(k)
        if k != target:
            raise ValueError(
                f"noiseless_transient is stored only for target exposure {target}, got {k}"
            )
        sl, _, _ = self.science_box(k)
        return self.np.asarray(self.noiseless_transient[sl], float)

    @staticmethod
    def _sky(ra, dec):
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        return SkyCoord(float(ra) * u.deg, float(dec) * u.deg)

    def plane_xy(self, ra, dec):
        x, y = self.tile.plane_wcs().world_to_pixel(self._sky(ra, dec))
        return self.np.array([float(x), float(y)])

    def grid(self, name):
        from undula.io.level2 import read_epsf_grid
        with self._roman_lock:
            if name not in self.grids:
                g = read_epsf_grid(str(self.bundle / name))
                g.stamps.setflags(write=False)
                self.grids[name] = g
            return self.grids[name]

    def _prepare_roman_grid_cached(self, stamps, grid_x, grid_y, header, *,
                                   diffusion=None, coupling=None):
        from concurrent.futures import Future, ThreadPoolExecutor

        import undula.io.stpsf_roman as stpsf_roman_mod
        from undula.io.stpsf_roman import _NODE_ONLY_KEYS
        np = self.np
        orig_grid = (getattr(self, "_orig_roman_grid", None)
                     or stpsf_roman_mod.prepare_stpsf_roman_grid)
        orig_node = stpsf_roman_mod.prepare_stpsf_roman
        a = np.asarray(stamps, float)
        gx, gy = np.asarray(grid_x, float), np.asarray(grid_y, float)
        if coupling is not None or a.ndim != 4 or a.shape[:2] != (len(gy), len(gx)):
            return orig_grid(stamps, grid_x, grid_y, header, diffusion=diffusion, coupling=coupling)
        shared = {k: v for k, v in dict(header).items() if str(k).upper() not in _NODE_ONLY_KEYS}
        shared_key = json.dumps(shared, sort_keys=True, separators=(",", ":"), default=str)
        diff_key = json.dumps(diffusion, sort_keys=True, separators=(",", ":"), default=str)
        futs = {}
        todo = []
        for iy, y in enumerate(gy):
            for ix, x in enumerate(gx):
                key = (_array_digest(a[iy, ix]), float(x), float(y), shared_key, diff_key)
                hd = dict(shared)
                hd.update(DET_X=float(x), DET_Y=float(y), EXTNAME="OVERSAMP")
                with self._roman_lock:
                    fut = self._roman_nodes.get(key)
                    owner = fut is None
                    if owner:
                        fut = Future()
                        self._roman_nodes[key] = fut
                futs[float(x), float(y)] = fut
                if owner:
                    todo.append((key, fut, a[iy, ix], hd))

        def run_one(item):
            key, fut, st, hd = item
            try:
                prep = orig_node(st, hd, diffusion=diffusion, coupling=None)
                prep.stamp.setflags(write=False)
                fut.set_result(prep)
            except BaseException as exc:
                fut.set_exception(exc)
                with self._roman_lock:
                    if self._roman_nodes.get(key) is fut:
                        self._roman_nodes.pop(key, None)
                raise

        try:
            if len(todo) > 1:
                workers = (_response_workers(False, len(todo), cap=8)
                           if not self.gpu else min(8, _available_cpus(), len(todo)))
                if workers > 1:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        list(pool.map(run_one, todo))
                else:
                    for item in todo:
                        run_one(item)
            elif len(todo) == 1:
                run_one(todo[0])
        except BaseException as exc:
            with self._roman_lock:
                for key, fut, _, _ in todo:
                    if not fut.done():
                        fut.set_exception(exc)
                        if self._roman_nodes.get(key) is fut:
                            self._roman_nodes.pop(key, None)
            raise

        def lookup_node(st, hd, *, diffusion=None, coupling=None, **kw):
            fut = None if kw or coupling is not None else futs.get((float(hd["DET_X"]),
                                                                    float(hd["DET_Y"])))
            if fut is not None:
                return fut.result()
            return orig_node(st, hd, diffusion=diffusion, coupling=coupling, **kw)

        stpsf_roman_mod.prepare_stpsf_roman = lookup_node
        try:
            return orig_grid(stamps, grid_x, grid_y, header, diffusion=diffusion, coupling=coupling)
        finally:
            stpsf_roman_mod.prepare_stpsf_roman = orig_node

    def transfer(self, k, name, geometry, sub=None):
        import undula.io.stpsf_roman as stpsf_roman_mod
        from undula.io.level2 import epsf_transfer_from_grid
        psf = self.config["psf"]
        ox, oy = (float(v) for v in self.det_offset[self.row[k]])
        if sub is not None:
            ox, oy = ox + sub[0], oy + sub[1]
        with self._transfer_lock:
            orig = stpsf_roman_mod.prepare_stpsf_roman_grid
            self._orig_roman_grid = orig
            stpsf_roman_mod.prepare_stpsf_roman_grid = self._prepare_roman_grid_cached
            try:
                tr, _ = epsf_transfer_from_grid(
                    self.grid(name), geometry, charge_diffusion=psf["charge_diffusion"],
                    detector_offset=(ox, oy), extrapolation="nearest",
                    source_field_bounds=psf["source_field_bounds"], rank=int(psf["rank"]),
                    tol=float(psf["tol"]), build_grid=int(psf["build_grid"]))
            finally:
                stpsf_roman_mod.prepare_stpsf_roman_grid = orig
                self._orig_roman_grid = None
        tr.nufft_device = "gpu" if self.gpu else "cpu"
        return tr

    def _noise(self, k, values, mask):
        np, undula = self.np, self.undula
        return undula.DiagonalNoise(np.where(mask, values, 1.0), mask=mask)

    def on_tile(self, k):
        """Geometry and flat indices of the pixels of exposure k that land on the tile."""
        from undula.io.adapters import wcs_geometry
        geometry, idx = wcs_geometry(self.wcs(k), self.tile, self.shape,
                                     wcs_position_type="chief-ray")
        valid = self.np.asarray(self.masks[self.row[k]], bool).ravel()[idx]
        return geometry.with_receiver_mask(valid), idx

    def reference(self, k):
        np, undula = self.np, self.undula
        geometry, idx = self.on_tile(k)
        i = self.row[k]
        m = np.asarray(self.masks[i], bool).ravel()[idx]
        return undula.ReferenceExposure(
            np.where(m, self.images[i].ravel()[idx], 0.0), geometry,
            self.transfer(k, self.config["psf"]["static"], geometry),
            self._noise(k, self.variances[i].ravel()[idx], m),
            physical_noise=self._noise(k, self.physical_variances[i].ravel()[idx], m))

    def science_box(self, k):
        """The square box of side `self.box` around the tile centre on exposure k's own grid."""
        S = self.box
        x, y = self.wcs(k).world_to_pixel(self._sky(self.config["tile"]["ra"],
                                                    self.config["tile"]["dec"]))
        x0, y0 = int(round(float(x))) - S // 2, int(round(float(y))) - S // 2
        ny, nx = self.shape
        if not (0 <= x0 and x0 + S <= nx and 0 <= y0 and y0 + S <= ny):
            raise ValueError(f"exposure {k}: a {S}-pixel box does not fit around the tile centre")
        sl = (slice(y0, y0 + S), slice(x0, x0 + S))
        wsub = self.wcs(k)[sl]
        wsub.array_shape = (S, S)
        return sl, wsub, (x0, y0)

    def science_geometry(self, k):
        """Geometry, valid pixels and box of the differenced science exposure k."""
        from undula.io.adapters import wcs_rectangle_geometry
        sl, wsub, origin = self.science_box(k)
        S = self.box
        geometry, inside = wcs_rectangle_geometry(wsub, self.tile, (S, S),
                                                  wcs_position_type="chief-ray")
        m = inside & self.np.asarray(self.masks[self.row[k]], bool)[sl].ravel()
        return geometry.with_receiver_mask(m), m, sl, origin

    def science(self, k):
        np, undula = self.np, self.undula
        geometry, m, sl, (x0, y0) = self.science_geometry(k)
        S, i = self.box, self.row[k]
        psf = self.config["psf"]
        return undula.ScienceExposure(
            np.where(m.reshape(S, S), self.images[i][sl], 0.0), geometry,
            self.transfer(k, psf["static"], geometry, sub=(x0, y0)),
            self._noise(k, self.variances[i][sl].ravel(), m),
            transient_transfer=self.transfer(k, psf["transient"][str(k)], geometry, sub=(x0, y0)),
            physical_noise=self._noise(k, self.physical_variances[i][sl].ravel(), m))

    def science_on_tile(self, k):
        """A science exposure that joins the joint fit through its on-tile pixels only."""
        np, undula = self.np, self.undula
        geometry, idx = self.on_tile(k)
        i = self.row[k]
        m = np.asarray(self.masks[i], bool).ravel()[idx]
        psf = self.config["psf"]
        return undula.ScienceExposure(
            np.where(m, self.images[i].ravel()[idx], 0.0), geometry,
            self.transfer(k, psf["static"], geometry),
            self._noise(k, self.variances[i].ravel()[idx], m),
            transient_transfer=self.transfer(k, psf["transient"][str(k)], geometry),
            physical_noise=self._noise(k, self.physical_variances[i].ravel()[idx], m))


def prebuild_responses(A, exposures, xp, workers=None):
    """Build every exposure's PSF responses on worker threads before the fit asks for them, as
    the paper's Roman pipeline does; each response is kept by its transfer, so the fit reuses it.
    One lock per exposure: its static and transient families share one WCS, whose evaluation is
    not thread-safe. Changes the run time, not a number."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from threading import RLock
    t0 = time.perf_counter()
    device = None if xp is A.np else xp.cuda.runtime.getDevice()
    jobs = []
    for exposure in exposures:
        lock = RLock()
        for transfer in {id(t): t for t in (exposure.transfer,
                                            getattr(exposure, "transient_transfer", None))
                         if t is not None}.values():
            jobs.append((transfer, exposure.geometry, lock))

    def build(job):
        transfer, geometry, lock = job
        scope = nullcontext() if device is None else xp.cuda.Device(device)
        with scope, lock:
            transfer.expansion(A.modes.L, A.modes.freqs_flat, geometry,
                               band=A.modes.band.ravel())

    n_workers = (_response_workers(device is not None, len(jobs), cap=8)
                 if workers is None else max(1, int(workers)))
    if n_workers > 1 and jobs:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(build, jobs))
    else:
        for job in jobs:
            build(job)
    dt = time.perf_counter() - t0
    A.response_seconds = dt
    return dt


def run_arrays(bundle, config, gpu, size, out):
    import numpy as np

    import undula
    t0 = time.time()
    xp = np
    if gpu:
        import cupy
        xp = cupy
    A = RomanArrays(bundle, config, gpu, size)
    f = config["fit"]
    fit_config = undula.SceneFitConfig(
        ridge=float(f["ridge"]), refine=int(f["refine"]), tol=float(f["tol"]),
        maxiter=int(f["maxiter"]), real_structure=bool(f["real_structure"]),
        gpu_streams=int(f["gpu_streams"]), nufft_upsampfac=float(f["nufft_upsampfac"]))
    target = int(config["target"])
    position = A.plane_xy(*config["position_sky"])
    references = [A.reference(k) for k in config["references"]]
    if config["construction"] == "joint":
        sciences = [A.science(k) if k == target else A.science_on_tile(k)
                    for k in config["sciences"]]
        science = sciences[config["sciences"].index(target)]
    else:
        sciences = []
        science = A.science(target)
    t_prep = time.time() - t0
    print(f"  {len(references)} references and {max(len(sciences), 1)} science exposures "
          f"placed, ePSFs prepared [{t_prep:.0f} s]", flush=True)
    t_r0 = time.time()
    prebuild_responses(A, references + (sciences or [science]), xp)
    t_resp_only = time.time() - t_r0
    t_resp = time.time() - t0
    print(f"  PSF responses built [{t_resp_only:.0f} s]", flush=True)
    t_fit = time.time()
    if config["construction"] == "joint":
        model = undula.fit_joint(A.modes, references, sciences, position, fit_config, xp=xp)
    else:
        model = undula.fit_reference(A.modes, references, fit_config, xp=xp)
    t_sub = time.time()
    diff = undula.subtract(model, science)
    fit_sec = time.time() - t_fit
    print(f"  scene fit done, converged {bool(model.fit_converged)} [{t_sub - t_fit:.0f} s]",
          flush=True)
    t_wh = time.time()
    p = config["photometry"]
    tol, maxiter = float(p["tol"]), int(p["maxiter"])
    valid = np.asarray(diff.science.noise.mask, bool).ravel()
    kernels = undula.sample_window_kernels(diff, xi_c=p["xi_c"], window=min(int(p["window"]), A.L),
                                           n_probe=int(p["n_probe"]), tol=tol, maxiter=maxiter)
    V = undula.WhiteningTransform(kernels, valid=valid)
    native = np.where(valid, np.asarray(diff.difference, float).ravel(), 0.0)
    delivered = np.asarray(V.apply(native), float)
    whiten_sec = time.time() - t_wh
    t_ph = time.time()
    covariance = undula.PhysicalDifferenceCovariance(diff, tol=tol, maxiter=maxiter)
    weight, _ = undula.support_weight(diff, position, covariance, transform=V,
                                      radius=p.get("support_radius"),
                                      iterations=int(p["support_iterations"]), details={})
    variance, variance_info = undula.physical_flux_variance(diff, weight, transform=V, tol=tol,
                                                            maxiter=maxiter)
    retention, _ = undula.physical_retention(diff, position, weight, transform=V,
                                             variance=variance, variance_info=variance_info,
                                             tol=tol, maxiter=maxiter)
    phot_sec = time.time() - t_ph
    flux_mjy = float(weight @ delivered)                 # images in MJy/sr: the flux is in MJy
    sigma_mjy = float(np.sqrt(variance))
    write_array_products(out, A, diff, valid, native, delivered, weight, target)
    stage_sec = dict(prep=t_prep, responses=t_resp_only, load_responses=t_resp,
                     fit=fit_sec, whitening=whiten_sec, photometry=phot_sec,
                     core=fit_sec + whiten_sec + phot_sec)
    return dict(flux_jy=flux_mjy * 1e6, flux_error_jy=sigma_mjy * 1e6, snr=flux_mjy / sigma_mjy,
                retention=float(retention), position_plane=position.tolist(),
                fit_converged=bool(model.fit_converged), tile_size=A.L,
                seconds=time.time() - t0, stage_seconds=stage_sec)


def write_array_products(out, A, diff, valid, native, delivered, weight, target):
    """The native and delivered differences and the photometric weight, on the science box."""
    import numpy as np
    from astropy.io import fits
    ny, nx = diff.shape
    _, wsub, _ = A.science_box(target)
    base_header = wsub.to_header(relax=True)
    products = (
        ("native_difference", native, ("MJy/sr", "native difference image")),
        ("delivered_difference", delivered, ("", "dimensionless whitened difference (sigma)")),
        ("photometric_weight", weight, ("MJy", "linear weight on delivered_difference")),
    )
    for name, values, bunit in products:
        header = base_header.copy()
        header["BUNIT"] = bunit
        image = np.where(valid.reshape(ny, nx), np.asarray(values, float).reshape(ny, nx), np.nan)
        fits.PrimaryHDU(image, header=header).writeto(Path(out) / f"{name}.fits")


# ------------------------------------------------------------------------ figures
_INK = "#28232C"
_MUTED = "#5A626A"
_FAINT = "#8A939B"
_RULE = "#CBD2D9"
_BAND_BG = "#F1F3F6"
_BAND_TEXT = "#7C858E"
_MARK = "#DFA01E"
_NO_DATA = "#CBD6E0"
_METHOD_COLORS = {
    "reference-only": "#0F766E",
    "joint": "#D12668",
}


def apply_plot_style():
    """Publication-style Matplotlib defaults that need no LaTeX installation."""
    import matplotlib.pyplot as plt
    plt.style.use("default")
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "axes.edgecolor": _INK,
        "axes.linewidth": 0.7,
        "xtick.color": _INK,
        "ytick.color": _INK,
        "text.color": _INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def sky_to_pixel(wcs, ra, dec):
    """The (x, y) pixel of a sky position on an image's own grid (0-based)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    x, y = wcs.world_to_pixel(SkyCoord(float(ra) * u.deg, float(dec) * u.deg))
    return float(x), float(y)


def sky_background_mask(scene_model, valid, center=None, *, source_sigma=5.0,
                        dilation=8, exclusion_radius=24.0, border=24):
    """Data-only sky-background mask from the rendered static scene model.

    Masks pixels whose scene model exceeds ``source_sigma`` robust standard deviations from
    the median, dilates the source footprint, removes a frame border and an exclusion circle
    around the transient. Never reads the delivered difference image.
    """
    import numpy as np
    from astropy.stats import mad_std
    from scipy.ndimage import binary_dilation

    model = np.asarray(scene_model, float)
    good = np.asarray(valid, bool) & np.isfinite(model)
    ny, nx = model.shape
    vals = model[good]
    if vals.size == 0:
        return np.zeros((ny, nx), bool)
    med = float(np.median(vals))
    scale = float(mad_std(vals))
    floor = np.finfo(float).eps * max(1.0, float(np.max(np.abs(vals))))
    sources = good & (np.abs(model - med) > float(source_sigma) * max(scale, floor))
    if dilation:
        sources = binary_dilation(sources, iterations=int(dilation))
    bg = good & ~sources
    margin = min(int(border), min(ny, nx) // 8)
    if margin > 0:
        bg[:margin, :] = bg[-margin:, :] = False
        bg[:, :margin] = bg[:, -margin:] = False
    if center is not None and exclusion_radius:
        rad = min(float(exclusion_radius), min(ny, nx) / 6.0)
        yy, xx = np.indices((ny, nx))
        bg &= np.hypot(xx - float(center[0]), yy - float(center[1])) > rad
    return bg


def _text_width_in(text, size, weight="normal"):
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath
    fp = FontProperties(family="serif", size=size, weight=weight)
    return TextToPath().get_text_width_height_descent(text, fp, False)[0] / 72.0


def _grey_cmap(no_data=_NO_DATA):
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("gray_r").copy()
    cmap.set_bad(no_data)
    return cmap


def _imshow_crisp(ax, image, min_side=512, **kw):
    import numpy as np
    arr = np.asarray(image, float)
    ny, nx = arr.shape[:2]
    k = max(1, -(-min_side // max(ny, nx))) if max(ny, nx) <= 128 else 1
    shown = np.repeat(np.repeat(arr, k, axis=0), k, axis=1) if k > 1 else arr
    kw.setdefault("origin", "lower")
    return ax.imshow(
        shown,
        interpolation="nearest" if k == 1 else "none",
        extent=(-0.5, nx - 0.5, -0.5, ny - 0.5),
        **kw,
    )


def _local_orientation(wcs, xy, step=0.5):
    import numpy as np
    x, y = float(xy[0]), float(xy[1])
    ra, dec = wcs.all_pix2world([x, x + step, x - step, x, x],
                                [y, y, y, y + step, y - step], 0)
    cosd = np.cos(np.radians(dec[0]))
    jac = np.array([[(ra[1] - ra[2]) * cosd, (ra[3] - ra[4]) * cosd],
                    [dec[1] - dec[2], dec[3] - dec[4]]]) / (2.0 * step)
    inv = np.linalg.inv(jac)
    east, north = inv[:, 0], inv[:, 1]
    return dict(
        north=north / np.hypot(*north),
        east=east / np.hypot(*east),
        wcs=wcs.celestial,
        pixel_arcsec=float(3600.0 * np.sqrt(abs(np.linalg.det(jac)))),
    )


def _cut_stamp(image, center, stamp):
    import numpy as np
    arr = np.asarray(image, float)
    ny, nx = arr.shape
    cx, cy = float(center[0]), float(center[1])
    h = int(stamp) // 2
    x0, y0 = int(round(cx)) - h, int(round(cy)) - h
    out = np.full((stamp, stamp), np.nan, float)
    sx0, sx1 = max(x0, 0), min(x0 + stamp, nx)
    sy0, sy1 = max(y0, 0), min(y0 + stamp, ny)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = arr[sy0:sy1, sx0:sx1]
    return out, (cx - x0, cy - y0), (x0, y0)


def _draw_ticks(ax, pos, stamp, halo_color="white", halo_alpha=0.45):
    x, y = pos
    near = 3.8 * stamp / 39.0
    far = 8.6 * stamp / 39.0
    for (xa, ya), (xb, yb) in (((x - far, y), (x - near, y)),
                               ((x, y + near), (x, y + far))):
        ax.plot([xa, xb], [ya, yb], color=halo_color, lw=2.0, alpha=halo_alpha,
                solid_capstyle="round", zorder=5.9)
        ax.plot([xa, xb], [ya, yb], color=_MARK, lw=1.35,
                solid_capstyle="round", zorder=6.0)


def _stamp_note(ax, value, where="upper left", size=7.6):
    import matplotlib.patheffects as patheffects
    x, ha = (0.045, "left") if "left" in where else (0.955, "right")
    y, va = (0.955, "top") if "upper" in where else (0.045, "bottom")
    effects = [
        patheffects.Stroke(linewidth=2.8, foreground="white", alpha=0.38, joinstyle="round"),
        patheffects.Stroke(linewidth=1.5, foreground="white", alpha=0.62, joinstyle="round"),
        patheffects.Normal(),
    ]
    ax.text(x, y, value, transform=ax.transAxes, fontsize=size, fontweight="bold",
            color="#111111", ha=ha, va=va, zorder=7, path_effects=effects)


def _draw_guides(ax, wcs, origin_xy, center_full, stamp, scale_arcsec=1.0):
    import warnings

    import matplotlib.patheffects as patheffects
    import numpy as np
    from astropy.wcs import FITSFixedWarning
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.path import Path as MplPath
    from scipy.optimize import brentq

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        orient = _local_orientation(wcs, center_full)
    x0, y0 = origin_xy
    rel = stamp / 39.0
    x_bar, y_bar = 2.2 * rel, 2.8 * rel
    world = orient["wcs"].pixel_to_world
    left_tip = world(x0 + x_bar, y0 + y_bar)
    try:
        length = brentq(
            lambda dx: (left_tip.separation(world(x0 + x_bar + dx, y0 + y_bar)).arcsec
                        - scale_arcsec),
            0.5, max(stamp - 4.0, 2.0),
        )
    except ValueError:
        length = scale_arcsec / orient["pixel_arcsec"]

    glow_line = [
        patheffects.Stroke(linewidth=2.8, foreground="white", alpha=0.55, capstyle="round"),
        patheffects.Normal(),
    ]
    glow_text = [
        patheffects.Stroke(linewidth=2.4, foreground="white", alpha=0.58, joinstyle="round"),
        patheffects.Normal(),
    ]
    ax.plot([x_bar, x_bar + length], [y_bar, y_bar], color="#111111", lw=1.35,
            solid_capstyle="round", zorder=7, path_effects=glow_line)
    ax.text(x_bar + length / 2, y_bar + 1.15 * rel, f"{scale_arcsec:g}″",
            ha="center", va="bottom", color="#111111", fontsize=7.6, fontweight="bold",
            zorder=7, path_effects=glow_text)

    vectors = np.array([orient["north"], orient["east"]])
    arm = 4.4 * rel
    label_r = 6.7 * rel
    label_offsets = label_r * vectors
    anchor = np.array([
        stamp - 1 - 2.6 * rel - max(0.0, float(label_offsets[:, 0].max())),
        max(y_bar + 0.3 * rel, 2.8 * rel - min(0.0, float(label_offsets[:, 1].min()))),
    ])
    compass_path = MplPath([anchor + arm * orient["north"], anchor,
                            anchor + arm * orient["east"]])
    ax.add_patch(FancyArrowPatch(
        path=compass_path, arrowstyle="<|-|>", joinstyle="round",
        mutation_scale=6.2, lw=2.0, color="white", alpha=0.40, zorder=6.8,
    ))
    ax.add_patch(FancyArrowPatch(
        path=compass_path, arrowstyle="<|-|>", joinstyle="round",
        mutation_scale=5.8, lw=0.85, color="#111111", zorder=7.0,
    ))
    for vec, name in ((orient["north"], "N"), (orient["east"], "E")):
        pt = anchor + label_r * vec
        ax.text(pt[0], pt[1], name, fontsize=6.9, fontweight="bold", color="#111111",
                ha="center", va="center", zorder=7.1, path_effects=glow_text)


def _draw_section_header(fig, width, height, y_title, y_rule, margin,
                         title, subtitle, right_label):
    import matplotlib.pyplot as plt
    t = fig.transFigure
    x0 = margin + 0.02
    fig.text(x0 / width, y_title / height, title, fontsize=10.2, fontweight="bold", color=_INK,
             ha="left", va="baseline", transform=t, zorder=8)
    tw = _text_width_in(title, 10.2, weight="bold")
    if subtitle:
        dot_x = x0 + tw + 0.11
        fig.text(dot_x / width, (y_title - 0.005) / height, "·", fontsize=11.0,
                 fontweight="bold", color=_MUTED, ha="center", va="baseline",
                 transform=t, zorder=8)
        fig.text((dot_x + 0.11) / width, y_title / height, subtitle, fontsize=9.0,
                 color=_MUTED, ha="left", va="baseline", transform=t, zorder=8)
    if right_label:
        fig.text((width - margin) / width, y_title / height, right_label, fontsize=8.5,
                 color=_MUTED, ha="right", va="baseline", transform=t, zorder=8)
    fig.add_artist(plt.Line2D([x0 / width, (width - margin) / width],
                              [y_rule / height, y_rule / height],
                              transform=t, color=_RULE, lw=0.6, zorder=5))
    fig.add_artist(plt.Line2D([x0 / width, (x0 + tw + 0.14) / width],
                              [y_rule / height, y_rule / height],
                              transform=t, color=_MUTED, lw=1.45, zorder=6))


def _format_two_sig_percent(fraction):
    import numpy as np
    val = 100.0 * abs(float(fraction))
    if val <= 0:
        return "0.0 %"
    decimals = max(0, 1 - int(np.floor(np.log10(val))))
    return f"{val:.{decimals}f} %"


def _no_data_colour(zero_level):
    """Cool-tinted missing-pixel colour matched in lightness to the panel's zero-grey."""
    import numpy as np
    grey = 1.0 - float(zero_level)
    return tuple(float(np.clip(grey * f, 0.0, 1.0)) for f in (0.94, 1.0, 1.07))


def show_stamp_strip(
    *,
    reference,
    reference_wcs,
    reference_center,
    reference_note,
    science,
    science_wcs,
    science_center,
    science_note,
    scene_model,
    model_note,
    delivered_diff,
    delivered_residual,
    noiseless_delivered_residual=None,
    delivered_supernova=None,
    psf_filtered_diff=None,
    construction="reference-only",
    row_title="UNDULA",
    header_title="Multiple references",
    header_subtitle="",
    instrument_label="",
    photometry=None,
    diff_corr=None,
    stamp=39,
    scale_arcsec=1.0,
    diff_sigma_range=None,
    dpi=160,
    return_fig=False,
):
    """Paper-style (Figure 3 / Figure 5) stamp strip in the delivered whitened frame.

    All difference and residual panels show UNDULA's delivered whitened products (exposures use the
    paper's ``AsinhNorm`` stretch; stamps repeat pixels exactly with ``interpolation='none'``):
    - Simulated Roman cases (``noiseless_delivered_residual`` provided, paper Figure 3):
      Reference, Science, Scene model, Difference (``delivered_diff``, with ``corr.`` in the
      lower left), Difference − SN (noisy, subtracting ``V(SN)``), and Difference − SN
      (noise-free twin, with 3 x 3 peak-box corner marks and ``resid.`` normalized by the
      whitened supernova peak ``V(SN)``).
    - Real JWST cases (``psf_filtered_diff`` provided, paper Figure 5):
      Reference, Science, Scene model, Difference (``delivered_diff``), PSF-filtered diff.
      (matched-filter correlation ``<V R_Delta, D_dot> = <R_Delta, V^H D_dot>``), and
      Difference − SN (``delivered_transient_residual``).
    All figure-level artists use ``fig.transFigure`` so alignment stays exact under Jupyter retina.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.stats import mad_std
    from astropy.visualization import ZScaleInterval
    from matplotlib.colors import AsinhNorm, PowerNorm
    from matplotlib.patches import FancyBboxPatch

    apply_plot_style()
    accent = _METHOD_COLORS.get(construction, "#0F766E")
    short_name = {"reference-only": "Ref. only", "joint": "Joint"}.get(construction, construction)
    has_twin = noiseless_delivered_residual is not None

    ref_cut, ref_pos, ref_orig = _cut_stamp(reference, reference_center, stamp)
    sci_cut, sci_pos, sci_orig = _cut_stamp(science, science_center, stamp)
    mod_cut, _, _ = _cut_stamp(scene_model, science_center, stamp)
    del_cut, _, _ = _cut_stamp(delivered_diff, science_center, stamp)
    res_cut, _, _ = _cut_stamp(delivered_residual, science_center, stamp)
    if has_twin:
        sixth_cut, _, _ = _cut_stamp(noiseless_delivered_residual, science_center, stamp)
    elif psf_filtered_diff is not None:
        flt_cut, _, _ = _cut_stamp(psf_filtered_diff, science_center, stamp)
    else:
        raise ValueError(
            "show_stamp_strip requires noiseless_delivered_residual or psf_filtered_diff"
        )

    sci_fin = np.asarray(science, float)
    sci_fin = sci_fin[np.isfinite(sci_fin)]
    sci_noise = float(mad_std(sci_fin))
    z_low, _ = ZScaleInterval(contrast=0.25).get_limits(sci_fin)
    exp_vmax = float(np.nanmax([np.nanmax(ref_cut), np.nanmax(sci_cut), np.nanmax(mod_cut)]))
    exp_norm = AsinhNorm(linear_width=3.0 * sci_noise, vmin=float(z_low), vmax=exp_vmax)
    exp_cmap = _grey_cmap(_no_data_colour(float(exp_norm(0.0))))

    if diff_sigma_range is None:
        if has_twin:
            diff_sigma_range = (-9.7, 17.5) if construction == "reference-only" else (-8.8, 15.9)
        else:
            diff_sigma_range = (-4.0, 8.0)
    lo_s, hi_s = float(diff_sigma_range[0]), float(diff_sigma_range[1])
    del_scale = dict(vmin=lo_s, vmax=hi_s)
    del_cmap = _grey_cmap(_no_data_colour(-lo_s / (hi_s - lo_s)))

    if not has_twin:
        flt_fin = flt_cut[np.isfinite(flt_cut)]
        amp = (max(float(np.min(flt_fin)) / -4.0, float(np.max(flt_fin)) / 8.0)
               if flt_fin.size else 1.0)
        amp = max(amp, 1e-12)
        flt_norm = PowerNorm(1.12, vmin=-4.0 * amp, vmax=8.0 * amp)
        flt_cmap = _grey_cmap(_no_data_colour(float(flt_norm(0.0))))

    # 3 x 3 residual box around the whitened supernova peak pixel (paper Figure 3)
    resid_box_frac = None
    peak_in_stamp = None
    if has_twin and delivered_supernova is not None:
        sn_cut, _, _ = _cut_stamp(delivered_supernova, science_center, stamp)
        if np.isfinite(sn_cut).any():
            py, px = np.unravel_index(int(np.nanargmax(sn_cut)), sn_cut.shape)
            peak_val = float(sn_cut[py, px])
            box = sixth_cut[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2]
            if peak_val > 0 and box.shape == (3, 3) and np.all(np.isfinite(box)):
                resid_box_frac = float(np.mean(np.abs(box)) / peak_val)
                peak_in_stamp = (float(px), float(py))

    w = 9.0
    margin = 0.14
    left = margin + 0.46
    numbers_w = 1.50 if has_twin else 1.30
    gap = 0.065
    n_cols = 6
    side = (w - margin - numbers_w - left - (n_cols - 1) * gap) / n_cols
    x_col = [left + k * (side + gap) for k in range(n_cols)]
    x_num = x_col[-1] + side + 0.16
    x_end = w - margin
    col_left = x_num - 0.02
    phot_center = 0.5 * (col_left + x_end)

    top_header = 0.72
    bottom_pad = 0.12
    h = top_header + side + bottom_pad
    y0 = bottom_pad

    fig = plt.figure(figsize=(w, h), dpi=dpi, facecolor="white")
    t = fig.transFigure

    def ftext(x, y, s, size, **kw):
        opts = dict(ha="center", va="center", fontsize=size, color=_INK, transform=t, zorder=8)
        opts.update(kw)
        return fig.text(x / w, y / h, s, **opts)

    def fline(x1, y1, x2, y2, color=_RULE, lw=0.7, z=5, cap="butt"):
        fig.add_artist(plt.Line2D([x1 / w, x2 / w], [y1 / h, y2 / h], transform=t,
                                  color=color, linewidth=lw, solid_capstyle=cap, zorder=z))

    grid_top = y0 + side
    y_title, y_rule = grid_top + 0.51, grid_top + 0.43
    has_inj = bool(photometry and photometry.get("injected_mag") is not None)
    if has_inj:
        _draw_section_header(fig, w, h, y_title, y_rule, margin,
                             header_title, header_subtitle, None)
        stamps_right = x_col[5] + side
        sep_x = 0.5 * (stamps_right + col_left)
        if instrument_label:
            ftext(stamps_right, y_title, instrument_label, 8.3,
                  ha="right", va="baseline", color=_MUTED)
            fline(sep_x, y_title - 0.022, sep_x, y_title + 0.100, color=_RULE, lw=0.7)
        ftext(phot_center, y_title, f"Injected: {photometry['injected_mag']:.2f} mag",
              8.3, ha="center", va="baseline", color=_INK)
    else:
        _draw_section_header(fig, w, h, y_title, y_rule, margin,
                             header_title, header_subtitle, instrument_label)

    band_y, band_h = grid_top + 0.215, 0.155
    if has_twin:
        spans = (
            ("NOISY DATA", x_col[0], x_col[4] + side),
            ("NOISE-FREE TWIN", x_col[5], x_col[5] + side),
            ("SN PHOTOMETRY", col_left, x_end),
        )
    else:
        spans = (
            ("OBSERVATIONS & MODEL", x_col[0], x_col[2] + side),
            ("WHITENED DIFFERENCE", x_col[3], x_col[5] + side),
            ("SN PHOTOMETRY", col_left, x_end),
        )
    for label, sx0, sx1 in spans:
        fig.add_artist(FancyBboxPatch(
            (sx0 / w, band_y / h), (sx1 - sx0) / w, band_h / h,
            boxstyle=f"round,pad=0,rounding_size={0.018 / w}",
            mutation_aspect=w / h,
            transform=t, facecolor=_BAND_BG, edgecolor="none", zorder=1,
        ))
        ftext((sx0 + sx1) / 2, band_y + band_h / 2, label, 6.5,
              color=_BAND_TEXT, fontweight="bold")

    col_y = grid_top + 0.075
    col_titles = (
        ("Reference", "Science", "Scene model",
         "Difference", "Difference − SN", "Difference − SN")
        if has_twin else
        ("Reference", "Science", "Scene model",
         "Difference", "PSF-filtered diff.", "Difference − SN")
    )
    for x, title in zip(x_col, col_titles):
        ftext(x + side / 2, col_y, title, 8.6, va="baseline")

    has_ensemble = bool(
        photometry
        and photometry.get("expected_mag_ab") is not None
        and photometry.get("flux_bias") is not None
    )
    ftext(phot_center, col_y, "Flux estimator" if has_ensemble else "Measured flux",
          8.5, va="baseline", color=_INK)

    # Left vertical label + rounded accent bar (clear gap left of Reference spine)
    mid_y = y0 + side / 2
    ftext(left - 0.34, mid_y, row_title, 7.8, rotation=90, color=_INK, fontweight="bold")
    ftext(left - 0.185, mid_y, short_name, 9.0, rotation=90, color=accent, fontweight="bold")
    fline(left - 0.075, y0 + 0.045, left - 0.075, y0 + side - 0.045,
          color=accent, lw=2.0, cap="round")

    corr_note = (f"corr. {diff_corr:+.3f}".replace("-", "−")
                 if diff_corr is not None else None)
    if has_twin:
        specs = [
            (ref_cut, exp_cmap, dict(norm=exp_norm), ref_pos, reference_note, None,
             (reference_wcs, ref_orig, reference_center), False),
            (sci_cut, exp_cmap, dict(norm=exp_norm), sci_pos, science_note, None,
             (science_wcs, sci_orig, science_center), False),
            (mod_cut, exp_cmap, dict(norm=exp_norm), sci_pos, "Rendered scene", model_note,
             None, False),
            (del_cut, del_cmap, del_scale, sci_pos, None, corr_note, None, False),
            (res_cut, del_cmap, del_scale, sci_pos, None, None, None, False),
            (sixth_cut, del_cmap, del_scale, sci_pos, None,
             (f"resid. {_format_two_sig_percent(resid_box_frac)}"
              if resid_box_frac is not None else None),
             None, True),
        ]
    else:
        specs = [
            (ref_cut, exp_cmap, dict(norm=exp_norm), ref_pos, reference_note, None,
             (reference_wcs, ref_orig, reference_center), False),
            (sci_cut, exp_cmap, dict(norm=exp_norm), sci_pos, science_note, None,
             (science_wcs, sci_orig, science_center), False),
            (mod_cut, exp_cmap, dict(norm=exp_norm), sci_pos, "Rendered scene", model_note,
             None, False),
            (del_cut, del_cmap, del_scale, sci_pos, None, corr_note, None, False),
            (flt_cut, flt_cmap, dict(norm=flt_norm), sci_pos, None, None, None, False),
            (res_cut, del_cmap, del_scale, sci_pos, None, None, None, False),
        ]

    for x, (img, cm, scale_kw, pos, top_note, bot_note, guide_info, draw_box) in zip(x_col, specs):
        ax = fig.add_axes([x / w, y0 / h, side / w, side / h])
        _imshow_crisp(ax, img, cmap=cm, **scale_kw)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.7)
            sp.set_edgecolor(_INK)
        _draw_ticks(ax, pos, stamp)
        if draw_box and peak_in_stamp is not None:
            px, py = peak_in_stamp
            arm = 0.9
            for cx_s, cy_s in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                bx, by = px + 1.5 * cx_s, py + 1.5 * cy_s
                ax.plot([bx - cx_s * arm, bx, bx], [by, by, by - cy_s * arm],
                        color=_MARK, lw=0.75, solid_capstyle="butt",
                        solid_joinstyle="miter", zorder=6.2)
        if top_note:
            _stamp_note(ax, top_note, where="upper left")
        if bot_note:
            _stamp_note(ax, bot_note, where="lower left", size=7.1)
        if guide_info is not None and guide_info[0] is not None:
            _draw_guides(ax, *guide_info, stamp=stamp, scale_arcsec=scale_arcsec)

    # Right-hand SN PHOTOMETRY readout
    lx = col_left + 0.015
    rx = x_end - 0.01
    if photometry:
        exp_mag = photometry.get("expected_mag_ab")
        exp_err = photometry.get("expected_mag_ab_error")
        mag = photometry.get("mag_ab")
        mag_err = photometry.get("mag_ab_error")
        bias = photometry.get("flux_bias")
        snr_show = photometry.get("paper_snr", photometry.get("snr"))
        if mag is not None:
            meas_s = f"{mag:.2f} ± {mag_err:.2f} mag"
        elif float(photometry.get("flux_error_jy") or 0.0) > 0:
            lim_mag, _ = ab_mag(3.0 * float(photometry["flux_error_jy"]), 0.0)
            meas_s = f"> {lim_mag:.2f} mag (3σ)"
        else:
            meas_s = "non-det."
        if has_ensemble:
            fs = 8.4
            ftext(phot_center, y0 + 0.825 * side, f"{exp_mag:.2f} ± {exp_err:.2f} mag",
                  fs, ha="center", va="baseline")
            bias_s = f"{100.0 * bias:+.2f}".replace("-", "−") + " %"
            ftext(lx, y0 + 0.590 * side, "Flux bias", fs, ha="left", va="baseline")
            ftext(rx, y0 + 0.590 * side, bias_s, fs, ha="right", va="baseline",
                  color=accent, fontweight="bold")
            ftext(lx, y0 + 0.365 * side, "S/N", fs, ha="left", va="baseline")
            ftext(rx, y0 + 0.365 * side, f"{snr_show:.1f}", fs, ha="right", va="baseline")
            ry = y0 + 0.235 * side
            fline(lx, ry, rx, ry, color=_FAINT, lw=0.55)
            ftext(lx, y0 + 0.065 * side, "This draw", 7.6, ha="left", va="baseline",
                  color=_MUTED)
            ftext(rx, y0 + 0.065 * side, meas_s, 7.6, ha="right", va="baseline",
                  color=_MUTED)
        else:
            fs = 8.6
            ftext(phot_center, mid_y + 0.105 * side, meas_s, fs,
                  ha="center", va="baseline", color=_INK)
            ftext(phot_center, mid_y - 0.155 * side, f"S/N  {snr_show:.1f}", fs,
                  ha="center", va="baseline", color=_INK)

    if return_fig:
        return fig
    plt.show()
    return None


def show_field_view(
    *,
    reference,
    reference_center,
    reference_note="Reference",
    science,
    science_center,
    science_note="Science",
    scene_model,
    delivered_diff,
    stamp=39,
    tile_label="",
    dpi=160,
    return_fig=False,
):
    """Four-panel full-field view (Reference, Science, Scene model, Delivered difference), rendered
    at screen resolution for tiles larger than 128 px with the paper's ``AsinhNorm`` stretch."""
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.stats import mad_std
    from astropy.visualization import ZScaleInterval
    from matplotlib.colors import AsinhNorm
    from matplotlib.patches import Rectangle

    apply_plot_style()

    sci_fin = np.asarray(science, float)
    sci_fin = sci_fin[np.isfinite(sci_fin)]
    sci_noise = float(mad_std(sci_fin))
    z_low, _ = ZScaleInterval(contrast=0.25).get_limits(sci_fin)
    vmax_tile = float(np.nanpercentile(sci_fin, 99.95))
    exp_norm = AsinhNorm(linear_width=3.0 * sci_noise, vmin=float(z_low),
                         vmax=max(vmax_tile, float(z_low) + 10.0 * sci_noise))

    w = 9.2
    margin = 0.14
    gap = 0.14
    side = (w - 2 * margin - 3 * gap) / 4
    xs = [margin + k * (side + gap) for k in range(4)]

    top_h = 0.58
    bot_h = 0.12
    h = top_h + side + bot_h
    y0 = bot_h

    fig = plt.figure(figsize=(w, h), dpi=dpi, facecolor="white")
    t = fig.transFigure
    _draw_section_header(fig, w, h, y0 + side + 0.37, y0 + side + 0.29, margin,
                         "Full-field view", None, tile_label)

    cmap = _grey_cmap()
    half = stamp / 2.0
    panels = [
        (reference, reference_center, reference_note, dict(norm=exp_norm)),
        (science, science_center, science_note, dict(norm=exp_norm)),
        (scene_model, science_center, "Scene model", dict(norm=exp_norm)),
        (delivered_diff, science_center, "Delivered difference", dict(vmin=-5.0, vmax=9.0)),
    ]

    for x, (img, ctr, title, kw) in zip(xs, panels):
        ax = fig.add_axes([x / w, y0 / h, side / w, side / h])
        _imshow_crisp(ax, img, cmap=cmap, **kw)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.7)
            sp.set_edgecolor(_INK)
        fig.text((x + side / 2) / w, (y0 + side + 0.08) / h, title, fontsize=8.8, color=_INK,
                 ha="center", va="baseline", transform=t)
        if ctr is not None:
            ax.add_patch(Rectangle((ctr[0] - half, ctr[1] - half), stamp, stamp,
                                   fill=False, edgecolor=_MARK, lw=1.0, zorder=6))
    if return_fig:
        return fig
    plt.show()
    return None


def _lag_grid(record, max_lag=4):
    import numpy as np
    side = 2 * max_lag + 1
    grid = np.full((side, side), np.nan, float)
    for item in record["lag_correlations"]:
        dy, dx = item["offset_yx"]
        val = item["correlation"]
        if val is not None and abs(dy) <= max_lag and abs(dx) <= max_lag:
            grid[max_lag + dy, max_lag + dx] = val
            grid[max_lag - dy, max_lag - dx] = val
    return grid


def show_whitening_check(
    *,
    native_rec,
    delivered_rec,
    max_lag=4,
    dpi=160,
    return_fig=False,
):
    """Two-panel empirical 2-D sky lag correlations before and after whitening."""
    import matplotlib.pyplot as plt
    import numpy as np

    apply_plot_style()

    nat_grid = _lag_grid(native_rec, max_lag=max_lag)
    del_grid = _lag_grid(delivered_rec, max_lag=max_lag)
    peak = max(
        0.05,
        float(np.nanmax(np.abs(nat_grid))) if np.isfinite(nat_grid).any() else 0.0,
        float(np.nanmax(np.abs(del_grid))) if np.isfinite(del_grid).any() else 0.0,
    )
    vlim = math.ceil(peak * 1.18 * 50.0) / 50.0

    w = 6.2
    h = 3.15
    fig = plt.figure(figsize=(w, h), dpi=dpi, facecolor="white")
    margin = 0.14

    n_pairs = native_rec["lag_correlations"][0]["n_pairs"]
    _draw_section_header(fig, w, h, h - 0.28, h - 0.36, margin,
                         "Whitening check", "background pixel correlations",
                         f"{n_pairs:,} pairs at lag (0, +1)")

    side = 1.98
    y_ax = 0.46
    x1 = margin + 0.44
    x2 = x1 + side + 0.32
    x_cb = x2 + side + 0.12
    cb_w = 0.13

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#E8ECEF")

    ticks = list(range(-max_lag, max_lag + 1, 2))
    for x, grid, title in (
        (x1, nat_grid, "Native diff. (before whitening)"),
        (x2, del_grid, "Delivered diff. (after whitening)"),
    ):
        ax = fig.add_axes([x / w, y_ax / h, side / w, side / h])
        im = ax.imshow(
            grid, origin="lower", cmap=cmap, vmin=-vlim, vmax=vlim,
            interpolation="nearest",
            extent=(-max_lag - 0.5, max_lag + 0.5, -max_lag - 0.5, max_lag + 0.5),
        )
        ax.text(0, 0, "1", ha="center", va="center", fontsize=7.5,
                color=_MUTED, fontweight="bold")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelsize=8.0, length=2.5, width=0.6, pad=2)
        ax.set_xlabel(r"$\Delta x$ (px)", fontsize=8.6, labelpad=2)
        if x == x1:
            ax.set_ylabel(r"$\Delta y$ (px)", fontsize=8.6, labelpad=2)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=8.9, pad=7, color=_INK)
        for sp in ax.spines.values():
            sp.set_linewidth(0.7)
            sp.set_edgecolor(_INK)

    cax = fig.add_axes([x_cb / w, y_ax / h, cb_w / w, side / h])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7.8, length=2.5, width=0.6, pad=2)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor(_INK)
    cb.set_label(r"Pearson $r$", fontsize=8.5, labelpad=4)

    if return_fig:
        return fig
    plt.show()
    return None


def show_variance_map(
    *,
    variance_map,
    bg_mask,
    center,
    n_mc=24,
    stamp=39,
    cmap_name="gray_r",
    dpi=160,
    return_fig=False,
):
    """Two-panel Monte Carlo variance map: full tile (at screen resolution above 128 px) and zoomed
    cutout around the transient."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import AsinhNorm
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FixedFormatter, FixedLocator

    apply_plot_style()
    arr = np.asarray(variance_map, float)
    fin = arr[np.isfinite(arr)]
    cut, pos, _ = _cut_stamp(arr, center, stamp)
    cut_fin = cut[np.isfinite(cut)]

    vmin = 0.0
    min_vmax = 12.0
    p_tile = float(np.nanpercentile(fin, 99.95)) if fin.size else min_vmax
    p_cut = float(np.nanmax(cut_fin)) if cut_fin.size else min_vmax
    raw_vmax = max(min_vmax, p_tile, min(p_cut * 1.05, 30.0))
    for nice in (10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0):
        if raw_vmax <= nice:
            vmax = nice
            break
    else:
        vmax = float(math.ceil(raw_vmax / 10.0) * 10.0)

    norm = AsinhNorm(linear_width=2.5, vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(_NO_DATA)

    sky_vals = arr[np.asarray(bg_mask, bool) & np.isfinite(arr)]
    if sky_vals.size:
        right_lbl = f"sky median = {float(np.median(sky_vals)):.3f}"
    elif fin.size:
        right_lbl = f"median (no sky mask) = {float(np.median(fin)):.3f}"
    else:
        right_lbl = None

    w = 6.2
    h = 3.10
    fig = plt.figure(figsize=(w, h), dpi=dpi, facecolor="white")
    margin = 0.14
    _draw_section_header(fig, w, h, h - 0.28, h - 0.36, margin,
                         "Monte Carlo variance map", f"{n_mc} noise draws", right_lbl)

    side = 2.02
    y_ax = 0.42
    x1 = margin + 0.38
    x2 = x1 + side + 0.34
    x_cb = x2 + side + 0.12
    cb_w = 0.13

    cx, cy = center
    half = stamp / 2.0
    ax1 = fig.add_axes([x1 / w, y_ax / h, side / w, side / h])
    im = _imshow_crisp(ax1, arr, cmap=cmap, norm=norm)
    ax1.add_patch(Rectangle((cx - half, cy - half), stamp, stamp,
                            fill=False, edgecolor=_MARK, lw=1.0, zorder=6))
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_linewidth(0.7)
        sp.set_edgecolor(_INK)
    ax1.set_title("Full tile (arcsinh scale)", fontsize=8.8, pad=7, color=_INK)

    ax2 = fig.add_axes([x2 / w, y_ax / h, side / w, side / h])
    _imshow_crisp(ax2, cut, cmap=cmap, norm=norm)
    _draw_ticks(ax2, pos, stamp, halo_color="white", halo_alpha=0.60)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_linewidth(0.7)
        sp.set_edgecolor(_INK)
    ax2.set_title(f"{stamp} × {stamp} px around transient", fontsize=8.8, pad=7, color=_INK)

    cax = fig.add_axes([x_cb / w, y_ax / h, cb_w / w, side / h])
    cb = fig.colorbar(im, cax=cax)
    tick_presets = {
        10.0: [0, 1, 3, 6, 10],
        12.0: [0, 1, 3, 6, 12],
        15.0: [0, 1, 3, 8, 15],
        20.0: [0, 1, 3, 10, 20],
        25.0: [0, 1, 3, 10, 25],
        30.0: [0, 1, 3, 10, 30],
        40.0: [0, 1, 3, 10, 40],
        50.0: [0, 1, 3, 10, 25, 50],
    }
    ticks = tick_presets.get(vmax, [0, 1, 3, 10, int(vmax)])
    cb.locator = FixedLocator(ticks)
    cb.formatter = FixedFormatter([f"{tv:g}" for tv in ticks])
    cb.update_ticks()
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=7.8, length=2.5, width=0.6, pad=2)
    cb.outline.set_linewidth(0.6)
    cb.outline.set_edgecolor(_INK)
    cb.set_label("Empirical variance (whitened units)", fontsize=8.3, labelpad=4)

    if return_fig:
        return fig
    plt.show()
    return None


# ------------------------------------------------------------------------- report
def report(case, result, expected, compare):
    mag, mag_err = ab_mag(result["flux_jy"], result["flux_error_jy"])
    is_sim = bool(expected) and "injected_flux_jy" in expected
    st = result.get("stage_seconds")
    extra_parts = []
    if st:
        if st.get("leverage") is not None:
            extra_parts.append("leverage")
        if st.get("mc_map") is not None:
            extra_parts.append("MC map")
    core_only = (
        bool(extra_parts)
        and result.get("seconds") is not None
        and st.get("load_responses") is not None
        and st.get("core") is not None
        and abs(
            float(result["seconds"])
            - (float(st["load_responses"]) + float(st["core"]))
        ) <= 1.0
    )
    time_note = f" (load + core; excludes {' & '.join(extra_parts)})" if core_only else ""
    lines = [f"{case}: tile {result['tile_size']} x {result['tile_size']}, fit converged "
             f"{result['fit_converged']}, {result['seconds']:.0f} s{time_note}"]
    if st:
        if st.get("prep") is not None and st.get("responses") is not None:
            parts = [
                f"load & ePSF prep {st['prep']:.0f} s",
                f"PSF responses {st['responses']:.0f} s",
            ]
        else:
            parts = [f"load & PSF responses {st['load_responses']:.0f} s"]
        parts.append(
            f"core {st['core']:.0f} s (init + fit {st['fit']:.0f} s, "
            f"whitening {st['whitening']:.0f} s, photometry {st['photometry']:.0f} s)"
        )
        if st.get("leverage") is not None:
            parts.append(f"leverage {st['leverage']:.0f} s")
        if st.get("mc_map") is not None:
            parts.append(f"MC map {st['mc_map']:.0f} s")
        lines.append("  stages:    " + " | ".join(parts))
    snr_lbl = "measured-flux S/N" if is_sim else "S/N"
    if mag is not None:
        lines.append(f"  transient: {mag:.3f} +- {mag_err:.3f} AB mag "
                     f"({result['flux_jy'] * 1e9:.3f} +- {result['flux_error_jy'] * 1e9:.3f} nJy), "
                     f"{snr_lbl} {result['snr']:.2f}, retention {result['retention']:.4f}")
    else:
        lim_note = ""
        if result["flux_error_jy"] > 0:
            lim_mag, _ = ab_mag(3.0 * result["flux_error_jy"], 0.0)
            lim_note = f", > {lim_mag:.2f} AB mag (3 sigma)"
        lines.append(f"  transient: flux {result['flux_jy'] * 1e9:.3f} +- "
                     f"{result['flux_error_jy'] * 1e9:.3f} nJy (not positive{lim_note}), "
                     f"{snr_lbl} {result['snr']:.2f}")
    paper = bool(expected) and "flux_jy" in expected
    if compare and paper:
        e_mag, e_err = ab_mag(expected["flux_jy"], expected["flux_error_jy"])
        shift = (result["flux_jy"] - expected["flux_jy"]) / expected["flux_error_jy"]
        pct_err = 100.0 * (result["flux_error_jy"] / expected["flux_error_jy"] - 1.0)
        if abs(pct_err) < 0.005:
            pct_err = 0.0
        if is_sim:
            p_snr = expected.get("paper_snr") or (
                expected["injected_flux_jy"] / expected["flux_error_jy"]
            )
            lines.append(
                f"  paper run: {e_mag:.3f} +- {e_err:.3f} AB mag (this draw; measured-flux S/N "
                f"{expected['snr']:.2f}, Eq. 155 S/N {p_snr:.2f}); differs by {shift:+.3f} sigma "
                f"in flux and {pct_err:+.2f} % in error"
            )
        else:
            lines.append(
                f"  paper:     {e_mag:.3f} +- {e_err:.3f} AB mag, S/N {expected['snr']:.2f}; "
                f"this run differs by {shift:+.3f} sigma in flux and {pct_err:+.2f} % in its error"
            )
    elif paper:
        lines.append("  (not compared with the paper run: it used a "
                     f"{expected['tile']['L']} x {expected['tile']['L']} tile)")
    if is_sim:
        truth_mag, _ = ab_mag(expected["injected_flux_jy"], 0.0)
        lines.append(f"  injected:  {truth_mag:.3f} AB mag (the simulation's input flux)")
    print("\n".join(lines))
    return dict(result, mag_ab=mag, mag_ab_error=mag_err)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run one of UNDULA's four paper example cases from the command line."
    )
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--size", type=int, default=None,
                        help="tile side in pixels (default: the case's own on the GPU, "
                             f"{CPU_SIZE} on the CPU)")
    parser.add_argument("--data", type=Path, default=HERE / "data",
                        help="the folder holding the case folders (default: examples/data)")
    parser.add_argument("--out", type=Path, default=None,
                        help="a new output folder (default: example_output/CASE_BACKEND_SIZE)")
    args = parser.parse_args(argv)
    try:
        case = Case(args.case, args.data)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    size = case.tile_size(args.backend, args.size)
    out = args.out or Path("example_output") / f"{args.case}_{args.backend}_{size}"
    if out.exists() and any(out.iterdir()):
        parser.error(f"output folder {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    setup_environment(case)
    gpu = args.backend == "gpu"
    config = case.config
    print(f"{args.case}: {config['instrument']} {config['band']}, {config['construction']}, "
          f"{args.backend.upper()}, tile {size} x {size}; output in {out}", flush=True)
    run = run_workflow if config["route"] == "workflow" else run_arrays
    result = run(case.bundle, config, gpu, size, out)
    compare = size == case.paper_size
    result = report(args.case, result, case.expected, compare=compare)
    (out / "example_result.json").write_text(json.dumps(
        dict(case=args.case, backend=args.backend, result=result,
             expected=case.expected if compare else None), indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
