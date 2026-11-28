"""The output of the level-2 workflow (`undula.workflow`).

`_Output` owns one run directory: it publishes the products, the fitted
scene's coefficients and the frozen whitening kernels, and checkpoints the
summary at each step.  The helpers beside it make the per-step records: the
solve summaries (`_mark`, `_solve_summary`, `_step_record`), the units of
each saved array (`_product_header`) and the host copy of a device array
(`_host`).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import socket
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .._atomic import atomic_path

logger = logging.getLogger("undula.workflow")


def _host(a):
    return np.asarray(a.get() if hasattr(a, "get") else a)


def _mark(model) -> int:
    return len(getattr(model, "solve_records", []) or [])


def _solve_summary(model, mark, t0=None) -> dict:
    """Iterations and true residuals of the solves a step appended to
    ``model.solve_records``: ``solves``, ``iterations``,
    ``true_residual_max``, ``converged`` and ``exact`` (False when the step
    reaches beyond the records' history horizon, `solve.SolveRecords`).  A
    `SolveRecords` summarises the step itself (``summary_since``), without
    rebuilding the record list."""
    records = getattr(model, "solve_records", None)
    if records is None:
        records = []
    since = getattr(records, "summary_since", None)
    if callable(since):
        out = dict(since(mark))
    else:                                     # a plain list (stand-ins)
        recs = records[mark:]
        out = dict(solves=len(recs),
                   iterations=int(sum(int(getattr(r, "iterations", 0)) for r in recs)),
                   true_residual_max=(float(max(float(getattr(r, "true_residual", 0.0))
                                                for r in recs)) if recs else None),
                   converged=bool(all(getattr(r, "converged", True) for r in recs)),
                   exact=True)
    if t0 is not None:
        out["seconds"] = time.time() - t0
    return out


def _step_record(rec) -> dict:
    """The per-step entry of ``summary["steps"]``."""
    return {k: rec[k] for k in ("solves", "iterations", "true_residual_max", "converged",
                                "exact", "seconds", "tolerance_min", "tolerance_max") if k in rec}


def _product_header(name, header, cfg):
    """Give each saved array the units of the frame in which it is defined."""
    from astropy import units as u
    from astropy.io import fits

    result = fits.Header(header).copy() if header is not None else fits.Header()
    native = str(cfg.bunit)
    whitened = cfg.science_side_transformation == "scene-independent-whitening"
    # FITS serializes a dimensionless unit as the empty string.
    delivered = "" if whitened else native

    def squared(unit):
        if unit in ("", "1"):
            return ""
        try:
            return (u.Unit(unit)**2).to_string("fits")
        except (ValueError, TypeError):
            return f"({unit})**2"

    if name in ("mask", "detection_map", "covariance_residual"):
        unit = ""
    elif name in ("science_variance_scene_independent", "science_variance_physical"):
        unit = squared(native)
    elif name == "delivered_difference_variance_mc":
        unit = squared(delivered)
    elif name in ("delivered_difference", "difference_bias", "delivered_transient_model",
                  "delivered_transient_residual"):
        unit = delivered
    elif name in ("whitened_science", "whitened_scene_model"):
        unit = ""
    elif name == "photometric_weight":
        # weight x delivered data = the fitted amplitude: a flux density (image
        # unit x steradian; UNDULA takes surface-brightness images only)
        try:
            amplitude = (u.Unit(native) * u.sr).to_string("fits")
        except (ValueError, TypeError):
            amplitude = f"({native}) sr"
        if whitened:
            unit = amplitude
        else:
            unit = "sr"
        result["WGHTUNIT"] = ("amplitude / delivered data",
                              "amplitude: flux density (surface brightness)")
    else:
        unit = result.get("BUNIT", native)
    result["BUNIT"] = (unit, "dimensionless" if not unit else "units of this saved array")
    return result


def _encode_summary(serializable, cache):
    """``json.dumps(serializable, indent=1, default=_json_default)`` byte
    for byte, but each top-level dict/list whose compact encoding reaches
    64 KiB is pretty-encoded once and reused (via ``cache``, keyed by the
    top-level name, holding the sha256 of the compact encoding) while the
    value is unchanged.  The checkpoint writes re-encode an otherwise
    unchanged multi-MB summary dozens of times; the C compact encoder
    makes the change detection cheap.  Byte-identity holds because a
    JSON string never contains a raw newline, so re-indenting a nested
    value's standalone encoding by one space reproduces its depth-1
    encoding exactly.
    """
    from ..io.level2 import _json_default

    pretty_pieces = {}
    rest = {}
    for key, value in serializable.items():
        if isinstance(value, (dict, list)):
            compact = json.dumps(value, default=_json_default,
                                 separators=(",", ":"))
            if len(compact) >= 65536:
                digest = hashlib.sha256(compact.encode()).hexdigest()
                entry = cache.get(key)
                if entry is None or entry[0] != digest:
                    pretty = json.dumps(value, indent=1,
                                        default=_json_default).replace("\n", "\n ")
                    entry = (digest, pretty)
                    cache[key] = entry
                sentinel = f"__undula_summary_{key}_{uuid.uuid4().hex}__"
                pretty_pieces[sentinel] = entry[1]
                rest[key] = sentinel
                continue
        rest[key] = value
    text = json.dumps(rest, indent=1, default=_json_default)
    for sentinel, pretty in pretty_pieces.items():
        text = text.replace(json.dumps(sentinel), pretty)
    return text


class _Output:
    """Own one fresh run directory and checkpoint successfully published artifacts.

    A run accepts a missing or empty directory and claims it with exclusive file
    creation. It never cleans, resumes, or overwrites another run. Each artifact
    is published atomically before entering the saved manifest. Checkpoints are
    stage-level records, not a transaction across all files. An uncatchable kill
    can leave a last ``running`` status and complete but unlisted artifacts.
    Lifecycle completion and numerical convergence are separate properties.
    ``out_dir=None`` retains the in-memory route without filesystem side effects.
    """

    def __init__(self, cfg, out_dir=None):
        self.cfg = cfg
        self.out_dir = out_dir
        self.select = set(cfg.products)
        self.header = None
        self.written = []
        self.artifacts = []
        self._stack = []
        self.summary = dict(run_id=uuid.uuid4().hex, status="running",
                            started_at=self._now(), active_stage=None,
                            last_completed_stage=None)
        # write_summary's per-key cache of large values' pretty encodings:
        # key -> (sha256 of the compact encoding, pretty text)
        self._summary_cache = {}
        if out_dir is not None:
            self._claim_directory(Path(out_dir))

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def _claim_directory(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        if any(directory.iterdir()):
            raise FileExistsError(f"output directory must be new or empty: {directory}")
        marker = directory / ".undula-run"
        try:
            fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as exc:
            raise FileExistsError(
                f"output directory is claimed by another run: {directory}") from exc
        # Another process may have written between the empty check and our claim.
        # Remove only our own claim if that happened; preserve all other contents.
        if any(item != marker for item in directory.iterdir()):
            os.close(fd)
            marker.unlink()
            raise FileExistsError(f"output directory is no longer empty: {directory}")
        with os.fdopen(fd, "w") as handle:
            json.dump(dict(run_id=self.summary["run_id"], pid=os.getpid(),
                           host=socket.gethostname(), started_at=self.summary["started_at"]),
                      handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

    @property
    def steps(self) -> dict:
        return self.summary.setdefault("steps", {})

    def put(self, name, array, header=None):
        """Publish a selected image before recording it in the run manifest."""
        if self.out_dir is None or name not in self.select:
            return
        from ..io.level2 import write_products

        with self.step(f"write_{name}"):
            hdr = _product_header(name, self.header if header is None else header, self.cfg)
            write_products(self.out_dir, {name: (array, hdr)}, select=[name])
            if name not in self.written:
                self.written.append(name)
            self.artifacts.append(f"{name}.fits")

    def put_kernels(self, kernels, V):
        """Publish the actual frozen whitening kernels and their provenance."""
        if self.out_dir is None or "whitening_kernels" not in self.select or kernels is None:
            return
        with self.step("write_whitening_kernels"):
            path = _save_whitening_kernels(Path(self.out_dir) / "whitening_kernels.npz", kernels, V)
            self.written.append("whitening_kernels")
            self.artifacts.append(Path(path).name)
            self.summary.setdefault("products_info", {})["whitening_kernels"] = Path(path).name

    def save_scene(self, model, fit_record):
        """Save a returned fit immediately, before subtraction or later diagnostics.

        Coefficients are the full centered Fourier grid used by ``ModeSet``;
        their sidecar records interpretation, calibration and convergence. This
        preserves a completed fit after a downstream failure. It is not a saved
        solver state, an automatic restart, or a reloadable fitted-model cache.
        """
        modes = model.modes
        coefficients = _host(model.coefficients)
        metadata = dict(
            array="scene_coefficients.npy", shape=list(coefficients.shape),
            dtype=str(coefficients.dtype), L=float(modes.L), cutoff=float(modes.cutoff),
            n_modes=int(modes.n_band),
            layout="centered Fourier grid; frequencies k/L; coefficients outside band are zero",
            tile=self.summary.get("tile"), config=self.summary.get("config"),
            exposures=self.summary.get("exposures"), fit=dict(fit_record),
            construction=self.summary.get("construction"),
            run_id=self.summary["run_id"],
        )
        with self.step("save_scene_coefficients"):
            if self.out_dir is not None:
                from ..io.level2 import _json_default

                destination = Path(self.out_dir)
                with atomic_path(destination / "scene_coefficients.npy") as temporary:
                    with open(temporary, "wb") as handle:
                        np.save(handle, coefficients, allow_pickle=False)
                self.artifacts.append("scene_coefficients.npy")
                with atomic_path(destination / "scene_coefficients.json") as temporary:
                    with open(temporary, "w") as handle:
                        json.dump(metadata, handle, indent=2, default=_json_default)
                        handle.write("\n")
                self.artifacts.append("scene_coefficients.json")
            self.summary["scene_coefficients"] = metadata

    def write_summary(self):
        self.summary["products_written"] = list(self.written)
        self.summary["artifacts_written"] = list(dict.fromkeys(self.artifacts))
        self.summary["updated_at"] = self._now()
        if self.out_dir is None:
            return
        from ..io.level2 import write_summary_text

        # Returned summaries can carry live model handles. They are never disk data.
        serializable = {key: value for key, value in self.summary.items()
                        if not key.startswith("_")}
        write_summary_text(self.out_dir, _encode_summary(serializable, self._summary_cache))

    def checkpoint(self, stage=None):
        """Persist newly attached stage diagnostics after their computation."""
        if stage is not None:
            self.summary["last_completed_stage"] = stage
        self.write_summary()

    @contextlib.contextmanager
    def step(self, name):
        """Record entry, completion or failure without masking an original exception."""
        self._stack.append(name)
        started = time.time()
        rec = self.steps.setdefault(name, {})
        rec.update(status="running", started_at=self._now())
        self.summary["active_stage"] = name
        try:
            self.write_summary()
            yield
            rec = self.steps.setdefault(name, {})
            rec.update(status="complete", finished_at=self._now())
            rec.setdefault("seconds", time.time() - started)
            if self.summary["status"] != "complete":
                self.summary["last_completed_stage"] = name
                self.summary["active_stage"] = self._stack[-2] if len(self._stack) > 1 else None
                self.write_summary()
        except Exception as exc:
            if getattr(exc, "_undula_step_recorded", None) != self.summary["run_id"]:
                rec = dict(self.steps.get(name) or {})
                rec.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                           finished_at=self._now())
                diagnostics = getattr(exc, "diagnostics", None)
                if diagnostics is not None:
                    rec["diagnostics"] = diagnostics
                self.steps[name] = rec
                self.summary.update(status="failed", failed_step=name, active_stage=name)
                try:
                    self.write_summary()
                except Exception as write_error:
                    logger.error("could not checkpoint failed stage %r: %s", name, write_error)
                try:
                    exc._undula_step_recorded = self.summary["run_id"]
                except (AttributeError, TypeError):
                    pass
            raise
        finally:
            self._stack.pop()


def _save_whitening_kernels(path, kernels, V):
    """The frozen kernels behind V-bullet as npz: enough to rebuild the
    `WhiteningTransform` (`load_whitening_kernels`), including the
    correlation-range arrays (`WindowKernels.range_arrays`)."""
    probes = kernels.probes or []
    flat = np.array([[i, int(p[0]), int(p[1])] for i, ps in enumerate(probes) for p in ps],
                    int).reshape(-1, 3)
    with atomic_path(path) as temporary:
        with open(temporary, "wb") as handle:
            np.savez(handle, kernels=kernels.kernels, corrected_kernels=kernels.corrected_kernels,
                     zero_lag_increase=kernels.zero_lag_increase,
                     raw_spectrum_min=kernels.raw_spectrum_min,
                     threshold=kernels.threshold, origins=np.asarray(kernels.origins),
                     sizes=np.asarray(kernels.sizes), shape=np.asarray(kernels.shape),
                     window=int(kernels.window), stride=int(kernels.stride),
                     xi_c=int(kernels.xi_c), pad=int(kernels.pad),
                     valid=np.asarray(V.valid, bool),
                     counts=(kernels.counts if kernels.counts is not None else np.zeros(0)),
                     supplied_lags=kernels.supplied_lags, probes=flat,
                     component=str(kernels.component), source=str(kernels.source),
                     space=str(getattr(kernels, "space", "native")),
                     xi_c_source=str(getattr(kernels, "xi_c_source", "")),
                     xi_c_fraction=float(getattr(kernels, "xi_c_fraction", np.nan) or np.nan),
                     **kernels.range_arrays())
    return path
