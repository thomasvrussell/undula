"""Helpers for UNDULA's example notebooks and for ``run_example.py``.

The four notebooks in this folder reproduce the paper's demonstrations; they call UNDULA directly
and use this module only for the data folders (``examples/data/<case>/``), the Roman array route
(`RomanArrays`, `prebuild_responses`) and the figures. ``run_example.py`` runs a whole case from the
command line with the same code (``main`` below).

The JWST cases go through the Level-2 workflow (`undula.workflow`), which reads calibrated files.
The Roman cases build the exposures from arrays (`undula.ReferenceExposure`, `ScienceExposure`) and
call the fit, the subtraction, the whitening and the photometry one by one: the route for data that
does not come as JWST-style files.

``--backend cpu`` (the default) runs a case on a 128 x 128 tile with all its exposures, unless
``--size`` says otherwise; ``--backend gpu`` (an NVIDIA GPU with CUDA 12 and the ``gpu`` extra) runs
it at the paper's 512 x 512. A smaller tile is a slightly different measurement of the same
supernova (for the paper cases, within a few hundredths of its error), so only a run at the paper's
size is compared with the paper's numbers. Nothing here imports numpy or UNDULA at import time, so
`setup_environment` can set the process environment first.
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
    """One example case: its data folder, its settings (``config.json``) and the paper's numbers
    (``expected.json``)."""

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
    """Process settings the paper runs used, set before UNDULA is imported: one BLAS thread (UNDULA
    warns about threaded OpenBLAS) and at most two concurrent GPU transforms (a 40 GB GPU otherwise
    runs out of memory in the JWST joint case). Neither changes a number."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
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
    if size != values["L"]:
        values.update(L=size, window=min(values["window"], size),
                      window_min=min(values["window_min"], size))
    products = [p for p in values["products"] if p != "delivered_difference_variance_mc"]
    if variance_map:
        products.append("delivered_difference_variance_mc")
    values.update(products=products, leverage_n_mc=16 if leverage else 0,
                  whitening_check=bool(whitening_check))
    cfg = WorkflowConfig(**values)
    references = [spec(e) for e in config["references"]]
    sciences = [spec(e) for e in config["sciences"]]
    return cfg, references, sciences, spec(config["target"])


class astropy_warnings_unlogged:
    """Run UNDULA's Level-2 workflow with astropy's warnings logger switched off.

    The workflow loads exposures on worker threads. Astropy's warnings logger looks up the module
    of each warning by walking ``sys.modules``, which the threads change while they import: in a
    Jupyter kernel that raises "dictionary changed size during iteration". The paper's JWST pipeline
    switched the logger off the same way; warnings still show, through Python's own handler."""

    def __enter__(self):
        import warnings

        from astropy import log
        self._log = log
        self._restore = (log.warnings_logging_enabled()
                         and warnings.showwarning == log._showwarning)
        if self._restore:
            log.disable_warnings_logging()
        return self

    def __exit__(self, *exc):
        if self._restore:
            self._log.enable_warnings_logging()
        return False


def workflow_images(out):
    """The 2-D products a workflow run wrote (FITS, NaN where nothing is delivered) and the WCS of
    the science cutout."""
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    images = {}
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


def run_workflow(bundle, config, gpu, size, out):
    from undula.workflow import run_joint, run_reference_only
    case = Case(Path(bundle).name, Path(bundle).parent)
    cfg, references, sciences, target = workflow_inputs(case, gpu, size)
    with astropy_warnings_unlogged():
        if config["construction"] == "joint":
            summary = run_joint(cfg, references, sciences, target, str(out))
        else:
            summary = run_reference_only(cfg, references, target, str(out))
    x0 = summary["photometry"]["x0"]
    return dict(flux_jy=x0["flux_jy"], flux_error_jy=x0["fluxerr_jy"], snr=x0["snr"],
                retention=x0["zeta"], position_plane=summary["x0"]["plane"],
                fit_converged=bool(summary["fit"]["converged"]), tile_size=cfg.L,
                seconds=summary.get("total_seconds"))


# ------------------------------------------------------- the array route (Roman arrays)
class RomanArrays:
    """The exposures of a Roman bundle on one north-up tile, built as the paper's Roman demo builds
    them: references through the pixels that land on the tile, the differenced science exposure as
    a square box on its own grid, every PSF from the raw WFI grid through UNDULA's WFI recipe."""

    def __init__(self, bundle, config, gpu, size):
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
        self.shape = self.images.shape[1:]
        tile = config["tile"]
        self.L = int(size)
        self.box = min(int(config["science_box"]), self.L)
        self.tile = TileDefinition(float(tile["ra"]), float(tile["dec"]),
                                   float(tile["pixel_scale"]), self.L, 0.0)
        self.modes = undula.ModeSet(L=self.L, cutoff=float(tile["cutoff"]))
        self.grids = {}

    def wcs(self, k):
        from astropy.io import fits
        from astropy.wcs import WCS
        w = WCS(fits.Header.fromstring(self.headers[self.row[k]], sep="\n"))
        w.array_shape = self.shape
        return w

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
        if name not in self.grids:
            self.grids[name] = read_epsf_grid(str(self.bundle / name))
        return self.grids[name]

    def transfer(self, k, name, geometry, sub=None):
        from undula.io.level2 import epsf_transfer_from_grid
        psf = self.config["psf"]
        ox, oy = (float(v) for v in self.det_offset[self.row[k]])
        if sub is not None:
            ox, oy = ox + sub[0], oy + sub[1]
        tr, _ = epsf_transfer_from_grid(
            self.grid(name), geometry, charge_diffusion=psf["charge_diffusion"],
            detector_offset=(ox, oy), extrapolation="nearest",
            source_field_bounds=psf["source_field_bounds"], rank=int(psf["rank"]),
            tol=float(psf["tol"]), build_grid=int(psf["build_grid"]))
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


def prebuild_responses(A, exposures, xp, workers=8):
    """Build every exposure's PSF responses on worker threads before the fit asks for them, as
    the paper's Roman pipeline does; each response is kept by its transfer, so the fit reuses it.
    One lock per exposure: its static and transient families share one WCS, whose evaluation is
    not thread-safe. Changes the run time, not a number."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    from threading import RLock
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

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(build, jobs))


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
    print(f"  {len(references)} references and {max(len(sciences), 1)} science exposures "
          f"placed [{time.time() - t0:.0f} s]", flush=True)
    prebuild_responses(A, references + (sciences or [science]), xp)
    print(f"  PSF responses built [{time.time() - t0:.0f} s]", flush=True)
    if config["construction"] == "joint":
        model = undula.fit_joint(A.modes, references, sciences, position, fit_config, xp=xp)
    else:
        model = undula.fit_reference(A.modes, references, fit_config, xp=xp)
    print(f"  scene fit done, converged {bool(model.fit_converged)} [{time.time() - t0:.0f} s]",
          flush=True)
    diff = undula.subtract(model, science)
    p = config["photometry"]
    tol, maxiter = float(p["tol"]), int(p["maxiter"])
    valid = np.asarray(diff.science.noise.mask, bool).ravel()
    kernels = undula.probe_local_covariance(diff, xi_c=p["xi_c"], window=min(int(p["window"]), A.L),
                                            n_probe=int(p["n_probe"]), tol=tol, maxiter=maxiter)
    V = undula.WhiteningTransform(kernels, valid=valid)
    covariance = undula.PhysicalDifferenceCovariance(diff, tol=tol, maxiter=maxiter)
    weight, _ = undula.support_weight(diff, position, covariance, transform=V,
                                      radius=p.get("support_radius"),
                                      iterations=int(p["support_iterations"]), details={})
    variance, variance_info = undula.physical_flux_variance(diff, weight, transform=V, tol=tol,
                                                            maxiter=maxiter)
    retention, _ = undula.physical_retention(diff, position, weight, transform=V,
                                             variance=variance, variance_info=variance_info,
                                             tol=tol, maxiter=maxiter)
    native = np.where(valid, np.asarray(diff.difference, float).ravel(), 0.0)
    delivered = np.asarray(V.apply(native), float)
    flux_mjy = float(weight @ delivered)                 # images in MJy/sr: the flux is in MJy
    sigma_mjy = float(np.sqrt(variance))
    write_array_products(out, A, diff, valid, native, delivered, weight, target)
    return dict(flux_jy=flux_mjy * 1e6, flux_error_jy=sigma_mjy * 1e6, snr=flux_mjy / sigma_mjy,
                retention=float(retention), position_plane=position.tolist(),
                fit_converged=bool(model.fit_converged), tile_size=A.L,
                seconds=time.time() - t0)


def write_array_products(out, A, diff, valid, native, delivered, weight, target):
    """The native and delivered differences and the photometric weight, on the science box."""
    import numpy as np
    from astropy.io import fits
    ny, nx = diff.shape
    _, wsub, _ = A.science_box(target)
    header = wsub.to_header(relax=True)
    header["BUNIT"] = ("MJy/sr", "the difference images; the weight is dimensionless per sr")
    for name, values in (("native_difference", native), ("delivered_difference", delivered),
                         ("photometric_weight", weight)):
        image = np.where(valid.reshape(ny, nx), np.asarray(values, float).reshape(ny, nx), np.nan)
        fits.PrimaryHDU(image, header=header).writeto(Path(out) / f"{name}.fits")


# ------------------------------------------------------------------------ figures
def sky_to_pixel(wcs, ra, dec):
    """The (x, y) pixel of a sky position on an image's own grid (0-based)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    x, y = wcs.world_to_pixel(SkyCoord(float(ra) * u.deg, float(dec) * u.deg))
    return float(x), float(y)


def show_images(panels, center, stamp=41, title=None, dpi=100):
    """Each panel on its whole grid (top row, drawn at screen resolution) and as a ``stamp`` x
    ``stamp`` cut around ``center`` (bottom row, every pixel kept). ``panels``: (label, 2-D array,
    kind) with kind "exposure" (an image that reads as an exposure: grayscale, linear, DS9 zscale
    limits from the whole image) or "derived" (a derived map: diverging colours centred on zero,
    with a colour bar). A thin ring marks the transient."""
    import matplotlib.pyplot as plt
    import numpy as np
    from astropy.visualization import ZScaleInterval
    from matplotlib.patches import Circle
    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(3.3 * n, 6.6), dpi=dpi, squeeze=False)
    cx, cy = center
    h = stamp // 2
    x0, y0 = int(round(cx)) - h, int(round(cy)) - h
    for j, (label, image, kind) in enumerate(panels):
        image = np.asarray(image, float)
        finite = image[np.isfinite(image)]
        if kind == "exposure":
            vmin, vmax = ZScaleInterval(contrast=0.25).get_limits(finite)
            style = dict(cmap="gray", vmin=vmin, vmax=vmax)
        else:
            limit = float(np.nanmax(np.abs(finite))) if finite.size else 1.0
            style = dict(cmap="RdBu_r", vmin=-limit, vmax=limit)
        cut = image[max(y0, 0):y0 + stamp, max(x0, 0):x0 + stamp]
        for row, (data, origin, ring) in enumerate(((image, (0, 0), 6.0),
                                                     (cut, (max(x0, 0), max(y0, 0)), 3.0))):
            ax = axes[row, j]
            ny, nx = data.shape
            ox, oy = origin
            shown = ax.imshow(data, origin="lower", interpolation="nearest",
                              extent=(ox - 0.5, ox + nx - 0.5, oy - 0.5, oy + ny - 0.5), **style)
            ax.add_patch(Circle((cx, cy), ring, fill=False, lw=0.8, color="tab:orange"))
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(label, fontsize=10)
            if kind != "exposure":
                fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.02)
        axes[1, j].set_xlabel(f"{stamp} x {stamp} pixels around the transient", fontsize=8)
    axes[0, 0].set_ylabel("whole tile (screen resolution)", fontsize=8)
    axes[1, 0].set_ylabel("every pixel kept", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    plt.show()


def show_map(image, label, center=None, units="", dpi=100):
    """A derived map (not an exposure): sequential colours with a labelled colour bar."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=dpi)
    shown = ax.imshow(np.asarray(image, float), origin="lower", interpolation="nearest",
                      cmap="viridis")
    if center is not None:
        ax.add_patch(Circle(center, 6.0, fill=False, lw=0.8, color="tab:orange"))
    ax.set_title(label, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.02, label=units)
    fig.tight_layout()
    plt.show()


# ------------------------------------------------------------------------- report
def report(case, result, expected, compare):
    mag, mag_err = ab_mag(result["flux_jy"], result["flux_error_jy"])
    lines = [f"{case}: tile {result['tile_size']} x {result['tile_size']}, fit converged "
             f"{result['fit_converged']}, {result['seconds']:.0f} s"]
    if mag is not None:
        lines.append(f"  transient: {mag:.3f} +- {mag_err:.3f} AB mag "
                     f"({result['flux_jy'] * 1e9:.3f} +- {result['flux_error_jy'] * 1e9:.3f} nJy), "
                     f"S/N {result['snr']:.2f}, retention {result['retention']:.4f}")
    else:
        lines.append(f"  transient: flux {result['flux_jy'] * 1e9:.3f} +- "
                     f"{result['flux_error_jy'] * 1e9:.3f} nJy (not positive), "
                     f"S/N {result['snr']:.2f}")
    paper = bool(expected) and "flux_jy" in expected
    if compare and paper:
        e_mag, e_err = ab_mag(expected["flux_jy"], expected["flux_error_jy"])
        shift = (result["flux_jy"] - expected["flux_jy"]) / expected["flux_error_jy"]
        error_ratio = result["flux_error_jy"] / expected["flux_error_jy"] - 1.0
        lines.append(f"  paper:     {e_mag:.3f} +- {e_err:.3f} AB mag, S/N {expected['snr']:.2f}; "
                     f"this run differs by {shift:+.3f} sigma in flux and "
                     f"{100 * error_ratio:+.2f} % in its error")
    elif paper:
        lines.append("  (not compared with the paper: the paper ran this case on a "
                     f"{expected['tile']['L']} x {expected['tile']['L']} tile)")
    if expected and "injected_flux_jy" in expected:
        truth_mag, _ = ab_mag(expected["injected_flux_jy"], 0.0)
        lines.append(f"  injected:  {truth_mag:.3f} AB mag (the simulation's input flux)")
    print("\n".join(lines))
    return dict(result, mag_ab=mag, mag_ab_error=mag_err)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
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
    bundle = args.data / args.case
    if not (bundle / "config.json").is_file():
        parser.error(f"no data for {args.case} in {args.data}: see examples/README.md")
    config = json.loads((bundle / "config.json").read_text())
    expected_path = bundle / "expected.json"
    expected = json.loads(expected_path.read_text()) if expected_path.is_file() else None
    own_size = int(config["tile"]["L"] if config["route"] == "arrays" else config["workflow"]["L"])
    size = args.size or (own_size if args.backend == "gpu" else min(CPU_SIZE, own_size))
    out = args.out or Path("example_output") / f"{args.case}_{args.backend}_{size}"
    if out.exists() and any(out.iterdir()):
        parser.error(f"output folder {out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    # Process settings the paper runs used, before UNDULA is imported: one BLAS thread (UNDULA
    # warns about threaded OpenBLAS) and, for the JWST joint case, at most two concurrent GPU
    # transforms (a 40 GB GPU otherwise runs out of memory). Neither changes a number.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    for key, value in (config.get("environment") or {}).items():
        os.environ.setdefault(key, str(value))
    gpu = args.backend == "gpu"
    print(f"{args.case}: {config['instrument']} {config['band']}, {config['construction']}, "
          f"{args.backend.upper()}, tile {size} x {size}; output in {out}", flush=True)
    run = run_workflow if config["route"] == "workflow" else run_arrays
    result = run(bundle, config, gpu, size, out)
    result = report(args.case, result, expected, compare=(size == own_size))
    (out / "example_result.json").write_text(json.dumps(
        dict(case=args.case, backend=args.backend, result=result,
             expected=expected if size == own_size else None), indent=1, default=float) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
