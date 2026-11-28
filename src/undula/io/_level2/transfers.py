"""The PSF transfer builders (`undula.io.level2`).

`epsf_transfer_from_stamp`, the PSF grids (`EPSFGrid`, `read_epsf_grid`), the
reference chief-ray projection reconstructed from the WCS and the WCS offset
vector (`reference_chief_ray_geometry`), `epsf_transfer_from_grid` and the
dispatcher `epsf_transfer_for_exposure`.  These functions look their helpers
up in this module, so a test that replaces a helper of theirs patches this
module (``undula.io._level2.transfers``, bound as
``undula.io.level2.transfers``); the workflow calls them through
``undula.io.level2``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

import numpy as np

from ...response import _sampling_xy
from ..adapters import effective_psf
from .stamps import (
    _DETECTOR_EXTENSIONS,
    _OPTICS_EXTENSIONS,
    STAMP_SUM_MAX,
    _calibration_position,
    _check_charge_diffusion,
    _fits_psf_grid,
    _header_record,
    _header_value,
    _image_psf_like,
    _meta_value,
    _normalization,
    _photutils_oversampling,
    _prepared_input,
    _prepared_transfer,
    _reload_prepared,
    _resolve_pixel_integrated,
    _resolve_psf_gauge,
    _resolve_wcs_position_type,
    _sampling_record,
    _stamp_hdu,
    _stpsf_product,
    _warn_detector_sampled,
)

logger = logging.getLogger("undula.io.level2")


def _single_stamp(stamp, oversample, extname):
    """One stamp and its convention (the ePSF convention rule in `undula.io._level2.stamps`,
    block comment 'ePSF models') from any single-stamp input: a 2-d array, a FITS file (a
    calc_psf extension, or a
    psf_grid of ONE fiducial), a photutils ImagePSF-like object, or a one-
    fiducial grid (EPSFGrid, GriddedPSFModel, mapping)."""
    out = dict(source=str(stamp) if isinstance(stamp, (str, os.PathLike)) else type(stamp).__name__,
               header=None, primary=None, ext=extname, convention="arrays",
               source_pi=None, storage_scale=1.0, origin=None, oversample=oversample)
    grid = None
    from ..stpsf import PreparedSTPSF
    if isinstance(stamp, PreparedSTPSF):
        out.update(st=stamp.stamp, oversample=stamp.oversample, origin=stamp.origin,
                   header=stamp.header, ext="PREPARED", convention="stpsf-prepared",
                   source_pi=True, preparation=stamp.metadata)
        return out
    if isinstance(stamp, (str, os.PathLike)):
        path = str(stamp)
        if path.endswith(".npz") or _fits_psf_grid(path, extname):
            grid = read_epsf_grid(path, extname=extname)
        else:
            st, header, primary, ext = _stamp_hdu(path, extname)
            osv = _header_value("OVERSAMP", header, primary)
            out.update(st=st, header=header, primary=primary, ext=ext,
                       oversample=int(osv or oversample))
            if ext in _OPTICS_EXTENSIONS + _DETECTOR_EXTENSIONS:
                out.update(convention="stpsf-calc-psf",
                           source_pi=ext in _DETECTOR_EXTENSIONS)
            return out
    elif isinstance(stamp, EPSFGrid) or hasattr(stamp, "grid_xypos") or \
            (hasattr(stamp, "keys") and "grid_x" in stamp):
        grid = read_epsf_grid(stamp)
    elif _image_psf_like(stamp):
        osf, scale = _photutils_oversampling(stamp, None, type(stamp).__name__)
        o = getattr(stamp, "origin", None)
        out.update(st=np.asarray(stamp.data, float) / scale, oversample=osf,
                   header=dict(getattr(stamp, "meta", None) or {}), convention="photutils",
                   source_pi=True, storage_scale=scale,
                   origin=None if o is None else (float(o[0]), float(o[1])))
        return out
    if grid is not None:
        if grid.stamps.shape[:2] != (1, 1):
            raise ValueError(
                f"{grid.source}: an ePSF grid of {grid.stamps.shape[0]} x "
                f"{grid.stamps.shape[1]} fiducials describes a spatially varying PSF; "
                "use epsf_transfer_from_grid")
        out.update(st=np.asarray(grid.stamps[0, 0], float), oversample=grid.oversample,
                   header=grid.header, ext=("PREPARED" if grid.convention == "stpsf-prepared" else
                                               grid.extname or _meta_value(grid.header, "EXTNAME")),
                   convention=grid.convention,
                   source_pi=grid.pixel_integrated, storage_scale=grid.storage_scale,
                   preparation=grid.preparation)
        return out
    out["st"] = np.asarray(stamp, float)
    return out


def epsf_transfer_from_stamp(
    stamp, oversample=None, pixel_integrated=None, charge_diffusion=None,
    extname=None, stamp_normalization="preserve", stamp_sum_max=STAMP_SUM_MAX,
    *, psf_gauge=None,
    wcs_position_type=None, geometry=None, source_position=None,
    rank=None, tol=1e-4, build_grid=12,
):
    """Construct a constant response on the reference chief-ray projection.

    A raw stamp receives the pixel window once. The source position stays at
    the exact array centre and the finite amplitude is kept. No centroid is
    measured here: the WCS offset vector is measured on the stamps of the WCS
    reference stars' spectral shape (`reference_chief_ray_geometry`), never by
    this builder of one spectral family, and ``geometry`` must already be of
    WCS position type "chief-ray".

    A raw STPSF stamp goes to its instrument's recipe (the note's Figure 8):
    a NIRCam OVERDIST to `undula.io.prepare_stpsf_overdist`, a WFI OVERSAMP
    to `undula.io.prepare_stpsf_roman`, which receives ``charge_diffusion``
    as its charge diffusion C ("openuniverse", a Gaussian specification, a
    fixed kernel, or None).  A WFI OVERDIST is refused.
    """
    ready = _prepared_input(stamp)
    if ready is not None:
        return _reload_prepared(
            ready,
            geometry,
            psf_gauge=psf_gauge,
            wcs_position_type=wcs_position_type,
            pixel_integrated=pixel_integrated,
            charge_diffusion=charge_diffusion,
            stamp_normalization=stamp_normalization,
            rank=rank,
            tol=tol,
            build_grid=build_grid,
            oversample=oversample,
            source_position=source_position,
        )
    src = _single_stamp(stamp, 4 if oversample is None else oversample, extname)
    st, oversample, ext = src["st"], src["oversample"], src["ext"]
    if st.ndim != 2 or not np.all(np.isfinite(st)):
        raise ValueError("PSF stamp must be two-dimensional and contain no non-finite samples")
    declared = pixel_integrated
    integrated = _resolve_pixel_integrated(
        declared, src["source_pi"], src["convention"], ext, "stamp")
    _check_charge_diffusion(charge_diffusion, integrated, "stamp")
    detector_sampled = _warn_detector_sampled(ext, oversample, integrated)
    normaliz = _meta_value(src["header"], "NORMALIZ") or _meta_value(src["primary"], "NORMALIZ")
    stpsf = _stpsf_product(src["header"], src["primary"])
    _normalization(st.sum(), normaliz, stamp_normalization, stamp_sum_max,
                   "stamp", stpsf=stpsf is not None)
    input_gauge, gauge_source = _resolve_psf_gauge(psf_gauge, stpsf, "stamp")
    _require_chief_ray(wcs_position_type, geometry)
    physical = src.get("preparation")
    origin = src["origin"]
    hd = dict(src["primary"] or {})
    hd.update(dict(src["header"] or {}))
    wfi = src["convention"] != "stpsf-prepared" and _raw_wfi_stamp(stpsf, ext, hd)
    if stpsf is not None and str(ext).upper() == "OVERDIST":
        if integrated or charge_diffusion is not None:
            raise ValueError("raw OVERDIST must retain supplied detector effects "
                             "and be integrated exactly once")
        from ..stpsf import prepare_stpsf_overdist
        p1 = prepare_stpsf_overdist(st, hd)
        eff, oversample, physical, origin = p1.stamp, p1.oversample, p1.metadata, p1.origin
    elif wfi:
        if integrated:
            raise ValueError("raw WFI OVERSAMP has no pixel window: the WFI recipe applies it "
                             "exactly once")
        from ..stpsf_roman import prepare_stpsf_roman
        p1 = prepare_stpsf_roman(st, hd, diffusion=_wfi_diffusion(charge_diffusion))
        eff, oversample, physical, origin = p1.stamp, p1.oversample, p1.metadata, p1.origin
    else:
        eff = st if integrated else effective_psf(st, oversample, charge_diffusion=charge_diffusion)
        if physical is None:
            physical = dict(
                preparation=("declared integrated profile" if integrated
                             else "detector-profile native box"),
                input_convention=src["convention"],
                integration_state="native-pixel-integrated",
                integration_applied_here=not bool(integrated),
                detector_effects="retained as supplied",
                extra_charge_diffusion_native_pixels=charge_diffusion,
                finite_normalization=False,
                physical_calibration_validated=False if stpsf is not None else None)
        if origin is not None:
            origin = np.asarray(origin) + (np.asarray(eff.shape[::-1]) - st.shape[::-1]) / 2
    position = _calibration_position(source_position, physical, hd, geometry)
    from ...preparation import prepare_response
    prepared = prepare_response(eff, oversample, origins=origin, source_positions=position)
    prepared.metadata.update(physical_preparation=physical,
        source=src["source"], source_header=_header_record(hd), source_convention=src["convention"],
        storage_scale=src["storage_scale"],
        original_sum=float(st.sum()), finite_normalization=False,
        geometric_solid_angle_provenance=None if geometry is None else geometry.area_provenance)
    tr, info = _prepared_transfer(prepared, geometry,
                                 rank=rank, tol=tol, build_grid=build_grid)
    info.update(source=src["source"], input_psf_gauge=input_gauge,
                input_psf_gauge_source=gauge_source, stpsf_product=stpsf,
                stpsf=bool(stpsf or normaliz),
                shape=list(st.shape), pixel_integrated_input=bool(integrated),
                pixel_integrated_declared=declared, detector_sampled_warning=bool(detector_sampled),
                stamp_sum=float(st.sum()), stamp_sum_max=stamp_sum_max,
                storage_scale=src["storage_scale"], normaliz=normaliz, extname=ext)
    return tr, info


@dataclass
class EPSFGrid:
    """A grid of oversampled PSF stamps at fiducial DETECTOR positions (the
    STPSF ``psf_grid`` / photutils GriddedPSFModel content), in UNDULA's
    stamp convention (see the ePSF convention rule in `undula.io._level2.stamps`,
    block comment 'ePSF models').

    stamps : (len(grid_y), len(grid_x), ny, nx), each stamp the ePSF density x
    the cell area, so it sums to the energy it encloses; grid_x / grid_y : the
    fiducial detector pixel positions (0-based, full-detector frame, the
    SCI array orientation); oversample; header : the FITS header or the
    model's meta (NORMALIZ, DETECTOR, FILTER, ...); convention : the storage
    convention the stamps were read from ("stpsf-psf-grid", "photutils",
    "arrays", "stpsf-calc-psf" (raw optics-level stamps, not pixel-integrated),
    "stpsf-prepared"); pixel_integrated : True when that convention fixes the stamps
    as pixel-integrated ePSFs, None when the caller declares it (arrays);
    storage_scale : the factor the source convention carried and the reader
    divided out (oversample^2 for STPSF psf_grid and photutils, else 1)."""

    stamps: np.ndarray
    grid_x: np.ndarray
    grid_y: np.ndarray
    oversample: float
    header: object = None
    source: str = ""
    extname: str | None = None
    convention: str = "arrays"
    pixel_integrated: bool | None = None
    storage_scale: float = 1.0
    preparation: dict | None = None

    @property
    def normaliz(self):
        """The STPSF NORMALIZ value (case-insensitive key, a (value, comment)
        tuple unwrapped), or None."""
        return _meta_value(self.header, "NORMALIZ")


def _tensor_grid(cube, xy, source):
    """(ny_g, nx_g, ny, nx) stamps from a list of stamps at (x, y) positions,
    which must form a full tensor grid (bilinear interpolation needs one)."""
    cube = np.asarray(cube, float)
    xy = np.asarray(xy, float)
    if cube.ndim != 3 or xy.shape != (cube.shape[0], 2):
        raise ValueError(f"{source}: need (N, ny, nx) stamps and (N, 2) positions, got "
                         f"{cube.shape} and {xy.shape}")
    xs, ys = np.unique(xy[:, 0]), np.unique(xy[:, 1])
    if xs.size * ys.size != cube.shape[0]:
        raise ValueError(f"{source}: the {cube.shape[0]} fiducial positions do not form a "
                         f"tensor grid ({xs.size} x values, {ys.size} y values)")
    out = np.full((ys.size, xs.size) + cube.shape[1:], np.nan)
    seen = np.zeros((ys.size, xs.size), bool)
    for k, (x, y) in enumerate(xy):
        i, j = int(np.searchsorted(ys, y)), int(np.searchsorted(xs, x))
        if seen[i, j]:
            raise ValueError(f"{source}: duplicate fiducial position ({x:g}, {y:g})")
        seen[i, j] = True
        out[i, j] = cube[k]
    return out, xs, ys


def read_epsf_grid(source, *, extname=None, oversample=None) -> EPSFGrid:
    """An `EPSFGrid` in UNDULA's stamp convention from any supported layout
    (see the ePSF convention rules in `undula.io._level2.stamps`):

    * an STPSF ``psf_grid`` FITS file: a (N, ny, nx) cube (the HDU carrying
      the ``DET_YX{i}`` keys, or ``extname``) with ``DET_YX{i}`` = "(y, x)"
      (0-based detector pixels) and ``OVERSAMP``.  As STPSF writes it, slab k
      is the fiducial at the k-th position of the (y, x)-sorted DET_YX set
      (y first), NOT the position of DET_YX{k}: the file stores the photutils
      model's sorted data under keys in STPSF's computation order.  This is
      the pairing used by webbpsf_reader through photutils 3.0. It holds
      for an STPSF 2.1.0 grid and for custom, non-square location lists.
      The stamps are pixel-integrated and divided by oversample^2;
    * a photutils ``GriddedPSFModel`` (``data``, ``grid_xypos``,
      ``oversampling``, ``meta``): pixel-integrated, divided by the product of
      the oversampling factors;
    * a mapping or ``.npz`` with ``stamps`` (ny_g, nx_g, ny, nx), ``grid_x``,
      ``grid_y``, ``oversample`` and optional ``pixel_integrated`` /
      ``normaliz``, as given;
    * a tuple ``(stamps, grid_x, grid_y, oversample)``, or an EPSFGrid.
    """
    if isinstance(source, EPSFGrid):
        return source
    if isinstance(source, (str, os.PathLike)):
        path = str(source)
        if path.endswith(".npz"):
            with np.load(path, allow_pickle=False) as d:
                return _grid_from_mapping({k: d[k] for k in d.files}, path, oversample)
        return _grid_from_psf_grid_fits(path, extname, oversample)
    if hasattr(source, "grid_xypos") and hasattr(source, "data"):
        osf, scale = _photutils_oversampling(source, oversample, "GriddedPSFModel")
        stamps, gx, gy = _tensor_grid(np.asarray(source.data, float) / scale,
                                      source.grid_xypos, "GriddedPSFModel")
        meta = dict(getattr(source, "meta", None) or {})
        return EPSFGrid(stamps, gx, gy, osf, meta, "GriddedPSFModel", None,
                        convention="photutils", pixel_integrated=True, storage_scale=scale)
    if isinstance(source, tuple) and len(source) == 4:
        stamps, gx, gy, os_ = source
        return EPSFGrid(np.asarray(stamps, float), np.asarray(gx, float),
                        np.asarray(gy, float), _sampling_record(os_), None, "arrays")
    if hasattr(source, "keys"):
        return _grid_from_mapping(source, "mapping", oversample)
    raise TypeError(f"cannot read an ePSF grid from {type(source).__name__}")


def _grid_from_psf_grid_fits(path, extname, oversample):
    """The STPSF psf_grid FITS layout (see `read_epsf_grid`)."""
    from astropy.io import fits

    with fits.open(path, memmap=False) as h:
        if extname is not None:
            hd = h[extname]
        else:
            hd = next((x for x in h if x.data is not None and "DET_YX0" in x.header), None)
            if hd is None:
                hd = next((x for x in h if x.data is not None and np.ndim(x.data) == 3), None)
            if hd is None:
                raise ValueError(f"{path}: no ePSF grid (an HDU with DET_YX keys or a cube)")
        cube = np.array(hd.data, float)
        header = hd.header.copy()
        primary = h[0].header.copy()
        name = (hd.name or "").upper()
    if cube.ndim == 2:
        cube = cube[None]                  # a one-fiducial grid written as an image
    if cube.ndim != 3:
        raise ValueError(f"{path}: an ePSF grid cube must be (N, ny, nx), got {cube.shape}")
    n = cube.shape[0]
    xy = []
    for i in range(n):
        v = _header_value(f"DET_YX{i}", header, primary)
        if v is None:
            raise ValueError(f"{path}: no DET_YX{i} key (the STPSF psf_grid layout "
                             "stores each PSF's (y, x) detector position there)")
        yx = [float(t) for t in str(v).strip().strip("()[]").split(",")]
        if len(yx) != 2:
            raise ValueError(f"{path}: DET_YX{i} = {v!r} is not a '(y, x)' pair")
        xy.append((yx[1], yx[0]))
    if _header_value(f"DET_YX{n}", header, primary) is not None:
        raise ValueError(f"{path}: more DET_YX keys than the {n} planes of the cube")
    npsf = _header_value("NUM_PSFS", header, primary)
    if npsf is not None and int(npsf) != n:
        raise ValueError(f"{path}: NUM_PSFS = {npsf} but the cube has {n} planes")
    os_ = oversample if oversample is not None else _header_value("OVERSAMP", header, primary)
    if os_ is None:
        raise ValueError(f"{path}: no OVERSAMP key; pass oversample=")
    xy = np.asarray(xy, float)
    # slab k <-> the k-th position sorted by (y, x), y first (photutils'
    # GriddedPSFModel order, which STPSF's writeto stores; module rule above)
    xy_slab = xy[np.lexsort((xy[:, 0], xy[:, 1]))]
    scale = float(os_) ** 2
    stamps, gx, gy = _tensor_grid(cube / scale, xy_slab, path)
    merged = primary.copy()
    if hd is not None and header is not primary:
        merged.update(header)
    logger.info("read_epsf_grid: %s, %d x %d STPSF psf_grid fiducials at oversampling %s "
                "(stamps / oversample^2, pixel-integrated)", os.path.basename(path),
                gy.size, gx.size, float(os_))
    return EPSFGrid(stamps, gx, gy, float(os_), merged, path, name,
                    convention="stpsf-psf-grid", pixel_integrated=True, storage_scale=scale)


def _grid_from_mapping(d, source, oversample):
    for k in ("stamps", "grid_x", "grid_y"):
        if k not in d:
            raise ValueError(f"{source}: an ePSF grid needs {k!r}")
    os_ = oversample if oversample is not None else d.get("oversample")
    if os_ is None:
        raise ValueError(f"{source}: no oversample; pass oversample=")
    hdr = (json.loads(str(np.asarray(d["header_json"]))) if "header_json" in d
           else dict(d.get("header") or {}))
    for k in ("normaliz", "NORMALIZ"):
        if k in d:
            v = str(np.asarray(d[k]))
            if v not in ("", "None"):
                hdr["NORMALIZ"] = v
    pix = None
    if "pixel_integrated" in d:
        pix = bool(np.asarray(d["pixel_integrated"]))
    return EPSFGrid(np.asarray(d["stamps"], float), np.asarray(d["grid_x"], float),
                    np.asarray(d["grid_y"], float), _sampling_record(os_),
                    hdr or None, source, _meta_value(hdr,"EXTNAME"),
                    convention=str(np.asarray(d.get("convention","arrays"))), pixel_integrated=pix,
                    preparation=(json.loads(str(np.asarray(d["preparation_json"])))
                                 if "preparation_json" in d else d.get("preparation")))


def _is_grid(psf) -> bool:
    if isinstance(psf, EPSFGrid) or hasattr(psf, "grid_xypos"):
        return True
    if isinstance(psf, tuple) and len(psf) == 4:
        return True
    if hasattr(psf, "keys"):
        return "grid_x" in psf
    if isinstance(psf, (str, os.PathLike)):
        path = str(psf)
        if path.endswith(".npz"):
            return True
        from astropy.io import fits

        with fits.open(path, memmap=False) as h:
            return any(x.data is not None and np.ndim(x.data) == 3 for x in h) or \
                any("DET_YX0" in x.header for x in h)
    return False


def _raw_wfi_stamp(stpsf, extname, header):
    """Whether an unprepared input is a raw STPSF WFI stamp for the WFI recipe.

    An STPSF product with INSTRUME = WFI and extension OVERSAMP goes to the
    WFI recipe, as a raw NIRCam OVERDIST goes to the NIRCam recipe.  A raw
    WFI OVERDIST is refused: in STPSF 2.3 it holds STPSF's own charge
    diffusion and IPC, beside which the recipe's C would be a second one.
    """
    if stpsf is None or str(_meta_value(header, "INSTRUME") or "").upper() != "WFI":
        return False
    extname = str(extname or "").upper()
    if extname == "OVERDIST":
        raise ValueError(
            "a raw WFI OVERDIST stamp holds STPSF's own charge diffusion and IPC (STPSF 2.3); "
            "the WFI recipe takes the OVERSAMP extension and adds the charge diffusion C once "
            "(extname='OVERSAMP'; for the workflow, WorkflowConfig.stamp_extname)")
    return extname == "OVERSAMP"


def _wfi_diffusion(charge_diffusion):
    """The loaders' ``charge_diffusion``, handed to the WFI recipe as its C.

    The recipe takes "openuniverse", a Gaussian specification ({"kind":
    "gaussian", "sigma_native": ...} or {..., "sigma_arcsec": ...}), a fixed
    kernel ({"kind": "kernel", ...}) or None.  A bare number is refused on
    this route: the recipe would read it in arcsec, the other routes of the
    loaders in native pixels.
    """
    if charge_diffusion is None or isinstance(charge_diffusion, (str, dict)):
        return charge_diffusion
    raise ValueError(
        f"charge_diffusion={charge_diffusion!r}: for a raw WFI OVERSAMP stamp it is the WFI "
        "recipe's charge diffusion C, given as 'openuniverse', {'kind': 'gaussian', "
        "'sigma_native': ...} or {'kind': 'gaussian', 'sigma_arcsec': ...}, a fixed kernel "
        "{'kind': 'kernel', ...}, or None; a bare number would be read in arcsec there and "
        "in native pixels on the other routes")



def _local_optical_grid(grid, geometry, detector_offset=(0.0, 0.0)):
    """Select global field nodes covering the local kernel source envelope.

    No new optical nodes are generated, relabeled or interpolated here. Keep
    both endpoints of every original bilinear cell reached by a source sample.
    The small guard covers pixel-integration padding and numerical build-node
    rounding; it changes preparation cost only, never the retained kernel.
    """
    if geometry is None or geometry.detector_positions is None:
        return grid
    active = geometry.receiver_mask
    if not np.any(active):
        raise ValueError("cannot prepare an optical field for zero valid receivers")
    from dataclasses import replace
    sampling = _sampling_xy(grid.oversample)
    reach = (np.asarray(grid.stamps.shape[-2:][::-1])-1) / (2*sampling) + 4
    u = geometry.detector_positions[active] + np.asarray(detector_offset, float)
    lo, hi = u.min(axis=0)-reach, u.max(axis=0)+reach
    slices=[]
    for k, nodes in enumerate((grid.grid_x, grid.grid_y)):
        nodes=np.asarray(nodes)
        first=max(0,min(len(nodes)-2,int(np.searchsorted(nodes,lo[k],side="right"))-1))
        last=min(len(nodes),max(first+2,int(np.searchsorted(nodes,hi[k],side="left"))+1))
        slices.append(slice(first,last))
    sx,sy=slices
    if sx.start==sy.start==0 and sx.stop==len(grid.grid_x) and sy.stop==len(grid.grid_y):
        return grid
    return replace(grid, stamps=grid.stamps[sy,sx],
                   grid_x=np.asarray(grid.grid_x)[sx], grid_y=np.asarray(grid.grid_y)[sy])


def _require_chief_ray(wcs_position_type, geometry):
    """A PSF family is built only on the reference chief-ray projection."""
    eta_type = _resolve_wcs_position_type(wcs_position_type, geometry)
    if eta_type is not None and eta_type != "chief-ray":
        raise ValueError(
            "the effective PSF stays anchored at the reference chief-ray landing point: for "
            f"a WCS of position type {eta_type!r} reconstruct the reference chief-ray "
            "projection first (reference_chief_ray_geometry) and build the transfer on "
            "that geometry")
    return eta_type


def reference_chief_ray_geometry(geometry, wcs_epsf_grid, *, wcs_gaussian_window_r50=None,
                                 source_field_bounds=None,
                                 pixel_integrated=None, stamp_sum_max=STAMP_SUM_MAX,
                                 extname=None, charge_diffusion=None):
    """An exposure's geometry on the reference chief-ray projection S = W o H.

    ``geometry`` is the exposure placed with its WCS as delivered; its
    ``wcs_position_type`` says what the WCS uses.  For "chief-ray" the WCS is
    the reference chief-ray projection already (eta = r, c = 0) and the
    geometry is returned unchanged.  For a centroid type the WCS offset vector
    c is measured, by that type's estimator, on ``wcs_epsf_grid``, the PSF
    stamps computed for the spectral shape of the WCS reference stars; the
    returned geometry maps a source position r first to eta = r + c(r) and
    then through the WCS, and its type reads "chief-ray".  No array is moved.
    The static and the transient PSF families then use this one geometry.

    wcs_gaussian_window_r50   the window of "gaussian-window-centroid" (see
                    `undula.preparation.measure_wcs_offset_vector`); None
                    takes it from the profile itself

    ``pixel_integrated``, ``stamp_sum_max``, ``extname`` and ``charge_diffusion``
    are the loader options of `epsf_transfer_from_grid`: the grid is prepared
    with them, exactly as a PSF family read from the same grid would be.  The
    workflow passes its configured values so this effective PSF matches the
    static family when both use the same grid without re-applying the pixel
    window to an already pixel-integrated grid.

    Returns (geometry, record).

    Note
    ----
    Figure 7 (a practical recipe for reference chief-ray projection).
      What must be specified to define the WCS W?
        Spectral shape   one shape psi_WCS for the WCS reference stars:
                         ``wcs_epsf_grid`` holds the PSF stamps computed for it
        The type of eta  ``geometry.wcs_position_type``
      The recipe for the WCS offset vector c
        Inputs r, psi_WCS -> e_r; Omega_geo(u).  Profile e_r(u - r)/Omega_geo(u).
        Centroid eta.  Offset c = eta - r.
      Reference Chief-Ray Projection Reconstructed from the WCS and the WCS
      Offset Vector:  H: r -> eta = r + c,  S = W o H.
    """
    from ...geometry import ExposureGeometry, ReferenceChiefRayMapping
    from ...preparation import measure_wcs_offset_vector
    eta_type = geometry.wcs_position_type
    if eta_type == "chief-ray":
        if isinstance(geometry.mapping, ReferenceChiefRayMapping):
            raise ValueError("the reference chief-ray projection has already been reconstructed")
        if wcs_gaussian_window_r50 is not None:
            raise ValueError("wcs_gaussian_window_r50 belongs to "
                             "wcs_position_type='gaussian-window-centroid'")
        return geometry, dict(applied=False, wcs_position_type=eta_type,
                              reason="the WCS uses the reference chief-ray landing point: "
                                     "eta = r, c = 0")
    if wcs_epsf_grid is None:
        raise ValueError(
            f"a WCS of position type {eta_type!r} requires wcs_epsf_grid, the PSF stamps "
            "computed for the spectral shape of the WCS reference stars")
    # Prepare only the effective PSF, on an otherwise identical geometry labelled
    # chief-ray; no transport or Fourier fit is built here.
    plain = ExposureGeometry(geometry.positions,
        detector_positions=geometry.detector_positions, mapping=geometry.mapping,
        wcs_position_type="chief-ray", geometric_solid_angle=geometry._geometric_solid_angle,
        area_provenance=geometry.area_provenance, receiver_mask=geometry.receiver_mask)
    transfer, _ = epsf_transfer_from_grid(wcs_epsf_grid, plain,
        pixel_integrated=pixel_integrated, charge_diffusion=charge_diffusion,
        extname=extname, stamp_sum_max=stamp_sum_max,
        psf_gauge="chief-ray", source_field_bounds=source_field_bounds,
        extrapolation="nearest" if source_field_bounds is not None else "raise")
    e_r = transfer.prepared_response
    c = measure_wcs_offset_vector(e_r.stamps, e_r.oversample,
        wcs_position_type=eta_type, origins=e_r.origins,
        source_positions=e_r.metadata["source_positions"],
        Omega_geo=geometry.geometric_solid_angle,
        gaussian_window_r50=wcs_gaussian_window_r50)
    c.metadata.update(spectral_shape="psi_WCS: the WCS reference stars",
                      wcs_epsf_grid_source=e_r.metadata.get("source"))
    mapping = ReferenceChiefRayMapping(geometry.mapping, c)
    result = ExposureGeometry(mapping.forward(geometry.detector_positions),
        detector_positions=geometry.detector_positions, mapping=mapping,
        wcs_position_type="chief-ray", geometric_solid_angle=geometry._geometric_solid_angle,
        area_provenance=geometry.area_provenance, receiver_mask=geometry.receiver_mask)
    result.wcs_effective_psf = e_r
    info = dict(applied=True, wcs_position_type=eta_type,
                projection="S = W o H, then the plane's projection",
                profile_shift_applied=False,
                spectral_shape="psi_WCS: the WCS reference stars",
                wcs_offset_vector=c.to_dict(),
                loader_options=dict(pixel_integrated=pixel_integrated,
                                    stamp_sum_max=stamp_sum_max, extname=extname,
                                    charge_diffusion=charge_diffusion))
    return result, info


def epsf_transfer_from_grid(
    grid, geometry=None, *, pixel_integrated=None, charge_diffusion=None,
    extname=None, stamp_normalization="preserve", stamp_sum_max=STAMP_SUM_MAX,
    psf_gauge=None, wcs_position_type=None,
    extrapolation="raise", detector_offset=(0.0, 0.0), oversample=None,
    source_field_bounds=None,
    rank=None, tol=1e-4, build_grid=12,
):
    """Prepare a field of effective PSFs on the reference chief-ray projection.

    The effective PSF e_r is interpolated, unshifted, at each kernel sample's
    source position. The WCS offset vector is a separate
    `reference_chief_ray_geometry` call: ``geometry`` must already be of WCS
    position type "chief-ray". The geometric solid angle of each receiving
    pixel stays fixed. Full-detector inputs are subset to the needed original
    bilinear cells before the pixel window. No new stamps are generated here.

    A grid of raw STPSF stamps goes to its instrument's recipe: NIRCam
    OVERDIST nodes to `undula.io.prepare_stpsf_grid`, WFI OVERSAMP nodes to
    `undula.io.prepare_stpsf_roman_grid`, which receives ``charge_diffusion``
    as its charge diffusion C (see `epsf_transfer_from_stamp`).
    """
    ready = _prepared_input(grid)
    if ready is not None:
        if np.any(np.asarray(detector_offset) != 0):
            raise ValueError("a prepared response already records its detector frame")
        return _reload_prepared(
            ready,
            geometry,
            psf_gauge=psf_gauge,
            wcs_position_type=wcs_position_type,
            pixel_integrated=pixel_integrated,
            charge_diffusion=charge_diffusion,
            stamp_normalization=stamp_normalization,
            rank=rank,
            tol=tol,
            build_grid=build_grid,
            extrapolation=extrapolation,
            oversample=oversample,
            source_field_bounds=source_field_bounds,
        )
    g = _local_optical_grid(read_epsf_grid(grid, extname=extname, oversample=oversample),
                            geometry, detector_offset)
    stamps_arr = np.asarray(g.stamps, float)
    if stamps_arr.ndim != 4 or not np.all(np.isfinite(stamps_arr)):
        raise ValueError("ePSF grid must have shape (ny_g,nx_g,ny,nx) with no non-finite samples")
    if stamps_arr.shape[:2] == (1, 1):
        raise ValueError("a grid of one fiducial is constant; "
                         "use psf_constant=True or epsf_transfer_from_stamp")
    integrated = _resolve_pixel_integrated(pixel_integrated, g.pixel_integrated,
                                          g.convention, g.extname, "grid")
    _check_charge_diffusion(charge_diffusion, integrated, "grid")
    detector_sampled = _warn_detector_sampled(g.extname, g.oversample, integrated, "grid")
    stpsf = _stpsf_product(g.header)
    sums = stamps_arr.sum(axis=(-2, -1))
    _normalization(sums, g.normaliz, stamp_normalization, stamp_sum_max,
                   "grid stamp", stpsf=stpsf is not None)
    input_gauge, gauge_source = _resolve_psf_gauge(psf_gauge, stpsf, "grid")
    _require_chief_ray(wcs_position_type, geometry)
    sampling = g.oversample
    physical = g.preparation
    wfi = (g.convention != "stpsf-prepared" and
           _raw_wfi_stamp(stpsf, g.extname or _meta_value(g.header, "EXTNAME"), g.header))
    raw = (stpsf is not None and g.convention != "stpsf-prepared" and
           str(g.extname or _meta_value(g.header, "EXTNAME")).upper() == "OVERDIST")
    if raw:
        if integrated or charge_diffusion is not None:
            raise ValueError("raw OVERDIST grid must retain supplied detector effects "
                             "and be integrated exactly once")
        from ..stpsf import prepare_stpsf_grid
        p1 = prepare_stpsf_grid(stamps_arr, g.grid_x, g.grid_y, g.header)
        eff, sampling, physical = p1.stamps, p1.oversample, p1.preparation
    elif wfi:
        if integrated:
            raise ValueError("raw WFI OVERSAMP grid has no pixel window: the WFI recipe "
                             "applies it exactly once")
        from ..stpsf_roman import prepare_stpsf_roman_grid
        p1 = prepare_stpsf_roman_grid(stamps_arr, g.grid_x, g.grid_y, g.header,
                                      diffusion=_wfi_diffusion(charge_diffusion))
        eff, sampling, physical = p1.stamps, p1.oversample, p1.preparation
    else:
        eff = stamps_arr if integrated else np.stack([
            np.stack([effective_psf(st, sampling, charge_diffusion) for st in row])
            for row in stamps_arr])
        if physical is None:
            physical = dict(
                preparation=("declared integrated grid" if integrated
                             else "detector-profile native box grid"),
                input_convention=g.convention, integration_state="native-pixel-integrated",
                integration_applied_here=not bool(integrated),
                detector_effects="retained as supplied",
                extra_charge_diffusion_native_pixels=charge_diffusion, finite_normalization=False,
                physical_calibration_validated=False if stpsf is not None else None)
    gx = np.asarray(g.grid_x, float) - float(detector_offset[0])
    gy = np.asarray(g.grid_y, float) - float(detector_offset[1])
    if source_field_bounds is not None:
        from ...preparation import _source_field_bounds
        source_field_bounds = (_source_field_bounds(source_field_bounds)
                               - np.asarray(detector_offset, float)[:, None])
    positions = np.stack(np.meshgrid(gx, gy), axis=-1)
    from ...preparation import prepare_response
    prepared = prepare_response(eff, sampling, source_positions=positions)
    prepared.metadata.update(physical_preparation=physical, source=g.source,
        source_header=_header_record(g.header), source_convention=g.convention,
        storage_scale=g.storage_scale,
        original_sums=sums.tolist(), finite_normalization=False,
        grid_x=gx.tolist(), grid_y=gy.tolist(),
        geometric_solid_angle_provenance=None if geometry is None else geometry.area_provenance)
    tr, info = _prepared_transfer(
        prepared,
        geometry,
        rank=rank,
        tol=tol,
        build_grid=build_grid,
        extrapolation=extrapolation,
        source_field_bounds=source_field_bounds,
    )
    info.update(source=g.source, input_psf_gauge=input_gauge,
        input_psf_gauge_source=gauge_source, stpsf_product=stpsf,
        stpsf=bool(stpsf or g.normaliz), shape=list(stamps_arr.shape[-2:]),
        pixel_integrated_input=bool(integrated), pixel_integrated_declared=pixel_integrated,
        detector_sampled_warning=bool(detector_sampled), stamp_sum=float(sums.mean()),
        stamp_sum_per_fiducial=sums.tolist(), stamp_sum_max=stamp_sum_max,
        storage_scale=g.storage_scale, normaliz=g.normaliz, extrapolation=extrapolation)
    return tr, info


def epsf_transfer_for_exposure(psf, geometry=None, *, psf_constant=False, **kw):
    """Prepare a varying grid, or a stamp explicitly declared constant.

    Every loader option is handled by the Level 2 loaders.
    A completed PreparedResponse is recognized before raw-input dispatch.
    """
    ready = _prepared_input(psf)
    if ready is not None:
        if ready.stamps.ndim == 4:
            return epsf_transfer_from_grid(ready, geometry, **kw)
        if not psf_constant:
            raise ValueError("a single prepared profile requires psf_constant=True")
        return epsf_transfer_from_stamp(ready, geometry=geometry, **kw)
    if _is_grid(psf):
        g = read_epsf_grid(psf, extname=kw.get("extname"), oversample=kw.get("oversample"))
        if g.stamps.shape[:2] != (1, 1):
            return epsf_transfer_from_grid(g, geometry, **kw)
        psf = g
        kw = {
            k: v
            for k, v in kw.items()
            if k
            not in (
                "extrapolation",
                "source_field_bounds",
                "detector_offset",
                "oversample",
                "extname",
            )
        }
    if not psf_constant:
        raise ValueError(
            "a single ePSF stamp describes a PSF constant over the tile, which the paper "
            "does not assume (Sec. 2: a spatially varying ePSF): pass an "
            "ePSF grid covering the exposure (STPSF psf_grid, GriddedPSFModel), or "
            "declare the PSF constant with psf_constant=True")
    return epsf_transfer_from_stamp(psf, geometry=geometry, **kw)
