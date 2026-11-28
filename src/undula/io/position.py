"""Native source-position fitting with a source-dependent physical response field.

This optional adapter imports Astropy, Photutils and SciPy only when needed.
The field of effective PSFs is reevaluated at every trial source coordinate, while native
receivers and their area factors stay fixed. It does not choose an astrometric
reference, reconstruct a baseline, integrate pixels again or normalize a crop.
Formal errors remain conditional on the supplied diagonal error image.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

POSITION_SCHEMA = "undula.frozen-position.v2"


def _pair(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (2,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be one finite (x,y) pair")
    return result


def select_detection(catalogue, initial_xy, search_radius):
    """Select the nearest detection using X_IMAGE/Y_IMAGE, or the declared prior.

    SExtractor coordinates are one-based. ``initial_xy`` and the returned
    coordinates are zero-based on the same image; no windowed centroid is read.
    An empty catalogue is an ordinary nondetection, not a successful fitted point.
    """
    initial = _pair(initial_xy, "initial_xy")
    radius = float(search_radius)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("search_radius must be positive and finite")
    x = np.asarray(catalogue["X_IMAGE"], float) - 1.0
    y = np.asarray(catalogue["Y_IMAGE"], float) - 1.0
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("catalogue X_IMAGE/Y_IMAGE columns must be matching vectors")
    distance = np.hypot(x-initial[0], y-initial[1])
    indices = np.flatnonzero(np.isfinite(distance) & (distance <= radius))
    if not indices.size:
        return dict(xy=initial.tolist(), source="catalogue-fallback", row=None,
                    search_radius=radius, prior_xy=initial.tolist(), detections=int(x.size))
    k = int(indices[np.argmin(distance[indices])])
    return dict(xy=[float(x[k]), float(y[k])], source="sextractor-X_IMAGE-Y_IMAGE",
                row=k, distance=float(distance[k]), search_radius=radius,
                prior_xy=initial.tolist(), detections=int(x.size))


def run_sextractor(data, error, output_dir, *, backend, mask=None,
                   executable=None, threshold=2.0):
    """Use the consumer's typed AstroMatic wrapper with absolute RMS weights.

    ``backend`` is the caller's (SExtractor, SExConfig) wrapper pair.
    Selection and fitting remain separate. No empirical rescaling of the
    physical RMS map, header gain override, or windowed centroid is enabled.
    The output directory must be new and retains inputs, catalogue and config.
    """
    import inspect
    from dataclasses import asdict

    from astropy.io import fits

    values, errors, excluded = _images(data, error, mask)
    out = Path(output_dir).absolute()
    out.mkdir(parents=True, exist_ok=False)
    tool_type, config_type = backend
    configuration = config_type(gain=0.0, satur_level=1e10,
        detect_thresh=float(threshold), analysis_thresh=float(threshold),
        detect_minarea=3, deblend_nthresh=32, deblend_mincont=.001,
        weight_type="MAP_RMS", rescale_weights="N", weight_gain="N",
        back_size=32, back_filtersize=3, backphoto_type="GLOBAL")
    values = np.where(excluded, 0, values).astype("f4")
    errors = np.where(excluded, 1e30, errors).astype("f4")
    fits.writeto(out/"difference.fits", values)
    fits.writeto(out/"error.fits", errors)
    tool = tool_type(binary=None if executable is None else str(executable))
    columns = ("NUMBER", "X_IMAGE", "Y_IMAGE", "FLUX_AUTO", "FLUXERR_AUTO", "FLAGS")
    result = tool.run(image=values, weight=errors, config=configuration,
                      columns=columns, catalog_path=str(out/"catalogue.fits"))
    source = Path(inspect.getfile(tool_type))
    provenance = dict(
        configuration=asdict(result.config),
        columns=list(result.columns),
        binary=tool.binary,
        binary_version=tool.version,
        wrapper_module=tool_type.__module__,
        wrapper_path=str(source),
        wrapper_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        command=result.command,
        runtime_seconds=result.runtime,
        weight_scope="absolute supplied RMS; no empirical rescaling or added gain term",
    )
    (out/"wrapper.json").write_text(json.dumps(provenance, indent=2)+"\n")
    return result.catalog


def _images(data, error, mask):
    values, errors = np.asarray(data, float), np.asarray(error, float)
    if values.ndim != 2 or values.shape != errors.shape:
        raise ValueError("data and error must be matching two-dimensional images")
    excluded = np.zeros(values.shape, bool) if mask is None else np.asarray(mask, bool).copy()
    if excluded.shape != values.shape:
        raise ValueError("mask must match data")
    excluded |= ~np.isfinite(values) | ~np.isfinite(errors) | (errors <= 0)
    return values, errors, excluded


def aperture_score(data, error, xy, *, mask=None, radius=3.0):
    """A declared diagonal-noise ranking score, not final transient photometry.

    Require the whole circular aperture to be in the image and unmasked. The
    baseline must already have its declared background treatment applied.
    """
    values, errors, excluded = _images(data, error, mask)
    x, y = _pair(xy, "xy")
    radius = float(radius)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    ny, nx = values.shape
    if x-radius < 0 or y-radius < 0 or x+radius > nx-1 or y+radius > ny-1:
        raise ValueError("ranking aperture crosses the image boundary")
    yy, xx = np.indices(values.shape)
    inside = (xx-x)**2+(yy-y)**2 <= radius**2
    if not np.any(inside) or np.any(excluded & inside):
        raise ValueError("ranking aperture has masked or invalid pixels")
    flux = float(values[inside].sum())
    sigma = float(np.sqrt(np.square(errors[inside]).sum()))
    return dict(
        snr=flux / sigma,
        flux=flux,
        error=sigma,
        radius=radius,
        pixels=int(inside.sum()),
        uncertainty="supplied diagonal baseline variance; correlations omitted",
    )


class NativeSourceResponse:
    """Predict one source on fixed native pixels from a field of effective PSFs.

    ``prepared`` holds the effective PSF e_r at its source positions r (the
    space-telescope note's Figure 8), unshifted. ``wcs_offset_vector``
    optionally supplies the exposure's WCS offset vector c (the note's Figure 7): a trial
    position is a detector position eta used by the WCS, and the inverse of
    H: r -> eta = r + c recovers its source position r; the four neighboring
    effective PSFs are then interpolated there. Cubic sampling uses the actual
    rectangular detector spacings; it removes the fine-cell storage weight once.
    Finite support is zero outside its supplied sample-center domain, without
    normalization, flipping, repeated pixel integration or re-centering.

    ``predict(receiver_xy, source_xy)`` uses local image coordinates. The same
    ``detector_offset_xy`` is added to both, placing them in the prepared grid's
    detector coordinate frame (including any explicitly declared index offset).
    ``Omega_geo`` returns the geometric solid angles
    at those fixed detector positions, kappa_u(r) = e_r(u - r) / Omega_geo(u);
    the fitted amplitude is then a flux density. UNDULA takes surface-brightness
    images only; a flat-fielded count-rate image is
    converted first with `undula.io.count_rate_to_surface_brightness`. Declared
    ``source_field_bounds=((xmin,xmax),(ymin,ymax))`` in the frame of the
    source positions enables the adopted bounded nearest boundary continuation.
    Without a declared domain the queried source field must be covered. There
    is no fixed-array fallback.
    """

    def __init__(self, prepared, *, Omega_geo=None, detector_offset_xy=(0., 0.),
                 source_field_bounds=None, wcs_offset_vector=None):
        from ..preparation import PreparedResponse, WCSOffsetVector, _SourceFieldBoundary
        from .prepared import validate_prepared_response

        if not isinstance(prepared, PreparedResponse) or not prepared.is_grid:
            raise ValueError(
                "native source fitting requires a prepared field of effective PSFs, not one "
                "fixed profile"
            )
        validate_prepared_response(prepared)
        if wcs_offset_vector is not None and (
            not isinstance(wcs_offset_vector, WCSOffsetVector)
            or wcs_offset_vector.wcs_position_type == "chief-ray"
        ):
            raise ValueError(
                "wcs_offset_vector must be the WCSOffsetVector of a WCS of a centroid position "
                "type; a chief-ray WCS has none (omit it)"
            )
        if min(prepared.stamps.shape[-2:]) < 4:
            raise ValueError(
                "native source fitting requires at least four samples per profile axis"
            )
        if not callable(Omega_geo):
            raise ValueError("surface-brightness source fitting requires Omega_geo, the "
                             "geometric solid angle at the fixed pixels")
        self.prepared = prepared
        self.wcs_offset_vector = wcs_offset_vector
        self.Omega_geo = Omega_geo
        self.detector_offset_xy = _pair(detector_offset_xy, "detector_offset_xy").copy()
        self.detector_offset_xy.setflags(write=False)
        self.boundary = (None if source_field_bounds is None else _SourceFieldBoundary(
            source_field_bounds, prepared.stamps.shape[-2:], prepared.origins,
            prepared.oversample))
        self._splines = {}
        digest = hashlib.sha256()
        arrays = [prepared.stamps, prepared.origins, prepared.source_positions,
                  prepared.oversample]
        if wcs_offset_vector is not None:
            arrays += [wcs_offset_vector.source_positions, wcs_offset_vector.offsets]
        for array in arrays:
            digest.update(np.ascontiguousarray(array, dtype='<f8').tobytes())
        self.metadata = dict(
            schema="undula.native-source-response.v3",
            wcs_position_type=("chief-ray" if wcs_offset_vector is None
                               else wcs_offset_vector.wcs_position_type),
            prediction="source-dependent effective PSF evaluated at every trial source position",
            source_field_interpolation=(
                "bilinear effective PSFs at the source position, after the inverse of H"
            ),
            profile_interpolation="cubic on actual rectangular detector sample coordinates",
            source_field_extrapolation="raise" if self.boundary is None else "nearest",
            geometric_solid_angle="fixed native receivers",
            detector_offset_xy=self.detector_offset_xy.tolist(),
            source_grid_x=prepared.grid_x.tolist(),
            source_grid_y=prepared.grid_y.tolist(),
            oversample_xy=list(prepared.oversample),
            prepared_sha256=digest.hexdigest(),
            wcs_offset_vector_measurement=(None if wcs_offset_vector is None
                                           else wcs_offset_vector.metadata),
            finite_normalization=False,
            pixel_integration_repeated=False,
            source_recentered=False,
        )
        if self.boundary is not None:
            self.metadata["source_field_boundary"] = self.boundary.to_dict()

    def _profile(self, iy, ix, delta):
        from scipy.interpolate import RectBivariateSpline

        key = (iy, ix)
        if key not in self._splines:
            stamp = self.prepared.stamps[iy, ix]
            origin = self.prepared.origins[iy, ix]
            osx, osy = self.prepared.oversample
            x = (np.arange(stamp.shape[1]) - origin[0]) / osx
            y = (np.arange(stamp.shape[0]) - origin[1]) / osy
            spline = RectBivariateSpline(y, x, stamp * (osx * osy), kx=3, ky=3, s=0)
            self._splines[key] = spline, (x[0], x[-1], y[0], y[-1])
        spline, (xmin, xmax, ymin, ymax) = self._splines[key]
        inside = ((delta[:, 0] >= xmin) & (delta[:, 0] <= xmax)
                  & (delta[:, 1] >= ymin) & (delta[:, 1] <= ymax))
        values = np.zeros(len(delta))
        if np.any(inside):
            d = delta[inside]
            values[inside] = spline.ev(d[:, 1], d[:, 0])
        return values

    def predict(self, receiver_xy, source_xy):
        """Return the native pixels of a unit source; the pixels stay fixed."""
        receivers = np.asarray(receiver_xy, dtype=float)
        if receivers.ndim != 2 or receivers.shape[1] != 2 or not np.all(np.isfinite(receivers)):
            raise ValueError("receiver_xy must be finite native (n,2) coordinates")
        eta_local = _pair(source_xy, "source_xy")
        eta = eta_local + self.detector_offset_xy
        gx, gy = self.prepared.grid_x, self.prepared.grid_y
        r_source = (eta if self.wcs_offset_vector is None
                    else self.wcs_offset_vector.inverse(eta))
        lookup = r_source
        if self.boundary is not None:
            _, lookup, _ = self.boundary.coordinates(r_source)
            self.boundary.check_grid(lookup, gx, gy)
        if not (gx[0] <= lookup[0] <= gx[-1] and gy[0] <= lookup[1] <= gy[-1]):
            raise ValueError(
                "trial source position lies outside the prepared field of effective PSFs; "
                "extend its source grid"
            )
        ix = min(int(np.searchsorted(gx, lookup[0], side='right'))-1, len(gx)-2)
        iy = min(int(np.searchsorted(gy, lookup[1], side='right'))-1, len(gy)-2)
        ix, iy = max(ix, 0), max(iy, 0)
        tx = (lookup[0]-gx[ix])/(gx[ix+1]-gx[ix])
        ty = (lookup[1]-gy[iy])/(gy[iy+1]-gy[iy])
        delta = receivers + self.detector_offset_xy - r_source
        values = sum(weight*self._profile(j, i, delta) for j, i, weight in (
            (iy, ix, (1-tx)*(1-ty)), (iy, ix+1, tx*(1-ty)),
            (iy+1, ix, (1-tx)*ty), (iy+1, ix+1, tx*ty)))
        solid_angle = np.asarray(self.Omega_geo(receivers + self.detector_offset_xy),
                                 dtype=float)
        if solid_angle.size == 1:
            solid_angle = np.full(len(receivers), float(solid_angle.ravel()[0]))
        if (
            solid_angle.shape != (len(receivers),)
            or not np.all(np.isfinite(solid_angle))
            or np.any(solid_angle <= 0)
        ):
            raise ValueError(
                "Omega_geo must return positive finite geometric solid angles at the "
                "fixed native pixels"
            )
        # kappa_u(r) = e_r(u - r) / Omega_geo(u)
        values = values/solid_angle
        if not np.all(np.isfinite(values)):
            raise ValueError("source response prediction is nonfinite")
        return values


def fit_source_response(response, data, error, initial_xy, *, mask=None,
                        fit_shape=15, xy_bounds=2.0):
    """Fit source position and amplitude, with the effective PSF of every trial position.

    Pixel coordinates and ``initial_xy`` use the native input image. The response
    owns their explicit detector offset. The supplied baseline background remains
    fixed. Amplitude is a nuisance scale, not final scientific photometry. Formal
    errors use the supplied diagonal error image without empirical rescaling.

    Paper
    -----
    Sec. 2.3 (sec:template-position): the adopted transient position x-check_{*,b} of
    Eq. 15 (eq:joint-adopted-template), inferred from the science data.
    """
    from astropy.modeling import Fittable2DModel, Parameter
    from astropy.table import Table
    from photutils.psf import PSFPhotometry

    if not isinstance(response, NativeSourceResponse):
        raise TypeError(
            "fit_source_response requires NativeSourceResponse with a prepared spatial field"
        )
    values, errors, excluded = _images(data, error, mask)
    initial = _pair(initial_xy, "initial_xy")
    raw_shape = np.asarray(fit_shape)
    if np.any(~np.isfinite(raw_shape.astype(float))) or np.any(raw_shape != raw_shape.astype(int)):
        raise ValueError("fit_shape must contain integers")
    shape = np.broadcast_to(raw_shape.astype(int), (2,))
    if np.any(shape < 3) or np.any(shape % 2 == 0):
        raise ValueError("fit_shape must be odd and at least three along both axes")
    bound = float(xy_bounds)
    if not math.isfinite(bound) or bound <= 0:
        raise ValueError("xy_bounds must be positive and finite")

    class SourceModel(Fittable2DModel):
        flux = Parameter(default=1.)
        x_0 = Parameter(default=0.)
        y_0 = Parameter(default=0.)

        def evaluate(self, x, y, flux, x_0, y_0):
            x, y = np.broadcast_arrays(x, y)
            source = [float(np.asarray(x_0).ravel()[0]), float(np.asarray(y_0).ravel()[0])]
            receivers = np.column_stack((x.ravel(), y.ravel()))
            return flux*response.predict(receivers, source).reshape(x.shape)

    model = SourceModel(x_0=initial[0], y_0=initial[1], flux=1.)
    yy, xx = np.indices(values.shape)
    footprint = ((np.abs(xx-np.rint(initial[0])) <= shape[1]//2)
                 & (np.abs(yy-np.rint(initial[1])) <= shape[0]//2) & ~excluded)
    if int(footprint.sum()) <= 3:
        raise ValueError("too few valid pixels in the position fit footprint")
    # Verify all corners of the declared fit box before invoking an optimizer.
    # The inverse of H is checked again for every actual trial.
    receivers = np.column_stack((xx[footprint], yy[footprint]))
    for dx, dy in ((-bound, -bound), (-bound, bound), (bound, -bound), (bound, bound)):
        response.predict(receivers, initial + [dx, dy])
    template = model(xx[footprint], yy[footprint])
    weights = 1/np.square(errors[footprint])
    norm = float(np.sum(weights*template**2))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("position template has no usable signal")
    amplitude = float(np.sum(weights*template*values[footprint])/norm)
    if not math.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("position fit requires a positive source amplitude")
    fitter = PSFPhotometry(model, fit_shape=tuple(shape), xy_bounds=bound)
    table = fitter(
        np.where(excluded, 0, values),
        error=np.where(excluded, 1, errors),
        mask=excluded,
        init_params=Table(dict(x_init=[initial[0]], y_init=[initial[1]], flux_init=[amplitude])),
    )
    row = table[0]
    xy = np.array([float(row["x_fit"]), float(row["y_fit"])])
    sigma = np.array([float(row["x_err"]), float(row["y_err"])])
    flags, amplitude = int(row["flags"]), float(row["flux_fit"])
    boundary_margin = float(np.min(bound-np.abs(xy-initial)))
    if (
        flags & ~1
        or not np.all(np.isfinite(xy))
        or not np.all(np.isfinite(sigma))
        or np.any(sigma <= 0)
        or not math.isfinite(amplitude)
        or amplitude <= 0
        or boundary_margin <= max(1e-4, bound * 1e-3)
    ):
        raise RuntimeError(
            f"position fit rejected: flags={flags}, xy={xy}, errors={sigma}, boundary "
            f"margin={boundary_margin}"
        )
    model.x_0, model.y_0, model.flux = xy[0], xy[1], amplitude
    residual = (values[footprint]-model(xx[footprint], yy[footprint]))/errors[footprint]
    metrics = {key: (float(row[key]) if np.isfinite(row[key]) else None)
               for key in ("qfit", "cfit", "reduced_chi2") if key in table.colnames}
    return dict(
        xy=xy.tolist(),
        errors=sigma.tolist(),
        flags=flags,
        partial_footprint=bool(flags & 1),
        amplitude=amplitude,
        initial_xy=initial.tolist(),
        xy_bounds=bound,
        boundary_margin=boundary_margin,
        fit_shape=shape.tolist(),
        pixels=int(footprint.sum()),
        residual_chi2=float(np.sum(residual**2)),
        residual_rms=float(np.sqrt(np.mean(residual**2))),
        residual_max_abs=float(np.max(np.abs(residual))),
        metrics=metrics,
        response=response.metadata,
        fit_parameters=["x", "y", "amplitude"],
        background="fixed supplied baseline background",
        uncertainty=(
            "formal diagonal-image fit errors; correlations and PSF mismatch not calibrated"
        ),
        amplitude_scope="nuisance template scale; main flow owns scientific photometry",
    )


def _record_digest(record):
    payload = {key: value for key, value in record.items() if key != "record_sha256"}
    # the digest of the record AS A JSON FILE HOLDS IT: one round trip first,
    # so that non-string keys (sorted as numbers in memory, as strings after a
    # reload) give the same digest before writing and after reading
    payload = json.loads(json.dumps(payload, allow_nan=False))
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def validate_position_record(record, *, expected_scope=None):
    """Check coordinate convention and content identity, not scientific adequacy."""
    if record.get("schema") != POSITION_SCHEMA:
        raise ValueError("obsolete or unknown position record; regenerate one frozen sky position")
    if record.get("record_sha256") != _record_digest(record):
        raise ValueError("frozen position content hash mismatch")
    sky = _pair(record.get("sky_degrees"), "sky_degrees")
    if not 0 <= sky[0] < 360 or not -90 <= sky[1] <= 90:
        raise ValueError("invalid sky position in degrees")
    if record.get("coordinate_frame") != "ICRS" or record.get("pixel_origin") != 0:
        raise ValueError("position record must declare ICRS and zero-based image coordinates")
    required = ("selection", "exposure", "baseline", "response", "wcs", "fit")
    if not isinstance(record.get("provenance"), dict) or any(
        not record["provenance"].get(k) for k in required
    ):
        raise ValueError(
            "frozen position lacks required selection/exposure/baseline/response/WCS/fit provenance"
        )
    response = record["provenance"]["fit"].get("response", {})
    # v2 records use an older response-metadata vocabulary but store the same
    # fitted position as v3 records.
    if (response.get("schema") not in ("undula.native-source-response.v2",
                                       "undula.native-source-response.v3")
            or response.get("source_field_extrapolation") not in ("raise", "nearest")
            or response.get("finite_normalization") is not False
            or response.get("pixel_integration_repeated") is not False):
        raise ValueError(
            "frozen position requires the source-dependent native fit; regenerate old "
            "fixed-array records"
        )
    if response.get("source_field_extrapolation") == "nearest":
        from ..preparation import _source_field_bounds
        boundary = response.get("source_field_boundary", {})
        _source_field_bounds(boundary.get("source_field_bounds"))
        halo = _pair(boundary.get("halo_xy"), "source-field halo_xy")
        if np.any(halo <= 0):
            raise ValueError("frozen position requires a positive bounded source-field halo")
    if not isinstance(record.get("scope"), dict) or not record["scope"]:
        raise ValueError("frozen position must identify its target/consumer scope")
    if expected_scope and any(record["scope"].get(k) != v for k, v in expected_scope.items()):
        raise ValueError("frozen position belongs to a different consumer/target scope")
    return record


def write_position_record(path, sky_degrees, *, scope, provenance):
    """Publish an immutable content-identified position for every construction.

    Paper
    -----
    Sec. 2.3 (sec:template-position): the adopted transient position x-check_{*,b} of
    Eq. 15 (eq:joint-adopted-template), inferred from the science data.
    """
    record = dict(schema=POSITION_SCHEMA, sky_degrees=list(map(float, sky_degrees)),
                  coordinate_frame="ICRS", pixel_origin=0, scope=scope, provenance=provenance)
    record["record_sha256"] = _record_digest(record)
    validate_position_record(record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return record


def read_position_record(path, *, expected_scope=None):
    with Path(path).open() as stream:
        record = json.load(stream)
    return validate_position_record(record, expected_scope=expected_scope)
