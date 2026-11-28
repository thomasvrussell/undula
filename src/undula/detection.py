"""Complete-response detection scores on the delivered difference.

A detection map is samples of one function of source position. At each
floating position we render the actual native source response, propagate it
through the SAME frozen difference construction and science transform as the
data, and correlate that delivered response with the delivered data. The
coordinate is the WCS source coordinate, not the response's measured centroid.
An asymmetric or signed response is never recentered, clipped, or normalized
by its finite-array sum.

The reported score divides that weighted sum by its own propagated noise
standard deviation. Whitening does not license replacing the covariance by
the identity: physical source/host noise and residual correlations remain in
the declared covariance action. This is a matched-response display statistic,
not the covariance-optimal triplet flux estimator of photometry.measure_flux.

For a fixed candidate and an unbiased Gaussian null, a score of five means
five null standard deviations. A maximum found by searching positions has a
different null distribution. Static-scene residuals, response error, and
noise-model error can also create high scores. This module does not attach
a full-search false-alarm probability or infer a source's existence.

The implementation is exact for the adopted finite response, covariance,
frozen solution map, and numerical solve tolerances. It does not use a local
stationarity approximation or Fourier-shift one undersampled template to
invent other source phases. The cost is one covariance action per distinct
candidate, plus a response solve for a member of a joint fit. Use arbitrary
positions for bounded inspections; dense maps can be expensive.

Beta, beyond the paper: the paper defines no detection statistic (its
Figure 5 (fig:jwst-difference) 'PSF-filtered diff.' is a separate matched
filter). The variance is the delivered physical covariance of Eq. 147
(eq:delivered-physical-covariance) applied to the response; M T = 0 is
Eq. 75 (eq:joint-deflation-properties) and protects only the adopted
triplet.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from .photometry import (
    COVARIANCES,
    _apply_weighting,
    _default_tol,
    _missing_physical_maps,
    _nested_summary,
    _nested_tol,
    _physical_covariance,
    _resolve_transform,
    _science_valid,
    _to_host,
    _weight_variance,
    _weighted_science_exposure,
    get_covariance,
)


@dataclass
class DetectionResult:
    """Pointwise scores with their coordinates and covariance provenance.

    All per-candidate arrays are flat; positions are shared-plane (x, y).
    detector_positions, when supplied, are absolute detector coordinates.
    Invalid scores/variances are NaN with a corresponding reason. The image
    property reshapes a grid result without changing its source coordinates.
    Numerators preserve their signed values and original source-amplitude
    convention; statistical normalization does not change any PSF samples.
    """

    positions: np.ndarray
    scores: np.ndarray
    numerators: np.ndarray
    variances: np.ndarray
    valid: np.ndarray
    reasons: list
    provenance: dict
    solve_summary: list = field(default_factory=list)
    detector_positions: np.ndarray | None = None
    grid_shape: tuple | None = None
    grid_spacing: float | None = None
    grid_origin: tuple | None = None
    grid_x: np.ndarray | None = None
    grid_y: np.ndarray | None = None
    additional_numerators: dict = field(default_factory=dict)
    additional_scores: dict = field(default_factory=dict)

    @property
    def image(self):
        if self.grid_shape is None:
            raise ValueError("This result contains arbitrary positions, not a raster grid")
        return self.scores.reshape(self.grid_shape)

    @property
    def variance_image(self):
        if self.grid_shape is None:
            raise ValueError("This result contains arbitrary positions, not a raster grid")
        return self.variances.reshape(self.grid_shape)


def _native_response(diff, position, valid, tol, maxiter):
    """Unit source entering this science image, through the frozen fit.

    In a reference-only difference the source never enters the scene fit.
    In a joint member its response is t - B Q B^H M t. At the protected
    adopted triplet M T = 0, but that cancellation cannot be assumed for a
    blind candidate elsewhere. The injection convention here places the
    source in THIS exposure only; cross-epoch transient models are distinct.
    """
    t = np.asarray(diff.transient_template(position), float).ravel()
    t = np.where(valid, t, 0.0)
    member = _weighted_science_exposure(diff)
    if member is not None:
        xp = diff.model.xp
        source = xp.asarray(t.astype(complex))
        rhs = diff.science_operator.adjoint(_apply_weighting(member, source))
        fitted, _ = diff.model.q_apply(rhs, tol=tol, maxiter=maxiter)
        absorbed = np.asarray(_to_host(diff.science_operator.apply(fitted))).real.ravel()
        t = np.where(valid, t - absorbed, 0.0)
    return t


def score_positions(diff, positions, *, transform=None, covariance="physical",
                    support=None, tol=None, maxiter=1500, additional_images=None,
                    progress=None):
    """Evaluate the complete-response score at arbitrary floating plane positions.

    Beta: the detection score is still in beta. Its interface, defaults and
    outputs may change in a later version.

    For each candidate the delivered response ``resp_vec`` is the weight. The
    returned numerator is ``resp_vec.T @ d`` and its variance is
    ``resp_vec.T @ C @ resp_vec``, where ``d`` is the delivered difference and
    ``C`` is its covariance AFTER the same frozen transform V. A supplied
    support is a boolean mask in that delivered domain (or a callable
    position -> mask); it restricts ``resp_vec`` before both operations.
    Every candidate therefore receives its own true variance normalization.

    Physical covariance is the default and requires every contributing
    image's physical noise map. Missing maps produce invalid results with
    reasons rather than a scene-independent fallback labelled physical.
    The explicit scene-independent selector reports that distinct model in
    provenance. Identity V is supported; a white-looking image does not
    change the covariance selector.

    ``additional_images`` optionally maps nonempty string labels to native
    difference arrays with exactly ``diff.shape``. Each array is masked and
    transformed like the primary difference, then contracted with the SAME
    candidate response and normalized by the SAME variance. Results are in
    ``additional_numerators`` and ``additional_scores`` under those labels.
    This evaluates other data vectors under this product's frozen recipe;
    it does not infer their covariance or refit their scenes. Callers must
    establish that the recipe applies (for example, for noiseless twins).
    Nonfinite masked native pixels are ignored; other nonfinite inputs or
    transformed values are rejected. Additional images require no extra
    response solves or covariance actions, and responses are not retained.

    ``progress``, when supplied, is called as ``progress(done, total, seconds)``
    after each candidate, including cached coordinates. A failed prerequisite
    returns before evaluating any candidates and therefore makes no calls.

    The difference, fit, transform and covariance recipe stay fixed during
    evaluation. A source position is not replaced by a raw/transformed
    centroid or by a score maximum. This full-response method supersedes
    the earlier low-pass display proposal; no frequency truncation is added.

    Repeated identical coordinates reuse their numerical result within this
    call when support is a fixed mask. Candidate results are not cached
    across calls. The difference object retains its frozen covariance recipe;
    construct a new product when changing its exposure noise maps.
    """
    pos = np.asarray(positions, float)
    if pos.shape == (2,):
        pos = pos[None, :]
    if pos.ndim != 2 or pos.shape[1] != 2 or not np.all(np.isfinite(pos)):
        raise ValueError("positions must be finite shared-plane coordinates with shape (N, 2)")
    if not isinstance(covariance, str) or covariance not in COVARIANCES:
        raise ValueError(f"covariance must be one of {COVARIANCES}")
    if not np.isfinite(maxiter) or int(maxiter) != maxiter or maxiter < 1:
        raise ValueError("maxiter must be a positive integer")
    maxiter = int(maxiter)
    tol = _default_tol(diff.model, tol)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    valid = _science_valid(diff)
    transform = _resolve_transform(transform, "score_positions", valid)
    additional_native = {}
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable or None")
    if additional_images is not None:
        if not isinstance(additional_images, Mapping):
            raise ValueError("additional_images must map string labels to native images")
        for name, values in additional_images.items():
            if not isinstance(name, str) or not name:
                raise ValueError("additional_images labels must be nonempty strings")
            values = np.asarray(values, float)
            if values.shape != tuple(diff.shape):
                raise ValueError(f"additional_images[{name!r}] must have native shape {diff.shape}")
            values = np.where(valid, values.ravel(), 0.0)
            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"additional_images[{name!r}] contains nonfinite values on valid pixels"
                )
            additional_native[name] = values
    n = len(pos)
    provenance = dict(
        method="complete-response-correlation",
        covariance=covariance, component=covariance,
        source_response=("frozen-joint-member-difference" if diff.is_joint_member
                         else "science-response"),
        source_injection="this-science-exposure-only",
        source_coordinate="shared-plane WCS source coordinate; no centroid recentering",
        wcs_position_type=diff.science_operator.geometry.wcs_position_type,
        transform=("identity" if transform is None
                   else getattr(transform, "name", type(transform).__name__)),
        frame="native" if transform is None else "transformed",
        normalization="actual per-candidate covariance quadratic form",
        significance=("pointwise Gaussian-null standard deviations; "
                      "not full-search false-alarm probability"),
        psf_amplitude="preserved; no finite-stamp normalization or negative clipping",
        support="full-delivered-domain" if support is None else "explicit-delivered-mask",
        covariance_actions=0, response_solves=0, unique_candidates=0,
        tol=float(tol), maxiter=maxiter,
    )
    out = DetectionResult(
        positions=pos.copy(), scores=np.full(n, np.nan), numerators=np.full(n, np.nan),
        variances=np.full(n, np.nan), valid=np.zeros(n, bool), reasons=[None]*n,
        provenance=provenance, solve_summary=[None]*n,
        additional_numerators={name: np.full(n, np.nan) for name in additional_native},
        additional_scores={name: np.full(n, np.nan) for name in additional_native})
    if additional_native:
        provenance["additional_images"] = list(additional_native)
        provenance["additional_images_recipe"] = "shared primary response and covariance"
    started = time.perf_counter()
    missing = _missing_physical_maps(diff) if covariance == "physical" else []
    if missing or not diff.converged:
        reason = "missing-physical-noise-maps" if missing else "unconverged-scene-fit"
        out.reasons[:] = [reason]*n
        provenance.update(missing_images=list(missing), seconds=time.perf_counter()-started)
        return out
    nested_tol = _nested_tol(diff.model, tol)
    cov = (_physical_covariance(diff, nested_tol, maxiter) if covariance == "physical"
           else get_covariance(diff, covariance, tol, maxiter, inner_tol=nested_tol))
    provenance["component"] = getattr(cov, "component", covariance)
    provenance["image_components"] = dict(getattr(cov, "image_components", {}))
    if covariance == "physical" and provenance["component"] != "physical":
        out.reasons[:] = ["covariance-not-fully-physical"]*n
        provenance["seconds"] = time.perf_counter()-started
        return out
    native = np.where(valid, np.asarray(diff.difference, float).ravel(), 0.0)
    data = native if transform is None else np.asarray(transform.apply(native), float).ravel()
    if not np.all(np.isfinite(data)):
        raise ValueError("The delivered difference contains nonfinite values")
    additional_data = {}
    for name, values in additional_native.items():
        delivered = (values if transform is None
                     else np.asarray(transform.apply(values), float).ravel())
        if delivered.shape != data.shape or not np.all(np.isfinite(delivered)):
            raise ValueError(
                f"Transformed additional_images[{name!r}] has an invalid shape or nonfinite values"
            )
        additional_data[name] = delivered
    fixed_support = None
    if support is not None and not callable(support):
        fixed_support = np.asarray(support)
        if fixed_support.dtype != np.bool_ or fixed_support.size != data.size:
            raise ValueError("support must be a boolean mask in the delivered domain")
        fixed_support = fixed_support.ravel()
    cache = {}
    records = getattr(diff.model, "solve_records", None)
    for i, position in enumerate(pos):
        key = tuple(position)
        if not callable(support) and key in cache:
            j = cache[key]
            for field_name in ("scores", "numerators", "variances", "valid"):
                getattr(out, field_name)[i] = getattr(out, field_name)[j]
            for name in additional_data:
                out.additional_numerators[name][i] = out.additional_numerators[name][j]
                out.additional_scores[name][i] = out.additional_scores[name][j]
            out.reasons[i] = out.reasons[j]
            out.solve_summary[i] = dict(out.solve_summary[j])
            if progress is not None:
                progress(i + 1, n, time.perf_counter() - started)
            continue
        mark = len(records) if records is not None else 0
        response = _native_response(diff, position, valid, nested_tol, maxiter)
        if diff.is_joint_member:
            provenance["response_solves"] += 1
        resp_vec = (response if transform is None
                    else np.asarray(transform.apply(response), float).ravel())
        if resp_vec.shape != data.shape or not np.all(np.isfinite(resp_vec)):
            raise ValueError("The transformed source response has an invalid shape "
                             "or nonfinite values")
        mask = fixed_support
        if callable(support):
            mask = np.asarray(support(position.copy()))
            if mask.dtype != np.bool_ or mask.size != data.size:
                raise ValueError("support(position) must return a boolean delivered-domain mask")
            mask = mask.ravel()
        if mask is not None:
            resp_vec = np.where(mask, resp_vec, 0.0)
        out.numerators[i] = float(resp_vec @ data)
        for name, delivered in additional_data.items():
            out.additional_numerators[name][i] = float(resp_vec @ delivered)
        if not np.any(resp_vec):
            out.reasons[i] = "source-response-vanishes-on-support"
        else:
            variance = _weight_variance(cov, resp_vec, transform)
            provenance["covariance_actions"] += 1
            out.variances[i] = variance
            if not np.isfinite(variance) or variance <= 0:
                out.reasons[i] = "nonpositive-score-variance"
        summary = _nested_summary(diff.model, mark)
        out.solve_summary[i] = summary
        if not summary["converged"]:
            out.reasons[i] = "unconverged-response-or-covariance-action"
        if out.reasons[i] is None:
            out.scores[i] = out.numerators[i] / np.sqrt(out.variances[i])
            for name in additional_data:
                out.additional_scores[name][i] = out.additional_numerators[name][i] / np.sqrt(
                    out.variances[i]
                )
            out.valid[i] = True
        cache[key] = i
        provenance["unique_candidates"] += 1
        if progress is not None:
            progress(i + 1, n, time.perf_counter() - started)
    provenance["seconds"] = time.perf_counter()-started
    return out


def score_map(diff, *, spacing=0.25, transform=None, covariance="physical",
              support=None, tol=None, maxiter=1500, origin=(0.0, 0.0), shape=None):
    """Sample score_positions on a configurable native-detector coordinate grid.

    Beta: the detection map is still in beta. Its interface, defaults and
    outputs may change in a later version.

    Spacing is positive and measured in native detector pixels, default 0.25.
    The default local source coordinates are spacing times raster index,
    starting at zero and ending at or before the last native pixel center.
    No shortened final interval or candidate beyond that center is inserted.
    At spacing 0.25 an axis of n native centers gives 4*(n-1)+1 samples.
    This covers the native source-center domain; displayed pixel-edge
    footprints differ at finer spacing. Origin is an explicit local detector
    (x, y) offset, not a centroid shift. Grid metadata records this convention
    for output WCS construction. The exact retained mapping,
    including distortion, maps these detector coordinates to the shared plane.
    Neither sampled plane positions nor one central Jacobian is interpolated.
    """
    spacing = float(spacing)
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be positive and finite")
    origin = np.asarray(origin, float)
    if origin.shape != (2,) or not np.all(np.isfinite(origin)):
        raise ValueError("origin must be a finite local detector (x, y) pair")
    geometry = diff.science_operator.geometry
    if geometry.mapping is None or geometry.detector_positions is None:
        raise ValueError("score_map requires the exact detector-to-plane mapping "
                         "and detector coordinates")
    if len(diff.shape) != 2:
        raise ValueError("score_map requires a two-dimensional science image")
    ny, nx = diff.shape
    u = np.asarray(geometry.detector_positions, float).reshape(ny, nx, 2)
    yy, xx = np.indices((ny, nx))
    expected = u[0, 0] + np.stack((xx, yy), axis=-1)
    if not np.allclose(u, expected, rtol=0, atol=1e-9):
        raise ValueError("score_map requires a regular native detector raster; use score_positions")
    if np.any(origin < 0) or origin[0] > nx-1 or origin[1] > ny-1:
        raise ValueError("origin must lie within the native source-center domain")
    def axis(last_center, start):
        # The quotient can round just below an integer (for example
        # (2-.1)/.1). Form one additional regular-grid candidate and test
        # its actual coordinate, rather than rounding the bound or snapping
        # an endpoint. Genuinely out-of-domain points remain excluded.
        count = int(np.floor((last_center-start)/spacing)) + 2
        values = start + spacing*np.arange(count)
        return values[values <= last_center]

    if shape is None:
        x = axis(nx-1, origin[0])
        y = axis(ny-1, origin[1])
    else:
        if (len(shape) != 2 or any(isinstance(n, (bool, np.bool_))
                or not isinstance(n, (int, np.integer)) or n < 1 for n in shape)):
            raise ValueError("shape must contain two positive integers")
        x = origin[0] + spacing*np.arange(shape[1])
        y = origin[1] + spacing*np.arange(shape[0])
        if x[-1] > nx-1 or y[-1] > ny-1:
            raise ValueError("requested shape extends beyond the native source-center domain")
    gx, gy = np.meshgrid(x, y)
    detector = u[0, 0] + np.column_stack((gx.ravel(), gy.ravel()))
    positions = np.asarray(geometry.mapping.forward(detector), float)
    out = score_positions(diff, positions, transform=transform, covariance=covariance,
                          support=support, tol=tol, maxiter=maxiter)
    out.detector_positions = detector
    out.grid_shape = (len(y), len(x))
    out.grid_spacing = spacing
    out.grid_origin = tuple(origin)
    out.grid_x, out.grid_y = x, y
    out.provenance.update(
        grid_spacing_native_pixels=spacing, grid_origin_local_detector=origin.tolist(),
        grid_shape=list(out.grid_shape), detector_origin=u[0, 0].tolist(),
        position_mapping=type(geometry.mapping).__name__)
    return out

