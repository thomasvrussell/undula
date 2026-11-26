"""Explicit, pickle-free storage of prepared effective PSFs.

The schema identifies a completed product: the effective PSF e_r (the
space-telescope note's Figure 8) at its source positions r, times the
detector fine-cell area.  Raw STPSF headers are provenance, not instructions
to repeat the pixel window or to move the source position from the array
centre.  Neither the geometric solid angle nor a WCS offset vector is stored
with it: the first belongs to the exposure, the second to its WCS.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .._atomic import atomic_path
from ..preparation import PreparedResponse

SCHEMA = "undula-prepared-response-4"
METADATA_SCHEMA = "undula.prepared-response.v4"
STORAGE = "effective-psf-times-detector-fine-cell-area"

REBUILD_MESSAGE = (
    "the prepared response was written in an earlier format (carrying a reference "
    "transform and PSF gauges); rebuild it from its own raw STPSF stamps with "
    "the current recipe; do not shift or relabel an old product"
)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"prepared-response metadata is not JSON serializable: {type(value).__name__}")


def _array_hash(array):
    a = np.ascontiguousarray(array, dtype="<f8")
    return hashlib.sha256(a.tobytes()).hexdigest()


def is_prepared_response(path):
    """Recognize the schema marker, leaving all validation to the reader."""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        return False
    with np.load(path, allow_pickle=False) as data:
        return "prepared_response_schema" in data.files


def validate_prepared_response(product):
    """Check that numerical arrays and preparation provenance describe one product."""
    if not isinstance(product, PreparedResponse):
        raise TypeError("write_prepared_response needs a PreparedResponse")
    a = np.asarray(product.stamps, float)
    if a.ndim not in (2, 4) or not np.all(np.isfinite(a)):
        raise ValueError("prepared response samples must be finite 2D or 4D arrays")
    if np.any(a.sum(axis=(-2, -1)) <= 0):
        raise ValueError("prepared response must retain a positive finite total")
    center = (np.asarray(a.shape[-2:][::-1]) - 1) / 2
    if not np.allclose(product.origins, center, atol=1e-12, rtol=0):
        raise ValueError("prepared response origin must be the exact array centre")
    os_xy = np.asarray(product.oversample, float)
    if os_xy.shape != (2,) or not np.all(np.isfinite(os_xy)) or np.any(os_xy <= 0):
        raise ValueError("prepared response requires actual positive (x,y) sampling")
    meta = product.metadata
    if meta.get("schema") != METADATA_SCHEMA:
        raise ValueError(REBUILD_MESSAGE)
    if meta.get("output_shape") != list(a.shape[-2:]):
        raise ValueError("prepared response shape contradicts its metadata")
    if not np.allclose(meta.get("sample_spacing_native_pixels"), 1/os_xy,
                       rtol=1e-13, atol=0):
        raise ValueError("prepared response sampling contradicts its metadata")
    node_shape = (1, 1) if a.ndim == 2 else a.shape[:2]
    positions = np.asarray(meta.get("source_positions"), float)
    if positions.shape != node_shape + (2,) or not np.all(np.isfinite(positions)):
        raise ValueError("prepared response source positions contradict its field shape")
    if not np.allclose(meta.get("output_origins"), product.origins, rtol=0, atol=1e-12):
        raise ValueError("prepared response origins contradict its metadata")
    totals = a.sum(axis=(-2, -1)).reshape(node_shape)
    if not np.allclose(meta.get("output_sums"), totals, rtol=1e-13, atol=1e-14):
        raise ValueError("prepared response amplitude contradicts its metadata")
    if (meta.get("finite_normalization") is not False
            or meta.get("geometric_solid_angle_in_stored_profile") is not False
            or meta.get("pixel_integration_repeated") is not False):
        raise ValueError("prepared response operation metadata contradicts the interface")
    # UNDULA takes surface-brightness images only; older files may still carry
    # an explicit image_units field set to "surface-brightness" or "counts".
    if meta.get("image_units") == "counts":
        raise ValueError(
            "this prepared response was made for a count image (image_units='counts'); "
            "UNDULA takes surface-brightness images only: convert the "
            "count-rate images first with undula.io.count_rate_to_surface_brightness "
            "and rebuild the prepared response from its raw stamps")
    if meta.get("image_units") not in (None, "surface-brightness"):
        raise ValueError(f"prepared response records unknown image units "
                         f"{meta.get('image_units')!r}; UNDULA takes surface-brightness "
                         "images only")
    if a.ndim == 4:
        gx, gy = positions[0, :, 0], positions[:, 0, 1]
        if (not np.allclose(positions[..., 0], gx[None], rtol=0, atol=1e-12)
                or not np.allclose(positions[..., 1], gy[:, None], rtol=0, atol=1e-12)):
            raise ValueError("prepared response source positions must form a tensor grid")
        for key, expected in (("grid_x", gx), ("grid_y", gy)):
            if key in meta and not np.array_equal(np.asarray(meta[key]), expected):
                raise ValueError(f"prepared response {key} contradicts its source positions")
    return a


def write_prepared_response(path, product):
    """Save the samples and their provenance without renormalizing.

    The checksum covers numerical samples. The JSON metadata separately records
    the completed operations and the source positions. Files use only numeric
    arrays and Unicode strings; loading never enables pickle.
    """
    samples = validate_prepared_response(product)
    record = dict(schema=SCHEMA, pixel_integrated=True, storage=STORAGE,
                  metadata=product.metadata,
                  sample_sha256=_array_hash(samples), shape=list(samples.shape))
    payload = json.dumps(record, default=_json_value, sort_keys=True, allow_nan=False)
    path = Path(path)
    with atomic_path(path) as temporary:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, prepared_response_schema=np.array(SCHEMA),
                                stamps=samples, oversample=product.oversample,
                                origins=product.origins, metadata_json=np.array(payload))
    return record


def read_prepared_response(path):
    """Load and validate a completed physical product without applying any operation."""
    with np.load(path, allow_pickle=False) as data:
        if str(data["prepared_response_schema"]) != SCHEMA:
            raise ValueError(REBUILD_MESSAGE)
        record = json.loads(str(data["metadata_json"]))
        samples = np.array(data["stamps"], float, copy=True)
        sampling = tuple(np.asarray(data["oversample"], float))
        origins = np.array(data["origins"], float, copy=True)
    if record.get("schema") != SCHEMA or record.get("pixel_integrated") is not True:
        raise ValueError("incomplete prepared-response operation record")
    if record.get("storage") != STORAGE:
        raise ValueError("unsupported prepared-response storage convention")
    if (list(samples.shape) != record.get("shape")
            or _array_hash(samples) != record.get("sample_sha256")):
        raise ValueError("prepared-response sample checksum or shape mismatch")
    # Older prepared-response files repeat the image units at the top level.
    if ("image_units" in record
            and record["image_units"] != record["metadata"].get("image_units")):
        raise ValueError("prepared-response calibration units contradict its metadata")
    product = PreparedResponse(stamps=samples, oversample=sampling, origins=origins,
                               metadata=record["metadata"])
    validate_prepared_response(product)
    return product
