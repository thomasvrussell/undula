"""Calibrated Level 2 exposures, the STPSF recipes and the chief-ray projection.

SCI and uncertainty units are retained. The instrument recipes (the
space-telescope note's Figure 8) supply the effective PSF e_r, anchored at its
source position, with the pixel window in it once. For a WCS fitted to
centroids, the WCS offset vector c is measured on the profile
e_r(u - r) / Omega_geo(u) of the WCS reference stars' spectral shape
(surface-brightness images only), and the geometry composes the WCS with
H: r -> r + c once (the note's Figure 7). Static and transient PSFs keep their own spectra and
share that projection. The geometric solid angles stay with the pixels and never enter
the PSF arrays.
"""

from __future__ import annotations

# Every name the former single module bound stays importable from here (tests,
# examples and external drivers use private names); the imports marked noqa
# are such re-exports.  The code is in the pieces of ``undula.io._level2``.
import json  # noqa: F401
import logging
import os  # noqa: F401
import re  # noqa: F401
from dataclasses import dataclass, field  # noqa: F401

import numpy as np  # noqa: F401

from ..geometry import (  # noqa: F401
    WCS_TYPE_HELP,
    ExposureGeometry,
    _wcs_pixel_solid_angle,
    normalize_wcs_position_type,
)
from ..response import (  # noqa: F401
    PSF_GAUGES,
    PSF_TYPE_HELP,
    EPSFTransfer,
    GriddedEPSFTransfer,
    _sampling_xy,
)
from ._level2 import exposure, placement, products, stamps, transfers  # noqa: F401
from ._level2.exposure import (  # noqa: F401
    _UNSET,
    JWST_DQ_BITS,
    NOISE_POLICIES,
    Level2Exposure,
    _load_mask,
    check_exposure_bunit,
    mask_from_dq,
    noise_split,
    read_level2,
    valid_mask,
)
from ._level2.placement import (  # noqa: F401
    ASPECT_MAX,
    SKEW_MAX_DEG,
    PlacedExposure,
    _check_box_coverage,
    _detector_offset,
    _geometric_solid_angle_model,
    _with_physical_noise,
    place_exposure,
    tile_from_exposure,
)
from ._level2.products import (  # noqa: F401
    _is_mjy_per_sr,
    _json_default,
    ab_mag,
    flux_to_jy,
    plane_unit_sr,
    read_products,
    validate_surface_brightness_unit,
    write_products,
    write_summary_text,
)
from ._level2.stamps import (  # noqa: F401
    _DETECTOR_EXTENSIONS,
    _OPTICS_EXTENSIONS,
    _SELF_DESCRIBING,
    _STPSF_SOFTWARE,
    _TILT,
    EPSF_CONVENTIONS,
    STAMP_SUM_MAX,
    STAMP_SUM_SPREAD_MAX,
    _calibration_position,
    _check_charge_diffusion,
    _fits_psf_grid,
    _header_record,
    _header_value,
    _history,
    _image_psf_like,
    _meta_comment,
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
    check_stamp_sums,
)
from ._level2.transfers import (  # noqa: F401
    EPSFGrid,
    _grid_from_mapping,
    _grid_from_psf_grid_fits,
    _is_grid,
    _local_optical_grid,
    _single_stamp,
    _tensor_grid,
    epsf_transfer_for_exposure,
    epsf_transfer_from_grid,
    epsf_transfer_from_stamp,
    read_epsf_grid,
    reference_chief_ray_geometry,
)
from .adapters import (  # noqa: F401
    TileDefinition,
    effective_psf,
    epsf_transfer,
    tile_definition,
    wcs_geometry,
    wcs_rectangle_geometry,
)

logger = logging.getLogger("undula.io.level2")

__all__ = [
    "Level2Exposure",
    "read_level2",
    "JWST_DQ_BITS",
    "mask_from_dq",
    "valid_mask",
    "noise_split",
    "tile_from_exposure",
    "PlacedExposure",
    "place_exposure",
    "reference_chief_ray_geometry",
    "EPSFGrid",
    "read_epsf_grid",
    "epsf_transfer_from_grid",
    "epsf_transfer_from_stamp",
    "epsf_transfer_for_exposure",
    "check_stamp_sums",
    "plane_unit_sr",
    "flux_to_jy",
    "ab_mag",
    "write_products",
    "read_products",
    "STAMP_SUM_MAX",
    "STAMP_SUM_SPREAD_MAX",
    "EPSF_CONVENTIONS",
    "SKEW_MAX_DEG",
    "ASPECT_MAX",
]


def __getattr__(name):
    if name == "plane_pixel_sr":
        raise AttributeError(
            "undula.io.level2.plane_pixel_sr was renamed to "
            "undula.io.level2.plane_unit_sr"
        )
    raise AttributeError(f"module 'undula.io.level2' has no attribute {name!r}")
