"""A flat-fielded count-rate image to surface brightness (the space-telescope
note, Figure 4: B_i = P U_i).

UNDULA takes surface-brightness images only.  A pipeline whose product is a
flat-fielded count rate U_i converts it here, with the product's photometric
constant P, before it hands its images to UNDULA.  UNDULA's main flow never
calls this function.
"""
from __future__ import annotations

import numpy as np

__all__ = ["count_rate_to_surface_brightness"]


def count_rate_to_surface_brightness(count_rate, photometric_constant, *,
                                     error=None, variance=None):
    """B_i = P U_i (the space-telescope note, Figure 4).

    count_rate            the flat-fielded count-rate image U_i
    photometric_constant  P, one positive finite number: surface brightness per unit
                          count rate (MJy/sr per count-rate unit; PHOTMJSR in a JWST header)
    error, variance       optional arrays of the same image: returned times P and P**2

    Returns (surface_brightness, error, variance); what was not given comes back as None.
    The arrays come back as float64.  Pure arithmetic: no file is read and nothing
    else is changed.
    """
    value = np.asarray(photometric_constant)
    if (value.ndim != 0 or value.dtype.kind not in "iuf"
            or not np.isfinite(value) or value <= 0):
        raise ValueError(
            "photometric_constant must be one positive finite number, P in B_i = P U_i "
            f"(the surface brightness per unit count rate), got {photometric_constant!r}")
    P = float(value)
    surface_brightness = np.asarray(count_rate, dtype=np.float64) * P
    if error is not None:
        error = np.asarray(error, dtype=np.float64) * P
    if variance is not None:
        variance = np.asarray(variance, dtype=np.float64) * (P * P)
    return surface_brightness, error, variance
