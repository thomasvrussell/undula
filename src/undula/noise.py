"""Per-pixel diagonal noise models and masks.

Each `ReferenceExposure` and `ScienceExposure` carries scene-independent
``noise`` (Sigma~ or Xi~) for the fit and optionally ``physical_noise``
(Sigma or Xi) for covariance actions, photometric variance and Monte Carlo
draws. Both `DiagonalNoise` objects must have the same length and valid-pixel
mask (`check_physical_noise`). `scene_independent_variance` and
`physical_variance` return the flat maps.

**Weighting and propagation.**

* Sigma~^{-1} weights the reference GLS residual (Sec. 3.2, Eq. "gls-objective").
  The solver needs only the action v -> Sigma~^{-1} v.
* Xi~ enters the scene-independent difference covariance calC (Sec. 3.5,
  Eqs. "practical-input-covariance-components", "practical-background-covariance").
  Its inverse enters the joint fit through the deflated weighting operator
  calM (Sec. 4.1, Eq. "joint-deflated-precision").
* `weights(nsamp)` returns the flat diagonal w~ of Sigma~^{-1} or Xi~^{-1}.
  `ResponseOperator` caches it and multiplies elementwise. Masked pixels
  have zero weight and drop out of the sums. Invalid values must be excluded
  by selection because multiplying a NaN by zero still gives NaN.
* `undula.mc` draws sqrt(Sigma_ii) z for reference pixels and sqrt(Xi_ll) z
  for science pixels (Sec. 5.7, Eq. 43 (eq:physical-noise-covariances)).

**Scope of the diagonal model.** Native sampling avoids resampling
correlations. IPC, PPC, read noise and calibration can still correlate pixels.
Diagonal inputs are exact for the Roman simulation's independent noise and
approximate for JWST. Propagation includes the correlated reconstruction
term B Pi B^dagger (Sec. 3.3).
Omitted input correlations require separate assessment.

The paper permits correlated covariances within each data vector. This
implementation follows Sec. 5 and requires diagonal inputs. Correlated
weighting would require a precision operator in place of elementwise weights
(the shape check rejects a matrix). Correlated physical noise would require
a covariance action and a square-root action or equivalent simulator. The
fit can stay fixed when only the physical model changes.
"""
from __future__ import annotations

import numpy as np

__all__ = ["DiagonalNoise", "physical_variance", "scene_independent_variance",
           "check_physical_noise"]


class DiagonalNoise:
    r"""Independent per-pixel noise: variance map + mask.

    variance : scalar or array broadcastable to the exposure's flat
               pixel vector -- the per-pixel variance of a diagonal
               covariance: the scene-independent Sigma~ / Xi~ (Eq.
               "practical-input-covariance-components") when the object
               is an exposure's ``noise``, the physical Sigma / Xi (Eq.
               "physical-noise-covariances") when it is its
               ``physical_noise``.
    mask     : optional boolean array, True = pixel is VALID.  Masked
               (False) pixels receive zero weight.

    Inputs are copied into immutable numeric snapshots at construction.
    The public variance and mask attributes are read-only. To change either,
    construct a new noise model and rebuild the affected fit or covariance
    context; existing operators and cached products keep their original model.
    Working arrays returned by weights(), variances(), and valid() remain
    independent and writable.

    Paper
    -----
    Sec. 3.5 (sec:practical-v), Scene-Independent Whitening.
      variance     as an exposure's ``noise``: the diagonal of \widetilde\Sigma
                   (reference) or \widetilde\Xi (science)
                   Eq. 60 (eq:practical-input-covariance-components);
                   as its ``physical_noise``: the diagonal of \Sigma or \Xi
                   Eq. 43 (eq:physical-noise-covariances);
                   in the diagonal form Sec. 5 (sec:computation) states for the
                   implementation
      mask         the valid pixels: flagged pixels are excluded from the pixel
                   vectors   Sec. 2 (sec:model)
      weights      the diagonal of \widetilde\Sigma^{-1} (or \widetilde\Xi^{-1}), zero on
                   flagged pixels   Eq. 27 (eq:gls-objective), Eq. 71 (eq:joint-objective)
    """

    def __init__(self, variance, mask=None):
        v = np.asarray(variance, float)
        m = None if mask is None else np.asarray(mask, bool)
        if not np.all(np.isfinite(v)):
            # a non-finite variance is an error on a VALID pixel; under a
            # masked pixel it is replaced by a finite placeholder, because
            # that pixel's weight is zero anyway and 0 * nan = nan would
            # poison every product (Sec. 2: flagged pixels are excluded from
            # the pixel vectors throughout)
            if m is None:
                raise ValueError(
                    "noise variance must be finite everywhere when no mask "
                    "is given; exclude bad pixels with the mask")
            vf, mf = np.broadcast_arrays(v.ravel() if v.ndim else v, m.ravel())
            if np.any(~np.isfinite(vf) & mf):
                raise ValueError(
                    "noise variance is not finite on a VALID pixel; mask it")
            v = np.where(np.isfinite(v), v, 1.0)
        if np.any(v <= 0):
            raise ValueError(
                "noise variance must be strictly positive everywhere; "
                "exclude bad pixels with the mask, not with zero/negative "
                "variance"
            )
        # Bytes-backed arrays cannot be made writable through the public view.
        # This is one construction-time copy, never a per-action hash or copy.
        self._variance = np.frombuffer(v.tobytes(order="C"), dtype=v.dtype).reshape(v.shape)
        self._mask = (None if m is None else
                      np.frombuffer(m.tobytes(order="C"), dtype=m.dtype).reshape(m.shape))

    @property
    def variance(self):
        """The construction-time variance snapshot (read-only)."""
        return self._variance

    @property
    def mask(self):
        """The construction-time valid-pixel mask (read-only), or None."""
        return self._mask

    def __reduce__(self):
        # Pickle/deepcopy must restore the same immutable ownership contract.
        return type(self), (self.variance, self.mask)

    @classmethod
    def uniform(cls, sigma) -> "DiagonalNoise":
        """Homoscedastic noise with standard deviation sigma."""
        return cls(float(sigma) ** 2)

    def _flat_variance(self, nsamp: int) -> np.ndarray:
        """Variance as a flat (nsamp,) vector; accepts scalar, flat, or
        image-shaped (raveled row-major, matching image order)."""
        v = self.variance.ravel() if self.variance.ndim else self.variance
        if v.ndim and v.size != nsamp:
            raise ValueError(
                f"variance has {v.size} entries, exposure has {nsamp} "
                "pixels")
        return np.broadcast_to(v, (nsamp,)).astype(float).copy()

    def weights(self, nsamp: int) -> np.ndarray:
        r"""Flat (nsamp,) GLS weight vector w~_i = mask_i / variance_i,
        the diagonal of Sigma~^{-1} (or Xi~^{-1}) of Eq.
        "gls-normal-equation" (Eq. "joint-deflated-precision"); zero weight = exact
        exclusion of the pixel (Sec. 2: masked pixels are excluded
        from the pixel vectors throughout), provided its value is finite.

        Paper
        -----
        Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing.
          nsamp        the number of the exposure's pixels
          returns      the diagonal of \widetilde\Sigma^{-1}, the weighting of the
                       reference-only fit (Eq. 27 (eq:gls-objective),
                       Eq. 28 (eq:gls-normal-equation)); for a science exposure of the
                       joint fit, the diagonal of \widetilde\Xi^{-1}
                       (Eq. 71 (eq:joint-objective), Eq. 74 (eq:joint-deflated-precision));
                       zero on flagged pixels, which Sec. 2 (sec:model) excludes
        """
        w = 1.0 / self._flat_variance(nsamp)
        if self.mask is not None:
            m = self.mask.ravel()
            if m.size != nsamp:
                raise ValueError(
                    f"mask has {m.size} entries, exposure has {nsamp} pixels"
                )
            w[~m] = 0.0
        return w

    def variances(self, nsamp: int) -> np.ndarray:
        r"""Flat (nsamp,) variance vector (masked pixels: +inf).

        Paper
        -----
        Sec. 3.5 (sec:practical-v), Scene-Independent Whitening.
          returns      the diagonal of the covariance this object holds:
                       \widetilde\Sigma / \widetilde\Xi as ``noise``
                       (Eq. 60 (eq:practical-input-covariance-components)), \Sigma / \Xi
                       as ``physical_noise`` (Eq. 43 (eq:physical-noise-covariances));
                       +inf on flagged pixels
        """
        v = self._flat_variance(nsamp)
        if self.mask is not None:
            v[~self.mask.ravel()] = np.inf
        return v

    def valid(self, nsamp: int) -> np.ndarray:
        """Flat (nsamp,) boolean valid-pixel mask (all True without a
        mask).

        Paper
        -----
        Sec. 2 (sec:model), The data model.
          returns      the pixels that enter the exposure's pixel vector; flagged
                       pixels are excluded   Sec. 2 (sec:model)
        """
        if self.mask is None:
            return np.ones(int(nsamp), bool)
        m = np.asarray(self.mask, bool).ravel()
        if m.size != nsamp:
            raise ValueError(
                f"mask has {m.size} entries, exposure has {nsamp} pixels")
        return m.copy()


def _masked_variance(noise: DiagonalNoise, nsamp: int) -> np.ndarray:
    """Flat host variance of ``noise`` with 0.0 on the masked pixels."""
    v = noise._flat_variance(int(nsamp))
    v[~noise.valid(nsamp)] = 0.0
    return v


def physical_variance(exposure):
    r"""The flat host array of an exposure's PHYSICAL variance: the
    diagonal of Sigma (reference) or Xi (science) of Eq.
    "physical-noise-covariances", read from ``exposure.physical_noise``
    (0.0 on masked pixels), or None when the exposure carries none (the
    map belongs to the image).  A consumer that needs a physical map and
    gets None falls back to `scene_independent_variance` and logs a notice.

    Paper
    -----
    Sec. 3.3 (sec:noise-performance), Difference-Image Statistics.
      returns      the diagonal of \Sigma (reference exposure) or \Xi (science
                   exposure), 0.0 on flagged pixels
                   Eq. 43 (eq:physical-noise-covariances)
    Formula, Eq. 43 (eq:physical-noise-covariances):
      \Sigma_{ij} := \mathbb E[\epsilon_i\epsilon_j^* \mid f],
      \Xi_{\ell m} := \mathbb E[\eta_\ell\eta_m^* \mid f, F_b]
    """
    pn = getattr(exposure, "physical_noise", None)
    if pn is None:
        return None
    return _masked_variance(pn, exposure.geometry.nsamp)


def scene_independent_variance(exposure) -> np.ndarray:
    r"""The flat host array of an exposure's SCENE-INDEPENDENT variance:
    the diagonal of Sigma~ (reference) or Xi~ (science) of Eq.
    "practical-input-covariance-components", read from
    ``exposure.noise`` (0.0 on masked pixels) -- the covariance the fit
    weights with.

    Paper
    -----
    Sec. 3.5 (sec:practical-v), Scene-Independent Whitening.
      returns      the diagonal of \widetilde\Sigma (reference exposure) or
                   \widetilde\Xi (science exposure), 0.0 on flagged pixels
                   Eq. 60 (eq:practical-input-covariance-components)
    Formula, Eq. 60 (eq:practical-input-covariance-components):
      \Sigma_{ij} = \widetilde\Sigma_{ij} + \Sigma'_{ij},
      \Xi_{\ell m} = \widetilde\Xi_{\ell m} + \Xi'_{\ell m}
    """
    return _masked_variance(exposure.noise, exposure.geometry.nsamp)


def check_physical_noise(noise: DiagonalNoise, physical_noise, nsamp: int,
                         what: str = "exposure"):
    """Validate an exposure's optional ``physical_noise`` against its
    ``noise``: a `DiagonalNoise` (the
    diagonal of Sigma / Xi of Eq. "physical-noise-covariances") with a
    variance of the exposure's length, the SAME valid-pixel mask as
    ``noise`` (mask None = every pixel valid), finite and > 0 on the
    valid pixels.  Returns it (None passes through)."""
    if physical_noise is None:
        return None
    if not isinstance(physical_noise, DiagonalNoise):
        raise TypeError(
            f"{what}: physical_noise must be a DiagonalNoise (the diagonal of "
            "the physical covariance, Eq. 'physical-noise-covariances'), got "
            f"{type(physical_noise).__name__}; wrap a variance map as "
            "DiagonalNoise(var_phys, mask=<the same mask as noise>)")
    nsamp = int(nsamp)
    try:
        noise._flat_variance(nsamp)
        v = physical_noise._flat_variance(nsamp)
    except ValueError as exc:
        raise ValueError(f"{what}: physical_noise and noise must both have "
                         f"the exposure's {nsamp} pixels ({exc})") from None
    m = noise.valid(nsamp)
    if not np.array_equal(physical_noise.valid(nsamp), m):
        raise ValueError(
            f"{what}: physical_noise must carry the same valid-pixel mask as "
            "noise (the paper's pixel vectors exclude the same flagged pixels "
            "for both covariances); pass the same mask to both")
    vv = v[m]
    if not np.all(np.isfinite(vv)) or np.any(vv <= 0):
        raise ValueError(f"{what}: physical_noise must be finite and > 0 on "
                         "every valid pixel")
    return physical_noise


def finite_image(image, noise: DiagonalNoise, what: str = "exposure"):
    """The pixel vector with every value under the mask finite.

    The paper excludes flagged pixels from the pixel vectors throughout
    (Sec. 2); the package realizes that with a zero weight, which works
    only when the excluded value is finite (0 * nan = nan would poison
    the whole adjoint, Eq. "static-adjoint-nufft-action").  A non-finite
    value under a masked pixel is therefore replaced by zero (a copy);
    one on a valid pixel is refused. Exposure images use the host-array
    boundary; transfer device images explicitly before construction. Finite
    host images are returned untouched."""
    if (hasattr(image, "__cuda_array_interface__")
            or callable(getattr(image, "get", None))):
        raise TypeError(f"{what} image must be a host array; explicitly transfer "
                        "the device image to host before constructing the exposure")
    img = np.asarray(image, float)
    bad = ~np.isfinite(img)
    if not bad.any():
        return image
    if noise is None or noise.mask is None:
        raise ValueError(f"{what} image has non-finite pixels and no mask")
    m = np.asarray(noise.mask, bool).ravel()
    if m.size != img.size:
        raise ValueError(
            f"{what} image has {img.size} pixels, mask has {m.size}")
    if np.any(bad.ravel() & m):
        raise ValueError(
            f"{what} image has non-finite values on VALID pixels; mask them")
    return np.where(bad, 0.0, img)
