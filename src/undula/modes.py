"""The fundamental tile and its retained Fourier mode set.

Implements the finite scene representation of the paper (Sec. 2.2):
sources restricted to an L x L tile are represented on the discrete
frequencies nu_k = k/L, |nu_k| <= nu_c (the retained Fourier-mode set F_L), with
k integer.  A scene is stored as a complex (side, side) coefficient grid
with side = 2 kmax + 1, kmax = floor(cutoff * L), in k-order
-kmax..kmax per axis; entries outside the circular band are identically
zero.

Conventions (shared by every module downstream):

* grid axis 0 pairs with the y coordinate, axis 1 with x;
* the synthesis sign is positive, f(x) = sum_k coeff[ky, kx]
  e^{+2 pi i (kx x + ky y) / L} (Eq. "scene-synthesis"), matching the
  response rows of Eq. "row" in their centered form
  A[i, k] = W_i(nu_k) e^{+2 pi i nu_k . x_i} (Eq. "static-centered-transfer");
* a unit point source at x has the coefficients
  vartheta_k(x) = (1/L^2) e^{-2 pi i nu_k . x} on the band
  (Eq. "scenespace"; the 1/L^2 IS included -- see ModeSet.point_source):
  rendering them through the transient response gives the unit-flux
  template t_l = K-ring_l(x) of Eq. "S".

The full complex grid is kept (no rfft half-plane): Hermitian symmetry
of every physical quantity then emerges automatically from the symmetric
mode set and real-valued data (including a two-stage ``VaryingTransfer``,
whose thinned mode subset is closed under nu -> -nu). The representation
does not impose this symmetry explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["ModeSet"]


BAND_SLACK = 1e-9
"""Absolute slack on cutoff * L in the band test and in
kmax = floor(cutoff * L): Eq. "modelist" retains |nu_k| <= nu_c, and a
product that is an integer in exact arithmetic must not lose its edge
ring to floating point."""


@dataclass(frozen=True)
class ModeSet:
    r"""Retained Fourier modes of one tile.

    L      -- tile side in native science pixels (the shared plane unit).
    cutoff -- the common cutoff spatial frequency nu_c (cycles per shared-plane
              unit), chosen to bound the Fourier support of all transported
              effective response kernels K_i, K_l and K-ring_l (Sec. 2.2);
              may exceed 0.5 (undersampled detectors), in which case
              side = 2 kmax+1 > L
              and plane-grid synthesis must fold with accumulation
              (periodic sampling aliases modes differing by the grid period).
    kmax   -- largest integer mode index, floor(nu_c L).
    side   -- side of the square coefficient grid, 2 kmax + 1; the
              paper's mode count M = |F_L| is ``n_band`` (circular band).

    Paper
    -----
    Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
      L            the side L of the fundamental tile \mathcal T_L
                   Sec. 2.2 (sec:finite-scene)
      cutoff       the common cutoff spatial frequency \nu_c
                   Sec. 2.2 (sec:finite-scene), Eq. 9 (eq:modelist)
      band         \mathcal F_L on the storage grid   Eq. 9 (eq:modelist)
      n_band       M = |\mathcal F_L|   Eq. 9 (eq:modelist)
      point_source \vartheta^\alpha(\bm x)   Eq. 10 (eq:scenespace)
    Formula, Eq. 9 (eq:modelist):
      \mathcal F_L := \{\bm\nu_{\bm k} = \bm k/L : |\bm\nu_{\bm k}| \le \nu_c\},
      M := |\mathcal F_L|
    Beyond the paper: ``kmax`` and ``side`` (the square (side, side) grid that
      stores the coefficients, zero outside \mathcal F_L) and ``BAND_SLACK`` (the
      rounding slack that keeps the closed disc of Eq. 9 (eq:modelist)).
    """

    L: int
    cutoff: float
    kmax: int = field(init=False)
    side: int = field(init=False)

    def __post_init__(self):
        if self.L <= 0:
            raise ValueError(f"tile side L must be positive, got {self.L}")
        if self.cutoff <= 0:
            raise ValueError(f"band cutoff must be positive, got {self.cutoff}")
        # 1e-9 slack: a cutoff*L that is an integer in intent but not in
        # binary (0.29 * 100 = 28.999999999999996) must keep the edge
        # ring that Eq. "modelist"'s CLOSED inequality retains
        object.__setattr__(self, "kmax",
                           int(np.floor(self.cutoff * self.L + BAND_SLACK)))
        object.__setattr__(self, "side", 2 * self.kmax + 1)


    # -- derived grids (computed on demand; small, cached by callers) ------
    @property
    def kgrid(self) -> tuple[np.ndarray, np.ndarray]:
        r"""Integer mode grids (KX, KY), each (side, side); KX varies
        along axis 1.

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          returns      the integer vectors \bm k of \bm\nu_{\bm k} = \bm k/L on the
                       storage grid   Eq. 9 (eq:modelist)
        """
        k = np.arange(-self.kmax, self.kmax + 1)
        return np.meshgrid(k, k)

    @property
    def band(self) -> np.ndarray:
        r"""Boolean (side, side) circular band mask |nu| <= cutoff.

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          returns      the retained set \mathcal F_L, the closed disc
                       |\bm\nu_{\bm k}| \le \nu_c   Eq. 9 (eq:modelist)
        """
        k = np.arange(-self.kmax, self.kmax + 1)
        return np.hypot(k[None, :], k[:, None]) <= self.cutoff * self.L + BAND_SLACK

    @property
    def freqs(self) -> tuple[np.ndarray, np.ndarray]:
        r"""Mode frequencies (NUx, NUy) in cycles per native pixel,
        (side, side).

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          returns      \bm\nu_{\bm k} = \bm k/L on the storage grid   Eq. 9 (eq:modelist)
        """
        axis = np.arange(-self.kmax, self.kmax + 1) / self.L
        return np.meshgrid(axis, axis)

    @property
    def freqs_flat(self) -> np.ndarray:
        r"""(side*side, 2) flattened frequency list [nu_x, nu_y]
        (row-major grid).

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          returns      the frequencies \bm\nu_\alpha, one row per grid entry (the
                       retained ones are those of \mathcal F_L)   Eq. 9 (eq:modelist)
        """
        axis = np.arange(-self.kmax, self.kmax + 1) / self.L
        grid = np.empty((self.side, self.side, 2))
        grid[..., 0] = axis
        grid[..., 1] = axis[:, None]
        return grid.reshape(-1, 2)

    @property
    def n_band(self) -> int:
        r"""Number of retained (in-band) modes.

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          returns      M = |\mathcal F_L|   Eq. 9 (eq:modelist)
        """
        return int(self.band.sum())

    def point_source(self, x) -> np.ndarray:
        r"""Coefficient grid of a UNIT-FLUX point source at plane
        position ``x`` (any position, not necessarily a transient's).

        vartheta_k(x) = (1/L^2) e^{-2 pi i nu_k . x} on the band,
        zero outside -- exactly the paper's Eq. "scenespace" (the paper
        writes this vector vartheta, not delta, which it reserves for
        the Kronecker and Dirac deltas).  Rendering this
        grid through a (transient) response operator gives the unit-flux
        template t_l = K-ring_l(x) of Eq. 14 (eq:S).  Its units follow the
        geometry's unit conversion: on a real WCS a fitted amplitude is a
        flux density (MJy for an image in MJy/sr; see `undula.geometry`).

        Paper
        -----
        Sec. 2.2 (sec:finite-scene), A finite-dimensional Fourier representation.
          x            the source position \bm x_\star; at the adopted position
                       \check{\bm x}_{\star,b}, rendered, it gives the adopted template
                       \check t_\ell   Eq. 15 (eq:joint-adopted-template)
          returns      \vartheta^\alpha(\bm x) on \mathcal F_L, zero outside; rendered
                       through the transient response it gives
                       t_\ell = \mathring K_\ell(\bm x_\star)   Eq. 10 (eq:scenespace),
                       Eq. 14 (eq:S)
        Formula, Eq. 10 (eq:scenespace):
          \vartheta^\alpha(\bm x_\star) := \frac{1}{L^2}
              \exp(-2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm x_\star)
        """
        x = np.asarray(x, float)
        NUx, NUy = self.freqs
        phase = np.exp(-2j * np.pi * (NUx * x[0] + NUy * x[1]))
        return phase * self.band / self.L**2

    def validate_coefficients(self, coeff) -> None:
        """Raise ValueError if ``coeff`` (the paper's trial coefficient
        vector h^alpha) is not a (side, side) coefficient grid."""
        coeff = np.asarray(coeff)
        if coeff.shape != (self.side, self.side):
            raise ValueError(
                f"coefficient grid has shape {coeff.shape}, expected "
                f"({self.side}, {self.side}) for L={self.L}, "
                f"cutoff={self.cutoff}"
            )
