"""The local-stationary whitening of paper Sec. 5.5 and the products
built on it: the PRODUCTION tier of the covariance-rooted operators.

The exact machinery applies the scene-independent covariance C of the
native difference (Eq. "practical-background-covariance"; joint member
C_J, Eq. "joint-background-covariance") through nested ridged solves
and is the CERTIFICATION baseline (``undula.photometry``,
``undula.exact_whitening``).  This module provides the production tier of
Sec. 5.5: within overlapping windows the covariance is treated as
stationary, with a window kernel varrho_n sampled DETERMINISTICALLY
from exact covariance columns C e_l (`sample_window_kernels`; no Monte
Carlo enters any frozen operator). Ensemble estimates serve only to validate
the operator. The covariance component is chosen upstream and the kernel
is never measured from the data, so the scene cannot contaminate it.

Both constructions share every function here.  The paper writes the
construction label oslash of Section 5 on each object (varrho_{oslash,n},
Lambda_{oslash,n}, V-bullet_oslash, D-bullet_oslash, script-E_oslash):
omitted for the reference-only construction, J for the joint one, whose
kernels come from C_J.  The docstrings below drop it.

Products:

* `WhiteningTransform` / `delivered_difference` -- the adopted whitening
  transformation V-bullet of Eq. "adopted-whitening-action" (actions
  W3 / W4 of Table 1): the window transforms U_n of Eq.
  "ideal-local-whitener-action", blended by Eq.
  "ideal-local-whitener-blend", with Scatter/Gather around them; its
  adjoint is Eq. "adopted-whitening-adjoint" (W5 / W6) and the
  delivered difference D-bullet Eq. "delivered-difference".  Built from
  the SCENE-INDEPENDENT component only (Eq.
  "practical-background-whitening"), so a physical-component kernel set
  is refused.
* `IdentityTransform` -- the identity science-side transformation V = I
  of the workflow's second mode (``science_side_transformation =
  "identity"``, an implementation option beside the paper's flow): the
  native difference is then the delivered difference.  It has the
  ``apply`` / ``adjoint`` interface of `WhiteningTransform`, whose
  ``name`` is "scene-independent-whitening" (``SCIENCE_SIDE_TRANSFORMATIONS``).
* `whitening_residual` -- the whitening check of Sec. 6.2, Eq.
  "wc-whitening-error", with the ORIGINAL covariance action;
  `whitening_check` runs it at a fixed pixel sample (window interiors,
  seams, mask edges, frame edges, the transient) for the workflow,
  holding as many pixels per class as asked when the frame has them and
  saying why not otherwise.
Detection imagery lives in ``undula.detection``; it has a distinct score
contract and reuses the adopted science-side transform.

One-map consistency is the contract of the module: each product applies
ONE frozen operator to its data, template and normalisation alike.  The
paper's photometric weight is ``undula.photometry.support_weight``
(Sec. 5.6); the superseded stationary-kernel routes were removed.

Geometry (Sec. 5.5, Eqs. "retained-lags" and "window-parameters";
`WindowTiling`).  xi_c is the finite correlation range of C:
`sample_window_kernels` reads it off the exact columns C e_l it
computes -- first the column at the valid pixel nearest the frame
centre, then every probe column of every window -- each column giving
the smallest Chebyshev lag r = max(|xi_x|, |xi_y|) >= 1 beyond which
the column keeps at most ``xi_c_leakage`` (`XI_C_LEAKAGE` = 1e-2) of
its absolute mass on valid pixels (the leakage rule).  The largest
range over the columns wins, so columns at frame edges and next to
masks count; when it exceeds the range the tiling was built with, the
tiling is rebuilt and the windows re-probed (at most `MAX_REPROBES`
times, every round recorded).  The columns the rule reads are solved at
a tolerance of at most a tenth of ``xi_c_fraction`` (`XI_C_FRACTION` =
3e-3).  The window side is
w = min(max(window_min, 4 xi_c), max(ny, nx)), with ``window_min`` =
`WINDOW_MIN` = 64 (a package choice for locality) and the factor
`MIN_WINDOW_PER_RANGE` = 4 (a side of at least 4 xi_c keeps the stride
at least w / 2, so at most two windows overlap along an axis), and the
stride is the largest admissible,
s = w - 2 xi_c; along an axis shorter than w the sweep places one
window, so a frame smaller than the window is one window.  A GIVEN
window whose stride falls below 2 xi_c with more than one window along
an axis is warned about; a given window with w < 2 xi_c + 1, and a
frame smaller than 2 xi_c + 1 pixels on a side, are refused.  Square
windows are swept from the frame corner with the smallest coordinates
at stride s, stopping along each direction at the first window that
covers the last frame pixel, and clipped to the frame, so a window W_n
is in general rectangular (h_n x w_n).  The padded grid of the window
transforms has side p = w + xi_c.  The INTERIOR BOX of a window is the
set of its pixels of depth t_n(l) >= xi_c (the local-stationary note's
depth, Eq. wdepth, and its "interior guide"): the positions whose whole
lag square stays inside the window.

Range record.  Per window `WindowKernels` records the share
of its probe columns' absolute mass that lies beyond xi_c -- the
covariance Eq. "lag-truncation" drops -- the range its columns read and
the probing rounds (`WindowKernels.range_record`); one crude warning names the
windows whose share exceeds `BEYOND_RANGE_SHARE_MAX` = 0.10.  The quality
control of the truncation is the Sec. 6.2 check (`whitening_check`).

Construction (PRODUCTION, `sample_window_kernels`).  Per window the
sampled kernel varrho_n^diamond of Eq. "sampled-kernel" is
read off exact covariance columns C e_l (actions W1 / W2 of Table 1;
with ``batch_probes=False``; the default grouped route is below) at
the probe pixels -- by default ONE probe, the valid pixel nearest the
centre of the interior box -- averaging at each lag xi only the pairs
(l, l + xi) with both pixels valid and inside W_n (the eligible pairs
Q_n(xi) of Eq. "local-frozen-kernel"), with its own count |S_n(xi)|,
and symmetrised into varrho_n^square; every lag of the square is
retained, with no radial taper.  A lag counts as covered when it has a
sampled pair at xi OR at -xi: the pair sampled at -xi from probe l is
the pair (l - xi, l) of lag xi, an element of Q_n(xi) read from the
other column by the symmetry of C, so the symmetrisation of Eq.
"sampled-kernel" gives the lag that value (counted in
``WindowKernels.mirror_lags``).  While a lag that has an
eligible pair in W_n is not covered, probes are added: each is the
valid pixel of W_n (interior box or rim) that covers the most uncovered
lags, ties going to the fixed candidate order (box centre, box lattice,
then the rim by decreasing depth); at most ``MAX_ADDED_PROBES`` = 8 are
added per window.  A lag is MISSING only when Q_n(xi) is empty -- then
Q_n(-xi) is empty too, so a missing lag never has a mirror -- or when
the cap left it uncovered (recorded in ``WindowKernels.capped_lags`` and
warned about); the fill step of the completion map K_n of Eq.
"corrected-kernel" takes it from the nearest window whose kernel has it
(counted in ``WindowKernels.supplied_lags``); a window with no valid pixel
takes the whole kernel of the nearest probed window.  With
``batch_probes=False``, one covariance action per pixel whose column is
used (each column is computed once per call).  By default
(``batch_probes=True``) the windows' first probes share grouped
multi-impulse actions and each column is read inside a cell around its
impulse, exact only under Eq. "lag-truncation"; an inferred range first
takes a pilot round of eight columns.  No draw anywhere.

Positivity.  The padded spectrum Lambda_n of Eq.
"ideal-local-whitener-action" is real (even kernel) but not necessarily
positive.  Eq. "corrected-kernel" states the rule: raise only the
zero-lag entry, when needed to make the padded spectrum strictly
positive.  The recipe is the local-stationary note's Eq. recipe-floor:
d_n = max{0, tau_n - min_k Lambda^raw_n[k]} with tau_n = 1e-4 max_k
Lambda^raw_n[k]; the margin tau_n is a numerical safeguard for the
reciprocal square root, applied also to a spectrum that is positive but
below the margin.  `WindowKernels` records the raw minimum,
tau_n and d_n of every window.

Blend.  The window outputs are combined with the profile of Eq.
"local-blend-profile": the product of two one-dimensional
cos^2[pi (|x| - b/2)_+ / (w - b)] profiles of the nominal window,
b = (2 s - w)_+, sampled at the pixel centres, normalised across
windows (Eq. "ideal-local-whitener-blend").
"""
from __future__ import annotations

import json
import logging

import numpy as np

from .difference import DifferenceResult
from .exact_whitening import _scene_independent_covariance
from .reference import _to_host


def _covariance_batch():
    """`photometry.COVARIANCE_BATCH`, read live: the environment variable
    ``UNDULA_COVARIANCE_BATCH`` decides at photometry's import whether
    callers share covariance actions across batched right-hand sides
    (off by default because lockstep inner solves can make batched calls
    slower; the multi-impulse probe sums are unaffected either way)."""
    from .photometry import COVARIANCE_BATCH
    return COVARIANCE_BATCH

logger = logging.getLogger("undula.whitening")

__all__ = ["WindowTiling", "window_tiling", "WindowKernels", "kernel_spectrum",
           "WhiteningTransform", "IdentityTransform", "sample_window_kernels",
           "delivered_difference", "whitening_residual", "whitening_check",
           "background_whitening_check", "RangeConvergenceError", "WINDOW_MIN",
           "MIN_WINDOW_PER_RANGE", "XI_C_FRACTION", "BEYOND_RANGE_SHARE_MAX",
           "MAX_REPROBES", "MAX_ADDED_PROBES", "SCIENCE_SIDE_TRANSFORMATIONS"]

#: smallest nominal window side w chosen by `sample_window_kernels`: a
#: package choice for locality, not a paper number; the side is
#: min(max(WINDOW_MIN, MIN_WINDOW_PER_RANGE x xi_c), frame side)
WINDOW_MIN = 64
#: lower limit of the window side in units of the correlation range:
#: w >= 4 xi_c keeps the stride s = w - 2 xi_c >= w / 2, so at most two
#: windows overlap along an axis (the paper's Eq. "window-parameters"
#: admits any w >= 2 xi_c + 1)
MIN_WINDOW_PER_RANGE = 4
#: relative threshold bounding probe-column solve accuracy and grouped-probe
#: crosstalk (the correlation range itself is set by `XI_C_LEAKAGE`): probe
#: columns are solved at most at a tenth of it (`COLUMN_TOL_PER_FRACTION`),
#: and the grouped-probe check (``batch_check``) warns above a tenth of it.
XI_C_FRACTION = 3e-3
#: automatic correlation range: the smallest lag r >= 1 at which the
#: absolute covariance mass of a probe column beyond r is at most this
#: share of its total absolute mass (the column's leakage)
XI_C_LEAKAGE = 0.01
#: batched-probe separation d_min = int(ratio * xi_c) (60 px at
#: xi_c = 24), never below 2 xi_c + 2 so each cell holds the retained
#: lag square
PROBE_SPACING_RATIO = 2.5
#: the columns the correlation-range rule reads are solved at a tolerance
#: of at most this fraction of ``xi_c_fraction``, so their
#: conjugate-gradient error cannot extend the range
COLUMN_TOL_PER_FRACTION = 0.1
#: re-probes allowed when the range read from the probe columns exceeds
#: the range the tiling was built with
MAX_REPROBES = 2
#: crude warning limit on the share of a probe column's absolute mass that
#: lies beyond xi_c (a loose threshold; the quality control is the
#: Sec. 6.2 whitening check)
BEYOND_RANGE_SHARE_MAX = 0.10
#: cap on the probes added per window beyond ``n_probe``
MAX_ADDED_PROBES = 8

SCENE_INDEPENDENT = "scene-independent"
#: the two science-side transformations of the workflow: the paper's
#: scene-independent whitening V-bullet (`WhiteningTransform`, mode 1) and
#: the identity V = I (`IdentityTransform`, mode 2); each class carries
#: its value as ``name``
SCIENCE_SIDE_TRANSFORMATIONS = ("scene-independent-whitening", "identity")


class RangeConvergenceError(ValueError):
    """Automatic range inference exhausted its budget before settling.

    No incomplete kernel set is returned. The diagnostics describe the
    completed probing passes so a workflow can preserve earlier artifacts
    and record the exact range, geometry and budget that caused the failure.
    """

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        non_pilot = [r for r in diagnostics["probe_rounds"] if not r.get("pilot")]
        n_reprobes = max(0, len(non_pilot) - 1)
        super().__init__(
            "automatic correlation range did not settle after "
            f"{n_reprobes} re-probe(s): "
            f"column {diagnostics['probe_location']} measured xi_c="
            f"{diagnostics['range_read']} while kernels use xi_c={diagnostics['xi_c']}; "
            f"max_reprobes={diagnostics['max_reprobes']}, frame="
            f"{diagnostics['frame_shape']}, window={diagnostics['window']}. "
            "Review the recorded history and geometry or explicitly raise the "
            "re-probe budget; no unsettled automatic kernels were accepted."
        )


def _component_name(component):
    """The canonical name of a covariance component ('weighting' is the
    former name of 'scene-independent')."""
    if component == "weighting":
        raise ValueError("component must use the canonical name 'scene-independent'")
    return component


def _valid_mask(diff):
    """Flat host validity mask of the science pixels (weight > 0)."""
    w = np.asarray(_to_host(diff.science_operator.weights), float).ravel()
    return w > 0


def _sweep(n, w, s):
    """One axis of the paper's window sweep (Sec. 5.5): origins k s for
    k = 0 .. K, K being the first window that covers the last pixel
    n - 1, each window clipped to the frame.  Returns [(origin,
    length)]."""
    K = max(0, -((w - n) // s))          # ceil((n - w) / s), or 0 if n <= w
    return [(k * s, min(k * s + w, n) - k * s) for k in range(K + 1)]


class WindowTiling:
    r"""The windows of the paper's local-stationary whitening (Sec. 5.5,
    Eqs. "retained-lags" and "window-parameters").

    ``xi_c`` is the correlation range of C (required: it is a property
    of C, never a fraction of the window);
    ``window`` is the nominal side w >= 2 xi_c + 1 and ``stride`` the
    stride s, 1 <= s <= w - 2 xi_c (default the largest admissible,
    w - 2 xi_c).  The frame must be at least 2 xi_c + 1 pixels on a side.
    Starting from the frame corner with the smallest coordinates,
    square windows of side w are placed on a grid of stride s in both
    directions, stopping along each direction at the first window that
    covers the last frame pixel; the final windows overhang the frame
    and are clipped to it, so a window W_n is in general rectangular,
    of size h_n x w_n.  The padded grid of the window transforms has
    side p = w + xi_c (``pad``; Sec. 5.5).

    The INTERIOR BOX of a window is the set of its pixels of depth
    t_n(l) >= xi_c (the local-stationary note's depth, Eq. wdepth): the
    positions whose whole lag square stays inside the window.  The
    constraints on (w, s, xi_c) keep every clipped window at least
    2 xi_c + 1 pixels on a side, so every box is nonempty.

    The blend weight stamp varpi_n of Eq. "local-blend-profile" is the
    product of two one-dimensional profiles h(x) = cos^2[pi (|x| -
    b/2)_+ / (w - b)] of the nominal window, with plateau b = (2 s -
    w)_+, sampled at the pixel centres x_j = j + 1/2 - w/2; a clipped
    window keeps the corresponding part of the nominal profile.  Every
    sample is strictly positive.

    Attributes
    ----------
    shape   : (ny, nx) of the frame.
    window  : the nominal window side w.
    xi_c    : the correlation range (lag cutoff); ``m`` is its former name.
    stride  : the stride s.
    pad     : the padded grid side p = w + xi_c.
    plateau : the plateau width b of the blend profile.
    origins : (n_win, 2) window origins (row, col), row-major over the
              grid.
    sizes   : (n_win, 2) window sizes (h_n, w_n) after clipping.

    Paper
    -----
    Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
      shape       the frame of the native difference, at least 2\xi_{\rm c}+1 pixels a
                  side                                        Sec. 5.5
      window      \mathsf w, the nominal window side          Eq. 134 (eq:window-parameters)
      xi_c        \xi_{\rm c}; the retained lags \mathcal L   Eq. 131 (eq:retained-lags)
      stride      \mathsf s                                   Eq. 134 (eq:window-parameters)
      origins, sizes  the footprints \mathsf W_n, \mathsf h_n\times\mathsf w_n, swept from
                  the frame corner and clipped to the frame   Sec. 5.5
      pad         \mathsf p=\mathsf w+\xi_{\rm c}             Sec. 5.5
      plateau     \mathsf b=(2\mathsf s-\mathsf w)_+          Eq. 140 (eq:local-blend-profile)
    Formula, Eq. 134:  \mathsf w\ge2\xi_{\rm c}+1, \quad \mathsf s\le\mathsf w-2\xi_{\rm c}
    Beyond the paper: the interior box (`box`, `depth`: the positions of depth >= xi_c, the
      local-stationary note's depth) and `probe_candidates`, the devices `sample_window_kernels`
      uses to choose the probe pixels S_n of Eq. 143 (eq:sampled-kernel).
    """

    def __init__(self, shape, window, xi_c=None, *, stride=None):
        if xi_c is None:
            raise TypeError(
                "WindowTiling(shape, window, xi_c): the correlation range "
                "xi_c of C is required (paper Sec. 5.5: it "
                "is a property of C, not a fraction of the window); "
                "sample_window_kernels infers it from a covariance column")
        ny, nx = int(shape[0]), int(shape[1])
        window, xi_c = int(window), int(xi_c)
        if xi_c < 1:
            raise ValueError(f"xi_c={xi_c}: the correlation range is a "
                             "positive integer (paper Sec. 5.5)")
        if window < 2 * xi_c + 1:
            raise ValueError(
                f"window={window} cannot accommodate the correlation range "
                f"xi_c = {xi_c}: paper Eq. 'window-parameters' requires "
                f"w >= 2 xi_c + 1 = {2 * xi_c + 1}")
        s_max = window - 2 * xi_c
        stride = s_max if stride is None else int(stride)
        if not 1 <= stride <= s_max:
            raise ValueError(
                f"stride={stride}: paper Eq. 'window-parameters' requires "
                f"1 <= s <= w - 2 xi_c = {s_max}")
        if min(ny, nx) < 2 * xi_c + 1:
            raise ValueError(
                f"frame {ny} x {nx} is smaller than 2 xi_c + 1 = "
                f"{2 * xi_c + 1} pixels on a side (xi_c = {xi_c}); paper "
                "Sec. 5.5 requires a frame that holds one complete lag "
                "square")
        rows, cols = _sweep(ny, window, stride), _sweep(nx, window, stride)
        self.shape = (ny, nx)
        self.window, self.xi_c, self.stride = window, xi_c, stride
        self.m = xi_c                               # former name of xi_c
        self.pad = window + xi_c                    # p = w + xi_c (Sec. 5.5)
        self.origins = np.array([(r0, c0) for r0, _ in rows
                                 for c0, _ in cols], int).reshape(-1, 2)
        self.sizes = np.array([(h, w) for _, h in rows
                               for _, w in cols], int).reshape(-1, 2)
        # the one-dimensional profile h(x) of Eq. "local-blend-profile" at
        # the pixel centres of the nominal window; plateau b = (2 s - w)_+
        b = max(2 * self.stride - window, 0)
        self.plateau = b
        x = np.arange(window) + 0.5 - window / 2.0
        self._profile = np.cos(np.pi * np.maximum(np.abs(x) - b / 2.0, 0.0)
                               / (window - b)) ** 2

    def __len__(self):
        return len(self.origins)

    @property
    def cutoff(self):
        """The lag cutoff xi_c."""
        return self.xi_c

    def slices(self, i):
        r"""(row slice, col slice) of window i in the frame.

        Paper
        -----
        Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
          returns     the footprint \mathsf W_n, which \operatorname{Crop}_n selects and
                      \operatorname{Fill}_n fills        Eq. 137 (eq:local-window-restriction)
        """
        (r0, c0), (h, w) = self.origins[i], self.sizes[i]
        return slice(r0, r0 + h), slice(c0, c0 + w)

    def box(self, i):
        """Interior box of window i as inclusive bounds (r_lo, r_hi,
        c_lo, c_hi): its pixels of depth >= xi_c (note Eq. wdepth).

        Paper
        -----
        Beyond the paper: the interior box is the local-stationary note's device (the
          positions whose whole lag square stays in the window), used to order the probe
          pixels S_n of Eq. 143 (eq:sampled-kernel); the paper does not define it.
        """
        (r0, c0), (h, w) = self.origins[i], self.sizes[i]
        xi_c = self.xi_c
        return r0 + xi_c, r0 + h - 1 - xi_c, c0 + xi_c, c0 + w - 1 - xi_c

    def depth(self, i):
        """(h_i, w_i) array of the depth t_n(l) of every position of
        window i: its distance in pixels to the nearest edge of the
        window rectangle (the local-stationary note's Eq. wdepth).

        Paper
        -----
        Beyond the paper: the depth is the local-stationary note's (Eq. wdepth there), used
          to order the rim probes of `sample_window_kernels`; the paper does not define it.
        """
        h, w = self.sizes[i]
        dr, dc = np.arange(h), np.arange(w)
        dr, dc = np.minimum(dr, h - 1 - dr), np.minimum(dc, w - 1 - dc)
        return np.minimum(dr[:, None], dc[None, :])

    def weight(self, i):
        r"""The blend weight stamp varpi_i of window i (Eq.
        "local-blend-profile"), shape (h_i, w_i), > 0 everywhere.

        Paper
        -----
        Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
          i           the window n
          returns     \varpi_n: the product of the profiles h along the two axes of the
                      nominal window, sampled at the pixel centres of \mathsf W_n
                      Eq. 140 (eq:local-blend-profile)
        Formula, Eq. 140:  h(x):=\cos^2\!\frac{\pi(|x|-\mathsf b/2)_+}{\mathsf w-\mathsf b},\,
          \mathsf b:=(2\mathsf s-\mathsf w)_+<\mathsf w
        """
        h, w = self.sizes[i]
        return np.outer(self._profile[:h], self._profile[:w])

    def probe_candidates(self, i, n=None):
        """Deterministic candidate probe pixels of window i, all inside
        its interior box, in a fixed order: the box centre, then the
        four quarter points (diagonal pairs first), then successively
        finer lattices, until ``n`` candidates (default: every pixel of
        the box) have been listed.  Returns [(row, col)].

        Paper
        -----
        Beyond the paper: the order in which `sample_window_kernels` takes the probe pixels S_n of
          Eq. 143 (eq:sampled-kernel); the paper asks only for "a prescribed nonempty subset
          of Q_n(xi), wherever pairs exist".
        """
        r_lo, r_hi, c_lo, c_hi = self.box(i)
        hb, wb = r_hi - r_lo + 1, c_hi - c_lo + 1
        n = hb * wb if n is None else min(int(n), hb * wb)
        out, seen = [], set()
        for k in range(1, max(hb, wb) + 1):
            offs_r = [(hb * (2 * a + 1)) // (2 * k) for a in range(k)]
            offs_c = [(wb * (2 * a + 1)) // (2 * k) for a in range(k)]
            if k == 2:
                order = [(0, 0), (1, 1), (0, 1), (1, 0)]
            else:
                order = [(a, b) for a in range(k) for b in range(k)]
            for a, b in order:
                p = (r_lo + offs_r[a], c_lo + offs_c[b])
                if p not in seen:
                    seen.add(p)
                    out.append(p)
                    if len(out) == n:
                        return out
        return out


def window_tiling(shape, window, xi_c=None, *, stride=None):
    r"""The `WindowTiling` of a (ny, nx) frame for the nominal window side
    ``window`` = w and the correlation range ``xi_c`` (required; paper
    Sec. 5.5, Eq. "window-parameters"), stride s = w - 2 xi_c unless
    given.

    Paper
    -----
    Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
      shape       the frame of the native difference              Sec. 5.5
      window      \mathsf w                                       Eq. 134 (eq:window-parameters)
      xi_c        \xi_{\rm c}                                     Eq. 131 (eq:retained-lags)
      stride      \mathsf s, default \mathsf w-2\xi_{\rm c} (the largest admissible)
                                                                  Eq. 134 (eq:window-parameters)
      returns     the windows \mathsf W_n and their weight stamps \varpi_n
                                                                  Eq. 140 (eq:local-blend-profile)
    """
    return WindowTiling(shape, window, xi_c, stride=stride)


def kernel_spectrum(kernel, size, beta=1e-4):
    r"""The corrected spectrum Lambda_n of one lag kernel on a
    (size, size) padded grid: Lambda_n of Eq.
    "ideal-local-whitener-action" with the zero-lag step of the
    completion map K_n; the rule is paper Eq. "corrected-kernel" and the
    recipe the local-stationary note's Eq. recipe-floor.

    The (2 xi_c + 1)^2 kernel, centred at zero lag, is placed in the
    leading corner of a zero size x size array and rolled by
    (-xi_c, -xi_c), so that zero lag sits at (0, 0) and negative lags
    wrap to the opposite edges (ZP_p then Roll); the unnormalised
    forward DFT gives the raw spectrum, real because the kernel is even.
    The threshold tau_n = beta max_k Lambda^raw_n[k] and the required
    increase d_n = max{0, tau_n - min_k Lambda^raw_n[k]} then raise
    EVERY Fourier mode by d_n -- the effect of adding d_n to the
    zero-lag entry of the kernel alone -- so the corrected spectrum is
    Lambda^raw_n + d_n >= tau_n > 0 and every nonzero lag is unchanged.
    The margin tau_n = 1e-4 max Lambda_n is a numerical safeguard for the
    reciprocal square root, applied also to a spectrum that is positive
    but below the margin.  The paper's grid is
    p = w + xi_c (`WindowTiling.pad`); any size >= 2 xi_c + 1 is
    accepted.

    Returns ``(spectrum, info)`` with ``info = dict(raw_min, raw_max,
    threshold, increase)``.

    Paper
    -----
    Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
      kernel      \varrho^{\square}_{\oslash,n} on \mathcal L, missing lags filled (an even
                  kernel)                     Eqs. 131 (eq:retained-lags), 143 (eq:sampled-kernel)
      size        \mathsf p=\mathsf w+\xi_{\rm c}, the padded grid            Sec. 5.5
      beta        \beta of the companion note's recipe (below)
      returns     \Lambda_{\oslash,n} of the corrected kernel \widehat\varrho_{\oslash,n}: the
                  eigenvalues of the circulant \mathcal C^\bullet_{\oslash,n} on the padded grid
                  Eqs. 136 (eq:local-circular-covariance),
                  139 (eq:ideal-local-whitener-action), 144 (eq:corrected-kernel)
    Formula, Eq. 139:  \Lambda_{\oslash,n}:=\operatorname{DFT}\Bigl(\operatorname{Roll}\bigl[
      \operatorname{ZP}_{\mathsf p}(\varrho_{\oslash,n}),(-\xi_{\rm c},-\xi_{\rm c})\bigr]\Bigr)
    Companion note: the local-stationary note (appendix paper_recipe),
      Eq. recipe-floor: tau_n = beta max_k Lambda^raw_n[k] with
      beta = 1e-4 and d_n = max{0, tau_n - min_k Lambda^raw_n[k]}, the recipe behind the rule
      of Eq. 144 (eq:corrected-kernel), which "increases only the zero-lag value when needed
      to make the padded spectrum strictly positive".  The margin tau_n is a numerical
      safeguard for the reciprocal square root, applied also to a spectrum that is positive
      but below it.
    Beyond the paper: a grid other than p (any size >= 2 xi_c + 1).
    """
    k = np.asarray(kernel, float)
    if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] % 2 == 0:
        raise ValueError(f"kernel has shape {k.shape}; expected an odd "
                         "square (2 xi_c + 1) x (2 xi_c + 1) lag kernel")
    xi_c = (k.shape[0] - 1) // 2
    size = int(size)
    lag_side = 2 * xi_c + 1
    if size < lag_side:
        raise ValueError(f"padded grid of side {size} cannot hold a "
                         f"{lag_side}-wide kernel without wrapping")
    grid = np.zeros((size, size))
    idx = np.arange(-xi_c, xi_c + 1) % size
    grid[np.ix_(idx, idx)] = k
    raw = np.real(np.fft.fft2(grid))
    raw_min, raw_max = float(raw.min()), float(raw.max())
    tau = float(beta) * raw_max
    d = max(0.0, tau - raw_min)
    return raw + d, dict(raw_min=raw_min, raw_max=raw_max, threshold=tau,
                         increase=d)


class WindowKernels:
    r"""Sampled window kernels of one difference product on the
    window tiling of the paper's Sec. 5.5: the kernels varrho_n of Eq.
    "local-frozen-kernel", as sampled by Eq. "sampled-kernel".

    Attributes
    ----------
    component : 'scene-independent' (the scene-independent C) or 'physical'.
    tiling    : the `WindowTiling`: windows W_n, interior boxes and
                blend weights.
    window, xi_c, stride, origins, sizes, shape : read through from the
                tiling; ``m`` and ``r_max`` are former names of xi_c.
    xi_c_source : 'inferred' (read off the covariance columns by
                `sample_window_kernels`) or 'given'.
    xi_c_fraction : the ``xi_c_fraction`` of the probing call, which bounds
                the probe-solve tolerance and sets the grouped-probe warning,
                not the range (the range is read by the leakage rule,
                `XI_C_LEAKAGE`); None when not recorded.
    xi_c_probe : (row, col) of the column whose range set xi_c (the first
                column computed with that range; the frame-centre column
                when it has it), or None when xi_c was given.
    kernels   : (n_win, 2 xi_c + 1, 2 xi_c + 1) the symmetrised sampled
                kernels varrho_n^square on the retained lags L of Eq.
                "retained-lags" (Eq. "sampled-kernel"), every lag of the
                square retained, no taper, the variance at lag 0.  These
                are the UNCORRECTED kernels; the zero-lag increase is
                applied by `spectrum` and `corrected_kernels`.
    counts    : (n_win, 2 xi_c + 1, 2 xi_c + 1) sampled-pair counts
                |S_n(xi)| at each lag (probe estimator), or None.
    probes    : per window, the probe pixels (list of (row, col)) the
                kernel was sampled at; None for the ensemble estimator.
    supplied_lags : (n_win,) the MISSING lags of each window -- no
                sampled pair at xi or at -xi, because Q_n(xi) is empty or
                the probe cap was reached -- filled from another window's
                kernel (the fill step of K_n, Eq. "corrected-kernel");
                (2 xi_c + 1)^2 for a window with no valid pixel, which
                takes the whole kernel of the nearest probed window.
    mirror_lags : (n_win,) lags sampled only at -xi: covered, not missing;
                the symmetrisation of Eq. "sampled-kernel" gives them the
                value of the mirror lag.
    capped_lags : (n_win,) lags that had an eligible pair in W_n but were
                left unsampled because the probe cap was reached; zero
                normally.
    column_range : (n_win,) the correlation range the leakage rule reads
                from the window's probe columns (the largest over them;
                -1 where the window has no probe).  With a given xi_c it
                is recorded only.
    beyond_range_share : (n_win,) the share of the absolute mass of the
                window's probe columns, sum_{l'} |(C e_l)_{l'}| over the
                valid pixels, that lies at Chebyshev lag > xi_c from l --
                the covariance Eq. "lag-truncation" drops (the largest
                over the window's probe columns; it contains the columns'
                small conjugate-gradient error); NaN where no column was
                probed.  One crude warning fires when a share exceeds
                ``beyond_range_share_max``.
    beyond_range_share_max : the warning limit applied (None when not
                recorded).
    beyond_range : (n_win,) the largest single entry beyond xi_c in the
                window's probe columns relative to the column's zero lag,
                |(C e_l)_{l'}| / (C e_l)_l; recorded only (no warning
                fires on it).  NaN where no column was probed.
    probe_rounds : one dict per probing round: the range the round's
                tiling was built with (``xi_c``), ``window``, ``stride``,
                ``windows``, the largest range read from every column
                computed so far (``range_read``) and the
                round's ``covariance_actions``; a second round means the
                windows were re-probed at a larger range.  Empty when not
                recorded.
    valid_pixels : number of valid science pixels in each window; -1 if not recorded.
    total_valid_pixels : valid science-pixel count for the full frame, or None.
    range_settled : True for a successfully inferred range. Historical files can store
                False when the re-probe limit stopped the rule while
                the columns still read a larger range than xi_c. Current
                automatic probing raises rather than returning such a result.
    probe_tol : the tolerance the probe columns were solved at (None when
                not recorded).
    source    : 'probe' (deterministic) or 'ensemble'.
    space     : 'native' (the native difference) or 'transformed' (a
                kernel set of the delivered difference built by the
                caller; the package does not probe one).
    pad       : the padded grid side p = w + xi_c of Sec. 5.5.
    raw_spectrum_min, threshold, zero_lag_increase :
                (n_win,) the raw spectral minimum min_k Lambda^raw_n,
                tau_n and d_n of the zero-lag correction (rule: Eq.
                "corrected-kernel"; the margin tau_n is a numerical
                safeguard for the reciprocal square root, applied also to
                a positive spectrum below it).

    Paper notation (Sec. 5.5): kernels = varrho_n^square with the
    missing lags filled (the first step of K_n), `corrected_kernels` =
    varrho_n-hat of Eq. "corrected-kernel", `spectrum` = Lambda_n of Eq.
    "ideal-local-whitener-action", and the probe pixels of
    `sample_window_kernels` realize the sets S_n(xi) of Eq. "sampled-kernel".

    Paper
    -----
    Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
      component   'scene-independent': kernels of \mathcal C (joint member \mathcal C_{\rm J})
                  Eq. 62 (eq:practical-background-covariance),
                  Eq. 104 (eq:joint-background-covariance)
      tiling      the windows \mathsf W_n with \mathsf w, \mathsf s, \xi_{\rm c}
                                                                  Eq. 134 (eq:window-parameters)
      kernels     \varrho^{\square}_{\oslash,n} on \mathcal L, missing lags filled by the
                  fill step of \mathscr K_n: the sampled estimate of the window kernel
                  \varrho_{\oslash,n}               Eq. 135 (eq:local-frozen-kernel),
                  Eqs. 143 (eq:sampled-kernel), 144 (eq:corrected-kernel)
      counts, probes  |\mathsf S_n(\bm\xi)| and the probe pixels behind \mathsf S_n(\bm\xi)
                                                                  Eq. 143 (eq:sampled-kernel)
      supplied_lags  the lags \mathscr K_n takes from another window  Eq. 144 (eq:corrected-kernel)
      pad         \mathsf p=\mathsf w+\xi_{\rm c}                  Sec. 5.5
      corrected_kernels  \widehat\varrho_{\oslash,n}               Eq. 144 (eq:corrected-kernel)
      spectrum    \Lambda_{\oslash,n}                   Eq. 139 (eq:ideal-local-whitener-action)
    Companion note: the local-stationary note, Eq. recipe-floor: raw_spectrum_min,
      threshold and zero_lag_increase are min_k Lambda^raw_n, tau_n = beta max_k Lambda^raw_n
      (beta = THRESHOLD_FRACTION = 1e-4) and d_n = max{0, tau_n - min_k Lambda^raw_n}; the
      margin tau_n is a numerical safeguard for the reciprocal square root, applied also to a
      spectrum that is positive but below it.
    Beyond the paper: the correlation-range record (xi_c_source, xi_c_fraction, xi_c_probe,
      column_range, beyond_range_share, beyond_range_share_max, beyond_range, probe_rounds,
      range_settled, probe_tol), the counts mirror_lags and capped_lags
      (capped lags are the departure `sample_window_kernels` states), the
      'physical' component (a diagnostic kernel set that no package route reads) and the
      'ensemble' source (validation only).
    """

    #: beta of the zero-lag correction: the threshold tau_n is this
    #: fraction of the raw spectral maximum
    THRESHOLD_FRACTION = 1e-4

    #: the per-window range data `range_arrays` writes (one entry per
    #: window unless noted); the kernel file's own keys (``supplied_lags``,
    #: ``xi_c_source``, ``xi_c_fraction``) are not repeated
    RANGE_ARRAY_KEYS = ("column_range", "beyond_range_share", "beyond_range",
                        "mirror_lags", "capped_lags", "beyond_range_share_max",
                        "probe_tol", "xi_c_probe", "range_settled",
                        "probe_rounds", "valid_pixels", "total_valid_pixels",
                        "batch_probes", "batch_check", "crosstalk_bound",
                        "transient_exclusion")

    def __init__(self, component, tiling, kernels, source="ensemble",
                 space="native", probes=None, counts=None,
                 supplied_lags=None, *, xi_c_source="given",
                 xi_c_fraction=None, xi_c_probe=None, beyond_range=None,
                 beyond_range_share=None, beyond_range_share_max=None,
                 capped_lags=None, mirror_lags=None, column_range=None,
                 probe_rounds=None, range_settled=True, probe_tol=None,
                 batch_probes=None, batch_check=None, crosstalk_bound=None,
                 valid_pixels=None, total_valid_pixels=None,
                 transient_exclusion=None):
        if not isinstance(tiling, WindowTiling):
            raise TypeError("WindowKernels(component, tiling, kernels, ...): "
                            "the second argument is a WindowTiling (from "
                            "window_tiling(shape, window, xi_c)); the "
                            "window side and lag cutoff are read from it")
        self.component = _component_name(component)
        self.source = source          # 'probe' (deterministic) | 'ensemble'
        self.space = space            # 'native' | 'transformed' (delivered V D)
        self.tiling = tiling
        kernels = np.asarray(kernels, float)
        want = (len(tiling), 2 * tiling.xi_c + 1, 2 * tiling.xi_c + 1)
        if kernels.shape != want:
            raise ValueError(f"kernels have shape {kernels.shape}; the "
                             f"tiling needs {want} (one (2 xi_c + 1)^2 "
                             "kernel per window)")
        self.kernels = kernels
        self.counts = None if counts is None else np.asarray(counts)
        self.probes = probes
        n = len(tiling)
        def per_window(a, fill, kind):
            return (np.full(n, fill, kind) if a is None
                    else np.asarray(a, kind).reshape(n))

        self.supplied_lags = per_window(supplied_lags, 0, int)
        self.capped_lags = per_window(capped_lags, 0, int)
        self.mirror_lags = per_window(mirror_lags, 0, int)
        self.column_range = per_window(column_range, -1, int)
        self.valid_pixels = per_window(valid_pixels, -1, int)
        self.total_valid_pixels = (None if total_valid_pixels is None
                                   else int(total_valid_pixels))
        self.xi_c_source = xi_c_source
        self.xi_c_fraction = (None if xi_c_fraction is None
                              else float(xi_c_fraction))
        self.xi_c_probe = (None if xi_c_probe is None
                           else (int(xi_c_probe[0]), int(xi_c_probe[1])))
        self.beyond_range = per_window(beyond_range, np.nan, float)
        self.beyond_range_share = per_window(beyond_range_share, np.nan, float)
        self.beyond_range_share_max = (None if beyond_range_share_max is None
                                       else float(beyond_range_share_max))
        self.probe_rounds = [dict(r) for r in (probe_rounds or [])]
        self.range_settled = bool(range_settled)
        self.probe_tol = None if probe_tol is None else float(probe_tol)
        self.batch_probes = (None if batch_probes is None
                             else bool(batch_probes))
        self.batch_check = (None if batch_check is None
                            else float(batch_check))
        self.crosstalk_bound = (None if crosstalk_bound is None
                                else float(crosstalk_bound))
        self.transient_exclusion = (None if transient_exclusion is None
                                    else dict(transient_exclusion))
        self.pad = tiling.pad                      # p = w + xi_c
        self.raw_spectrum_min = np.empty(n)
        self.threshold = np.empty(n)
        self.zero_lag_increase = np.empty(n)
        for i in range(n):
            _, info = kernel_spectrum(kernels[i], self.pad,
                                      self.THRESHOLD_FRACTION)
            self.raw_spectrum_min[i] = info["raw_min"]
            self.threshold[i] = info["threshold"]
            self.zero_lag_increase[i] = info["increase"]

    @property
    def window(self):
        return self.tiling.window

    @property
    def xi_c(self):
        return self.tiling.xi_c

    @property
    def m(self):
        return self.tiling.xi_c

    @property
    def r_max(self):
        return self.tiling.xi_c

    @property
    def stride(self):
        return self.tiling.stride

    @property
    def origins(self):
        return self.tiling.origins

    @property
    def sizes(self):
        return self.tiling.sizes

    @property
    def shape(self):
        return self.tiling.shape


    @property
    def reprobes(self) -> int:
        """How many times `sample_window_kernels` re-probed the windows at a larger
        range: the probing rounds minus one (a pilot round of the batched
        probing is not a layout round)."""
        layout = [r for r in self.probe_rounds if not r.get("pilot")]
        return max(len(layout) - 1, 0)

    def range_record(self) -> dict:
        """The correlation-range record of this kernel set as plain Python
        values (NaN written as None), for a run summary: xi_c, how it was
        set (source, fraction, the column that set it, the columns'
        tolerance), the probing rounds, and per window the range the probe
        columns read, the share of their absolute mass beyond xi_c and the
        largest entry there, and the lag counts (missing lags filled from
        another window, mirror lags, capped lags); plus the share limit,
        the windows above it and the largest share.

        Paper
        -----
        Beyond the paper: a record of how xi_c of Eq. 131 (eq:retained-lags) was read and of
          the covariance the lag truncation of Eq. 132 (eq:lag-truncation) drops; the paper
          takes xi_c as given.
        """
        def floats(a):
            return [None if not np.isfinite(v) else float(v) for v in np.asarray(a, float)]

        share = np.asarray(self.beyond_range_share, float)
        finite = share[np.isfinite(share)]
        lim = self.beyond_range_share_max
        over = ([] if lim is None else
                np.flatnonzero(np.nan_to_num(share, nan=0.0) > lim).tolist())
        return dict(
            xi_c=int(self.xi_c), xi_c_source=self.xi_c_source,
            xi_c_fraction=self.xi_c_fraction,
            xi_c_probe=(None if self.xi_c_probe is None else list(self.xi_c_probe)),
            probe_tol=self.probe_tol, reprobes=self.reprobes,
            range_settled=self.range_settled,
            probe_rounds=[dict(r) for r in self.probe_rounds],
            column_range=[int(v) for v in self.column_range],
            valid_pixels=[int(v) for v in self.valid_pixels],
            total_valid_pixels=self.total_valid_pixels,
            beyond_range_share=floats(share),
            beyond_range_share_max=lim,
            beyond_range_share_windows=over,
            beyond_range_share_largest=(float(finite.max()) if finite.size else None),
            beyond_range=floats(self.beyond_range),
            supplied_lags=[int(v) for v in self.supplied_lags],
            mirror_lags=[int(v) for v in self.mirror_lags],
            capped_lags=[int(v) for v in self.capped_lags],
            batch_probes=self.batch_probes,
            batch_check=self.batch_check,
            batch_check_scope='centre column over retained lags only',
            batch_check_is_global_bound=False,
            beyond_range_share_scope=('grouped-cell mass where probes are grouped; '
                                      'not complete full-column tail mass' if self.batch_probes
                                      else 'full-column mass at sampled probes'),
            crosstalk_bound=self.crosstalk_bound,
            transient_exclusion=(None if self.transient_exclusion is None
                                 else dict(self.transient_exclusion)))

    def range_arrays(self) -> dict:
        """The range data as numpy arrays for an ``np.savez`` kernel file
        (keys `RANGE_ARRAY_KEYS`, none of them a key the kernel file writes
        already); `range_kwargs` turns them back into `WindowKernels` keywords.
        Loadable with ``allow_pickle=False`` (the rounds as a JSON string)."""
        probe = self.xi_c_probe
        return dict(
            column_range=np.asarray(self.column_range, int),
            valid_pixels=np.asarray(self.valid_pixels, int),
            total_valid_pixels=np.int64(-1 if self.total_valid_pixels is None
                                        else self.total_valid_pixels),
            beyond_range_share=np.asarray(self.beyond_range_share, float),
            beyond_range=np.asarray(self.beyond_range, float),
            mirror_lags=np.asarray(self.mirror_lags, int),
            capped_lags=np.asarray(self.capped_lags, int),
            beyond_range_share_max=np.float64(np.nan if self.beyond_range_share_max
                                              is None else self.beyond_range_share_max),
            probe_tol=np.float64(np.nan if self.probe_tol is None else self.probe_tol),
            xi_c_probe=(np.zeros(0, int) if probe is None else np.asarray(probe, int)),
            range_settled=np.bool_(self.range_settled),
            probe_rounds=np.str_(json.dumps(self.probe_rounds)),
            batch_probes=np.int8(-1 if self.batch_probes is None
                                 else int(self.batch_probes)),
            batch_check=np.float64(np.nan if self.batch_check is None
                                   else self.batch_check),
            crosstalk_bound=np.float64(np.nan if self.crosstalk_bound is None
                                       else self.crosstalk_bound),
            transient_exclusion=np.str_(
                "" if self.transient_exclusion is None
                else json.dumps(self.transient_exclusion)))

    @staticmethod
    def range_kwargs(arrays) -> dict:
        """`WindowKernels` keywords from the output of `range_arrays` (a dict or
        a loaded ``npz``); keys absent from an older file are left out."""
        keys = set(getattr(arrays, "files", None) or arrays)
        out = {}
        for k in ("column_range", "beyond_range_share", "beyond_range",
                  "mirror_lags", "capped_lags", "valid_pixels"):
            if k in keys:
                out[k] = np.asarray(arrays[k])
        for k in ("beyond_range_share_max", "probe_tol",
                  "batch_check", "crosstalk_bound"):
            if k in keys:
                v = float(np.asarray(arrays[k]))
                out[k] = v if np.isfinite(v) else None
        if "batch_probes" in keys:
            v = int(np.asarray(arrays["batch_probes"]))
            out["batch_probes"] = None if v < 0 else bool(v)
        if "total_valid_pixels" in keys:
            count = int(np.asarray(arrays["total_valid_pixels"]))
            out["total_valid_pixels"] = count if count >= 0 else None
        if "xi_c_probe" in keys:
            p = np.asarray(arrays["xi_c_probe"], int).ravel()
            out["xi_c_probe"] = (int(p[0]), int(p[1])) if p.size == 2 else None
        if "range_settled" in keys:
            out["range_settled"] = bool(np.asarray(arrays["range_settled"]))
        if "probe_rounds" in keys:
            out["probe_rounds"] = json.loads(str(np.asarray(arrays["probe_rounds"])))
        if "transient_exclusion" in keys:
            raw = str(np.asarray(arrays["transient_exclusion"]))
            out["transient_exclusion"] = json.loads(raw) if raw else None
        return out

    @property
    def corrected_kernels(self):
        r"""varrho_n-hat of Eq. "corrected-kernel": the sampled kernels
        with d_n added at zero lag, every other lag unchanged.

        Paper
        -----
        Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
          returns     \widehat\varrho_{\oslash,n} per window       Eq. 144 (eq:corrected-kernel)
        Formula, Eq. 144:  \widehat\varrho_{\oslash,n}:=\mathscr K_n\bigl(
          \{\varrho^{\square}_{\oslash,n'}\}\bigr)
        Beyond the paper: the positivity floor margin tau_n and zero-lag
          increase d_n computed by `kernel_spectrum` (stored on
          `WindowKernels.threshold` and `WindowKernels.zero_lag_increase`).
        """
        out = self.kernels.copy()
        xi_c = self.xi_c
        out[:, xi_c, xi_c] += self.zero_lag_increase
        return out

    def correction_summary(self):
        """Per-window record of the positivity correction: the raw
        spectral minimum, tau_n, d_n, and d_n relative to the zero-lag
        variance varrho_n(0) -- the number to review when it is large.

        Paper
        -----
        Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
          returns     the zero-lag step of K_n per window          Eq. 144 (eq:corrected-kernel)
        Companion note: the local-stationary note, Eq. recipe-floor (tau_n, d_n).
        Beyond the paper: relative_increase (d_n / varrho_n(0)) and n_corrected, review numbers.
        """
        var0 = self.kernels[:, self.xi_c, self.xi_c]
        rel = np.where(var0 > 0, self.zero_lag_increase
                       / np.where(var0 > 0, var0, 1.0), np.inf)
        return dict(raw_spectrum_min=self.raw_spectrum_min.copy(),
                    threshold=self.threshold.copy(),
                    zero_lag_increase=self.zero_lag_increase.copy(),
                    relative_increase=rel,
                    n_corrected=int((self.zero_lag_increase > 0).sum()))

    def spectrum(self, idx, size=None, kernel=None):
        r"""The corrected local spectrum Lambda_n of window ``idx`` on a
        (size, size) FFT grid (default: the p = w + xi_c grid), paper
        Eq. "ideal-local-whitener-action": the raw spectrum of the kernel
        plus the zero-lag increase computed on that grid
        (`kernel_spectrum`), so it is >= tau_n > 0 and 1/Lambda_n and
        Lambda_n^{-1/2} are well defined.  On the default grid the
        increase is the recorded ``zero_lag_increase[idx]``.  ``kernel``
        substitutes another (2 xi_c + 1)^2 kernel for the stored one
        (its correction is computed afresh).

        Paper
        -----
        Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
          idx         the window n
          size        \mathsf p=\mathsf w+\xi_{\rm c} by default    Sec. 5.5
          returns     \Lambda_{\oslash,n} of \widehat\varrho_{\oslash,n}
                      Eqs. 139 (eq:ideal-local-whitener-action), 144 (eq:corrected-kernel)
        Companion note: the local-stationary note, Eq. recipe-floor (the zero-lag increase,
          computed on the requested grid).
        """
        size = self.pad if size is None else int(size)
        k = self.kernels[idx] if kernel is None else np.asarray(kernel, float)
        spec, _ = kernel_spectrum(k, size, self.THRESHOLD_FRACTION)
        return spec


# ----------------------------------------------------------------------------
# probing helpers

def _nearest_valid(valid_img, row, col, r_lo=0, r_hi=None, c_lo=0, c_hi=None):
    """The valid pixel of the inclusive box [r_lo, r_hi] x [c_lo, c_hi]
    (default: the frame) nearest to (row, col) (squared distance;
    row-major order on ties), or None when the box is entirely masked."""
    ny, nx = valid_img.shape
    r_hi = ny - 1 if r_hi is None else r_hi
    c_hi = nx - 1 if c_hi is None else c_hi
    sub = valid_img[r_lo:r_hi + 1, c_lo:c_hi + 1]
    if not sub.any():
        return None
    rr, cc = np.nonzero(sub)
    d2 = (rr + r_lo - row) ** 2 + (cc + c_lo - col) ** 2
    j = int(np.argmin(d2))
    return (int(rr[j] + r_lo), int(cc[j] + c_lo))


def _shifted(win, dy, dx):
    """out[y, x] = win[y + dy, x + dx] inside the array, False outside."""
    h, w = win.shape
    out = np.zeros_like(win)
    ys, ye = max(0, -dy), min(h, h - dy)
    xs, xe = max(0, -dx), min(w, w - dx)
    if ys < ye and xs < xe:
        out[ys:ye, xs:xe] = win[ys + dy:ye + dy, xs + dx:xe + dx]
    return out


def _eligible_lags(win, xi_c):
    """(2 xi_c + 1)^2 boolean: lag xi has an eligible pair in the window,
    i.e. Q_n(xi) of Eq. "local-frozen-kernel" is nonempty (both pixels
    valid and inside W_n); ``win`` is the window's validity array."""
    lag_side = 2 * xi_c + 1
    if win.all():
        return np.ones((lag_side, lag_side), bool)
    out = np.zeros((lag_side, lag_side), bool)
    for dy in range(-xi_c, xi_c + 1):
        for dx in range(-xi_c, xi_c + 1):
            out[dy + xi_c, dx + xi_c] = bool((win & _shifted(win, dy, dx)).any())
    return out


def _window_candidates(tiling, i, valid_img):
    """The ordered valid candidate probes of window i (frame (row, col)):
    the valid box pixel nearest the box centre, the box lattice of
    `WindowTiling.probe_candidates`, then the rim (depth < xi_c) by
    decreasing depth, distance to the box centre, row, column."""
    r_lo, r_hi, c_lo, c_hi = tiling.box(i)
    rc, cc = r_lo + (r_hi - r_lo + 1) // 2, c_lo + (c_hi - c_lo + 1) // 2
    first = _nearest_valid(valid_img, rc, cc, r_lo, r_hi, c_lo, c_hi)
    out = [] if first is None else [first]
    out += [c for c in tiling.probe_candidates(i)
            if valid_img[c] and c != first]
    (r0, c0), _ = tiling.origins[i], tiling.sizes[i]
    dep = tiling.depth(i)
    rr, cc_ = np.nonzero((dep < tiling.xi_c) & valid_img[tiling.slices(i)])
    key = np.lexsort((cc_, rr, (rr + r0 - rc) ** 2 + (cc_ + c0 - cc) ** 2,
                      -dep[rr, cc_]))
    out += [(int(rr[k] + r0), int(cc_[k] + c0)) for k in key]
    return out


def _lag_patch(col, valid_img, py, px, xi_c, rs, cs):
    """The lag square of the column at probe (py, px): values and the
    mask of partners that are valid AND inside the window (rs, cs)."""
    lag_side = 2 * xi_c + 1
    y0, y1 = max(py - xi_c, rs.start), min(py + xi_c + 1, rs.stop)
    x0, x1 = max(px - xi_c, cs.start), min(px + xi_c + 1, cs.stop)
    if (y0, y1, x0, x1) == (py - xi_c, py + xi_c + 1, px - xi_c, px + xi_c + 1):
        return (col[py - xi_c:py + xi_c + 1, px - xi_c:px + xi_c + 1],
                valid_img[py - xi_c:py + xi_c + 1, px - xi_c:px + xi_c + 1])
    patch = np.zeros((lag_side, lag_side))
    inside = np.zeros((lag_side, lag_side), bool)
    sl = (slice(y0 - py + xi_c, y1 - py + xi_c),
          slice(x0 - px + xi_c, x1 - px + xi_c))
    patch[sl] = col[y0:y1, x0:x1]
    inside[sl] = valid_img[y0:y1, x0:x1]
    return patch, inside


def _coverage_gain(win, need, xi_c):
    """Per window position, the number of uncovered lag pairs {xi, -xi}
    (``need``, symmetric) that a probe there would sample."""
    gain = np.zeros(win.shape, int)
    for dy, dx in np.argwhere(need) - xi_c:
        if dy < 0 or (dy == 0 and dx < 0):
            continue                                   # one lag per pair
        gain += _shifted(win, dy, dx) | _shifted(win, -dy, -dx)
    return np.where(win, gain, 0)


def _correlation_range(col, valid_img, py, px, leakage, lag=None,
                       within=None):
    """The correlation range one column reads (the leakage rule): the
    smallest Chebyshev lag r >= 1 from (py, px) at which the absolute
    mass of the column beyond r is at most
    ``leakage`` x its total absolute mass (valid pixels; inside ``within``
    when given).  ``lag`` is the Chebyshev
    lag of every frame pixel from (py, px), when already at hand.
    ``within`` (default the whole frame) further restricts the pixels the
    rule may read: a batched probe column is read inside its cell
    (``lag < spacing // 2``), so the range it can report is bounded by
    the cell edge."""
    c0 = float(col[py, px])
    vals = col[valid_img]
    if not (np.isfinite(c0) and c0 > 0) or not np.isfinite(vals).all():
        raise ValueError(
            f"the covariance column at pixel ({py}, {px}) has zero-lag value "
            f"{c0:.3e} or non-finite entries: the correlation range cannot "
            "be read from it")
    if lag is None:
        rows, cols = np.indices(col.shape)
        lag = np.maximum(np.abs(rows - py), np.abs(cols - px))
    use = valid_img if within is None else (valid_img & within)
    mass = np.bincount(lag[use].ravel(), weights=np.abs(col[use]).ravel())
    total = float(mass.sum())
    if not total > 0:
        return 1
    beyond = total - np.cumsum(mass)          # mass at lags > r, r = 0, 1, ...
    ok = np.flatnonzero(beyond <= float(leakage) * total)
    return max(1, int(ok[0]))


def _window_layout(shape, xi_c, window=None, window_min=None):
    """(w, s) of `sample_window_kernels` for a frame ``shape`` holding at least
    2 xi_c + 1 pixels per axis: a given ``window`` as is, else
    w = min(max(window_min, MIN_WINDOW_PER_RANGE x xi_c), max(ny, nx))
    (a side of at least 4 xi_c keeps the stride at least w / 2, where the
    paper's minimum 2 xi_c + 1 would shrink it to
    a few pixels as xi_c approaches w / 2); the stride is the largest
    admissible, s = w - 2 xi_c (Eq. "window-parameters").  Along an axis
    shorter than w the sweep places one window (clipped to the frame), so
    a frame smaller than the window gets one window per axis."""
    if window is not None:
        w = int(window)
    else:
        wmin = WINDOW_MIN if window_min is None else int(window_min)
        w = min(max(wmin, MIN_WINDOW_PER_RANGE * int(xi_c)),
                max(int(shape[0]), int(shape[1])))
    return w, w - 2 * int(xi_c)


class _Columns:
    """The exact covariance columns C e_l of one `sample_window_kernels` call:
    one covariance action per pixel, kept for the call (one frame-sized
    vector each) so that a re-probe and a pixel probed by two windows
    reuse it; each column's correlation range (`_correlation_range`) is
    read when it is computed."""

    def __init__(self, cov, xp, valid_img, nsamp, fraction):
        self.cov, self.xp, self.valid = cov, xp, valid_img
        self.nsamp, self.fraction = nsamp, float(fraction)
        self.shape = valid_img.shape
        self.rows, self.cols = np.indices(self.shape)
        self.store, self.ranges = {}, {}
        self.cell = {}                   # probe pixel -> cell half width, or None
        self.actions = 0
        self.batches = 0                 # batched covariance calls
        self.batched_columns = 0         # columns read from multi-impulse batches
        self.single_columns = 0          # columns evaluated alone
        self.saturated_recomputed = 0    # cell-edge reads recomputed alone
        self.batch_check = None          # batched-vs-single read of the centre column
        self.check_key = None            # the frame-centre probe (always single)

    def _lag(self, py, px):
        return np.maximum(np.abs(self.rows - py), np.abs(self.cols - px))

    def __call__(self, py, px, reach=None):
        """The column at (py, px), evaluated alone when it is not stored.
        ``reach``: the largest Chebyshev lag the caller will read.  A
        stored GROUPED column is zero outside its cell (`request`); one
        kept from a request with a smaller cell (the pilot, or an earlier
        round at a smaller range) does not hold the lags up to ``reach``,
        so it is dropped and evaluated alone instead of handing its zeros
        to the kernel as samples."""
        key = (int(py), int(px))
        half = self.cell.get(key)
        if reach is not None and half is not None and half <= int(reach):
            self.store.pop(key)
            self.ranges.pop(key)
            self.cell.pop(key)
        col = self.store.get(key)
        if col is None:
            ny, nx = self.shape
            e = np.zeros(self.nsamp)
            e[key[0] * nx + key[1]] = 1.0
            col = self.cov.apply(self.xp.asarray(e.astype(complex)))
            self.actions += 1
            self.single_columns += 1
            col = np.asarray(_to_host(col)).real.astype(float).ravel()
            col = col.reshape(ny, nx)
            self.store[key] = col
            self.cell[key] = None
            self.ranges[key] = _correlation_range(col, self.valid, key[0], key[1],
                                                  self.fraction, self._lag(*key))
        return col

    def request(self, keys, spacing, check_lag=None):
        """The columns at ``keys`` by grouped multi-impulse actions
        (the finite-range assumption of Eq. "lag-truncation", beyond the
        paper's algorithm): the pixels are greedily grouped, in the given
        order, into groups of members pairwise at least ``spacing`` apart
        in Chebyshev distance, each group costs ONE covariance action on
        v = sum_j e_{l_j}, and the column of member j is read inside its
        cell |. - l_j|_inf < spacing // 2, where the other members'
        columns are absent under finite support. The production spacing
        is max(int(2.5 * xi_c), 2 xi_c + 2) (``probe_spacing_ratio``),
        independently of window size; residual
        tails can still contaminate a grouped column.  A column
        whose range read touches the cell edge is recomputed alone.
        Groups of one and already-stored pixels cost nothing extra;
        ``cov.apply_many`` serves up to four groups per call when the
        covariance provides it, else one ``apply`` per group."""
        spacing = int(spacing)
        half = max(spacing // 2, 1)
        todo = []
        for py, px in keys:
            key = (int(py), int(px))
            old_half = self.cell.get(key)
            if old_half is not None and old_half < half:
                self.store.pop(key)
                self.ranges.pop(key)
                self.cell.pop(key)
            if key not in self.store and key not in todo:
                todo.append(key)
        # the centre column was evaluated alone; let it lead the FIRST
        # group anyway: its batched cell read against the stored single
        # column is the batch_check of the finite-range assumption (and
        # leading it keeps it out of a singleton group on dense probe
        # lattices, where an appended centre finds no compatible group)
        check = None
        if (check_lag is not None and self.batch_check is None
                and self.check_key in self.store):
            check = (int(self.check_key[0]), int(self.check_key[1]))
            if check in todo:
                todo.remove(check)
            todo.insert(0, check)
        groups = []
        for key in todo:
            for group in groups:
                if all(max(abs(key[0] - m[0]), abs(key[1] - m[1])) >= spacing
                       for m in group):
                    group.append(key)
                    break
            else:
                groups.append([key])
        # the multi-impulse sums stay; only sharing one apply_many call
        # over several of them is opt-in (COVARIANCE_BATCH: at L=512 a
        # batched right-hand side costs 31 s per column vs 26 s singly)
        apply_many = getattr(self.cov, "apply_many", None)
        if not _covariance_batch():
            apply_many = None
        ny, nx = self.shape
        for s in range(0, len(groups), 4):
            chunk = groups[s:s + 4]
            V = np.zeros((len(chunk), self.nsamp))
            for g, group in enumerate(chunk):
                for py, px in group:
                    V[g, py * nx + px] = 1.0
            if apply_many is not None:
                out = np.asarray(_to_host(apply_many(
                    self.xp.asarray(V.astype(complex))))
                    ).real.astype(float)
                self.batches += 1
            else:
                out = np.stack([np.asarray(_to_host(self.cov.apply(
                    self.xp.asarray(v.astype(complex))))
                    ).real.astype(float) for v in V])
            self.actions += len(chunk)
            for g, group in enumerate(chunk):
                full = out[g].reshape(ny, nx)
                for key in group:
                    py, px = key
                    if key == check:
                        self._batch_check(key, full, check_lag)
                        continue
                    if len(group) == 1:
                        col = full
                        self.store[key] = col
                        self.cell[key] = None
                        self.single_columns += 1
                        self.ranges[key] = _correlation_range(
                            col, self.valid, py, px, self.fraction,
                            self._lag(py, px))
                        continue
                    within = self._lag(py, px) < half
                    col = np.where(within, full, 0.0)
                    read = _correlation_range(col, self.valid, py, px,
                                              self.fraction,
                                              self._lag(py, px),
                                              within=within)
                    if read >= half - 1:
                        # the read reached the cell edge: the cell may
                        # have truncated the true range -- recompute the
                        # column alone
                        self.saturated_recomputed += 1
                        self.__call__(py, px)
                        continue
                    self.store[key] = col
                    self.cell[key] = half
                    self.batched_columns += 1
                    self.ranges[key] = read

    def _batch_check(self, key, batched_col, check_lag):
        """batch_check: the batched cell read of the centre column against
        the stored single column over the lag square |xi| <= check_lag,
        relative to the column's zero lag -- the measured crosstalk of the
        multi-impulse probe (the other columns' tails; zero for a truly
        finite-range covariance)."""
        single = self.store[key]
        c0 = abs(float(single[key]))
        if not c0 > 0:
            return
        lag = self._lag(*key)
        square = lag <= int(check_lag)
        diff = np.abs(batched_col - single)
        self.batch_check = float(diff[square].max() / c0)

    def largest_range(self):
        """(range, pixel) of the column with the largest range; ties go to
        the column computed first."""
        best = None
        for key, r in self.ranges.items():          # insertion order
            if best is None or r > best[0]:
                best = (r, key)
        return best

    def beyond(self, py, px, r):
        """(peak, share) of the column at (py, px) beyond Chebyshev lag r
        (valid pixels only): the largest |C e_l| there over the zero lag,
        and the share of the column's absolute mass that lies there -- the
        covariance the lag truncation of Eq. "lag-truncation" drops.
        A batched probe column exists only inside its cell: the share is
        then the share of the cell's mass (the column is zero outside it)."""
        col = self(py, px)
        lag = self._lag(py, px)
        far = self.valid & (lag > r)
        half = self.cell.get((int(py), int(px)))
        if half is not None:
            far &= lag < half
        c0 = float(col[py, px])
        if not far.any() or not c0 > 0:
            return 0.0, 0.0
        a = np.abs(col)
        tot = float(a[self.valid].sum())
        return (float(a[far].max()) / c0,
                float(a[far].sum()) / tot if tot > 0 else 0.0)


def _transient_probe_exclusion(diff, valid_img, requested_radius):
    """Build the joint-member transient probe-exclusion mask.

    In the joint construction, the weighting operator M(b) profiles out the
    adopted transient template triplet at x_adopted, so covariance columns of
    C_J at pixels under the transient template retain nearly unreduced
    single-reference variance rather than the stationary background covariance.
    Skipping probe candidates within Euclidean distance r_excl (shared-plane
    coordinate units, matching `photometry.support_weight`) of x_adopted keeps
    window kernels representative of the background.

    Returns (probe_valid_img, near_mask, info_dict).
    """
    if requested_radius is not None:
        if isinstance(requested_radius, (bool, np.bool_)):
            raise ValueError(
                "transient_exclusion_radius must be finite and >= 0, or None"
            )
        excl_given = float(requested_radius)
        if not np.isfinite(excl_given) or excl_given < 0.0:
            raise ValueError(
                f"transient_exclusion_radius={requested_radius} must be finite and >= 0"
            )
    else:
        excl_given = None
    member = getattr(diff, "weighted_science_exposure", None)
    if member is None:
        return valid_img, np.zeros_like(valid_img), dict(
            active=False, reason="not-joint-member", requested_radius=excl_given
        )
    if getattr(member, "scene_only", False):
        return valid_img, np.zeros_like(valid_img), dict(
            active=False, reason="scene-only-member", requested_radius=excl_given
        )
    x_adopted = np.asarray(member.x_adopted, float).ravel()
    if excl_given == 0.0:
        return valid_img, np.zeros_like(valid_img), dict(
            active=False, source="given", radius=0.0, requested_radius=0.0,
            x_adopted=x_adopted.tolist(), excluded_valid_pixels=0,
        )
    positions = np.asarray(diff.science_operator.geometry.positions, float)
    dist = np.linalg.norm(positions - x_adopted[None, :], axis=1).reshape(valid_img.shape)
    if excl_given is None:
        t_host = np.asarray(_to_host(member.t)).real.astype(float).ravel()
        amp = np.where(valid_img.ravel(), np.abs(t_host), 0.0)
        peak = float(amp.max()) if amp.size else 0.0
        if peak <= 0.0:
            return valid_img, np.zeros_like(valid_img), dict(
                active=False, reason="zero-template-peak",
                x_adopted=x_adopted.tolist(), requested_radius=None,
            )
        foot = float(dist.ravel()[amp > 1e-3 * peak].max())
        r_excl = max(4.0, 1.5 * foot)
        radius_source = "psf_footprint"
    else:
        foot = None
        r_excl = float(excl_given)
        radius_source = "given"
    near = dist <= r_excl
    probe_valid = valid_img & ~near
    return probe_valid, near, dict(
        active=True,
        source=radius_source,
        radius=float(r_excl),
        requested_radius=excl_given,
        footprint_radius=foot,
        x_adopted=x_adopted.tolist(),
        excluded_valid_pixels=int((valid_img & near).sum()),
    )


def _window_probe_candidates(tiling, i, valid_img, near_img, n_probe):
    """Ordered candidate probes for window i, avoiding ``near_img`` when possible.

    Returns (candidates, rim_fallback, unexcluded_fallback, avoided_initial).
    """
    rs, cs = tiling.slices(i)
    win = valid_img[rs, cs]
    if not near_img[rs, cs].any():
        cands = (tiling.probe_candidates(i, n_probe) if win.all()
                 else _window_candidates(tiling, i, valid_img))
        return cands, False, False, 0
    all_cands = _window_candidates(tiling, i, valid_img)
    clean_cands = [c for c in all_cands if not near_img[c]]
    avoided = sum(1 for c in all_cands[:n_probe] if near_img[c])
    if not clean_cands:
        return all_cands, False, True, 0
    r_lo, r_hi, c_lo, c_hi = tiling.box(i)
    n_box_valid = int(valid_img[r_lo:r_hi + 1, c_lo:c_hi + 1].sum())
    n_box_clean = int((valid_img & ~near_img)[r_lo:r_hi + 1, c_lo:c_hi + 1].sum())
    rim_fallback = (n_box_valid > 0) and (n_box_clean < min(n_probe, n_box_valid))
    return clean_cands, rim_fallback, False, avoided


def _probe_spacing(xi_c, ratio=PROBE_SPACING_RATIO):
    return max(int(float(ratio) * xi_c), 2 * int(xi_c) + 2)


def _probe_windows(tiling, columns, valid_img, n_probe, max_added,
                   batch=False, spacing_ratio=PROBE_SPACING_RATIO, near=None):
    """One probing pass over the windows of ``tiling``: per window the
    probe pixels, the lag squares of their columns summed over the
    eligible partners with the pair counts, the lags the probe cap left
    uncovered, and from the probe columns the largest range read, the
    largest entry beyond xi_c and the largest share of the absolute mass
    beyond xi_c.  With ``batch`` the windows'
    first probe pixels are evaluated by grouped multi-impulse actions
    (`_Columns.request`, spacing set by the retained correlation range)
    before the per-window loop; the coverage-gain probes stay single."""
    xi_c = tiling.xi_c
    lag_side = 2 * xi_c + 1
    n_win = len(tiling)
    near_img = np.zeros_like(valid_img) if near is None else near
    sums = np.zeros((n_win, lag_side, lag_side))
    counts = np.zeros_like(sums)
    capped = np.zeros(n_win, int)
    peak = np.full(n_win, np.nan)
    share = np.full(n_win, np.nan)
    col_range = np.full(n_win, -1, int)
    probes_all = []
    rim_fallback_windows = []
    unexcluded_fallback_windows = []
    avoided_near_adopted = 0
    per_window_cands = []
    for i in range(n_win):
        if not valid_img[tiling.slices(i)].any():
            per_window_cands.append([])
            continue
        cands, rim_fb, unexcl_fb, avoided = _window_probe_candidates(
            tiling, i, valid_img, near_img, n_probe
        )
        per_window_cands.append(cands)
        avoided_near_adopted += avoided
        if rim_fb:
            rim_fallback_windows.append(int(i))
        if unexcl_fb:
            unexcluded_fallback_windows.append(int(i))
    if batch:
        # the first probes of every window in one grouped request (spacing
        # above 2.5 xi_c, so each cell holds its retained lag square and a
        # guard); increasing an inferred range also replaces smaller
        # cached grouped cells and rechecks the centre on the new lags.
        columns.batch_check = None
        first = []
        for cands in per_window_cands:
            if cands:
                first.extend(cands[:n_probe])
        columns.request(first, spacing=_probe_spacing(xi_c, spacing_ratio), check_lag=xi_c)
    for i in range(n_win):
        rs, cs = tiling.slices(i)
        win = valid_img[rs, cs]
        probes = []
        if not win.any():
            probes_all.append(probes)
            continue
        covered = np.zeros((lag_side, lag_side), bool)

        def take(py, px):
            col = columns(py, px, reach=xi_c)
            patch, inside = _lag_patch(col, valid_img, py, px, xi_c, rs, cs)
            sums[i] += np.where(inside, patch, 0.0)
            counts[i] += inside
            probes.append((py, px))
            pk, sh = columns.beyond(py, px, xi_c)
            peak[i] = pk if np.isnan(peak[i]) else max(peak[i], pk)
            share[i] = sh if np.isnan(share[i]) else max(share[i], sh)
            col_range[i] = max(col_range[i], columns.ranges[(py, px)])
            return inside | inside[::-1, ::-1]

        cands = per_window_cands[i]
        for (py, px) in cands[:n_probe]:
            covered |= take(py, px)
        eligible = _eligible_lags(win, xi_c)
        need = eligible & ~covered
        if need.any():
            (r0, c0) = tiling.origins[i]
            rank = np.full(win.shape, len(cands) + 1)
            for k, (py, px) in enumerate(cands):
                rank[py - r0, px - c0] = k
            added = 0
            near_win = near_img[rs, cs]
            while need.any():
                if added >= max_added:
                    capped[i] = int(need.sum())
                    break
                gain = _coverage_gain(win, need, xi_c)
                gain_clean = np.where(~near_win, gain, 0)
                use_gain = gain_clean if gain_clean.max() > 0 else gain
                best = use_gain.max()
                if best <= 0:            # cannot happen for eligible lags
                    break
                at = np.argwhere(use_gain == best)
                k = int(np.argmin(rank[at[:, 0], at[:, 1]]))
                covered |= take(int(at[k, 0] + r0), int(at[k, 1] + c0))
                added += 1
                need = eligible & ~covered
        probes_all.append(probes)
    return dict(sums=sums, counts=counts, probes=probes_all, capped=capped,
                peak=peak, share=share, column_range=col_range,
                rim_fallback_windows=rim_fallback_windows,
                unexcluded_fallback_windows=unexcluded_fallback_windows,
                avoided_near_adopted=avoided_near_adopted)


def _probe_tol(tol, fraction, inferred):
    """The tolerance of the probe columns: at most a tenth of
    ``xi_c_fraction`` when the range is read from them (default exactly
    that; a larger ``tol`` is tightened with a warning); a given xi_c
    leaves a given ``tol`` as it is."""
    cap = COLUMN_TOL_PER_FRACTION * float(fraction)
    if tol is None:
        return cap
    tol = float(tol)
    if inferred and tol > cap * (1.0 + 1e-9):
        logger.warning("sample window kernels: tol=%g is larger than a tenth of "
                       "xi_c_fraction=%g; the columns the correlation-range "
                       "rule reads are solved at tol=%g, "
                       "so their solve error cannot extend the range",
                       tol, fraction, cap)
        return cap
    return tol


def sample_window_kernels(diff: DifferenceResult, window=None, n_probe=1,
                    tol=None, maxiter=1500, covariance=SCENE_INDEPENDENT, *,
                    xi_c=None, xi_c_fraction=XI_C_FRACTION, window_min=None,
                    max_added_probes=MAX_ADDED_PROBES,
                    beyond_range_share_max=BEYOND_RANGE_SHARE_MAX,
                    max_reprobes=MAX_REPROBES,
                    batch_probes=True, xi_c_leakage=XI_C_LEAKAGE,
                    probe_spacing_ratio=PROBE_SPACING_RATIO,
                    transient_exclusion_radius=None) -> WindowKernels:
    r"""DETERMINISTIC window kernels from exact covariance columns --
    the production route (no Monte Carlo enters any frozen operator),
    following paper Sec. 5.5.

    Correlation range.  With ``xi_c=None`` the correlation range of C is
    read off the exact columns C e_l this
    call computes (each a full-frame vector with ``batch_probes=False``;
    by default the grouped columns are read inside their cells, see
    ``batch_probes``): a column reads the smallest
    Chebyshev lag r = max(|xi_x|, |xi_y|) >= 1 beyond which it keeps at most
    ``xi_c_leakage`` (`XI_C_LEAKAGE` = 1e-2) of its absolute mass on valid
    pixels.  The
    first column is the one at the valid pixel nearest the frame centre;
    the windows are laid out from its range and probed, and xi_c is the
    LARGEST range over every column computed, so columns at frame edges
    and next to masks count.  When that range exceeds the one the tiling
    was built with, the tiling is rebuilt at the larger range and the
    windows are re-probed (columns already computed are reused), at most
    ``max_reprobes`` (`MAX_REPROBES` = 2) times; every round is recorded
    (``WindowKernels.probe_rounds``), and a range still growing at the limit is
    refused with `RangeConvergenceError` and its complete probe history.
    ``xi_c_fraction`` (`XI_C_FRACTION` = 3e-3) no longer sets the range; it
    bounds the probe-solve tolerance and the grouped-probe crosstalk warning.
    Passing a fixed larger range retains weaker extended structure (though
    distant frame-edge correlations and whitening departures can still remain).
    The columns the rule reads are solved at ``tol`` <=
    ``xi_c_fraction`` / 10 (``tol=None`` gives exactly that; a larger
    ``tol`` is tightened with a warning), so their solve error cannot
    extend the range.  A given ``xi_c`` is used as is (``xi_c_source=
    'given'``, ``tol`` as given): nothing is re-probed, and the ranges the
    columns read are only recorded.

    Windows (Eq. "window-parameters").  The window side is ``window``
    when given, else w = min(max(``window_min``,
    4 xi_c), max(ny, nx)), with ``window_min`` = `WINDOW_MIN` = 64 by
    default (a package choice for locality) and the factor
    `MIN_WINDOW_PER_RANGE` = 4: a side of at least 4 xi_c keeps the stride
    at least w / 2, so at most two windows overlap along an axis, whereas
    the paper's minimum 2 xi_c + 1 would shrink the stride to a few pixels
    as xi_c approaches w / 2; the cap at the frame side gives a frame
    smaller than the window one window per axis.  The stride is the
    largest admissible, s = w - 2 xi_c; xi_c = 16 gives the 64 / 16 / 32
    layout.  A GIVEN window is refused when w < 2 xi_c + 1, and warned
    about when its stride falls below 2 xi_c with more than one window
    along an axis (the sweep then needs many windows); the automatic side
    cannot produce such a stride on an unclipped square layout. A
    rectangular frame may clip the window on its shorter axis; the
    frame cap also overrides the factor-four sizing preference. A frame
    smaller than 2 xi_c + 1 pixels
    on a side cannot hold one complete lag square and is refused (Sec.
    5.5), whether xi_c is given, inferred or grown by a re-probe.

    Range record.  Per window, the share of the probe columns' absolute
    mass that lies beyond xi_c
    (``WindowKernels.beyond_range_share``, the largest over the window's probe
    columns), the range they read (``column_range``) and the largest
    single entry beyond xi_c (``beyond_range``) are recorded, and ONE
    warning names the windows whose share exceeds
    ``beyond_range_share_max`` (`BEYOND_RANGE_SHARE_MAX` = 0.10), a
    deliberately crude limit: the quality control of the truncation is
    the Sec. 6.2 check (`whitening_check`).  `WindowKernels.range_record`
    returns the whole record.

    Kernels.  Per window n, the sampled kernel varrho_n^diamond(xi) of
    Eq. "sampled-kernel" is read off exact columns C e_l of the
    scene-independent difference covariance (reference-only: Eq.
    "practical-background-covariance", the action W1 of Eq.
    "matrix-free-background-action"; joint-fit member: C_J of Eq.
    "joint-background-covariance", the action W2 of Eq.
    "joint-matrix-free-covariance-action") at the probe pixels, averaging
    at each lag only the pairs whose two pixels are valid and inside W_n
    (the eligible pairs Q_n(xi) of Eq. "local-frozen-kernel"), with its
    own count |S_n(xi)|.

    Probes (with joint-member transient exclusion).  The first
    ``n_probe`` probes are the
    valid pixel nearest the centre of the interior box and then the box
    lattice of `WindowTiling.probe_candidates` (a window whose box is
    masked starts in its rim).  On an active joint-fit member
    (``diff.weighted_science_exposure`` present and not ``scene_only``),
    the covariance columns of C_J inside the transient PSF footprint keep
    nearly unreduced single-reference variance because the weighting
    operator M(b) profiles out the adopted transient template triplet at
    ``x_adopted``; probe candidates within Euclidean distance
    ``transient_exclusion_radius`` (shared-plane coordinate units, matching
    `photometry.support_weight`) of ``x_adopted`` are therefore skipped so
    the window kernel samples the background covariance.  When
    ``transient_exclusion_radius=None`` (default), the radius is adapted to
    the PSF size via ``max(4.0, 1.5 * foot)`` where ``foot`` is the
    1e-3-of-peak radius of the member's adopted template ``t`` on the
    native grid (the footprint rule of `photometry.support_weight`, which
    applies it to the delivered template V t); passing ``0`` disables
    the exclusion.  Note the small-tile / window tradeoff: if a window's
    interior box is smaller than or comparable to the exclusion disk (for
    example on a very small tile or with an overly large manual
    ``transient_exclusion_radius``), all interior-box candidates may be
    excluded, forcing probes into the window rim (or, if the entire window
    is covered, back to unexcluded valid pixels); both cases emit an
    explicit warning and are recorded in ``transient_exclusion`` inside
    `range_record`.  A lag is covered when a sampled pair
    exists at xi or at -xi: the pair sampled at -xi from probe l is the
    pair (l - xi, l) of lag xi, read from the other column by the
    symmetry of C, and the symmetrisation of Eq. "sampled-kernel" gives
    the lag that value (counted in ``mirror_lags``).  While a lag with an
    eligible pair in W_n is uncovered, a probe is added: the valid window
    pixel (box or rim) covering the most uncovered lags, ties going to
    the candidate order (box centre, box lattice, rim by decreasing
    depth); at most ``max_added_probes`` (`MAX_ADDED_PROBES` = 8) are
    added per window, and lags left uncovered by the cap are recorded
    (``capped_lags``) and warned about.  So a lag is MISSING only when
    Q_n(xi) is empty, as Eq. "sampled-kernel" implies (S_n(xi) is nonempty
    wherever pairs exist; when Q_n(xi) is empty, Q_n(-xi) is
    empty too: a missing lag never has a mirror), or when the cap left it
    uncovered: the fill step of K_n takes it from the nearest window whose
    kernel has it (ties to the lowest index; counted in ``supplied_lags``
    and logged); a window with no valid pixel takes the whole kernel of
    the nearest probed window; only a lag no window can supply raises a
    ValueError.

    Kernel.  The average is symmetrised (varrho_n^square of Eq.
    "sampled-kernel") and EVERY lag of the square is retained -- no
    radial taper.  The positivity correction (the zero-lag step of K_n,
    Eq. "corrected-kernel"; recipe: the note's Eq. recipe-floor) is
    applied by `WindowKernels` when a spectrum is asked for; a relative
    increase above 5 % of the zero-lag variance is warned about.

    With ``batch_probes=False``, each column is one covariance action of
    the model (a fixed chain of ridged solves, checked by the model's
    convergence policy), computed once per pixel in the
    call; by default the first probes share grouped actions and a column
    can be evaluated more than once (``batch_probes``).  No noise
    realization enters anywhere.

    covariance : 'scene-independent' (default) -- the covariance C of the
        native difference (the columns carry the Xi~ diagonal at lag zero
        themselves).  Or an OBJECT with ``apply``, such as
        `undula.photometry.PhysicalDifferenceCovariance`: the kernels are then tagged
        with its ``component`` attribute (default 'physical'), which
        whitening refuses. Such kernel sets are diagnostics only; they do
        not define the production transform or detection score. The
        object's columns are solved at its own tolerance.
    tol, maxiter : controls of the covariance action (``tol=None``:
        ``xi_c_fraction`` / 10).
    beyond_range_share_max : warning limit on the share of column mass
        beyond xi_c.
    max_reprobes : re-probe limit for automatic range inference.
    batch_probes : True (default) evaluates the windows' first probes by
        grouped multi-impulse covariance actions on the paper's own
        finite-range assumption (Eq. "lag-truncation": C_{l l'} = 0 beyond
        the lag square of half-side xi_c): probes at least the spacing
        max(int(``probe_spacing_ratio`` x xi_c), 2 xi_c + 2) apart share
        one action on a sum of unit vectors, and each column is read
        inside the cell of half-width spacing // 2 around its impulse
        (`_Columns.request`), where the partner columns are absent up to
        their tails.  The frame-centre column is always computed alone
        first and its batched cell read is compared with it on the lag
        square (``batch_check``, warned about above ``xi_c_fraction`` /
        10); a column whose range read touches its cell edge is
        recomputed alone.  The grouped route is not a pure evaluation
        switch.  With an inferred range (``xi_c=None``) it first computes
        a pilot round: the columns at the valid pixels nearest the four
        frame corners and the four edge midpoints, which
        the per-column route never computes, and the first layout starts
        from the largest range over the centre and pilot columns.  A
        grouped column's range read is bounded by its cell, and a grouped
        column carries the tails of its partners' columns.  So xi_c, and
        with it the windows and the kernels, can differ from the
        per-column route by more than the columns' own solve error.
        ``batch_probes=False`` keeps the one-action-per-column evaluation
        bit-identical to the pre-batching code.

    Returns a `WindowKernels` with ``source='probe'``; freeze it before it
    touches data, and keep every product of it on this one map.

    Paper
    -----
    Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
      diff        the native difference D_{\oslash}|_I, its valid pixels and its covariance
                                                                  Eq. 123 (eq:native-difference)
      covariance  \mathcal C (joint member \mathcal C_{\rm J}), whose columns
                  \mathcal C_{\oslash}\bm e_\ell are actions W1 / W2 of Table 1
                  Eqs. 129 (eq:matrix-free-background-action),
                  130 (eq:joint-matrix-free-covariance-action)
      xi_c        \xi_{\rm c}, the finite correlation range of \mathcal C_{\oslash}
                                                                  Eq. 131 (eq:retained-lags)
      window      \mathsf w; the stride is \mathsf s=\mathsf w-2\xi_{\rm c}
                                                                  Eq. 134 (eq:window-parameters)
      n_probe     the first probe pixels of each \mathsf S_n(\bm\xi)  Eq. 143 (eq:sampled-kernel)
      returns     \varrho^{\square}_{\oslash,n} per window, missing lags filled by the fill
                  step of \mathscr K_n    Eqs. 143 (eq:sampled-kernel), 144 (eq:corrected-kernel);
                  the estimate of \varrho_{\oslash,n}, the average over the eligible pairs
                  \mathsf Q_n(\bm\xi), on the lags kept by the truncation
                  Eq. 135 (eq:local-frozen-kernel), Eq. 132 (eq:lag-truncation)
    Formula, Eq. 143:  \varrho^{\square}_{\oslash,n}(\bm\xi):=\tfrac12\bigl[
      \varrho^{\diamond}_{\oslash,n}(\bm\xi)+\varrho^{\diamond}_{\oslash,n}(-\bm\xi)\bigr],\;
      \varrho^{\diamond}_{\oslash,n}(\bm\xi):=\frac{1}{|\mathsf S_n(\bm\xi)|}
      \sum_{\bm\ell\in\mathsf S_n(\bm\xi)}(\mathcal C_{\oslash}\bm e_\ell)_{\ell'}
    Differs from the paper: when the probe cap binds (``capped_lags`` > 0,
      warned; zero normally), a lag with eligible pairs in W_n keeps an empty S_n(xi) and the
      fill step of Eq. 144 (eq:corrected-kernel) takes it from another window, where
      Eq. 143 (eq:sampled-kernel) asks for a nonempty S_n(xi) wherever pairs exist.
    Beyond the paper: xi_c is read off the exact columns by the leakage rule at
      ``xi_c_leakage`` (1e-2), with re-probing (the paper takes
      xi_c as given); the window side w = min(max(window_min, 4 xi_c), frame side) with
      s = w - 2 xi_c is the implementation's rule within Eq. 134 (eq:window-parameters);
      the probe order (box centre, box lattice, rim by depth) prescribes S_n, with Euclidean
      PSF-footprint exclusion around ``x_adopted`` on a joint-fit member
      (``transient_exclusion_radius``); the range record; a covariance
      OBJECT (e.g. the physical one) gives a diagnostic kernel set only;
      the grouped multi-impulse probing (``batch_probes``, default True)
      and its pilot round, which read the columns of Eq. 143
      (eq:sampled-kernel) inside cells, exact only under Eq. 132
      (eq:lag-truncation).
    """
    valid = _valid_mask(diff)
    xp = diff.model.xp
    ny, nx = diff.shape
    n_probe = int(n_probe)
    if n_probe < 1:
        raise ValueError(f"n_probe={n_probe}: at least one probe per window")
    max_added = int(max_added_probes)
    if max_added < 0:
        raise ValueError(f"max_added_probes={max_added_probes} must be >= 0")
    frac = float(xi_c_fraction)
    if not 0.0 < frac < 1.0:
        raise ValueError(f"xi_c_fraction={xi_c_fraction} must lie in (0, 1)")
    share_max = float(beyond_range_share_max)
    if not share_max > 0.0:
        raise ValueError(f"beyond_range_share_max={beyond_range_share_max} "
                         "must be > 0")
    max_reprobes = int(max_reprobes)
    if max_reprobes < 0:
        raise ValueError(f"max_reprobes={max_reprobes} must be >= 0")
    leakage = float(xi_c_leakage)
    if not 0.0 < leakage < 1.0:
        raise ValueError(f"xi_c_leakage={xi_c_leakage} must lie in (0, 1)")
    ratio = float(probe_spacing_ratio)
    if not ratio > 2.0:
        raise ValueError(f"probe_spacing_ratio={probe_spacing_ratio} must exceed 2")
    inferred = xi_c is None
    if hasattr(covariance, "apply"):
        cov = covariance
        component = _component_name(getattr(covariance, "component", "physical"))
        own = getattr(covariance, "tol", None)
        probe_tol = None if own is None else float(own)
        if (inferred and probe_tol is not None
                and probe_tol > COLUMN_TOL_PER_FRACTION * frac * (1.0 + 1e-9)):
            logger.warning("sample window kernels: the covariance object solves its "
                           "columns at tol=%g, larger than a tenth of "
                           "xi_c_fraction=%g; its solve error "
                           "may extend the correlation range read from them",
                           probe_tol, frac)
    else:
        probe_tol = _probe_tol(tol, frac, inferred)
        cov = _scene_independent_covariance(diff, covariance, probe_tol, maxiter,
                                            "sample_window_kernels")
        component = SCENE_INDEPENDENT
    Vimg = valid.reshape(ny, nx)
    if not Vimg.any():
        raise ValueError("no valid science pixel: no covariance column can "
                         "be probed")
    Pimg, near, excl_info = _transient_probe_exclusion(
        diff, Vimg, transient_exclusion_radius
    )
    Pimg_safe = Pimg if Pimg.any() else Vimg
    columns = _Columns(cov, xp, Vimg, diff.science_operator.nsamp, leakage)

    # ---- the correlation range xi_c of C: the
    # frame-centre column first, then every probe column; largest wins.
    # The centre column is ALWAYS a single action, also with batching:
    # it decides the first layout and serves as the batch check's
    # reference.
    if inferred:
        at = _nearest_valid(Pimg_safe, ny // 2, nx // 2)
        columns(*at)
        xi, source = columns.ranges[at], "inferred"
    else:
        xi, at, source = int(xi_c), None, "given"
        if xi < 1:
            raise ValueError(f"xi_c={xi}: the correlation range is a "
                             "positive integer (paper Sec. 5.5)")
    rounds, settled, spent = [], True, 0
    layout_rounds = 0                       # rounds list minus the pilot
    if batch_probes:
        columns.check_key = (at if inferred
                             else _nearest_valid(Vimg, ny // 2, nx // 2))
        if not inferred:
            columns(*columns.check_key)
        if inferred:
            # pilot: the eight probes nearest the corners
            # and edge midpoints, grouped at the spacing from the centre
            # range; the first layout starts from the largest range over
            # centre + pilot, with saturated pilot cells recomputed alone.
            p_spacing = _probe_spacing(xi, ratio)
            pilot = list(dict.fromkeys(
                _nearest_valid(Pimg_safe, py, px)
                for py, px in ((0, 0), (0, nx - 1), (ny - 1, 0),
                               (ny - 1, nx - 1), (0, nx // 2),
                               (ny - 1, nx // 2), (ny // 2, 0),
                               (ny // 2, nx - 1))))
            pre = (columns.actions, len(columns.store),
                   columns.batched_columns, columns.single_columns,
                   columns.saturated_recomputed)
            columns.request(pilot, spacing=p_spacing)
            read, read_at = columns.largest_range()
            if read > xi:
                xi, at = read, read_at
            rounds.append(dict(pilot=True, xi_c=int(xi),
                               probes=[[int(a), int(b)] for a, b in pilot],
                               range_read=int(read),
                               range_probe=[int(v) for v in read_at],
                               covariance_actions=int(columns.actions - pre[0]),
                               columns=int(len(columns.store) - pre[1]),
                               batched_columns=int(columns.batched_columns - pre[2]),
                               single_columns=int(columns.single_columns - pre[3]),
                               saturated_recomputed=int(columns.saturated_recomputed - pre[4]),
                               probe_spacing=int(p_spacing),
                               cell_half_width=int(max(p_spacing // 2, 1))))
            spent = columns.actions
    while True:
        what = (f"xi_c = {xi}, inferred from the column C e_l at {at} at "
                f"leakage {leakage:g}" if inferred else f"xi_c = {xi}, given")
        if min(ny, nx) < 2 * xi + 1:
            raise ValueError(
                f"frame {ny} x {nx} is smaller than 2 xi_c + 1 = {2 * xi + 1} "
                f"pixels on a side ({what}): paper Sec. 5.5 requires a frame "
                "that holds one complete lag square"
                + ("; pass xi_c (and window) explicitly or a larger "
                   "xi_c_leakage, or give the frame a margin inside its "
                   "tile (the columns of pixels near opposite edges of a "
                   "frame that fills its periodic tile are correlated "
                   "through the tile's periodic boundary)" if inferred else ""))
        if window is not None and int(window) < 2 * xi + 1:
            raise ValueError(
                f"window={int(window)} cannot accommodate the correlation range "
                f"({what}): paper Eq. 'window-parameters' requires "
                f"w >= 2 xi_c + 1 = {2 * xi + 1}; pass window=None "
                "(then w = min(max(window_min, 4 xi_c), frame side)) or a "
                "larger window")
        w, s = _window_layout((ny, nx), xi, window, window_min)
        tiling = window_tiling((ny, nx), w, xi, stride=s)
        if (window is not None and s < 2 * xi
                and max(len(set(tiling.origins[:, 0].tolist())),
                        len(set(tiling.origins[:, 1].tolist()))) > 1):
            logger.warning("sample window kernels: the given window=%d with xi_c=%d "
                           "leaves the stride s = w - 2 xi_c = %d below 2 xi_c: "
                           "%d windows (a window side of at least 4 xi_c = %d "
                           "keeps s >= w / 2)", w, xi, s, len(tiling), 4 * xi)
        pre = (columns.actions, len(columns.store), columns.batched_columns,
               columns.single_columns, columns.saturated_recomputed)
        res = _probe_windows(tiling, columns, Vimg, n_probe, max_added,
                             batch=batch_probes, spacing_ratio=ratio,
                             near=near)
        read, read_at = columns.largest_range()
        rec = dict(xi_c=int(xi), window=int(w), stride=int(s),
                   windows=int(len(tiling)), range_read=int(read),
                   covariance_actions=int(columns.actions - spent),
                   range_probe=[int(v) for v in read_at],
                   valid_pixels=[int(Vimg[tiling.slices(j)].sum())
                                 for j in range(len(tiling))])
        if batch_probes:
            rec.update(columns=int(len(columns.store) - pre[1]),
                       batched_columns=int(columns.batched_columns - pre[2]),
                       single_columns=int(columns.single_columns - pre[3]),
                       saturated_recomputed=int(columns.saturated_recomputed - pre[4]),
                       probe_spacing=_probe_spacing(xi, ratio),
                       cell_half_width=_probe_spacing(xi, ratio) // 2,
                       probe_spacing_rule=f'max(int({ratio:g} * xi_c), 2 xi_c + 2)',
                       range_rule=f'leakage mass <= {leakage:g}',
                       batch_check_lag=int(xi))
        rounds.append(rec)
        layout_rounds += 1
        spent = columns.actions
        if not inferred or read <= xi:
            break
        if layout_rounds > max_reprobes:
            raise RangeConvergenceError(dict(
                xi_c=int(xi), range_read=int(read),
                probe_location=[int(v) for v in read_at],
                probe_rounds=[dict(row) for row in rounds],
                max_reprobes=max_reprobes, frame_shape=[ny, nx],
                requested_window=(None if window is None else int(window)),
                window=int(w),
                window_min=int(WINDOW_MIN if window_min is None else window_min),
                stride=int(s),
                minimum_required_side=2 * int(read) + 1,
                xi_c_fraction=frac, probe_tol=probe_tol,
                total_valid_pixels=int(Vimg.sum()),
                covariance_actions=int(columns.actions)))
        logger.info("sample window kernels: the column at %s reads a correlation "
                    "range of %d > xi_c = %d; the windows are re-probed at "
                    "xi_c = %d (round %d)", read_at, read, xi,
                    read, len(rounds) + 1)
        xi, at = read, read_at

    lag_side = 2 * xi + 1
    n_win = len(tiling)
    probes_all, counts, capped = res["probes"], res["counts"], res["capped"]
    good = counts > 0
    kernels = np.where(good, res["sums"] / np.where(good, counts, 1.0), 0.0)
    measured = np.array([len(p) > 0 for p in probes_all])
    if not measured.any():
        raise ValueError("every window of the tiling is masked: no "
                         "covariance column can be probed")
    # lags sampled only at -xi first -- covered, not missing: the
    # symmetrisation of Eq. "sampled-kernel", rho-square(xi) =
    # [rho-diamond(xi) + rho-diamond(-xi)] / 2, returns the mirror's value
    # when one side has no sampled pair -- for EVERY window before any
    # borrowing, so a donor offers those lags too; then the MISSING lags
    # (no sampled pair at xi or -xi) from the nearest window that has them
    # (the fill step of K_n, Eq. "corrected-kernel"); a window with no
    # probed pixel at all takes the whole kernel of the nearest probed
    # window (the same rule)
    mirror = np.zeros(n_win, int)
    supplied = np.zeros(n_win, int)
    borrowed = []
    for i in np.flatnonzero(measured):
        take_m = ~good[i] & good[i][::-1, ::-1]
        if take_m.any():
            kernels[i][take_m] = kernels[i][::-1, ::-1][take_m]
            good[i] |= take_m
            mirror[i] = int(take_m.sum())
    for i in np.flatnonzero(measured):
        miss = ~good[i]
        if not miss.any():
            continue
        # nearest window first; ties go to the lowest index
        order = np.argsort(((tiling.origins - tiling.origins[i]) ** 2).sum(axis=1),
                           kind="stable")
        for j in order:
            if not miss.any():
                break
            if j == i or not measured[j]:
                continue
            take_b = miss & good[j]
            if take_b.any():
                kernels[i][take_b] = kernels[j][take_b]
                supplied[i] += int(take_b.sum())
                borrowed.append((int(i), int(j), int(take_b.sum())))
                miss &= ~take_b
        if miss.any():
            missing = (np.argwhere(miss) - xi).tolist()
            raise ValueError(
                f"window {i} (origin {tuple(tiling.origins[i])}): no valid "
                f"pixel pair at retained lag(s) {missing[:8]}"
                f"{' ...' if len(missing) > 8 else ''} inside the window "
                f"({len(probes_all[i])} probes), and no other window "
                "supplies them (paper Sec. 5.5 lets a missing lag be taken "
                "from another window's kernel) -- the local kernel is "
                "undefined there.  Unmask pixels or use a smaller "
                "correlation range")
    if capped.any():
        logger.warning("sample window kernels: the probe cap (%d added per window) "
                       "left %d lag(s) with eligible pairs unsampled in "
                       "window(s) %s; they are filled from the nearest window "
                       "that has them", max_added, int(capped.sum()),
                       np.flatnonzero(capped).tolist())
    if supplied.any():
        logger.warning("sample window kernels: %d missing lag(s) of window(s) %s -- "
                       "no sampled pair at xi or -xi -- were filled from "
                       "another window's kernel (the fill step of K_n): %s",
                       int(supplied.sum()), np.flatnonzero(supplied).tolist(),
                       "; ".join(f"{i} <- {j}: {n}" for i, j, n in borrowed))
    if not measured.all():                                # masked-out windows
        donors = []
        for i in np.flatnonzero(~measured):
            order = np.argsort(((tiling.origins - tiling.origins[i]) ** 2)
                               .sum(axis=1), kind="stable")
            j = next(int(j) for j in order if measured[j])
            kernels[i] = kernels[j].copy()
            donors.append(f"{int(i)} <- {j}")
        supplied[~measured] = lag_side ** 2
        logger.warning("sample window kernels: windows %s have no valid pixel; "
                       "each takes the kernel of the nearest probed window "
                       "(%s)", np.flatnonzero(~measured).tolist(),
                       ", ".join(donors))
    for i in range(n_win):
        kernels[i] = 0.5 * (kernels[i] + kernels[i][::-1, ::-1])   # even
    crosstalk = None
    if batch_probes and columns.check_key in columns.store:
        # the bound the grouping is charged with: the centre column's
        # largest entry at the lag >= w - xi_c of the nearest foreign
        # impulse, relative to its zero lag, times the eight nearest
        # group members a cell edge can face
        py, px = columns.check_key
        single = columns.store[(py, px)]
        c0 = float(single[py, px])
        if c0 > 0:
            far = Vimg & (columns._lag(py, px) >= tiling.window - xi)
            tail = float(np.abs(single)[far].max()) if far.any() else 0.0
            crosstalk = float(8.0 * tail / c0)
    if (columns.batch_check is not None
            and columns.batch_check > COLUMN_TOL_PER_FRACTION * frac):
        logger.warning("sample window kernels: the batched probe read of the "
                       "centre column departs from its single-column "
                       "value by %.3e of the zero lag over the lag "
                       "square, above a tenth of xi_c_fraction=%g (the "
                       "probe columns' solve tolerance): the covariance's "
                       "tails violate the finite-range assumption of the "
                       "multi-impulse probing", columns.batch_check, frac)
    if excl_info["active"]:
        excl_info.update(
            avoided_initial_probes=int(res["avoided_near_adopted"]),
            rim_fallback_windows=list(res["rim_fallback_windows"]),
            unexcluded_fallback_windows=list(res["unexcluded_fallback_windows"]),
        )
        if res["unexcluded_fallback_windows"]:
            logger.warning(
                "sample window kernels: transient_exclusion_radius=%.2f covers every "
                "valid pixel of window(s) %s (frame %d x %d, window=%d, xi_c=%d); "
                "falling back to unexcluded valid pixel(s) there.  Consider a larger "
                "tile/window or a smaller transient_exclusion_radius",
                excl_info["radius"], res["unexcluded_fallback_windows"],
                ny, nx, tiling.window, xi,
            )
        if res["rim_fallback_windows"]:
            logger.warning(
                "sample window kernels: transient_exclusion_radius=%.2f leaves fewer "
                "than n_probe=%d clean interior-box pixel(s) in window(s) %s "
                "(window=%d, xi_c=%d), forcing probe(s) into the window rim; "
                "review the tile/window size against transient_exclusion_radius",
                excl_info["radius"], n_probe, res["rim_fallback_windows"],
                tiling.window, xi,
            )
    window_kernels = WindowKernels(component, tiling, kernels, source="probe",
                   space="native", probes=probes_all, counts=counts,
                   supplied_lags=supplied, xi_c_source=source,
                   xi_c_fraction=frac, xi_c_probe=at,
                   beyond_range=res["peak"], beyond_range_share=res["share"],
                   beyond_range_share_max=share_max, capped_lags=capped,
                   mirror_lags=mirror, column_range=res["column_range"],
                   probe_rounds=rounds, range_settled=settled,
                   probe_tol=probe_tol,
                   batch_probes=batch_probes,
                   batch_check=columns.batch_check,
                   crosstalk_bound=crosstalk,
                   valid_pixels=[int(Vimg[tiling.slices(j)].sum())
                                 for j in range(len(tiling))],
                   total_valid_pixels=int(Vimg.sum()),
                   transient_exclusion=excl_info)
    window_kernels.valid = np.asarray(valid, bool).ravel().copy()   # the probing mask
    window_kernels.covariance_actions = columns.actions
    share = res["share"]
    over = np.flatnonzero(np.nan_to_num(share, nan=0.0) > share_max)
    if over.size:
        logger.warning("sample window kernels: the probe columns of window(s) %s "
                       "hold more than %.0f%% of their absolute mass beyond "
                       "the correlation range xi_c = %d (largest %.1f%%), the "
                       "covariance the lag truncation of Eq. 'lag-truncation' "
                       "drops; a crude limit: the Sec. 6.2 "
                       "whitening check measures the effect", over.tolist(),
                       100.0 * share_max, xi, 100.0 * float(np.nanmax(share)))
    rep = window_kernels.correction_summary()
    rel = rep["relative_increase"]
    logger.info("sample window kernels (%s component, deterministic): %d windows "
                "(w=%d, xi_c=%d %s, s=%d, p=%d), %d probes, %d covariance "
                "actions in %d probing round(s); %d lag(s) from the mirror, "
                "%d missing lag(s) filled; largest share beyond xi_c %.3g; "
                "zero-lag increase on %d windows (max %.3g of the zero-lag "
                "variance)", component, n_win, tiling.window, xi, source,
                tiling.stride, window_kernels.pad, sum(len(p) for p in probes_all),
                columns.actions, len(rounds), int(mirror.sum()),
                int(supplied.sum()),
                float(np.nanmax(share)) if np.isfinite(share).any() else 0.0,
                rep["n_corrected"], float(np.max(rel)) if rel.size else 0.0)
    if rel.size and np.max(rel) > 0.05:
        logger.warning("sample window kernels: the zero-lag increase reaches "
                       "%.1f%% of the zero-lag variance (windows %s above "
                       "5%%): review the correlation range and the local "
                       "variation", 100 * float(np.max(rel)),
                       np.flatnonzero(rel > 0.05).tolist())
    return window_kernels


class WhiteningTransform:
    r"""The adopted whitening transformation V-bullet of the paper's
    Sec. 5.5 (Eq. "adopted-whitening-action") and its adjoint (Eq.
    "adopted-whitening-adjoint"), exposed as the ``apply`` / ``adjoint``
    pair that every general-V route in this package consumes: actions
    W3 / W5 of Table 1 on a reference-only product, W4 / W6 on a joint
    member (kernels from C_J).

    V-bullet is the SAME map `delivered_difference` applies (it calls this
    class).  Per window n of the `WindowTiling`: Crop_n (the window's
    pixels; Scatter has put zeros at masked positions), ZP_p to the
    p = w + xi_c grid, the filter Lambda_n^{-1/2} on the corrected
    spectrum, Trim_n, and Fill_n back into the frame -- the window
    transform U_n of Eq. "ideal-local-whitener-action"; then the blend
    of Eq. "ideal-local-whitener-blend" with the profile varpi_n of Eq.
    "local-blend-profile", normalised so the contributing weights sum to
    one at every output pixel, and Gather back to the valid pixels:

        V = Gather diag(1 / sum_n' Fill_n'(varpi_n')) sum_n Fill_n varpi_n U_n Crop_n Scatter ,
        V^H = Gather sum_n Fill_n U_n varpi_n Crop_n diag(1 / sum_n' Fill_n'(varpi_n')) Scatter ,

    with varpi_n the blend weight on W_n (applied by multiplication) and the
    normaliser sum_n' Fill_n'(varpi_n') the denominator of varpi-bar_n (Eq.
    "ideal-local-whitener-blend").  U_n is
    self-adjoint because Lambda_n is real and even, so the adjoint
    differs only in the order of the weight and the filter (Eq.
    "adopted-whitening-adjoint": u_n = Crop_n(varpi-bar_n . Scatter v)).

    kernels : the frozen `WindowKernels` (scene-independent component, native
            space).
    valid : optional flat validity mask; masked pixels are zeroed on
            input and output.  On input they are selected away, not
            multiplied by zero, so a non-finite value on a masked pixel
            does not spread.  On output they are multiplied by zero: they
            are exactly zero when the valid inputs are finite, but a
            non-finite valid input spreads through its windows and
            reaches them as NaN.  Default: the mask the kernels were
            probed on (``kernels.valid``, set by `sample_window_kernels`), else
            every pixel.
    allow_ensemble : accept kernels measured from a Monte Carlo ensemble
            (``kernels.source == 'ensemble'``). Disabled by default
            because ensemble estimates are for validation only.

    A complex input is mapped part by part (V-bullet is real), so the
    complex-linear extension of Eqs. "adopted-whitening-action" and
    "adopted-whitening-adjoint" holds.

    ``name`` = "scene-independent-whitening": the workflow's
    ``science_side_transformation`` value for this map (mode 1, the paper's
    flow; `IdentityTransform` is mode 2).

    Paper
    -----
    Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
      kernels     the frozen kernels \widehat\varrho_{\oslash,n} on the windows \mathsf W_n
                                     Eqs. 143 (eq:sampled-kernel), 144 (eq:corrected-kernel)
      valid       the valid pixels that Scatter and Gather select
                                                         Eq. 142 (eq:adopted-whitening-action)
      apply       \mathcal V^\bullet_{\oslash}v, action W3 (joint member W4) of Table 1: the
                  adopted approximation to \mathcal C_{\oslash}^{-1/2}v, per window the one of
                  Eq. 138 (eq:local-whitening-comparison)
                                                         Eq. 142 (eq:adopted-whitening-action)
      adjoint     (\mathcal V^\bullet_{\oslash})^\dagger v, action W5 (joint member W6)
                                                         Eq. 145 (eq:adopted-whitening-adjoint)
    Formula, Eq. 142:  (\mathcal V^\bullet_{\oslash})_p{}^\ell v_\ell:=\Bigl[
      \operatorname{Gather}\bigl(\mathscr U\bigl(\operatorname{Scatter}(v);
      \{\varrho_{\oslash,n}\}\bigr)\bigr)\Bigr]_p,
      with \widehat\varrho_{\oslash,n} substituted for \varrho_{\oslash,n}
    Beyond the paper: the frame representation (full-frame arrays, zero on invalid pixels,
      so Gather keeps the frame's ordering) and the complex-linear extension.
    """

    #: the science-side transformation this class applies
    name = "scene-independent-whitening"

    @property
    def output_valid(self):
        """Validity mask in the delivered domain, shared with the input mask."""
        return self.valid

    @property
    def local_covariance(self):
        raise AttributeError(
            "WhiteningTransform.local_covariance was renamed to WhiteningTransform.kernels"
        )

    def __init__(self, kernels: "WindowKernels" = None, valid=None, allow_ensemble=False, **kwargs):
        if "local_covariance" in kwargs:
            raise TypeError(
                "WhiteningTransform(..., local_covariance=...) was renamed to "
                "WhiteningTransform(kernels, ...)"
            )
        if kwargs:
            bad = next(iter(kwargs))
            raise TypeError(
                f"WhiteningTransform() got an unexpected keyword argument {bad!r}"
            )
        if kernels is None:
            raise TypeError(
                "WhiteningTransform() missing 1 required positional argument: 'kernels'"
            )
        if _component_name(kernels.component) != SCENE_INDEPENDENT:
            raise ValueError(
                "the whitening map is built from the scene-independent "
                f"component; this covariance is '{kernels.component}'-mode")
        if getattr(kernels, "space", "native") != "native":
            raise ValueError(
                "this covariance already describes a transformed product "
                f"(space='{kernels.space}'); the whitening map is built from "
                "the native difference covariance")
        if getattr(kernels, "source", "probe") == "ensemble" and not allow_ensemble:
            raise ValueError(
                "these kernels were measured from a Monte Carlo ensemble; "
                "the ensemble checks operators and never builds them -- "
                "sample the kernels with sample_window_kernels "
                "(pass allow_ensemble=True only to validate the ensemble "
                "estimator)")
        self.kernels = kernels
        self.tiling = kernels.tiling
        self.shape = kernels.shape
        ny, nx = self.shape
        if valid is None:
            valid = getattr(kernels, "valid", None)
        self.valid = (np.ones(ny * nx, bool) if valid is None
                      else np.asarray(valid, bool).ravel())
        self.pad = kernels.pad              # p = w + xi_c
        self._weights = [self.tiling.weight(i) for i in range(len(self.tiling))]
        weight_sum = np.zeros(self.shape)
        for i in range(len(self.tiling)):
            rs, cs = self.tiling.slices(i)
            weight_sum[rs, cs] += self._weights[i]
        self._weight_sum = np.maximum(weight_sum, 1e-12)
        # per-window filter 1/sqrt(Lambda_n) on the padded grid, frozen once
        self._filt = [1.0 / np.sqrt(kernels.spectrum(i, self.pad))
                      for i in range(len(self.tiling))]

    # -- one window's self-adjoint filter -------------------------------
    def _filter_window(self, patch, i):
        h, w = patch.shape                 # <= the nominal side each way
        buf = np.zeros((self.pad, self.pad))
        buf[:h, :w] = patch
        return np.real(np.fft.ifft2(
            np.fft.fft2(buf) * self._filt[i]))[:h, :w]

    def apply(self, x):
        r"""V-bullet x (Eq. "adopted-whitening-action"): filter each
        window, then blend.  Flat in, flat out.

        Paper
        -----
        Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
          x           a trial science-pixel vector v                Sec. 5.5
          returns     \mathcal V^\bullet_{\oslash}v (action W3, joint member W4): per window
                      \operatorname{Crop}_n and \mathscr U_n, then the blend
                      Eqs. 137 (eq:local-window-restriction),
                      139 (eq:ideal-local-whitener-action),
                      141 (eq:ideal-local-whitener-blend), 142 (eq:adopted-whitening-action)
        Formula, Eq. 141:  \mathscr U(v;\{\varrho_{\oslash,n}\}):=\sum\nolimits_n\bar\varpi_n\odot
          \operatorname{Fill}_n\bigl(\mathscr U_n(v_n;\varrho_{\oslash,n})\bigr)
        """
        x = np.asarray(x)
        if np.iscomplexobj(x):
            return self.apply(x.real) + 1j * self.apply(x.imag)
        ny, nx = self.shape
        X = np.where(self.valid, x.astype(float).ravel(), 0.0).reshape(ny, nx)
        acc = np.zeros(self.shape)
        for i in range(len(self.tiling)):
            rs, cs = self.tiling.slices(i)
            acc[rs, cs] += self._weights[i] * self._filter_window(X[rs, cs], i)
        return (acc / self._weight_sum).ravel() * self.valid

    def adjoint(self, y):
        r"""V-bullet^H y, i.e. (V-bullet_p^l)^* y^p of Eq.
        "adopted-whitening-adjoint": weight first, then filter (U_n is
        self-adjoint).

        Paper
        -----
        Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
          y           a trial vector v^p on the delivered difference   Sec. 5.5
          returns     (\mathcal V^\bullet_{\oslash})^\dagger v, action W5 (joint member W6)
                                                         Eq. 145 (eq:adopted-whitening-adjoint)
        Formula, Eq. 145:  \bigl[(\mathcal V^\bullet_{\oslash})_p{}^\ell\bigr]^*v^p
          =\Bigl[\operatorname{Gather}\Bigl(\sum\nolimits_n\operatorname{Fill}_n\bigl(
          \mathscr U_n(u_n;\widehat\varrho_{\oslash,n})\bigr)\Bigr)\Bigr]^\ell,\;
          u_n:=\operatorname{Crop}_n\bigl(\bar\varpi_n\odot\operatorname{Scatter}(v)\bigr)
        """
        y = np.asarray(y)
        if np.iscomplexobj(y):
            return self.adjoint(y.real) + 1j * self.adjoint(y.imag)
        ny, nx = self.shape
        Y = (np.where(self.valid, y.astype(float).ravel(), 0.0).reshape(ny, nx)
             / self._weight_sum)
        acc = np.zeros(self.shape)
        for i in range(len(self.tiling)):
            rs, cs = self.tiling.slices(i)
            acc[rs, cs] += self._filter_window(self._weights[i] * Y[rs, cs], i)
        return acc.ravel() * self.valid


class IdentityTransform:
    r"""The identity science-side transformation, V = I: the second mode of
    the workflow (``science_side_transformation = "identity"``), an
    implementation option beside the paper's flow, which whitens
    (`WhiteningTransform`).  With V = I the native
    difference D|_I of Eq. "native-difference" IS the delivered difference,
    and every route of the package that takes a transform -- the
    support-confined weight, the delivered variance, the Monte Carlo map,
    the package's bias cap (beyond the paper), the leverage -- runs on it
    with V = I (paper Sec. 3: "form
    the native difference with V = I").

    It has the interface of `WhiteningTransform`: ``apply`` and
    ``adjoint`` (flat in, flat out; the same map, since I is self-adjoint),
    ``valid``, ``shape`` and ``name`` = "identity"; there are no kernels
    (``kernels`` is None).

    valid : optional flat validity mask.  Masked pixels are zeroed on
            input and output -- selected away, not multiplied by zero, so a
            NaN there does not spread -- exactly as `WhiteningTransform`
            treats them; V = I on the valid pixels.  Default: every pixel,
            and then ``apply`` returns a copy of its input.
    shape : optional (ny, nx) of the frame, for callers that read it.

    A real input gives a float output, a complex input a complex output.

    Paper
    -----
    Sec. 3.2 (sec:scene-blind-construction), Static-Scene Fit and Differencing.
      apply       V=I on the valid pixels, at which the difference of Eq. 39 (joint Eq. 92)
                  is the native difference
                  Eq. 39 (eq:rendered-scene-subtraction), Eq. 92 (eq:joint-difference)
      adjoint     V^\dagger=I
    Beyond the paper: mode 2 of the workflow (``science_side_transformation="identity"``),
      an implementation option the paper does not advertise.  Section 5 (sec:computation)
      uses "scene-independent whitening as the science-side transformation"; V = I is the
      first step of Sec. 3.2, "first form the native difference with V = I, then apply the
      prescribed V".  With V = I the delivered difference is the native difference of
      Eq. 123 (eq:native-difference).
    """

    #: the science-side transformation this class applies
    name = "identity"
    #: no window kernels behind V = I
    kernels = None

    @property
    def local_covariance(self):
        raise AttributeError(
            "IdentityTransform.local_covariance was renamed to IdentityTransform.kernels"
        )

    @property
    def output_valid(self):
        """Validity mask in the delivered domain; None means every output."""
        return self.valid

    def __init__(self, valid=None, shape=None):
        self.valid = None if valid is None else np.asarray(valid, bool).ravel()
        self.shape = None if shape is None else (int(shape[0]), int(shape[1]))
        if (self.valid is not None and self.shape is not None
                and self.valid.size != self.shape[0] * self.shape[1]):
            raise ValueError(f"valid has {self.valid.size} entries; the frame "
                             f"{self.shape} has {self.shape[0] * self.shape[1]}")

    def _map(self, x):
        x = np.asarray(x)
        x = x.astype(complex if np.iscomplexobj(x) else float).ravel()
        if self.valid is None:
            return x.copy()
        if x.size != self.valid.size:
            raise ValueError(f"vector of {x.size} entries; the validity mask "
                             f"has {self.valid.size}")
        return np.where(self.valid, x, 0.0)

    def apply(self, x):
        """V x = x on the valid pixels (zero on masked ones).  Flat in,
        flat out."""
        return self._map(x)

    def adjoint(self, y):
        """V^H y = y on the valid pixels (zero on masked ones): the identity
        is self-adjoint."""
        return self._map(y)


def delivered_difference(diff: DifferenceResult, kernels: WindowKernels = None,
                         allow_ensemble=False, **kwargs) -> np.ndarray:
    r"""The delivered difference image D-bullet of paper Eq.
    "delivered-difference" (reference-only product or joint member):
    the native difference D|_I through the adopted whitening V-bullet of
    Sec. 5.5 -- per window the filter Lambda_n^{-1/2} of Eq.
    "ideal-local-whitener-action" on the p = w + xi_c grid, the windows
    blended by Eq. "ideal-local-whitener-blend".  This is
    `WhiteningTransform(kernels).apply` on the difference (one map).

    Requires the scene-independent component: the paper's whitening
    V = C^{-1/2} (Eq. "practical-background-whitening") is built from
    the scene-INDEPENDENT covariance only; a physical-mode kernel set is
    refused.  Returns (ny, nx) with NaN on masked pixels.  The exact
    stamp product (``undula.exact_whitening.whitened_stamp``) is the
    certification baseline for this approximation, and
    `whitening_residual` its check (Sec. 6.2).  ``allow_ensemble`` as in
    `WhiteningTransform` (validation of the ensemble estimator only).

    Paper
    -----
    Sec. 5.5 (sec:local-whitening), Local-Stationary Whitening.
      diff        the native difference D_{\oslash}|_I            Eq. 123 (eq:native-difference)
      kernels     the kernels \widehat\varrho_{\oslash,n} of \mathcal V^\bullet_{\oslash}
                  Eq. 144 (eq:corrected-kernel), Eq. 142 (eq:adopted-whitening-action)
      returns     the delivered difference D^\bullet_{\oslash}    Eq. 146 (eq:delivered-difference)
    Formula, Eq. 146:  (D^\bullet_{\oslash})_p:=(\mathcal V^\bullet_{\oslash})_p{}^\ell
      (D_{\oslash}|_I)_\ell
    Beyond the paper: NaN on the masked pixels (a display convention; the map itself returns
      zeros there).
    """
    if "local_covariance" in kwargs:
        raise TypeError(
            "delivered_difference(..., local_covariance=...) was renamed to "
            "delivered_difference(diff, kernels, ...)"
        )
    if kwargs:
        bad = next(iter(kwargs))
        raise TypeError(
            f"delivered_difference() got an unexpected keyword argument {bad!r}"
        )
    if kernels is None:
        raise TypeError(
            "delivered_difference() missing 1 required positional argument: 'kernels'"
        )
    if getattr(kernels, "space", "native") != "native":
        raise ValueError(
            "this covariance already describes a transformed product "
            f"(space='{kernels.space}'); whitening is built from the native "
            "difference covariance")
    if _component_name(kernels.component) != SCENE_INDEPENDENT:
        raise ValueError(
            "the whitening uses the scene-independent component "
            "only (paper Eq. 'practical-background-covariance'): sample "
            "the kernels with sample_window_kernels (the deterministic "
            "production route); a physical-mode covariance is not V")
    valid = _valid_mask(diff)
    ny, nx = diff.shape
    V = WhiteningTransform(kernels, valid=valid, allow_ensemble=allow_ensemble)
    out = np.asarray(V.apply(np.asarray(diff.difference, float).ravel()),
                     float).reshape(ny, nx)
    out[~valid.reshape(ny, nx)] = np.nan
    return out


def background_whitening_check(image, background_mask, *, max_lag=4, min_pairs=32):
    """Unclipped moments and lag correlations on a supplied background mask.

    This single-realization diagnostic never constructs a covariance operator
    or changes the frozen whitening. Source masking is external to this function;
    only nonfinite image values are excluded. The white-noise reference errors
    are indicative, not a multiple-testing calibration or an operator certificate.

    Paper
    -----
    Beyond Secs. 2-6: an empirical check on one realization of the delivered background (the
      adjacent-pixel correlation quoted in the paper's Roman demonstration, Sec. 7.2
      (sec:roman-example)); the paper's assessment of the whitening is Sec. 6.2
      (`whitening_check`).
    """
    image = np.asarray(image, dtype=float)
    mask = np.asarray(background_mask, dtype=bool)
    if image.ndim != 2 or mask.shape != image.shape:
        raise ValueError('image and background_mask must have the same 2D shape')
    for name, value, minimum in (('max_lag', max_lag, 1), ('min_pairs', min_pairs, 2)):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer)) or value < minimum):
            raise ValueError(f'{name} must be an integer >= {minimum}')
    selected = mask & np.isfinite(image)
    values = image[selected]
    n = int(values.size)
    record = dict(method='empirical-background-pixels', operator_certificate=False,
                  status='measured' if n >= 2 else 'insufficient-background-pixels',
                  n_pixels=n, nonfinite_excluded=int(mask.sum()) - n,
                  value_clipping=False, mean=None, variance=None, std=None,
                  white_variance_reference_error=None, lag_correlations=[],
                  max_abs_lag_correlation=None)
    if n < 2:
        return record
    variance = float(np.var(values, ddof=1))
    record.update(mean=float(values.mean()), variance=variance, std=float(np.sqrt(variance)),
                  white_variance_reference_error=float(np.sqrt(2. / (n - 1))))
    ny, nx = image.shape
    for dy in range(min(max_lag, ny - 1) + 1):
        for dx in range(-min(max_lag, nx - 1), min(max_lag, nx - 1) + 1):
            if dy == 0 and dx <= 0:
                continue
            x0, x1 = max(0, -dx), min(nx, nx - dx)
            left = (slice(0, ny - dy), slice(x0, x1))
            right = (slice(dy, ny), slice(x0 + dx, x1 + dx))
            pairs = selected[left] & selected[right]
            count = int(pairs.sum())
            covariance = correlation = None
            if count >= min_pairs:
                a, b = image[left][pairs], image[right][pairs]
                a, b = a - a.mean(), b - b.mean()
                cross = float(a @ b)
                norm = float(np.sqrt((a @ a) * (b @ b)))
                covariance = cross / (count - 1)
                correlation = cross / norm if norm > 0 else None
            record['lag_correlations'].append(dict(
                offset_yx=[dy, dx], n_pairs=count, covariance=covariance,
                correlation=correlation,
                white_correlation_reference_error=(float(1. / np.sqrt(count)) if count else None)))
    correlations = [abs(r['correlation']) for r in record['lag_correlations']
                    if r['correlation'] is not None]
    record['max_abs_lag_correlation'] = max(correlations, default=None)
    return record


def whitening_residual(diff: DifferenceResult, transform, pixels,
                       covariance=SCENE_INDEPENDENT, tol=1e-3, maxiter=1500):
    r"""The paper's check of the adopted whitening (Sec. 6.2, Eq.
    "wc-whitening-error"): the scene-independent covariance of the
    delivered difference image against the identity.  At each selected
    pixel q the column
    script-E e_q = V-bullet [C (V-bullet^H e_q)] - e_q of the covariance
    residual matrix, evaluated with the ORIGINAL scene-independent
    covariance action of Sec. 5.4 (never the truncated or corrected
    local kernels), the adjoint of Eq. "adopted-whitening-adjoint" and
    the action of Eq. "adopted-whitening-action": actions W5, W1, W3 of
    Table 1 on a reference-only product, W6, W2, W4 on a joint member
    (C_J, Eq. "joint-background-covariance").  Its q-th entry is the
    departure of that pixel's variance from unity; the other entries
    are its residual covariances with the remaining pixels.  Exact
    whitening would make the vector zero.  Each column is one
    covariance action of the model (its convergence policy applies).

    diff      : the difference product (its scene-independent
                covariance C is the target: reference-only Eq.
                "practical-background-covariance", joint member C_J).
    transform : the frozen `WhiteningTransform` (or any apply/adjoint
                pair) under test.
    pixels    : the selected pixels q (the paper's subset of pixels
                across the frame; not the probes of Eq. "sampled-kernel")
                as (row, col) pairs, or flat indices -- sample window
                interiors as well as seams, masked gaps and frame edges,
                where the approximation can be less accurate
                (`whitening_check` draws such a sample).
    covariance : 'scene-independent': the check concerns only the scene-independent
                covariance (Sec. 6.2).
    tol, maxiter : the exact covariance action's controls
                (`undula.photometry.get_covariance`).

    Returns a dict with ``residual`` ((n_pixels, ny, nx) the full
    residual images, NaN on masked pixels), ``variance_departure``
    ((n_pixels,) the q-th entries E_qq), ``max_offdiagonal`` and
    ``rms_offdiagonal`` ((n_pixels,) over the other valid pixels) and
    ``pixels`` (the selected (row, col) pixels q).

    Paper
    -----
    Sec. 6.2 (sec:local-checks), Assessing Whitening Accuracy.
      diff        the product whose \mathcal C_{\oslash} is the target
                  Eq. 62 (eq:practical-background-covariance),
                  Eq. 104 (eq:joint-background-covariance)
      transform   \mathcal V^\bullet_{\oslash} (W3 / W4) and its adjoint (W5 / W6)
                  Eqs. 142 (eq:adopted-whitening-action), 145 (eq:adopted-whitening-adjoint)
      pixels      the selected pixels q                           Sec. 6.2
      covariance  the original action of \mathcal C_{\oslash} (W1 / W2), never the local
                  kernels     Eqs. 129 (eq:matrix-free-background-action),
                              130 (eq:joint-matrix-free-covariance-action)
      returns     the columns (\mathscr E_{\oslash})_{pq} at the pixels q, their entries
                  (\mathscr E_{\oslash})_{qq} (``variance_departure``) and the off-diagonal
                  max / rms                                       Eq. 157 (eq:wc-whitening-error)
    Formula, Eq. 157:  (\mathscr E_{\oslash})_{pq}:=(\mathcal V^\bullet_{\oslash})_p{}^\ell
      (\mathcal C_{\oslash})_{\ell m}\bigl[(\mathcal V^\bullet_{\oslash})_q{}^m\bigr]^*
      -\delta_{pq}
    """
    valid = _valid_mask(diff)
    xp = diff.model.xp
    ny, nx = diff.shape
    nsamp = diff.science_operator.nsamp
    cov = _scene_independent_covariance(diff, covariance, tol, maxiter,
                                        "whitening_residual")
    pix = []
    for p in pixels:
        if np.ndim(p) == 0:
            flat = int(p)
            pix.append((flat // nx, flat % nx))
        else:
            pix.append((int(p[0]), int(p[1])))
    res = np.empty((len(pix), ny, nx))
    dep = np.empty(len(pix))
    mx = np.empty(len(pix))
    rms = np.empty(len(pix))
    apply_many = (getattr(cov, "apply_many", None)
                  if _covariance_batch() else None)
    for k0 in range(0, len(pix), 4):         # the columns in batches of 4
        chunk = pix[k0:k0 + 4]
        E, Y = [], []
        for (py, px) in chunk:
            flat = py * nx + px
            if not valid[flat]:
                raise ValueError(f"pixel q = ({py}, {px}) is masked")
            e = np.zeros(nsamp)
            e[flat] = 1.0
            E.append(e)
            Y.append(np.asarray(transform.adjoint(e), float))   # V^H e_q
        Y = np.stack(Y)
        if apply_many is not None:
            cov_cols = np.asarray(_to_host(apply_many(
                xp.asarray(Y.astype(complex))))).real.astype(float)
        else:
            cov_cols = np.stack([np.asarray(_to_host(cov.apply(
                xp.asarray(y.astype(complex))))).real.astype(float)
                for y in Y])                                   # C V^H e_q
        for j, (py, px) in enumerate(chunk):
            k = k0 + j
            flat = py * nx + px
            col = np.asarray(transform.apply(cov_cols[j].ravel()), float).ravel()
            rvec = (col - E[j]) * valid                        # V C V^H e_q - e_q
            dep[k] = rvec[flat]
            others = valid.copy()
            others[flat] = False
            off = rvec[others]
            mx[k] = float(np.abs(off).max()) if off.size else 0.0
            rms[k] = float(np.sqrt(np.mean(off ** 2))) if off.size else 0.0
            img = rvec.reshape(ny, nx).copy()
            img[~valid.reshape(ny, nx)] = np.nan
            res[k] = img
    return dict(residual=res, variance_departure=dep, max_offdiagonal=mx,
                rms_offdiagonal=rms, pixels=pix)


#: the pixel classes of `whitening_check`, in the order they are listed
CHECK_CLASSES = ("transient", "window-interior", "seam", "mask-edge",
                 "frame-edge")


def _spread(items, n, endpoint=True):
    """``n`` items spread evenly over the list (deterministic)."""
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return list(items)
    if endpoint:
        idx = np.round(np.linspace(0, len(items) - 1, n)).astype(int)
    else:
        idx = (np.arange(n) * len(items)) // n
    return [items[k] for k in dict.fromkeys(idx.tolist())]


def _spread_first(items, n, endpoint=True):
    """The order in which a check class takes its candidates: ``n`` of
    them spread evenly over the list (`_spread`) first, then the rest in
    list order."""
    first = _spread(items, n, endpoint)
    chosen = set(first)
    return first + [it for it in items if it not in chosen]


#: the points of an interior box a window-interior check pixel is taken
#: nearest to, in order ((row, col) in quarters of the box; the box centre,
#: the default probe pixel, is left out)
_BOX_QUARTERS = ((1, 3), (3, 1), (1, 1), (3, 3))


def _check_pixels(diff, kernels, x_adopted=None, n_per_class=3):
    """The deterministic pixel sample of `whitening_check`: [(row, col)],
    their classes (`CHECK_CLASSES`), and for every class that holds fewer
    pixels than asked a record {class: dict(asked, n, reason)}.

    The classes are filled in the order of `CHECK_CLASSES`, and a pixel
    already in the sample is skipped, so it is kept under the first class
    it belongs to.  Each class takes its candidates in a fixed order --
    ``n_per_class`` spread over the class first, then the rest -- until it
    holds ``n_per_class`` pixels or no free valid pixel of the class is
    left.  Mask and frame edges take their valid pixels.
    Window interiors take the free valid box pixel nearest a quarter
    point of a window's interior box (the first quarter point of every
    window, unclipped windows first, then the other quarter points in
    turn), seams the free valid pixel within 2 px of the centre of an
    overlap of neighbouring windows; both then pass over their candidates
    again, each pass taking the next such pixel of every candidate, until
    the class is full or a pass takes none.  So a window-interior or seam
    shortfall means that no valid pixel of the interior boxes, or within
    2 px of a seam centre, is left outside the sample.  The transient
    class holds one pixel per adopted position."""
    valid = _valid_mask(diff)
    ny, nx = diff.shape
    Vimg = valid.reshape(ny, nx)
    tiling = kernels.tiling
    n = int(n_per_class)
    pixels, classes, shortfall = [], [], {}
    taken = np.zeros((ny, nx), bool)

    def add(cls, p):
        p = (int(p[0]), int(p[1]))
        pixels.append(p)
        classes.append(cls)
        taken[p] = True

    def fill(cls, cands, near=None):
        """Take up to n pixels for one class, skipping pixels already in
        the sample.  Without ``near`` a candidate is itself the pixel,
        taken when free and valid (one pass).  With ``near``, ``near(c)``
        maps a candidate to the nearest free valid pixel of its region, or
        None, and the candidates are passed over again, each pass taking
        the next such pixel of every candidate, until n are taken or a pass
        takes none (no free valid pixel left in any region)."""
        got, more = 0, True
        while more and got < n:
            more = False
            for c in cands:
                if got >= n:
                    break
                p = (c if Vimg[c] and not taken[c] else None) if near is None else near(c)
                if p is not None:
                    add(cls, p)
                    got += 1
                    more = near is not None
        return got

    if x_adopted is not None and valid.any():
        # the transient: the valid detector pixel whose plane position
        # (science geometry) is nearest the adopted plane position
        pos = np.asarray(diff.science_operator.geometry.positions, float)
        xs = np.atleast_2d(np.asarray(x_adopted, float))
        for xa in xs:
            d2 = np.where(valid, ((pos - xa) ** 2).sum(axis=1), np.inf)
            j = int(np.argmin(d2))
            if not taken[j // nx, j % nx]:
                add("transient", (j // nx, j % nx))
        got = classes.count("transient")
        if got < len(xs):
            shortfall["transient"] = dict(
                asked=len(xs), n=got, reason=f"the {len(xs)} adopted positions "
                f"share {got} nearest valid pixel(s)")
    # window interiors: unclipped windows first, spread over the tiling,
    # then the other windows; per window the valid box pixel nearest the
    # quarter point (1/4, 3/4) of the interior box, then the other quarters;
    # further passes take the next free box pixel nearest each point
    full = [i for i in range(len(tiling))
            if tuple(tiling.sizes[i]) == (tiling.window, tiling.window)]
    rest = [i for i in range(len(tiling)) if i not in full]
    order = _spread_first(full + rest if len(full) < n else full, n)
    order += [i for i in range(len(tiling)) if i not in set(order)]
    targets = []
    for qr, qc in _BOX_QUARTERS:
        for i in order:
            r_lo, r_hi, c_lo, c_hi = tiling.box(i)
            hb, wb = r_hi - r_lo + 1, c_hi - c_lo + 1
            targets.append((r_lo + (qr * hb) // 4, c_lo + (qc * wb) // 4,
                            r_lo, r_hi, c_lo, c_hi))
    got = fill("window-interior", targets,
               lambda t: _nearest_valid(Vimg & ~taken, *t))
    if got < n:
        shortfall["window-interior"] = dict(
            asked=n, n=got, reason=f"the interior boxes of the {len(tiling)} "
            "window(s) hold no further valid pixel that is not already in "
            "the sample")
    # seams: the centre of the overlap of neighbouring windows; each pass
    # takes, seam after seam, the next free valid pixel within 2 px of it
    rows0 = sorted(set(tiling.origins[:, 0].tolist()))
    cols0 = sorted(set(tiling.origins[:, 1].tolist()))
    w = tiling.window
    seams = []
    for r0 in rows0:
        rc = (r0 + min(r0 + w, ny) - 1) // 2
        for c0, c1 in zip(cols0[:-1], cols0[1:]):
            seams.append((rc, (c1 + min(c0 + w, nx) - 1) // 2))
    for c0 in cols0:
        cc = (c0 + min(c0 + w, nx) - 1) // 2
        for r0, r1 in zip(rows0[:-1], rows0[1:]):
            seams.append(((r1 + min(r0 + w, ny) - 1) // 2, cc))
    got = fill("seam", _spread_first(seams, n),
               lambda s: _nearest_valid(Vimg & ~taken, s[0], s[1],
                                        max(s[0] - 2, 0), min(s[0] + 2, ny - 1),
                                        max(s[1] - 2, 0), min(s[1] + 2, nx - 1)))
    if got < n:
        shortfall["seam"] = dict(
            asked=n, n=got, reason=("the tiling has one window along each axis, "
                                    "so no seam" if not seams else
                                    f"the {len(seams)} seam(s) have no further "
                                    "valid pixel within 2 px of their centre "
                                    "that is not already in the sample"))
    # mask edges: valid pixels with a masked 4-neighbour inside the frame
    pad = np.pad(~Vimg, 1, constant_values=False)
    edge = Vimg & (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:])
    cands = [(int(r), int(c)) for r, c in np.argwhere(edge)]
    got = fill("mask-edge", _spread_first(cands, n))
    if got < n:
        shortfall["mask-edge"] = dict(
            asked=n, n=got, reason=("no valid pixel borders a masked one inside "
                                    "the frame" if not cands else
                                    f"the frame has {len(cands)} mask-edge "
                                    "pixel(s), the others already in the sample"))
    # frame edges: valid perimeter pixels, spread around the border
    per = ([(0, c) for c in range(nx)] + [(r, nx - 1) for r in range(1, ny)]
           + [(ny - 1, c) for c in range(nx - 2, -1, -1)]
           + [(r, 0) for r in range(ny - 2, 0, -1)])
    cands = [q for q in dict.fromkeys(per) if Vimg[q]]
    got = fill("frame-edge", _spread_first(cands, n, endpoint=False))
    if got < n:
        shortfall["frame-edge"] = dict(
            asked=n, n=got, reason=("no valid pixel on the frame border"
                                    if not cands else
                                    f"the frame border has {len(cands)} valid "
                                    "pixel(s), the others already in the sample"))
    return pixels, classes, shortfall


def whitening_check(diff: DifferenceResult, transform, kernels: WindowKernels = None, *,
                    x_adopted=None, n_per_class=3, tol=1e-3, maxiter=1500, **kwargs):
    r"""The Sec. 6.2 check of the adopted whitening (Eq.
    "wc-whitening-error") at a deterministic pixel sample, as the
    workflow runs it: `whitening_residual` at
    ``n_per_class`` pixels of each class -- window interiors (the valid
    pixels nearest the quarter points of the windows' interior boxes,
    unclipped windows first), seams (valid pixels within 2 px of the
    centres of the overlaps of neighbouring windows, the seams in turn),
    mask edges (valid pixels next to a masked one), frame edges (valid
    perimeter pixels spread around the border) -- and, when ``x_adopted``
    (one plane position, or one per row) is given, the transient pixel:
    the valid detector pixel whose plane position under the science
    geometry is nearest it.  A pixel belonging to two classes is kept
    once, under the first of `CHECK_CLASSES`, and the later class takes
    its next candidate instead, so every class holds ``n_per_class``
    pixels when the frame has them; a class that runs out
    (a frame without masks has no mask edge, a one-window tiling no seam)
    is listed with the reason in ``summary['shortfall']`` and logged.  One
    covariance action of the model per pixel (its convergence policy
    applies).

    Returns a dict: ``pixels`` [(row, col)], ``classes`` (one label per
    pixel), ``variance_departure``, ``max_offdiagonal``,
    ``rms_offdiagonal`` (per pixel, as `whitening_residual`),
    ``residual`` (the residual images), and ``summary``: per class and
    overall the pixel count, max |variance departure|, max off-diagonal
    and the pooled RMS off-diagonal, the pixels asked per class
    (``asked``) and the shortfalls, plus the controls and the solve record
    (count, convergence, worst true residual) of the actions.

    Paper
    -----
    Sec. 6.2 (sec:local-checks), Assessing Whitening Accuracy.
      transform   \mathcal V^\bullet_{\oslash} and its adjoint
                  Eqs. 142 (eq:adopted-whitening-action), 145 (eq:adopted-whitening-adjoint)
      x_adopted   the adopted transient position \check{\bm{x}}_{\star,b}
                                                          Eq. 15 (eq:joint-adopted-template)
      returns     the columns of \mathscr E_{\oslash} at the sampled pixels q and their
                  per-class summary                               Eq. 157 (eq:wc-whitening-error)
    Beyond the paper: the fixed pixel sample (the classes of CHECK_CLASSES, ``n_per_class``
      each) and its summary; Sec. 6.2 says only "we select a subset of pixels q
      across the image frame".
    """
    if "local_covariance" in kwargs:
        raise TypeError(
            "whitening_check(..., local_covariance=...) was renamed to "
            "whitening_check(diff, transform, kernels, ...)"
        )
    if kwargs:
        bad = next(iter(kwargs))
        raise TypeError(
            f"whitening_check() got an unexpected keyword argument {bad!r}"
        )
    if kernels is None:
        raise TypeError(
            "whitening_check() missing 1 required positional argument: 'kernels'"
        )
    pixels, classes, shortfall = _check_pixels(diff, kernels, x_adopted, n_per_class)
    if shortfall:
        logger.info("whitening check: fewer pixels than asked -- %s",
                    "; ".join(f"{c}: {v['n']} of {v['asked']} ({v['reason']})"
                              for c, v in shortfall.items()))
    records = getattr(diff.model, "solve_records", None)
    n0 = len(records) if records is not None else 0
    res = whitening_residual(diff, transform, pixels, tol=tol,
                             maxiter=maxiter)
    dep = np.asarray(res["variance_departure"], float)
    mx = np.asarray(res["max_offdiagonal"], float)
    rms = np.asarray(res["rms_offdiagonal"], float)
    cls = np.asarray(classes, dtype=object)

    def stats(sel):
        if not sel.any():
            return dict(n=0, max_abs_variance_departure=None,
                        max_offdiagonal=None, rms_offdiagonal=None)
        return dict(n=int(sel.sum()),
                    max_abs_variance_departure=float(np.abs(dep[sel]).max()),
                    max_offdiagonal=float(mx[sel].max()),
                    rms_offdiagonal=float(np.sqrt(np.mean(rms[sel] ** 2))))

    n_transient = (0 if x_adopted is None
                   else len(np.atleast_2d(np.asarray(x_adopted, float))))
    asked = {c: (n_transient if c == "transient" else int(n_per_class))
             for c in CHECK_CLASSES}
    summary = dict(stats(np.ones(len(pixels), bool)),
                   classes={c: stats(cls == c) for c in CHECK_CLASSES
                            if (cls == c).any()},
                   n_per_class=int(n_per_class), asked=asked,
                   shortfall={c: dict(v) for c, v in shortfall.items()},
                   tol=float(tol), maxiter=int(maxiter),
                   covariance_actions=len(pixels))
    if records is not None:
        new = records[n0:]
        tr = [float(getattr(r, "true_residual", np.nan)) for r in new]
        summary["solves"] = dict(
            n=len(new), converged=bool(all(getattr(r, "converged", True)
                                           for r in new)),
            worst_true_residual=(float(np.nanmax(tr)) if tr and
                                 np.isfinite(tr).any() else None))
    return dict(pixels=res["pixels"], classes=classes,
                variance_departure=dep, max_offdiagonal=mx,
                rms_offdiagonal=rms, residual=res["residual"],
                summary=summary)


# ----------------------------------------------------------------------------
# removed names: no object remains; looking one up raises AttributeError
# with a pointer to its replacement

_REMOVED = {
    "matched_filter_weight": "the paper's photometric weight is "
                             "undula.photometry.support_weight (Sec. 5.6)",
    "weight_certificate": "check the exact flux variance with the Monte "
                          "Carlo flux variance (NoiseEnsemble.flux_variance)",
    "measure_local_covariance": "the ensemble-measured covariance is a validation helper, "
                         "an internal test helper (ensemble_covariance.py)",
}


# module renamed from undula.local_stationary_whitening; the exact
# products live in undula.exact_whitening

_MOVED_TO_EXACT = ("WhitenedFrame", "WhitenedStamp", "whitened_frame", "whitened_stamp")

_RENAMED = {
    "whitened_image": "delivered_difference",
    "LocalCovariance": "WindowKernels",
    "probe_local_covariance": "sample_window_kernels",
}


def __getattr__(name):
    if name in _REMOVED:
        raise AttributeError(f"undula.whitening.{name} (formerly "
                             f"undula.local_stationary_whitening.{name}) was removed: "
                             f"{_REMOVED[name]}")
    if name in _MOVED_TO_EXACT:
        raise AttributeError(f"undula.whitening.{name} is the exact whitening, which moved to "
                             f"undula.exact_whitening.{name}")
    if name in _RENAMED:
        raise AttributeError(
            f"undula.whitening.{name} was renamed to undula.whitening.{_RENAMED[name]}"
        )
    raise AttributeError(f"module 'undula.whitening' has no attribute {name!r}")
