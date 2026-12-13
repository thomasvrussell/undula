"""Matrix-free response operators A, A^H and their exact diagonals.

One `ResponseOperator` realizes the response map of one exposure
(paper Sec. 5.1, Eqs. "static-centered-transfer" /
"static-transfer-compression"; the science B and transient B-ring maps
use the same class): forward
    (A coeff)[i] = sum_r z_i^r sum_k (calW_r band coeff)[k]
                   e^{+2 pi i nu_k . x_i}
(r_{W,a} = 1, z = 1 on the rank-1 path: a constant transfer on an affine
geometry with no distinct receiving area; see 'Which profile factor'
below) via one type-2 NUFFT per
expansion term (Eq. "static-forward-nufft-action"; Table 1 action R1,
R3 on a science exposure), and its exact adjoint via type-1 NUFFTs
(Eq. "static-adjoint-nufft-action"; action R2, R4 on a science
exposure; the Sigma~^{-1} weighting of Eq. "static-matrix-free-action"
is a separate pixel-space step).
Attributes follow the paper: ``Ws`` holds the SVD basis grids calW^(a)_r
(the paper's SCRIPT W of Eq. "static-transfer-compression"; the plain
W_{i alpha} is the uncompressed centered transfer) and ``Z`` the
interpolated coefficients z_i^r.

Which profile factor: a constant transfer on an AFFINE geometry with no
distinct receiving-area divisor keeps the rank-1 path, W = func(J^T nu)
on one grid, bit for bit (the exact transport reduces to it there); every
other case -- explicit receiving angular areas, a model-based varying
transfer (stamp grid: the ePSF interpolated at each sample's source
position), or any transfer on a non-affine geometry -- is evaluated by the
exact transport of ``undula.response`` at the build nodes and compressed
by the paper's SVD (Eq. "static-transfer-compression"), with its rank,
truncation and interpolation-error estimate in ``transfer_record``.  A
func-only transfer on a non-affine geometry raises.  The transfer is first
made consistent with the geometry's WCS type (``response.consistent_transfer``:
the declared PSF origin is placed when the types agree, the two numbers
are required when they differ, and a
missing one raises; the record is ``gauge_record``), and a
transfer's band guards (out-of-band power beyond nu_c, plus the stamp
oversampling condition for arrays, on every fiducial of a grid) are
logged and recorded.  The NUFFT accuracy, which Sections 2-6 do not fix, is
recorded (``nufft_accuracy``) and checked against the response's own
approximation budget: a NUFFT looser than the transfer's SVD tolerance
(the tolerance of Eq. "static-transfer-compression", default 1e-4) would
dominate the paper's approximation of the response, and warns.  Per-pixel
GLS weights w~_i -- the diagonal of
Sigma~^{-1} (the diagonal specialization of the scene-independent
covariance of Eq. "gls-normal-equation", which weights the fit), zero on
masked pixels (from `undula.noise.DiagonalNoise`) -- enter only
the weighted adjoint and the Gram diagonal; the forward model is
weight-free, exactly as in the paper's normal equations
H = A^H Sigma~^{-1} A (Eq. "gls-normal-equation").

`NormalOperator` assembles the weighted normal operator of a reference
set: H coeff = sum_a A_a^H Sigma~^{-1} A_a coeff (Eq. "gls-normal-equation",
action Eq. "static-matrix-free-action", Table 1 action S1), its
right-hand side rho = sum_a A_a^H Sigma~^{-1} R_a (Eq. "matfree-rhs"),
computed once for all refinement rounds, and the exact
operator diagonal used for both the Jacobi preconditioner diag(H_lambda)
(Sec. 5.3) and the relative-ridge convention
lambda = ridge x mean(diag over the band).

The trial coefficient grid passed to every apply/adjoint is called
``coeff`` (``coeffs`` in the batched variants): it is the paper's trial
vector h^alpha of Eq. "static-matrix-free-action".  (The paper's
C_{p alpha}, the residual static-scene response VB(I - P) of Eq.
"gls-residual-operator", is a different object: it is never formed --
``SceneModel.residual_filter`` in ``undula.reference`` applies its
(delta - P) factor and a rendering by this class supplies B.)
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from contextlib import nullcontext

import numpy as np

from .geometry import ExposureGeometry
from .modes import ModeSet
from .nufft import FinufftNufft2D, make_nufft
from .response import (
    VaryingTransfer,
    _function_band_checks,
    _numpy_uses_openblas,
    consistent_transfer,
)

logger = logging.getLogger("undula.operators")

__all__ = ["NormalOperator", "ResponseOperator", "check_packed",
           "check_packed_global", "reset_packed_monitor",
           "real_structure_diagonal", "cpu_action_threads",
           "PACKED_INPUT_ASYMMETRY_LIMIT"]

#: The response's approximation tolerance when a transfer states none (a
#: plain callable): the default SVD tolerance of `undula.response`.
DEFAULT_RESPONSE_TOL = 1e-4

#: An input to a packed real-structure action may depart from the assumed
#: symmetry (a Hermitian coefficient grid, a real pixel vector) by at most
#: this relative amount: beyond it the projection the packed route applies
#: would alter the result enough that `check_packed` refuses the run.
PACKED_INPUT_ASYMMETRY_LIMIT = 1e-3

_PACKED_KERNELS = {}

#: The cross-operator packed-input monitor: one running maximum of the
#: SQUARED asymmetry per CUDA device, and one on the host for the numpy
#: backend, folded into by every packed watch call, so operators built
#: ad hoc -- outside the checked operator set of `check_packed`, e.g.
#: the point-source probe operators of
#: `SceneModel.point_source_residual` or a diagnostic's rebuilt science
#: operator -- are still guarded.  A workflow run clears it at its start
#: (`reset_packed_monitor`) and checks it with `check_packed_global`.
#: Host threads update the shared maximum under the lock. On a GPU,
#: updates on two private streams could still drop one of the two
#: values. The per-operator maxima are checked by `check_packed`.
_PACKED_GLOBAL = {}
_PACKED_GLOBAL_LOCK = threading.Lock()


def _packed_global(xp):
    """The cross-operator monitor's running maximum (squared) on the
    current device -- on the host for the numpy backend -- created on
    first use."""
    dev = "host" if xp is np else int(xp.cuda.runtime.getDevice())
    with _PACKED_GLOBAL_LOCK:
        g = _PACKED_GLOBAL.get(dev)
        if g is None:
            g = _PACKED_GLOBAL[dev] = xp.zeros((), dtype=xp.float64)
    return g


def _monitor_value(acc):
    """A running maximum of the packed-input monitor (a 0-d array) as a
    float.  A device array is read on its own device: this is the
    monitor's only host synchronization."""
    if isinstance(acc, np.ndarray):
        return float(acc)
    with acc.device:
        return float(acc.get())


def reset_packed_monitor():
    """Clear the cross-operator packed-input monitor; a workflow run
    calls this at its start so the global verdict covers only that
    run.  No host synchronization: the per-device accumulators are
    simply dropped (device work already enqueued keeps its arrays
    alive)."""
    with _PACKED_GLOBAL_LOCK:
        _PACKED_GLOBAL.clear()


def check_packed_global(where="workflow"):
    """The verdict of the cross-operator monitor over EVERY packed
    application in the process, including operators no operator list
    reaches.  Returns the worst input asymmetry seen (None when no
    packed call ran) and raises past `PACKED_INPUT_ASYMMETRY_LIMIT` in
    the style of `check_packed`.  Reading the device-side maximum of
    each touched device is its only host synchronization."""
    with _PACKED_GLOBAL_LOCK:
        items = list(_PACKED_GLOBAL.items())
    worst = None
    for _, arr in items:
        val = _monitor_value(arr)        # each accumulator on its own device
        worst = val if worst is None else max(worst, val)
    if worst is None:
        return None
    worst = float(np.sqrt(worst))
    if worst > PACKED_INPUT_ASYMMETRY_LIMIT:
        raise RuntimeError(
            f"packed real-structure monitor ({where}): a response "
            f"operator outside the checked set received an input "
            f"departing from the real-scene symmetry by {worst:.3e} > "
            f"{PACKED_INPUT_ASYMMETRY_LIMIT:.0e}; rerun with "
            "packed_transforms=False")
    return worst


def _packed_kernels(cp):
    """The fused elementwise kernels of the packed route, compiled once
    per process.  `pack` reads the Hermitian part of the coefficient
    grid and packs two real rank terms per complex transform; `post`
    contracts the transform pair with the real coefficient fields;
    `pre` spreads real strengths onto one complex transform per pair;
    `unpack` separates the pair by the k -> -k Hermitian symmetry.  The
    two `asym_*` kernels are the sync-free input monitor: per-element
    squared deviations from the assumed symmetry, reduced per input by
    `ResponseOperator._packed_watch`."""
    if _PACKED_KERNELS:
        return _PACKED_KERNELS
    _PACKED_KERNELS["pack"] = cp.ElementwiseKernel(
        "raw complex128 W, raw complex128 h, int32 R, int32 P, int32 n",
        "complex128 C",
        "int m = i / (P * n); int r = i % (P * n); int p = r / n;"
        " int k = r % n; int a = 2 * p;"
        " complex<double> x = h[m * n + k];"
        " x = 0.5 * (x + conj(h[m * n + (n - 1 - k)]));"
        " complex<double> v = W[a * n + k] * x;"
        " if (a + 1 < R) v += complex<double>(0, 1) * W[(a + 1) * n + k] * x;"
        " C = v;",
        "undula_packed_pack")
    _PACKED_KERNELS["post"] = cp.ElementwiseKernel(
        "raw float64 Z, raw complex128 V, int32 R, int32 P, int32 N",
        "complex128 y",
        "int m = i / N; int j = i % N; double acc = 0;"
        " for (int p = 0; p < P; p++) {"
        "   complex<double> v = V[(m * P + p) * N + j]; int a = 2 * p;"
        "   acc += Z[j * R + a] * v.real();"
        "   if (a + 1 < R) acc += Z[j * R + a + 1] * v.imag();"
        " }"
        " y = complex<double>(acc, 0.0);",
        "undula_packed_post")
    _PACKED_KERNELS["pre"] = cp.ElementwiseKernel(
        "raw float64 Z, raw float64 y, int32 R, int32 P, int32 N",
        "complex128 S",
        "int m = i / (P * N); int r = i % (P * N); int p = r / N;"
        " int j = r % N; int a = 2 * p;"
        " double yy = y[m * N + j];"
        " S = complex<double>(Z[j * R + a] * yy,"
        "                     (a + 1 < R) ? Z[j * R + a + 1] * yy : 0.0);",
        "undula_packed_pre")
    _PACKED_KERNELS["unpack"] = cp.ElementwiseKernel(
        "raw complex128 W, raw complex128 G, int32 R, int32 P, int32 n",
        "complex128 out",
        "int m = i / n; int k = i % n; int kf = n - 1 - k;"
        " complex<double> acc = 0;"
        " for (int p = 0; p < P; p++) {"
        "   complex<double> g = G[(m * P + p) * n + k];"
        "   complex<double> gf = conj(G[(m * P + p) * n + kf]); int a = 2 * p;"
        "   acc += conj(W[a * n + k]) * (0.5 * (g + gf));"
        "   if (a + 1 < R)"
        "     acc += conj(W[(a + 1) * n + k]) *"
        "            ((g - gf) * complex<double>(0, -0.5));"
        " }"
        " out = acc;",
        "undula_packed_unpack")
    _PACKED_KERNELS["asym_mode"] = cp.ElementwiseKernel(
        "raw complex128 X, int32 n, int64 nt", "raw float64 buf",
        "int m = i / n; int k = i % n;"
        " complex<double> d = X[m * n + k] - conj(X[m * n + (n - 1 - k)]);"
        " complex<double> x = X[m * n + k];"
        " buf[i] = d.real() * d.real() + d.imag() * d.imag();"
        " buf[nt + i] = x.real() * x.real() + x.imag() * x.imag();",
        "undula_packed_asym_mode")
    _PACKED_KERNELS["asym_pix"] = cp.ElementwiseKernel(
        "raw complex128 Y, int64 nt", "raw float64 buf",
        "complex<double> y = Y[i];"
        " buf[i] = y.imag() * y.imag();"
        " buf[nt + i] = y.real() * y.real();",
        "undula_packed_asym_pix")
    return _PACKED_KERNELS


def _packed_host_pairs(Wh, Zr):
    """The arrays of the packed route on the numpy backend.

    Where the kernels of `_packed_kernels` combine two real rank terms
    at every call, the host folds each pair into one complex array once:

        Wpair[p]  = W_{2p} + i W_{2p+1}        (P, side, side)
        ZTpair[p] = z^{2p} + i z^{2p+1}        (P, Nsamp)

    with P = (R + 1) // 2; the last pair of an odd rank holds its one
    term.  An action then costs one product per pair, the same count as
    the general route pays per rank term.  The conjugates are kept as
    well: the forward contracts with conj(ZTpair), the adjoint with
    conj(Wpair), and forming them at every call would cost a pass over
    the basis each time.

    Wh : (R, side, side) the Hermitian mode basis of `_prepare_packed`.
    Zr : (Nsamp, R) the real coefficient fields.
    """
    full = Wh.shape[0] // 2                    # pairs holding two terms
    Wpair = Wh[::2].copy()
    Wpair[:full] += 1j * Wh[1::2]
    ZT = Zr.T
    ZTpair = ZT[::2].astype(np.complex128)
    ZTpair[:full] += 1j * ZT[1::2]
    return dict(Wpair=Wpair, Wpair_conj=np.conj(Wpair),
                ZTpair=ZTpair, ZTpair_conj=np.conj(ZTpair))


class _StreamScope:
    """Run one exposure's launches on its private CUDA stream, ordered
    against the caller's stream with device-side events only (no host
    sync): the private stream first waits for everything already
    enqueued by the caller, and on exit the caller's stream waits for
    the exposure's work.  Python enqueues the next exposure
    immediately, so operators holding distinct streams overlap on the
    GPU while every dataflow edge stays ordered."""

    def __init__(self, stream, xp):
        self.stream, self.xp = stream, xp

    def __enter__(self):
        cuda = self.xp.cuda
        self._caller = cuda.get_current_stream()
        ev = cuda.Event(block=False, disable_timing=True)
        ev.record(self._caller)
        self.stream.wait_event(ev)
        self.stream.__enter__()
        return self.stream

    def __exit__(self, *exc):
        cuda = self.xp.cuda
        ev = cuda.Event(block=False, disable_timing=True)
        ev.record(self.stream)
        self.stream.__exit__(*exc)
        self._caller.wait_event(ev)
        return False


def _stream_rhs(xp, action, batch):
    """Keep the working grids of at most two right-hand sides at a time."""
    out = None
    for start in range(0, len(batch), 2):
        rows = slice(start, start + 2)
        block = action(batch[rows])
        if out is None:
            out = xp.empty((len(batch), *block.shape[1:]), dtype=block.dtype)
        out[rows] = block
        del block
    return out


def _compiled_basis(basis, band):
    """A view of an already band-limited, read-only transport expansion."""
    if (type(basis) is not np.ndarray or basis.ndim != 2 or len(basis) < 2
            or basis.dtype != np.complex128 or basis.shape[1] != band.size
            or not basis.flags.c_contiguous):
        return None
    stack = basis.reshape(len(basis), *band.shape)
    outside = ~band
    if any(np.any(row[outside]) for row in stack):
        return None
    if stack.flags.writeable:
        # A disk cache or a user expansion can supply a mutable workspace.
        stack = stack.copy()
        stack.setflags(write=False)
    return stack


class ResponseOperator:
    r"""Matrix-free forward and adjoint response operator for one exposure.

    Maps retained sky Fourier modes to exposure pixels (``A_e`` or ``B``,
    Sec. 5.2) via NUFFT transforms of the exposure's transfer basis.

    Parameters
    ----------
    modes : ModeSet
        Retained Fourier mode grid of the tile.
    geometry : ExposureGeometry
        Exposure pixel positions, detector positions, and exact mapping.
    transfer : ConstantTransfer or VaryingTransfer
        Centered transfer representation.
    weights : array-like, shape (Nsamp,), optional
        Diagonal GLS weights ``diag(Sigma~^{-1})``. Zero suppresses weighted
        actions without declaring invalid receiver rows (set invalid rows via
        ``geometry.receiver_mask`` beforehand); defaults to unit weights on
        valid rows.
    xp : module, optional
        Array module (``numpy`` by default, or ``cupy``).
    backend, eps, nufft_m, nufft_sigma, upsampfac, plan_opts : optional
        NUFFT backend/accuracy controls (``upsampfac=None`` uses FINUFFT's
        default; ``plan_opts`` applies to cuFINUFFT on GPU).
    stream : cupy.cuda.Stream or None, optional
        Private CUDA stream binding cuFINUFFT launches inside a device-side
        event scope so operators on distinct streams overlap without host sync.
    real_structure : bool, default False
        Enable packed real-structure transforms on GPU or CPU FINUFFT when the
        transport field ``z_i^r`` spans a real subspace (lazily checked on
        first apply), pairing two rank terms per complex NUFFT. Forward maps
        Hermitian grids to real pixel vectors and adjoint maps real vectors to
        Hermitian grids to NUFFT accuracy; asymmetric inputs are projected and
        monitored without device sync (`packed_report`, `check_packed`,
        `check_packed_global`, `PACKED_INPUT_ASYMMETRY_LIMIT`). Inactive cases
        stay bit-for-bit on the general route (reason in
        ``transfer_record['packed']``).

    Paper
    -----
    Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
      modes        the retained modes \mathcal F_L   Eq. 9 (eq:modelist)
      geometry     \bm x_i = \Gamma_a(\bm u_i) and the map \Gamma_a
                   Eq. 1 (eq:detector-to-shared)
      transfer     the centered transfer function W_{i\alpha} of a reference exposure
                   (Eq. 108 (eq:static-centered-transfer)) or W_{\ell\alpha} of a
                   science exposure (Eq. 110 (eq:science-centered-transfer)); with the
                   transient's transfer, the response \mathring B_{\ell\alpha} of
                   Eq. 12 (eq:row)
      weights      the diagonal of \widetilde\Sigma^{-1} (reference exposure) or of
                   \widetilde\Xi^{-1} (science exposure of the joint fit), in the
                   diagonal form Sec. 5 (sec:computation) states for the implementation
                   Eq. 28 (eq:gls-normal-equation), Eq. 74 (eq:joint-deflated-precision)
      Ws, Z, rank  \mathcal W^{(a)}_{r\alpha}, z_i{}^r and r_{W,a} (one grid and no z on
                   the rank-1 affine path)   Eq. 109 (eq:static-transfer-compression),
                   Eq. 111 (eq:science-transfer-compression)
      apply        A_{j\beta}h^\beta, action R1 of Table 1 (tab:actions) (science: R3)
                   Eq. 112 (eq:static-forward-nufft-action), Eq. 114 (eq:science-render-nufft)
      adjoint      A_{i\alpha}^*y^i, action R2 (science: R4)
                   Eq. 113 (eq:static-adjoint-nufft-action),
                   Eq. 115 (eq:science-adjoint-nufft-action)
    Formula, Eq. 112 (eq:static-forward-nufft-action):
      A_{j\beta}h^\beta \simeq \sum_{r=1}^{r_{W,a}} z_j{}^r\,\mathsf N_{2,j}^{(a,r)},
      \mathsf N_{2,j}^{(a,r)} := \sum_\beta \mathcal W^{(a)}_{r\beta}h^\beta
                                 \exp(2\pi\mathrm i\,\bm\nu_\beta\cdot\bm x_j)
    Beyond the paper: ``eps`` and the NUFFT options (the tolerance, which
      Sec. 5.2 (sec:response-actions) does not fix, is recorded in
      ``nufft_accuracy`` and checked against the transfer's SVD tolerance);
      ``dtype`` (complex128 only);
      ``gauge_record``; ``transfer_record`` (the
      build diagnostics); ``stream`` (GPU scheduling); ``real_structure`` (the
      packed real-structure route).
    """

    def __init__(self, modes: ModeSet, geometry: ExposureGeometry, transfer,
                 weights=None, xp=None, backend="auto", eps=1e-9,
                 nufft_m=20, nufft_sigma=2.0, dtype="complex128",
                 upsampfac=None, plan_opts=None, stream=None,
                 real_structure=False):
        self.xp = np if xp is None else xp
        self.stream = stream
        if stream is not None:
            if self.xp is np:
                raise ValueError("stream= requires the cupy backend")
            if stream.device_id >= 0 and stream.device_id != self.xp.cuda.runtime.getDevice():
                raise ValueError("stream belongs to a different CuPy device")
        self.modes = modes
        self.geometry = geometry
        # Align PSF origin with WCS type: place the declared origin for
        # matching types, or require the offset; a missing offset raises.
        self.transfer_declared = transfer
        transfer, self.gauge_record = consistent_transfer(transfer, geometry)
        self.transfer = transfer
        self.nsamp = geometry.nsamp
        active = geometry.receiver_mask
        if np.dtype(dtype) != np.dtype('complex128'):
            raise ValueError('only complex128 double-precision response operators are supported')
        self.dtype = np.dtype('complex128')
        self._rdtype = np.float64
        self.nufft = make_nufft(modes.L, modes.kmax, geometry.positions,
                                xp=self.xp, backend=backend, eps=eps,
                                m=nufft_m, sigma=nufft_sigma, dtype=dtype,
                                upsampfac=upsampfac, plan_opts=plan_opts, stream=stream)
        self.nufft_accuracy = float(getattr(self.nufft, "accuracy", eps))
        self.transfer_record = dict(nufft_accuracy=self.nufft_accuracy,
                                    nufft_backend=type(self.nufft).__name__)
        # the NUFFT is part of the response operator: it must not be looser
        # than the tolerance the paper's own approximation of the response
        # (the SVD compression) is held to
        resp_tol = float(getattr(transfer, "tol", DEFAULT_RESPONSE_TOL))
        self.transfer_record["nufft_accuracy_limit"] = resp_tol
        if self.nufft_accuracy > resp_tol:
            logger.warning(
                "ResponseOperator: NUFFT accuracy %.1e (%s) is looser than the "
                "response's approximation tolerance %.0e (the SVD tolerance of Eq. "
                "'static-transfer-compression'): the NUFFT error then dominates the "
                "response; lower eps", self.nufft_accuracy, type(self.nufft).__name__,
                resp_tol)
        band = modes.band
        self._host_basis = None
        self._stack = None
        self._basis_lock = threading.RLock()
        exact = (not geometry.is_affine
                 or (callable(getattr(transfer, "uses_exact", None))
                     and transfer.uses_exact(geometry))
                 or geometry.has_geometric_solid_angle)
        if not np.any(active):
            self.Ws = [self.xp.zeros((modes.side, modes.side), dtype=self.dtype)]
            self.Z = None
            self.transfer_record.update(path="empty receiving rows", rank=1)
        elif isinstance(transfer, VaryingTransfer) and not exact:
            # Analytic func expansion on an affine geometry, where
            # func(x, nu @ J) is exact.
            # Preserve the shared numerical build mesh; only receiving
            # coefficient evaluations below are restricted by validity.
            pos = geometry.positions
            extent = ((pos[:, 0].min(), pos[:, 0].max()),
                      (pos[:, 1].min(), pos[:, 1].max()))
            basis, field = transfer.expand(
                modes.L, modes.freqs_flat, geometry.jacobian,
                band=band.ravel(), extent=extent)
            self.Ws = [self.xp.asarray(
                (np.asarray(b).reshape(modes.side, modes.side)
                 * band).astype(self.dtype))
                for b in basis]
            z = np.zeros((self.nsamp, len(self.Ws)), dtype=self.dtype)
            z[active] = field(geometry.positions[active])
            self.Z = self.xp.asarray(z)
            self.transfer_record.update(transfer.record_ or {})
        elif isinstance(transfer, VaryingTransfer) or exact:
            # Exact transport at the build nodes + the paper's SVD
            # compression; raises for a func-only transfer on a non-affine
            # geometry or with explicit receiving areas.
            # A locally affine coordinate map does not make the physical
            # receiving angular area equal its coordinate Jacobian.
            if not hasattr(transfer, "expansion"):
                raise ValueError(
                    "a plain transfer callable has no real-space ePSF, so it "
                    "cannot evaluate exact transport through a non-affine "
                    "map or an explicit geometric solid angle "
                    "(Eq. 'kernel-transport'); use "
                    "ConstantTransfer(func, epsf=...) or a stamp-based "
                    "transfer (undula.io.epsf_transfer).  A tile-centre "
                    "Jacobian is never used in its place")
            basis, field, rec = transfer.expansion(
                modes.L, modes.freqs_flat, geometry, band=band.ravel())
            if real_structure and isinstance(self.nufft, FinufftNufft2D):
                self._host_basis = _compiled_basis(basis, band)
            if self._host_basis is None:
                self.Ws = [self.xp.asarray(
                    (np.asarray(b).reshape(modes.side, modes.side)
                     * band).astype(self.dtype))
                    for b in basis]
            else:
                self._stack = self.xp.asarray(self._host_basis)
                self.Ws = list(self._stack)
            U = transfer.detector_positions(geometry)
            z = np.zeros((self.nsamp, len(self.Ws)), dtype=self.dtype)
            z[active] = field(U[active])
            self.Z = self.xp.asarray(z)
            self.transfer_record.update(rec)
        else:
            # constant transfer, affine geometry: the rank-1 path, bit for
            # bit: the exact transport |det J| P(J^T nu) / Omega_geo reduces to
            # P(J^T nu) here, since Omega_geo = |det J| (P is the transfer
            # before the divisor; response.py)
            nu_det = modes.freqs_flat @ geometry.jacobian
            if hasattr(transfer, "affine_transfer"):
                W = transfer.affine_transfer(nu_det, geometry)
            else:
                W = transfer(nu_det)
            W = np.asarray(W).reshape(modes.side, modes.side)
            self.Ws = [self.xp.asarray((W * band).astype(self.dtype))]
            self.Z = (None if np.all(active) else
                      self.xp.asarray(active[:, None].astype(self.dtype)))
            self.transfer_record.update(path="rank-1 affine", rank=1)
        if not np.any(active):
            checks = None
        elif hasattr(transfer, "band_checks"):
            checks = transfer.band_checks(modes.cutoff, geometry.jacobian)
        else:
            checks = _function_band_checks(
                [("constant", transfer)], modes.cutoff, geometry.jacobian,
                label="ResponseOperator")
        if checks is not None:
            self.transfer_record["band_checks"] = checks
        w = (np.ones(self.nsamp) if weights is None
             else np.asarray(weights, float))
        if w.shape != (self.nsamp,):
            raise ValueError(
                f"weights have shape {w.shape}, expected ({self.nsamp},)"
            )
        self.weights = self.xp.asarray(np.where(active, w, 0).astype(self._rdtype))
        # rank-batched single-vector path (R > 1): stacked basis grids,
        # their conjugates, and the transposed coefficient fields, so
        # one n_trans=R NUFFT replaces R single transforms per apply
        self._ZT = self._ZT_conj = self._Ws_stack_conj = None
        if self.Z is not None and len(self.Ws) > 1:
            if self._stack is None:
                self._stack = self.xp.stack(self.Ws)
                self.Ws = list(self._stack)
            self._ZT = self.xp.ascontiguousarray(self.Z.T)
            if not real_structure:
                self._Ws_stack_conj = self.xp.conj(self._stack)
                self._ZT_conj = self.xp.conj(self._ZT)
        # the packed real-structure route: None until the lazy activation
        # at the first application, then False (inactive) or a dict of
        # arrays on this operator's backend; on a GPU its monitor's running
        # maximum lives on the device, so no packed call ever synchronizes
        # the host
        self._packed_state = None if real_structure else False
        self._packed_asym = None
        self._packed_calls_apply = 0
        self._packed_calls_adjoint = 0

    @classmethod
    def from_config(cls, modes, geometry, transfer, config, *, weights=None,
                    xp=None, stream=None):
        """The response operator of one exposure with the transform settings
        of a fit configuration (``config``: a `undula.reference.SceneFitConfig`
        -- NUFFT backend, accuracy, upsampling factor, packed route).

        This is the ONE place that maps a fit configuration to an operator:
        the fit's reference operators, the science operator of a difference,
        and the operators the diagnostics build for themselves all come
        from here, so every operator inherits identical NUFFT settings
        (including the upsampling factor).
        """
        return cls(modes, geometry, transfer, weights=weights, xp=xp,
                   backend=config.nufft_backend, eps=config.nufft_eps,
                   dtype="complex128",
                   upsampfac=getattr(config, "nufft_upsampfac", None),
                   real_structure=getattr(config, "real_structure", False),
                   stream=stream)

    @property
    def rank(self) -> int:
        return len(self._host_basis) if self._host_basis is not None else len(self.Ws)

    # Lazy GPU basis state machine (_host_basis, _stack, _rows): after the
    # packed Hermitian grids are built, _release_device_basis() evicts _stack
    # and _rows from VRAM (~130-165 MB/exposure saved), and _Ws_stack / Ws lazily
    # re-upload from _host_basis under _basis_lock only if unrotated grids are
    # later requested.
    @property
    def _Ws_stack(self):
        """Restore the exact unrotated grids on their own device when needed."""
        if self._host_basis is None:
            return self._stack
        with self._basis_lock:
            if self._stack is None:
                self.nufft._check_device()
                self._stack = self.xp.asarray(self._host_basis)
            return self._stack

    @property
    def Ws(self):
        """The rank terms, as views of the original response grids."""
        with self._basis_lock:
            if self._rows is None:
                self._rows = list(self._Ws_stack)
            return self._rows

    @Ws.setter
    def Ws(self, rows):
        self._rows = rows

    def _release_device_basis(self):
        """After rotation the packed actions need only the Hermitian grids."""
        if self.xp is not np and self._host_basis is not None and self._packed_state:
            with self._basis_lock:
                self._stack = self._rows = None

    def replicate(self, device_id):
        r"""A copy of this operator on another CUDA device (GPU only): the
        same basis grids, coefficient fields, weights and NUFFT settings,
        with its own native plans on that device, so that
        `NormalOperator.distribute` can evaluate this exposure's term of
        the normal action there.

        Host state (modes, geometry, transfer, the gauge record) is shared
        by reference; every device array is copied to ``device_id``; the
        packed real-structure choice of this operator is taken first, on
        its own device, and carried over, so the copy runs the same route
        on the same rotated basis.  The copy holds no private stream: it
        runs on the current stream of its device.  Nothing is recomputed
        from the transfer, so the copy applies the same matrix to the
        accuracy of the NUFFT (cuFINUFFT's spreading is not bitwise
        reproducible from one plan to another).

        Beyond the paper: an execution option only (several GPUs).
        """
        cp = self.xp
        if cp is np:
            raise ValueError("replicate() needs the cupy backend")
        cuda = cp.cuda
        device_id = int(device_id)
        home = int(self.weights.device.id)
        if device_id == home:
            raise ValueError(
                f"replicate(): device {device_id} is this operator's own device")
        with cuda.Device(home):
            st = self._packed_route()
            # every array copied below must be complete on the home device
            cuda.get_current_stream().synchronize()
            if self.stream is not None:
                self.stream.synchronize()
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        new._basis_lock = threading.RLock()
        with cuda.Device(device_id):
            def move(a):
                if a is None:
                    return None
                out = cp.asarray(a)
                if int(out.device.id) != device_id:
                    raise RuntimeError(
                        "replicate(): an array stayed on its original device")
                return out

            # the device-bound attributes of __init__, one by one
            new.stream = None
            new.nufft = self.nufft.replicate()
            new.weights = move(self.weights)
            new.Z = move(self.Z)
            if st is not None and self._host_basis is not None:
                # A released home basis must not be restored on the replica device.
                new._stack = new._rows = None
                new._ZT = cp.ascontiguousarray(new.Z.T)
            elif self._Ws_stack is not None:
                new._stack = move(self._Ws_stack)
                new.Ws = list(new._stack)
                new._ZT = cp.ascontiguousarray(new.Z.T)
            else:
                new.Ws = [move(w) for w in self.Ws]
                new._stack = None
                new._ZT = None
            if st is None:
                # the general route is the copy's working route: keep its
                # conjugate caches, as the original does
                new._packed_state = False
                new._packed_asym = None
                new._Ws_stack_conj = (None if new._Ws_stack is None
                                      else cp.conj(new._Ws_stack))
                new._ZT_conj = None if new._ZT is None else cp.conj(new._ZT)
            else:
                new._packed_state = dict(st, Zr=move(st["Zr"]), Wh=move(st["Wh"]))
                new._packed_asym = cp.zeros((), dtype=cp.float64)
                new._Ws_stack_conj = None      # recomputed on demand (`_conj_stacks`)
                new._ZT_conj = None
            new._packed_calls_apply = 0
            new._packed_calls_adjoint = 0
            new.transfer_record = dict(self.transfer_record,
                                       replica=dict(device=device_id, of_device=home))
        return new


    def _scope(self):
        """Event-ordered private-stream scope (no-op without a stream,
        and reentrant: composed methods -- normal_term_apply calling apply --
        skip the inner scope so each outermost call pays exactly one
        event pair)."""
        if hasattr(self.nufft, "_check_device"):
            self.nufft._check_device()
        if self.stream is None or \
                self.xp.cuda.get_current_stream().ptr == self.stream.ptr:
            return nullcontext()
        return _StreamScope(self.stream, self.xp)

    # -- the packed real-structure route ----------------------------------
    # For a real scene the retained-mode coefficients are Hermitian and --
    # on a physically real transport field -- the coefficient fields z_i^r
    # are rotated onto a real basis at first use, after which the
    # mode-space basis W_r is Hermitian.  Two rank terms then share one
    # complex transform per direction: N2(W_a h + i W_b h) carries both
    # terms as real and imaginary parts, and the adjoint N1(z_a v + i z_b
    # v) is separated by the k -> -k (the [:: -1, :: -1] reversal)
    # symmetry of an exactly Hermitian output.  The choice is made once
    # and recorded in transfer_record["packed"]; no packed call takes a
    # per-call Python branch or a host synchronization -- the input
    # monitor folds each input's departure from the assumed symmetry into
    # a running maximum held on the device.  On a GPU the steps are the
    # fused kernels of `_packed_kernels`; on the numpy backend with
    # FINUFFT they are the array expressions of `_packed_host_forward`
    # and `_packed_host_backward` below.

    def _packed_route(self):
        """The packed-route state, decided once at the first application:
        the dict of this backend's arrays while active, None otherwise."""
        st = self._packed_state
        if st is None:
            with self._basis_lock:
                if self._packed_state is None:
                    if hasattr(self.nufft, "_check_device"):
                        self.nufft._check_device()
                    self._packed_state = self._prepare_packed()
                    self._release_device_basis()
                st = self._packed_state
        return st or None

    def _prepare_packed(self):
        """Activate the packed route if this operator's transport field
        has the structure it needs: the real span of the stacked
        coefficient fields [Re Z, Im Z] must die by the rank R
        (``real_span_gap``), the change to a real basis must be
        nonsingular (``condition``) and faithful (``real_basis_fit``), and
        the rotated mode basis must be Hermitian (``basis_asymmetry``).
        One host round trip of Z, once; inactive cases log their reason
        once and keep the general route bit for bit."""
        def inactive(reason, **metrics):
            self.transfer_record["packed"] = dict(
                active=False, rank=self.rank, pairs=None,
                reason=reason, **metrics)
            # An operator losing the packed route roughly doubles its solver
            # cost: warn, except for the expected gridding and rank-1 cases.
            log = (logger.info
                   if reason in ("numpy gridding backend", "rank-1 path (no stacked basis)")
                   else logger.warning)
            log("packed real-structure route inactive (%s); "
                "the general route is used", reason)
            return False

        if self.xp is np and not isinstance(self.nufft, FinufftNufft2D):
            # the built-in gridding stays the plain reference route
            return inactive("numpy gridding backend")
        if self.Z is None or self._Ws_stack is None or self.rank < 2:
            return inactive("rank-1 path (no stacked basis)")
        side = int(self.modes.side)
        if side % 2 != 1 or self._Ws_stack.shape[-2:] != (side, side):
            return inactive("the mode grid is not the centred odd grid "
                            "whose k -> -k map is the [:: -1, :: -1] "
                            "reversal")
        cp = self.xp
        R = self.rank
        Z = self.Z if cp is np else cp.asnumpy(self.Z)     # the one host trip
        U, s, _ = np.linalg.svd(np.hstack([Z.real, Z.imag]),
                                full_matrices=False)
        if s.size < R:
            return inactive("degenerate coefficient field")
        Zr = U[:, :R] * s[:R]
        T, *_ = np.linalg.lstsq(Z, Zr.astype(complex), rcond=None)
        metrics = dict(
            real_span_gap=(float(s[R] / s[0]) if s.size > R else 0.0),
            real_basis_fit=float(
                np.linalg.norm(Z @ T - Zr)
                / max(np.linalg.norm(Zr), 1e-300)),
            condition=float(np.linalg.cond(T)))
        try:
            Tinv = np.linalg.inv(T)
        except np.linalg.LinAlgError:
            return inactive("the real-basis transform is singular",
                            **metrics)
        Wp = cp.tensordot(cp.asarray(Tinv), self._Ws_stack, axes=(1, 0))
        flip = cp.conj(Wp[..., ::-1, ::-1])
        wn = float(cp.linalg.norm(Wp))
        metrics["basis_asymmetry"] = (float(cp.linalg.norm(Wp - flip)) / wn
                                      if wn > 0 else np.inf)
        if not (metrics["real_span_gap"] <= 1e-12
                and metrics["real_basis_fit"] <= 1e-12
                and metrics["condition"] <= 1e6
                and metrics["basis_asymmetry"] <= 1e-9):
            return inactive("the transport field does not span a real "
                            "space to tolerance", **metrics)
        Wh = cp.ascontiguousarray(0.5 * (Wp + flip))
        st = dict(rank=R, pairs=(R + 1) // 2, n=int(Wh[0].size), side=side)
        if cp is np:
            # a pixel that receives nothing has an exactly zero row of Z;
            # the rotation leaves roundoff there, and the general route
            # returns exact zeros at such a pixel
            Zr[~Z.any(axis=1)] = 0.0
            st.update(_packed_host_pairs(Wh, Zr))
        else:
            st.update(Zr=cp.ascontiguousarray(cp.asarray(Zr, dtype=cp.float64)),
                      Wh=Wh, kernels=_packed_kernels(cp))
        # The general adjoint paths for inputs off the packed shapes
        # obtain the conjugates on demand through `_conj_stacks`, never caching them again.
        self._Ws_stack_conj = None
        self._ZT_conj = None
        self._packed_asym = cp.zeros((), dtype=cp.float64)
        self.transfer_record["packed"] = dict(
            active=True, rank=R, pairs=(R + 1) // 2, **metrics)
        return st

    def _packed_watch_modes(self, st, X):
        """Fold the batch's worst Hermitian asymmetry into the running
        device maximum -- elementwise squares plus a tiny reduction, all
        enqueued, never a host synchronization."""
        cp = self.xp
        M, n = X.shape[0], st["n"]
        buf = cp.empty(2 * M * n, dtype=cp.float64)
        st["kernels"]["asym_mode"](X, n, M * n, buf, size=M * n)
        pair = buf.reshape(2, M, n).sum(axis=2)   # [|dev|^2, |X|^2] / grid
        worst = (pair[0] / cp.maximum(pair[1], 1e-300)).max()
        cp.maximum(self._packed_asym, worst, out=self._packed_asym)
        g = _packed_global(cp)
        cp.maximum(g, worst, out=g)

    def _packed_watch_pixels(self, st, Y):
        """The pixel-vector analogue: ||Im y||^2 / ||Re y||^2, worst over
        the batch, folded into the device-side running maximum."""
        cp = self.xp
        M, N = Y.shape[0], Y.shape[1]
        buf = cp.empty(2 * M * N, dtype=cp.float64)
        st["kernels"]["asym_pix"](Y, M * N, buf, size=M * N)
        pair = buf.reshape(2, M, N).sum(axis=2)   # [|Im|^2, |Re|^2] / vector
        worst = (pair[0] / cp.maximum(pair[1], 1e-300)).max()
        cp.maximum(self._packed_asym, worst, out=self._packed_asym)
        g = _packed_global(cp)
        cp.maximum(g, worst, out=g)

    def _packed_forward(self, st, coeffs, watch=True):
        """Batched forward of the packed route: (M, side, side) grids ->
        (M, Nsamp) complex pixel vectors with an exactly-zero imaginary
        part; the Hermitian part of each grid is what acts, and each
        complex type-2 transform carries two real rank terms.
        ``watch=False`` skips the input monitor: a normal action hands the
        SAME grid to every exposure, so one exposure watches it for all
        (`_watch_flags`; checking only the first exposure avoids paying the
        device monitor cost on every operator)."""
        cp = self.xp
        if len(coeffs) > 2:
            return _stream_rhs(cp, lambda block: self._packed_forward(st, block, watch), coeffs)
        if cp is np:
            return self._packed_host_forward(st, coeffs, watch)
        X = cp.ascontiguousarray(coeffs, dtype=cp.complex128)
        self._packed_calls_apply += 1
        if watch:
            self._packed_watch_modes(st, X)
        C = cp.empty((X.shape[0] * st["pairs"], st["side"], st["side"]),
                     complex)
        st["kernels"]["pack"](st["Wh"], X, st["rank"], st["pairs"],
                              st["n"], C)
        V = cp.ascontiguousarray(self.nufft.type2_many(C))
        y = cp.empty((X.shape[0], self.nsamp), complex)
        st["kernels"]["post"](st["Zr"], V, st["rank"], st["pairs"],
                              self.nsamp, y)
        return y

    def _packed_backward(self, st, vals):
        """Batched adjoint of the packed route: (M, Nsamp) pixel vectors
        -> (M, side, side) exactly Hermitian grids; only the real part of
        each input acts, and each complex type-1 transform carries two
        real rank terms."""
        cp = self.xp
        if len(vals) > 2:
            return _stream_rhs(cp, lambda block: self._packed_backward(st, block), vals)
        if cp is np:
            return self._packed_host_backward(st, vals)
        if cp.iscomplexobj(vals):
            Y = cp.ascontiguousarray(vals, dtype=cp.complex128)
            self._packed_watch_pixels(st, Y)
            y = cp.ascontiguousarray(Y.real)
        else:
            y = cp.ascontiguousarray(vals, dtype=cp.float64)
        self._packed_calls_adjoint += 1
        S = cp.empty((y.shape[0] * st["pairs"], self.nsamp), complex)
        st["kernels"]["pre"](st["Zr"], y, st["rank"], st["pairs"],
                             self.nsamp, S)
        G = cp.ascontiguousarray(self.nufft.type1_many(S))
        out = cp.empty((y.shape[0], st["side"], st["side"]), complex)
        st["kernels"]["unpack"](st["Wh"], G, st["rank"], st["pairs"],
                                st["n"], out)
        return out

    # -- the packed route on the numpy backend ----------------------------
    # The same steps as array expressions on the pair arrays of
    # `_packed_host_pairs`, written as the general route of `apply` and
    # `adjoint` is, with P complex pairs in place of R rank terms:
    #
    #   forward   Re  sum_p conj(ZTpair_p) N2(Wpair_p h),   h the Hermitian part of the grid
    #   adjoint   Herm sum_p conj(Wpair_p) N1(ZTpair_p y),  y the real part of the vector
    #
    # N2(W_a h) and N2(W_b h) are real, so the real part of the forward
    # sum is z^a N2(W_a h) + z^b N2(W_b h).  N1(z^a y) and N1(z^b y) are
    # Hermitian, so each adjoint product is conj(W_a) N1(z^a y) +
    # conj(W_b) N1(z^b y), which is Hermitian, plus i times a Hermitian
    # grid, which the Hermitian part removes.

    def _packed_host_watch(self, deviation, reference):
        """The input monitor on the numpy backend: per input, the squared
        norm of ``deviation`` (what the packed route drops) over that of
        ``reference`` (what it is measured against), the worst of the
        batch folded into the running maxima -- the quantities of
        `_packed_watch_modes` and `_packed_watch_pixels`."""
        worst = max(np.vdot(d, d).real / max(np.vdot(r, r).real, 1e-300)
                    for d, r in zip(deviation, reference))
        np.maximum(self._packed_asym, worst, out=self._packed_asym)
        g = _packed_global(np)
        with _PACKED_GLOBAL_LOCK:
            np.maximum(g, worst, out=g)

    def _packed_host_forward(self, st, coeffs, watch):
        """`_packed_forward` on the numpy backend."""
        X = np.ascontiguousarray(coeffs, dtype=np.complex128)
        self._packed_calls_apply += 1
        h = np.conj(X[:, ::-1, ::-1])
        if watch:
            self._packed_host_watch(X - h, X)
        h += X
        h *= 0.5                                # the Hermitian part of each grid
        M, P, side = X.shape[0], st["pairs"], st["side"]
        grids = h[:, None] * st["Wpair"]
        vals = self.nufft.type2_many(grids.reshape(M * P, side, side))
        y = np.einsum("pj,mpj->mj", st["ZTpair_conj"], vals.reshape(M, P, self.nsamp))
        return y.real.astype(np.complex128)

    def _packed_host_backward(self, st, vals):
        """`_packed_backward` on the numpy backend."""
        if np.iscomplexobj(vals):
            Y = np.ascontiguousarray(vals, dtype=np.complex128)
            self._packed_host_watch(Y.imag, Y.real)
            y = Y.real
        else:
            y = np.ascontiguousarray(vals, dtype=np.float64)
        self._packed_calls_adjoint += 1
        M, P, side = y.shape[0], st["pairs"], st["side"]
        strengths = y[:, None] * st["ZTpair"]
        grids = self.nufft.type1_many(strengths.reshape(M * P, self.nsamp))
        # the sum over the pairs without an (M, P, side, side) temporary
        out = np.einsum("pab,mpab->mab", st["Wpair_conj"], grids.reshape(M, P, side, side))
        out += np.conj(out[:, ::-1, ::-1])
        out *= 0.5                              # the Hermitian part, exactly Hermitian
        return out

    def _packed_normal_term(self, st, coeffs, watch=True):
        """A^H Sigma~^{-1} A on a batch of (M, side, side) grids by the
        packed route in one pass.  The forward's pixel vectors are exactly
        real, so the adjoint takes their weighted real part directly: no
        complex intermediate and no pixel monitor (which would only watch
        the route's own exactly real output).  Bit for bit the result of
        `adjoint_weighted_many(apply_many(coeffs))`."""
        y = self._packed_forward(st, coeffs, watch=watch)
        return self._packed_backward(st, self.weights * y.real)

    def _packed_normal_term_shape(self, coeffs, many):
        """The packed state when the route is active and ``coeffs`` has the
        mode-grid shape it acts on (a grid, or a non-empty batch of grids),
        else None."""
        st = self._packed_route()
        if st is None:
            return None
        grid = (st["side"], st["side"])
        ndim = getattr(coeffs, "ndim", None)
        if many:
            ok = ndim == 3 and coeffs.shape[1:] == grid and coeffs.shape[0] >= 1
        else:
            ok = ndim == 2 and coeffs.shape == grid
        return st if ok else None

    def packed_report(self):
        """The packed-route monitor's state -- active?, per-direction call
        counts and the worst input asymmetry seen.  Deciding the route
        lazily here too (so an unused operator still reports), and reading
        the device-side running maximum, are the monitor's only host
        synchronizations."""
        st = self._packed_route()
        worst = None
        if st is not None and self._packed_asym is not None:
            # a replica's monitor lives on its device
            worst = float(np.sqrt(_monitor_value(self._packed_asym)))
        return dict(active=st is not None,
                    calls_apply=int(self._packed_calls_apply),
                    calls_adjoint=int(self._packed_calls_adjoint),
                    max_input_asymmetry=worst)

    def _conj_stacks(self):
        """(conj _Ws_stack, conj _ZT) for the general adjoint paths:
        the construction-time caches while the general route owns them,
        fresh conjugates -- never re-cached -- once a packed activation
        released them for GPU memory."""
        ws, zt = self._Ws_stack_conj, self._ZT_conj
        if ws is None:
            ws = self.xp.conj(self._Ws_stack)
        if zt is None:
            zt = self.xp.conj(self._ZT)
        return ws, zt

    # -- primitive applications ------------------------------------------
    def apply(self, coeff, _watch=True):
        r"""Forward response A h: mode grid -> pixel values (complex
        (Nsamp,)); Eq. "static-forward-nufft-action", weight-free.

        coeff : the trial coefficient grid (the paper's h^alpha).
        (``_watch`` is internal: a normal action whose first exposure has
        already folded this grid into the packed-input monitor passes
        False to the others.)

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          coeff        the coefficient vector h^\beta   Sec. 5.2 (sec:response-actions)
          returns      A_{j\beta}h^\beta, action R1 of Table 1 (tab:actions); on a
                       science exposure B_{\ell\alpha}h^\alpha, action R3 (the rendering
                       of a scene); on the transient's response
                       \mathring B_{\ell\alpha}h^\alpha
                       Eq. 112 (eq:static-forward-nufft-action), Eq. 114 (eq:science-render-nufft)
        Formula, Eq. 112 (eq:static-forward-nufft-action):
          A_{j\beta}h^\beta \simeq \sum_{r=1}^{r_{W,a}} z_j{}^r\,\mathsf N_{2,j}^{(a,r)},
          \mathsf N_{2,j}^{(a,r)} := \sum_\beta \mathcal W^{(a)}_{r\beta}h^\beta
                                     \exp(2\pi\mathrm i\,\bm\nu_\beta\cdot\bm x_j)
        """
        st = self._packed_route()
        if st is not None and getattr(coeff, "ndim", None) == 2 \
                and coeff.shape == (st["side"], st["side"]):
            with self._scope():
                return self._packed_forward(st, coeff[None], watch=_watch)[0]
        with self._scope():
            if self.Z is None:
                return self.nufft.type2(self.Ws[0] * coeff)
            if self._Ws_stack is not None:
                vals = self.nufft.type2_many(self._Ws_stack * coeff[None])
                return (self._ZT * vals).sum(axis=0)
            out = self.Z[:, 0] * self.nufft.type2(self.Ws[0] * coeff)
            for r in range(1, self.rank):
                out += self.Z[:, r] * self.nufft.type2(self.Ws[r] * coeff)
            return out

    def adjoint(self, vals):
        r"""Exact adjoint A^H v: pixel values -> mode grid (complex
        (side, side)) -- the N_1 sums of
        Eq. "static-adjoint-nufft-action"
        with conj(calW_r) and conj(z_i^r), applied to the pixel vector v.

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          vals         a reference-pixel vector y^i (science: v^\ell)
                       Sec. 5.2 (sec:response-actions)
          returns      this exposure's term a of A_{i\alpha}^*y^i (`NormalOperator` sums
                       the exposures), action R2 of Table 1 (tab:actions); on a science
                       exposure B_{\ell\alpha}^*v^\ell, action R4
                       Eq. 113 (eq:static-adjoint-nufft-action),
                       Eq. 115 (eq:science-adjoint-nufft-action)
        Formula, Eq. 113 (eq:static-adjoint-nufft-action):
          A_{i\alpha}^*y^i \simeq \sum_{a=1}^{E_R}\sum_{r=1}^{r_{W,a}}
              (\mathcal W^{(a)}_{r\alpha})^*\,\mathsf N_{1,\alpha}^{(a,r)},
          \mathsf N_{1,\alpha}^{(a,r)} := \sum_{i:a_i=a}(z_i{}^r)^*y^i
                                         \exp(-2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm x_i)
        """
        xp = self.xp
        st = self._packed_route()
        if st is not None and getattr(vals, "ndim", None) == 1 \
                and vals.shape == (self.nsamp,):
            with self._scope():
                return self._packed_backward(st, vals[None])[0]
        with self._scope():
            if self.Z is None:
                return xp.conj(self.Ws[0]) * self.nufft.type1(vals)
            if self._Ws_stack is not None:
                ws_conj, zt_conj = self._conj_stacks()
                grids = self.nufft.type1_many(zt_conj * vals[None])
                return (ws_conj * grids).sum(axis=0)
            out = xp.conj(self.Ws[0]) * self.nufft.type1(
                xp.conj(self.Z[:, 0]) * vals)
            for r in range(1, self.rank):
                out += xp.conj(self.Ws[r]) * self.nufft.type1(
                    xp.conj(self.Z[:, r]) * vals)
            return out

    def adjoint_weighted(self, vals):
        r"""A^H (Sigma~^{-1} vals): the weighted adjoint of the normal
        equations -- the pixel-space weighting of Eq.
        "static-matrix-free-action" followed by the adjoint action of Eq.
        "static-adjoint-nufft-action", the weighting formed as the
        elementwise product by the diagonal weights w~.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          vals         a reference-pixel vector; the image R_j gives \rho
                       Eq. 13 (eq:R-finite)
          returns      A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}v_j, this exposure's term of
                       \rho_\alpha when vals = R (both constructions: \rho is the first
                       term of \rho_{\rm J}); with a science exposure's weights
                       B_{\ell\alpha}^*(\widetilde\Xi^{-1})^{\ell m}v_m, the first part of
                       the weighting operator \mathcal M; applied to a forward action, it
                       gives this exposure's term of Eq. 120 (eq:static-matrix-free-action)
                       Eq. 121 (eq:matfree-rhs), Eq. 74 (eq:joint-deflated-precision)
        Formula, Eq. 121 (eq:matfree-rhs):
          \rho_\alpha = A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}R_j
        """
        with self._scope():
            return self.adjoint(self.weights * vals)

    def normal_term_apply(self, coeff):
        r"""One exposure's weighted normal application
        A^H Sigma~^{-1} A coeff (coeff = the paper's h^alpha).

        With a private stream the whole chain (forward, weighting,
        weighted adjoint) is enqueued in one scope, so the caller's
        stream is touched only where the result is consumed.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeff        the trial coefficient vector h^\beta
                       Eq. 120 (eq:static-matrix-free-action)
          returns      A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}(A_{j\beta}h^\beta), this
                       exposure's term of H_{\alpha\beta}h^\beta, action S1 of
                       Table 1 (tab:actions) (H is also the first term of the joint
                       action)   Eq. 120 (eq:static-matrix-free-action)
        Formula, Eq. 120 (eq:static-matrix-free-action):
          H_{\alpha\beta}h^\beta = A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}(A_{j\beta}h^\beta)
        """
        st = self._packed_normal_term_shape(coeff, many=False)
        with self._scope():
            if st is not None:
                return self._packed_normal_term(st, coeff[None])[0]
            return self.adjoint_weighted(self.apply(coeff))

    @property
    def gram_apply(self):
        raise AttributeError(
            "ResponseOperator.gram_apply was renamed to ResponseOperator.normal_term_apply"
        )

    # -- async variants (NormalOperator overlap) --------------------------
    # The safe scope above rejoins the caller's stream on exit, which
    # would chain exposure k+1's entry behind exposure k's exit wait
    # and serialize the streams again.  These variants instead return
    # (part, completion event) and leave the rejoin to the consumer:
    # NormalOperator waits on every event only at the final reduction,
    # so distinct-stream exposures truly overlap.

    def _entered_stream(self):
        if hasattr(self.nufft, "_check_device"):
            self.nufft._check_device()
        cuda = self.xp.cuda
        ev = cuda.Event(block=False, disable_timing=True)
        ev.record(cuda.get_current_stream())
        self.stream.wait_event(ev)
        return self.stream

    def _run_async(self, fn):
        """Enqueue ``fn()`` on this operator's private stream and return
        ``(result, done)`` where ``done`` is a non-blocking event the
        caller joins once; without a stream ``(fn(), None)``."""
        if self.stream is None:
            return fn(), None
        cuda = self.xp.cuda
        with self._entered_stream():
            out = fn()
            done = cuda.Event(block=False, disable_timing=True)
            done.record(self.stream)
        return out, done

    def _normal_term_apply_async(self, coeff, watch=True):
        st = self._packed_normal_term_shape(coeff, many=False)
        if st is not None:
            return self._run_async(
                lambda: self._packed_normal_term(st, coeff[None], watch=watch)[0])
        return self._run_async(
            lambda: self.adjoint_weighted(self.apply(coeff)))

    def _normal_term_apply_many_async(self, coeffs, watch=True):
        st = self._packed_normal_term_shape(coeffs, many=True)
        if st is not None:
            return self._run_async(
                lambda: self._packed_normal_term(st, coeffs, watch=watch))
        return self._run_async(
            lambda: self.adjoint_weighted_many(self.apply_many(coeffs)))

    # -- batched applications (leading draw axis M) -----------------------
    def apply_many(self, coeffs, _watch=True):
        r"""Forward response on a batch: (M, side, side) mode grids ->
        (M, Nsamp) pixel values, through one n_trans NUFFT (rank terms
        folded into the batch axis for varying transfers).

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          coeffs       a batch of coefficient vectors h^\beta
          returns      A_{j\beta}h^\beta for each (science: B_{\ell\alpha}h^\alpha), actions
                       R1 / R3 of Table 1 (tab:actions)
                       Eq. 112 (eq:static-forward-nufft-action), Eq. 114 (eq:science-render-nufft)
        """
        st = self._packed_route()
        if st is not None and getattr(coeffs, "ndim", None) == 3 \
                and coeffs.shape[1:] == (st["side"], st["side"]) \
                and coeffs.shape[0] >= 1:
            with self._scope():
                return self._packed_forward(st, coeffs, watch=_watch)
        with self._scope():
            if self.Z is None:
                return self.nufft.type2_many(self.Ws[0] * coeffs)
            if self._Ws_stack is not None:
                M, side = coeffs.shape[0], coeffs.shape[1]
                R = self.rank
                grids = (self._Ws_stack[:, None] * coeffs[None]).reshape(
                    R * M, side, side)                 # (R*M, side, side)
                vals = self.nufft.type2_many(grids).reshape(R, M, -1)
                return (self._ZT[:, None] * vals).sum(axis=0)
            out = self.Z[:, 0] * self.nufft.type2_many(self.Ws[0] * coeffs)
            for r in range(1, self.rank):
                out += self.Z[:, r] * self.nufft.type2_many(
                    self.Ws[r] * coeffs)
            return out

    def adjoint_many(self, vals):
        r"""Exact adjoint on a batch: (M, Nsamp) -> (M, side, side).

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          vals         a batch of pixel vectors y^i (science: v^\ell)
          returns      this exposure's term of A_{i\alpha}^*y^i for each (science:
                       B_{\ell\alpha}^*v^\ell), actions R2 / R4 of Table 1 (tab:actions)
                       Eq. 113 (eq:static-adjoint-nufft-action),
                       Eq. 115 (eq:science-adjoint-nufft-action)
        """
        xp = self.xp
        st = self._packed_route()
        if st is not None and getattr(vals, "ndim", None) == 2 \
                and vals.shape[1] == self.nsamp and vals.shape[0] >= 1:
            with self._scope():
                return self._packed_backward(st, vals)
        with self._scope():
            if self.Z is None:
                return xp.conj(self.Ws[0]) * self.nufft.type1_many(vals)
            if self._Ws_stack is not None:
                ws_conj, zt_conj = self._conj_stacks()
                M = vals.shape[0]
                R = self.rank
                arr = (zt_conj[:, None] * vals[None]).reshape(
                    R * M, -1)                              # (R*M, Nsamp)
                grids = self.nufft.type1_many(arr).reshape(
                    R, M, self.modes.side, self.modes.side)
                return (ws_conj[:, None] * grids).sum(axis=0)
            out = xp.conj(self.Ws[0]) * self.nufft.type1_many(
                xp.conj(self.Z[:, 0]) * vals)
            for r in range(1, self.rank):
                out += xp.conj(self.Ws[r]) * self.nufft.type1_many(
                    xp.conj(self.Z[:, r]) * vals)
            return out

    def adjoint_weighted_many(self, vals):
        r"""A^H (Sigma~^{-1} vals) on a batch of (M, Nsamp) pixel vectors.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          vals         a batch of reference-pixel vectors v_j
          returns      A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}v_j for each (with a
                       science exposure's weights, B_{\ell\alpha}^*(\widetilde\Xi^{-1})^{\ell m}v_m)
                       Eq. 120 (eq:static-matrix-free-action), Eq. 121 (eq:matfree-rhs),
                       Eq. 74 (eq:joint-deflated-precision)
        """
        with self._scope():
            return self.adjoint_many(self.weights * vals)

    def normal_term_apply_many(self, coeffs):
        r"""A^H Sigma~^{-1} A coeffs on a batch of (M, side, side) mode
        grids.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeffs       a batch of trial coefficient vectors h^\beta
          returns      this exposure's term of H_{\alpha\beta}h^\beta for each, action S1
                       of Table 1 (tab:actions)   Eq. 120 (eq:static-matrix-free-action)
        """
        st = self._packed_normal_term_shape(coeffs, many=True)
        with self._scope():
            if st is not None:
                return self._packed_normal_term(st, coeffs)
            return self.adjoint_weighted_many(self.apply_many(coeffs))

    @property
    def gram_apply_many(self):
        raise AttributeError(
            "ResponseOperator.gram_apply_many was renamed to "
            "ResponseOperator.normal_term_apply_many"
        )

    def normal_term_diag(self, weights=None):
        r"""Exact diagonal of A^H diag(g) A on the mode grid (real
        (side, side)):
        H_kk = sum_i g_i |W_i(k)|^2 = sum_{r,s} F[r,s] conj(calW_r) calW_s
        with F = Z^H diag(g) Z (F = [[sum g]] when constant).

        weights : optional flat (Nsamp,) pixel diagonal g replacing the
            GLS weights w~ -- e.g. w~_i^2 sigma_i gives the diagonal of
            H[Sigma] = A^H Sigma~^{-1} Sigma Sigma~^{-1} A (paper Eq.
            "normal-matrix-of-covariance"; it reduces to H at Sigma = Sigma~).

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          weights      a pixel diagonal in place of that of \widetilde\Sigma^{-1}; the
                       diagonal of \widetilde\Sigma^{-1}\Sigma\widetilde\Sigma^{-1} gives this
                       exposure's term of the diagonal of H[\Sigma]
                       Eq. 127 (eq:normal-matrix-of-covariance)
          returns      this exposure's term of the diagonal of H (reference exposure;
                       the Jacobi preconditioner of Sec. 5.3 (sec:matfree) is
                       diag(H_\lambda) = diag(H) + \lambda); with a science exposure's
                       weights, the diagonal of B^*\widetilde\Xi^{-1}B, the first part
                       of that exposure's term of diag(H_{\rm J})
                       Eq. 28 (eq:gls-normal-equation), Eq. 79 (eq:joint-normal-objects)
        """
        xp = self.xp
        g = self.weights if weights is None else self.xp.asarray(
            np.asarray(weights, float))
        if self.Z is None:
            return xp.abs(self.Ws[0]) ** 2 * float(g.sum())
        F = self.Z.conj().T @ (g[:, None] * self.Z)
        rows = self.Ws
        d = xp.zeros(rows[0].shape, dtype=float)
        product = xp.empty(d.shape, dtype=self.dtype)
        for r, row in enumerate(rows):
            conjugate = xp.conj(row)
            for s, column in enumerate(rows):
                xp.multiply(F[r, s], conjugate, out=product)
                product *= column
                d += product.real
        self._release_device_basis()
        return d

    @property
    def gram_diag(self):
        raise AttributeError(
            "ResponseOperator.gram_diag was renamed to ResponseOperator.normal_term_diag"
        )


_CPU_POOL = None
_CPU_POOL_LOCK = threading.Lock()
_CPU_WORKER = threading.local()
_OPENBLAS = None                  # numpy's BLAS is OpenBLAS (read once)


def _blas_confined():
    """True when numpy's BLAS is known to run on one thread: the
    environment says so (``OPENBLAS_NUM_THREADS=1``), or a caller that
    confined it declared so in `undula.workflow._BLAS_CONFINED` (for
    example after a threadpoolctl limit).  The CPU
    normal action and the workflow's exposure loader both ask here, so
    they thread under the same condition.  The workflow module is looked
    up, not imported: while it is not loaded, nobody has set its flag."""
    workflow = sys.modules.get(f"{__package__}.workflow")
    return (os.environ.get("OPENBLAS_NUM_THREADS") == "1"
            or bool(getattr(workflow, "_BLAS_CONFINED", False)))


def cpu_action_threads(n_terms):
    """How many worker threads a CPU normal action of ``n_terms`` exposure
    terms uses.

    The terms of H h = sum_a A_a^H Sigma~^{-1} A_a h are independent, and
    FINUFFT and numpy release the interpreter lock, so on the numpy
    backend they run on worker threads, one exposure each (reproducing
    the serial result bit for bit).  The count is
    the number of terms, capped by the cores this process may use and by
    ``UNDULA_CPU_THREADS`` (else ``OMP_NUM_THREADS``) when set;
    ``UNDULA_CPU_THREADS=1`` is the serial action exactly.

    Threads are used only when numpy's BLAS cannot race: a multithreaded
    OpenBLAS called from several Python threads corrupts matmul results
    (the joint fit's weighting operator is a matmul), so with an OpenBLAS
    numpy the action stays serial unless BLAS is known to run on one thread
    (`_blas_confined`), the rule of
    the workflow's exposure loader.
    """
    global _OPENBLAS
    if n_terms < 2:
        return 1
    if not _blas_confined():
        if _OPENBLAS is None:
            _OPENBLAS = bool(_numpy_uses_openblas())
        if _OPENBLAS:
            return 1
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:               # not on Linux
        available = os.cpu_count() or 1
    for name in ("UNDULA_CPU_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name)
        if value:
            try:
                available = min(available, max(1, int(value)))
            except ValueError:
                pass
            break
    return max(1, min(int(n_terms), available))


def _enter_cpu_worker():
    """An exposure worker evaluates its own nested maps on the same thread."""
    _CPU_WORKER.active = True


def _cpu_map(fn, members):
    """``[fn(member) for member in members]``, on worker threads when
    `cpu_action_threads` allows.  The results come back in the order of
    ``members``, so a sum formed from them is bit for bit the serial sum."""
    global _CPU_POOL
    members = list(members)
    workers = cpu_action_threads(len(members))
    if workers <= 1 or getattr(_CPU_WORKER, "active", False):
        return [fn(member) for member in members]
    with _CPU_POOL_LOCK:
        if _CPU_POOL is None or _CPU_POOL._max_workers < workers:
            from concurrent.futures import ThreadPoolExecutor

            _CPU_POOL = ThreadPoolExecutor(max_workers=workers, initializer=_enter_cpu_worker,
                                           thread_name_prefix="undula-cpu")
        pool = _CPU_POOL
    return list(pool.map(fn, members))


def _map_setup(fn, entries, side):
    """Bound the simultaneous rank stacks during operator setup, in exposure order."""
    entries = list(entries)
    capacity = max(1, (1 << 23) // side**2)
    for start in range(0, len(entries), capacity):
        yield from _cpu_map(fn, entries[start:start + capacity])


def _setup_terms(fn, entries, operators):
    """Share a warm CPU setup across independent compiled operators only."""
    if (operators and len({id(op) for op in operators}) == len(operators)
            and all(type(op) is ResponseOperator and op.xp is np
                    and op._host_basis is not None for op in operators)):
        return _map_setup(fn, entries, operators[0].modes.side)
    return map(fn, entries)


def _watch_flags(members):
    """One flag per member of a normal action: True for the FIRST member whose
    response operator runs the packed route (it folds the action's input
    grid into the packed-input monitor), False for the others, which
    receive the same grid.  A member without the packed route ignores its
    flag.  ``members`` are response operators or objects holding one as
    ``op`` (the joint fit's science members)."""
    flags, seen = [], False
    for member in members:
        op = getattr(member, "op", member)
        route = getattr(op, "_packed_route", None)
        active = route is not None and route() is not None
        flags.append(active and not seen)
        seen = seen or active
    return flags


def real_structure_diagonal(operators, d):
    """The exact diagonal ``d`` of a normal operator, made EXACTLY symmetric
    under k -> -k when every one of ``operators`` runs the packed
    real-structure route; returned unchanged otherwise (a rank-1 or
    otherwise inactive operator).

    For a real scene the diagonal is symmetric, but `normal_term_diag` evaluates it
    from the general complex basis and leaves an asymmetry of a few 1e-16.
    A packed conjugate-gradient solve keeps every vector exactly Hermitian
    (the packed adjoint returns exactly Hermitian grids, and every other
    step is elementwise with real scalars) EXCEPT for the division by this
    diagonal: its roundoff asymmetry seeds an anti-Hermitian part on which
    the packed operator acts as the ridge alone, and the recursion
    amplifies it by many orders of magnitude into the packed-input monitor
    (against the refusal limit 1e-3 of `check_packed`).  The average of
    d(k) and d(-k) removes the seed and changes the diagonal by its own
    roundoff only.
    """
    operators = list(operators)
    if not operators:
        return d
    for op in operators:
        route = getattr(op, "_packed_route", None)
        if route is None or route() is None:
            return d
    return 0.5 * (d + d[::-1, ::-1])


class _DeviceSplit:
    """The exposure members of one normal action spread over several CUDA
    devices (`NormalOperator.distribute`, `JointNormalOperator.distribute`).

    The members are dealt round-robin over ``devices``, whose first entry is
    the home device (the device selected when the operators were built,
    where every array a caller sees lives).  The home device keeps its
    share of the ORIGINAL members -- the smallest share when the members do
    not divide evenly, because it also carries the solver's own vector
    work -- and each other device receives copies of its share
    (``member.replicate(device)``).  One action then

      1. completes the caller's stream (the input grid must exist before
         another device reads it),
      2. copies the grid to each other device,
      3. enqueues the members, dealt member by member across the devices (the
         launches return at once, so the devices run side by side; the
         home members go through their private streams as in the
         single-device action),
      4. waits for each other device and adds its partial sum.

    The sum is the same sum in a different order, and a copy's NUFFT is
    another plan of the same transform, so the result equals the
    single-device action to the NUFFT accuracy (about 1e-12 relative),
    not bit for bit.

    The launches are dealt member by member, not device by device, because
    enqueueing one member keeps the host busy for a millisecond or two, and
    a device served last would wait for all the others' launches first
    (45 ms).  One worker thread per device was tried and gained 4 % more
    (40.6 ms): not worth threads next to native plans.
    """

    def __init__(self, xp, members, devices):
        cuda = xp.cuda
        ids = [int(d) for d in devices]
        home = int(cuda.runtime.getDevice())
        if len(set(ids)) != len(ids):
            raise ValueError(f"gpu_devices {ids} repeats a device")
        if ids[0] != home:
            raise ValueError(
                f"gpu_devices {ids} must start with the selected CuPy device "
                f"({home}), where the fit's arrays live")
        count = int(cuda.runtime.getDeviceCount())
        if any(d < 0 or d >= count for d in ids):
            raise ValueError(f"gpu_devices {ids}: this process sees {count} "
                             "CUDA device(s)")
        self.xp = xp
        self.devices = ids
        n = len(ids)
        # member i goes to device (i + 1) mod n: the first devices after the
        # home one take the remainder, the home device the smallest share
        self.home_members = [m for i, m in enumerate(members) if (i + 1) % n == 0]
        self.groups = []                 # (cupy Device, members copied there)
        for j, dev in enumerate(ids[1:], start=1):
            share = [m for i, m in enumerate(members) if (i + 1) % n == j]
            if share:
                self.groups.append((cuda.Device(dev),
                                    [m.replicate(dev) for m in share]))
        logger.info("normal action spread over CUDA devices %s: %d member(s) "
                    "on the home device, %s on the others", ids,
                    len(self.home_members),
                    "+".join(str(len(g)) for _, g in self.groups) or "0")
        self._flags = None               # (home flags, per-device flags)

    def _watch(self):
        """The packed-input monitor flags (`_watch_flags`): one watching
        member on the home device and one on each other device, whose copies
        keep their own monitors."""
        if self._flags is None:
            self._flags = (_watch_flags(self.home_members),
                           [_watch_flags(members) for _, members in self.groups])
        return self._flags

    def replica_operators(self):
        """(label, ResponseOperator) of every copy on another device, for
        the packed-route monitor (`check_packed`)."""
        out = []
        for dev, members in self.groups:
            for i, member in enumerate(members):
                out.append((f"replica[device {dev.id}][{i}]",
                            getattr(member, "op", member)))
        return out

    def apply(self, coeff, many=False):
        xp = self.xp
        cuda = xp.cuda
        cuda.get_current_stream().synchronize()
        local, acc = [], []
        for dev, _ in self.groups:
            with dev:
                local.append(xp.asarray(coeff))      # peer copy to this device
            acc.append(None)
        pairs = []
        home_flags, group_flags = self._watch()
        depth = max([len(self.home_members)] + [len(members) for _, members in self.groups])
        for i in range(depth):
            for g, (dev, members) in enumerate(self.groups):
                if i < len(members):
                    with dev:
                        # a copy holds no private stream: its async form runs at once
                        y, _ = (members[i]._normal_term_apply_many_async(
                                    local[g], watch=group_flags[g][i]) if many
                                else members[i]._normal_term_apply_async(
                                    local[g], watch=group_flags[g][i]))
                        acc[g] = y if acc[g] is None else acc[g] + y
            if i < len(self.home_members):
                member = self.home_members[i]
                pairs.append(member._normal_term_apply_many_async(coeff, watch=home_flags[i])
                             if many
                             else member._normal_term_apply_async(coeff, watch=home_flags[i]))
        caller = cuda.get_current_stream()
        for _, ev in pairs:
            if ev is not None:
                caller.wait_event(ev)
        out = None
        for part, _ in pairs:
            out = part if out is None else out + part
        for (dev, _), part in zip(self.groups, acc):
            with dev:
                cuda.get_current_stream().synchronize()
            part = xp.asarray(part)                  # peer copy home
            out = part if out is None else out + part
        return out


def _device_split(xp, members, devices):
    """A `_DeviceSplit` of ``members`` over ``devices``, or None when there
    is nothing to split (numpy backend, no list, or a single device)."""
    if xp is np or devices is None:
        return None
    devices = list(devices)
    if len(devices) < 2:
        return None
    return _DeviceSplit(xp, list(members), devices)


class NormalOperator:
    r"""The weighted reference normal operator
    H = sum_a A_a^H Sigma~^{-1} A_a (Eq. "gls-normal-equation").

    Assembled once per reference build; exposes the ridged application
    used by CG, the weighted right-hand side, and the exact diagonal.

    Paper
    -----
    Sec. 5.3 (sec:matfree), Static-Scene Fit.
      self         H of the reference-only construction, Eq. 28 (eq:gls-normal-equation);
                   in the joint construction the first term of H_{\rm J},
                   Eq. 79 (eq:joint-normal-objects) (`undula.joint.JointNormalOperator`
                   adds the science terms)
      operators    the reference exposures' response actions R1 / R2 of
                   Table 1 (tab:actions)   Eq. 112 (eq:static-forward-nufft-action),
                   Eq. 113 (eq:static-adjoint-nufft-action)
      apply        H_{\alpha\beta}h^\beta, action S1   Eq. 120 (eq:static-matrix-free-action)
      apply_ridged (H_\lambda)_{\alpha\beta}h^\beta, action S3
                   Eq. 119 (eq:generic-ridged-action)
      rhs          \rho_\alpha   Eq. 121 (eq:matfree-rhs)
      diag         the diagonal of H, which gives the Jacobi preconditioner
                   diag(H_\lambda) of Sec. 5.3 (sec:matfree)
    Formula, Eq. 28 (eq:gls-normal-equation):
      H_{\alpha\beta} := A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}A_{j\beta}
    """

    def __init__(self, operators: list[ResponseOperator]):
        if not operators:
            raise ValueError("reference set is empty")
        self.operators = operators
        self.xp = operators[0].xp
        self._split = None               # set by `distribute` (several GPUs)
        self._watch_cache = None

    def _watch(self):
        """Which exposure folds the action's input into the packed-input
        monitor (`_watch_flags`), decided at the first action."""
        if self._watch_cache is None:
            self._watch_cache = _watch_flags(self.operators)
        return self._watch_cache

    def distribute(self, devices):
        r"""Spread the exposure terms of `apply` / `apply_many` over
        several CUDA devices (GPU only; opt-in through
        ``SceneFitConfig.gpu_devices``).

        devices : CuPy device ids; the first must be the device selected
            now (the home device).  None, a single device or the numpy
            backend leave the operator as it is.

        The exposures are dealt round-robin over the devices; the home
        device keeps its share of ``operators`` and every other device
        receives copies of its share (`ResponseOperator.replicate`).
        Only the two normal actions use the copies: ``operators`` stays
        complete on the home device, so `rhs`, `diag` and every direct
        use of an exposure's operator are unchanged.  The action equals
        the single-device one to the NUFFT accuracy, not bit for bit.
        Each copy holds its own NUFFT plans on its assigned device.

        Beyond the paper: an execution option only.
        """
        self._split = _device_split(self.xp, self.operators, devices)

    def replica_operators(self):
        """(label, operator) of the copies `distribute` placed on other
        devices (empty without it)."""
        return [] if self._split is None else self._split.replica_operators()

    def apply(self, coeff):
        r"""H coeff (no ridge; coeff = the paper's trial vector h^alpha).
        Every exposure's term is enqueued before
        any is consumed -- operators holding distinct CUDA streams
        overlap their transforms, and the caller's stream waits for
        all of them only at the reduction (a no-op change for numpy).
        After `distribute`, the terms run on several devices.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeff        the trial coefficient vector h^\beta
                       Eq. 120 (eq:static-matrix-free-action)
          returns      H_{\alpha\beta}h^\beta, action S1 of Table 1 (tab:actions) (also
                       the first term of (H_{\rm J})_{\alpha\beta}h^\beta)
                       Eq. 120 (eq:static-matrix-free-action)
        Formula, Eq. 120 (eq:static-matrix-free-action):
          H_{\alpha\beta}h^\beta = A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}(A_{j\beta}h^\beta)
        """
        if self._split is not None:
            return self._split.apply(coeff)
        if self.xp is np:
            # CPU: one worker thread per exposure (`cpu_action_threads`)
            parts = _cpu_map(lambda op: op.normal_term_apply(coeff), self.operators)
            out = parts[0]
            for part in parts[1:]:
                out = out + part
            return out
        pairs = [op._normal_term_apply_async(coeff, watch=w)
                 for op, w in zip(self.operators, self._watch())]
        self._join(pairs)
        out = pairs[0][0]
        for part, _ in pairs[1:]:
            out = out + part
        return out

    def _join(self, pairs):
        """Order the caller's stream after every pending async term."""
        events = [ev for _, ev in pairs if ev is not None]
        if events:
            caller = self.xp.cuda.get_current_stream()
            for ev in events:
                caller.wait_event(ev)

    def apply_ridged(self, coeff, lam: float):
        r"""(H + lam I) coeff.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeff        the trial coefficient vector h^\beta
          lam          the ridge \lambda   Eq. 30 (eq:static-ridged-normal-matrix)
          returns      (H_\lambda)_{\alpha\beta}h^\beta, the reference-only ridged normal
                       matrix of Eq. 117 (eq:generic-ridged-normal-matrix) (the
                       construction label \oslash omitted), action S3 of
                       Table 1 (tab:actions)   Eq. 119 (eq:generic-ridged-action)
        Formula, Eq. 119 (eq:generic-ridged-action):
          (H_{\oslash,\lambda})_{\alpha\beta}h^\beta
              = (H_\oslash)_{\alpha\beta}h^\beta + \lambda\delta_{\alpha\beta}h^\beta
        """
        return self.apply(coeff) + lam * coeff

    def apply_many(self, coeffs):
        r"""H coeffs on a batch of (M, side, side) trial grids (batched
        NUFFTs).

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeffs       a batch of trial coefficient vectors h^\beta
          returns      H_{\alpha\beta}h^\beta for each, action S1 of Table 1 (tab:actions)
                       Eq. 120 (eq:static-matrix-free-action)
        """
        if self.xp is not np and len(coeffs) > 2:
            return _stream_rhs(self.xp, self._apply_many, coeffs)
        return self._apply_many(coeffs)

    def _apply_many(self, coeffs):
        """Sum the exposure terms of this batch in the scalar action's order."""
        if self._split is not None:
            return self._split.apply(coeffs, many=True)
        if self.xp is np:
            parts = _cpu_map(lambda op: op.normal_term_apply_many(coeffs), self.operators)
            out = parts[0]
            for part in parts[1:]:
                out = out + part
            return out
        pairs = [op._normal_term_apply_many_async(coeffs, watch=w)
                 for op, w in zip(self.operators, self._watch())]
        self._join(pairs)
        out = pairs[0][0]
        for part, _ in pairs[1:]:
            out = out + part
        return out

    def apply_ridged_many(self, coeffs, lam: float):
        r"""(H + lam I) coeffs on a batch.

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          coeffs       a batch of trial coefficient vectors h^\beta
          lam          the ridge \lambda   Eq. 30 (eq:static-ridged-normal-matrix)
          returns      (H_\lambda)_{\alpha\beta}h^\beta for each, action S3 of
                       Table 1 (tab:actions)   Eq. 119 (eq:generic-ridged-action)
        """
        return self.apply_many(coeffs) + lam * coeffs

    def rhs(self, images) -> np.ndarray:
        r"""rho = sum_a A_a^H Sigma~^{-1} R_a for flat or (Ny, Nx) pixel
        arrays (Eq. "matfree-rhs").

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          images       the reference images R_j   Eq. 13 (eq:R-finite)
          returns      \rho_\alpha, computed once for all refinement rounds (also the
                       first term of (\rho_{\rm J})_\alpha)   Eq. 121 (eq:matfree-rhs)
        Formula, Eq. 121 (eq:matfree-rhs):
          \rho_\alpha = A_{i\alpha}^*(\widetilde\Sigma^{-1})^{ij}R_j
        """
        xp = self.xp

        def adjoint(entry):
            op, im = entry
            y = xp.asarray(np.asarray(im, float).ravel())
            if y.shape[0] != op.nsamp:
                raise ValueError(
                    f"image has {y.shape[0]} pixels, exposure has {op.nsamp}"
                )
            return op.adjoint_weighted(y)

        entries = zip(self.operators, images, strict=True)
        terms = _setup_terms(adjoint, entries, self.operators)
        out = next(terms)
        for part in terms:
            out = out + part
        return out

    def diag(self):
        r"""Exact diagonal of H (real (side, side)).

        Paper
        -----
        Sec. 5.3 (sec:matfree), Static-Scene Fit.
          returns      the diagonal of H_{\alpha\beta} (Eq. 28 (eq:gls-normal-equation)),
                       from which the Jacobi preconditioner diag(H_\lambda) of
                       Sec. 5.3 (sec:matfree) is formed
        Beyond Secs. 2-6, whose \lambda (Eq. 30 (eq:static-ridged-normal-matrix)) is an
          absolute scalar: the relative-ridge convention, \lambda = ``ridge`` times the
          mean of this diagonal over the band (`undula.reference.absolute_ridge`); the
          demonstration sections quote \lambda in this convention.
        """
        def diagonal(op):
            term = op.normal_term_diag()
            if type(op) is ResponseOperator and op.xp is np and op._host_basis is not None:
                op._packed_route()
            return term

        terms = _setup_terms(diagonal, self.operators, self.operators)
        d = next(terms)
        for term in terms:
            d = d + term
        # exactly symmetric under k -> -k when every exposure is packed
        return real_structure_diagonal(self.operators, d)


def check_packed(operators, where="workflow"):
    """Refuse a run whose packed-route monitor saw an input departing
    from the real-scene symmetry by more than
    `PACKED_INPUT_ASYMMETRY_LIMIT`: the packed action then projected a
    meaningfully non-Hermitian / non-real input, and its result is not
    the response of the input supplied.

    operators : a mapping name -> operator, or an iterable of operators.
    where     : a label for the error message (the calling stage).
    """
    if hasattr(operators, "items"):
        items = list(operators.items())
    else:
        items = [(f"operator[{i}]", op) for i, op in enumerate(operators)]
    for name, op in items:
        rep = op.packed_report() if hasattr(op, "packed_report") else None
        if not rep or not rep["active"]:
            continue
        worst = rep["max_input_asymmetry"]
        if worst is not None and worst > PACKED_INPUT_ASYMMETRY_LIMIT:
            raise RuntimeError(
                f"packed real-structure monitor ({where}): response "
                f"operator {name} received an input departing from the "
                f"real-scene symmetry by {worst:.3e} > "
                f"{PACKED_INPUT_ASYMMETRY_LIMIT:.0e}; rerun with "
                "packed_transforms=False")
