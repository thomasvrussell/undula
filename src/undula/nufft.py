"""NUFFT backends between the mode grid and arbitrary plane positions.

The matrix-free actions of the paper (Sec. 5.2) need exactly two
primitives per exposure:

* type 2 (forward):  mode grid ``coeff`` (side, side), k in
  -kmax..kmax per axis  ->
  values at the exposure's sample positions, with the positive-sign
  phase e^{+2 pi i nu_k . x} -- the paper's N_2
  (Eq. "static-forward-nufft-action");
* type 1 (adjoint):  sample values -> mode grid, the exact adjoint of
  type 2 (negative-sign phase e^{-2 pi i nu_k . x}, no density
  compensation) -- the paper's N_1
  (Eq. "static-adjoint-nufft-action").

Three interchangeable implementations:

`FinufftNufft2D`  -- FINUFFT (CPU) / cuFINUFFT (GPU) through persistent
                     plans: positions set once at construction, execute
                     per call.  Preferred when installed.
`GriddingNufft2D` -- self-contained Gaussian-kernel gridding
                     (Dutt & Rokhlin 1993), accuracy ~1e-8 with the
                     default parameters, pure numpy/cupy.  Keeps the
                     package importable and testable without an optional
                     NUFFT dependency.
`make_nufft`      -- factory: 'auto' and 'finufft' require FINUFFT on
                     CPU or cuFINUFFT on GPU; a missing engine raises.
                     'gridding' explicitly selects the built-in engine.
                     There is no automatic fallback.

Both classes store ``positions`` (host-side (Ns, 2), wrapped mod L) so
downstream code never reconstructs positions from internals, and
``accuracy`` (the requested FINUFFT tolerance, or the gridding scheme's
~1e-8): Sections 2-6 fix no NUFFT accuracy, so it is recorded with every
operator. Mode-grid axis 0 pairs with y and axis 1 with x, matching
``undula.modes``. A direct DFT provides a reference for comparing the
backends. The forward and adjoint transforms must satisfy the same
inner-product identity to roundoff.

`type1_sum` is the one-off type-1 sum the exact kernel transport of
``undula.response`` evaluates per build node (Eq.
"static-centered-transfer" through the full map).
"""
from __future__ import annotations

import logging
import os
import threading
import weakref
from contextlib import contextmanager

import numpy as np

logger = logging.getLogger("undula.nufft")

__all__ = ["FinufftNufft2D", "GriddingNufft2D", "make_nufft", "type1_sum",
           "GRIDDING_ACCURACY", "GPU_MAX_TRANS"]

#: Accuracy of the built-in Gaussian gridding at its default parameters
#: (sigma = 2, m = 20) is about 1e-8 relative.
GRIDDING_ACCURACY = 1e-8

#: The cuFINUFFT sub-batch cap of a batched GPU transform, or None for
#: the adaptive rule `FinufftNufft2D.max_trans` derives: a plan's
#: internal fine-grid buffer and its cuFFT workspace scale with the
#: sub-batch, and at production tile sizes the plans of many exposures
#: can exhaust device memory (at L=512, larger caps risk out-of-memory
#: errors at upsampfac=2 while upsampfac=1.25 allows larger sub-batches).
#: ``UNDULA_GPU_MAX_TRANS`` fixes the cap; the CPU path is unaffected.
GPU_MAX_TRANS = (None if os.environ.get("UNDULA_GPU_MAX_TRANS") in (None, "")
                 else int(os.environ["UNDULA_GPU_MAX_TRANS"]))

#: serialization of the stateless ``type1_sum`` GPU calls, which worker
#: threads of the loaders/transports share one device with
_TYPE1_GPU_LOCK = threading.Lock()
_TYPE1_GPU_READY = None
_TYPE1_GPU_WARNED = False
#: One owned cuFINUFFT plan and private stream per (device, side, isign, eps),
#: kept for the process. Reuse avoids per-call native workspace allocation;
#: the owner preserves device/stream identity and safe native teardown.
_TYPE1_GPU_PLANS = {}


def _type1_gpu_ready():
    """cuFINUFFT usable: both packages import and CuPy sees a device
    (probed once per process)."""
    global _TYPE1_GPU_READY
    if _TYPE1_GPU_READY is None:
        try:
            import cufinufft  # noqa: F401
            import cupy

            _TYPE1_GPU_READY = bool(cupy.cuda.runtime.getDeviceCount() > 0)
        except Exception:
            _TYPE1_GPU_READY = False
    return _TYPE1_GPU_READY


def _type1_gpu(th, c, side, isign, eps, mode_indices=None):
    """One device-specific cached plan; all transfers use its owned stream.

    ``type1_sum`` supplies host inputs. Upload, native launches, selected-mode
    indexing, and blocking download all run on the same private stream; no
    caller-stream event or device-wide synchronization is needed. Plan methods
    retain their event ordering for other consumers of ``_OwnedGpuPlan``.

    The contiguous host copies of the coordinates are made before the lock is
    taken (0.7.4): the transport build calls this from several threads, one
    node each, and only the device work has to wait its turn.
    """
    import cupy

    x_host = np.ascontiguousarray(th[:, 1])
    y_host = np.ascontiguousarray(th[:, 0])
    c_host = np.ascontiguousarray(c)
    device_id = int(cupy.cuda.runtime.getDevice())
    key = (device_id, int(side), int(isign), float(eps))
    with _TYPE1_GPU_LOCK:
        plan = _TYPE1_GPU_PLANS.get(key)
        if plan is None:
            stream = cupy.cuda.Stream(non_blocking=True)
            with stream:
                plan = _OwnedGpuPlan(cupy, stream, device_id,
                                     1, (side, side), n_trans=1,
                                     eps=float(eps), isign=int(isign), dtype="complex128",
                                     gpu_device_id=device_id, gpu_stream=stream.ptr)
            _TYPE1_GPU_PLANS[key] = plan
        with plan._device, plan._stream:
            x = cupy.asarray(x_host)
            y = cupy.asarray(y_host)
            cw = cupy.asarray(c_host)
            plan.setpts(x, y)
            F = plan.execute(cw)
            out = cupy.asnumpy(F if mode_indices is None else
                              F.ravel()[cupy.asarray(mode_indices)], blocking=True)
            del x, y, cw, F
        return out


class GriddingNufft2D:
    r"""Gaussian-kernel gridding NUFFT between the mode grid k in
    [-kmax..kmax]^2 (frequencies k/L cycles/px) and points in [0, L)^2.

    ``sigma`` (fine-grid upsampling), ``m`` (kernel width in fine-grid
    cells) and ``tau`` (kernel spread) are code names of the gridding
    scheme only: they are unrelated to the paper's science-pixel index m
    (Sec. 2.1), its transformed transient template tau_p (Sec. 3.1,
    sec:operator) and its physical covariance Sigma
    (Eq. 43 (eq:physical-noise-covariances)).

    Paper
    -----
    Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
      L, kmax      the tile side L and the mode grid holding \mathcal F_L
                   Eq. 9 (eq:modelist)
      points       the pixel positions \bm x_i (science: \bm x_\ell), wrapped into
                   one period (the phases are L-periodic)   Sec. 5.1 (sec:workform)
      type2        the type-2 NUFFT \mathsf N_2 of the forward actions
                   Eq. 112 (eq:static-forward-nufft-action), Eq. 114 (eq:science-render-nufft)
      type1        the type-1 NUFFT \mathsf N_1 of the adjoint actions
                   Eq. 113 (eq:static-adjoint-nufft-action),
                   Eq. 115 (eq:science-adjoint-nufft-action)
    Beyond the paper: the gridding parameters (``sigma``, ``m``, ``tau``) and its
      accuracy of about 1e-8 (``accuracy``): the NUFFT tolerance, which
      Sec. 5.2 (sec:response-actions) does not fix.
    """

    def __init__(self, L, kmax, points, sigma=2.0, m=20, tau=1.4, xp=None):
        self.xp = np if xp is None else xp
        self.L, self.kmax = float(L), int(kmax)
        self.side = 2 * self.kmax + 1
        self.positions = np.asarray(points, float) % self.L    # host copy
        self.npoints = self.positions.shape[0]
        self.accuracy = GRIDDING_ACCURACY
        Nf = int(np.ceil(sigma * self.side / 2) * 2)           # even fine grid
        self._Nf, self._m, self._tau = Nf, int(m), float(tau)
        self._sigma = float(sigma)
        g = self.positions * Nf / self.L                       # in [0, Nf)
        i0 = np.floor(g).astype(int)
        offs = np.arange(-m // 2 + 1, m // 2 + 1)
        self._ix = (i0[:, 0:1] + offs[None, :]) % Nf
        self._iy = (i0[:, 1:2] + offs[None, :]) % Nf
        dx = g[:, 0:1] - (i0[:, 0:1] + offs[None, :])
        dy = g[:, 1:2] - (i0[:, 1:2] + offs[None, :])
        self._wx = np.exp(-dx**2 / (4 * self._tau))
        self._wy = np.exp(-dy**2 / (4 * self._tau))
        k = np.arange(-self.kmax, self.kmax + 1)
        xi = 2 * np.pi * k / Nf
        c1 = np.exp(self._tau * xi**2) / np.sqrt(4 * np.pi * self._tau)
        self._corr = np.outer(c1, c1)
        if self.xp is not np:                                  # to device once
            for name in ("_ix", "_iy", "_wx", "_wy", "_corr"):
                setattr(self, name, self.xp.asarray(getattr(self, name)))

    def replicate(self):
        """The same transform (points and gridding parameters) on the CuPy
        device selected NOW: the tables are rebuilt from the host copy of
        the points, so the new instance owns device arrays there
        (`ResponseOperator.replicate`)."""
        return GriddingNufft2D(self.L, self.kmax, self.positions,
                               sigma=self._sigma, m=self._m, tau=self._tau,
                               xp=self.xp)

    def type2(self, coeff):
        r"""Modes ``coeff`` (side, side), k-order -kmax..kmax -> values
        at the points.

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          coeff        a coefficient grid c_\beta; in a forward action
                       \mathcal W^{(a)}_{r\beta}h^\beta
          returns      \sum_\beta c_\beta\exp(2\pi\mathrm i\,\bm\nu_\beta\cdot\bm x_j) at the
                       points, the type-2 NUFFT \mathsf N_{2,j}^{(a,r)}
                       Eq. 112 (eq:static-forward-nufft-action), Eq. 114 (eq:science-render-nufft)
        """
        xp, Nf = self.xp, self._Nf
        F = xp.zeros((Nf, Nf), dtype=complex)
        F[: self.side, : self.side] = coeff * self._corr
        F = xp.roll(F, (-self.kmax, -self.kmax), axis=(0, 1))
        u = xp.fft.ifft2(F) * Nf**2
        vals = xp.zeros(self.npoints, dtype=complex)
        for a in range(self._m):                               # tiled gather
            rows = u[self._iy[:, a][:, None], self._ix]        # (Ns, m)
            vals += self._wy[:, a] * (rows * self._wx).sum(1)
        return vals

    def type1(self, vals):
        r"""Adjoint: point values -> mode grid (side, side).

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          vals         point values; in an adjoint action (z_i{}^r)^*y^i
          returns      \sum_i v_i\exp(-2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm x_i) on the mode
                       grid, the type-1 NUFFT \mathsf N_{1,\alpha}^{(a,r)}
                       Eq. 113 (eq:static-adjoint-nufft-action),
                       Eq. 115 (eq:science-adjoint-nufft-action)
        """
        xp, Nf = self.xp, self._Nf
        acc = xp.zeros(Nf * Nf, dtype=complex)
        for a in range(self._m):                               # bincount scatter
            w = (self._wy[:, a] * vals)[:, None] * self._wx    # (Ns, m)
            flat = (self._iy[:, a][:, None] * Nf + self._ix).ravel()
            acc += xp.bincount(flat, weights=w.real.ravel(), minlength=Nf**2)
            acc += 1j * xp.bincount(flat, weights=w.imag.ravel(),
                                    minlength=Nf**2)
        F = xp.fft.fft2(acc.reshape(Nf, Nf))
        F = xp.roll(F, (self.kmax, self.kmax), axis=(0, 1))
        return F[: self.side, : self.side] * self._corr

    # -- batched interface (correctness fallback: loop the primitives) ----
    def type2_many(self, coeffs):
        r"""(M, side, side) mode grids ``coeffs`` -> (M, Ns) point values.

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          returns      the type-2 NUFFT \mathsf N_2 of each grid
                       Eq. 112 (eq:static-forward-nufft-action), Eq. 114 (eq:science-render-nufft)
        """
        return self.xp.stack([self.type2(c) for c in coeffs])

    def type1_many(self, vals):
        r"""(M, Ns) point values -> (M, side, side) mode grids (exact adjoint).

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          returns      the type-1 NUFFT \mathsf N_1 of each vector
                       Eq. 113 (eq:static-adjoint-nufft-action),
                       Eq. 115 (eq:science-adjoint-nufft-action)
        """
        return self.xp.stack([self.type1(v) for v in vals])


# Failed automatic cleanup must not drop native dependencies into cyclic GC.
# A surviving wrapper can retry close(); otherwise retain them until process exit.
_GPU_PLAN_CLEANUP_FAILURES = {}


def _close_gpu_plan_resources(resources):
    """Release a native plan while its stream remains externally rooted."""
    with resources["lock"]:
        _release_gpu_plan_resources(resources)


def _release_gpu_plan_resources(resources):
    """The caller holds the same lock as native operations."""
    if resources["plan"] is None:
        resources["stream"] = None
        _GPU_PLAN_CLEANUP_FAILURES.pop(id(resources), None)
        return
    try:
        with resources["device"]:
            resources["stream"].synchronize()
            # The registry-held resource holder is the sole native-plan owner.
            resources["plan"] = None
            resources["stream"] = None
    except Exception:
        _GPU_PLAN_CLEANUP_FAILURES[id(resources)] = resources
        logger.exception("GPU plan cleanup failed; native resources retained. "
                         "A live wrapper may retry close().")
        raise
    _GPU_PLAN_CLEANUP_FAILURES.pop(id(resources), None)


class _OwnedGpuPlan:
    """Keep native dependencies outside the wrapper's cyclic GC isolate.

    The finalizer registry owns a separate resource holder, never this wrapper.
    Native plan destruction therefore precedes stream destruction even when a
    cached covariance makes the surrounding fit unreachable as one cycle.
    A per-plan lock serializes native launches and explicit close; independent
    plans remain independent and execution adds no stream synchronization.
    """

    def __init__(self, xp, stream, device_id, *args, **kwargs):
        import cufinufft
        self._xp = xp
        self._resources = dict(plan=None, stream=stream, device=xp.cuda.Device(device_id),
                               lock=threading.RLock())
        self._finalizer = weakref.finalize(self, _close_gpu_plan_resources, self._resources)
        # CUDA process teardown is owned by the runtime, as in the native library.
        self._finalizer.atexit = False
        with self._device, self._scope():
            self._resources["plan"] = cufinufft.Plan(*args, **kwargs)

    @property
    def _plan(self):
        return self._resources["plan"]

    @property
    def _stream(self):
        return self._resources["stream"]

    @property
    def _device(self):
        return self._resources["device"]

    @contextmanager
    def _scope(self):
        """Order a plan's private launches against the current caller."""
        cuda = self._xp.cuda
        caller = cuda.get_current_stream()
        if caller.ptr == self._stream.ptr:
            yield
            return
        ready = cuda.Event(block=False, disable_timing=True)
        ready.record(caller)
        self._stream.wait_event(ready)
        try:
            with self._stream:
                yield
        finally:
            done = cuda.Event(block=False, disable_timing=True)
            done.record(self._stream)
            caller.wait_event(done)

    def setpts(self, *points):
        with self._resources["lock"]:
            if self._plan is None:
                raise RuntimeError("GPU plan is closed")
            with self._device, self._scope():
                self._plan.setpts(*points)

    def execute(self, values):
        with self._resources["lock"]:
            if self._plan is None:
                raise RuntimeError("GPU plan is closed")
            with self._device, self._scope():
                return self._plan.execute(values)

    def close(self):
        """Release the native plan before its stream, at most once."""
        with self._resources["lock"]:
            if self._finalizer.alive:
                self._finalizer()
            else:
                _close_gpu_plan_resources(self._resources)


class FinufftNufft2D:
    r"""FINUFFT-backed drop-in for GriddingNufft2D: identical interface
    and conventions (type2 positive sign, type1 the exact adjoint; grid
    axis 0 pairs with y, axis 1 with x).  CPU uses finufft, GPU (cupy)
    uses cufinufft, both through persistent plans.

    GPU plans belong to the CuPy device selected at construction; execute
    them with that device selected and arrays on that device. ``stream``
    may supply an owned CuPy stream; otherwise the current stream is used.
    Conflicting raw ``gpu_device_id`` or ``gpu_stream`` options are refused.
    Plans retain their stream through native teardown, including batch plans.

    Paper
    -----
    Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
      L, kmax      the tile side L and the mode grid holding \mathcal F_L
                   Eq. 9 (eq:modelist)
      points       the pixel positions \bm x_i (science: \bm x_\ell), wrapped into
                   one period (the phases are L-periodic)   Sec. 5.1 (sec:workform)
      type2        the type-2 NUFFT \mathsf N_2 of the forward actions
                   Eq. 112 (eq:static-forward-nufft-action), Eq. 114 (eq:science-render-nufft)
      type1        the type-1 NUFFT \mathsf N_1 of the adjoint actions
                   Eq. 113 (eq:static-adjoint-nufft-action),
                   Eq. 115 (eq:science-adjoint-nufft-action)
    Beyond the paper: ``eps`` (the NUFFT tolerance, which
      Sec. 5.2 (sec:response-actions) does not fix; recorded as ``accuracy``),
      ``dtype`` (complex128 only), ``upsampfac``,
      ``nthreads`` and ``plan_opts``.
    """

    def __init__(self, L, kmax, points, xp=None, eps=1e-9, nthreads=1,
                 dtype="complex128", upsampfac=None, plan_opts=None, stream=None):
        self.xp = np if xp is None else xp
        self.L, self.kmax = float(L), int(kmax)
        self.side = 2 * self.kmax + 1
        self.positions = np.asarray(points, float) % self.L    # host copy
        self.npoints = self.positions.shape[0]
        if np.dtype(dtype) != np.dtype('complex128'):
            raise ValueError('only complex128 double-precision NUFFTs are supported')
        self.dtype = np.dtype('complex128')
        self.accuracy = float(eps)
        real = np.float64
        th = 2 * np.pi * self.positions / self.L               # [0, 2 pi)
        # axis0 <-> y, axis1 <-> x
        c1 = np.ascontiguousarray(th[:, 1], dtype=real)
        c2 = np.ascontiguousarray(th[:, 0], dtype=real)
        self._eps, self._nthreads = float(eps), int(nthreads)
        self._upsampfac = upsampfac
        # the effective GPU sub-batch cap (GPU_MAX_TRANS wins; else a
        # 2**28-byte budget of fine grid per plan): e.g. 2 at side 1281
        # with upsampfac 2, 6 with upsampfac 1.25, and 8 at L=192.
        up = 2.0 if upsampfac is None else float(upsampfac)
        nf2 = int(up * self.side + 1) ** 2
        self.max_trans = (int(GPU_MAX_TRANS) if GPU_MAX_TRANS is not None
                          else max(2, min(8, (1 << 28)
                                        // (self.dtype.itemsize * nf2))))
        self._plan_kw = ({} if upsampfac is None
                         else {"upsampfac": float(upsampfac)})
        # extra cuFINUFFT plan options (gpu_method, gpu_sort,
        # gpu_kerevalmeth, gpu_stream, ...); GPU-only -- the CPU
        # library has a different option set, so they are not forwarded
        self._gpu_opts = dict(plan_opts) if plan_opts else {}
        self._device_id = None
        self._stream = None
        if self.xp is np:
            if stream is not None:
                raise ValueError("stream= requires the cupy backend")
        else:
            self._device_id = self.xp.cuda.runtime.getDevice()
            self._stream = (self.xp.cuda.get_current_stream() if stream is None else stream)
            stream_device = self._stream.device_id
            if stream_device >= 0 and stream_device != self._device_id:
                raise ValueError("stream belongs to a different CuPy device")
            for name, value in (("gpu_device_id", self._device_id),
                                ("gpu_stream", self._stream.ptr)):
                if name in self._gpu_opts and self._gpu_opts[name] != value:
                    raise ValueError(f"{name} conflicts with the selected CuPy device/stream; "
                                     "select the device and pass its owned stream via stream=")
                self._gpu_opts[name] = value
        self._pts = (c1, c2)
        self._many = {}                 # n_trans -> (type-2 plan, type-1 plan)
        shape = (self.side, self.side)
        if self.xp is np:
            import finufft

            # nthreads=1 by default: the per-iteration transforms are
            # small, and OMP fan-out across a busy many-core node costs
            # far more than it buys (measured 25x on tile-sized plans)
            self._p2 = finufft.Plan(2, shape, eps=eps, isign=+1,
                                    dtype=dtype, nthreads=nthreads,
                                    **self._plan_kw)
            self._p1 = finufft.Plan(1, shape, eps=eps, isign=-1,
                                    dtype=dtype, nthreads=nthreads,
                                    **self._plan_kw)
            self._p2.setpts(c1, c2)
            self._p1.setpts(c1, c2)
        else:
            d1, d2 = self.xp.asarray(c1), self.xp.asarray(c2)
            self._sm_demoted = False
            self._p2, self._p1 = self._gpu_plan_pair(shape)
            self._p2.setpts(d1, d2)
            self._p1.setpts(d1, d2)

    def _gpu_plan_pair(self, shape, **extra):
        """One (type-2, type-1) cuFINUFFT plan pair, defaulting to the
        shared-memory spread/interp kernel (gpu_method=2) and direct
        kernel evaluation (gpu_kerevalmeth=0), which are faster than
        cuFINUFFT's auto global-memory default on tile-sized grids and
        keep the same transform accuracy; gpu_kerevalmeth=0 is retained
        if shared memory is demoted.
        Explicit ``plan_opts`` override either default; if a plan
        rejects SM (some geometries do), the method default is demoted
        for this instance and the pair is rebuilt with the caller's
        options plus gpu_kerevalmeth."""
        dt = str(self.dtype)
        while True:
            gpu_kw = ({"gpu_kerevalmeth": 0} if self._sm_demoted
                      else {"gpu_method": 2, "gpu_kerevalmeth": 0})
            gpu_kw.update(self._gpu_opts)
            p2 = p1 = None
            try:
                p2 = _OwnedGpuPlan(self.xp, self._stream, self._device_id,
                                  2, shape, eps=self._eps, isign=+1,
                                  dtype=dt, **extra, **self._plan_kw, **gpu_kw)
                p1 = _OwnedGpuPlan(self.xp, self._stream, self._device_id,
                                  1, shape, eps=self._eps, isign=-1,
                                  dtype=dt, **extra, **self._plan_kw, **gpu_kw)
                return p2, p1
            except RuntimeError:
                if p2 is not None:
                    p2.close()
                if p1 is not None:
                    p1.close()
                if self._sm_demoted or "gpu_method" in self._gpu_opts:
                    raise
                logger.warning("cuFINUFFT rejected the shared-memory "
                               "spreader (gpu_method=2) for shape %s; "
                               "falling back to its auto method choice",
                               shape)
                self._sm_demoted = True

    def replicate(self):
        """The same transform (points, accuracy, upsampling factor and plan
        options) on the CuPy device selected NOW, with new native plans
        bound to that device and its current stream
        (`ResponseOperator.replicate`).  The device and stream entries of
        the original's plan options are dropped: the copy gets its own."""
        opts = {key: value for key, value in self._gpu_opts.items()
                if key not in ("gpu_device_id", "gpu_stream")}
        return FinufftNufft2D(self.L, self.kmax, self.positions, xp=self.xp,
                              eps=self._eps, nthreads=self._nthreads,
                              dtype=str(self.dtype), upsampfac=self._upsampfac,
                              plan_opts=opts or None, stream=None)

    def _check_device(self, values=None):
        """Refuse cross-device pointers before passing them to native code."""
        if self._device_id is None:
            return
        if self.xp.cuda.runtime.getDevice() != self._device_id:
            raise ValueError(f"NUFFT belongs to CuPy device {self._device_id}; "
                             "select that device before applying it")
        if isinstance(values, self.xp.ndarray) \
                and values.device.id != self._device_id:
            raise ValueError(f"NUFFT input must be on CuPy device {self._device_id}")

    def type2(self, coeff):
        r"""Modes ``coeff`` (side, side), k-order -kmax..kmax -> values
        at the points.

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          coeff        a coefficient grid c_\beta; in a forward action
                       \mathcal W^{(a)}_{r\beta}h^\beta
          returns      \sum_\beta c_\beta\exp(2\pi\mathrm i\,\bm\nu_\beta\cdot\bm x_j) at the
                       points, the type-2 NUFFT \mathsf N_{2,j}^{(a,r)}
                       Eq. 112 (eq:static-forward-nufft-action), Eq. 114 (eq:science-render-nufft)
        """
        self._check_device(coeff)
        return self._p2.execute(
            self.xp.ascontiguousarray(coeff).astype(self.dtype, copy=False)
        )

    def type1(self, vals):
        r"""Adjoint: point values -> mode grid (side, side).

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          vals         point values; in an adjoint action (z_i{}^r)^*y^i
          returns      \sum_i v_i\exp(-2\pi\mathrm i\,\bm\nu_\alpha\cdot\bm x_i) on the mode
                       grid, the type-1 NUFFT \mathsf N_{1,\alpha}^{(a,r)}
                       Eq. 113 (eq:static-adjoint-nufft-action),
                       Eq. 115 (eq:science-adjoint-nufft-action)
        """
        self._check_device(vals)
        return self._p1.execute(
            self.xp.ascontiguousarray(vals).astype(self.dtype, copy=False)
        )

    # -- batched interface (n_trans plans, cached per batch size) ---------
    def _many_plans(self, M: int):
        """FINUFFT plans with n_trans = M, built once per batch size:
        one spread/interp pass and one stacked FFT serve all M vectors,
        which is what makes the multi-draw Monte-Carlo route cheap.

        On GPU the internal fine-grid buffer is capped
        (gpu_maxbatchsize <= 8): cuFINUFFT then loops the M transforms
        over a small buffer instead of allocating M fine grids -- at
        production tile sizes an uncapped plan of every exposure would
        exhaust device memory.  A plan that cannot be created raises
        (no looped-transform fallback).  n_trans = 1 reuses the
        single-vector plans (None)."""
        self._check_device()
        hit = self._many.get(M, False)
        if hit is not False:
            return hit
        if M == 1:
            # n_trans = 1 gains nothing over the cached single plans and
            # would double every plan's fine-grid/workspace footprint;
            # loop (i.e. reuse the single plans) instead
            self._many[1] = None
            return None
        shape = (self.side, self.side)
        try:
            dt = str(self.dtype)
            if self.xp is np:
                import finufft

                p2 = finufft.Plan(2, shape, n_trans=M, eps=self._eps,
                                  isign=+1, dtype=dt,
                                  nthreads=self._nthreads, **self._plan_kw)
                p1 = finufft.Plan(1, shape, n_trans=M, eps=self._eps,
                                  isign=-1, dtype=dt,
                                  nthreads=self._nthreads, **self._plan_kw)
                p2.setpts(*self._pts)
                p1.setpts(*self._pts)
            else:
                d1 = self.xp.asarray(self._pts[0])
                d2 = self.xp.asarray(self._pts[1])
                # budget ~1 GiB for the plan's internal fine-grid buffer
                # (upsampled ~upsampfac*side per axis), further capped at
                # self.max_trans rows per sub-batch; cuFFT's workspace
                # scales with the same sub-batch
                up = 2.0 if self._upsampfac is None else self._upsampfac
                nf2 = int(up * self.side + 1) ** 2
                sub = max(1, min(M, 2 ** 30 // (self.dtype.itemsize * nf2)))
                p2, p1 = self._gpu_plan_pair(shape, n_trans=M,
                                             gpu_maxbatchsize=min(sub, self.max_trans))
                p2.setpts(d1, d2)
                p1.setpts(d1, d2)
        except (RuntimeError, MemoryError) as err:
            raise RuntimeError(f"batched NUFFT plan (n_trans={M}) could not be "
                               f"created ({err}); no looped fallback") from err
        self._many[M] = (p2, p1)
        return p2, p1

    def type2_many(self, coeffs):
        r"""(M, side, side) mode grids ``coeffs`` -> (M, Ns) point values.

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          returns      the type-2 NUFFT \mathsf N_2 of each grid
                       Eq. 112 (eq:static-forward-nufft-action), Eq. 114 (eq:science-render-nufft)
        """
        self._check_device(coeffs)
        if self.xp is not np and coeffs.shape[0] > self.max_trans:
            # chunks of at most self.max_trans rows keep every plan's
            # fine-grid buffer small; a 1-row remainder loops the single
            # plans (_many_plans returns None for n_trans = 1)
            return self.xp.concatenate(
                [self.type2_many(coeffs[s:s + self.max_trans])
                 for s in range(0, coeffs.shape[0], self.max_trans)],
                axis=0)
        plans = self._many_plans(coeffs.shape[0])
        if plans is None:
            return self.xp.stack([self.type2(c) for c in coeffs])
        out = plans[0].execute(
            self.xp.ascontiguousarray(coeffs).astype(self.dtype, copy=False))
        return out.reshape(coeffs.shape[0], self.npoints)

    def type1_many(self, vals):
        r"""(M, Ns) point values -> (M, side, side) mode grids (exact adjoint).

        Paper
        -----
        Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
          returns      the type-1 NUFFT \mathsf N_1 of each vector
                       Eq. 113 (eq:static-adjoint-nufft-action),
                       Eq. 115 (eq:science-adjoint-nufft-action)
        """
        self._check_device(vals)
        if self.xp is not np and vals.shape[0] > self.max_trans:
            # the GPU sub-batch cap, as in type2_many
            return self.xp.concatenate(
                [self.type1_many(vals[s:s + self.max_trans])
                 for s in range(0, vals.shape[0], self.max_trans)],
                axis=0)
        plans = self._many_plans(vals.shape[0])
        if plans is None:
            return self.xp.stack([self.type1(v) for v in vals])
        out = plans[1].execute(
            self.xp.ascontiguousarray(vals).astype(self.dtype, copy=False))
        return out.reshape(vals.shape[0], self.side, self.side)


def make_nufft(L, kmax, points, xp=None, backend="auto", eps=1e-9,
               m=20, sigma=2.0, dtype="complex128", upsampfac=None,
               plan_opts=None, stream=None):
    r"""NUFFT factory.

    backend='auto'      FINUFFT (cufinufft on GPU); ImportError if missing
                        (no silent gridding fallback);
    backend='finufft'   the same;
    backend='gridding'  force the built-in implementation.

    Paper
    -----
    Sec. 5.2 (sec:response-actions), Forward and Adjoint Response Actions.
      L, kmax      the tile side L and the mode grid holding \mathcal F_L
                   Eq. 9 (eq:modelist)
      points       the pixel positions \bm x_i of one exposure   Sec. 5.1 (sec:workform)
      returns      the type-2 / type-1 NUFFT pair (\mathsf N_2, \mathsf N_1) of the
                   forward and adjoint actions
                   Eq. 112 (eq:static-forward-nufft-action),
                   Eq. 113 (eq:static-adjoint-nufft-action)
    Beyond the paper: ``backend`` and the NUFFT tolerance (``eps``; the built-in
      gridding engine, ``backend='gridding'``, about 1e-8), which
      Sec. 5.2 (sec:response-actions) does not fix.
    """
    if np.dtype(dtype) != np.dtype('complex128'):
        raise ValueError('only complex128 double-precision NUFFTs are supported')
    if backend not in ("auto", "finufft", "gridding"):
        raise ValueError(
            f"nufft backend {backend!r} not in ('auto', 'finufft', 'gridding')"
        )
    if backend in ("auto", "finufft"):
        try:
            return FinufftNufft2D(L, kmax, points, xp=xp, eps=eps,
                                  dtype=dtype, upsampfac=upsampfac,
                                  plan_opts=plan_opts, stream=stream)
        except ImportError as err:
            raise ImportError("finufft/cufinufft not available and no gridding "
                              "fallback is taken: install finufft (CPU) / cufinufft "
                              "(GPU), or request backend='gridding' explicitly") from err
    return GriddingNufft2D(L, kmax, points, sigma=sigma, m=m, xp=xp)


def _type1_output(F, accuracy, indices, info):
    out = F if indices is None else F.ravel()[indices]
    if info is not None:
        info["output_bytes"] = int(out.nbytes)
    return out, accuracy


def type1_sum(L, kmax, points, strengths, *, isign=+1, eps=1e-12,
              backend="auto", device="cpu", info=None, mode_indices=None):
    r"""F[ky, kx] = sum_j c_j exp(isign 2 pi i (kx x_j + ky y_j) / L) on the
    (side, side) mode grid, k = -kmax..kmax per axis (axis 0 <-> y, the
    ``undula.modes`` layout), for arbitrary real points (plane units).

    The phase is exactly periodic in each coordinate with period L, so
    the points are wrapped into one period first (exact).  Evaluated by
    FINUFFT's type-1 transform at tolerance ``eps``, or on request
    (``backend='gridding'``) by the built-in gridding
    (``GRIDDING_ACCURACY``).  Returns ``(F, accuracy)``; the
    engine actually used is recorded as ``info["backend"]``
    ('cufinufft', 'finufft', 'gridding') when ``info`` is a
    dict. GPU transport reuses a device-specific owned plan and private
    stream. Host uploads, execution, mode selection, and blocking host download
    share that stream; a call does not synchronize unrelated device work.

    ``device``: 'cpu' (the host FINUFFT, on one thread per call; the
    transport build calls it from its own threads, one build node each,
    `undula.response.build_thread_count`), 'gpu' (cuFINUFFT on the currently
    selected CuPy device, serialized over worker threads), or 'auto'
    (the device when CuPy + cuFINUFFT import and a device is present,
    else the host).  A GPU call that fails -- cufinufft absent, no
    device, an unsupported tolerance -- raises (no host fallback).
    Without finufft only an explicit backend='gridding' is evaluated;
    'auto' raises.

    Paper
    -----
    Sec. 5.1 (sec:workform), Computable Responses.
      points, strengths
                   when `undula.response` evaluates a build node: the transported
                   kernel samples \Gamma_a(\bm u_k) - \Gamma_a(\bm u_i) and their weights
                   (ePSF value x cell area x area factor j, divided by the pixel's
                   geometric solid angle Omega_geo,i, i.e. times the unit conversion
                   1/Omega_geo,i of Sec. 2.1)   Eq. 4 (eq:kernel-transport)
      returns      with isign = +1, the centered transfer function W_{i\alpha} of that
                   node on the mode grid   Eq. 108 (eq:static-centered-transfer)
    Beyond the paper: the tolerance ``eps`` (1e-12 for the node evaluation,
      ``undula.response.TRANSFER_NUFFT_EPS``), which the paper does not fix.
    """
    if device not in ("cpu", "gpu", "auto"):
        raise ValueError(f"device {device!r} not in ('cpu', 'gpu', 'auto')")
    if backend not in ("auto", "finufft", "gridding"):
        raise ValueError(f"backend {backend!r} not in "
                         "('auto', 'finufft', 'gridding')")
    pts = np.asarray(points, float)
    c = np.asarray(strengths, complex).ravel()
    side = 2 * int(kmax) + 1
    if mode_indices is not None:
        mode_indices = np.asarray(mode_indices)
        if (mode_indices.ndim != 1 or mode_indices.dtype.kind not in "iu"
                or np.any(mode_indices < 0) or np.any(mode_indices >= side * side)):
            raise ValueError("mode_indices must be a vector of valid flattened mode indices")
    th = 2 * np.pi * pts / float(L)
    th = (th + np.pi) % (2 * np.pi) - np.pi                  # exact wrap
    if (backend in ("auto", "finufft") and device != "cpu"
            and (device == "gpu" or _type1_gpu_ready())):
        try:
            F = _type1_gpu(th, c, side, isign, eps, mode_indices)
            if info is not None:
                info["backend"] = "cufinufft"
            return _type1_output(F, float(eps), None, info)
        except Exception as exc:
            raise RuntimeError(f"cuFINUFFT type-1 sum failed ({exc}); no host "
                               "fallback is taken") from exc
    if backend in ("auto", "finufft"):
        try:
            import finufft

            # one FINUFFT thread, as in every host transform of this module.
            # FINUFFT takes a positive nthreads without limit: it overrides
            # OMP_NUM_THREADS (with a warning per call when that is smaller)
            # and puts its team on every worker thread of a caller that
            # builds several exposures at once.  With nthreads=1 each call
            # repeats bit for bit (multithreaded calls do not) and agrees to
            # floating-point rounding (~6e-16).  Parallelism sits one level
            # up in `undula.response._exact_expansion`, which evaluates
            # independent build nodes across its own threads.
            F = finufft.nufft2d1(np.ascontiguousarray(th[:, 1]),
                                 np.ascontiguousarray(th[:, 0]), c,
                                 (side, side), isign=int(isign),
                                 eps=float(eps), nthreads=1)
            if info is not None:
                info["backend"] = "finufft"
            return _type1_output(F, float(eps), mode_indices, info)
        except ImportError as err:
            raise ImportError("finufft not available and no direct/gridding "
                              "fallback is taken; request backend='gridding' "
                              "explicitly") from err
    # GriddingNufft2D.type1 is sum_j v_j e^{-2 pi i k . x_j / L}: reflect
    # the points for the plus sign
    g = GriddingNufft2D(L, kmax, (-isign * pts) % float(L))
    if info is not None:
        info["backend"] = "gridding"
    return _type1_output(g.type1(c), GRIDDING_ACCURACY, mode_indices, info)
