"""Preconditioned conjugate gradients, ridge, and iterated Tikhonov.

This is the numerical layer of the paper's Section 5 ("Matrix-Free
Computation").  The static-scene fit of either construction is the
regularized workflow of Sec. 5.3, written with the construction label
oslash of Section 5 (omitted for the reference-only construction, J for
the joint one):

    H_{oslash,lam} := H_oslash + lam I,
    H_{oslash,lam} fhat_{oslash,lam,0}    = rho_oslash,
    H_{oslash,lam} fhat_{oslash,lam,iota} = rho_oslash + lam fhat_{oslash,lam,iota-1},
                                                      iota = 1, ..., k,

(Eqs. "generic-ridged-normal-matrix" / "static-refinement-workflow").
Every round is a linear system with the same matrix and a different
right-hand side, solved by CG preconditioned with diag(H_{oslash,lam})
from the action of H_{oslash,lam} on a trial coefficient vector alone.
`ridged_solve` solves round iota for its INCREMENT: with
r_iota := rho_oslash - H_oslash fhat_{iota-1},

    H_{oslash,lam} delta_iota = r_iota   (from zero),
    fhat_iota = fhat_{iota-1} + delta_iota,

which is the same round of Eq. "static-refinement-workflow" (substitute
fhat_iota = fhat_{iota-1} + delta_iota), with the CG tolerance judged relative
to |r_iota| instead of |rho_oslash + lam fhat_{iota-1}|.  The estimate
after k refinement steps, fhat_{oslash,lam,k}, is the static-scene fit
delivered.

Closed form (paper Eq. "regularized-reconstruction", Section 3.2; joint
Eq. "joint-solution-map"; the reconstruction map G = Q A^H Sigma~^{-1}
is Eq. "reference-reconstruction-map"; the action is Eq.
"solution-map-action"): the converged workflow is the fixed linear map

    fhat_{lam,k} = Q_{lam,k} rho,
    Q_{lam,k} := H_lam^{-1} sum_{iota=0}^{k} (lam H_lam^{-1})^iota,

a Hermitian polynomial in H_lam^{-1}.  On an eigenmode of H with
sensitivity s_r the map multiplies the Moore-Penrose coefficient by the
shrinkage factor phi_{lam,k,r} = 1 - (lam/(s_r+lam))^(k+1).  `q_apply`
evaluates Q_{lam,k} v exactly as Eq. "solution-map-action" prescribes:
it reruns the fit's own scheme, `ridged_solve` in its increment form,
with v in place of rho_oslash, so that the fit and the solution map
applied to rho are one computation at ANY tolerance.  The application
of Q is the primitive
behind every covariance product of the package (Pi_{lam,k} = Q H Q at
the scene-independent covariance, the difference covariance, the
background whitener, cross-epoch terms); those callers reach it through
the cached `SceneModel.q_apply` / `q_apply_many` of `undula.reference`,
and the module-level `q_apply` here is the same chain as a standalone
primitive on a bare operator callable (`ridged_solve_many` is the
batched chain).

The exact choice lam = 0: every solve then runs WITHOUT a
preconditioner from a zero start, so that on a singular normal matrix
the CG iterates stay in Range(H) and converge to the Moore-Penrose
solution of Eqs. "scene-estimator" / "joint-scene-solution" (a Jacobi
preconditioner would select the solution of minimum diag(H)-norm
instead), and the refinement rounds are skipped, Q_{0,k} = H^+.

Convergence: every CG solve ends with one extra operator application
that measures the TRUE relative residual |rhs - op(x)| / |rhs| (one
more after each residual-replacement restart,
see `pcg`); a solve is converged exactly when that value is
at or below the tolerance, whatever stopped the recursion (the
tolerance on CG's running residual, the iteration cap, or non-positive
curvature).  The former acceptance of a curvature stop up to
1e3 x tol (``STAGNATION_FACTOR``) is removed.  The drivers here only
RECORD convergence (`CGInfo`); `check_converged` turns a record into a
`ConvergenceError` (or, when explicitly allowed, a logged warning), and
every model-level solve of `undula.reference` / `undula.joint` applies
it and keeps the record in a `SolveRecords` log of bounded size.

Symbols: lam = the ABSOLUTE ridge lambda; k = the refinement count
(`refine` in the public configuration).  The CG driver is generic and
is reused by the photometry covariance solves.
"""
from __future__ import annotations

import logging
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from numbers import Integral, Real

import numpy as np

logger = logging.getLogger("undula.solve")

__all__ = ["CGInfo", "ConvergenceError", "SolveRecords", "check_converged",
           "pcg", "pcg_many", "ridged_solve", "ridged_solve_many", "q_apply",
           "jacobi_precond"]

#: The reasons a CG recursion stops (``CGInfo.stop``).  "tolerance": the
#: running (recursive) residual fell below the tolerance; "maxiter": the
#: iteration cap was reached first; "curvature": a search direction of
#: non-positive curvature (or a breakdown of the recursion) ended it;
#: "zero-rhs": the right-hand side is exactly zero, so the solution is
#: exactly zero and no iteration runs.  Whether the solve is CONVERGED is
#: decided by the true residual alone, never by the stop reason.
STOP_REASONS = ("tolerance", "maxiter", "curvature", "zero-rhs")

TRUE_RESIDUAL_RESTARTS = 3
"""How often `pcg` / `pcg_many` restart a solve whose running residual met
the tolerance while its true residual did not (residual replacement: CG
restarted from the current iterate with the true residual).  Exact; the
convergence test itself is unchanged."""


class ConvergenceError(RuntimeError):
    """A CG solve did not reach its tolerance in the TRUE relative
    residual.

    Raised by `check_converged`, which every model-level solve applies
    (``SceneFitConfig.allow_unconverged=False``, the default): a solve
    that has not reached its tolerance is not the paper's quantity (Eq.
    "solution-map-action": the solution-map actions, and through them the
    covariance actions, are CG solves; Secs. 2-6 fix no tolerance, so the
    tolerance each solve must reach is the package's; the demonstration
    sections quote the ones they used), so it may not enter a product
    silently.
    ``info`` holds the offending `CGInfo`.
    """

    def __init__(self, message, info=None):
        super().__init__(message)
        self.info = info
        self.diagnostics = None if info is None else {
            "label": info.label, "stop": info.stop,
            "iterations": int(info.iterations),
            "inner_iterations": int(info.inner_iterations),
            "restarts": int(info.restarts), "converged": bool(info.converged),
            **{key: (float(getattr(info, key)) if np.isfinite(getattr(info, key)) else None)
               for key in ("tol", "true_residual", "relative_residual")},
        }


@dataclass
class CGInfo:
    """Diagnostics of one CG solve.

    iterations        : CG iterations run (for a batched solve: the
                        lockstep count, the largest over the columns).
    relative_residual : CG's running (recursive) residual estimate,
                        relative to |rhs|, when the recursion stopped
                        (for a batched solve: the worst column).
    true_residual     : |rhs - op(x)| / |rhs| of the returned x, from one
                        extra operator application after the loop (and
                        one after each restart, see ``restarts``; for a
                        batched solve: the worst column).  0 for a zero
                        right-hand side.
    converged         : ``true_residual <= tol`` (for a batched solve:
                        every column).  This is the only convergence
                        test: a stop on non-positive curvature is
                        converged only under
                        it, and the recursive residual no longer decides.
    tol               : the relative tolerance the solve was asked for.
    stop              : why the recursion ended, one of `STOP_REASONS`
                        (for a batched solve: "maxiter" if any column
                        ran out of iterations, else "curvature" if any
                        stopped on curvature, else "zero-rhs" if every
                        right-hand side was zero, else "tolerance").
    label             : what the solve was for (e.g. "fit round 1",
                        "q_apply round 0"); set by the caller.
    residual_history  : the running residual after every iteration
                        (single solves only; the compact records of
                        ``SceneModel.solve_records`` drop it).
    inner_iterations  : CG iterations of nested (inner) solves.
    columns           : for a batched solve (`pcg_many`), one compact
                        `CGInfo` per column, with that column's own
                        iterations, residuals, stop and verdict; empty
                        for a single solve.
    restarts          : residual-replacement restarts used (`pcg`,
                        `pcg_many`; at most ``TRUE_RESIDUAL_RESTARTS``).
    seconds           : wall time of the solve in seconds (the whole
                        `pcg` / `pcg_many` call, its true-residual
                        applications and restarts included; for a round
                        of `ridged_solve` / `ridged_solve_many`, also
                        the application of H that forms the round's
                        right-hand side).  A batched solve is timed as a
                        whole: its per-column records carry 0.0.  0.0
                        for a record that was not timed (built by hand,
                        or a folded stand-in of `SolveRecords`).
    """

    iterations: int = 0
    relative_residual: float = np.inf
    converged: bool = False
    residual_history: list = field(default_factory=list)
    inner_iterations: int = 0       # CG iterations of nested (inner) solves
    true_residual: float = np.inf
    tol: float = np.nan
    stop: str = ""
    label: str = ""
    columns: list = field(default_factory=list)
    restarts: int = 0               # true-residual restarts (residual replacement)
    seconds: float = 0.0            # wall time of the solve

    def compact(self) -> "CGInfo":
        """A copy without the residual history (per column too): the
        record kept in ``SceneModel.solve_records`` for bulk solves."""
        return replace(self, residual_history=[],
                       columns=[c.compact() for c in self.columns])

    def summary(self) -> str:
        """One line: label, stop reason, iterations, residuals, tol."""
        head = f"{self.label}: " if self.label else ""
        cols = ""
        if self.columns:
            bad = sum(not c.converged for c in self.columns)
            cols = f", {bad} of {len(self.columns)} columns not converged"
        again = (f" and {self.restarts} true-residual restart"
                 f"{'s' if self.restarts != 1 else ''}" if self.restarts else "")
        return (f"{head}stopped on {self.stop or '?'} after "
                f"{self.iterations} iterations{again}, true relative residual "
                f"{self.true_residual:.3e} (recursive {self.relative_residual:.3e}) "
                f"against tol {self.tol:.3e}{cols}")


def check_converged(info: CGInfo, *, allow_unconverged=False, label="",
                    hint="") -> CGInfo:
    """Enforce convergence of one CG record.

    Returns ``info`` unchanged when ``info.converged`` (its true residual
    is at or below its tolerance).  Otherwise raises `ConvergenceError`
    naming the solve (``label``, else ``info.label``), the stop reason,
    the iterations, the true and recursive residuals and the tolerance;
    under ``allow_unconverged=True`` it instead logs that message at
    WARNING and returns ``info`` with ``converged=False``, so that the
    caller can mark its product unconverged.  ``label`` fills
    ``info.label`` when that is empty.  ``hint``: what the caller knows
    about why such a solve fails, put in the message in place of the
    generic advice (the model-level solution-map actions at ridge 0 name
    the existence condition of an unbiased difference there, and pass
    ``allow_unconverged=False`` whatever the model's option says so that
    an unconverged ridge-0 product is refused).
    """
    if label and not info.label:
        info.label = str(label)
    if info.converged:
        return info
    msg = ("CG solve not converged (" + info.summary() + ")")
    if hint:
        msg += "; " + str(hint)
    if allow_unconverged:
        logger.warning("%s; accepted because allow_unconverged=True, the "
                       "product is marked converged=False", msg)
        info.converged = False
        return info
    if not hint:
        msg += ("; raise maxiter, loosen tol to what the operator can "
                "certify, or pass allow_unconverged=True (SceneFitConfig) to "
                "accept it with a warning")
    raise ConvergenceError(msg, info=info)


#: `SolveRecords` bounds (defaults).  KEEP: cost units of the records held
#: in full (one per record plus one per column of a batched solve; about
#: 340 bytes each).  HISTORY: records whose scalar fields are held exactly
#: (about 50 bytes each), which is the horizon within which every summary
#: of a range of records is exact.  UNCONVERGED: the most recent
#: unconverged records held in full as well.
SOLVE_RECORDS_KEEP = 4096
SOLVE_RECORDS_HISTORY = 1 << 17
SOLVE_RECORDS_UNCONVERGED = 64

_ROW = np.dtype([("iterations", np.int64), ("relative_residual", np.float64),
                 ("true_residual", np.float64), ("tol", np.float64),
                 ("converged", np.bool_), ("stop", np.int32),
                 ("label", np.int32), ("inner_iterations", np.int64),
                 ("restarts", np.int32), ("seconds", np.float64)])
_MAX_STRINGS = 1 << 16
_FOLDED_LABEL = "(folded: older than the record horizon)"


def _worse(current, value):
    """The worse of two true residuals (NaN counts as the worst)."""
    value = float(value)
    if np.isnan(current) or np.isnan(value):
        return np.nan
    return max(current, value)


class SolveRecords(Sequence):
    """The convergence record of a model's CG solves, held in bounded
    memory: ``SceneModel.solve_records``.

    It behaves like the plain list it replaces for every idiom the package
    uses: ``len(records)`` is the number of solves recorded so far (it only
    grows), ``records[i]``, ``records[mark:]`` and iteration return
    `CGInfo` records in order, and ``append`` adds one.  A consumer that
    takes ``mark = len(records)`` before a step and summarises
    ``records[mark:]`` after it (the workflow's per-step summaries, the
    photometry and whitening-check records, the Monte Carlo draws) gets the
    step's records.  What is held (the bounds are the ``SOLVE_RECORDS_*``
    module constants unless given):

    * the ``pinned`` records (the fit rounds, with their residual
      histories) in full, for good;
    * the most recent records in full, up to ``keep`` cost units (one per
      record plus one per column of a batched solve), and the most recent
      ``keep_unconverged`` unconverged records in full as well;
    * the scalar fields of the most recent ``history`` records (iterations,
      recursive and true residual, tol, converged, stop, label, inner
      iterations, restarts, seconds) exactly, in one compact array: such a
      record, once it is no longer held in full, is returned as a `CGInfo`
      rebuilt from them, without its per-column records;
    * everything older folded into one aggregate: a record in that range
      is returned as a stand-in (label "(folded: ...)", empty stop) that
      carries the folded records' worst true residual, their convergence
      (False if any folded record was unconverged), zero iterations and
      zero seconds.

    So any range of records that starts within the last ``history`` solves
    is summarised exactly (count, iterations, worst true residual,
    convergence); a range that reaches further back keeps its count exact,
    its worst residual and convergence verdict safe (they can only be
    pessimistic) and its iteration total a lower bound, and `summary_since`
    reports ``exact=False``.  The running totals behind ``converged``,
    ``unconverged`` and ``worst_true_residual`` cover every record ever
    appended.  Bounding the retained tail prevents unbounded memory
    growth during per-pixel runs of 1e4 to 1e5 solves.
    """

    def __init__(self, pinned=(), *, keep=None, history=None,
                 keep_unconverged=None):
        self._pinned = list(pinned)
        self._keep = max(1, int(SOLVE_RECORDS_KEEP if keep is None else keep))
        self._history = max(1, int(SOLVE_RECORDS_HISTORY if history is None
                                   else history))
        self._keep_bad = max(0, int(SOLVE_RECORDS_UNCONVERGED
                                    if keep_unconverged is None
                                    else keep_unconverged))
        self._full = OrderedDict()     # index -> CGInfo, the most recent records
        self._full_cost = 0
        self._bad = OrderedDict()      # index -> CGInfo, recent unconverged records
        self._rows = np.zeros(min(self._history, 256), _ROW)
        self._n = 0                    # records appended after the pinned ones
        self._strings, self._string_ix = [], {}
        self._folded = 0               # folded aggregate (older than the horizon)
        self._folded_iterations = 0
        self._folded_true = 0.0
        self._folded_relative = 0.0
        self._folded_bad = 0
        self._bad_total = 0            # running totals over every record
        self._true_max = 0.0
        for r in self._pinned:
            self._count(r)

    # -- the list surface --------------------------------------------------
    def __len__(self) -> int:
        return len(self._pinned) + self._n

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._record(i) for i in range(*index.indices(len(self)))]
        n = len(self)
        i = int(index)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError("solve record index out of range")
        return self._record(i)

    def __iter__(self):
        for i in range(len(self)):
            yield self._record(i)

    def __repr__(self) -> str:
        return (f"SolveRecords({len(self)} solves, {self._bad_total} not "
                f"converged, worst true residual {self._true_max:.3e})")

    def append(self, info: CGInfo) -> None:
        """Record one solve (the caller passes the compact record)."""
        index = len(self)
        s = self._n
        cap = self._rows.shape[0]
        if s >= cap and cap < self._history:
            grown = np.zeros(min(2 * cap, self._history), _ROW)
            grown[:cap] = self._rows           # no wrap yet: rows 0..cap-1 in order
            self._rows, cap = grown, grown.shape[0]
        pos = s % cap
        if s >= self._history:                 # the oldest row leaves the horizon
            old = self._rows[pos]
            self._folded += 1
            self._folded_iterations += int(old["iterations"])
            self._folded_true = _worse(self._folded_true, old["true_residual"])
            self._folded_relative = _worse(self._folded_relative,
                                           old["relative_residual"])
            self._folded_bad += int(not old["converged"])
        self._rows[pos] = (int(info.iterations), float(info.relative_residual),
                           float(info.true_residual), float(info.tol),
                           bool(info.converged), self._intern(info.stop),
                           self._intern(info.label), int(info.inner_iterations),
                           int(getattr(info, "restarts", 0)),
                           float(getattr(info, "seconds", 0.0)))
        self._n += 1
        self._full[index] = info
        self._full_cost += 1 + len(info.columns)
        while self._full_cost > self._keep and len(self._full) > 1:
            _, dropped = self._full.popitem(last=False)
            self._full_cost -= 1 + len(dropped.columns)
        if not info.converged and self._keep_bad:
            self._bad[index] = info
            while len(self._bad) > self._keep_bad:
                self._bad.popitem(last=False)
        self._count(info)

    # -- summaries ---------------------------------------------------------
    @property
    def converged(self) -> bool:
        """Every solve recorded so far reached its tolerance."""
        return self._bad_total == 0

    @property
    def unconverged(self) -> int:
        """How many recorded solves missed their tolerance (possible only
        under ``allow_unconverged=True``)."""
        return self._bad_total

    @property
    def worst_true_residual(self) -> float:
        """The largest true relative residual recorded so far."""
        return self._true_max

    def summary_since(self, mark: int = 0) -> dict:
        """The solves recorded since ``mark`` (a previous ``len(records)``):
        ``solves``, ``iterations`` (their total), ``true_residual_max``
        (None when there are none), ``converged`` (every one reached its
        tolerance), the finite ``tolerance_min`` / ``tolerance_max`` of
        those solves (None when empty or the range is folded), and ``exact``
        (False when the range reaches beyond the
        ``history`` horizon: the iteration total is then a lower bound and
        the worst residual and the verdict are conservative)."""
        n = len(self)
        mark = min(max(int(mark), 0), n)
        n_pin = len(self._pinned)
        iterations, bad, exact = 0, 0, True
        worst = 0.0
        tolerances = []
        for r in self._pinned[mark:]:
            if np.isfinite(r.tol):
                tolerances.append(float(r.tol))
            iterations += int(r.iterations)
            worst = _worse(worst, r.true_residual)
            bad += int(not r.converged)
        s0 = max(mark - n_pin, 0)
        first = max(self._n - self._history, 0)
        if s0 < first:                          # reaches the folded range
            exact = False
            worst = _worse(worst, self._folded_true)
            bad += self._folded_bad
            s0 = first
        if s0 < self._n:
            rows = self._rows[np.arange(s0, self._n) % self._rows.shape[0]]
            iterations += int(rows["iterations"].sum())
            worst = _worse(worst, np.max(rows["true_residual"]))
            bad += int((~rows["converged"]).sum())
            finite_tol = rows["tol"][np.isfinite(rows["tol"])]
            if finite_tol.size:
                tolerances.extend((float(finite_tol.min()), float(finite_tol.max())))
        return dict(solves=n - mark, iterations=int(iterations),
                    true_residual_max=(float(worst) if n > mark else None),
                    converged=bool(bad == 0), exact=exact,
                    tolerance_min=(min(tolerances) if exact and tolerances else None),
                    tolerance_max=(max(tolerances) if exact and tolerances else None))

    # -- internals ---------------------------------------------------------
    def _count(self, info):
        self._bad_total += int(not info.converged)
        self._true_max = _worse(self._true_max, info.true_residual)

    def _intern(self, text) -> int:
        text = str(text)
        ix = self._string_ix.get(text)
        if ix is None:
            if len(self._strings) >= _MAX_STRINGS:
                return -1
            ix = len(self._strings)
            self._strings.append(text)
            self._string_ix[text] = ix
        return ix

    def _string(self, ix) -> str:
        ix = int(ix)
        return self._strings[ix] if 0 <= ix < len(self._strings) else ""

    def _record(self, i) -> CGInfo:
        n_pin = len(self._pinned)
        if i < n_pin:
            return self._pinned[i]
        held = self._full.get(i)
        if held is None:
            held = self._bad.get(i)
        if held is not None:
            return held
        s = i - n_pin
        if s >= self._n - self._history:
            row = self._rows[s % self._rows.shape[0]]
            return CGInfo(iterations=int(row["iterations"]),
                          relative_residual=float(row["relative_residual"]),
                          converged=bool(row["converged"]),
                          inner_iterations=int(row["inner_iterations"]),
                          true_residual=float(row["true_residual"]),
                          tol=float(row["tol"]), stop=self._string(row["stop"]),
                          label=self._string(row["label"]),
                          restarts=int(row["restarts"]),
                          seconds=float(row["seconds"]))
        return CGInfo(iterations=0, relative_residual=float(self._folded_relative),
                      converged=self._folded_bad == 0,
                      true_residual=float(self._folded_true), tol=np.nan,
                      stop="", label=_FOLDED_LABEL)


def jacobi_precond(diag, lam: float, xp=None):
    r"""Jacobi preconditioner r -> r / (diag H + lam) = r / diag(H_lam),
    the diag(H_{oslash,lam}) preconditioner of paper Sec. 5.3 (H or
    H_J), guarded for lam = 0.

    The operator diagonal vanishes on mode-grid entries outside the
    retained band (and on any mode invisible to every exposure).  With
    a positive ridge the guard never fires; at lam = 0 those entries
    would produce 0/0, so they are left unpreconditioned (divisor 1).
    Note that the exact choice lam = 0 does not use this preconditioner
    (`ridged_solve`, `q_apply` and the model-level solves run
    unpreconditioned there, to reach the Moore-Penrose solution); the
    guard remains for direct callers.

    Paper
    -----
    Sec. 5.3 (sec:matfree), Static-Scene Fit.
      diag     \operatorname{diag}H_\oslash: H Eq. 28 (eq:gls-normal-equation), or H_{\rm J}
               Eq. 79 (eq:joint-normal-objects)
      lam      \lambda Eq. 117 (eq:generic-ridged-normal-matrix)
      returns  r \mapsto [\operatorname{diag}(H_{\oslash,\lambda})]^{-1}r, the Jacobi
               preconditioner of the solves of Eq. 118 (eq:static-refinement-workflow)
    Formula, Eq. 117 (eq:generic-ridged-normal-matrix):
      (H_{\oslash,\lambda})_{\alpha\beta}:=(H_{\oslash})_{\alpha\beta}+\lambda\delta_{\alpha\beta},
      \quad H_{\oslash,\lambda}\succ0
    Beyond the paper: the guard at lam = 0 (divisor 1 where
      \operatorname{diag}H_\oslash + \lambda = 0): the paper prescribes this preconditioner for
      \lambda > 0, and the package's own solves at lam = 0 run without one.
    """
    xp = np if xp is None else xp
    d = diag + lam
    safe = xp.where(d > 0, d, 1.0)
    return lambda r: r / safe


def _to_host(arr):
    return arr.get() if hasattr(arr, "get") else arr


def __getattr__(name):
    if name == "STAGNATION_FACTOR":
        raise AttributeError(
            "undula.solve.STAGNATION_FACTOR was removed: a CG solve stopped "
            "on non-positive curvature is converged only when its TRUE "
            "residual meets the tolerance (CGInfo.true_residual <= CGInfo.tol)")
    raise AttributeError(f"module 'undula.solve' has no attribute {name!r}")


def _validate_cg_controls(tol, maxiter):
    """Reject invalid controls before zero-RHS or convergence shortcuts."""
    if (not isinstance(tol, Real) or isinstance(tol, (bool, np.bool_))
            or not np.isfinite(tol) or tol <= 0):
        raise ValueError("tol must be finite and > 0")
    if (not isinstance(maxiter, Integral) or isinstance(maxiter, (bool, np.bool_))
            or maxiter < 0):
        raise ValueError("maxiter must be an integer >= 0")


def pcg(apply_op, rhs, precond=None, warm_start=None, tol=1e-9,
        maxiter=300, xp=None, label="") -> tuple[np.ndarray, CGInfo]:
    r"""Preconditioned CG for a Hermitian positive (semi)definite operator
    (see `_pcg`, which also returns the true residual vector).
    """
    x, info, _ = _pcg(apply_op, rhs, precond=precond, warm_start=warm_start,
                      tol=tol, maxiter=maxiter, xp=xp, label=label)
    return x, info


def _pcg(apply_op, rhs, precond=None, warm_start=None, tol=1e-9,
         maxiter=300, xp=None, label=""):
    r"""Preconditioned CG for a Hermitian positive (semi)definite operator.
    Returns (solution, CGInfo, true residual rhs - op(solution)): the last
    is the vector the convergence test was made on, which `ridged_solve`
    reuses to form the next refinement round's right-hand side.

    apply_op   : callable v -> op(v) on mode-grid (or pixel) arrays.
    rhs        : right-hand side.
    precond    : callable r -> M^{-1} r (default: identity).
    warm_start : optional initial iterate.  From warm_start = 0 on a
                 consistent singular system, unpreconditioned CG
                 converges to the minimum-norm (Moore-Penrose) solution;
                 a preconditioner selects the solution of minimum
                 M-norm instead, which differs by a null-space
                 component.  The exact choice of the paper (Eqs.
                 "scene-estimator" / "joint-scene-solution") is the
                 Moore-Penrose one, so the model-level solves at
                 lam = 0 pass neither a preconditioner nor a warm start.
    label      : recorded in ``CGInfo.label``.

    The recursion is the standard PCG; it stops when its running
    residual falls below ``tol`` (relative to |rhs|), after ``maxiter``
    iterations, or on non-positive curvature.  Then one extra operator
    application measures the true relative residual |rhs - op(x)|/|rhs|
    (skipped only when x = 0 was never updated from a zero start, since
    r = rhs is then exact; one more after each restart, below), and
    ``CGInfo.converged`` is ``true_residual <= tol``.  A zero right-hand side
    returns x = 0 at once (the minimum-norm solution) with
    stop="zero-rhs".  This driver records and logs (at DEBUG); it never
    raises on nonconvergence: the model-level solves apply `check_converged`.
    Invalid tolerance or iteration controls raise ValueError at entry.

    Residual replacement: when the recursion stops on its tolerance but
    the true residual is still above ``tol`` (drift of the running
    residual, float32 recursion error), the solve restarts from
    its current iterate with the TRUE residual, at most
    `TRUE_RESIDUAL_RESTARTS` times, the iterations of every restart
    counting against ``maxiter``.  A stop on curvature or on ``maxiter``
    is not restarted.  Each restart is exact CG on the same system: the
    test is not loosened, and an operator whose own accuracy floor lies
    above ``tol`` still fails.  ``CGInfo.restarts`` records how many were
    used.

    Paper
    -----
    Sec. 5.3 (sec:matfree), Static-Scene Fit: the conjugate-gradient (CG) method it prescribes, as
      a generic driver (the fit rounds of Eq. 118 (eq:static-refinement-workflow), the solution-map
      actions of Eq. 122 (eq:solution-map-action), the covariance solves of undula.photometry).
      apply_op  the action of the system matrix, e.g.
                h \mapsto (H_{\oslash,\lambda})_{\alpha\beta}h^\beta
                Eq. 119 (eq:generic-ridged-action) (Table 1 (tab:actions) actions S3, S4)
      precond   for a fit round, the Jacobi preconditioner \operatorname{diag}(H_{\oslash,\lambda})
                (`jacobi_precond`)
    Beyond the paper: the stopping rule.  Secs. 2-6 name the CG method but no tolerance: a solve
      here is converged when its TRUE relative residual |rhs - op(x)| / |rhs| is at or below tol,
      and a solve whose running residual met tol while its true one did not restarts from its
      iterate (residual replacement).
    """
    _validate_cg_controls(tol, maxiter)
    t_start = time.perf_counter()
    xp = np if xp is None else xp
    precond = (lambda r: r) if precond is None else precond
    info = CGInfo(tol=float(tol), label=str(label))
    rhs_norm = float(xp.sqrt(xp.vdot(rhs, rhs).real))
    if rhs_norm == 0.0:
        # op x = 0: x = 0 is the minimum-norm solution (the unique one
        # when op > 0); nothing to iterate
        info.stop, info.relative_residual = "zero-rhs", 0.0
        info.true_residual, info.converged = 0.0, True
        info.seconds = time.perf_counter() - t_start
        return xp.zeros_like(rhs), info, xp.zeros_like(rhs)
    if warm_start is None:
        x = xp.zeros_like(rhs)
        r = rhs.copy()
    else:
        x = warm_start.copy()
        r = rhs - apply_op(x)
    # x = 0 with r = rhs: the residual in hand is exact, no application needed
    exact = warm_start is None
    maxiter = int(maxiter)

    def run(x, r, budget):
        """One PCG recursion from (x, r) for at most ``budget`` iterations:
        returns (x, r, running residual, stop reason, iterations run)."""
        z = precond(r)
        p = z.copy()
        rz = float(xp.vdot(r, z).real)
        res = float(xp.sqrt(xp.vdot(r, r).real)) / rhs_norm
        stop = "maxiter"
        n = 0
        for it in range(budget):
            if res < tol:
                stop = "tolerance"
                break
            op_p = apply_op(p)
            p_op_p = float(xp.vdot(p, op_p).real)
            if not p_op_p > 0:
                # non-positive curvature, or a non-finite value (a NaN
                # compares False both ways, so negating '>' stops immediately)
                stop = "curvature"
                logger.debug("CG curvature %r at iteration %d; stopping", p_op_p, it)
                break
            alpha = rz / p_op_p
            x += alpha * p
            r -= alpha * op_p
            n = it + 1
            res = float(xp.sqrt(xp.vdot(r, r).real)) / rhs_norm
            info.residual_history.append(res)
            z = precond(r)
            rz_new = float(xp.vdot(r, z).real)
            if rz == 0.0:
                stop = "tolerance" if res < tol else "curvature"
                break
            p = z + (rz_new / rz) * p
            rz = rz_new
        else:
            stop = "tolerance" if res < tol else "maxiter"
        return x, r, res, stop, n

    x, r, res, stop, n = run(x, r, maxiter)
    info.iterations = n
    if n:
        exact = False
    restarts = 0
    while True:
        if exact:
            true_res, r_true = res, r
        else:
            r_true = rhs - apply_op(x)
            true_res = float(xp.sqrt(xp.vdot(r_true, r_true).real)) / rhs_norm
        if (true_res <= tol or stop != "tolerance"
                or restarts >= TRUE_RESIDUAL_RESTARTS or info.iterations >= maxiter):
            break
        restarts += 1
        logger.debug("CG %s: true residual %.3g > tol %.3g after the recursion "
                     "stopped (%s); restart %d from the current iterate",
                     label, true_res, tol, stop, restarts)
        x, r, res, stop, n = run(x, r_true, maxiter - info.iterations)
        info.iterations += n
        exact = False
        if n == 0:
            # no step was possible (curvature at once): keep the iterate
            r_true = rhs - apply_op(x)
            true_res = float(xp.sqrt(xp.vdot(r_true, r_true).real)) / rhs_norm
            break
    info.relative_residual = res
    info.stop = stop
    info.restarts = restarts
    info.true_residual = true_res
    info.converged = bool(true_res <= tol)
    # the float() of the true residual above synchronizes a device solve,
    # so this is the wall time of the whole solve
    info.seconds = time.perf_counter() - t_start
    if not info.converged:
        logger.debug("CG not converged: %s", info.summary())
    return x, info, r_true


def pcg_many(apply_many, rhs, precond=None, warm_start=None, tol=1e-9,
             maxiter=300, xp=None, label="") -> tuple[np.ndarray, CGInfo]:
    r"""Lockstep multi-RHS PCG (see `_pcg_many`, which also returns the
    true residual vectors)."""
    x, info, _ = _pcg_many(apply_many, rhs, precond=precond, warm_start=warm_start,
                           tol=tol, maxiter=maxiter, xp=xp, label=label)
    return x, info


def _pcg_many(apply_many, rhs, precond=None, warm_start=None, tol=1e-9,
              maxiter=300, xp=None, label=""):
    r"""Lockstep multi-RHS PCG: solve op x_m = rhs_m for a batch of
    right-hand sides ``rhs`` (leading axis M) with ONE batched operator
    application per iteration.

    Each column carries its own alpha, beta, and residual, so its
    iterates are exactly those of a standalone `pcg` run; a column that
    reaches its tolerance (or hits nonpositive curvature) is frozen
    (alpha = 0) while the rest continue.  The batched application costs
    far less than M single ones (n_trans NUFFT plans, stacked FFTs), and
    random right-hand sides converge at nearly the same rate, so little
    work is wasted on frozen columns.  This is the engine of the
    Monte-Carlo covariance route (``undula.mc``).

    Convergence is recorded per column exactly as `pcg` does it: one
    extra batched application after the loop gives every column's TRUE
    relative residual, and a column is converged when that is at or
    below ``tol``; a zero column returns zero
    (stop "zero-rhs").  Returns (solutions, CGInfo, true residuals): the
    aggregate record (``relative_residual`` and ``true_residual`` the WORST
    column, ``converged`` requires every column) with one compact
    per-column record in ``CGInfo.columns``, and the residual vectors
    rhs - op(solutions) the test was made on.

    Residual replacement: when the recursion stops on its tolerance but
    the true residual is still above ``tol`` (drift of the running
    residual, float32 recursion error), the solve restarts from
    its current iterate with the TRUE residual, at most
    `TRUE_RESIDUAL_RESTARTS` times, the iterations of every restart
    counting against ``maxiter``.  A stop on curvature or on ``maxiter``
    is not restarted.  Each restart is exact CG on the same system: the
    test is not loosened, and an operator whose own accuracy floor lies
    above ``tol`` still fails.  ``CGInfo.restarts`` records how many were
    used.

    Paper
    -----
    Sec. 5.3 (sec:matfree), Static-Scene Fit: the CG method it prescribes, for a batch of
      right-hand sides in lockstep (the batched solution-map actions of
      Eq. 122 (eq:solution-map-action) behind the Monte Carlo propagation of
      Sec. 5.7 (sec:monte-carlo)).
      apply_many  the action of the system matrix on a batch, e.g. H_{\oslash,\lambda}
                  Eq. 119 (eq:generic-ridged-action)
      rhs         a batch of right-hand sides (leading axis), each solved on its own
    Beyond the paper: the stopping rule, per column, as in `pcg`.
    """
    _validate_cg_controls(tol, maxiter)
    t_start = time.perf_counter()
    xp = np if xp is None else xp
    precond = (lambda r: r) if precond is None else precond
    axes = tuple(range(1, rhs.ndim))
    sh = (-1,) + (1,) * (rhs.ndim - 1)        # broadcast shape of scalars

    def dots(a, c):
        return xp.sum(xp.conj(a) * c, axis=axes).real

    rhs_norm_raw = xp.sqrt(dots(rhs, rhs))
    zero = rhs_norm_raw == 0
    rhs_norm = xp.where(rhs_norm_raw > 0, rhs_norm_raw, 1.0)
    if warm_start is None:
        x = xp.zeros_like(rhs)
        r = rhs.copy()
    else:
        x = warm_start.copy()
        if bool(zero.any()):
            x[zero] = 0          # a zero column's solution is exactly zero (as in `pcg`)
        r = rhs - apply_many(x)
    maxiter = int(maxiter)
    res = xp.sqrt(dots(r, r)) / rhs_norm
    active = res >= tol
    # columns stopped by curvature; a column that is non-finite from the
    # start can never iterate and is recorded as such, not as "tolerance"
    curv = ~xp.isfinite(res)
    col_iters = xp.zeros(res.shape, dtype=int)
    info = CGInfo(tol=float(tol), label=str(label))
    moved = warm_start is not None
    restarts = 0
    while True:
        z = precond(r)
        p = z.copy()
        rz = dots(r, z)
        while info.iterations < maxiter:
            if not bool(active.any()):
                break
            op_p = apply_many(p)
            p_op_p = dots(p, op_p)
            bad = ~(p_op_p > 0) & active          # curvature or non-finite: freeze
            if bool(bad.any()):
                logger.debug("batched CG: %d columns hit nonpositive curvature "
                             "at iteration %d; freezing them", int(bad.sum()),
                             info.iterations)
                active = active & ~bad
                curv = curv | bad
            alpha = xp.where(active,
                             rz / xp.where(p_op_p > 0, p_op_p, 1.0), 0.0)
            x += alpha.reshape(sh) * p
            r -= alpha.reshape(sh) * op_p
            moved = True
            res = xp.sqrt(dots(r, r)) / rhs_norm
            col_iters = xp.where(active, col_iters + 1, col_iters)
            active = active & (res >= tol)
            info.iterations += 1
            z = precond(r)
            rz_new = dots(r, z)
            beta = xp.where(active & (rz != 0),
                            rz_new / xp.where(rz != 0, rz, 1.0), 0.0)
            p = z + beta.reshape(sh) * p
            rz = rz_new
        if moved:
            r_true = rhs - apply_many(x)
            true = xp.sqrt(dots(r_true, r_true)) / rhs_norm
        else:
            r_true = r
            true = res              # x = 0 from a zero start: r = rhs is exact
        true = xp.where(zero, 0.0, true)
        redo = (~zero) & (true > tol) & (~curv) & (~active)
        if (not bool(redo.any()) or restarts >= TRUE_RESIDUAL_RESTARTS
                or info.iterations >= maxiter):
            break
        restarts += 1
        logger.debug("batched CG %s: %d columns above tol by their true residual; "
                     "restart %d from the current iterates", label,
                     int(redo.sum()), restarts)
        r = xp.where(redo.reshape(sh), r_true, r)
        res = xp.where(redo, true, res)
        active = redo
    res_h = np.asarray(_to_host(res), float)
    true_h = np.asarray(_to_host(true), float)
    iters_h = np.asarray(_to_host(col_iters), int)
    zero_h = np.asarray(_to_host(zero), bool)
    curv_h = np.asarray(_to_host(curv), bool)
    active_h = np.asarray(_to_host(active), bool)
    stops = []
    for m in range(res_h.size):
        if zero_h[m]:
            s = "zero-rhs"
        elif curv_h[m]:
            s = "curvature"
        elif active_h[m]:
            s = "maxiter"
        else:
            s = "tolerance"
        stops.append(s)
        info.columns.append(CGInfo(
            iterations=int(iters_h[m]), relative_residual=float(res_h[m]),
            converged=bool(true_h[m] <= tol), true_residual=float(true_h[m]),
            tol=float(tol), stop=s, label=f"{label}[{m}]" if label else f"[{m}]"))
    info.relative_residual = float(res_h.max()) if res_h.size else 0.0
    info.true_residual = float(true_h.max()) if true_h.size else 0.0
    info.converged = bool(all(c.converged for c in info.columns))
    info.restarts = restarts
    if "maxiter" in stops:
        info.stop = "maxiter"
    elif "curvature" in stops:
        info.stop = "curvature"
    elif stops and all(s == "zero-rhs" for s in stops):
        info.stop = "zero-rhs"
    else:
        info.stop = "tolerance"
    # the host copies above synchronize a device solve; the columns share
    # the batched applications, so only the batch is timed
    info.seconds = time.perf_counter() - t_start
    if not info.converged:
        logger.debug("batched CG not converged: %s", info.summary())
    return x, info, r_true


def ridged_solve(apply_H, rhs, lam, precond=None, refine=0, tol=1e-9,
                 maxiter=300, xp=None, label="ridged solve",
                 on_round=None, verbose=True) -> tuple[np.ndarray, list[CGInfo]]:
    r"""The regularized static-scene workflow of Eq.
    "static-refinement-workflow" (Eq. "static-refinement" /
    "joint-refinement"): the initial ridged solve H_lam fhat_0 = rhs from
    zero, then k = `refine` refinement rounds.

    Round iota >= 1 is solved for its INCREMENT:
    r_iota = rhs - H fhat_{iota-1} (formed from the true residual the
    preceding round's convergence test already computed,
    r_iota = r + lam delta, instead of one more application of the
    unridged operator), H_lam delta = r_iota by CG from zero with the
    tolerance relative to |r_iota|, fhat_iota = fhat_{iota-1} + delta.
    This is exactly the round H_lam fhat_iota = rhs + lam fhat_{iota-1} of the
    paper, started from the preceding iterate as Sec. 5.3 prescribes
    (the CG iterates of delta from zero are those of fhat_iota from
    fhat_{iota-1}); judging the tolerance relative to |r_iota| rather
    than |rhs| prevents a warm-started round from stopping after zero
    iterations when lam |fhat| is already below tol |rhs|, and keeps the
    fit identical to the solution-map action.

    With an arbitrary coefficient vector g in place of rho_oslash this
    is the solution-map action of Eq. "solution-map-action",
    Q_{lam,k} g; `q_apply` and ``SceneModel.q_apply`` call it that way,
    so the fit and the map are one computation.

    lam = 0 (the exact choice): the solve runs without a preconditioner
    (``precond`` is ignored) from zero, which reaches the Moore-Penrose
    solution H^+ rhs of Eqs. "scene-estimator" / "joint-scene-solution"
    for rhs in Range(H), and the refinement rounds are skipped
    (Q_{0,k} = H^+: each would add H^+ (rhs - H H^+ rhs) = 0).

    apply_H  : callable for the UNridged operator H_oslash (H for the
               reference-only construction, H_J for the joint one).
    rhs      : the right-hand side rho_oslash (rho or rho_J), formed once
               by the caller (Eq. "matfree-rhs"); with an arbitrary g in
               its place this is the solution-map action of Eq.
               "solution-map-action".
    label    : prefix of each round's ``CGInfo.label`` ("<label> round
               iota").
    on_round : optional callable applied to each round's CGInfo as soon
               as the round ends (the model-level fit passes
               `check_converged` there, so an unconverged round raises
               before the next round runs).
    verbose  : True (the fit): each round is logged at INFO.  False (the
               solution-map actions, run thousands of times by the
               covariance products): at DEBUG.
    Returns (fhat_{lam,k}, list of CGInfo, one per round that ran).  Each
    round's ``CGInfo.seconds`` is its wall time.  A round that ran zero iterations is
    logged (at WARNING when its right-hand side was not zero and
    ``verbose``).

    Paper
    -----
    Sec. 5.3 (sec:matfree), Static-Scene Fit.
      apply_H  the unridged action h \mapsto (H_\oslash)_{\alpha\beta}h^\beta
               Eq. 120 (eq:static-matrix-free-action) (H: Table 1 (tab:actions) action S1;
               H_{\rm J}: S2)
      rhs      (\rho_\oslash)_\alpha, formed once by the caller Eq. 121 (eq:matfree-rhs); an
               arbitrary g_\alpha in its place gives the solution-map action
               Eq. 122 (eq:solution-map-action)
      lam      \lambda Eq. 117 (eq:generic-ridged-normal-matrix); lam = 0 is the exact choice
               Q_+ = H^+ Eq. 29 (eq:scene-estimator) (H_{\rm J}^+,
               Eq. 80 (eq:joint-scene-solution)): one unpreconditioned solve from zero, the rounds
               skipped
      precond  the Jacobi preconditioner \operatorname{diag}(H_{\oslash,\lambda}) (ignored at
               lam = 0)
      refine   k, the number of refinement steps Eq. 118 (eq:static-refinement-workflow) (the
               rounds of Eq. 31 (eq:static-refinement); joint Eq. 82 (eq:joint-refinement))
      returns  \widehat{f}_{\oslash,\lambda,k}^{\,\alpha}
               =Q_{\oslash,\lambda,k}^{\alpha\beta}(\rho_\oslash)_\beta
               Eq. 116 (eq:generic-regularized-fit) (Table 1 (tab:actions) actions S5, S6 with g in
               place of \rho_\oslash), and one CG record per round
    Formula, Eq. 118 (eq:static-refinement-workflow):
      (H_{\oslash,\lambda})_{\alpha\beta}\widehat f_{\oslash,\lambda,0}^{\,\beta}
        =(\rho_{\oslash})_\alpha,
      (H_{\oslash,\lambda})_{\alpha\beta}\widehat f_{\oslash,\lambda,\iota}^{\,\beta}
        =(\rho_{\oslash})_\alpha
        +\lambda\delta_{\alpha\beta}\widehat f_{\oslash,\lambda,\iota-1}^{\,\beta},
        \quad \iota=1,\ldots,k
    Beyond the paper: the stopping rule.  Each round \iota \ge 1 is solved for its increment from
      zero, which runs the CG iterates of the printed round started from the preceding iterate, and
      its tolerance is judged on the true residual relative to the increment's right-hand side;
      Secs. 2-6 name the CG method but no tolerance.
    """
    xp = np if xp is None else xp
    lam = float(lam)

    def apply_ridged(coeff):
        return apply_H(coeff) + lam * coeff

    if lam == 0:
        precond = None               # Moore-Penrose
    infos = []
    x, info, r_true = _pcg(apply_ridged, rhs, precond=precond, tol=tol,
                           maxiter=maxiter, xp=xp, label=f"{label} round 0")
    _log_round(0, info, verbose)
    infos.append(info)
    if on_round is not None:
        on_round(info)
    if lam == 0:
        if int(refine) > 0 and verbose:
            logger.info("lam = 0 (the exact choice): the %d refinement "
                        "round(s) are skipped, Q_{0,k} = H^+ (Eqs. "
                        "\"scene-estimator\" / \"joint-scene-solution\")",
                        int(refine))
        return x, infos
    delta = x                                     # the solution of the round just solved
    for iota in range(1, int(refine) + 1):
        t_round = time.perf_counter()
        # rho - H fhat_{iota-1}, WITHOUT another application of H: the round
        # just solved left its true residual r = b - H_lam delta (the vector
        # its convergence test was made on), and
        #   rho - H fhat_{iota-1} = r + lam delta
        # (for iota = 1: b = rho, delta = fhat_0; afterwards b is the
        # preceding round's right-hand side and fhat gained delta)
        r_iota = r_true + lam * delta
        delta, info, r_true = _pcg(apply_ridged, r_iota, precond=precond, tol=tol,
                                   maxiter=maxiter, xp=xp,
                                   label=f"{label} round {iota}")
        x = x + delta                             # fhat_iota = fhat_{iota-1} + delta
        info.seconds = time.perf_counter() - t_round
        _log_round(iota, info, verbose)
        infos.append(info)
        if on_round is not None:
            on_round(info)
    return x, infos


def ridged_solve_many(apply_H_many, rhs, lam, precond=None, refine=0,
                      tol=1e-9, maxiter=300, xp=None, label="ridged solve",
                      on_round=None, verbose=False
                      ) -> tuple[np.ndarray, list[CGInfo]]:
    r"""`ridged_solve` for a BATCH of right-hand sides ``rhs`` (leading
    axis M), in lockstep through a batched operator: every round is one
    `pcg_many` call, round 0 from zero and round iota >= 1 for its
    increment r_iota = rhs - H fhat_{iota-1}, with one tolerance per
    column.  Per column the iterates are those of a standalone
    `ridged_solve` (up to the summation order of the batched
    application), so with g in place of rho it applies the solution map
    of Eq. "solution-map-action" to every column (the batched route of
    the Monte Carlo draws, ``SceneModel.q_apply_many``).
    lam = 0: unpreconditioned from zero, rounds skipped.

    apply_H_many : callable for the UNridged operator on a batch.
    Other arguments as in `ridged_solve` (``verbose`` defaults to False:
    rounds at DEBUG).  Returns (solutions, list of batched CGInfo, one
    per round, each with its per-column records).

    Paper
    -----
    Sec. 5.3 (sec:matfree), Static-Scene Fit.
      apply_H_many  the unridged action of H_\oslash on a batch
                    Eq. 120 (eq:static-matrix-free-action)
      rhs           a batch of coefficient vectors g_\beta, each in place of \rho_\oslash
                    Eq. 122 (eq:solution-map-action)
      lam           \lambda Eq. 117 (eq:generic-ridged-normal-matrix) (lam = 0: Q_+ = H^+, as in
                    `ridged_solve`)
      refine        k Eq. 118 (eq:static-refinement-workflow)
      returns       Q_{\oslash,\lambda,k}^{\alpha\beta}g_\beta for every column
                    (Table 1 (tab:actions) actions S5, S6) Eq. 122 (eq:solution-map-action), and
                    one batched CG record per round
    Formula, Eq. 122 (eq:solution-map-action):
      Q_{\oslash,\lambda,k}^{\alpha\beta}g_\beta
        =\widehat f_{\oslash,\lambda,k}^{\,\alpha}\Bigr|_{\rho_{\oslash}\to g}
    Beyond the paper: the stopping rule, per column, as in `ridged_solve`.
    """
    xp = np if xp is None else xp
    lam = float(lam)

    def apply_ridged_many(batch):
        return apply_H_many(batch) + lam * batch

    if lam == 0:
        precond = None               # Moore-Penrose
    infos = []
    x, info, r_true = _pcg_many(apply_ridged_many, rhs, precond=precond, tol=tol,
                                maxiter=maxiter, xp=xp, label=f"{label} round 0")
    _log_round(0, info, verbose)
    infos.append(info)
    if on_round is not None:
        on_round(info)
    if lam == 0:
        return x, infos
    delta = x
    for iota in range(1, int(refine) + 1):
        t_round = time.perf_counter()
        # rho - H fhat_{iota-1} per column, from the true residual of the round
        # just solved (see `ridged_solve`): no extra application of H
        r_iota = r_true + lam * delta
        delta, info, r_true = _pcg_many(apply_ridged_many, r_iota, precond=precond,
                                        tol=tol, maxiter=maxiter, xp=xp,
                                        label=f"{label} round {iota}")
        x = x + delta
        info.seconds = time.perf_counter() - t_round
        _log_round(iota, info, verbose)
        infos.append(info)
        if on_round is not None:
            on_round(info)
    return x, infos


def _log_round(iota, info, verbose=True):
    level = logging.INFO if verbose else logging.DEBUG
    if info.iterations == 0:
        if info.stop == "zero-rhs":
            logger.log(level, "%s: zero CG iterations -- its right-hand side "
                       "is exactly zero (zero data), so the round is exactly "
                       "a no-op", info.label or f"round {iota}")
        else:
            logger.log(logging.WARNING if verbose else logging.DEBUG,
                       "%s: zero CG iterations with a nonzero right-hand "
                       "side (%s)", info.label or f"round {iota}",
                       info.summary())
    else:
        logger.log(level, "%s: %d iterations, true rel res %.2e (stop: %s)",
                   info.label or f"round {iota}", info.iterations,
                   info.true_residual, info.stop)


def q_apply(apply_H, v, lam, k, precond=None, tol=1e-9, maxiter=300,
            xp=None, records=None):
    r"""Apply the regularized solution map Q_{lam,k} to a vector v (Table
    1 action S5; S6 when apply_H is H_J), exactly as Eq.
    "solution-map-action" prescribes: the scheme of Eq.
    "static-refinement-workflow" rerun with v in place of rho_oslash,
    i.e. `ridged_solve` (round 0 from zero, then k rounds, each solved
    for its increment), with Q_{lam,k} = H_lam^{-1} sum_{iota<=k}
    (lam H_lam^{-1})^iota (Eq. "regularized-reconstruction") as its
    closed form.  For k = 0 this is the resolvent H_lam^{-1} v.  With
    v = rho_oslash and the fit's operator, preconditioner, tolerance and
    iteration cap it IS the fit (unlike summing the power series term by
    term, whose later solves do not correct earlier CG error).

    lam = 0 (the exact choice): Q_{0,k} = H^+ (Eqs. "scene-estimator" /
    "joint-scene-solution"): one solve of H x = v WITHOUT a
    preconditioner from zero (the Moore-Penrose solution for v in
    Range(H)); the refinement rounds are skipped.  For v outside
    Range(H) (the existence condition Null(A) in Null(B) fails for the
    exposure behind v) plain CG cannot reach H^+ v: its true residual is
    at least |P_Null(H) v| / |v| and the iterate may diverge; the record
    is unconverged, and the model level refuses the product.

    records : optional list; every round's CGInfo is also appended to it.

    Returns (Q v, records): ``records`` is the list of `CGInfo`, one per
    round that ran (labels "q_apply round iota"), each with its true
    residual, verdict and wall time.  Like `pcg` it records and never
    raises; apply
    `check_converged` to each record to enforce convergence.

    Paper
    -----
    Sec. 5.3 (sec:matfree), Static-Scene Fit.
      apply_H  the unridged action of H_\oslash Eq. 120 (eq:static-matrix-free-action)
      v        g_\beta, a coefficient vector in place of \rho_\oslash
               Eq. 122 (eq:solution-map-action)
      lam      \lambda Eq. 117 (eq:generic-ridged-normal-matrix); lam = 0: Q_+ = H^+
               Eq. 29 (eq:scene-estimator) (H_{\rm J}^+, Eq. 80 (eq:joint-scene-solution)), reached
               only for g \in \operatorname{Range}(H_\oslash), which holds for every
               g = B^\dagger(\cdot) of a science exposure iff Eq. 26 (eq:null-inclusion) holds
               (joint: Eq. 107 (eq:joint-exact-cancellation-condition)); otherwise the record shows
               an unconverged solve
      k        k Eq. 118 (eq:static-refinement-workflow)
      returns  Q_{\oslash,\lambda,k}^{\alpha\beta}g_\beta (Table 1 (tab:actions) actions S5, S6;
               closed form Eq. 32 (eq:regularized-reconstruction), joint
               Eq. 83 (eq:joint-solution-map)), and one CG record per round
    Formula, Eq. 122 (eq:solution-map-action):
      Q_{\oslash,\lambda,k}^{\alpha\beta}g_\beta
        =\widehat f_{\oslash,\lambda,k}^{\,\alpha}\Bigr|_{\rho_{\oslash}\to g}
    Beyond the paper: the stopping rule, as in `ridged_solve`.
    """
    x, infos = ridged_solve(apply_H, v, lam, precond=precond, refine=int(k),
                            tol=tol, maxiter=maxiter, xp=xp, label="q_apply",
                            verbose=False)
    if records is not None:
        records.extend(infos)
    return x, infos
