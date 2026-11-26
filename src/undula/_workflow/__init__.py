"""The pieces of the level-2 workflow, `undula.workflow`.

``configuration`` (the product lists, `ExposureSpec`, `WorkflowConfig`),
``loading`` (the exposures, PSF families, tile and positions), ``output``
(the run directory and the per-step records) and ``stages`` (every step after
the fit).  The runs, `run_reference_only` and `run_joint`, are in
`undula.workflow`, which re-exports every name defined here: import from
there.  This package imports nothing itself, so importing one piece does not
import `undula.workflow`.
"""
