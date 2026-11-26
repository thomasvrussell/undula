"""The shared production policy record.

The fixed operating settings that production pipelines share, so callers
stay aligned on solver tolerances, the numerical-transport contract,
whitening probing, Monte-Carlo sizes, and the packed/streams route.

Consumers compare the policy with their local settings using the
following `WorkflowConfig` field mapping.

    tol                    -> the resolved fit tolerance (``resolved_tol``)
    diagnostic_tol         -> ``resolved_diagnostic_tol``
    diagnostic_precision   -> ``diagnostic_precision``
    fitted_scene_bias_noise, leverage_n_mc, whitening_check, bias_cap,
    n_probe, probe_spacing_ratio, xi_c_leakage,
    psf_transport_rank, psf_transport_grid, psf_transport_tol, gpu_streams
                           -> the same field names
    real_structure         -> ``packed_transforms``
    background_check       -> ``background_whitening_check``
    operator_check         -> no ``WorkflowConfig`` field: the opt-in operator
                              checks are a consumer-side choice (UNDULA's own
                              packed-input monitor, `undula.operators.
                              check_packed`, always runs in the workflow)

Project-specific settings are deliberately NOT in the record: L, cutoff,
ridge, refine, maxiter, xi_c, window, selections, positions.
"""
from __future__ import annotations

PRODUCTION_2026_10_08 = dict(
    psf_transport_rank=5,
    psf_transport_grid=17,
    psf_transport_tol=2e-3,
    tol=1e-9,
    diagnostic_tol=1e-3,
    diagnostic_precision="double",
    fitted_scene_bias_noise=True,
    leverage_n_mc=16,
    whitening_check=False,
    operator_check=False,
    background_check=False,
    bias_cap=False,
    n_probe=2,
    probe_spacing_ratio=2.5,
    xi_c_leakage=0.01,
    real_structure=True,
    gpu_streams=2,
)


def check_policy(values: dict, *, ignore=()) -> list[str]:
    """Compare ``values`` against the production record; return mismatches.

    ``values`` maps policy names to the consumer's effective settings (after
    any local-name mapping and tolerance resolution the consumer performs).
    A missing key is a mismatch unless the key is in ``ignore`` -- ignoring a
    policy key must be explicitly named in the check call.
    """
    skipped = set(ignore)
    mismatches = []
    for key, expected in PRODUCTION_2026_10_08.items():
        if key in skipped:
            continue
        if key not in values:
            mismatches.append(f"{key}: missing (production policy {expected!r})")
        elif values[key] != expected:
            mismatches.append(
                f"{key}: {values[key]!r} != production policy {expected!r}")
    return mismatches
