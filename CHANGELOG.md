# Changelog

## 0.6.2 (2026-11-28)

Input-unit and joint-photometry boundary guards; the paper's four demonstrations and numerical
results are unchanged.

- Surface-brightness units (`flux_to_jy`, `WorkflowConfig.bunit`, and workflow photometry unit
  conversion) are parsed with case-sensitive SI prefixes so `mJy/sr` is never treated as `MJy/sr`,
  and `read_level2` / `workflow` check each exposure's `SCI`, `ERR` and `VAR_*` FITS `BUNIT`
  headers against the declared surface-brightness unit before fitting.
- Public calibrated photometry and retention routines (`measure_flux`, `support_weight`,
  `physical_retention`, `transformed_weight`) refuse off-position requests on a joint-fit member
  exposure, requiring a fit that protects the candidate position before quoting its flux.

## 0.6.1 (2026-11-28)

Examples only; the `undula` package is unchanged apart from `__version__`, and no numerical
result or figure changes.

- Parallel effective-PSF preparation with in-memory node deduplication across exposures in
  `examples/undula_examples.py` (both the Roman WFI array route and the JWST Level-2 workflow
  helper), and a CPU worker cap (`avail // 4`) that keeps parallel PSF-response builds from
  oversubscribing FINUFFT's OpenMP threads on an 8-core machine.
- `report()` and the four notebooks print `load & ePSF prep` separately from `PSF responses`
  and `core`, matching the stage boundary of Figure 6 of Hu et al. (2026); the saved GPU
  notebook outputs are re-run cleanly on 0.6.1.
- `README.md` and `examples/README.md` report the core (`init + fit + whitening + photometry`)
  and delivered-difference times alongside the uncached start-of-run setup.

## 0.6.0 (2026-11-28)

**The paper's results.** The four demonstrations of Hu et al. (2026) were run on 2026-11-24;
releases 0.5.1 and 0.5.2 reproduce them. This release gives the same products as 0.5.2: on the
paper's 512-pixel tiles the delivered difference images, the whitening kernels and the photometry
agree to rounding (a relative difference of 1e-14 or less on an NVIDIA A100).

**Names follow the paper.** Each old name raises an error that gives the new one.

| 0.5.2 | 0.6.0 |
| --- | --- |
| `whitened_image(diff, local_covariance)` | `delivered_difference(diff, kernels)` |
| `LocalCovariance`, `probe_local_covariance` | `WindowKernels`, `sample_window_kernels` |
| `WhiteningTransform.local_covariance`; argument `local_covariance=` | `.kernels`; `kernels=` |
| `DifferenceResult.fitted_position` | `DifferenceResult.x_adopted` |
| `gram_apply`, `gram_apply_many`, `gram_diag` | `normal_term_apply`, `normal_term_apply_many`, `normal_term_diag` |
| `ConstantTransfer(kernel=, kernel_radius=, kernel_step=)`, the same for `VaryingTransfer`; `kernel_samples`, `has_kernel` | `epsf=`, `epsf_radius=`, `epsf_step=`; `epsf_samples`, `has_epsf` |
| `profile_factor`, `exact_profile_factor` | `centered_transfer`, `exact_centered_transfer` |
| `TileDefinition.pixel_scale`, `tile_definition(pixel_scale=)`, `plane_pixel_sr` | `plane_scale`, `plane_unit_sr` |
| workflow summary keys `nuisance`, `tile.plane_pixel_sr` | `triplet_columns`, `tile.plane_unit_sr` |

**Changed behaviour.**

- In the joint construction the whitening probes keep off the adopted transient position: probe
  pixels within `transient_exclusion_radius` of it are skipped (new option of
  `sample_window_kernels` and `WorkflowConfig`; default 1.5 times the 1e-3 footprint of the
  adopted template, at least 4 plane units; `0` switches it off). No probe of the paper's
  demonstrations moves. On a small tile whose single window is centred on the transient, the
  first probe used to be the transient's pixel, whose covariance column is not a background
  column: on the 128-pixel CPU tile of the Roman joint example the blank-sky scatter of the
  delivered difference was 0.71 and is now 1.01.
- Defaults: `SceneFitConfig.ridge` and `WorkflowConfig.ridge` are 0.004 (they were 1e-6);
  `WorkflowConfig.L` is 256 (it was 192). Pass the old values to reproduce an earlier run that
  relied on the defaults.
- The workflow records the `bias_cap` step as skipped when the option is off.
- The warning about slow exact-covariance solves on a large tile is given when such a solve runs,
  no longer whenever a covariance object is built.

**Documentation.**

- The point-source residual sweep (`bias_cap`, `worst_point_source_residual`) is labelled "beyond
  the paper": the paper no longer has that section.
- `difference_bias` and the `bias_fitted_scene` rows are described as a fitted-scene diagnostic of
  Eq. 153, which does not measure the bias.
- Equation and section numbers follow the paper's current numbering.
- The README shows the UNDULA logo again.

## 0.5.2 (2026-11-26)

Four notebooks in `examples/` run the paper's demonstrations step by step. The package source is
that of 0.5.1.

## 0.5.1 (2026-11-26)

Examples that reproduce the paper's four demonstrations (`examples/run_example.py`).
`undula.local_stationary_whitening` became `undula.whitening`; the exact whitening moved to
`undula.exact_whitening`.
