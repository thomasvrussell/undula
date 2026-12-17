# Changelog

## 0.7.8 (2026-12-17)

The estimator, local-stationary whitening, photometry and scientific results are unchanged.

- `_numpy_uses_openblas` now treats generic BLAS wrappers (`blas` / `cblas`, such as Linux
  conda-forge NumPy builds linking OpenBLAS at runtime) conservatively as OpenBLAS while
  continuing to recognize explicit non-OpenBLAS backends (`accelerate`, `mkl`, `blis`).
- `whitening_residual` and `whitening_check` now honor explicit `transform.output_valid`
  masks (intersected with the native science validity mask) when validating and sampling
  check pixels, masking residual images, and computing off-diagonal statistics.
- `support_weight` now validates science-grid shape and `output_valid` before computing the
  transformed template footprint, raising a clear `ValueError` for cropped transforms.
- Fixed a retry deadlock in `examples/undula_examples.py` (`RomanArrays._prepare_roman_grid_cached`)
  where a failure during serial PSF node preparation (`UNDULA_CPU_THREADS=1`) left unstarted
  placeholder futures in the node cache; clarified headline elapsed-time annotations in
  `report()` when optional leverage or Monte Carlo map stages are listed separately.
- Added `finufft>=2.2` to the `dev` extra, expanded CPU regression tests, and clarified
  CUDA 12 runtime requirements, GPU host-worker scope, and FITS weight `NaN` zero-filling
  in the documentation.

## 0.7.7 (2026-12-17)

The estimator, local-stationary whitening, photometry and scientific results are unchanged.

- `NoiseEnsemble.variance_map` and `NoiseEnsemble.covariance_disk` now honor explicit
  `output_valid` masks, and `support_weight` excludes those masked pixels from
  `details["support"]` and `details["npix"]`.
- `NoiseEnsemble.flux_variance` now rejects unprotected off-position queries on joint-fit
  member exposures, `write_products` consumes one-shot `select` iterators once, and the
  startup banner renders `undula.__version__` dynamically.
- NumPy builds backed by Apple Accelerate are no longer misidentified as OpenBLAS, and the
  example PSF preparation, JWST exposure loading, and response prebuilding respect
  `build_thread_count()` on CPU.
- The four example notebooks now default to `BACKEND = "cpu"` (`128 × 128` tile) with
  `OMP_NUM_THREADS=1` and `UNDULA_CPU_THREADS=8`, with refreshed CPU outputs.
- Added data-free CPU regression tests to CI and updated the co-author list in `CITATION.cff`.

## 0.7.6 (2026-12-15)

`undula.exact_whitening` was removed from the public package. The estimator,
local-stationary whitening, photometry and scientific results are unchanged.
Transformed certification solves in `measure_flux` and `transformed_weight`
now share the native solver's warning above 5,000 retained modes, issued once
per `DifferenceResult`.

Photometry and `NoiseEnsemble` now accept `"identity"` wherever `None` selects
the native frame. `support_weight` skips identity maps that retain every valid
science pixel. Explicit operators keep their delivered masks, variance frame
and Monte Carlo baseline solves.

## 0.7.5 (2026-12-12)

The compilation and application of the PSF responses, local whitening and photometry use
less working storage. The estimator, the rank selection and the stopping rule of the
conjugate-gradient solves are unchanged.

- On a Cartesian lattice the WCS offset vector and the weights of a bounded PSF field
  are interpolated along the two axes. Only the samples of a stamp enter the field lookup.
  Identical contiguous grids of stamps share one read-only copy. Each CPU thread of a
  response build reuses its FINUFFT plan across nodes.
- The thin SVD of the sampled responses runs alongside the independent midpoint probes
  on the threads of the build. When only a subset of the modes enters the SVD, the right
  factor is released at once. The basis on the full band is still obtained from the
  selected rows as in 0.7.4.
- At the two mode-grid sizes of the 512 × 512 examples the default GPU sub-batch holds
  three transforms, the three pairs of a rank-five response. `UNDULA_GPU_MAX_TRANS`
  still sets the limit explicitly. A single-transform plan is built on first use. The
  packed actions work on at most two right-hand sides at a time and release the original
  device grids once the Hermitian grids are in hand.
- Whitening runs on the CPU for sets of at most eight windows. For larger sets the
  first two calls to the transform or its adjoint also run on the CPU. Subsequent calls use
  batched FFTs on the GPU when available. The windows are added in their original
  order. For photometry on a support, only windows meeting that support contribute to
  the projected action and its adjoint. The blend weights are those of the full image.
  The template and its two position derivatives are reused at the same position.
- On the CPU, independent exposures with compiled responses can be set up together.
  The physical covariance terms and the filters of separate windows also run on the
  threads of the CPU actions. Each sum is taken in its original order.

## 0.7.4 (2026-12-11)

The one-time compilation of the PSF responses is faster and needs less memory; no result changes.
On the CPU every product is the 0.7.3 product bit for bit; on a GPU the products agree with those
of 0.7.3 as two 0.7.3 runs agree with each other.

- The exact transport of a gridded PSF now runs on its own threads. Its nodes are independent
  (each is one transform of that node's kernel samples), so the three passes over them, and the
  evaluation of the map Gamma on the build's fine lattice, are spread over the threads of the
  build, and the rows are assembled in node order. This continues the 0.7.0 change, which put
  every host transform on one FINUFFT thread and left the parallelism to a caller's worker pool,
  one exposure per worker: the parallelism now sits inside the build, so a fit that builds its
  exposures' responses one after another gets it too. The number of threads follows the rule of
  the CPU operator actions: none unless BLAS is confined (`OPENBLAS_NUM_THREADS=1`), then
  `UNDULA_CPU_THREADS`, else the outer team of `OMP_NUM_THREADS`, else eight
  (`undula.response.build_thread_count`). With `UNDULA_CPU_THREADS=1` or a user-supplied ePSF
  callable the build stays on the calling thread as in 0.7.3.
- With a budget above one thread, one gridded build uses the full budget on the CPU and two
  share it on the GPU (`undula.response.BUILDS_AT_ONCE`). A caller's worker pool therefore no longer
  holds one set of fine lattices per worker. In the examples at 128 pixels on 8 CPU cores the
  responses take 58 to 111 s (70 to 190 s with 0.7.3) and the peak memory is 3.2 to 4.1 GB (4.0
  to 6.1); at 512 pixels on an A100 they take 63 to 132 s (84 to 232) and the peak host memory is
  9.8 to 15.2 GB (12.5 to 30.1), both versions measured side by side with 8 cores per run. The
  core run (scene fit, whitening, photometry) is unchanged.
- The bilinear interpolation of a gridded ePSF between its fiducials is summed along the two axes
  of the stamp, over the samples where a fiducial's weight is not zero, instead of over the whole
  stamp window for every fiducial. The products and their order are those of 0.7.3, so the sum is
  the same to the last bit.
- A `WCSMapping`, and a `ReferenceChiefRayMapping` built on one, can make private replicas of
  itself (`thread_replicas`), which lets several threads evaluate one exposure's map side by
  side; the copies are made on the calling thread, under the mapping's lock. A WCS that cannot be
  copied, and every other mapping, is evaluated on one thread as before.
- The GPU transform of the transport (`undula.nufft.type1_sum` on a device) prepares its host
  arrays before it takes the device lock. The `gpu` extra requires `cufinufft>=2.5.0` so that
  repeated calls to `plan.setpts()` release the previous coordinates.
- The examples keep their worker pools; the workers now wait for their turn at the build.

## 0.7.3 (2026-12-04)

The startup banner only; the code and its results are those of 0.7.0.

- The D of the banner's wordmark ends with the same foot as the other letters. It had kept the
  `~~` tail of its source font (FIGlet Isometric1); its last two rows are now those of the same
  family's Isometric2 D. The four demonstration data archives are hosted at
  `thomasvrussell/undula-data` (`v1.0.0`).

## 0.7.2 (2026-12-03)

Documentation and version number only; the code and its results are those of 0.7.0.

- The four demonstration data folders (`roman_reference_only`, `roman_joint`,
  `jwst_reference_only`, `jwst_joint`) are published as release archives on GitHub at
  `thomasvrussell/undula-data` (`v1.0.0`), and `README.md` and `examples/README.md` give the
  commands to download and unpack them into `examples/data/`.

## 0.7.1 (2026-12-02)

Only the version number and the citation text change; the code and its results are those of 0.7.0.

- The paper, Hu et al. (2026), *Bias-Controlled Difference Imaging for Undersampled Space-Based
  Observations*, is no longer marked "in preparation" in the README and `CITATION.cff`, ahead of
  its posting on arXiv.

## 0.7.0 (2026-12-02)

The method is now called bias-controlled difference imaging, and UNDULA stands for "Undersampled
Native-pixel Differencing Using a Linear Algorithm" (it was "UNbiased Differencing of Undersampled
data via a Linear Algorithm"). The paper's four demonstrations and numerical results are unchanged.

- Names. The regularized fit that UNDULA computes is not unbiased: its bias is controlled by the
  ridge and the refinement count (Secs. 3.6 and 4.5 of Hu et al. 2026). The package docstring,
  README and citation metadata now say "bias-controlled", and the banner and package metadata
  carry the new expansion. "Unbiased" stays where a statement is exact: the exact solution choice
  and its existence condition (Sec. 3.1). No function, option or record key changes.
- The startup banner is followed by one empty line, so the run's first message no longer starts
  directly under its closing bar.
- The host transforms of the PSF transport (`undula.nufft.type1_sum` with `device="cpu"`) run on
  one FINUFFT thread, as every other host transform already did, instead of four. The call no
  longer overrides `OMP_NUM_THREADS` (FINUFFT warned on every build node when that was 1) and no
  longer puts four threads on each worker thread of a caller that builds several exposures at
  once. The transform now returns the same bits on every call and agrees with 0.6.2 to rounding
  (6e-16 of its largest value); CPU products therefore equal those of 0.6.2 to rounding. A fit
  builds its exposures' PSF responses one after another, so on a CPU that build is now about 1.5
  times slower than with 0.6.2; built on worker threads first, as the examples do, it is faster
  than before. Transfers set to the GPU transform (`nufft_device="gpu"`, as the Level-2 workflow
  and the examples set them on a GPU) do not use this call and are unchanged.
- Examples (`examples/undula_examples.py`): on a CPU the PSF responses are built by one worker per
  core, up to eight (it was a quarter of the cores, set for four FINUFFT threads per call), and
  `setup_environment` sets `UNDULA_CPU_THREADS=8` and `OMP_NUM_THREADS=1` where they are unset (it
  set `OMP_NUM_THREADS=8`), so that no OpenMP library starts threads of its own inside the worker
  threads. On 8 cores the PSF responses take 1.1 to 3.0 min (1.7 to 4.0 with 0.6.2) and the peak
  memory is 4.2 to 6.0 GB (2.9 to 3.8); the products do not change.
- STPSF 2.3.1 is a checked version for both recipes (`undula.io.STPSF_CHECKED_VERSIONS`). Its
  NIRCam stamps are those of 2.3.0. Its WFI stamps keep every convention the recipe reads but hold
  a different PSF, because STPSF changed how it builds the WFI wavefront; simulated images and
  the kernels that difference them must come from one STPSF version (`check_stpsf_version`).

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
