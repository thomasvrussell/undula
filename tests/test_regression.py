"""Small, data-free checks of the CPU pipeline and example defaults."""
import concurrent.futures
import contextlib
import io
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import undula as u
from undula._banner import _show_banner_once
from undula.oracle import DenseJointOracle, DenseOracle, gaussian_transfer
from undula.response import _numpy_uses_openblas


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("ridge", [0.0, 0.004])
def test_dense_photometry(joint, ridge):
    """Inject a point source on a static host and compare with the dense fit."""
    modes = u.ModeSet(8, 0.39)
    oracle = DenseJointOracle(modes) if joint else DenseOracle(modes)
    x = np.array([4.1, 3.77])
    host = 5 * modes.point_source([3.48, 3.12]).ravel()
    source = 3 * modes.point_source(x).ravel()
    ref_grid = u.ExposureGeometry.affine(8)
    sci_grid = u.ExposureGeometry.affine(8, rotation_deg=7, offset=(0.13, 0.23))
    ref_psf = u.ConstantTransfer(gaussian_transfer(0.29))
    sci_psf = u.ConstantTransfer(gaussian_transfer(0.36))
    ref = (oracle.rows(ref_psf, ref_grid) @ host).real
    sci = (oracle.rows(sci_psf, sci_grid) @ (host + source)).real
    noise = u.DiagonalNoise(0.02)
    physical_noise = u.DiagonalNoise(np.linspace(0.03, 0.05, 64))
    if ridge:
        sci += np.random.default_rng(76).normal(0, 0.1, sci.size)
    reference = u.ReferenceExposure(ref.reshape(8, 8), ref_grid, ref_psf, noise,
                                    physical_noise=physical_noise)
    science = u.ScienceExposure(sci.reshape(8, 8), sci_grid, sci_psf, noise,
                                physical_noise=physical_noise)
    cfg = u.SceneFitConfig(ridge=ridge, refine=int(ridge > 0), tol=1e-11, nufft_eps=1e-13)
    if joint:
        model = u.fit_joint(modes, [reference], [science], x, cfg)
        oracle.fit([reference], [science], x, ridge_rel=ridge, refine=cfg.refine)
        expected = oracle.subtract(0)
        flux, error, _, _, retention = oracle.flux(0, expected)
    else:
        model = u.fit_reference(modes, [reference], cfg)
        oracle.fit([reference], ridge_rel=ridge, refine=cfg.refine)
        expected = oracle.subtract(science)
        flux, error, _, _, retention = oracle.flux(expected, x)
    diff = u.subtract(model, science)
    measured = u.measure_flux(diff, x, tol=1e-9)
    assert diff.converged and measured.converged.all()
    assert_allclose(diff.difference.ravel(), expected, atol=1e-9)
    assert_allclose([measured.flux[0], measured.flux_err[0], measured.zeta[0]],
                    [flux, error, retention], rtol=1e-7)
    if not ridge:
        assert_allclose(measured.flux, 3.0, rtol=0, atol=1e-8)
        if joint:
            draws = u.draw_ensemble(model, 8, seed=76)
            with pytest.raises(ValueError, match="protects only"):
                draws.flux_variance(diff, x + [1.5, 0.0])
        return

    # Check both noise components, including the science cross terms in the joint fit.
    member = (0,) if joint else ()
    eye = np.eye(sci.size)
    physical_cov, _ = oracle.delta_cov(*member, component="physical")
    background_cov, _ = oracle.delta_cov(*member, component="scene-independent")
    physical = u.PhysicalDifferenceCovariance(diff, tol=1e-10)
    background = u.SceneIndependentDifferenceCovariance(diff, tol=1e-10)
    assert_allclose(physical.apply_many(eye), physical_cov, atol=1e-9)
    assert_allclose(background.apply_many(eye), background_cov, atol=1e-9)

    # Eq. 157 uses the scene-independent covariance.
    kernels = u.sample_window_kernels(diff, window=8, xi_c=2, n_probe=2, tol=1e-9)
    transform = u.WhiteningTransform(kernels)
    matrix = np.column_stack([transform.apply(row) for row in eye])
    assert_allclose(u.delivered_difference(diff, kernels).ravel(), matrix @ expected, atol=1e-9)
    pixels = [0, 27, 63]
    check = u.whitening_residual(diff, transform, pixels, tol=1e-9)
    residual = matrix @ background_cov @ matrix.T - eye
    assert_allclose(check["residual"].reshape(3, -1), residual[pixels], atol=1e-8)


def test_output_mask():
    modes = u.ModeSet(8, 0.39)
    grid = u.ExposureGeometry.affine(8)
    psf = u.ConstantTransfer(gaussian_transfer(0.3))
    image = np.zeros((8, 8))
    noise = u.DiagonalNoise(1.0)
    reference = u.ReferenceExposure(image, grid, psf, noise, physical_noise=noise)
    model = u.fit_reference(modes, [reference])
    native = np.arange(64) != 28
    noise = u.DiagonalNoise(1.0, native)
    science = u.ScienceExposure(image, grid, psf, noise, physical_noise=noise)
    diff = u.subtract(model, science)
    draws = u.draw_ensemble(model, 8, seed=76)
    mask_27 = np.arange(64) != 27
    transform = u.IdentityTransform(valid=mask_27)
    keep = native & transform.output_valid
    raw = draws.difference_draws(diff, transform)
    variance = draws.variance_map(diff, transform)
    np.testing.assert_array_equal(np.isfinite(variance).ravel(), keep)
    assert_allclose(variance.ravel()[keep], (raw[:, keep] ** 2).mean(axis=0))
    subset = draws.variance_map(diff, transform, pixel_indices=[26, 27, 28])
    assert_allclose(subset, [variance[3, 2], np.nan, np.nan])
    disk = draws.covariance_disk(diff, (3, 3), 1.1, transform)
    np.testing.assert_array_equal(disk.indices, [19, 26, 35])
    assert_allclose(disk.block, raw[:, disk.indices].T @ raw[:, disk.indices] / draws.n_mc)
    with pytest.raises(ValueError, match="nonnegative"):
        draws.covariance_disk(diff, (3, 3), -1.1, transform)

    cov = u.PhysicalDifferenceCovariance(diff)
    details = {}
    weight, _ = u.support_weight(diff, (3, 3), cov, transform=transform, radius=10, details=details)
    np.testing.assert_array_equal(details["support"], keep)
    assert details["npix"] == 62
    triplet, _ = diff.template_columns((3, 3))
    delivered_triplet = np.column_stack([transform.apply(triplet[:, j] * native) for j in range(3)])
    assert_allclose(weight @ delivered_triplet, [1.0, 0.0, 0.0], atol=1e-9)

    alias = SimpleNamespace(
        name="identity",
        output_valid=mask_27,
        apply=lambda row: np.where(mask_27, row, 0.0),
        adjoint=lambda row: np.where(mask_27, row, 0.0),
    )
    alias_details = {}
    alias_weight, _ = u.support_weight(diff, (3, 3), cov, transform=alias, radius=10,
                                       details=alias_details)
    assert alias_details["npix"] == 62 and alias_weight[27] == 0.0

    crop = SimpleNamespace(apply=lambda row: row[26:29], output_valid=native[26:29])
    assert_allclose(draws.variance_map(diff, crop), draws.variance_map(diff).ravel()[26:29])
    with pytest.raises(ValueError, match="science grid"):
        draws.covariance_disk(diff, (3, 3), 1.1, crop)
    crop_adj = SimpleNamespace(
        apply=lambda row: row[26:29],
        adjoint=lambda row: np.pad(row, (26, 64 - 29)),
        output_valid=native[26:29],
    )
    with pytest.raises(ValueError, match="science grid"):
        u.support_weight(diff, (3, 3), cov, transform=crop_adj, radius=10)
    with pytest.raises(ValueError, match="science grid"):
        u.whitening_residual(diff, crop_adj, [26], tol=1e-9)
    col_crop = SimpleNamespace(apply=lambda row: row[26:29, None], output_valid=native[26:29])
    with pytest.raises(ValueError, match="flat vector"):
        draws.variance_map(diff, col_crop)

    # Whitening diagnostics honor explicit output_valid masks.
    kernels = u.sample_window_kernels(diff, window=8, xi_c=2, n_probe=2, tol=1e-9)
    for op in (transform, u.WhiteningTransform(kernels, valid=keep)):
        with pytest.raises(ValueError, match="masked"):
            u.whitening_residual(diff, op, [27], tol=1e-9)
        res = u.whitening_residual(diff, op, [26], tol=1e-9)
        assert np.isnan(res["residual"][0, 3, 3])
        assert np.isnan(res["residual"][0, 3, 4])
        assert np.isfinite(res["residual"][0]).ravel().tolist() == keep.tolist()
        chk = u.whitening_check(diff, op, kernels, x_adopted=(3, 3), n_per_class=2, tol=1e-9)
        assert (3, 3) not in chk["pixels"]
        assert (3, 4) not in chk["pixels"]
        assert all(np.isfinite(chk["variance_departure"]))
        if isinstance(op, u.WhiteningTransform):
            assert chk["summary"]["max_abs_variance_departure"] < 0.5


@pytest.mark.parametrize(
    "blas, expected",
    [
        ({"name": "accelerate", "openblas configuration": "unknown"}, False),
        ({"name": "mkl-sdl", "openblas configuration": "unknown"}, False),
        ({"name": "blis", "openblas configuration": "unknown"}, False),
        ({"name": "scipy-openblas", "openblas configuration": "unknown"}, True),
        ({"name": "blas", "openblas configuration": "unknown"}, True),
        ({"name": "cblas", "openblas configuration": "unknown"}, True),
        ({"name": "custom", "openblas configuration": "OpenBLAS 0.3.29"}, True),
        ({}, False),
    ],
)
def test_blas_name(monkeypatch, blas, expected):
    monkeypatch.setattr(np, "show_config", lambda mode: {"Build Dependencies": {"blas": blas}})
    assert _numpy_uses_openblas() is expected


def test_response_workers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import undula_examples as examples

    monkeypatch.setattr(examples, "_available_cpus", lambda: 8)
    if hasattr(u.response.os, "sched_getaffinity"):
        monkeypatch.setattr(u.response.os, "sched_getaffinity", lambda _: set(range(8)))
    monkeypatch.setattr(u.response.os, "cpu_count", lambda: 8)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("UNDULA_CPU_THREADS", "1")
    assert examples._response_workers(False, 8) == 1
    monkeypatch.setenv("UNDULA_CPU_THREADS", "4")
    assert examples._response_workers(False, 8) == 4


def test_banner_and_product_selection(monkeypatch, tmp_path):
    monkeypatch.setattr("undula._banner._shown", False)
    monkeypatch.setattr("undula._banner._enabled", True)
    monkeypatch.setattr(u, "__version__", "9.9.9-test")
    monkeypatch.setenv("UNDULA_BANNER", "1")
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        _show_banner_once()
    assert "UNDULA v9.9.9-test " in buf.getvalue()

    pytest.importorskip("astropy")
    from undula.io.level2 import read_products, write_products

    planes = {"science": np.ones((4, 4)), "mask": np.zeros((4, 4), dtype="int16")}
    write_products(tmp_path, planes, select=iter(["science", "mask"]))
    arrays, _, _ = read_products(tmp_path)
    assert set(arrays) == {"science", "mask"}


def test_example_thread_limits(monkeypatch, tmp_path):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "examples"))
    import undula_examples as examples

    import undula.io.stpsf_roman as stpsf_roman
    import undula.workflow as wf

    monkeypatch.setattr(examples, "_available_cpus", lambda: 8)
    if hasattr(u.response.os, "sched_getaffinity"):
        monkeypatch.setattr(u.response.os, "sched_getaffinity", lambda _: set(range(8)))
    monkeypatch.setattr(u.response.os, "cpu_count", lambda: 8)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    def fake_case(load_workers=8):
        entry = dict(path="a.fits", epsf_grid="g.fits", wcs_epsf_grid="g.fits",
                     source_field_bounds=[0, 1, 0, 1], label="e0")
        cfg = dict(
            workflow=dict(ra=0.0, dec=0.0, L=128,
                          products=["delivered_difference"], window=128, window_min=128,
                          load_workers=load_workers),
            references=[entry], sciences=[], target=entry,
        )
        return SimpleNamespace(bundle=tmp_path, config=cfg)

    for requested, configured, expected in ((None, 8, 8), ("4", 8, 4), ("1", 8, 1), ("8", 2, 2)):
        if requested is None:
            monkeypatch.delenv("UNDULA_CPU_THREADS", raising=False)
        else:
            monkeypatch.setenv("UNDULA_CPU_THREADS", requested)
        cfg, _, _, _ = examples.workflow_inputs(fake_case(configured), False, 128)
        assert cfg.load_workers == expected

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "8")
    monkeypatch.setenv("UNDULA_CPU_THREADS", "4")
    cfg, _, _, _ = examples.workflow_inputs(fake_case(8), False, 128)
    assert wf._load_workers(cfg, 8) == 1

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    seen_pools = []
    real_executor = concurrent.futures.ThreadPoolExecutor

    def tracking_executor(*args, **kwargs):
        seen_pools.append(kwargs.get("max_workers", args[0] if args else None))
        return real_executor(*args, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", tracking_executor)
    monkeypatch.setattr(stpsf_roman, "prepare_stpsf_roman",
                        lambda st, hd, **kw: SimpleNamespace(stamp=np.array(st, copy=True)))
    monkeypatch.setattr(stpsf_roman, "prepare_stpsf_roman_grid",
                        lambda stamps, gx, gy, hd, **kw: [
                            stpsf_roman.prepare_stpsf_roman(
                                stamps[iy, ix], dict(hd, DET_X=x, DET_Y=y))
                            for iy, y in enumerate(gy) for ix, x in enumerate(gx)
                        ])

    stamps = np.arange(2 * 3 * 4 * 4, dtype=float).reshape(2, 3, 4, 4)
    single_stamp = stamps[:1, :1]
    cases = (("4", stamps, [1.0, 2.0, 3.0], [1.0, 2.0], [4]),
             ("1", stamps, [1.0, 2.0, 3.0], [1.0, 2.0], []),
             ("4", single_stamp, [1.0], [1.0], []))
    for requested, arr, gx, gy, expected_pools in cases:
        seen_pools.clear()
        monkeypatch.setenv("UNDULA_CPU_THREADS", requested)
        runner = object.__new__(examples.RomanArrays)
        runner.np = np
        runner.gpu = False
        runner._roman_lock = threading.Lock()
        runner._roman_nodes = {}
        out = runner._prepare_roman_grid_cached(arr, gx, gy, {"A": 1})
        assert len(out) == len(gx) * len(gy)
        assert seen_pools == expected_pools

    # Serial failure must evict unstarted futures so a retry does not deadlock.
    fail_once = {"flag": True}

    def flaky_prepare(st, hd, **kw):
        if fail_once["flag"]:
            fail_once["flag"] = False
            raise RuntimeError("transient node failure")
        return SimpleNamespace(stamp=np.array(st, copy=True))

    monkeypatch.setattr(stpsf_roman, "prepare_stpsf_roman", flaky_prepare)
    monkeypatch.setenv("UNDULA_CPU_THREADS", "1")
    retry_runner = object.__new__(examples.RomanArrays)
    retry_runner.np = np
    retry_runner.gpu = False
    retry_runner._roman_lock = threading.Lock()
    retry_runner._roman_nodes = {}
    with pytest.raises(RuntimeError, match="transient node failure"):
        retry_runner._prepare_roman_grid_cached(stamps, [1.0, 2.0, 3.0], [1.0, 2.0], {"A": 1})
    assert retry_runner._roman_nodes == {}
    retried = retry_runner._prepare_roman_grid_cached(stamps, [1.0, 2.0, 3.0], [1.0, 2.0], {"A": 1})
    assert len(retried) == 6

    # Headline timing clarifies when optional leverage / MC map stages are excluded.
    rep_buf = io.StringIO()
    with contextlib.redirect_stdout(rep_buf):
        examples.report(
            "jwst_joint",
            dict(
                tile_size=128,
                fit_converged=True,
                seconds=100.0,
                flux_jy=1e-7,
                flux_error_jy=1e-8,
                snr=10.0,
                retention=0.9,
                stage_seconds=dict(
                    prep=10.0, responses=30.0, load_responses=40.0,
                    fit=20.0, whitening=20.0, photometry=20.0, core=60.0,
                    leverage=15.0, mc_map=25.0,
                ),
            ),
            expected=None,
            compare=False,
        )
    assert "(load + core; excludes leverage & MC map)" in rep_buf.getvalue()

    env = {k: v for k, v in os.environ.items()
           if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "UNDULA_CPU_THREADS")}
    env["PYTHONPATH"] = f"{root / 'src'}{os.pathsep}{root / 'examples'}"
    probe = (
        "import json, os, undula_examples as ex; "
        "ex.setup_environment(type('C', (), {'config': {}})()); "
        "print(json.dumps({k: os.environ.get(k) for k in "
        "('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'UNDULA_CPU_THREADS')}))"
    )
    res_default = subprocess.run([sys.executable, "-c", probe], env=env,
                                 capture_output=True, text=True, check=True)
    assert res_default.stdout.strip() == (
        '{"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "UNDULA_CPU_THREADS": "8"}'
    )
    env_custom = dict(env, UNDULA_CPU_THREADS="4", OMP_NUM_THREADS="2")
    res_custom = subprocess.run([sys.executable, "-c", probe], env=env_custom,
                                capture_output=True, text=True, check=True)
    assert res_custom.stdout.strip() == (
        '{"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "2", "UNDULA_CPU_THREADS": "4"}'
    )
