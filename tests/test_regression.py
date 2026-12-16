"""Small, data-free checks of the CPU pipeline and example defaults."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import undula as u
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
    transform = u.IdentityTransform(valid=np.arange(64) != 27)
    keep = native & transform.output_valid
    variance = draws.variance_map(diff, transform)
    np.testing.assert_array_equal(np.isfinite(variance).ravel(), keep)
    subset = draws.variance_map(diff, transform, pixel_indices=[26, 27, 28])
    assert_allclose(subset, [variance[3, 2], np.nan, np.nan])
    disk = draws.covariance_disk(diff, (3, 3), 1.1, transform)
    np.testing.assert_array_equal(disk.indices, [19, 26, 35])
    assert_allclose(disk.block.diagonal(), variance.ravel()[disk.indices])
    details = {}
    u.support_weight(diff, (3, 3), u.PhysicalDifferenceCovariance(diff),
                     transform=transform, radius=10, details=details)
    np.testing.assert_array_equal(details["support"], keep)
    assert details["npix"] == 62

    crop = SimpleNamespace(apply=lambda row: row[26:29], output_valid=native[26:29])
    assert_allclose(draws.variance_map(diff, crop), draws.variance_map(diff).ravel()[26:29])
    with pytest.raises(ValueError, match="science grid"):
        draws.covariance_disk(diff, (3, 3), 1.1, crop)


@pytest.mark.parametrize("name, expected", [("accelerate", False), ("scipy-openblas", True)])
def test_blas_name(monkeypatch, name, expected):
    blas = {"name": name, "openblas configuration": "unknown"}
    monkeypatch.setattr(np, "show_config", lambda mode: {"Build Dependencies": {"blas": blas}})
    assert _numpy_uses_openblas() is expected


def test_response_workers(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import undula_examples as examples

    monkeypatch.setattr(examples, "_available_cpus", lambda: 8)
    monkeypatch.setenv("UNDULA_CPU_THREADS", "1")
    assert examples._response_workers(False, 8) == 1
