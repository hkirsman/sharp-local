"""sharp_post's faster post-processing gives what ml-sharp's own code gives.

These need PyTorch and the ml-sharp submodule, so they skip in CI (CLAUDE.md).
"""

from __future__ import annotations

import filecmp
from pathlib import Path
from typing import Any

import pytest

from sharp_local_batch import core, sharp_post


@pytest.fixture
def sharp_modules() -> tuple[Any, Any]:
    torch = pytest.importorskip("torch")
    try:
        core.ensure_sharp_imports()
        from sharp.utils import gaussians
    except (RuntimeError, ImportError) as e:
        pytest.skip(f"ml-sharp not importable: {e}")
    return torch, gaussians


def _gaussians(torch: Any, G: Any, n: int) -> Any:
    """SHARP-shaped Gaussians (batch of one) on the CPU, with fixed seed."""
    gen = torch.Generator().manual_seed(7)
    quats = torch.randn(1, n, 4, generator=gen)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    return G.Gaussians3D(
        mean_vectors=torch.randn(1, n, 3, generator=gen) + torch.tensor([0.0, 0.0, 5.0]),
        singular_values=torch.rand(1, n, 3, generator=gen) * 0.1 + 1e-3,
        quaternions=quats,
        colors=torch.rand(1, n, 3, generator=gen),
        opacities=torch.rand(1, n, generator=gen) * 0.98 + 0.01,
    )


def _covariances(G: Any, g: Any) -> Any:
    return G.compose_covariance_matrices(g.quaternions, g.singular_values).double()


def test_save_ply_writes_the_same_bytes(sharp_modules: tuple[Any, Any], tmp_path: Path) -> None:
    torch, G = sharp_modules
    g = _gaussians(torch, G, 2000)
    G.save_ply(g, 1200.0, (300, 400), tmp_path / "ml_sharp.ply")
    sharp_post.save_ply(g, 1200.0, (300, 400), tmp_path / "fast.ply")
    assert filecmp.cmp(tmp_path / "ml_sharp.ply", tmp_path / "fast.ply", shallow=False)


def test_save_ply_takes_tensors_that_track_gradients(
    sharp_modules: tuple[Any, Any], tmp_path: Path
) -> None:
    torch, G = sharp_modules
    g = _gaussians(torch, G, 500)
    g = G.Gaussians3D(*[t.clone().requires_grad_(True) for t in g])
    G.save_ply(g, 1200.0, (300, 400), tmp_path / "ml_sharp.ply")
    sharp_post.save_ply(g, 1200.0, (300, 400), tmp_path / "fast.ply")
    assert filecmp.cmp(tmp_path / "ml_sharp.ply", tmp_path / "fast.ply", shallow=False)


def test_unprojection_matches_ml_sharp(sharp_modules: tuple[Any, Any]) -> None:
    torch, G = sharp_modules
    g = _gaussians(torch, G, 5000)
    # Anisotropic, like a 4:3 photo's NDC-to-metric matrix.
    transform = torch.tensor([[0.641, 0.0, 0.0, 0.0], [0.0, 0.4807, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])

    expected = G.apply_transform(g, transform)
    got = sharp_post.apply_transform(g, transform)

    assert torch.equal(got.mean_vectors, expected.mean_vectors)
    assert torch.equal(got.colors, expected.colors)
    assert torch.equal(got.opacities, expected.opacities)
    torch.testing.assert_close(got.singular_values, expected.singular_values, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(_covariances(G, got), _covariances(G, expected), rtol=1e-5, atol=1e-9)


def test_predict_image_matches_ml_sharp_and_logs_its_steps(
    sharp_modules: tuple[Any, Any], caplog: pytest.LogCaptureFixture
) -> None:
    torch, G = sharp_modules
    import numpy as np
    from sharp.cli.predict import predict_image as ml_sharp_predict_image

    ndc = _gaussians(torch, G, 3000)
    calls: list[tuple[tuple[int, ...], float]] = []

    def predictor(image: Any, disparity_factor: Any) -> Any:
        calls.append((tuple(image.shape), float(disparity_factor)))
        return ndc

    image = np.random.default_rng(3).integers(0, 256, (30, 40, 3), dtype=np.uint8)
    expected = ml_sharp_predict_image(predictor, image, 35.0, torch.device("cpu"))
    with caplog.at_level("INFO", logger="sharp.cli.predict"):
        got = sharp_post.predict_image(predictor, image, 35.0, torch.device("cpu"))

    assert calls[0] == calls[1] == ((1, 3, 1536, 1536), pytest.approx(35.0 / 40))
    assert [r.getMessage() for r in caplog.records if r.name == "sharp.cli.predict"] == [
        "Running preprocessing.",
        "Running inference.",
        "Running postprocessing.",
    ]
    assert torch.equal(got.mean_vectors, expected.mean_vectors)
    torch.testing.assert_close(_covariances(G, got), _covariances(G, expected), rtol=1e-5, atol=1e-9)


def test_decomposition_keeps_svd_order_and_handles_flat_splats(
    sharp_modules: tuple[Any, Any],
) -> None:
    torch, G = sharp_modules
    # A round splat (three equal scales), a flat one (a zero scale) and a
    # stretched one: the cases where eigh and SVD may pick different axes.
    scales = torch.tensor([[[0.2, 0.2, 0.2], [0.3, 0.1, 0.0], [0.5, 0.01, 0.002]]])
    quats = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, -0.3, 0.2], [0.5, 0.5, 0.5, 0.5]]])
    quats = quats / quats.norm(dim=-1, keepdim=True)
    cov = G.compose_covariance_matrices(quats, scales)

    q, s = sharp_post.decompose_covariance_matrices(cov)

    assert torch.isfinite(q).all() and torch.isfinite(s).all()
    assert (s[..., :-1] >= s[..., 1:]).all()  # descending, like SVD
    torch.testing.assert_close(
        G.compose_covariance_matrices(q, s).double(), cov.double(), rtol=1e-5, atol=1e-7
    )
