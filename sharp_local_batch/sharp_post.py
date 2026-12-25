"""Faster copies of two ml-sharp post-processing steps, with the same output.

Adapted from Apple's ml-sharp (``sharp.cli.predict.predict_image`` and
``sharp.utils.gaussians``), Copyright (C) 2025 Apple Inc. The adapted parts stay
under ``ml-sharp/LICENSE``, not this repository's MIT license. At ml-sharp's own
size, two steps change and nothing else:

- ``save_ply`` turned 1.18M rows into Python tuples one at a time (0.87 s of
  its 0.97 s on an M4). A structured view of the same float32 array gives
  byte-identical files in no time.
- ``unproject_gaussians`` split each covariance with a general SVD (0.93 s).
  Covariances are symmetric, so ``eigh`` gives the same rotations and scales
  in half the time (0.46 s), sorted the same way.

``predict_image`` also takes SHARP's input size: 1536 is ml-sharp's own, and
the larger sizes run the encoder through ``_spn_forward_any_size``.

torch and sharp are imported inside the functions: the test suite runs
without them (see CLAUDE.md).
"""

from __future__ import annotations

import functools
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

# ml-sharp's logger name, so the log reads as it did with predict_image.
LOGGER = logging.getLogger("sharp.cli.predict")

# ml-sharp's input size, and the ViT tile its encoder splits the photo into.
STOCK_SIZE = 1536
VIT_TILE = 384
# The encoder tiles the input with 288 px steps (25% overlap) and a half-size
# copy with 192 px steps (50% overlap). Both come out even only every 1152 px:
# 1536, 2688, 3840. At 2112 the half-size copy (1056 px) leaves a partial last
# tile and the merge fails.
SIZE_STEP = 1152


def is_valid_size(size: int) -> bool:
    """Whether SHARP's encoder can split a ``size`` x ``size`` input into its tiles."""
    return size >= STOCK_SIZE and (size - STOCK_SIZE) % SIZE_STEP == 0


def _spn_forward_any_size(self: Any, x: Any) -> list[Any]:
    """ml-sharp's ``SlidingPyramidNetwork.forward`` for input sizes other than 1536.

    The encoder is Depth Pro's sliding pyramid: 384x384 ViT tiles with 25% and
    50% overlap at full and half size, plus one global 384x384 ViT at a quarter
    size. The tile split and merge work for any number of tiles, but the global
    ViT has a fixed 24x24 token grid, so that branch stays at 384x384 and its
    features are resized up to the larger grid. Larger than the size SHARP was
    trained at. Ported from PyStereo's ``sharp_predict``.
    """
    import torch
    import torch.nn.functional as F
    from sharp.models.encoders import spn_encoder
    from sharp.utils.training import checkpoint_wrapper

    batch_size = x.shape[0]
    size = x.shape[-1]
    x0, x1, x2 = self._create_pyramid(x)
    x2_small = F.interpolate(x2, size=(VIT_TILE, VIT_TILE), mode="bilinear", align_corners=False)
    overlap0, overlap1, padding = (0.25, 0.5, 3) if self.use_patch_overlap else (0.0, 0.0, 0)
    x0_patches = spn_encoder.split(x0, overlap_ratio=overlap0, patch_size=self.patch_size)
    x1_patches = spn_encoder.split(x1, overlap_ratio=overlap1, patch_size=self.patch_size)
    x0_tile_size = x0_patches.shape[0]
    x_pyramid_patches = torch.cat((x0_patches, x1_patches, x2_small), dim=0)
    x_pyramid_encodings, inter = self.patch_encoder(x_pyramid_patches)
    ids = self.patch_intermediate_features_ids
    lat0 = self.patch_encoder.reshape_feature(inter[ids[0]])
    lat1 = self.patch_encoder.reshape_feature(inter[ids[1]])
    x_latent0 = spn_encoder.merge(
        lat0[: batch_size * x0_tile_size], batch_size=batch_size, padding=padding
    )
    x_latent1 = spn_encoder.merge(
        lat1[: batch_size * x0_tile_size], batch_size=batch_size, padding=padding
    )
    x0_enc, x1_enc, x2_enc = torch.split(
        x_pyramid_encodings, [len(x0_patches), len(x1_patches), len(x2_small)], dim=0
    )
    x0_features = spn_encoder.merge(x0_enc, batch_size=batch_size, padding=padding)
    x1_features = spn_encoder.merge(x1_enc, batch_size=batch_size, padding=2 * padding)
    x_lowres, _ = self.image_encoder(x2_small)
    grid = size // 64  # 24 at 1536, 42 at 2688
    if grid != x2_enc.shape[-1]:
        x2_enc = F.interpolate(x2_enc, size=(grid, grid), mode="bilinear", align_corners=False)
        x_lowres = F.interpolate(x_lowres, size=(grid, grid), mode="bilinear", align_corners=False)
    cw = checkpoint_wrapper
    x_latent0 = cw(self, self.upsample_latent0, x_latent0)
    x_latent1 = cw(self, self.upsample_latent1, x_latent1)
    x0_features = cw(self, self.upsample0, x0_features)
    x1_features = cw(self, self.upsample1, x1_features)
    x2_features = cw(self, self.upsample2, x2_enc)
    x_lowres = cw(self, self.upsample_lowres, x_lowres)
    x_lowres = cw(self, self.fuse_lowres, torch.cat((x2_features, x_lowres), dim=1))
    return [x_latent0, x_latent1, x0_features, x1_features, x_lowres]


_SPN_PATCH_LOCK = threading.Lock()
_spn_patched = False


def _ensure_any_size_encoder() -> None:
    """Make ml-sharp's encoder take any valid size, once.

    The wrapper stays installed: 1536 keeps ml-sharp's own forward, so a stock
    run is unchanged, and nothing is swapped back while another job could be
    inside the encoder.
    """
    global _spn_patched

    from sharp.models.encoders import spn_encoder

    with _SPN_PATCH_LOCK:
        if _spn_patched:
            return
        original = spn_encoder.SlidingPyramidNetwork.forward

        @functools.wraps(original)
        def forward(self: Any, x: Any) -> list[Any]:
            if x.shape[-1] == STOCK_SIZE:
                return original(self, x)
            return _spn_forward_any_size(self, x)

        spn_encoder.SlidingPyramidNetwork.forward = forward
        _spn_patched = True


def decompose_covariance_matrices(covariance_matrices: Any) -> tuple[Any, Any]:
    """Quaternions and scales of 3x3 covariances, as ml-sharp's SVD version gives."""
    import torch
    from sharp.utils import linalg

    device = covariance_matrices.device
    dtype = covariance_matrices.dtype

    # float64 on the CPU, like ml-sharp, to avoid numerical errors.
    covariance_matrices = covariance_matrices.detach().cpu().to(torch.float64)
    eigenvalues, rotations = torch.linalg.eigh(covariance_matrices)
    # eigh sorts ascending, SVD descending: flip to keep ml-sharp's order.
    # Rounding can leave a tiny negative eigenvalue where SVD gives zero.
    eigenvalues = eigenvalues.flip(-1).clamp_min(0.0)
    rotations = rotations.flip(-1)

    # Eigenvectors have arbitrary signs, so about half are reflections. Turning
    # one axis around makes them rotations without changing the covariance.
    reflections = torch.linalg.det(rotations) < 0
    rotations[reflections, :, -1] *= -1

    quaternions = linalg.quaternions_from_rotation_matrices(rotations)
    quaternions = quaternions.to(dtype=dtype, device=device)
    singular_values = eigenvalues.sqrt().to(dtype=dtype, device=device)
    return quaternions, singular_values


def apply_transform(gaussians: Any, transform: Any) -> Any:
    """ml-sharp's ``apply_transform`` with the faster decomposition."""
    from sharp.utils.gaussians import Gaussians3D, compose_covariance_matrices

    transform_linear = transform[..., :3, :3]
    transform_offset = transform[..., :3, 3]

    mean_vectors = gaussians.mean_vectors @ transform_linear.T + transform_offset
    covariance_matrices = compose_covariance_matrices(
        gaussians.quaternions, gaussians.singular_values
    )
    covariance_matrices = (
        transform_linear @ covariance_matrices @ transform_linear.transpose(-1, -2)
    )
    quaternions, singular_values = decompose_covariance_matrices(covariance_matrices)

    return Gaussians3D(
        mean_vectors=mean_vectors,
        singular_values=singular_values,
        quaternions=quaternions,
        colors=gaussians.colors,
        opacities=gaussians.opacities,
    )


def predict_image(
    predictor: Any, image: np.ndarray, f_px: float, device: Any, size: int = STOCK_SIZE
) -> Any:
    """``sharp.cli.predict.predict_image`` with the faster unprojection.

    ``size`` is the square SHARP's network sees; the splat grid is ``size / 2``
    a side, in two layers (1.18M splats at 1536)."""
    if not is_valid_size(size):
        raise ValueError(f"SHARP size must be 1536 + 1152k (1536, 2688, ...), got {size}")

    import torch

    if size != STOCK_SIZE:
        _ensure_any_size_encoder()
    # ml-sharp decorates its predict_image with @torch.no_grad().
    with torch.no_grad():
        return _predict_image(predictor, image, f_px, device, size)


def _predict_image(predictor: Any, image: np.ndarray, f_px: float, device: Any, size: int) -> Any:
    import torch
    import torch.nn.functional as F
    from sharp.utils.gaussians import get_unprojection_matrix

    internal_shape = (size, size)

    LOGGER.info("Running preprocessing.")
    image_pt = torch.from_numpy(image.copy()).float().to(device).permute(2, 0, 1) / 255.0
    _, height, width = image_pt.shape
    disparity_factor = torch.tensor([f_px / width]).float().to(device)

    image_resized_pt = F.interpolate(
        image_pt[None],
        size=(internal_shape[1], internal_shape[0]),
        mode="bilinear",
        align_corners=True,
    )

    # Gaussians in NDC space.
    LOGGER.info("Running inference.")
    gaussians_ndc = predictor(image_resized_pt, disparity_factor)

    LOGGER.info("Running postprocessing.")
    intrinsics = (
        torch.tensor(
            [
                [f_px, 0, width / 2, 0],
                [0, f_px, height / 2, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
        )
        .float()
        .to(device)
    )
    intrinsics_resized = intrinsics.clone()
    intrinsics_resized[0] *= internal_shape[0] / width
    intrinsics_resized[1] *= internal_shape[1] / height

    # To metric space.
    unprojection = get_unprojection_matrix(
        torch.eye(4).to(device), intrinsics_resized, internal_shape
    )
    return apply_transform(gaussians_ndc, unprojection[:3])


def save_ply(gaussians: Any, f_px: float, image_shape: tuple[int, int], path: Path) -> Any:
    """``sharp.utils.gaussians.save_ply``, writing the same bytes faster."""
    import torch

    # ml-sharp decorates its save_ply with @torch.no_grad() too.
    with torch.no_grad():
        return _save_ply(gaussians, f_px, image_shape, path)


def _save_ply(gaussians: Any, f_px: float, image_shape: tuple[int, int], path: Path) -> Any:
    import torch
    from plyfile import PlyData, PlyElement
    from sharp.utils import color_space as cs_utils
    from sharp.utils.gaussians import convert_rgb_to_spherical_harmonics

    def _inverse_sigmoid(tensor: torch.Tensor) -> torch.Tensor:
        return torch.log(tensor / (1.0 - tensor))

    xyz = gaussians.mean_vectors.flatten(0, 1)
    scale_logits = torch.log(gaussians.singular_values).flatten(0, 1)
    quaternions = gaussians.quaternions.flatten(0, 1)

    # SHARP predicts linearRGB; export sRGB so public renderers look right.
    colors = convert_rgb_to_spherical_harmonics(
        cs_utils.linearRGB2sRGB(gaussians.colors.flatten(0, 1))
    )
    color_space_index = cs_utils.encode_color_space("sRGB")

    opacity_logits = _inverse_sigmoid(gaussians.opacities).flatten(0, 1).unsqueeze(-1)

    attributes = torch.cat(
        (xyz, colors, opacity_logits, scale_logits, quaternions),
        dim=1,
    )

    dtype_full = [
        (attribute, "f4")
        for attribute in ["x", "y", "z"]
        + [f"f_dc_{i}" for i in range(3)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    ]

    num_gaussians = len(xyz)
    # The one change: view the float32 rows as records instead of building
    # a Python tuple per Gaussian.
    rows = np.ascontiguousarray(attributes.detach().cpu().numpy(), dtype="<f4")
    elements = rows.view(np.dtype(dtype_full)).reshape(num_gaussians)
    vertex_elements = PlyElement.describe(elements, "vertex")

    image_height, image_width = image_shape

    dtype_image_size = [("image_size", "u4")]
    image_size_array = np.empty(2, dtype=dtype_image_size)
    image_size_array[:] = np.array([image_width, image_height])
    image_size_element = PlyElement.describe(image_size_array, "image_size")

    dtype_intrinsic = [("intrinsic", "f4")]
    intrinsic_array = np.empty(9, dtype=dtype_intrinsic)
    intrinsic = np.array(
        [
            f_px,
            0,
            image_width * 0.5,
            0,
            f_px,
            image_height * 0.5,
            0,
            0,
            1,
        ]
    )
    intrinsic_array[:] = intrinsic.flatten()
    intrinsic_element = PlyElement.describe(intrinsic_array, "intrinsic")

    dtype_extrinsic = [("extrinsic", "f4")]
    extrinsic_array = np.empty(16, dtype=dtype_extrinsic)
    extrinsic_array[:] = np.eye(4).flatten()
    extrinsic_element = PlyElement.describe(extrinsic_array, "extrinsic")

    dtype_frames = [("frame", "i4")]
    frame_array = np.empty(2, dtype=dtype_frames)
    frame_array[:] = np.array([1, num_gaussians], dtype=np.int32)
    frame_element = PlyElement.describe(frame_array, "frame")

    dtype_disparity = [("disparity", "f4")]
    disparity_array = np.empty(2, dtype=dtype_disparity)
    disparity = 1.0 / gaussians.mean_vectors[0, ..., -1]
    quantiles = (
        torch.quantile(disparity, q=torch.tensor([0.1, 0.9], device=disparity.device))
        .float()
        .cpu()
        .numpy()
    )
    disparity_array[:] = quantiles
    disparity_element = PlyElement.describe(disparity_array, "disparity")

    dtype_color_space = [("color_space", "u1")]
    color_space_array = np.empty(1, dtype=dtype_color_space)
    color_space_array[:] = np.array([color_space_index]).flatten()
    color_space_element = PlyElement.describe(color_space_array, "color_space")

    dtype_version = [("version", "u1")]
    version_array = np.empty(3, dtype=dtype_version)
    version_array[:] = np.array([1, 5, 0], dtype=np.uint8).flatten()
    version_element = PlyElement.describe(version_array, "version")

    plydata = PlyData(
        [
            vertex_elements,
            extrinsic_element,
            intrinsic_element,
            image_size_element,
            frame_element,
            disparity_element,
            color_space_element,
            version_element,
        ]
    )

    plydata.write(path)
    return plydata
