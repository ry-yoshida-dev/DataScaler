from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from array_type import FloatArray

from data_scaler import FixedStandardizer

if TYPE_CHECKING:
    import torch
else:
    torch = pytest.importorskip("torch")

STANDARDIZATION: FixedStandardizer = FixedStandardizer(
    mean=(1.0, 2.0, 3.0), standard_deviation=(2.0, 4.0, 5.0)
)


@pytest.fixture
def images() -> torch.Tensor:
    return torch.rand(2, 3, 4, 5, generator=torch.Generator().manual_seed(2))


def test_tensors_equal_arrays(images: torch.Tensor) -> None:
    values: FloatArray = images.numpy()
    np.testing.assert_allclose(
        STANDARDIZATION.transform(images, axis=1).numpy(),
        STANDARDIZATION.transform(values, axis=1),
        rtol=1e-6,
    )


def test_statistics_kept_from_inference_mode_allow_a_backward_pass(
    images: torch.Tensor,
) -> None:
    standardization: FixedStandardizer = FixedStandardizer(
        mean=(1.0, 2.0, 3.0), standard_deviation=(2.0, 4.0, 5.0)
    )
    with torch.inference_mode():
        _ = standardization.transform(images, axis=1)
    learned: torch.Tensor = images.clone().requires_grad_()
    (gradient,) = torch.autograd.grad(
        standardization.transform(learned, axis=1).sum(), learned
    )
    np.testing.assert_allclose(gradient[0, :, 0, 0].numpy(), [0.5, 0.25, 0.2])


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (torch.uint8, torch.float32),
        (torch.float16, torch.float16),
        (torch.float64, torch.float64),
    ],
)
def test_floating_point_types_are_kept(
    images: torch.Tensor, given: torch.dtype, expected: torch.dtype
) -> None:
    assert STANDARDIZATION.transform(images.to(given), axis=1).dtype is expected


def test_refuses_tensors_that_are_not_numeric(images: torch.Tensor) -> None:
    with pytest.raises(TypeError, match="numeric"):
        _ = STANDARDIZATION.transform(images > 0, axis=1)
