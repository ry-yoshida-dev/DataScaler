from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, cast, overload

import numpy as np
from array_type import FloatArray, NumericArray

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True, kw_only=True)
class FixedStandardizer:
    """
    Standardizes values with a known mean and standard deviation: ``(value - mean) / standard_deviation``.

    Nothing is learned from the values, unlike with ``StandardScalingParameters``. This is for
    statistics that are given, such as those a published neural network was trained with.
    PyTorch is needed for tensors only.

    Attributes
    ----------
    mean : tuple[float, ...]
        The mean of each feature.
    standard_deviation : tuple[float, ...]
        The standard deviation of each feature.

    Raises
    ------
    ValueError
        If there are no features, the two differ in length, a value is not finite, or a
        standard deviation is not positive.
    """

    mean: tuple[float, ...]
    standard_deviation: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.mean or len(self.mean) != len(self.standard_deviation):
            raise ValueError(
                f"mean and standard_deviation must have one value per feature, got {self.mean} and {self.standard_deviation}"
            )
        if not all(map(math.isfinite, (*self.mean, *self.standard_deviation))):
            raise ValueError(
                f"mean and standard_deviation must be finite, got {self.mean} and {self.standard_deviation}"
            )
        if min(self.standard_deviation) <= 0.0:
            raise ValueError(
                f"standard_deviation must be positive, got {self.standard_deviation}"
            )

    @overload
    def transform(self, values: NumericArray, *, axis: int = -1) -> FloatArray: ...

    @overload
    def transform(self, values: torch.Tensor, *, axis: int = -1) -> torch.Tensor: ...

    def transform(
        self, values: NumericArray | torch.Tensor, *, axis: int = -1
    ) -> FloatArray | torch.Tensor:
        """
        Standardize values.

        Tensors are standardized on their device. The statistics are copied to each device
        once and kept, so that later calls do not wait for the device.

        Parameters
        ----------
        values : NumericArray | torch.Tensor
            The values, of any number of dimensions.
        axis : int
            The axis of the features, such as ``1`` for images of shape (B, C, H, W).

        Returns
        -------
        FloatArray | torch.Tensor
            The standardized values in a new array or tensor of the same shape. Floating-point
            types are kept; integers become ``float64`` in arrays and ``float32`` in tensors.

        Raises
        ------
        TypeError
            If the values are neither integers nor floating-point numbers.
        ValueError
            If the axis does not exist or does not have one entry per feature.
        """
        shape: tuple[int, ...] = self._broadcast_shape(tuple(values.shape), axis)
        if isinstance(values, np.ndarray):
            return self._transform_array(values, shape)
        return self._transform_tensor(values, shape)

    def _broadcast_shape(self, shape: tuple[int, ...], axis: int) -> tuple[int, ...]:
        if not -len(shape) <= axis < len(shape):
            raise ValueError(f"axis {axis} does not exist in values of shape {shape}")
        position: int = axis % len(shape)
        if shape[position] != len(self.mean):
            raise ValueError(
                f"axis {axis} must have {len(self.mean)} features, got values of shape {shape}"
            )
        return (len(self.mean), *(1 for _ in shape[position + 1 :]))

    def _transform_array(
        self, values: NumericArray, shape: tuple[int, ...]
    ) -> FloatArray:
        is_floating: bool = np.issubdtype(values.dtype, np.floating)
        if not is_floating and not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"values must be numeric, got dtype {values.dtype}")
        dtype: np.dtype[np.floating] = (
            cast("np.dtype[np.floating]", values.dtype)
            if is_floating
            else np.dtype(np.float64)
        )
        mean: FloatArray = np.array(self.mean, dtype=dtype).reshape(shape)
        deviation: FloatArray = np.array(self.standard_deviation, dtype=dtype).reshape(
            shape
        )
        return (values - mean) / deviation

    def _transform_tensor(
        self, values: torch.Tensor, shape: tuple[int, ...]
    ) -> torch.Tensor:
        import torch

        if values.is_complex() or values.dtype is torch.bool:
            raise TypeError(f"values must be numeric, got dtype {values.dtype}")
        dtype: torch.dtype = (
            values.dtype if values.is_floating_point() else torch.float32
        )
        key: tuple[torch.device, torch.dtype] = (values.device, dtype)
        statistics: torch.Tensor | None = self._statistics.get(key)
        if statistics is None:
            # A tensor made in inference mode could not take part in a later backward pass.
            with torch.inference_mode(False):
                statistics = torch.tensor(
                    (self.mean, self.standard_deviation),
                    dtype=dtype,
                    device=values.device,
                )
            self._statistics[key] = statistics
        return (values - statistics[0].reshape(shape)) / statistics[1].reshape(shape)

    @cached_property
    def _statistics(self) -> dict[tuple[torch.device, torch.dtype], torch.Tensor]:
        return {}
