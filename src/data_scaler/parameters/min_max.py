from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import FloatArray
from numpy.typing import NDArray
from parameter_validator import ParameterValidator
from sklearn.preprocessing import MinMaxScaler

from ..parameter import ScalingParameters
from ..scalers import IncrementalScaler
from ..scaling_kind import ScalingKind
from ..scaling_strategy import ScalingStrategy
from ..statistic_constraint import StatisticConstraint
from ..statistic_shape import StatisticShape
from ..statistic_spec import StatisticSpec


@dataclass(frozen=True, kw_only=True)
class MinMaxScalingParameters(ScalingParameters):
    """
    Each feature is rescaled to a fixed range.

    Attributes
    ----------
    minimum : float
        The value that the smallest training value of each feature maps to.
    maximum : float
        The value that the largest training value of each feature maps to.
    is_clipped : bool
        Whether unseen values are clipped to the range.

    Raises
    ------
    ValueError
        If the bounds are not finite with minimum below maximum.
    """

    minimum: float = 0.0
    maximum: float = 1.0
    is_clipped: bool = False

    @override
    def _validate_values(self) -> None:
        ParameterValidator.require_finite_numbers(
            minimum=self.minimum, maximum=self.maximum
        )
        ParameterValidator.require_booleans(is_clipped=self.is_clipped)
        if self.minimum >= self.maximum:
            raise ValueError(
                f"minimum must be below maximum, got {self.minimum} and {self.maximum}"
            )

    @property
    @override
    def strategy(self) -> ScalingStrategy:
        """
        Get the identifier of this strategy.

        Returns
        -------
        ScalingStrategy
            The strategy.
        """
        return ScalingStrategy.MIN_MAX

    @property
    @override
    def kind(self) -> ScalingKind:
        """
        Get what this strategy does to the values.

        Returns
        -------
        ScalingKind
            The kind.
        """
        return ScalingKind.MONOTONIC if self.is_clipped else ScalingKind.AFFINE

    @property
    @override
    def state_attributes(self) -> Mapping[str, StatisticSpec]:
        """
        Get the fitted attributes that define a fitted scaler.

        Returns
        -------
        Mapping[str, StatisticSpec]
            The shape of each attribute by name.
        """
        return {
            "data_min_": StatisticSpec(StatisticShape.PER_FEATURE),
            "data_max_": StatisticSpec(StatisticShape.PER_FEATURE),
            "data_range_": StatisticSpec(
                StatisticShape.PER_FEATURE, StatisticConstraint.NON_NEGATIVE
            ),
            "scale_": StatisticSpec(
                StatisticShape.PER_FEATURE, StatisticConstraint.POSITIVE
            ),
            "min_": StatisticSpec(StatisticShape.PER_FEATURE),
            "n_samples_seen_": StatisticSpec(
                StatisticShape.SCALAR, StatisticConstraint.COUNT
            ),
            "n_features_in_": StatisticSpec(
                StatisticShape.SCALAR, StatisticConstraint.FEATURE_COUNT
            ),
        }

    @override
    def validate_statistics(
        self, statistics: Mapping[str, NDArray[np.generic]]
    ) -> None:
        """
        Check that the range, scale, and offset follow from the observed bounds.

        Parameters
        ----------
        statistics : Mapping[str, NDArray[np.generic]]
            The statistics by attribute name, whose shapes are already checked.

        Raises
        ------
        ValueError
            If the statistics disagree.
        """
        data_min: FloatArray = cast(FloatArray, statistics["data_min_"])
        data_max: FloatArray = cast(FloatArray, statistics["data_max_"])
        data_range: FloatArray = cast(FloatArray, statistics["data_range_"])
        scale: FloatArray = cast(FloatArray, statistics["scale_"])
        if np.greater(data_min, data_max).any():
            raise ValueError("data_min_ must not exceed data_max_")
        self._require_close("data_range_", data_range, data_max - data_min)
        lower: float = self.minimum
        upper: float = self.maximum
        with np.errstate(divide="ignore", invalid="ignore"):
            expected_scale: FloatArray = (upper - lower) / data_range
        self._require_scale("scale_", scale, expected_scale, fallback=upper - lower)
        self._require_close(
            "min_", cast(FloatArray, statistics["min_"]), lower - data_min * scale
        )

    @override
    def build_transformer(self) -> MinMaxScaler:
        """
        Build an unfitted transformer.

        Returns
        -------
        MinMaxScaler
            The transformer.
        """
        return MinMaxScaler(
            feature_range=(self.minimum, self.maximum), clip=self.is_clipped
        )

    @override
    def build_scaler(self) -> IncrementalScaler:
        """
        Build an unfitted scaler.

        Returns
        -------
        IncrementalScaler
            The scaler.
        """
        return IncrementalScaler(self, self.build_transformer())
