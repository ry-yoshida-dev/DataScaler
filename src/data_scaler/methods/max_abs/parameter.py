from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import FloatArray
from numpy.typing import NDArray
from sklearn.preprocessing import MaxAbsScaler

from ...kind import ScalingKind
from ...method import ScalingMethod
from ...parameter import ScalingParameters
from ...scalers import IncrementalScaler
from ...statistics import StatisticConstraint, StatisticShape, StatisticSpec


@dataclass(frozen=True, kw_only=True)
class MaxAbsScalingParameters(ScalingParameters, method=ScalingMethod.MAX_ABS):
    """
    Each feature is divided by its largest absolute value, keeping zeros.
    """

    @property
    @override
    def kind(self) -> ScalingKind:
        """
        Get what this method does to the values.

        Returns
        -------
        ScalingKind
            The kind.
        """
        return ScalingKind.PROPORTIONAL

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
            "max_abs_": StatisticSpec(
                StatisticShape.PER_FEATURE, StatisticConstraint.NON_NEGATIVE
            ),
            "scale_": StatisticSpec(
                StatisticShape.PER_FEATURE, StatisticConstraint.POSITIVE
            ),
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
        Check that the scale follows from the largest absolute value.

        Parameters
        ----------
        statistics : Mapping[str, NDArray[np.generic]]
            The statistics by attribute name, whose shapes are already checked.

        Raises
        ------
        ValueError
            If the statistics disagree.
        """
        self._require_scale(
            "scale_",
            cast(FloatArray, statistics["scale_"]),
            cast(FloatArray, statistics["max_abs_"]),
            fallback=1.0,
        )

    @override
    def build_transformer(self) -> MaxAbsScaler:
        """
        Build an unfitted transformer.

        Returns
        -------
        MaxAbsScaler
            The transformer.
        """
        return MaxAbsScaler()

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
