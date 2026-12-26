from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

from sklearn.preprocessing import FunctionTransformer

from ...kind import ScalingKind
from ...method import ScalingMethod
from ...parameter import ScalingParameters
from ...scalers import InvertibleScaler
from ...statistics import StatisticSpec


@dataclass(frozen=True, kw_only=True)
class NoScalingParameters(ScalingParameters, method=ScalingMethod.NONE):
    """
    Features are used as they are.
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
        return ScalingKind.IDENTITY

    @property
    @override
    def state_attributes(self) -> Mapping[str, StatisticSpec]:
        """
        Get the fitted attributes that define a fitted scaler.

        Returns
        -------
        Mapping[str, StatisticSpec]
            No attributes, because nothing is learned.
        """
        return {}

    @override
    def build_transformer(self) -> FunctionTransformer:
        """
        Build an identity transformer.

        Returns
        -------
        FunctionTransformer
            The transformer.
        """
        return FunctionTransformer()

    @override
    def build_scaler(self) -> InvertibleScaler:
        """
        Build an unfitted scaler.

        Returns
        -------
        InvertibleScaler
            The scaler.
        """
        return InvertibleScaler(self, self.build_transformer())
