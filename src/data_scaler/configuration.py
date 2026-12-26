"""Structural type for what a scaler needs from its configuration."""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Protocol

import numpy as np
from array_type import FloatArray, NumericArray
from numpy.typing import NDArray

from .kind import ScalingKind
from .method import ScalingMethod
from .statistics import StatisticSpec
from .types import JsonValue


class ScalingConfigurationLike(Protocol):
    """
    Structural type for the configuration of a scaler.

    Attributes
    ----------
    method : ScalingMethod
        The method this configuration belongs to.
    is_nan_allowed : bool
        Whether NaN marks missing values.
    """

    method: ClassVar[ScalingMethod]

    @property
    def is_nan_allowed(self) -> bool:
        """
        Get whether NaN marks missing values.

        Returns
        -------
        bool
            True when NaN is allowed.
        """
        ...

    @property
    def kind(self) -> ScalingKind:
        """
        Get what this method does to the values.

        Returns
        -------
        ScalingKind
            The kind.
        """
        ...

    @property
    def state_attributes(self) -> Mapping[str, StatisticSpec]:
        """
        Get the fitted attributes that define a fitted scaler.

        Returns
        -------
        Mapping[str, StatisticSpec]
            The shape of each attribute by name, prefixed by ``step.`` inside a
            pipeline.
        """
        ...

    @property
    def empty_state_attributes(self) -> frozenset[str]:
        """
        Get the state attributes that this configuration leaves empty after fitting.

        Returns
        -------
        frozenset[str]
            The attribute names.
        """
        ...

    def validate_statistics(
        self, statistics: Mapping[str, NDArray[np.generic]]
    ) -> None:
        """
        Check what this method requires of its fitted statistics together.

        Parameters
        ----------
        statistics : Mapping[str, NDArray[np.generic]]
            The statistics by attribute name, whose shapes are already checked.

        Raises
        ------
        ValueError
            If the statistics cannot come from fitting this method.
        """
        ...

    def validate_output(self, X: NumericArray, output: FloatArray) -> None:
        """
        Check what this method requires of its scaled features.

        Parameters
        ----------
        X : NumericArray
            The features before scaling.
        output : FloatArray
            The scaled features.

        Raises
        ------
        ValueError
            If the output is wrong without being non-finite.
        """
        ...

    def encode(self) -> dict[str, JsonValue]:
        """
        Convert the configuration to JSON-compatible values.

        Returns
        -------
        dict[str, JsonValue]
            The values by field name.
        """
        ...
