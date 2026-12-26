from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast, overload

import numpy as np
from array_type import FloatArray, NumericArray
from numpy.typing import NDArray
from parameter_validator import ParameterValidator
from sklearn.pipeline import Pipeline

from .estimators import (
    MarginPipelineLike,
    MarginPredictorLike,
    PipelineLike,
    PredictorLike,
    ProbabilisticPipelineLike,
    ProbabilisticPredictorLike,
    ScoringPipelineLike,
    ScoringPredictorLike,
    TransformerLike,
)
from .kind import ScalingKind
from .method import ScalingMethod
from .persistence import ParameterCodec
from .statistics import StatisticSpec
from .types import JsonValue

if TYPE_CHECKING:
    from .scaler import Scaler


@dataclass(frozen=True, kw_only=True)
class ScalingParameters(ABC):
    """
    Base class for the configuration of a scaling method.

    Each concrete subclass names its method in the class statement, such as
    ``class StandardScalingParameters(ScalingParameters, method=ScalingMethod.STANDARD)``,
    which registers it so that the parameter type of a method can be looked up.

    Attributes
    ----------
    method : ScalingMethod
        The method these parameters configure.
    is_nan_allowed : bool
        Whether NaN marks missing values, which are ignored while learning and
        stay NaN in the output. When False, NaN raises ValueError.

    Raises
    ------
    TypeError
        If a field does not have its annotated type.
    ValueError
        If a value is out of range for this method.
    OverflowError
        If an integer in a real-valued field is too large for a float.
    """

    method: ClassVar[ScalingMethod]
    _types: ClassVar[dict[ScalingMethod, type[ScalingParameters]]] = {}

    is_nan_allowed: bool = False

    def __init_subclass__(cls, *, method: ScalingMethod) -> None:
        super().__init_subclass__()
        if method in ScalingParameters._types:
            raise TypeError(f"{method.value} already has parameters")
        cls.method = method
        ScalingParameters._types[method] = cls

    @staticmethod
    def type_of(method: ScalingMethod) -> type[ScalingParameters]:
        """
        Get the parameter type of a method.

        Parameters
        ----------
        method : ScalingMethod
            The method.

        Returns
        -------
        type[ScalingParameters]
            The registered parameter type.
        """
        return ScalingParameters._types[method]

    def __post_init__(self) -> None:
        ParameterValidator.require_booleans(is_nan_allowed=self.is_nan_allowed)
        self._validate_values()

    def encode(self) -> dict[str, JsonValue]:
        """
        Convert the configuration to JSON-compatible values.

        Returns
        -------
        dict[str, JsonValue]
            The values by field name.
        """
        return ParameterCodec.encode(self)

    @property
    @abstractmethod
    def kind(self) -> ScalingKind:
        """
        Get what this method does to the values.

        Returns
        -------
        ScalingKind
            The kind.
        """

    @property
    @abstractmethod
    def state_attributes(self) -> Mapping[str, StatisticSpec]:
        """
        Get the fitted attributes that define a fitted scaler.

        Returns
        -------
        Mapping[str, StatisticSpec]
            The shape of each attribute by name, prefixed by ``step.`` inside a
            pipeline.
        """

    @property
    def empty_state_attributes(self) -> frozenset[str]:
        """
        Get the state attributes that this configuration leaves empty after fitting.

        Returns
        -------
        frozenset[str]
            The attribute names, none by default.
        """
        return frozenset()

    def validate_statistics(
        self, statistics: Mapping[str, NDArray[np.generic]]
    ) -> None:
        """
        Check what this method requires of its fitted statistics together.

        Nothing is required by default.

        Parameters
        ----------
        statistics : Mapping[str, NDArray[np.generic]]
            The statistics by attribute name, whose shapes are already checked.

        Raises
        ------
        ValueError
            If the statistics cannot come from fitting this method.
        """
        _ = statistics

    def validate_output(self, X: NumericArray, output: FloatArray) -> None:
        """
        Check what this method requires of its scaled features.

        Nothing is required by default.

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
        _ = X, output

    @abstractmethod
    def build_transformer(self) -> TransformerLike:
        """
        Build an unfitted scikit-learn transformer, without input checks.

        Returns
        -------
        TransformerLike
            The transformer, usable as a pipeline step.
        """

    @abstractmethod
    def build_scaler(self) -> Scaler:
        """
        Build an unfitted scaler.

        Returns
        -------
        Scaler
            The scaler.
        """

    @overload
    def build_pipeline[PredictionT: np.generic](
        self, estimator: ProbabilisticPredictorLike[PredictionT]
    ) -> ProbabilisticPipelineLike[PredictionT]: ...

    @overload
    def build_pipeline[PredictionT: np.generic](
        self, estimator: MarginPredictorLike[PredictionT]
    ) -> MarginPipelineLike[PredictionT]: ...

    @overload
    def build_pipeline[PredictionT: np.generic](
        self, estimator: ScoringPredictorLike[PredictionT]
    ) -> ScoringPipelineLike[PredictionT]: ...

    @overload
    def build_pipeline[PredictionT: np.generic](
        self, estimator: PredictorLike[PredictionT]
    ) -> PipelineLike[PredictionT]: ...

    def build_pipeline[PredictionT: np.generic](
        self, estimator: PredictorLike[PredictionT]
    ) -> PipelineLike[PredictionT]:
        """
        Build a pipeline that applies this scaling before an estimator.

        Parameters
        ----------
        estimator : PredictorLike[PredictionT]
            The scikit-learn estimator to run on the scaled features.

        Returns
        -------
        PipelineLike[PredictionT]
            A pipeline with a ``scaler`` step and an ``estimator`` step, which also
            offers ``score``, ``predict_proba``, and ``decision_function`` when
            the estimator does.
        """
        return Pipeline(
            [("scaler", self.build_transformer()), ("estimator", estimator)]
        )

    def _validate_values(self) -> None:
        """Check the fields that this method adds."""
        return None

    @staticmethod
    def _is_close(actual: FloatArray, expected: FloatArray) -> NDArray[np.bool_]:
        # Half the digits of the type leaves room for rounding in other formulas.
        precision: float = float(
            cast(float, np.finfo(np.result_type(actual.dtype, np.float16)).eps)
        )
        tolerance: float = math.sqrt(precision)
        return np.isclose(actual, expected, rtol=tolerance, atol=0.0)

    @staticmethod
    def _require_close(name: str, actual: FloatArray, expected: FloatArray) -> None:
        if not ScalingParameters._is_close(actual, expected).all():
            raise ValueError(f"Statistic {name} disagrees with the other statistics")

    @staticmethod
    def _require_scale(
        name: str, scale: FloatArray, expected: FloatArray, *, fallback: float
    ) -> None:
        # scikit-learn replaces a near-zero divisor with one, which gives the fallback.
        is_expected: NDArray[np.bool_] = ScalingParameters._is_close(scale, expected)
        is_fallback: NDArray[np.bool_] = ScalingParameters._is_close(
            scale, np.full_like(scale, fallback)
        )
        if not (is_expected | is_fallback).all():
            raise ValueError(f"Statistic {name} disagrees with the other statistics")
