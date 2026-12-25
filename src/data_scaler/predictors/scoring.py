"""Structural type for estimators that score themselves."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from array_type import NumericArray
from numpy.typing import NDArray

from ..predictor import PredictorLike


class ScoringPredictorLike[PredictionT: np.generic](
    PredictorLike[PredictionT], Protocol
):
    """
    Structural type for estimators with a default quality measure.
    """

    def score(self, X: NumericArray, y: NDArray[np.generic], /) -> float:
        """
        Measure the quality of the predictions.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.
        y : NDArray[np.generic]
            The targets.

        Returns
        -------
        float
            The score, where higher is better.
        """
        ...
