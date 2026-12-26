"""Structural type for pipelines that end with a scoring estimator."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from array_type import NumericArray
from numpy.typing import NDArray

from ..pipeline import PipelineLike


class ScoringPipelineLike[PredictionT: np.generic](PipelineLike[PredictionT], Protocol):
    """
    Structural type for a scaling pipeline whose estimator has a quality measure.
    """

    def score(self, X: NumericArray, y: NDArray[np.generic]) -> float:
        """
        Scale features and measure the quality of the predictions.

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
