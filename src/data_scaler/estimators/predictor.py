"""Structural type for estimators at the end of a scaling pipeline."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from array_type import NumericArray
from numpy.typing import NDArray


class PredictorLike[PredictionT: np.generic](Protocol):
    """
    Structural type for estimators, parameterized by their prediction type.

    The parameter carries through a pipeline, so estimators keep their distinct
    prediction types after wrapping.
    """

    def fit(self, X: NumericArray, y: NDArray[np.generic], /) -> object:
        """
        Learn from the scaled features.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.
        y : NDArray[np.generic]
            The targets, numbers or labels, which some estimators ignore.

        Returns
        -------
        object
            The fitted estimator.
        """
        ...

    def predict(self, X: NumericArray) -> NDArray[PredictionT]:
        """
        Predict targets.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.

        Returns
        -------
        NDArray[PredictionT]
            The predictions with shape (n_samples,).
        """
        ...
