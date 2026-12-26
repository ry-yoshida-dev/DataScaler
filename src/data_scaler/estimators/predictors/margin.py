"""Structural type for estimators that compute decision margins."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from array_type import FloatArray, NumericArray

from .scoring import ScoringPredictorLike


class MarginPredictorLike[PredictionT: np.generic](
    ScoringPredictorLike[PredictionT], Protocol
):
    """
    Structural type for classifiers that compute decision margins.
    """

    def decision_function(self, X: NumericArray, /) -> FloatArray:
        """
        Compute the decision margins.

        Parameters
        ----------
        X : NumericArray
            The feature matrix.

        Returns
        -------
        FloatArray
            The margins with shape (n_samples,) for two classes, and usually
            (n_samples, n_classes) for more.
        """
        ...
