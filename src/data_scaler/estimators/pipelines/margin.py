"""Structural type for pipelines that end with a margin classifier."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from array_type import FloatArray, NumericArray

from .scoring import ScoringPipelineLike


class MarginPipelineLike[PredictionT: np.generic](
    ScoringPipelineLike[PredictionT], Protocol
):
    """
    Structural type for a scaling pipeline whose classifier computes decision margins.
    """

    def decision_function(self, X: NumericArray) -> FloatArray:
        """
        Scale features and compute the decision margins.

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
