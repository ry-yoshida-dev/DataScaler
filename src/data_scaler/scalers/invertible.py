from __future__ import annotations

from array_type import FloatArray, NumericArray

from ..scaler import Scaler
from ..scaling_configuration import ScalingConfigurationLike
from ..transformers import InvertibleTransformerLike


class InvertibleScaler(Scaler):
    """
    Scaler whose transformation can be undone.

    Strategies that discard information offer no inverse, which the type checker
    rejects instead of a failure at runtime.

    Parameters
    ----------
    parameters : ScalingConfigurationLike
        The configuration this scaler was built from.
    transformer : InvertibleTransformerLike
        The wrapped transformer.
    """

    def __init__(
        self,
        parameters: ScalingConfigurationLike,
        transformer: InvertibleTransformerLike,
    ) -> None:
        super().__init__(parameters, transformer)
        self._invertible_transformer: InvertibleTransformerLike = transformer

    def inverse_transform(self, X: NumericArray) -> FloatArray:
        """
        Return scaled features to their original scale.

        Parameters
        ----------
        X : NumericArray
            The scaled features with shape (n_samples, n_features).

        Returns
        -------
        FloatArray
            The features on their original scale, in a new array.

        Raises
        ------
        NotFittedError
            If the scaler has not been fitted.
        TypeError
            If the features are not a numeric NumPy array.
        ValueError
            If the features are invalid, their number differs from fitting, or the
            result cannot be represented, such as a value outside the range that a
            power transformation can undo.
        """
        self._validate_fitted_shape(X)
        return self._to_output(self._invertible_transformer.inverse_transform(X), X)
