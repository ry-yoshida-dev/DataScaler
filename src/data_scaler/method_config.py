from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

from dataclass_initializer import DataclassInitializer

from .method import ScalingMethod
from .parameter import ScalingParameters

if TYPE_CHECKING:
    from .scaler import Scaler


@dataclass(frozen=True, eq=False)
class ScalingMethodConfig:
    """
    A scaling method and its parameters, as written in a config section.

    Builds from a section such as ``{method: robust, parameters: {lower_percentile: 10.0}}``
    through DataclassInitializer or DictConfigHandler. The parameters are validated on
    construction, and two configs are equal when they build equal parameters.

    Attributes
    ----------
    method : ScalingMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's parameter class; missing fields take their defaults.

    Raises
    ------
    TypeError
        If a parameter does not have the type of its field.
    ValueError
        If a parameter is unknown or out of range.
    """

    method: ScalingMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _ = self.build_parameters()

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ScalingMethodConfig):
            return NotImplemented
        return self.build_parameters() == other.build_parameters()

    def build_parameters(self) -> ScalingParameters:
        """
        Build the parameters of the method.

        Returns
        -------
        ScalingParameters
            The parameters.
        """
        return DataclassInitializer.build(
            ScalingParameters.type_of(self.method), self.parameters
        )

    def build_scaler(self) -> Scaler:
        """
        Build an unfitted scaler of the method.

        Returns
        -------
        Scaler
            The scaler.
        """
        return self.build_parameters().build_scaler()
