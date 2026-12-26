from __future__ import annotations

from pathlib import Path
from typing import overload

from .parameter import ScalingParameters
from .persistence import ParameterCodec, ScalerState
from .scaler import Scaler


class ScalerLoader:
    """
    Restores fitted scalers from their saved state.
    """

    @overload
    @staticmethod
    def from_state(state: ScalerState) -> Scaler: ...

    @overload
    @staticmethod
    def from_state[ScalerT: Scaler](
        state: ScalerState, scaler_type: type[ScalerT]
    ) -> ScalerT: ...

    @staticmethod
    def from_state(state: ScalerState, scaler_type: type[Scaler] = Scaler) -> Scaler:
        """
        Rebuild a fitted scaler.

        Parameters
        ----------
        state : ScalerState
            The state.
        scaler_type : type[Scaler]
            The capabilities the caller relies on, which the type checker then sees.

        Returns
        -------
        Scaler
            The fitted scaler of the original concrete type.

        Raises
        ------
        TypeError
            If the method of the state does not offer ``scaler_type``.
        ValueError
            If the parameters or attributes do not fit the method.
        """
        parameters: ScalingParameters = ParameterCodec.decode(
            ScalingParameters.type_of(state.method), state.parameters
        )
        scaler: Scaler = parameters.build_scaler()
        if not isinstance(scaler, scaler_type):
            raise TypeError(
                f"Method {state.method.name} builds {type(scaler).__name__}, which does not offer {scaler_type.__name__}"
            )
        scaler.restore_state(state)
        return scaler

    @overload
    @staticmethod
    def load(path: Path) -> Scaler: ...

    @overload
    @staticmethod
    def load[ScalerT: Scaler](path: Path, scaler_type: type[ScalerT]) -> ScalerT: ...

    @staticmethod
    def load(path: Path, scaler_type: type[Scaler] = Scaler) -> Scaler:
        """
        Read a fitted scaler written by ``Scaler.save``.

        Pickle is not involved, so loading an untrusted file cannot run code.

        Parameters
        ----------
        path : Path
            The file to read.
        scaler_type : type[Scaler]
            The capabilities the caller relies on, which the type checker then sees.

        Returns
        -------
        Scaler
            The fitted scaler of the original concrete type.

        Raises
        ------
        TypeError
            If the saved method does not offer ``scaler_type``.
        ValueError
            If the file is not a valid scaler state.
        """
        return ScalerLoader.from_state(ScalerState.load(path), scaler_type)
