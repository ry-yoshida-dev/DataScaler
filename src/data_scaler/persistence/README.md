# persistence

## Overview

The pickle-free form of fitted scalers. [`ScalerLoader`](../loader.py) restores scalers from it; it stays outside this folder because it needs every scaling method, which in turn needs these files.

## Components

| Component | Description |
|-----------|-------------|
| [state.py](./state.py) | `ScalerState`, the fitted statistics and parameters in a NumPy archive. |
| [codec.py](./codec.py) | `ParameterCodec`, which converts parameters to and from JSON values. |
