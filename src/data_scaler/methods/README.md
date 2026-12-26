# methods

## Overview

Parameter classes for each scaling method, with the enums that only their own method uses. Every parameter class is frozen, validates its fields on construction, registers itself under its [`ScalingMethod`](../method.py), and builds a scaler via `build_scaler()`, a raw transformer via `build_transformer()`, or a pipeline via `build_pipeline()`.

## Components

| Component | Description |
|-----------|-------------|
| [none/](./none/README.md) | `NoScalingParameters`, the identity. |
| [standard/](./standard/README.md) | `StandardScalingParameters`, zero mean and unit variance. |
| [min_max/](./min_max/README.md) | `MinMaxScalingParameters`, a fixed range. |
| [max_abs/](./max_abs/README.md) | `MaxAbsScalingParameters`, division by the largest absolute value. |
| [robust/](./robust/README.md) | `RobustScalingParameters`, median and percentile range. |
| [quantile/](./quantile/README.md) | `QuantileScalingParameters` and `OutputDistribution`, the empirical distribution. |
| [power/](./power/README.md) | `PowerScalingParameters` and `PowerTransformation`, a learned power transformation. |
| [unit_norm/](./unit_norm/README.md) | `UnitNormScalingParameters` and `Norm`, per-sample length. |
