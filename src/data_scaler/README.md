# data_scaler

## Overview

Scaling and normalization methods. Parameter classes configure a method and build a `Scaler`, whose capabilities grow with what the method can do: every scaler transforms and saves, `InvertibleScaler` adds an inverse, and `IncrementalScaler` adds learning in batches.

## Components

| Component | Description |
|-----------|-------------|
| [method.py](./method.py) | `ScalingMethod`, the stable identifier of a method in configs and saved scalers. |
| [parameter.py](./parameter.py) | `ScalingParameters`, the abstract base class of configurations, which looks up the parameter class of a method. |
| [methods/](./methods/README.md) | Parameter classes of each method. |
| [method_config.py](./method_config.py) | `ScalingMethodConfig`, a method and its parameters as written in a config section. |
| [config/](./config/README.md) | YAML presets of every method at its defaults. |
| [kind.py](./kind.py) | `ScalingKind`, what a method does to the values. |
| [feature_scaling.py](./feature_scaling.py) | `FeatureScaling` enum, a shorthand for methods with default parameters. |
| [fixed_standardizer.py](./fixed_standardizer.py) | `FixedStandardizer`, standardization of arrays and tensors with a given mean and standard deviation. |
| [configuration.py](./configuration.py) | `ScalingConfigurationLike`, what a scaler needs from its configuration. |
| [scaler.py](./scaler.py) | `Scaler`, with strict `fit`, `transform`, and `save`. |
| [scalers/](./scalers/README.md) | Scalers with more capabilities. |
| [feature_validator.py](./feature_validator.py) | `FeatureValidator`, runtime checks of feature matrices. |
| [statistics/](./statistics/README.md) | Descriptions of fitted statistics. |
| [persistence/](./persistence/README.md) | The pickle-free form of fitted scalers. |
| [loader.py](./loader.py) | `ScalerLoader`, which restores fitted scalers. |
| [estimators/](./estimators/README.md) | Structural types of scikit-learn transformers, estimators, and pipelines. |
| [types.py](./types.py) | Type aliases for serialized parameters. |
