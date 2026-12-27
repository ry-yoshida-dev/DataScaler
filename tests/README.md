# Tests

## Overview

Unit tests for the `data_scaler` package.

## Components

| Component | Description |
| --- | --- |
| [`test_feature_scaling.py`](test_feature_scaling.py) | Tests for each `FeatureScaling` shorthand. |
| [`test_fixed_standardizer.py`](test_fixed_standardizer.py) | Tests of `FixedStandardizer` on arrays. |
| [`test_fixed_standardizer_tensors.py`](test_fixed_standardizer_tensors.py) | Tests of `FixedStandardizer` on PyTorch tensors, skipped without PyTorch. |
| [`test_kind.py`](test_kind.py) | Tests that `kind` follows the configuration and matches the actual transformation. |
| [`test_parameters.py`](test_parameters.py) | Tests for the effects, validation, and registration of each parameter class. |
| [`test_config_presets.py`](test_config_presets.py) | Tests that every YAML preset builds its method at the defaults, and for `ScalingMethodConfig`. |
| [`test_properties.py`](test_properties.py) | Properties of all methods over generated matrices, such as that whatever was learned can be saved and loaded. |
| [`test_scaler.py`](test_scaler.py) | Tests for input checks, missing values, inverses, batches, persistence, impossible statistics, output checks, atomic saves, and pipelines across all methods. |

## Examples

```bash
uv run pytest
```
