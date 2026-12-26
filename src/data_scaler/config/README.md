# config

## Overview

YAML presets holding every parameter at its default, one per method in [methods/](../methods/README.md). Each preset names the method and its parameters and builds through `ScalingMethodConfig`. Copy a preset into an application config to change it.

## Components

| Component | Description |
|-----------|-------------|
| [none.yaml](./none.yaml) | No scaling. |
| [standard.yaml](./standard.yaml) | Zero mean and unit variance. |
| [min_max.yaml](./min_max.yaml) | A fixed range. |
| [max_abs.yaml](./max_abs.yaml) | Division by the largest absolute value. |
| [robust.yaml](./robust.yaml) | Median and percentile range. |
| [quantile.yaml](./quantile.yaml) | The empirical distribution. |
| [power.yaml](./power.yaml) | A learned power transformation. |
| [unit_norm.yaml](./unit_norm.yaml) | Per-sample length. |

## Examples

```yaml
scaling:
  method: robust
  parameters:
    lower_percentile: 10.0
    upper_percentile: 90.0
```

```python
scaler = (
    DictConfigHandler(cfg)
    .build_dataclass(ScalingMethodConfig, "scaling")
    .build_scaler()
)
```
