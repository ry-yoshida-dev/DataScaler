# quantile

## Overview

Mapping of each feature through its empirical distribution to a uniform or normal one.

## Components

| Component | Description |
|-----------|-------------|
| [parameter.py](./parameter.py) | `QuantileScalingParameters`, the number of quantiles, subsampling, and the output distribution. |
| [output_distribution.py](./output_distribution.py) | `OutputDistribution`, the distribution the output follows. |
