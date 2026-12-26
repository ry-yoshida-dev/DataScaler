# statistics

## Overview

Descriptions of fitted statistics, which scalers check after fitting and after loading.

## Components

| Component | Description |
|-----------|-------------|
| [spec.py](./spec.py) | `StatisticSpec`, the shape and constraint of one statistic. |
| [shape.py](./shape.py) | `StatisticShape`, the array shape relative to the features seen. |
| [constraint.py](./constraint.py) | `StatisticConstraint`, what the values must satisfy beyond being finite. |
