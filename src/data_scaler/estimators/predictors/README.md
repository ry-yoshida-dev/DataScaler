# predictors

## Overview

Structural types of estimators that extend [`PredictorLike`](../predictor.py), from less to more capable. `build_pipeline` selects the matching pipeline type from them, preferring probabilities for a classifier that also computes margins.

## Components

| Component | Description |
|-----------|-------------|
| [scoring.py](./scoring.py) | `ScoringPredictorLike`, which adds `score`. |
| [margin.py](./margin.py) | `MarginPredictorLike`, which adds `decision_function`. |
| [probabilistic.py](./probabilistic.py) | `ProbabilisticPredictorLike`, which adds `predict_proba`. |
