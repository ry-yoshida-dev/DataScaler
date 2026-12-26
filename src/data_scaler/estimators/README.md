# estimators

## Overview

Structural types of the scikit-learn objects that scaling builds and wraps, so that the type checker sees what each one offers.

## Components

| Component | Description |
|-----------|-------------|
| [transformer.py](./transformer.py) | `TransformerLike`, the transformers that scalers wrap. |
| [transformers/](./transformers/README.md) | Transformers with more capabilities. |
| [predictor.py](./predictor.py) | `PredictorLike`, the estimators that a scaling pipeline can end with. |
| [predictors/](./predictors/README.md) | Estimators with more capabilities. |
| [pipeline.py](./pipeline.py) | `PipelineLike`, a scaling step followed by an estimator. |
| [pipelines/](./pipelines/README.md) | Pipelines with more capabilities. |
