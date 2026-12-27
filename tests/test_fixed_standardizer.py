from __future__ import annotations

import subprocess
import sys
from typing import cast

import numpy as np
import pytest
from array_type import FloatArray, NumericArray
from dataclass_initializer import DataclassInitializer

from data_scaler import FixedStandardizer, StandardScalingParameters

STANDARDIZATION: FixedStandardizer = FixedStandardizer(
    mean=(1.0, 2.0, 3.0), standard_deviation=(2.0, 4.0, 5.0)
)


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
def test_standardizes_along_any_axis(axis: int) -> None:
    values: FloatArray = np.random.default_rng(0).normal(size=(3, 3, 3))
    result: FloatArray = STANDARDIZATION.transform(values, axis=axis)
    expected: FloatArray = (np.moveaxis(values, axis, -1) - [1.0, 2.0, 3.0]) / [
        2.0,
        4.0,
        5.0,
    ]
    np.testing.assert_allclose(np.moveaxis(result, axis, -1), expected)


def test_equals_a_fitted_scaler_with_the_same_statistics() -> None:
    values: FloatArray = np.random.default_rng(1).normal(3.0, 2.0, size=(50, 3))
    means: list[float] = cast("list[float]", values.mean(axis=0).tolist())
    deviations: list[float] = cast("list[float]", values.std(axis=0).tolist())
    fixed: FixedStandardizer = FixedStandardizer(
        mean=tuple(means), standard_deviation=tuple(deviations)
    )
    np.testing.assert_allclose(
        fixed.transform(values),
        StandardScalingParameters().build_scaler().fit_transform(values),
        atol=1e-12,
    )


def test_keeps_floating_point_types_and_leaves_the_input_alone() -> None:
    values: FloatArray = np.ones((2, 3), dtype=np.float32)
    assert STANDARDIZATION.transform(values).dtype == np.float32
    np.testing.assert_array_equal(values, 1.0)
    integers: NumericArray = np.full((2, 3), 200, dtype=np.uint8)
    scaled: FloatArray = STANDARDIZATION.transform(integers)
    assert scaled.dtype == np.float64
    np.testing.assert_allclose(scaled, [[99.5, 49.5, 39.4]] * 2)


@pytest.mark.parametrize(
    ("mean", "standard_deviation", "message"),
    [
        ((), (), "one value per feature"),
        ((0.0, 0.0), (1.0,), "one value per feature"),
        ((float("nan"),), (1.0,), "finite"),
        ((0.0,), (0.0,), "positive"),
    ],
)
def test_refuses_impossible_statistics(
    mean: tuple[float, ...], standard_deviation: tuple[float, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = FixedStandardizer(mean=mean, standard_deviation=standard_deviation)


def test_refuses_values_that_do_not_fit() -> None:
    with pytest.raises(ValueError, match="3 features"):
        _ = STANDARDIZATION.transform(np.zeros((3, 4)))
    with pytest.raises(ValueError, match="does not exist"):
        _ = STANDARDIZATION.transform(np.zeros((3, 3)), axis=2)
    with pytest.raises(TypeError, match="numeric"):
        _ = STANDARDIZATION.transform(np.array([["a", "b", "c"]]))


def test_builds_from_a_config_section() -> None:
    built: FixedStandardizer = DataclassInitializer.build(
        FixedStandardizer,
        {"mean": [1.0, 2.0, 3.0], "standard_deviation": [2.0, 4.0, 5.0]},
    )
    assert built == STANDARDIZATION


def test_the_package_does_not_load_torch() -> None:
    code: str = "import sys, data_scaler; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
