from __future__ import annotations

import json
import unittest
from collections.abc import Callable
from dataclasses import fields
from typing import cast

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import PowerTransformer

from data_scaler import (
    FloatArray,
    MaxAbsScalingParameters,
    MinMaxScalingParameters,
    Norm,
    NoScalingParameters,
    OutputDistribution,
    PowerScalingParameters,
    PowerTransformation,
    QuantileScalingParameters,
    RobustScalingParameters,
    ScalingMethod,
    ScalingParameters,
    StandardScalingParameters,
    UnitNormScalingParameters,
)

RANDOM: np.random.Generator = np.random.default_rng(0)
SKEWED: NDArray[np.float64] = RANDOM.lognormal(size=(300, 3))
ALL_METHODS: tuple[ScalingParameters, ...] = (
    NoScalingParameters(),
    StandardScalingParameters(),
    StandardScalingParameters(is_centered=False),
    MinMaxScalingParameters(minimum=-1.0, maximum=1.0),
    MaxAbsScalingParameters(),
    RobustScalingParameters(lower_percentile=10.0, upper_percentile=90.0),
    UnitNormScalingParameters(norm=Norm.L1),
    QuantileScalingParameters(
        n_quantiles=50, output_distribution=OutputDistribution.NORMAL
    ),
    PowerScalingParameters(),
    PowerScalingParameters(
        transformation=PowerTransformation.BOX_COX, is_standardized=False
    ),
)


class TestEffects(unittest.TestCase):
    def test_min_max_range_and_clipping(self) -> None:
        scaled: FloatArray = (
            MinMaxScalingParameters(minimum=-1.0, maximum=1.0)
            .build_scaler()
            .fit_transform(SKEWED)
        )
        np.testing.assert_allclose(scaled.min(axis=0), -1.0)
        np.testing.assert_allclose(scaled.max(axis=0), 1.0)
        clipped = MinMaxScalingParameters(is_clipped=True).build_scaler()
        clipped.fit(np.array([[0.0], [1.0]]))
        np.testing.assert_array_equal(clipped.transform(np.array([[5.0]])), [[1.0]])

    def test_standard_options(self) -> None:
        not_centered: FloatArray = (
            StandardScalingParameters(is_centered=False)
            .build_scaler()
            .fit_transform(SKEWED)
        )
        np.testing.assert_allclose(not_centered.std(axis=0), 1.0)
        self.assertGreater(float(not_centered.mean()), 0.1)

    def test_quantile_output_distributions(self) -> None:
        uniform: FloatArray = (
            QuantileScalingParameters(n_quantiles=100)
            .build_scaler()
            .fit_transform(SKEWED)
        )
        np.testing.assert_allclose(uniform.mean(axis=0), 0.5, atol=0.01)
        normal: FloatArray = (
            QuantileScalingParameters(
                n_quantiles=100, output_distribution=OutputDistribution.NORMAL
            )
            .build_scaler()
            .fit_transform(SKEWED)
        )
        np.testing.assert_allclose(normal.mean(axis=0), 0.0, atol=0.05)

    def test_power_matches_the_standardized_estimator(self) -> None:
        scaled: FloatArray = (
            PowerScalingParameters().build_scaler().fit_transform(SKEWED)
        )
        np.testing.assert_allclose(
            scaled, PowerTransformer().fit(SKEWED).transform(SKEWED)
        )

    def test_unit_norm_measures(self) -> None:
        scaled: FloatArray = (
            UnitNormScalingParameters(norm=Norm.MAX)
            .build_scaler()
            .fit_transform(SKEWED)
        )
        np.testing.assert_allclose(np.abs(scaled).max(axis=1), 1.0)


class TestPipeline(unittest.TestCase):
    def test_estimators_are_usable_as_raw_transformers(self) -> None:
        for parameters in ALL_METHODS:
            with self.subTest(parameters=parameters):
                estimator = parameters.build_transformer()
                _ = estimator.fit(SKEWED)
                self.assertEqual(estimator.transform(SKEWED).shape, SKEWED.shape)


class TestParameterValidation(unittest.TestCase):
    def test_every_field_is_keyword_only(self) -> None:
        for parameters in ALL_METHODS:
            with self.subTest(parameters=parameters):
                self.assertTrue(all(field.kw_only for field in fields(parameters)))

    def test_rejects_invalid_ranges(self) -> None:
        with self.assertRaises(ValueError):
            _ = MinMaxScalingParameters(minimum=1.0, maximum=0.0)
        with self.assertRaises(ValueError):
            _ = MinMaxScalingParameters(minimum=float("nan"))
        with self.assertRaises(ValueError):
            _ = MinMaxScalingParameters(maximum=float("inf"))
        with self.assertRaises(ValueError):
            _ = RobustScalingParameters(lower_percentile=75.0, upper_percentile=25.0)
        with self.assertRaises(ValueError):
            _ = RobustScalingParameters(lower_percentile=-1.0, upper_percentile=50.0)

    def test_rejects_invalid_quantile_counts(self) -> None:
        with self.assertRaises(ValueError):
            _ = QuantileScalingParameters(n_quantiles=1)
        with self.assertRaises(ValueError):
            _ = QuantileScalingParameters(n_quantiles=100, subsample=10)
        with self.assertRaises(TypeError):
            _ = QuantileScalingParameters(n_quantiles=cast(int, 1.5))
        with self.assertRaises(ValueError):
            _ = QuantileScalingParameters(random_state=-1)
        with self.assertRaises(ValueError):
            _ = QuantileScalingParameters(random_state=2**32)

    def test_rejects_fields_of_another_type_at_construction(self) -> None:
        builders: list[Callable[[], ScalingParameters]] = [
            lambda: StandardScalingParameters(
                is_centered=cast(bool, cast(object, "no"))
            ),
            lambda: StandardScalingParameters(
                is_nan_allowed=cast(bool, cast(object, 1))
            ),
            lambda: PowerScalingParameters(
                transformation=cast(PowerTransformation, cast(object, "box-cox"))
            ),
            lambda: UnitNormScalingParameters(norm=cast(Norm, cast(object, "l1"))),
            lambda: MinMaxScalingParameters(maximum=cast(float, cast(object, "1"))),
            lambda: MinMaxScalingParameters(minimum=cast(float, cast(object, False))),
            lambda: RobustScalingParameters(
                lower_percentile=cast(float, cast(object, "a"))
            ),
            lambda: RobustScalingParameters(
                upper_percentile=cast(float, cast(object, [75.0]))
            ),
        ]
        for index, build in enumerate(builders):
            with self.subTest(index=index), self.assertRaises(TypeError):
                _ = build()

    def test_rejects_numbers_too_large_for_a_float(self) -> None:
        with self.assertRaises(OverflowError):
            _ = MinMaxScalingParameters(minimum=10**400, maximum=10**401)
        with self.assertRaises(OverflowError):
            _ = RobustScalingParameters(upper_percentile=10**400)
        with self.assertRaises(ValueError):
            _ = MinMaxScalingParameters(maximum=float("inf"))

    def test_accepts_integers_in_float_fields(self) -> None:
        parameters = MinMaxScalingParameters(minimum=0, maximum=2)
        self.assertEqual((parameters.minimum, parameters.maximum), (0, 2))

    def test_numpy_scalars_encode_as_json_values(self) -> None:
        parameters = QuantileScalingParameters(
            n_quantiles=cast(int, cast(object, np.int64(50))),
            random_state=cast(int, cast(object, np.uint32(7))),
            is_nan_allowed=cast(bool, cast(object, np.True_)),
        )
        encoded = parameters.encode()
        self.assertEqual(json.loads(json.dumps(encoded)), encoded)
        self.assertIs(type(encoded["n_quantiles"]), int)
        self.assertIs(type(encoded["is_nan_allowed"]), bool)
        min_max = MinMaxScalingParameters(
            maximum=cast(float, cast(object, np.float32(2.0)))
        )
        self.assertIs(type(min_max.encode()["maximum"]), float)

    def test_every_field_is_checked_at_construction(self) -> None:
        # A field added without a runtime check fails here.
        for parameters in ALL_METHODS:
            for field in fields(parameters):
                with (
                    self.subTest(type=type(parameters).__name__, field=field.name),
                    self.assertRaises(TypeError),
                ):
                    build = cast(Callable[..., object], type(parameters))
                    _ = build(**{field.name: "invalid"})

    def test_unit_norm_rejects_missing_values(self) -> None:
        with self.assertRaises(ValueError):
            _ = UnitNormScalingParameters(is_nan_allowed=True)


class TestRegistry(unittest.TestCase):
    def test_every_method_has_its_parameter_type(self) -> None:
        for method in ScalingMethod:
            with self.subTest(method=method):
                self.assertIs(ScalingParameters.type_of(method)().method, method)

    def test_rejects_a_second_parameter_type_for_a_method(self) -> None:
        with self.assertRaises(TypeError):
            _ = type("Duplicate", (NoScalingParameters,), {}, method=ScalingMethod.NONE)
