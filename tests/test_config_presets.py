from __future__ import annotations

import unittest
from importlib.resources import files
from importlib.resources.abc import Traversable

from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from data_scaler import (
    RobustScalingParameters,
    ScalingMethod,
    ScalingMethodConfig,
    ScalingParameters,
)

CONFIG: Traversable = files("data_scaler") / "config"


def build(text: str) -> ScalingMethodConfig:
    cfg = OmegaConf.create({"scaling": OmegaConf.create(text)})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg).build_dataclass(ScalingMethodConfig, "scaling")


class TestPresets(unittest.TestCase):
    def test_every_method_has_one_preset(self) -> None:
        names = {
            entry.name.removesuffix(".yaml")
            for entry in CONFIG.iterdir()
            if entry.name.endswith(".yaml")
        }
        self.assertEqual(names, {method.value for method in ScalingMethod})

    def test_every_preset_holds_every_field_at_its_default(self) -> None:
        for method in ScalingMethod:
            with self.subTest(method=method.value):
                config = build((CONFIG / f"{method.value}.yaml").read_text())
                defaults: ScalingParameters = ScalingParameters.type_of(method)()
                self.assertIs(config.method, method)
                self.assertEqual(config.build_parameters(), defaults)
                self.assertEqual(set(config.parameters), set(defaults.encode()))
                self.assertIs(config.build_scaler().parameters.method, method)


class TestMethodConfig(unittest.TestCase):
    def test_builds_the_parameters_it_names(self) -> None:
        config = build(
            "method: robust\nparameters:\n  lower_percentile: 10.0\n  upper_percentile: 90.0"
        )
        self.assertEqual(
            config.build_parameters(),
            RobustScalingParameters(lower_percentile=10.0, upper_percentile=90.0),
        )

    def test_missing_parameters_take_their_defaults(self) -> None:
        self.assertEqual(
            build("method: robust").build_parameters(), RobustScalingParameters()
        )

    def test_rejects_invalid_parameters_on_construction(self) -> None:
        with self.assertRaises(ValueError):
            _ = ScalingMethodConfig(
                ScalingMethod.ROBUST,
                {"lower_percentile": 90.0, "upper_percentile": 10.0},
            )
        with self.assertRaises(ValueError):
            _ = ScalingMethodConfig(ScalingMethod.ROBUST, {"unknown": 1.0})
        with self.assertRaises(TypeError):
            _ = ScalingMethodConfig(ScalingMethod.ROBUST, {"lower_percentile": 10})

    def test_configs_are_equal_when_they_build_equal_parameters(self) -> None:
        self.assertEqual(
            ScalingMethodConfig(ScalingMethod.STANDARD),
            ScalingMethodConfig(ScalingMethod.STANDARD, {"is_centered": True}),
        )
        self.assertNotEqual(
            ScalingMethodConfig(ScalingMethod.STANDARD),
            ScalingMethodConfig(ScalingMethod.STANDARD, {"is_centered": False}),
        )
