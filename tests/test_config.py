"""Tests for AssignmentSolverConfig and its YAML presets."""

from __future__ import annotations

from importlib.resources import files
from importlib.resources.abc import Traversable

import pytest
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from linear_assignment import (
    AssignmentSolverConfig,
    AssignmentSolverMethod,
    GreedyAssignmentSolver,
    HungarianAssignmentSolver,
)

_CONFIG: Traversable = files("linear_assignment") / "config"

_PRESETS: dict[str, AssignmentSolverConfig] = {
    "hungarian": AssignmentSolverConfig(),
    "greedy": AssignmentSolverConfig(method=AssignmentSolverMethod.GREEDY),
    "mutual_optimal": AssignmentSolverConfig(
        method=AssignmentSolverMethod.MUTUAL_OPTIMAL
    ),
}


def _load(name: str) -> DictConfig:
    cfg = OmegaConf.create((_CONFIG / f"{name}.yaml").read_text())
    assert isinstance(cfg, DictConfig)
    return cfg


class TestAssignmentSolverConfig:
    """Construction and solver building."""

    def test_default_is_hungarian(self) -> None:
        solver = AssignmentSolverConfig().build_solver()
        assert isinstance(solver, HungarianAssignmentSolver)

    def test_builds_from_a_section(self) -> None:
        config = DataclassInitializer.build(
            AssignmentSolverConfig, {"method": "Greedy"}
        )
        assert isinstance(config.build_solver(), GreedyAssignmentSolver)

    def test_rejects_method_given_by_string(self) -> None:
        with pytest.raises(TypeError, match="method"):
            AssignmentSolverConfig(method="Greedy")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


class TestConfigPresets:
    """Every packaged preset builds and holds the defaults of its method."""

    def test_presets_are_listed(self) -> None:
        names = sorted(
            preset.name.removesuffix(".yaml")
            for preset in _CONFIG.iterdir()
            if preset.name.endswith(".yaml")
        )
        assert names == sorted(_PRESETS)

    @pytest.mark.parametrize(("name", "expected"), list(_PRESETS.items()))
    def test_preset_builds_the_defaults(
        self, name: str, expected: AssignmentSolverConfig
    ) -> None:
        config = DictConfigHandler(
            OmegaConf.create({"solver": _load(name)})
        ).build_dataclass(AssignmentSolverConfig, "solver")
        assert config == expected
        assert config.build_solver().method is expected.method
