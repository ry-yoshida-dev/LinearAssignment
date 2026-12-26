"""Settings that choose an assignment solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from parameter_validator import ParameterValidator

from .method import AssignmentSolverMethod

if TYPE_CHECKING:
    from .solver import AssignmentSolver


@dataclass(frozen=True)
class AssignmentSolverConfig:
    """
    Assignment solver settings, as written in a config section.

    Builds from a section such as ``{method: Greedy}`` through DataclassInitializer or DictConfigHandler. No solver has tunable parameters yet, so the section holds only the method.

    Attributes
    ----------
    method : AssignmentSolverMethod
        The solver algorithm, written by value.
    """

    method: AssignmentSolverMethod = AssignmentSolverMethod.HUNGARIAN

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(AssignmentSolverMethod, method=self.method)

    def build_solver(self) -> AssignmentSolver:
        """
        Build the solver of the method.

        Returns
        -------
        AssignmentSolver
            A new solver instance.
        """
        return self.method.build()
