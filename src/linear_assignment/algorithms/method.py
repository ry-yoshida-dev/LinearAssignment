"""Assignment solver methods."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .solver import AssignmentSolver


class AssignmentSolverMethod(Enum):
    """
    Algorithm that solves an assignment problem.

    Attributes
    ----------
    HUNGARIAN
        Global optimum through the Hungarian algorithm.
    MUTUAL_OPTIMAL
        Only pairs that are the best of both their row and their column.
    GREEDY
        Best available pairs first, skipping used rows and columns.
    """

    HUNGARIAN = "Hungarian"
    MUTUAL_OPTIMAL = "MutualOptimal"
    GREEDY = "Greedy"

    def build(self) -> AssignmentSolver:
        """
        Create the solver that implements this method.

        Returns
        -------
        AssignmentSolver
            A new solver instance.
        """
        from .solvers import (
            GreedyAssignmentSolver,
            HungarianAssignmentSolver,
            MutualOptimalAssignmentSolver,
        )

        match self:
            case AssignmentSolverMethod.HUNGARIAN:
                return HungarianAssignmentSolver()
            case AssignmentSolverMethod.MUTUAL_OPTIMAL:
                return MutualOptimalAssignmentSolver()
            case AssignmentSolverMethod.GREEDY:
                return GreedyAssignmentSolver()
