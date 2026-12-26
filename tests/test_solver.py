"""Tests for AssignmentSolver base behavior."""

from __future__ import annotations

import numpy as np

from linear_assignment import (
    AssignmentMatrix,
    AssignmentSolverMethod,
    AssignmentValueType,
    HungarianAssignmentSolver,
)


class TestAssignmentSolverBase:
    """Shared solver interface."""

    def test_1x1_matrix_shortcut(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[42.0]]),
            value_type=AssignmentValueType.COST,
        )
        solver = HungarianAssignmentSolver()
        rows, columns = solver.run_assignment(matrix)
        np.testing.assert_array_equal(rows, np.array([0]))
        np.testing.assert_array_equal(columns, np.array([0]))

    def test_solver_str(self) -> None:
        solver = AssignmentSolverMethod.HUNGARIAN.build()
        assert str(solver) == "HungarianAssignmentSolver()"
