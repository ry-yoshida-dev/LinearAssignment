"""Tests for AssignmentSolver base behavior."""

from __future__ import annotations

import numpy as np
import pytest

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

    @pytest.mark.parametrize("method", list(AssignmentSolverMethod))
    @pytest.mark.parametrize("value_type", list(AssignmentValueType))
    @pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
    def test_empty_matrix_has_no_pairs(
        self,
        method: AssignmentSolverMethod,
        value_type: AssignmentValueType,
        shape: tuple[int, int],
    ) -> None:
        matrix = AssignmentMatrix(value=np.empty(shape), value_type=value_type)
        rows, columns = method.build().run_assignment(matrix)
        assert rows.shape == columns.shape == (0,)
        assert rows.dtype == columns.dtype == np.dtype(np.int64)

    def test_solver_str(self) -> None:
        solver = AssignmentSolverMethod.HUNGARIAN.build()
        assert str(solver) == "HungarianAssignmentSolver()"
