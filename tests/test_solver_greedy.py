"""Tests for GreedyAssignmentSolver."""

from __future__ import annotations

import numpy as np
from array_type import IntegerArray

from linear_assignment import (
    AssignmentMatrix,
    AssignmentSolverMethod,
    AssignmentValueType,
    GreedyAssignmentSolver,
)
from tests.helpers import assert_valid_assignment, assignment_index_pairs


class TestGreedyAssignmentSolver:
    """Greedy heuristic assignment."""

    def test_returns_valid_assignment(
        self,
        greedy_solver: GreedyAssignmentSolver,
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.array(
                [
                    [9.0, 1.0, 5.0],
                    [2.0, 8.0, 3.0],
                    [4.0, 6.0, 7.0],
                ]
            ),
            value_type=AssignmentValueType.COST,
        )
        rows, columns = greedy_solver.run_assignment(matrix)
        assert_valid_assignment(rows, columns, *matrix.shape)

    def test_cost_picks_lowest_values_first(
        self,
        greedy_solver: GreedyAssignmentSolver,
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 100.0], [100.0, 2.0]]),
            value_type=AssignmentValueType.COST,
        )
        rows, columns = greedy_solver.run_assignment(matrix)
        assert assignment_index_pairs(rows, columns) == {(0, 0), (1, 1)}

    def test_score_picks_highest_values_first(
        self,
        greedy_solver: GreedyAssignmentSolver,
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 100.0], [100.0, 2.0]]),
            value_type=AssignmentValueType.SCORE,
        )
        rows, columns = greedy_solver.run_assignment(matrix)
        assert assignment_index_pairs(rows, columns) == {(0, 1), (1, 0)}

    def test_select_greedy_matches_static(self) -> None:
        sorted_indices: IntegerArray = np.array([1, 0, 3, 2], dtype=np.int64)
        rows, columns = GreedyAssignmentSolver._select_greedy_matches(  # pyright: ignore[reportPrivateUsage]
            sorted_indices, row_count=2, column_count=2
        )
        np.testing.assert_array_equal(rows, np.array([0, 1]))
        np.testing.assert_array_equal(columns, np.array([1, 0]))

    def test_method_property(
        self,
        greedy_solver: GreedyAssignmentSolver,
    ) -> None:
        assert greedy_solver.method is AssignmentSolverMethod.GREEDY

    def test_rectangular_matrix(
        self,
        greedy_solver: GreedyAssignmentSolver,
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]),
            value_type=AssignmentValueType.COST,
        )
        rows, columns = greedy_solver.run_assignment(matrix)
        assert_valid_assignment(rows, columns, *matrix.shape)
        assert len(rows) == min(*matrix.shape)
