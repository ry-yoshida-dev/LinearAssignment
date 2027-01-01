"""Tests for HungarianAssignmentSolver."""

from __future__ import annotations

import numpy as np
import pytest

from linear_assignment import (
    AssignmentMatrix,
    AssignmentSolverMethod,
    AssignmentValueType,
    HungarianAssignmentSolver,
)
from tests.helpers import (
    assert_valid_assignment,
    assignment_index_pairs,
    assignment_total,
    brute_force_optimal_cost,
    brute_force_optimal_score,
)


class TestHungarianAssignmentSolver:
    """Optimal assignment via scipy linear_sum_assignment."""

    def test_square_cost_matrix_is_optimal(
        self,
        hungarian_solver: HungarianAssignmentSolver,
        cost_matrix_3x3: AssignmentMatrix,
    ) -> None:
        rows, columns = hungarian_solver.run_assignment(cost_matrix_3x3)
        row_count, column_count = cost_matrix_3x3.shape
        assert_valid_assignment(rows, columns, row_count, column_count)
        total = assignment_total(cost_matrix_3x3, rows, columns)
        expected = brute_force_optimal_cost(cost_matrix_3x3.value)
        assert abs(total - expected) < 1e-9

    def test_rectangular_score_matrix_is_optimal(
        self,
        hungarian_solver: HungarianAssignmentSolver,
        score_matrix_2x3: AssignmentMatrix,
    ) -> None:
        rows, columns = hungarian_solver.run_assignment(score_matrix_2x3)
        row_count, column_count = score_matrix_2x3.shape
        assert_valid_assignment(rows, columns, row_count, column_count)
        total = assignment_total(score_matrix_2x3, rows, columns)
        expected = brute_force_optimal_score(score_matrix_2x3.value)
        assert abs(total - expected) < 1e-9

    def test_more_rows_than_columns(
        self,
        hungarian_solver: HungarianAssignmentSolver,
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.array(
                [
                    [1.0, 4.0],
                    [2.0, 5.0],
                    [3.0, 6.0],
                ]
            ),
            value_type=AssignmentValueType.COST,
        )
        rows, columns = hungarian_solver.run_assignment(matrix)
        assert_valid_assignment(rows, columns, *matrix.shape)
        total = assignment_total(matrix, rows, columns)
        expected = brute_force_optimal_cost(matrix.value)
        assert abs(total - expected) < 1e-9

    @pytest.mark.parametrize("shape", [(1, 2), (2, 1)])
    def test_two_candidates_for_one(
        self, hungarian_solver: HungarianAssignmentSolver, shape: tuple[int, int]
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.array([5.0, 1.0]).reshape(shape),
            value_type=AssignmentValueType.COST,
        )
        rows, columns = hungarian_solver.run_assignment(matrix)
        assert assignment_index_pairs(rows, columns) == {(shape[0] - 1, shape[1] - 1)}

    @pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
    def test_empty_matrix(
        self, hungarian_solver: HungarianAssignmentSolver, shape: tuple[int, int]
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.empty(shape), value_type=AssignmentValueType.COST
        )
        rows, columns = hungarian_solver.run_assignment(matrix)
        assert len(rows) == len(columns) == 0

    def test_method_property(
        self,
        hungarian_solver: HungarianAssignmentSolver,
    ) -> None:
        assert hungarian_solver.method is AssignmentSolverMethod.HUNGARIAN

    def test_known_2x2_assignment(
        self,
        hungarian_solver: HungarianAssignmentSolver,
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 100.0], [100.0, 1.0]]),
            value_type=AssignmentValueType.COST,
        )
        rows, columns = hungarian_solver.run_assignment(matrix)
        assert assignment_index_pairs(rows, columns) == {(0, 0), (1, 1)}
