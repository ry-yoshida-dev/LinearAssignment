"""Tests for GreedyAssignmentSolver."""

from __future__ import annotations

import numpy as np
import pytest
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

    def test_early_best_match_is_kept_although_the_total_suffers(
        self,
        greedy_solver: GreedyAssignmentSolver,
    ) -> None:
        # The optimal total takes (0, 1) and (1, 0).
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 2.0], [3.0, 100.0]]),
            value_type=AssignmentValueType.COST,
        )
        rows, columns = greedy_solver.run_assignment(matrix)
        assert assignment_index_pairs(rows, columns) == {(0, 0), (1, 1)}

    @pytest.mark.parametrize("shape", [(4, 7), (7, 4), (1, 5), (5, 1)])
    @pytest.mark.parametrize("value_type", list(AssignmentValueType))
    def test_matches_repeated_search_for_the_best_cell(
        self,
        greedy_solver: GreedyAssignmentSolver,
        shape: tuple[int, int],
        value_type: AssignmentValueType,
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.random.default_rng(0)
            .permutation(shape[0] * shape[1])
            .reshape(shape),
            value_type=value_type,
        )
        rest = matrix.convert_cost_format().value.astype(np.float64)
        expected: set[tuple[int, int]] = set()
        for _ in range(min(shape)):
            row, column = divmod(int(rest.argmin()), shape[1])
            expected.add((row, column))
            rest[row, :] = np.inf
            rest[:, column] = np.inf
        rows, columns = greedy_solver.run_assignment(matrix)
        assert assignment_index_pairs(rows, columns) == expected

    @pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
    def test_empty_matrix(
        self, greedy_solver: GreedyAssignmentSolver, shape: tuple[int, int]
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.empty(shape), value_type=AssignmentValueType.COST
        )
        rows, columns = greedy_solver.run_assignment(matrix)
        assert len(rows) == len(columns) == 0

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
