"""Greedy assignment solver."""

from importlib import import_module

import numpy as np
from array_type import IntegerArray

from ...matrix import AssignmentMatrix, AssignmentValueType
from ...pair_indices import AssignmentPairIndices
from ..method import AssignmentSolverMethod
from ..solver import AssignmentSolver

njit = import_module("numba").njit


class GreedyAssignmentSolver(AssignmentSolver):
    """
    Heuristic assignment that takes the best available pairs first.

    All entries are sorted once, then pairs are picked in order while skipping rows and columns already used.
    """

    def _run(self, matrix: AssignmentMatrix) -> AssignmentPairIndices:
        row_count, column_count = matrix.shape
        sorted_indices = matrix.value.ravel().argsort()
        match matrix.value_type:
            case AssignmentValueType.COST:
                pass
            case AssignmentValueType.SCORE:
                sorted_indices = sorted_indices[::-1]
        matches: AssignmentPairIndices = self._select_greedy_matches(
            sorted_indices, row_count, column_count
        )
        return matches

    @staticmethod
    @njit(cache=True)  # type: ignore[untyped-decorator]  # pyright: ignore[reportUntypedFunctionDecorator]  # numba ships no type stubs
    def _select_greedy_matches(
        sorted_indices: IntegerArray,
        row_count: int,
        column_count: int,
    ) -> AssignmentPairIndices:
        """
        Pick non-conflicting pairs in the order of the sorted flat indices.

        Parameters
        ----------
        sorted_indices : IntegerArray
            Flat indices of the matrix, best entry first.
        row_count : int
            Number of rows in the matrix.
        column_count : int
            Number of columns in the matrix.

        Returns
        -------
        AssignmentPairIndices
            ``(row_indices, column_indices)`` of the picked pairs.
        """
        used_rows = np.zeros(row_count, dtype=np.bool_)
        used_columns = np.zeros(column_count, dtype=np.bool_)
        max_matches = min(row_count, column_count)

        row_indices = np.empty(max_matches, dtype=np.int64)
        column_indices = np.empty(max_matches, dtype=np.int64)
        match_count = 0

        for flat_index in sorted_indices:
            row = flat_index // column_count
            column = flat_index % column_count
            if used_rows[row] or used_columns[column]:
                continue
            row_indices[match_count] = row
            column_indices[match_count] = column
            used_rows[row] = True
            used_columns[column] = True
            match_count += 1
            if match_count == max_matches:
                break

        return row_indices[:match_count], column_indices[:match_count]

    @property
    def method(self) -> AssignmentSolverMethod:
        """
        Method this solver implements.

        Returns
        -------
        AssignmentSolverMethod
            ``GREEDY``.
        """
        return AssignmentSolverMethod.GREEDY
