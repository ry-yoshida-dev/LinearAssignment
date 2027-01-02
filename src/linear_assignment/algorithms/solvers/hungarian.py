"""Hungarian assignment solver."""

import numpy as np
from array_type import NumericArray
from scipy.optimize import linear_sum_assignment

from ...matrix import AssignmentMatrix
from ...matrix.best_distance import BestDistance
from ...pair_indices import AssignmentPairIndices
from ..method import AssignmentSolverMethod
from ..solver import AssignmentSolver


class HungarianAssignmentSolver(AssignmentSolver):
    """
    Globally optimal assignment through ``scipy.optimize.linear_sum_assignment``.

    SciPy computes in double precision. Integers are therefore compared by their distance from the best entry of their row, or of their column if there are fewer columns, which is exact up to ``2**53`` however large the integers are.
    """

    def _run(self, matrix: AssignmentMatrix) -> AssignmentPairIndices:
        row_indices, column_indices = linear_sum_assignment(self._costs(matrix))
        return row_indices, column_indices

    @staticmethod
    def _costs(matrix: AssignmentMatrix) -> NumericArray:
        if not np.issubdtype(matrix.value.dtype, np.integer):
            return matrix.convert_cost_format().value
        row_count, column_count = matrix.shape
        # Every row or every column is assigned, so that what is taken from all entries of one changes no comparison.
        return BestDistance.compute(
            matrix.value, matrix.value_type, axis=1 if row_count <= column_count else 0
        )

    @property
    def method(self) -> AssignmentSolverMethod:
        """
        Method this solver implements.

        Returns
        -------
        AssignmentSolverMethod
            ``HUNGARIAN``.
        """
        return AssignmentSolverMethod.HUNGARIAN
