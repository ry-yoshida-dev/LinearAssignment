"""Hungarian assignment solver."""

from typing import cast

from scipy.optimize import linear_sum_assignment  # type: ignore[import-untyped]

from ...matrix import AssignmentMatrix
from ...pair_indices import AssignmentPairIndices
from ..method import AssignmentSolverMethod
from ..solver import AssignmentSolver


class HungarianAssignmentSolver(AssignmentSolver):
    """
    Globally optimal assignment through ``scipy.optimize.linear_sum_assignment``.
    """

    def _run(self, matrix: AssignmentMatrix) -> AssignmentPairIndices:
        return cast(
            AssignmentPairIndices,
            linear_sum_assignment(matrix.convert_cost_format().value),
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
