"""Mutual-optimal assignment solver."""

from typing import cast

import numpy as np
from array_type import IntegerArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import (  # type: ignore[import-untyped]
    maximum_bipartite_matching,  # pyright: ignore[reportUnknownVariableType]
)

from ...matrix import AssignmentMatrix
from ...pair_indices import AssignmentPairIndices
from ..method import AssignmentSolverMethod
from ..solver import AssignmentSolver


class MutualOptimalAssignmentSolver(AssignmentSolver):
    """
    Assignment of only the pairs that are the best of both their row and their column.

    Ties can make an entry mutually optimal for several rows or columns; a maximum bipartite matching then keeps a conflict-free subset.
    """

    def _run(self, matrix: AssignmentMatrix) -> AssignmentPairIndices:
        mask = matrix.create_mutual_optimal_mask()
        matched_columns = cast(
            IntegerArray,
            maximum_bipartite_matching(
                csr_matrix(mask.astype(np.int8)),
                perm_type="column",
            ),
        )
        row_indices = (matched_columns != -1).nonzero()[0].astype(np.int64)
        column_indices = matched_columns[row_indices].astype(np.int64)
        return row_indices, column_indices

    @property
    def method(self) -> AssignmentSolverMethod:
        """
        Method this solver implements.

        Returns
        -------
        AssignmentSolverMethod
            ``MUTUAL_OPTIMAL``.
        """
        return AssignmentSolverMethod.MUTUAL_OPTIMAL
