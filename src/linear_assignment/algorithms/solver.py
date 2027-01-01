"""Abstract assignment solver."""

from abc import ABC, abstractmethod

import numpy as np

from ..matrix import AssignmentMatrix
from ..pair_indices import AssignmentPairIndices
from .method import AssignmentSolverMethod


class AssignmentSolver(ABC):
    """
    Solver of an assignment problem on a cost or score matrix.

    Concrete solvers implement ``_run`` with their own strategy.
    """

    def run_assignment(self, matrix: AssignmentMatrix) -> AssignmentPairIndices:
        """
        Assign rows to columns.

        Parameters
        ----------
        matrix : AssignmentMatrix
            Input assignment matrix.

        Returns
        -------
        AssignmentPairIndices
            ``(row_indices, column_indices)`` of the assigned pairs, none for a matrix without rows or columns.
        """
        if 0 in matrix.shape:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        if matrix.shape == (1, 1):
            return np.array([0], dtype=np.int64), np.array([0], dtype=np.int64)
        return self._run(matrix)

    @abstractmethod
    def _run(self, matrix: AssignmentMatrix) -> AssignmentPairIndices:
        """
        Assign rows to columns with the solver's strategy.

        Parameters
        ----------
        matrix : AssignmentMatrix
            Input assignment matrix.

        Returns
        -------
        AssignmentPairIndices
            ``(row_indices, column_indices)`` of the assigned pairs.
        """

    @property
    @abstractmethod
    def method(self) -> AssignmentSolverMethod:
        """
        Method this solver implements.

        Returns
        -------
        AssignmentSolverMethod
            The method.
        """

    def __str__(self) -> str:
        """
        Name the solver.

        Returns
        -------
        str
            Class name followed by ``()``.
        """
        return f"{self.__class__.__name__}()"
