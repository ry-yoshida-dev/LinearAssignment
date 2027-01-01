"""Distance of matrix entries from the best one."""

import numpy as np
from array_type import NumericArray

from .value_type import AssignmentValueType


class BestDistance:
    """
    Measures how much worse entries are than the best one of their row or column.

    The distances order the entries of every value type like costs, and hold integers of any type without wrapping around.
    """

    @staticmethod
    def compute(
        value: NumericArray, value_type: AssignmentValueType, axis: int
    ) -> NumericArray:
        """
        Compute the distance of every entry from the best one along an axis.

        Parameters
        ----------
        value : NumericArray
            Matrix with shape ``(N, M)``.
        value_type : AssignmentValueType
            Whether lower or higher values are better.
        axis : int
            ``0`` compares within each column, ``1`` within each row.

        Returns
        -------
        NumericArray
            Distances of at least zero with the shape of ``value``: in its type for floats, as ``uint64`` for integers.
        """
        match value_type:
            case AssignmentValueType.COST:
                lower, higher = value.min(axis=axis, keepdims=True), value
            case AssignmentValueType.SCORE:
                lower, higher = value, value.max(axis=axis, keepdims=True)
        distance: NumericArray
        if np.issubdtype(value.dtype, np.integer):
            # Modulo 2**64, which no distance reaches, the difference is right whatever the signs were.
            distance = higher.astype(np.uint64) - lower.astype(np.uint64)
        else:
            distance = higher - lower
        return distance
