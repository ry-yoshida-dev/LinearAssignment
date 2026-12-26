"""Backing-store protocol for assignment matrices."""

from __future__ import annotations

from typing import Protocol

from array_type import NumericArray

from ..value_type import AssignmentValueType


class AssignmentMatrixBacking(Protocol):
    """
    Minimum backing store of an assignment matrix.

    Implemented by :class:`~linear_assignment.matrix.core.AssignmentMatrix`.

    Attributes
    ----------
    value : NumericArray
        Two-dimensional assignment matrix.
    value_type : AssignmentValueType
        Whether lower (``COST``) or higher (``SCORE``) values are preferred.
    """

    value: NumericArray
    value_type: AssignmentValueType
