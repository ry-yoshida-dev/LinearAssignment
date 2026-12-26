"""Assignment matrix, its value type, and its protocols."""

from .core import AssignmentMatrix
from .index import MatrixIndex
from .protocols import AssignmentMatrixBacking, AssignmentMatrixStatistics
from .ratio_test import RatioTestResult
from .value_type import AssignmentValueType

__all__ = [
    "AssignmentMatrix",
    "AssignmentMatrixBacking",
    "AssignmentMatrixStatistics",
    "AssignmentValueType",
    "MatrixIndex",
    "RatioTestResult",
]
