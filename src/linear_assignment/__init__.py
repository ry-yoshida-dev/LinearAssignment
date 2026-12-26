"""Linear assignment on cost or score matrices through interchangeable solvers."""

from array_type import BoolArray, IntegerArray, NumericArray

from .algorithms import (
    AssignmentSolver,
    AssignmentSolverConfig,
    AssignmentSolverMethod,
    GreedyAssignmentSolver,
    HungarianAssignmentSolver,
    MutualOptimalAssignmentSolver,
)
from .matrix import (
    AssignmentMatrix,
    AssignmentMatrixBacking,
    AssignmentMatrixStatistics,
    AssignmentValueType,
    MatrixIndex,
    RatioTestResult,
)
from .numeric_dtype import NumericDType
from .pair_indices import AssignmentPairIndices

__all__ = [
    "AssignmentMatrix",
    "AssignmentMatrixBacking",
    "AssignmentMatrixStatistics",
    "AssignmentPairIndices",
    "AssignmentSolver",
    "AssignmentSolverConfig",
    "AssignmentSolverMethod",
    "AssignmentValueType",
    "BoolArray",
    "GreedyAssignmentSolver",
    "HungarianAssignmentSolver",
    "IntegerArray",
    "MatrixIndex",
    "MutualOptimalAssignmentSolver",
    "NumericArray",
    "NumericDType",
    "RatioTestResult",
]
