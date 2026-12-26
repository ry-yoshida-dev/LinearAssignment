"""Assignment solvers, their methods, and the settings that choose one."""

from .config import AssignmentSolverConfig
from .method import AssignmentSolverMethod
from .solver import AssignmentSolver
from .solvers import (
    GreedyAssignmentSolver,
    HungarianAssignmentSolver,
    MutualOptimalAssignmentSolver,
)

__all__ = [
    "AssignmentSolver",
    "AssignmentSolverConfig",
    "AssignmentSolverMethod",
    "GreedyAssignmentSolver",
    "HungarianAssignmentSolver",
    "MutualOptimalAssignmentSolver",
]
