# algorithms

## Overview

Solvers that assign the rows of an `AssignmentMatrix` to its columns, the enum naming them.

## Components

| Component | Description |
| --------- | ----------- |
| [`solver.py`](./solver.py) | `AssignmentSolver` abstract base |
| [`method.py`](./method.py) | `AssignmentSolverMethod` enum and solver factory (`build()`) |
| [`solvers/`](./solvers/README.md) | Concrete solver implementations |
