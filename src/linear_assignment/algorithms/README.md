# algorithms

## Overview

Solvers that assign the rows of an `AssignmentMatrix` to its columns, the enum naming them, and the settings that choose one.

## Components

| Component | Description |
| --------- | ----------- |
| [`solver.py`](./solver.py) | `AssignmentSolver` abstract base |
| [`method.py`](./method.py) | `AssignmentSolverMethod` enum and solver factory (`build()`) |
| [`config.py`](./config.py) | `AssignmentSolverConfig`, the YAML-buildable settings that choose a solver |
| [`solvers/`](./solvers/README.md) | Concrete solver implementations |

## Examples

```python
from linear_assignment import AssignmentSolverConfig, AssignmentSolverMethod

solver = AssignmentSolverConfig(method=AssignmentSolverMethod.GREEDY).build_solver()
```
