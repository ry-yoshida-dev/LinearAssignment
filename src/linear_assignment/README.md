# linear_assignment

## Overview

Assignment matrices with cost/score semantics, the solvers that assign their rows to columns, and YAML presets that choose a solver.

## Components

| Component | Description |
| --------- | ----------- |
| [`matrix/`](./matrix/README.md) | `AssignmentMatrix`, its value type, index, ratio test result, and protocols |
| [`algorithms/`](./algorithms/README.md) | `AssignmentSolver`, its method enum, its settings, and the concrete solvers |
| [`config/`](./config/README.md) | YAML presets of `AssignmentSolverConfig`, one per solver |
| [`pair_indices.py`](./pair_indices.py) | `AssignmentPairIndices`, the `(row_indices, column_indices)` every solver returns |
| [`numeric_dtype.py`](./numeric_dtype.py) | `NumericDType`, the NumPy scalar types a matrix may hold |
