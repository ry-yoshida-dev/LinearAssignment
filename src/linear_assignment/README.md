# linear_assignment

## Overview

Assignment matrices with cost/score semantics, the solvers that assign their rows to columns.

## Components

| Component | Description |
| --------- | ----------- |
| [`matrix/`](./matrix/README.md) | `AssignmentMatrix`, its value type, index, ratio test result, and protocols |
| [`algorithms/`](./algorithms/README.md) | `AssignmentSolver`, its method enum, and the concrete solvers |
| [`pair_indices.py`](./pair_indices.py) | `AssignmentPairIndices`, the `(row_indices, column_indices)` every solver returns |
| [`numeric_dtype.py`](./numeric_dtype.py) | `NumericDType`, the NumPy scalar types a matrix may hold |
