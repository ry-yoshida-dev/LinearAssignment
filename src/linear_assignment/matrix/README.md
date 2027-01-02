# matrix

## Overview

`AssignmentMatrix`, a 2D cost or score matrix with statistics, masking, ratio test, softmax, and assignment filtering.

## Components

| Component | Description |
| --------- | ----------- |
| [`core.py`](./core.py) | `AssignmentMatrix` dataclass |
| [`value_type.py`](./value_type.py) | `AssignmentValueType` enum (`COST` / `SCORE`) and its threshold predicates |
| [`best_distance.py`](./best_distance.py) | `BestDistance`, how much worse entries are than the best of their row or column |
| [`index.py`](./index.py) | `MatrixIndex`, the NumPy index accepted by `AssignmentMatrix[...]` |
| [`ratio_test.py`](./ratio_test.py) | `RatioTestResult`, the best values and ratios of a ratio test |
| [`protocols/`](./protocols/README.md) | `AssignmentMatrixBacking` and `AssignmentMatrixStatistics` protocols |

## Examples

```python
import numpy as np
from linear_assignment import AssignmentMatrix, AssignmentValueType

matrix = AssignmentMatrix(
    value=np.array([[1.0, 4.0], [3.0, 2.0]]),
    value_type=AssignmentValueType.COST,
)
mask = matrix.create_mask(threshold=2.5)
row_indices, column_indices = matrix.filter_assignment_by_threshold(
    np.array([0, 1]),
    np.array([0, 1]),
    threshold=2.5,
)
ratios = matrix.ratio_test(axis=0).ratios
```
