"""NumPy array type aliases for linear assignment."""

from __future__ import annotations

from typing import Any

import numpy as np
from array_type import IntegerArray

type NumericDType = np.integer[Any] | np.floating[Any]
type AssignmentPairIndices = tuple[IntegerArray, IntegerArray]
