"""NumPy index accepted by an assignment matrix."""

from array_type import BoolArray, IntegerArray

type MatrixIndex = (
    int
    | slice
    | IntegerArray
    | BoolArray
    | tuple[
        int | slice | IntegerArray | BoolArray, int | slice | IntegerArray | BoolArray
    ]
)
