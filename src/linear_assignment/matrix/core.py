"""Two-dimensional cost or score matrix of an assignment problem."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IntegerArray, NumericArray
from parameter_validator import ParameterValidator

from ..pair_indices import AssignmentPairIndices
from .best_distance import BestDistance
from .index import MatrixIndex
from .ratio_test import RatioTestResult
from .value_type import AssignmentValueType


@dataclass
class AssignmentMatrix:
    """
    Cost or score matrix of an assignment problem.

    Attributes
    ----------
    value : NumericArray
        Matrix with shape ``(N, M)``.
    value_type : AssignmentValueType
        Whether lower (``COST``) or higher (``SCORE``) values are preferred.
    """

    value: NumericArray
    value_type: AssignmentValueType

    def __post_init__(self) -> None:
        ParameterValidator.require_instances(
            AssignmentValueType, value_type=self.value_type
        )
        if self.value.ndim != 2:
            raise ValueError(
                f"Shape of the matrix is not 2D. Shape: {self.value.shape}"
            )

    @property
    def best_value(self) -> float:
        """
        Most preferred entry under the value type.

        Returns
        -------
        float
            Minimum for ``COST``, maximum for ``SCORE``.
        """
        match self.value_type:
            case AssignmentValueType.COST:
                return self.min
            case AssignmentValueType.SCORE:
                return self.max

    @property
    def worst_value(self) -> float:
        """
        Least preferred entry under the value type.

        Returns
        -------
        float
            Maximum for ``COST``, minimum for ``SCORE``.
        """
        match self.value_type:
            case AssignmentValueType.COST:
                return self.max
            case AssignmentValueType.SCORE:
                return self.min

    @property
    def mean(self) -> float:
        """
        Mean of all entries.

        Returns
        -------
        float
            Mean of ``value``.
        """
        return float(self.value.mean())

    @property
    def shape(self) -> tuple[int, int]:
        """
        Number of rows and columns.

        Returns
        -------
        tuple[int, int]
            ``(rows, columns)``.

        Raises
        ------
        ValueError
            If ``value`` was replaced by an array that is not two-dimensional.
        """
        shape = self.value.shape
        if len(shape) != 2:
            raise ValueError(f"Shape of the matrix is not 2D. Shape: {shape}")
        return int(shape[0]), int(shape[1])

    @property
    def flatten(self) -> NumericArray:
        """
        Entries as a one-dimensional copy.

        Returns
        -------
        NumericArray
            Flattened copy of ``value``.
        """
        return self.value.flatten()

    @property
    def max(self) -> float:
        """
        Maximum entry.

        Returns
        -------
        float
            Global maximum of ``value``.
        """
        return float(self.value.max())

    @property
    def min(self) -> float:
        """
        Minimum entry.

        Returns
        -------
        float
            Global minimum of ``value``.
        """
        return float(self.value.min())

    def convert_cost_format(self) -> AssignmentMatrix:
        """
        Convert the matrix to cost format.

        The type of the entries stays, except for integers it cannot hold negated: unsigned ones, and the lowest of a signed type. They become ``int64``, or ``float64`` if that is too narrow as well.

        Returns
        -------
        AssignmentMatrix
            This matrix if it already holds costs, otherwise a negated copy.
        """
        match self.value_type:
            case AssignmentValueType.COST:
                return self
            case AssignmentValueType.SCORE:
                return AssignmentMatrix(
                    value=self._negated(),
                    value_type=AssignmentValueType.COST,
                )

    def _negated(self) -> NumericArray:
        if not np.issubdtype(self.value.dtype, np.integer):
            return -self.value
        # As Python integers, which have no limits.
        lowest = int(self.value.min(initial=0))
        highest = int(self.value.max(initial=0))
        for dtype in (self.value.dtype, np.dtype(np.int64)):
            limits = np.iinfo(dtype.name)
            if limits.min <= -highest and -lowest <= limits.max:
                return -self.value.astype(dtype)
        return -self.value.astype(np.float64)

    def filter_suboptimal_pair(self, replace_value: float) -> None:
        """
        Overwrite every entry that is not a mutually optimal pair.

        Parameters
        ----------
        replace_value : float
            Value written into the filtered entries.

        Raises
        ------
        TypeError
            If ``replace_value`` is not a real number.
        ValueError
            If ``replace_value`` is NaN.
        """
        ParameterValidator.require_real_numbers(replace_value=replace_value)
        keep_mask = self.create_mutual_optimal_mask()
        self.value[~keep_mask] = replace_value

    def create_mutual_optimal_mask(self) -> BoolArray:
        """
        Create a mask that keeps only mutually optimal row/column pairs.

        Returns
        -------
        BoolArray
            ``True`` where the entry is the best of both its row and its column.
        """
        match self.value_type:
            case AssignmentValueType.COST:
                column_best = self.value.min(axis=0, keepdims=True)
                row_best = self.value.min(axis=1, keepdims=True)
            case AssignmentValueType.SCORE:
                column_best = self.value.max(axis=0, keepdims=True)
                row_best = self.value.max(axis=1, keepdims=True)
        mutual_optimal_mask: BoolArray = (self.value == row_best) & (
            self.value == column_best
        )
        return mutual_optimal_mask

    def ratio_test(self, axis: int = 0) -> RatioTestResult:
        """
        Compare the best value with the second best along an axis.

        A small ratio marks a distinctive best match, which is used to keep reliable matches before assignment.

        Parameters
        ----------
        axis : int
            ``0`` tests each column, ``1`` tests each row.

        Returns
        -------
        RatioTestResult
            The best value and the ratio of each column or row.

        Raises
        ------
        TypeError
            If ``axis`` is not an integer.
        ValueError
            If ``axis`` is not 0 or 1.
        """
        ParameterValidator.require_integers(axis=axis)
        if axis not in (0, 1):
            raise ValueError(f"axis must be 0 or 1, got {axis}")

        epsilon = np.finfo(float).eps
        line_count = self.value.shape[1 - axis]
        has_second = self.value.shape[axis] >= 2

        # numpy's stubs leave an np.partition overload partially unknown, hence the narrow ignores below.
        match self.value_type:
            case AssignmentValueType.COST:
                best_values = self.value.min(axis=axis)
                second_values = (
                    np.take(np.partition(self.value, 1, axis=axis), 1, axis=axis)  # pyright: ignore[reportUnknownMemberType]
                    if has_second
                    else np.full(line_count, np.inf)
                )
                ratios = np.divide(best_values + epsilon, second_values + epsilon)
            case AssignmentValueType.SCORE:
                best_values = self.value.max(axis=axis)
                second_values = (
                    np.take(np.partition(self.value, -2, axis=axis), -2, axis=axis)  # pyright: ignore[reportUnknownMemberType]
                    if has_second
                    else np.zeros(line_count)
                )
                ratios = np.divide(second_values + epsilon, best_values + epsilon)
        return RatioTestResult(best_values=best_values, ratios=ratios)

    def create_threshold_predicate(
        self,
        threshold: float,
    ) -> Callable[[NumericArray], BoolArray]:
        """
        Create a threshold predicate based on the value type.

        Parameters
        ----------
        threshold : float
            Threshold value.

        Returns
        -------
        Callable[[NumericArray], BoolArray]
            Predicate applied element-wise to arrays.
        """
        return self.value_type.create_threshold_predicate(threshold=threshold)

    def create_mask(self, threshold: float) -> BoolArray:
        """
        Create a mask of the entries that pass a threshold.

        Parameters
        ----------
        threshold : float
            Threshold value.

        Returns
        -------
        BoolArray
            ``True`` where the entry passes (``COST``: ``<= threshold``, ``SCORE``: ``>= threshold``).
        """
        threshold_predicate = self.create_threshold_predicate(threshold=threshold)
        return threshold_predicate(self.value)

    def filter_assignment_by_threshold(
        self,
        row_indices: IntegerArray,
        column_indices: IntegerArray,
        threshold: float,
    ) -> AssignmentPairIndices:
        """
        Drop assigned pairs whose entry fails a threshold.

        Each ``(row, column)`` pair is checked with the same rule as :meth:`create_mask`.

        Parameters
        ----------
        row_indices : IntegerArray
            Row indices from an assignment solver.
        column_indices : IntegerArray
            Column indices aligned with ``row_indices``.
        threshold : float
            Threshold applied to the assigned entries.

        Returns
        -------
        AssignmentPairIndices
            The ``(row_indices, column_indices)`` of the passing pairs.

        Raises
        ------
        ValueError
            If ``row_indices`` and ``column_indices`` differ in shape.
        """
        rows = np.asarray(row_indices, dtype=np.int64)
        columns = np.asarray(column_indices, dtype=np.int64)
        if rows.shape != columns.shape:
            raise ValueError(
                "row_indices and column_indices must have the same shape; "
                + f"got {rows.shape} and {columns.shape}."
            )
        if rows.size == 0:
            return rows, columns

        threshold_predicate = self.create_threshold_predicate(threshold=threshold)
        keep_mask = threshold_predicate(self.value[rows, columns])
        return rows[keep_mask], columns[keep_mask]

    def compute_bidirectional_softmax(
        self,
        temperature: float = 1.0,
    ) -> NumericArray:
        """
        Multiply the row-wise and the column-wise temperature-scaled softmax.

        Preferred entries get high probabilities, whether they are low costs or high scores.

        Parameters
        ----------
        temperature : float
            Softmax temperature. Below 1 sharpens the distribution, above 1 smooths it.

        Returns
        -------
        NumericArray
            Element-wise product of the two softmax matrices.

        Raises
        ------
        TypeError
            If ``temperature`` is not a real number.
        ValueError
            If ``temperature`` is NaN or not positive.
        """
        ParameterValidator.require_real_numbers(temperature=temperature)
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")

        row_distance = BestDistance.compute(self.value, self.value_type, axis=1)
        row_exp = np.exp(-(row_distance / temperature))
        row_softmax = row_exp / np.sum(row_exp, axis=1, keepdims=True)

        column_distance = BestDistance.compute(self.value, self.value_type, axis=0)
        column_exp = np.exp(-(column_distance / temperature))
        column_softmax = column_exp / np.sum(column_exp, axis=0, keepdims=True)

        bidirectional_softmax: NumericArray = row_softmax * column_softmax
        return bidirectional_softmax

    def __getitem__(self, key: MatrixIndex) -> float | NumericArray:
        """
        Index into ``value``.

        Parameters
        ----------
        key : MatrixIndex
            NumPy index.

        Returns
        -------
        float | NumericArray
            Scalar or sub-array of ``value``.
        """
        item: float | NumericArray = self.value[key]
        return item

    def __setitem__(self, key: MatrixIndex, value: float | NumericArray) -> None:
        """
        Assign into ``value``.

        Parameters
        ----------
        key : MatrixIndex
            NumPy index.
        value : float | NumericArray
            Value(s) to assign.
        """
        self.value[key] = value

    def __add__(self, other: AssignmentMatrix) -> AssignmentMatrix:
        """
        Add another matrix element-wise.

        Parameters
        ----------
        other : AssignmentMatrix
            Matrix with the same shape.

        Returns
        -------
        AssignmentMatrix
            Sum, keeping ``value_type``.
        """
        return AssignmentMatrix(
            value=np.add(self.value, other.value), value_type=self.value_type
        )

    def __mul__(self, other: AssignmentMatrix) -> AssignmentMatrix:
        """
        Multiply by another matrix element-wise.

        Parameters
        ----------
        other : AssignmentMatrix
            Matrix with the same shape.

        Returns
        -------
        AssignmentMatrix
            Product, keeping ``value_type``.
        """
        return AssignmentMatrix(
            value=np.multiply(self.value, other.value), value_type=self.value_type
        )

    def __str__(self) -> str:
        """
        Summarize the matrix.

        Returns
        -------
        str
            Class name and shape.
        """
        return f"AssignmentMatrix(\n  matrix.shape={self.value.shape},\n)"
