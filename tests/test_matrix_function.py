"""Tests for AssignmentMatrix masks, ratio test, filtering, and softmax."""

from __future__ import annotations

import numpy as np
import pytest
from array_type import IntegerArray

from linear_assignment import AssignmentMatrix, AssignmentValueType


class TestConvertCostFormat:
    """Cost-format conversion."""

    def test_cost_matrix_is_identity(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 2.0], [3.0, 4.0]]),
            value_type=AssignmentValueType.COST,
        )
        converted = matrix.convert_cost_format()
        assert converted is matrix
        assert converted.value_type is AssignmentValueType.COST

    def test_score_matrix_is_negated(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 5.0], [4.0, 2.0]]),
            value_type=AssignmentValueType.SCORE,
        )
        converted = matrix.convert_cost_format()
        assert converted.value_type is AssignmentValueType.COST
        np.testing.assert_array_equal(converted.value, -matrix.value)

    @pytest.mark.parametrize("dtype", [np.int8, np.int64, np.float32, np.float64])
    def test_type_that_holds_the_negated_scores_is_kept(
        self, dtype: type[np.integer | np.floating]
    ) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[-127, 127]], dtype=dtype),
            value_type=AssignmentValueType.SCORE,
        )
        converted = matrix.convert_cost_format().value
        assert converted.dtype == np.dtype(dtype)
        assert converted.tolist() == [[127, -127]]

    @pytest.mark.parametrize(
        "value",
        [
            np.array([[0, 255]], dtype=np.uint8),
            np.array([[0, 2**63 - 1]], dtype=np.uint64),
            np.array([[-128, 127]], dtype=np.int8),
        ],
    )
    def test_integer_scores_do_not_wrap_around(self, value: IntegerArray) -> None:
        matrix = AssignmentMatrix(value=value, value_type=AssignmentValueType.SCORE)
        converted = matrix.convert_cost_format().value
        assert converted.dtype == np.dtype(np.int64)
        assert converted.tolist() == [[-entry for entry in value[0].tolist()]]

    @pytest.mark.parametrize(
        "value",
        [
            np.array([[0, 3 * 2**62]], dtype=np.uint64),
            np.array([[0, -(2**63)]], dtype=np.int64),
        ],
    )
    def test_scores_no_integer_type_holds_negated_become_floats(
        self, value: IntegerArray
    ) -> None:
        matrix = AssignmentMatrix(value=value, value_type=AssignmentValueType.SCORE)
        converted = matrix.convert_cost_format().value
        assert converted.dtype == np.dtype(np.float64)
        assert converted.tolist() == [[-entry for entry in value[0].tolist()]]


class TestMutualOptimalMask:
    """Mutual-optimal mask creation."""

    def test_cost_mutual_optimal_mask(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 9.0], [8.0, 2.0]]),
            value_type=AssignmentValueType.COST,
        )
        mask = matrix.create_mutual_optimal_mask()
        expected = np.array([[True, False], [False, True]])
        np.testing.assert_array_equal(mask, expected)

    def test_score_mutual_optimal_mask(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[9.0, 1.0], [2.0, 8.0]]),
            value_type=AssignmentValueType.SCORE,
        )
        mask = matrix.create_mutual_optimal_mask()
        expected = np.array([[True, False], [False, True]])
        np.testing.assert_array_equal(mask, expected)

    @pytest.mark.parametrize("value_type", list(AssignmentValueType))
    def test_mask_of_a_rectangular_matrix(
        self, value_type: AssignmentValueType
    ) -> None:
        cost = np.array([[5.0, 9.0, 1.0], [7.0, 3.0, 2.0]])
        matrix = AssignmentMatrix(
            value=cost if value_type is AssignmentValueType.COST else -cost,
            value_type=value_type,
        )
        # Row 1 and column 2 would pair, but column 2 prefers row 0.
        expected = np.array([[False, False, True], [False, False, False]])
        np.testing.assert_array_equal(matrix.create_mutual_optimal_mask(), expected)

    def test_filter_suboptimal_pair(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 9.0], [8.0, 2.0]]),
            value_type=AssignmentValueType.COST,
        )
        matrix.filter_suboptimal_pair(replace_value=99.0)
        expected = np.array([[1.0, 99.0], [99.0, 2.0]])
        np.testing.assert_array_equal(matrix.value, expected)


class TestRatioTest:
    """Ratio test along rows and columns."""

    @pytest.fixture
    def cost_matrix(self) -> AssignmentMatrix:
        return AssignmentMatrix(
            value=np.array(
                [
                    [1.0, 5.0, 3.0],
                    [4.0, 2.0, 6.0],
                ]
            ),
            value_type=AssignmentValueType.COST,
        )

    def test_axis_0_cost(self, cost_matrix: AssignmentMatrix) -> None:
        result = cost_matrix.ratio_test(axis=0)
        closest, ratios = result.best_values, result.ratios
        assert closest.shape == (3,)
        assert ratios.shape == (3,)
        np.testing.assert_array_equal(closest, np.array([1.0, 2.0, 3.0]))

    def test_axis_1_cost(self, cost_matrix: AssignmentMatrix) -> None:
        result = cost_matrix.ratio_test(axis=1)
        closest, ratios = result.best_values, result.ratios
        assert closest.shape == (2,)
        assert ratios.shape == (2,)
        np.testing.assert_array_equal(closest, np.array([1.0, 2.0]))

    def test_ratios_compare_the_best_two_costs(
        self, cost_matrix: AssignmentMatrix
    ) -> None:
        by_column = cost_matrix.ratio_test()
        np.testing.assert_array_equal(by_column.best_values, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(by_column.ratios, [1 / 4, 2 / 5, 3 / 6])
        by_row = cost_matrix.ratio_test(axis=1)
        np.testing.assert_allclose(by_row.ratios, [1 / 3, 2 / 4])

    def test_ratios_compare_the_best_two_scores(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]),
            value_type=AssignmentValueType.SCORE,
        )
        by_column = matrix.ratio_test(axis=0)
        np.testing.assert_allclose(by_column.ratios, [1 / 4, 2 / 5, 3 / 6])
        by_row = matrix.ratio_test(axis=1)
        np.testing.assert_array_equal(by_row.best_values, [5.0, 6.0])
        np.testing.assert_allclose(by_row.ratios, [3 / 5, 4 / 6])

    def test_equal_best_values_give_one_even_at_zero(self) -> None:
        for value_type in AssignmentValueType:
            matrix = AssignmentMatrix(value=np.zeros((2, 2)), value_type=value_type)
            np.testing.assert_array_equal(matrix.ratio_test().ratios, [1.0, 1.0])

    def test_match_without_a_rival_is_distinctive(self) -> None:
        for value_type in AssignmentValueType:
            matrix = AssignmentMatrix(
                value=np.array([[1.0, 2.0]]), value_type=value_type
            )
            np.testing.assert_allclose(matrix.ratio_test(axis=0).ratios, 0, atol=1e-9)

    def test_axis_0_score(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 5.0], [4.0, 2.0]]),
            value_type=AssignmentValueType.SCORE,
        )
        result = matrix.ratio_test(axis=0)
        closest, ratios = result.best_values, result.ratios
        np.testing.assert_array_equal(closest, np.array([4.0, 5.0]))
        assert ratios.shape == (2,)

    def test_single_row_axis_0_uses_inf_second_values(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 2.0, 3.0]]),
            value_type=AssignmentValueType.COST,
        )
        ratios = matrix.ratio_test(axis=0).ratios
        assert ratios.shape == (3,)
        assert np.isfinite(ratios).all()

    def test_single_column_axis_1_uses_inf_second_values(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0], [2.0], [3.0]]),
            value_type=AssignmentValueType.COST,
        )
        ratios = matrix.ratio_test(axis=1).ratios
        assert ratios.shape == (3,)

    def test_invalid_axis_raises(self, cost_matrix: AssignmentMatrix) -> None:
        with pytest.raises(ValueError, match="axis must be 0 or 1"):
            cost_matrix.ratio_test(axis=2)


class TestThresholdFiltering:
    """Threshold predicates, masks, and assignment filtering."""

    def test_create_mask_cost(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 5.0], [4.0, 2.0]]),
            value_type=AssignmentValueType.COST,
        )
        mask = matrix.create_mask(threshold=3.0)
        expected = np.array([[True, False], [False, True]])
        np.testing.assert_array_equal(mask, expected)

    def test_create_mask_score(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 5.0], [4.0, 2.0]]),
            value_type=AssignmentValueType.SCORE,
        )
        mask = matrix.create_mask(threshold=3.0)
        expected = np.array([[False, True], [True, False]])
        np.testing.assert_array_equal(mask, expected)

    def test_create_threshold_predicate_delegates_to_type(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 2.0]]),
            value_type=AssignmentValueType.COST,
        )
        predicate = matrix.create_threshold_predicate(threshold=1.5)
        np.testing.assert_array_equal(
            predicate(np.array([1.0, 2.0])), np.array([True, False])
        )

    def test_filter_assignment_by_threshold(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 5.0], [4.0, 2.0]]),
            value_type=AssignmentValueType.COST,
        )
        rows = np.array([0, 1, 0], dtype=np.int64)
        columns = np.array([0, 1, 1], dtype=np.int64)
        filtered_rows, filtered_columns = matrix.filter_assignment_by_threshold(
            rows, columns, threshold=3.0
        )
        np.testing.assert_array_equal(filtered_rows, np.array([0, 1]))
        np.testing.assert_array_equal(filtered_columns, np.array([0, 1]))

    def test_filter_single_assignment(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 5.0]]), value_type=AssignmentValueType.SCORE
        )
        for column, count in ((0, 0), (1, 1)):
            rows, columns = matrix.filter_assignment_by_threshold(
                np.array([0], dtype=np.int64),
                np.array([column], dtype=np.int64),
                threshold=3.0,
            )
            assert len(rows) == len(columns) == count

    def test_filter_assignment_empty_input(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 2.0]]),
            value_type=AssignmentValueType.COST,
        )
        rows = np.array([], dtype=np.int64)
        columns = np.array([], dtype=np.int64)
        out_rows, out_columns = matrix.filter_assignment_by_threshold(
            rows, columns, threshold=1.0
        )
        assert out_rows.size == 0
        assert out_columns.size == 0

    def test_filter_assignment_mismatched_lengths_raises(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1.0, 2.0]]),
            value_type=AssignmentValueType.COST,
        )
        with pytest.raises(ValueError, match="same shape"):
            matrix.filter_assignment_by_threshold(
                np.array([0], dtype=np.int64),
                np.array([0, 1], dtype=np.int64),
                threshold=1.0,
            )


class TestBidirectionalSoftmax:
    """Row-wise times column-wise softmax."""

    def test_cost_prefers_low_values(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[0.0, 5.0], [5.0, 0.0]]),
            value_type=AssignmentValueType.COST,
        )
        probabilities = matrix.compute_bidirectional_softmax()
        assert probabilities[0, 0] > probabilities[0, 1]
        assert probabilities[1, 1] > probabilities[1, 0]

    def test_score_matches_negated_cost(self) -> None:
        value = np.array([[0.2, 0.9, 0.1], [0.4, 0.3, 0.8]])
        score = AssignmentMatrix(value=value, value_type=AssignmentValueType.SCORE)
        cost = AssignmentMatrix(value=-value, value_type=AssignmentValueType.COST)
        np.testing.assert_allclose(
            score.compute_bidirectional_softmax(temperature=0.5),
            cost.compute_bidirectional_softmax(temperature=0.5),
        )

    def test_is_the_product_of_both_softmaxes(self) -> None:
        # Exponentials of the scores are whole numbers: rows sum to 4 and 12, columns to 3, 6 and 7.
        weights = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 6.0]])
        matrix = AssignmentMatrix(
            value=2.0 * np.log(weights), value_type=AssignmentValueType.SCORE
        )
        expected = weights**2 / np.outer([4, 12], [3, 6, 7])
        np.testing.assert_allclose(
            matrix.compute_bidirectional_softmax(temperature=2.0), expected
        )

    def test_large_values_do_not_overflow(self) -> None:
        matrix = AssignmentMatrix(
            value=np.array([[1e5, 0.0], [0.0, 1e5]]),
            value_type=AssignmentValueType.SCORE,
        )
        np.testing.assert_allclose(matrix.compute_bidirectional_softmax(), np.eye(2))

    @pytest.mark.parametrize("value_type", list(AssignmentValueType))
    @pytest.mark.parametrize(
        "value",
        [
            np.array([[0, 9], [0, 1]], dtype=np.uint8),
            np.array([[127, -128], [0, 1]], dtype=np.int8),
        ],
    )
    def test_integers_give_what_floats_give(
        self, value: IntegerArray, value_type: AssignmentValueType
    ) -> None:
        integers = AssignmentMatrix(value=value, value_type=value_type)
        floats = AssignmentMatrix(value=value.astype(np.float64), value_type=value_type)
        np.testing.assert_array_equal(
            integers.compute_bidirectional_softmax(temperature=3.0),
            floats.compute_bidirectional_softmax(temperature=3.0),
        )

    def test_single_precision_is_kept(self) -> None:
        for value_type in AssignmentValueType:
            matrix = AssignmentMatrix(
                value=np.eye(2, dtype=np.float32), value_type=value_type
            )
            probabilities = matrix.compute_bidirectional_softmax()
            assert probabilities.dtype == np.dtype(np.float32)

    def test_rejects_non_positive_temperature(self) -> None:
        matrix = AssignmentMatrix(
            value=np.ones((2, 2)), value_type=AssignmentValueType.SCORE
        )
        with pytest.raises(ValueError, match="positive"):
            matrix.compute_bidirectional_softmax(temperature=0.0)

    def test_rejects_nan_temperature(self) -> None:
        matrix = AssignmentMatrix(
            value=np.ones((2, 2)), value_type=AssignmentValueType.SCORE
        )
        with pytest.raises(ValueError, match="NaN"):
            matrix.compute_bidirectional_softmax(temperature=float("nan"))
