"""Tests for AssignmentMatrix masks, ratio test, filtering, and softmax."""

from __future__ import annotations

import numpy as np
import pytest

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
