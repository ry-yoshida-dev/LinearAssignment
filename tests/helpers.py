"""Test helpers for assignment verification."""

from __future__ import annotations

import numpy as np
from array_type import IntegerArray, NumericArray

from linear_assignment import AssignmentMatrix


def _index_permutations(pool_size: int, pick: int) -> list[tuple[int, ...]]:
    """Return all ``pick``-length permutations of ``range(pool_size)``."""
    results: list[tuple[int, ...]] = []
    _collect_index_permutations(
        available=tuple(range(pool_size)),
        pick=pick,
        prefix=(),
        results=results,
    )
    return results


def _collect_index_permutations(
    available: tuple[int, ...],
    pick: int,
    prefix: tuple[int, ...],
    results: list[tuple[int, ...]],
) -> None:
    """Recursively collect index permutations into ``results``."""
    if pick == 0:
        results.append(prefix)
        return

    for index, value in enumerate(available):
        remainder = available[:index] + available[index + 1 :]
        _collect_index_permutations(
            available=remainder,
            pick=pick - 1,
            prefix=prefix + (value,),
            results=results,
        )


def assignment_index_pairs(
    row_indices: IntegerArray,
    column_indices: IntegerArray,
) -> set[tuple[int, int]]:
    """Convert solver output arrays into a set of integer index pairs."""
    rows = [int(value) for value in row_indices.tolist()]
    columns = [int(value) for value in column_indices.tolist()]
    return set(zip(rows, columns, strict=True))


def assert_valid_assignment(
    row_indices: IntegerArray,
    column_indices: IntegerArray,
    row_count: int,
    column_count: int,
) -> None:
    """Verify assignment indices are in bounds and conflict-free."""
    assert row_indices.shape == column_indices.shape
    # numpy's stubs leave an np.unique overload partially unknown.
    assert len(np.unique(row_indices)) == len(row_indices)  # pyright: ignore[reportUnknownMemberType]
    assert len(np.unique(column_indices)) == len(column_indices)  # pyright: ignore[reportUnknownMemberType]
    assert ((row_indices >= 0) & (row_indices < row_count)).all()
    assert ((column_indices >= 0) & (column_indices < column_count)).all()
    assert len(row_indices) <= min(row_count, column_count)


def assignment_total(
    matrix: AssignmentMatrix,
    row_indices: IntegerArray,
    column_indices: IntegerArray,
) -> float:
    """Sum assigned cell values."""
    return float(np.sum(matrix.value[row_indices, column_indices]))


def brute_force_optimal_cost(cost_matrix: NumericArray) -> float:
    """Exhaustive minimum total cost for small matrices."""
    row_count, column_count = cost_matrix.shape
    match_count = min(row_count, column_count)
    best_cost = float("inf")

    if row_count <= column_count:
        for column_permutation in _index_permutations(column_count, match_count):
            cost = sum(cost_matrix[i, column_permutation[i]] for i in range(row_count))
            best_cost = min(best_cost, cost)
    else:
        for row_permutation in _index_permutations(row_count, match_count):
            cost = sum(cost_matrix[row_permutation[j], j] for j in range(column_count))
            best_cost = min(best_cost, cost)

    return best_cost


def brute_force_optimal_score(score_matrix: NumericArray) -> float:
    """Exhaustive maximum total score for small matrices."""
    row_count, column_count = score_matrix.shape
    match_count = min(row_count, column_count)
    best_score = float("-inf")

    if row_count <= column_count:
        for column_permutation in _index_permutations(column_count, match_count):
            score = sum(
                score_matrix[i, column_permutation[i]] for i in range(row_count)
            )
            best_score = max(best_score, score)
    else:
        for row_permutation in _index_permutations(row_count, match_count):
            score = sum(
                score_matrix[row_permutation[j], j] for j in range(column_count)
            )
            best_score = max(best_score, score)

    return best_score
