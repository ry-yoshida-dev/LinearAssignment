"""Preference direction of assignment matrix values."""

from collections.abc import Callable
from enum import Enum

from array_type import BoolArray, NumericArray


class AssignmentValueType(Enum):
    """
    Preference direction of assignment matrix values.

    Attributes
    ----------
    COST
        Lower values are better.
    SCORE
        Higher values are better.
    """

    COST = "Cost"
    SCORE = "Score"

    def create_threshold_predicate(
        self, threshold: float
    ) -> Callable[[NumericArray], BoolArray]:
        """
        Create a predicate that tells whether values pass a threshold.

        Parameters
        ----------
        threshold : float
            Threshold value.

        Returns
        -------
        Callable[[NumericArray], BoolArray]
            ``value <= threshold`` for ``COST``, ``value >= threshold`` for ``SCORE``.
        """
        match self:
            case AssignmentValueType.COST:
                return lambda value: value <= threshold
            case AssignmentValueType.SCORE:
                return lambda value: value >= threshold
