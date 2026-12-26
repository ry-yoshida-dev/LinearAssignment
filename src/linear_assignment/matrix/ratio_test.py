"""Result of a ratio test on an assignment matrix."""

from dataclasses import dataclass

from array_type import NumericArray


@dataclass(frozen=True)
class RatioTestResult:
    """
    Best value and ratio test score of each column or row.

    Attributes
    ----------
    best_values : NumericArray
        Most preferred value of each column or row.
    ratios : NumericArray
        Ratio between the best and the second best value, oriented so that a smaller ratio means a more distinctive best value.
    """

    best_values: NumericArray
    ratios: NumericArray
