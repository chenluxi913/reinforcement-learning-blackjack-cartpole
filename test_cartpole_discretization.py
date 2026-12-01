import numpy as np

from cartpole_setup import (
    COARSE_BINS,
    FINE_BINS,
    LOWER_BOUNDS,
    UPPER_BOUNDS,
    discretize_state,
)


def check_discretization(bins):
    """Check the center, endpoints, and clipping behavior."""
    center = np.zeros(4)

    lower_state = LOWER_BOUNDS.copy()
    upper_state = UPPER_BOUNDS.copy()

    below_range = LOWER_BOUNDS - 1.0
    above_range = UPPER_BOUNDS + 1.0

    expected_last_bins = tuple(count - 1 for count in bins)

    center_result = discretize_state(center, bins)
    lower_result = discretize_state(lower_state, bins)
    upper_result = discretize_state(upper_state, bins)
    below_result = discretize_state(below_range, bins)
    above_result = discretize_state(above_range, bins)

    assert lower_result == (0, 0, 0, 0)
    assert upper_result == expected_last_bins
    assert below_result == lower_result
    assert above_result == upper_result

    print(f"\nBin counts: {bins}")
    print(f"Center state: {center_result}")
    print(f"Lower bounds: {lower_result}")
    print(f"Upper bounds: {upper_result}")
    print(f"Below range: {below_result}")
    print(f"Above range: {above_result}")
    print("Endpoint and clipping checks passed.")


if __name__ == "__main__":
    check_discretization(COARSE_BINS)
    check_discretization(FINE_BINS)