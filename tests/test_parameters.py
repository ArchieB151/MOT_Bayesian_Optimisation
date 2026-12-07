import numpy as np
import pytest

from mot_bayesian_optimisation.parameters import (
    N_PARAMETERS,
    validate_parameters,
)


def test_accepts_valid_parameters() -> None:
    parameters = np.full(N_PARAMETERS, 0.5)

    result = validate_parameters(parameters)

    np.testing.assert_array_equal(result, parameters)


@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_rejects_values_outside_unit_cube(value: float) -> None:
    parameters = np.full(N_PARAMETERS, 0.5)
    parameters[0] = value

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validate_parameters(parameters)


def test_rejects_wrong_shape() -> None:
    parameters = np.full(N_PARAMETERS - 1, 0.5)

    with pytest.raises(ValueError, match="Expected shape"):
        validate_parameters(parameters)


def test_rejects_nonfinite_values() -> None:
    parameters = np.full(N_PARAMETERS, 0.5)
    parameters[0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        validate_parameters(parameters)
