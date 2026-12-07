from typing import Final

import numpy as np
from numpy.typing import NDArray

PARAMETER_NAMES: Final[tuple[str, ...]] = (
    "detuning_1",
    "detuning_2",
    "detuning_3",
    "detuning_4",
    "total_power",
    "power_balance_1",
    "power_balance_2",
    "power_balance_3",
    "field_gradient",
)

N_PARAMETERS: Final[int] = len(PARAMETER_NAMES)

ParameterVector = NDArray[np.float64]


def validate_parameters(parameters: ParameterVector) -> ParameterVector:
    """Return a validated nine-dimensional normalized parameter vector."""
    parameters = np.asarray(parameters, dtype=np.float64)

    if parameters.shape != (N_PARAMETERS,):
        raise ValueError(f"Expected shape ({N_PARAMETERS},), got {parameters.shape}")

    if not np.all(np.isfinite(parameters)):
        raise ValueError("Parameters must all be finite")

    if np.any(parameters < 0.0) or np.any(parameters > 1.0):
        raise ValueError("Normalized parameters must lie in [0, 1]")

    return parameters
