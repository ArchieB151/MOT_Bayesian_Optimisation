import numpy as np
from numpy.typing import NDArray
from scipy.stats import qmc

from mot_bayesian_optimisation.parameters import N_PARAMETERS

DesignMatrix = NDArray[np.float64]


def generate_sobol_parameters(
    power: int = 5,
    seed: int = 42,
) -> DesignMatrix:
    """Generate 2**power scrambled Sobol candidates."""
    random_generator = np.random.default_rng(seed)

    sobol_engine = qmc.Sobol(
        d=N_PARAMETERS,
        scramble=True,
        rng=random_generator,
    )

    return sobol_engine.random_base2(m=power)
