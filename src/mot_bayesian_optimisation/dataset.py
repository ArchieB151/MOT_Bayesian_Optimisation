import numpy as np

from mot_bayesian_optimisation.experiment import (
    EvaluationResult,
)


def build_training_arrays(
    results: list[EvaluationResult],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert experimental results into aligned GP arrays."""
    X = np.stack([result.candidate_parameters for result in results])

    Y = np.asarray(
        [result.log_improvement for result in results],
        dtype=np.float64,
    ).reshape(-1, 1)

    Y_variance = np.asarray(
        [result.objective_standard_error**2 for result in results],
        dtype=np.float64,
    ).reshape(-1, 1)

    return X, Y, Y_variance
