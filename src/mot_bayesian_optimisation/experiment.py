from dataclasses import dataclass

import numpy as np

from mot_bayesian_optimisation.parameters import (
    ParameterVector,
    validate_parameters,
)
from mot_bayesian_optimisation.simulation import (
    Measurement,
    MOTSimulator,
)


@dataclass(frozen=True)
class EvaluationResult:
    """One complete reference-normalized candidate evaluation."""

    candidate_parameters: ParameterVector
    reference_before: Measurement
    candidate_measurements: tuple[Measurement, ...]
    reference_after: Measurement
    candidate_mean: float
    reference_mean: float
    log_improvement: float
    objective_standard_error: float


class InterleavedExperiment:
    """Evaluate candidates using an R-X-X-X-R shot sequence."""

    def __init__(
        self,
        simulator: MOTSimulator,
        reference_parameters: ParameterVector,
        signal_floor: float = 1.0,
    ) -> None:
        self._simulator = simulator
        self._reference_parameters = validate_parameters(reference_parameters).copy()

        if signal_floor <= 0.0:
            raise ValueError("Signal floor must be positive")

        self._signal_floor = signal_floor

    @staticmethod
    def _mean_and_standard_error(
        measurements: tuple[Measurement, ...],
    ) -> tuple[float, float]:
        signals = np.array(
            [measurement.measured_signal for measurement in measurements],
            dtype=np.float64,
        )

        mean = float(np.mean(signals))
        standard_error = float(np.std(signals, ddof=1) / np.sqrt(signals.size))

        return mean, standard_error

    def evaluate(
        self,
        candidate_parameters: ParameterVector,
        repeats: int = 3,
    ) -> EvaluationResult:
        """Run R-X...X-R and calculate normalized improvement."""
        candidate_parameters = validate_parameters(candidate_parameters).copy()

        if repeats < 2:
            raise ValueError("At least two candidate shots are required")

        reference_before = self._simulator.measure(self._reference_parameters)

        candidate_measurements = tuple(
            self._simulator.measure(candidate_parameters) for _ in range(repeats)
        )

        reference_after = self._simulator.measure(self._reference_parameters)

        candidate_mean, candidate_standard_error = self._mean_and_standard_error(
            candidate_measurements
        )

        reference_measurements = (
            reference_before,
            reference_after,
        )
        reference_mean, reference_standard_error = self._mean_and_standard_error(
            reference_measurements
        )

        candidate_with_floor = candidate_mean + self._signal_floor
        reference_with_floor = reference_mean + self._signal_floor

        log_improvement = float(np.log(candidate_with_floor / reference_with_floor))

        # Error propagation for log(candidate/reference).
        objective_standard_error = float(
            np.hypot(
                candidate_standard_error / candidate_with_floor,
                reference_standard_error / reference_with_floor,
            )
        )

        return EvaluationResult(
            candidate_parameters=candidate_parameters,
            reference_before=reference_before,
            candidate_measurements=candidate_measurements,
            reference_after=reference_after,
            candidate_mean=candidate_mean,
            reference_mean=reference_mean,
            log_improvement=log_improvement,
            objective_standard_error=objective_standard_error,
        )
