from dataclasses import dataclass

import numpy as np

from mot_bayesian_optimisation.parameters import (
    ParameterVector,
    validate_parameters,
)


@dataclass(frozen=True)
class Measurement:
    """The result of one simulated experimental shot."""

    shot_index: int
    parameters: ParameterVector
    true_signal: float
    drift_factor: float
    expected_signal: float
    measured_signal: float
    noise_standard_deviation: float


class MOTSimulator:
    """A synthetic nine-dimensional MOT experiment."""

    def __init__(
        self,
        seed: int | None = 12345,
        relative_noise: float = 0.08,
        readout_noise: float = 5.0,
        drift_amplitude: float = 0.12,
        drift_period_shots: int = 14_400,
        drift_walk_sigma: float = 0.0003,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._relative_noise = relative_noise
        self._readout_noise = readout_noise
        self._drift_amplitude = drift_amplitude
        self._drift_period_shots = drift_period_shots
        self._drift_walk_sigma = drift_walk_sigma

        self._shot_index = 0
        self._log_random_walk = 0.0

        self._optimum = np.array(
            [
                0.62,
                0.35,
                0.71,
                0.48,
                0.67,
                0.58,
                0.42,
                0.52,
                0.61,
            ],
            dtype=np.float64,
        )

        self._widths = np.array(
            [
                0.22,
                0.18,
                0.20,
                0.24,
                0.28,
                0.30,
                0.30,
                0.30,
                0.25,
            ],
            dtype=np.float64,
        )

    @property
    def optimum(self) -> ParameterVector:
        return self._optimum.copy()

    @property
    def shot_index(self) -> int:
        return self._shot_index

    def true_signal(self, parameters: ParameterVector) -> float:
        """Calculate the inaccessible noise-free MOT signal."""
        parameters = validate_parameters(parameters)

        scaled_displacement = (parameters - self._optimum) / self._widths

        # Correlated experimental controls.
        scaled_displacement[1] += 0.65 * scaled_displacement[0]
        scaled_displacement[4] -= 0.40 * scaled_displacement[8]

        mean_squared_displacement = np.mean(scaled_displacement**2)

        signal = 100.0 + 900.0 * np.exp(-0.5 * mean_squared_displacement)

        return float(signal)

    def _next_drift_factor(self) -> float:
        """Advance and return the slowly varying source strength."""
        periodic_drift = self._drift_amplitude * np.sin(
            2.0 * np.pi * self._shot_index / self._drift_period_shots
        )

        self._log_random_walk += self._rng.normal(
            loc=0.0,
            scale=self._drift_walk_sigma,
        )

        return float(np.exp(periodic_drift + self._log_random_walk))

    def measure(self, parameters: ParameterVector) -> Measurement:
        """Simulate one noisy experimental shot."""
        parameters = validate_parameters(parameters).copy()

        true_signal = self.true_signal(parameters)
        drift_factor = self._next_drift_factor()
        expected_signal = drift_factor * true_signal

        noise_standard_deviation = float(
            np.hypot(
                self._relative_noise * expected_signal,
                self._readout_noise,
            )
        )

        measured_signal = float(
            self._rng.normal(
                loc=expected_signal,
                scale=noise_standard_deviation,
            )
        )

        measured_signal = max(measured_signal, 0.0)

        measurement = Measurement(
            shot_index=self._shot_index,
            parameters=parameters,
            true_signal=true_signal,
            drift_factor=drift_factor,
            expected_signal=expected_signal,
            measured_signal=measured_signal,
            noise_standard_deviation=noise_standard_deviation,
        )

        self._shot_index += 1
        return measurement
