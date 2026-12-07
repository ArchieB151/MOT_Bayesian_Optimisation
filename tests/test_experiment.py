import numpy as np
import pytest

from mot_bayesian_optimisation.experiment import (
    InterleavedExperiment,
)
from mot_bayesian_optimisation.simulation import MOTSimulator


def make_noiseless_simulator() -> MOTSimulator:
    return MOTSimulator(
        seed=1,
        relative_noise=0.0,
        readout_noise=0.0,
        drift_amplitude=0.0,
        drift_walk_sigma=0.0,
    )


def test_evaluation_uses_five_shots() -> None:
    simulator = make_noiseless_simulator()
    reference = np.full(9, 0.5)
    experiment = InterleavedExperiment(simulator, reference)

    result = experiment.evaluate(simulator.optimum)

    assert simulator.shot_index == 5
    assert len(result.candidate_measurements) == 3


def test_noiseless_result_matches_true_signal_ratio() -> None:
    simulator = make_noiseless_simulator()
    reference = np.full(9, 0.5)
    candidate = simulator.optimum

    experiment = InterleavedExperiment(
        simulator,
        reference,
        signal_floor=1.0,
    )
    result = experiment.evaluate(candidate)

    expected = np.log(
        (simulator.true_signal(candidate) + 1.0)
        / (simulator.true_signal(reference) + 1.0)
    )

    assert result.log_improvement == pytest.approx(expected)


def test_optimum_improves_on_reference() -> None:
    simulator = make_noiseless_simulator()
    experiment = InterleavedExperiment(
        simulator,
        np.full(9, 0.5),
    )

    result = experiment.evaluate(simulator.optimum)

    assert result.log_improvement > 0.0


def test_rejects_too_few_repeats() -> None:
    simulator = make_noiseless_simulator()
    experiment = InterleavedExperiment(
        simulator,
        np.full(9, 0.5),
    )

    with pytest.raises(ValueError, match="At least two"):
        experiment.evaluate(simulator.optimum, repeats=1)
