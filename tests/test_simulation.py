import numpy as np
import pytest

from mot_bayesian_optimisation.simulation import MOTSimulator


def test_signal_is_largest_at_hidden_optimum() -> None:
    simulator = MOTSimulator()

    optimum_signal = simulator.true_signal(simulator.optimum)
    centre_signal = simulator.true_signal(np.full(9, 0.5))

    assert optimum_signal == pytest.approx(1000.0)
    assert optimum_signal > centre_signal


def test_signal_is_positive() -> None:
    simulator = MOTSimulator()

    signal = simulator.true_signal(np.zeros(9))

    assert signal > 0.0


def test_rejects_invalid_parameters() -> None:
    simulator = MOTSimulator()

    with pytest.raises(ValueError):
        simulator.true_signal(np.full(9, 1.1))


def test_optimum_cannot_be_modified_externally() -> None:
    simulator = MOTSimulator()
    returned_optimum = simulator.optimum

    returned_optimum[0] = 0.0

    assert simulator.optimum[0] != 0.0
