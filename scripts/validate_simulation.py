from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import qmc

from mot_bayesian_optimisation.experiment import (
    InterleavedExperiment,
)
from mot_bayesian_optimisation.simulation import MOTSimulator


def main() -> None:
    seed = 2026
    number_of_candidates = 64
    repeats = 3

    simulator = MOTSimulator(seed=seed)
    reference_parameters = np.full(9, 0.5)

    experiment = InterleavedExperiment(
        simulator=simulator,
        reference_parameters=reference_parameters,
    )

    sobol_engine = qmc.Sobol(
        d=9,
        scramble=True,
        seed=seed,
    )
    candidates = sobol_engine.random_base2(m=6)

    measured_objectives: list[float] = []
    objective_errors: list[float] = []
    true_objectives: list[float] = []
    candidate_signals: list[float] = []
    reference_signals: list[float] = []
    drift_factors: list[float] = []

    reference_true_signal = simulator.true_signal(reference_parameters)

    for candidate in candidates:
        result = experiment.evaluate(
            candidate,
            repeats=repeats,
        )

        candidate_true_signal = simulator.true_signal(candidate)
        true_objective = np.log(
            (candidate_true_signal + 1.0) / (reference_true_signal + 1.0)
        )

        measured_objectives.append(result.log_improvement)
        objective_errors.append(result.objective_standard_error)
        true_objectives.append(float(true_objective))
        candidate_signals.append(result.candidate_mean)
        reference_signals.append(result.reference_mean)

        drift_factors.append(
            0.5
            * (
                result.reference_before.drift_factor
                + result.reference_after.drift_factor
            )
        )

    measured = np.asarray(measured_objectives)
    errors = np.asarray(objective_errors)
    truth = np.asarray(true_objectives)
    candidate_signal = np.asarray(candidate_signals)
    reference_signal = np.asarray(reference_signals)
    drift = np.asarray(drift_factors)

    root_mean_squared_error = float(np.sqrt(np.mean((measured - truth) ** 2)))
    correlation = float(np.corrcoef(measured, truth)[0, 1])

    evaluation_index = np.arange(number_of_candidates)

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        constrained_layout=True,
    )

    signal_axis = axes[0, 0]
    signal_axis.plot(
        evaluation_index,
        candidate_signal,
        ".",
        label="Candidate mean",
    )
    signal_axis.plot(
        evaluation_index,
        reference_signal,
        ".-",
        label="Reference mean",
    )
    signal_axis.set(
        title="Raw simulated fluorescence",
        xlabel="Candidate evaluation",
        ylabel="Signal (arbitrary units)",
    )
    signal_axis.legend()

    drift_axis = axes[0, 1]
    drift_axis.plot(evaluation_index, drift)
    drift_axis.axhline(1.0, color="black", linestyle="--")
    drift_axis.set(
        title="Simulated source drift",
        xlabel="Candidate evaluation",
        ylabel="Multiplicative drift factor",
    )

    objective_axis = axes[1, 0]
    objective_axis.errorbar(
        evaluation_index,
        measured,
        yerr=errors,
        fmt=".",
        capsize=2,
        label="Measured log improvement",
    )
    objective_axis.plot(
        evaluation_index,
        truth,
        color="black",
        linewidth=1.0,
        label="Hidden true improvement",
    )
    objective_axis.axhline(0.0, color="grey", linestyle="--")
    objective_axis.set(
        title="Reference-normalized objective",
        xlabel="Candidate evaluation",
        ylabel="Log improvement",
    )
    objective_axis.legend()

    comparison_axis = axes[1, 1]
    comparison_axis.scatter(truth, measured, alpha=0.75)

    lower_limit = float(min(np.min(truth), np.min(measured)))
    upper_limit = float(max(np.max(truth), np.max(measured)))

    comparison_axis.plot(
        [lower_limit, upper_limit],
        [lower_limit, upper_limit],
        color="black",
        linestyle="--",
        label="Perfect measurement",
    )
    comparison_axis.set(
        title=(
            f"Measured versus truth\n"
            f"correlation={correlation:.3f}, "
            f"RMSE={root_mean_squared_error:.3f}"
        ),
        xlabel="True log improvement",
        ylabel="Measured log improvement",
    )
    comparison_axis.legend()

    output_directory = Path("outputs")
    output_directory.mkdir(exist_ok=True)
    output_path = output_directory / "simulation_validation.png"

    figure.savefig(output_path, dpi=180)
    plt.close(figure)

    total_shots = simulator.shot_index
    acquisition_time_seconds = total_shots / 2.0
    best_index = int(np.argmax(measured))

    print(f"Candidates: {number_of_candidates}")
    print(f"Total shots: {total_shots}")
    print(f"Ideal acquisition time at 2 Hz: {acquisition_time_seconds:.1f} s")
    print(f"Objective RMSE: {root_mean_squared_error:.3f}")
    print(f"Measured/true correlation: {correlation:.3f}")
    print(f"Best measured candidate: {best_index}")
    print(f"Best measured log improvement: {measured[best_index]:.3f}")
    print(f"Its true log improvement: {truth[best_index]:.3f}")
    print(f"Saved plot to: {output_path}")


if __name__ == "__main__":
    main()
