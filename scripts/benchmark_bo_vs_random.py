import csv
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
import numpy as np
import torch

from mot_bayesian_optimisation.acquisition import (
    propose_next_candidate,
)
from mot_bayesian_optimisation.dataset import (
    build_training_arrays,
)
from mot_bayesian_optimisation.experiment import (
    EvaluationResult,
    InterleavedExperiment,
)
from mot_bayesian_optimisation.gaussian_process import (
    fit_gaussian_process,
)
from mot_bayesian_optimisation.parameters import (
    N_PARAMETERS,
    ParameterVector,
)
from mot_bayesian_optimisation.simulation import MOTSimulator
from mot_bayesian_optimisation.sobol import (
    generate_sobol_parameters,
)


INITIAL_SOBOL_POWER = 5
INITIAL_SOBOL_SEED = 42

NUMBER_OF_SEARCH_ITERATIONS = 60
CANDIDATE_REPEATS = 3

REFERENCE_VALUE = 0.2

ACQUISITION_SOBOL_POWER = 12
ACQUISITION_SEED_BASE = 10_000

VALIDATION_SOBOL_POWER = 15
VALIDATION_SOBOL_SEED = 9999

RANDOM_SEARCH_SEED_BASE = 20_000

SIMULATOR_SEEDS = tuple(range(1, 11))

# Final verification configuration.
NUMBER_OF_VERIFICATION_CANDIDATES = 3
VERIFICATION_REPEATS = 20

# Require posterior alternatives to be separated in
# normalized parameter space.
MINIMUM_CANDIDATE_DISTANCE = 0.15


@dataclass(frozen=True)
class HistoryRow:
    method: str
    simulator_seed: int
    iteration: int
    observations: int
    shots: int
    best_true_measured_fraction: float
    best_observed_candidate_fraction: float


@dataclass(frozen=True)
class BenchmarkResult:
    method: str
    simulator_seed: int

    search_observations: int
    search_shots: int
    verification_shots: int
    total_shots: int

    best_true_measured_fraction: float
    best_observed_candidate_fraction: float

    final_recommendation_fraction: float
    final_simple_regret: float
    final_parameter_rmse: float

    verified_selection_fraction: float
    verified_simple_regret: float
    verified_measured_log_improvement: float
    verified_measured_standard_error: float


def create_experiment(
    simulator_seed: int,
) -> tuple[
    MOTSimulator,
    InterleavedExperiment,
    ParameterVector,
]:
    simulator = MOTSimulator(seed=simulator_seed)

    reference_parameters: ParameterVector = np.full(
        N_PARAMETERS,
        REFERENCE_VALUE,
        dtype=np.float64,
    )

    experiment = InterleavedExperiment(
        simulator=simulator,
        reference_parameters=reference_parameters,
    )

    return (
        simulator,
        experiment,
        reference_parameters,
    )


def collect_initial_results(
    experiment: InterleavedExperiment,
    reference_parameters: ParameterVector,
) -> list[EvaluationResult]:
    results: list[EvaluationResult] = []

    # Anchor the GP at the reference location.
    reference_result = experiment.evaluate(
        candidate_parameters=reference_parameters,
        repeats=CANDIDATE_REPEATS,
    )
    results.append(reference_result)

    initial_parameters = generate_sobol_parameters(
        power=INITIAL_SOBOL_POWER,
        seed=INITIAL_SOBOL_SEED,
    )

    for candidate in initial_parameters:
        result = experiment.evaluate(
            candidate_parameters=candidate,
            repeats=CANDIDATE_REPEATS,
        )
        results.append(result)

    return results


def calculate_history_row(
    method: str,
    simulator_seed: int,
    iteration: int,
    simulator: MOTSimulator,
    results: list[EvaluationResult],
) -> HistoryRow:
    optimal_signal = simulator.true_signal(
        simulator.optimum
    )

    true_signals = np.asarray(
        [
            simulator.true_signal(
                result.candidate_parameters
            )
            for result in results
        ],
        dtype=np.float64,
    )

    best_true_measured_fraction = float(
        np.max(true_signals) / optimal_signal
    )

    noisy_objectives = np.asarray(
        [
            result.log_improvement
            for result in results
        ],
        dtype=np.float64,
    )

    best_observed_index = int(
        np.argmax(noisy_objectives)
    )

    best_observed_signal = float(
        true_signals[best_observed_index]
    )

    best_observed_candidate_fraction = (
        best_observed_signal / optimal_signal
    )

    return HistoryRow(
        method=method,
        simulator_seed=simulator_seed,
        iteration=iteration,
        observations=len(results),
        shots=simulator.shot_index,
        best_true_measured_fraction=(
            best_true_measured_fraction
        ),
        best_observed_candidate_fraction=(
            best_observed_candidate_fraction
        ),
    )


def fit_final_model(
    results: list[EvaluationResult],
):
    X, Y, Y_variance = build_training_arrays(
        results
    )

    return fit_gaussian_process(
        X=X,
        Y=Y,
        Y_variance=Y_variance,
    )


def select_final_candidates(
    results: list[EvaluationResult],
) -> tuple[
    ParameterVector,
    list[ParameterVector],
]:
    """
    Select the posterior-mean optimum, the largest noisy
    observation and separated posterior alternatives.
    """
    model = fit_final_model(results)

    validation_parameters = generate_sobol_parameters(
        power=VALIDATION_SOBOL_POWER,
        seed=VALIDATION_SOBOL_SEED,
    )

    validation_pool = torch.as_tensor(
        validation_parameters,
        dtype=torch.double,
    )

    validation_input = validation_pool.unsqueeze(-2)

    with torch.no_grad():
        posterior = model.posterior(
            validation_input
        )
        posterior_means = posterior.mean.reshape(-1)

    ranked_indices = torch.argsort(
        posterior_means,
        descending=True,
    )

    best_posterior_index = int(
        ranked_indices[0].item()
    )

    posterior_recommendation = (
        validation_pool[best_posterior_index]
        .cpu()
        .numpy()
        .astype(np.float64, copy=True)
    )

    measured_objectives = np.asarray(
        [
            result.log_improvement
            for result in results
        ],
        dtype=np.float64,
    )

    best_observed_index = int(
        np.argmax(measured_objectives)
    )

    best_observed_candidate = (
        results[
            best_observed_index
        ].candidate_parameters.copy()
    )

    selected_candidates: list[ParameterVector] = [
        posterior_recommendation,
    ]

    if (
        np.linalg.norm(
            best_observed_candidate
            - posterior_recommendation
        )
        >= MINIMUM_CANDIDATE_DISTANCE
    ):
        selected_candidates.append(
            best_observed_candidate
        )

    # Fill the remaining positions with high-posterior
    # candidates that are not too close to those selected.
    for index_tensor in ranked_indices[1:]:
        index = int(index_tensor.item())

        candidate = (
            validation_pool[index]
            .cpu()
            .numpy()
            .astype(np.float64, copy=True)
        )

        sufficiently_separated = all(
            np.linalg.norm(
                candidate - selected
            )
            >= MINIMUM_CANDIDATE_DISTANCE
            for selected in selected_candidates
        )

        if sufficiently_separated:
            selected_candidates.append(candidate)

        if (
            len(selected_candidates)
            >= NUMBER_OF_VERIFICATION_CANDIDATES
        ):
            break

    if (
        len(selected_candidates)
        < NUMBER_OF_VERIFICATION_CANDIDATES
    ):
        raise RuntimeError(
            "Could not find enough separated final "
            "verification candidates"
        )

    return (
        posterior_recommendation,
        selected_candidates,
    )


def verify_candidates(
    experiment: InterleavedExperiment,
    candidates: list[ParameterVector],
) -> tuple[
    ParameterVector,
    EvaluationResult,
]:
    """
    Measure every finalist with higher statistics and
    return the candidate with the largest verified result.
    """
    verification_results: list[
        tuple[ParameterVector, EvaluationResult]
    ] = []

    for candidate in candidates:
        result = experiment.evaluate(
            candidate_parameters=candidate,
            repeats=VERIFICATION_REPEATS,
        )

        verification_results.append(
            (
                candidate,
                result,
            )
        )

    best_candidate, best_result = max(
        verification_results,
        key=lambda item: item[1].log_improvement,
    )

    return (
        best_candidate.copy(),
        best_result,
    )


def summarize_run(
    method: str,
    simulator_seed: int,
    simulator: MOTSimulator,
    reference_parameters: ParameterVector,
    experiment: InterleavedExperiment,
    results: list[EvaluationResult],
) -> BenchmarkResult:
    true_optimum = simulator.optimum

    reference_signal = simulator.true_signal(
        reference_parameters
    )

    optimal_signal = simulator.true_signal(
        true_optimum
    )

    # --------------------------------------------------
    # Performance among search measurements
    # --------------------------------------------------

    measured_true_signals = np.asarray(
        [
            simulator.true_signal(
                result.candidate_parameters
            )
            for result in results
        ],
        dtype=np.float64,
    )

    best_true_measured_signal = float(
        np.max(measured_true_signals)
    )

    best_true_measured_fraction = (
        best_true_measured_signal / optimal_signal
    )

    noisy_objectives = np.asarray(
        [
            result.log_improvement
            for result in results
        ],
        dtype=np.float64,
    )

    best_observed_index = int(
        np.argmax(noisy_objectives)
    )

    best_observed_parameters = (
        results[
            best_observed_index
        ].candidate_parameters
    )

    best_observed_signal = simulator.true_signal(
        best_observed_parameters
    )

    best_observed_candidate_fraction = (
        best_observed_signal / optimal_signal
    )

    # --------------------------------------------------
    # Final posterior recommendation
    # --------------------------------------------------

    (
        posterior_recommendation,
        verification_candidates,
    ) = select_final_candidates(results)

    posterior_recommendation_signal = (
        simulator.true_signal(
            posterior_recommendation
        )
    )

    final_recommendation_fraction = (
        posterior_recommendation_signal
        / optimal_signal
    )

    posterior_log_improvement = float(
        np.log(
            (
                posterior_recommendation_signal
                + 1.0
            )
            / (reference_signal + 1.0)
        )
    )

    optimal_log_improvement = float(
        np.log(
            (optimal_signal + 1.0)
            / (reference_signal + 1.0)
        )
    )

    final_simple_regret = (
        optimal_log_improvement
        - posterior_log_improvement
    )

    final_parameter_rmse = float(
        np.sqrt(
            np.mean(
                (
                    posterior_recommendation
                    - true_optimum
                )
                ** 2
            )
        )
    )

    # --------------------------------------------------
    # High-statistics final verification
    # --------------------------------------------------

    search_shots = simulator.shot_index

    (
        verified_candidate,
        verified_result,
    ) = verify_candidates(
        experiment,
        verification_candidates,
    )

    verification_shots = (
        simulator.shot_index - search_shots
    )

    verified_signal = simulator.true_signal(
        verified_candidate
    )

    verified_selection_fraction = (
        verified_signal / optimal_signal
    )

    verified_true_log_improvement = float(
        np.log(
            (verified_signal + 1.0)
            / (reference_signal + 1.0)
        )
    )

    verified_simple_regret = (
        optimal_log_improvement
        - verified_true_log_improvement
    )

    return BenchmarkResult(
        method=method,
        simulator_seed=simulator_seed,
        search_observations=len(results),
        search_shots=search_shots,
        verification_shots=verification_shots,
        total_shots=simulator.shot_index,
        best_true_measured_fraction=(
            best_true_measured_fraction
        ),
        best_observed_candidate_fraction=(
            best_observed_candidate_fraction
        ),
        final_recommendation_fraction=(
            final_recommendation_fraction
        ),
        final_simple_regret=final_simple_regret,
        final_parameter_rmse=final_parameter_rmse,
        verified_selection_fraction=(
            verified_selection_fraction
        ),
        verified_simple_regret=(
            verified_simple_regret
        ),
        verified_measured_log_improvement=(
            verified_result.log_improvement
        ),
        verified_measured_standard_error=(
            verified_result.objective_standard_error
        ),
    )


def run_bayesian_optimisation(
    simulator_seed: int,
) -> tuple[
    BenchmarkResult,
    list[HistoryRow],
]:
    torch.manual_seed(30_000 + simulator_seed)

    simulator, experiment, reference_parameters = (
        create_experiment(simulator_seed)
    )

    results = collect_initial_results(
        experiment,
        reference_parameters,
    )

    history = [
        calculate_history_row(
            method="bayesian_optimisation",
            simulator_seed=simulator_seed,
            iteration=0,
            simulator=simulator,
            results=results,
        )
    ]

    for iteration in range(
        NUMBER_OF_SEARCH_ITERATIONS
    ):
        X, Y, Y_variance = build_training_arrays(
            results
        )

        candidate = propose_next_candidate(
            X=X,
            Y=Y,
            Y_variance=Y_variance,
            acquisition_sobol_power=(
                ACQUISITION_SOBOL_POWER
            ),
            acquisition_sobol_seed=(
                ACQUISITION_SEED_BASE
                + simulator_seed * 1000
                + iteration
            ),
        )

        result = experiment.evaluate(
            candidate_parameters=candidate,
            repeats=CANDIDATE_REPEATS,
        )

        results.append(result)

        history.append(
            calculate_history_row(
                method="bayesian_optimisation",
                simulator_seed=simulator_seed,
                iteration=iteration + 1,
                simulator=simulator,
                results=results,
            )
        )

    summary = summarize_run(
        method="bayesian_optimisation",
        simulator_seed=simulator_seed,
        simulator=simulator,
        reference_parameters=reference_parameters,
        experiment=experiment,
        results=results,
    )

    return summary, history


def run_random_search(
    simulator_seed: int,
) -> tuple[
    BenchmarkResult,
    list[HistoryRow],
]:
    torch.manual_seed(40_000 + simulator_seed)

    simulator, experiment, reference_parameters = (
        create_experiment(simulator_seed)
    )

    results = collect_initial_results(
        experiment,
        reference_parameters,
    )

    history = [
        calculate_history_row(
            method="random_search",
            simulator_seed=simulator_seed,
            iteration=0,
            simulator=simulator,
            results=results,
        )
    ]

    random_generator = np.random.default_rng(
        RANDOM_SEARCH_SEED_BASE
        + simulator_seed
    )

    for iteration in range(
        NUMBER_OF_SEARCH_ITERATIONS
    ):
        candidate = random_generator.random(
            N_PARAMETERS,
            dtype=np.float64,
        )

        result = experiment.evaluate(
            candidate_parameters=candidate,
            repeats=CANDIDATE_REPEATS,
        )

        results.append(result)

        history.append(
            calculate_history_row(
                method="random_search",
                simulator_seed=simulator_seed,
                iteration=iteration + 1,
                simulator=simulator,
                results=results,
            )
        )

    summary = summarize_run(
        method="random_search",
        simulator_seed=simulator_seed,
        simulator=simulator,
        reference_parameters=reference_parameters,
        experiment=experiment,
        results=results,
    )

    return summary, history


def save_csv_files(
    results: list[BenchmarkResult],
    history: list[HistoryRow],
) -> tuple[Path, Path]:
    output_directory = Path("outputs")
    output_directory.mkdir(exist_ok=True)

    summary_path = (
        output_directory
        / "bo_vs_random_benchmark.csv"
    )

    history_path = (
        output_directory
        / "bo_vs_random_history.csv"
    )

    summary_rows = [
        asdict(result)
        for result in results
    ]

    history_rows = [
        asdict(row)
        for row in history
    ]

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(summary_rows[0]),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(history_rows[0]),
        )
        writer.writeheader()
        writer.writerows(history_rows)

    return summary_path, history_path


def plot_convergence(
    history: list[HistoryRow],
) -> Path:
    output_directory = Path("outputs")
    output_directory.mkdir(exist_ok=True)

    output_path = (
        output_directory
        / "bo_vs_random_convergence.png"
    )

    figure, axis = plt.subplots(
        figsize=(9, 6),
        constrained_layout=True,
    )

    methods = (
        "bayesian_optimisation",
        "random_search",
    )

    labels = {
        "bayesian_optimisation": (
            "Bayesian optimisation"
        ),
        "random_search": "Random search",
    }

    for method in methods:
        method_rows = [
            row
            for row in history
            if row.method == method
        ]

        seeds = sorted(
            {
                row.simulator_seed
                for row in method_rows
            }
        )

        fractions_by_seed: list[np.ndarray] = []
        shots: np.ndarray | None = None

        for seed in seeds:
            seed_rows = sorted(
                [
                    row
                    for row in method_rows
                    if row.simulator_seed == seed
                ],
                key=lambda row: row.iteration,
            )

            fractions_by_seed.append(
                np.asarray(
                    [
                        row.best_true_measured_fraction
                        for row in seed_rows
                    ],
                    dtype=np.float64,
                )
            )

            if shots is None:
                shots = np.asarray(
                    [
                        row.shots
                        for row in seed_rows
                    ],
                    dtype=np.float64,
                )

        fraction_matrix = np.stack(
            fractions_by_seed
        )

        median_fraction = np.median(
            fraction_matrix,
            axis=0,
        )

        lower_quartile = np.quantile(
            fraction_matrix,
            0.25,
            axis=0,
        )

        upper_quartile = np.quantile(
            fraction_matrix,
            0.75,
            axis=0,
        )

        assert shots is not None

        line = axis.plot(
            shots,
            median_fraction,
            label=labels[method],
        )[0]

        axis.fill_between(
            shots,
            lower_quartile,
            upper_quartile,
            color=line.get_color(),
            alpha=0.2,
        )

    axis.set(
        title="Search performance at equal shot budget",
        xlabel="Experimental shots",
        ylabel="Best true measured fraction of optimum",
        ylim=(0.0, 1.02),
    )

    axis.grid(alpha=0.25)
    axis.legend()

    figure.savefig(
        output_path,
        dpi=180,
    )
    plt.close(figure)

    return output_path


def print_summary(
    results: list[BenchmarkResult],
) -> None:
    print()
    print("Benchmark summary")

    methods = sorted(
        {
            result.method
            for result in results
        }
    )

    for method in methods:
        method_results = [
            result
            for result in results
            if result.method == method
        ]

        measured_fractions = [
            result.best_true_measured_fraction
            for result in method_results
        ]

        recommendation_fractions = [
            result.final_recommendation_fraction
            for result in method_results
        ]

        verified_fractions = [
            result.verified_selection_fraction
            for result in method_results
        ]

        verified_regrets = [
            result.verified_simple_regret
            for result in method_results
        ]

        print()
        print(method)
        print("  Runs:", len(method_results))
        print(
            "  Mean best measured truth:",
            f"{mean(measured_fractions):.3f}",
        )
        print(
            "  Median best measured truth:",
            f"{median(measured_fractions):.3f}",
        )
        print(
            "  Mean GP recommendation:",
            f"{mean(recommendation_fractions):.3f}",
        )
        print(
            "  Mean verified selection:",
            f"{mean(verified_fractions):.3f}",
        )
        print(
            "  Median verified selection:",
            f"{median(verified_fractions):.3f}",
        )
        print(
            "  Mean verified regret:",
            f"{mean(verified_regrets):.4f}",
        )


def main() -> None:
    benchmark_results: list[BenchmarkResult] = []
    all_history: list[HistoryRow] = []

    for simulator_seed in SIMULATOR_SEEDS:
        print()
        print(
            f"Running simulator seed "
            f"{simulator_seed}"
        )

        bo_result, bo_history = (
            run_bayesian_optimisation(
                simulator_seed
            )
        )

        benchmark_results.append(bo_result)
        all_history.extend(bo_history)

        print(
            "  BO verified fraction:",
            f"{bo_result.verified_selection_fraction:.3f}",
        )

        random_result, random_history = (
            run_random_search(
                simulator_seed
            )
        )

        benchmark_results.append(random_result)
        all_history.extend(random_history)

        print(
            "  Random verified fraction:",
            f"{random_result.verified_selection_fraction:.3f}",
        )

    summary_path, history_path = save_csv_files(
        benchmark_results,
        all_history,
    )

    plot_path = plot_convergence(
        all_history
    )

    print_summary(
        benchmark_results
    )

    print()
    print("Saved summary to:", summary_path)
    print("Saved history to:", history_path)
    print("Saved convergence plot to:", plot_path)


if __name__ == "__main__":
    main()